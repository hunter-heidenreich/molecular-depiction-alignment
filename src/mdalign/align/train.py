"""The training loop, shared by both arms.

Nothing here knows which arm is running: it takes an `Objective` and minimizes it. That is the
mechanism behind invariant 7, the arms cannot differ in the loop because there is only one loop.

Device and dtype come from the profile, never from auto-detection.
"""

import math
from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, cast

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torch.utils.tensorboard.writer import SummaryWriter

from mdalign.align.checkpoint import build_optimizer, save
from mdalign.align.objectives import Objective, build_objective
from mdalign.config.load import resolve_device, resolve_dtype
from mdalign.config.models import ProfileConfig, TrackConfig
from mdalign.data.pairs import PairRow
from mdalign.towers.precompute import EmbeddingCache
from mdalign.towers.vision import AlignmentModel


class AlignmentDataset(Protocol):
    """What the loop needs from a dataset, regardless of which one it gets.

    `PairDataset` yields pixels and `CachedFeatureDataset` yields precomputed backbone features,
    interchangeable because the backbone is frozen: caching skips recomputing a constant rather than
    approximating it. Both expose `rows` and `targets`, so the centroid pass never learns which.
    """

    rows: list[PairRow]

    @property
    def targets(self) -> EmbeddingCache:
        """The MIST embeddings this dataset's rows are aligned to."""
        ...

    def __len__(self) -> int:
        """Number of depictions."""
        ...

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, str]:
        """Return `(input, target, inchikey)`, where input is pixels or features."""
        ...


# One epoch cannot show a direction, so `loss_decreased` is undefined below this.
MIN_EPOCHS_FOR_A_TREND = 2

# Checkpoints are selected on validation centered cosine, maximized, and **not on validation loss**.
# Arm A's sigmoid loss and Arm B's regression loss share neither scale nor shape, so selecting each
# arm on its own loss applies a different rule to each and makes the comparison one of two selection
# procedures (invariant 7). Centered cosine is the one metric both arms are measured by.
#
# Not configurable, for the same reason. An experiment wanting fixed-epoch selection can read the
# last entry of `RunResult.epochs`.
SELECTION_METRIC = "valid_centered_cosine"


@dataclass(frozen=True)
class EpochResult:
    """What one epoch produced.

    Of the two cosines only the centered one means anything: see `centered_cosine` for why raw
    cosine against MIST embeddings is not a measure of alignment.
    """

    epoch: int
    train_loss: float
    valid_loss: float
    valid_cosine: float
    valid_centered_cosine: float
    steps: int


@dataclass(frozen=True)
class RunResult:
    """The whole run, for the exit check and the writeup."""

    epochs: tuple[EpochResult, ...]
    checkpoint: Path
    # Eval-only checkpoint at the best validation epoch, the one the comparison and eval scripts
    # load. `checkpoint` is the last epoch and carries optimizer state for resuming.
    best_checkpoint: Path
    # The FINAL model, matching `checkpoint`, not `best_checkpoint`. Returned so a caller can check
    # it against what reloading gives; a reload checked against a second reload would pass even if
    # saving dropped something.
    model: AlignmentModel
    objective: Objective

    @property
    def best(self) -> EpochResult:
        """The epoch `best_checkpoint` was saved from."""
        return max(self.epochs, key=lambda e: getattr(e, SELECTION_METRIC))

    @property
    def loss_decreased(self) -> bool:
        """Whether training loss ended below where it started.

        First against last, not monotonicity, which nothing stochastic satisfies.
        """
        return len(self.epochs) >= MIN_EPOCHS_FOR_A_TREND and self.epochs[-1].train_loss < self.epochs[0].train_loss


def amp_context(profile: ProfileConfig) -> AbstractContextManager[Any]:
    """Mixed-precision context for the **training** forward pass.

    **fp32 returns a null context**, so an fp32 profile runs a forward pass with no autocast in it
    at all. Autocast casts operations, not master weights: a speed and memory change, not a change
    to what is stored.

    **Only the forward pass is autocast. The loss is computed in fp32**, which matters for Arm A
    specifically: its loss reduces an in-batch logit matrix through a log-sigmoid and carries a
    learned temperature and bias whose scale is the most diagnostic thing the arm produces.
    Evaluation is fp32 for the same reason: the weights are fp32, so an fp32 forward is the model's
    true output and the reported numbers should not approximate it.

    Returns:
        A fresh context manager per step.

    Raises:
        NotImplementedError: For `float16`, which needs loss scaling to avoid silently underflowing
            gradients. An fp16 path that trains to worse numbers without erroring is the failure
            mode being refused here.
    """
    dtype = resolve_dtype(profile)
    if dtype is torch.float32:
        return nullcontext()
    if dtype is torch.float16:
        raise NotImplementedError(
            "profile.dtype='float16' needs a GradScaler to avoid underflowing gradients, "
            "which is not implemented. Use 'bfloat16' on CUDA or 'float32'."
        )
    return torch.autocast(device_type=profile.device, dtype=dtype)


def warmup_cosine(step: int, warmup_steps: int, total_steps: int) -> float:
    """Learning-rate multiplier in `[0, 1]`: linear warmup, then cosine decay to zero.

    `total_steps` spans the whole run, not one epoch.
    """
    if warmup_steps > 0 and step < warmup_steps:
        return (step + 1) / warmup_steps
    remaining = max(total_steps - warmup_steps, 1)
    progress = min((step - warmup_steps) / remaining, 1.0)
    return 0.5 * (1.0 + math.cos(math.pi * progress))


def apply_schedule(optimizer: torch.optim.Optimizer, scale: float) -> None:
    """Scale every parameter group from its **own** base learning rate.

    Each group carries `initial_lr`, set once by `build_optimizer`. Scaling from that preserves the
    ratio between the groups for the whole run, which is the only thing making `backbone_lr_mult`
    mean anything. Writing `peak_lr * scale` into every group instead would silently equalize the
    backbone and head rates at step 0, against a config that says otherwise, and nothing reports it.
    """
    for group in optimizer.param_groups:
        group["lr"] = group["initial_lr"] * scale


def centered_cosine(
    predicted: torch.Tensor,
    target: torch.Tensor,
    target_centroid: torch.Tensor,
    prediction_centroid: torch.Tensor,
) -> torch.Tensor:
    """Correlation between a prediction's deviation and its target's deviation.

    **Raw cosine against MIST embeddings is not a measure of alignment.** Measured on a 1k sample,
    two unrelated molecules already sit at cosine 0.517, and a model that ignored its input and
    always emitted the centroid would score 0.720. Centering removes that offset, so chance is zero
    and the number reads directly.

    **Each side is centered by its own mean, and that is load-bearing.** Subtracting the *target*
    centroid from both sides is correct only while the prediction lives at the target's scale. Arm
    B's `smooth_l1` pins the output norm near MIST's 22.3, so it does. Arm A's loss L2-normalizes
    both sides, so nothing constrains the head's output norm and `weight_decay` shrinks it
    unopposed: an oracle Arm A emitting unit-norm vectors would then score at chance, which is the
    shape of a clean negative, with every exit criterion passing.

    Both centroids come from the **training** split only. Computing either over the validation set
    would leak that set's own mean into its own metric.

    Args:
        predicted: A `(batch, dim)` tensor from the projection head.
        target: A `(batch, dim)` tensor of frozen MIST embeddings.
        target_centroid: The `(dim,)` mean training MIST embedding.
        prediction_centroid: The `(dim,)` mean training *prediction*, which depends on the weights
            and so is recomputed every epoch.

    Returns:
        A `(batch,)` tensor of centered cosine similarities.
    """
    return nn.functional.cosine_similarity(predicted - prediction_centroid, target - target_centroid, dim=-1)


@torch.no_grad()
def mean_prediction(
    model: AlignmentModel,
    loader: DataLoader,
    device: torch.device,
    cached: bool = False,
) -> torch.Tensor:
    """The mean projection over the **training** split, for `centered_cosine`.

    Recomputed each epoch because it is a function of the weights, and never taken over the split
    being scored. A dedicated forward pass, not a running mean accumulated during training, which
    would average over an epoch of changing weights and so be a second definition of the metric.

    Returns:
        A `(dim,)` tensor. Zeros for an empty loader.
    """
    was_training = model.training
    model.eval()

    total: torch.Tensor | None = None
    seen = 0
    for batch_inputs, _, _ in loader:
        predicted = predict(model, batch_inputs.to(device), cached)
        summed = predicted.sum(0)
        total = summed if total is None else total + summed
        seen += predicted.shape[0]

    model.train(was_training)
    if total is None or not seen:
        return torch.zeros(model.head.config.dim, device=device)
    return total / seen


@torch.no_grad()
def evaluate(
    model: AlignmentModel,
    objective: Objective,
    loader: DataLoader,
    device: torch.device,
    target_centroid: torch.Tensor,
    prediction_centroid: torch.Tensor,
    cached: bool = False,
) -> tuple[float, float, float]:
    """Score a loader without training.

    The cosines are reported beside the objective's own loss because they are comparable across
    arms: Arm A's sigmoid loss and Arm B's regression loss are not on the same scale. Both centroids
    come from the training split, whichever split is being scored.

    Returns:
        `(mean_loss, mean_cosine, mean_centered_cosine)`. All zero for an empty loader.
    """
    was_training = model.training
    model.eval()
    total_loss = 0.0
    total_cosine = 0.0
    total_centered = 0.0
    seen = 0

    for batch_inputs, batch_target, batch_keys in loader:
        inputs, target = batch_inputs.to(device), batch_target.to(device)
        predicted = predict(model, inputs, cached)
        count = inputs.shape[0]
        total_loss += objective(predicted, target, batch_keys).item() * count
        total_cosine += nn.functional.cosine_similarity(predicted, target, dim=-1).sum().item()
        total_centered += centered_cosine(predicted, target, target_centroid, prediction_centroid).sum().item()
        seen += count

    model.train(was_training)
    if not seen:
        return (0.0, 0.0, 0.0)
    return (total_loss / seen, total_cosine / seen, total_centered / seen)


def predict(model: AlignmentModel, batch: torch.Tensor, cached: bool) -> torch.Tensor:
    """Run the model on either raw pixels or precomputed backbone features.

    Equivalent while the backbone is frozen; caching only skips recomputing a constant. One helper
    rather than a branch per call site, which keeps both arms on the same code path (invariant 7).
    """
    return model.from_features(batch) if cached else model(batch)


def build_loader(
    dataset: AlignmentDataset,
    track: TrackConfig,
    profile: ProfileConfig,
    shuffle: bool,
    cached: bool = False,
) -> DataLoader:
    """Construct a dataloader.

    Batch size comes from the **track**, not the profile: Arm A's loss is computed over the in-batch
    logit matrix, so the batch size sets how many negatives each positive is scored against and is
    part of the experiment. See `OptimConfig.batch_size`.
    """
    # Worker processes decode and resize PNGs. With cached features a "load" is one index into a
    # resident tensor, so workers only add process startup per epoch and IPC per batch, enough to
    # make a cached 20K run slower than the live backbone it was meant to replace. The profile's
    # worker count still governs the pixel path, where it is the right knob.
    workers = 0 if cached else profile.num_workers
    return DataLoader(
        dataset,  # pyright: ignore[reportArgumentType] - Protocol satisfies Dataset structurally
        batch_size=track.optim.batch_size,
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=profile.pin_memory and not cached,
        # Dropped only while training, because a trailing batch of one gives Arm A a logit matrix
        # with no negatives, a different loss rather than a small one. Evaluation keeps every row:
        # discarding the tail would score the arms on slightly different sets.
        drop_last=shuffle,
    )


def centroid_view(dataset: AlignmentDataset, track: TrackConfig) -> AlignmentDataset:
    """The training rows the prediction centroid is estimated from.

    The whole split when `eval.centroid_sample` is unset, otherwise a deterministic subsample: a
    permutation seeded by the track's own seed, truncated. Both arms share that seed
    (`assert_comparable` requires it), so both center on the same depictions.

    Returns:
        The dataset, or a `Subset` view of it.
    """
    cap = track.eval.centroid_sample
    if cap is None or cap >= len(dataset):
        return dataset

    generator = torch.Generator().manual_seed(track.seed)
    indices = torch.randperm(len(dataset), generator=generator)[:cap].tolist()
    # Subset satisfies what build_loader and the centroid pass need (length and indexing); `rows`
    # and `targets` are read only off the full dataset.
    return cast("AlignmentDataset", Subset(dataset, indices))  # pyright: ignore[reportArgumentType]


def train(
    track: TrackConfig,
    profile: ProfileConfig,
    train_dataset: AlignmentDataset,
    valid_dataset: AlignmentDataset,
    out_dir: Path,
    on_epoch: Callable[[EpochResult], None] | None = None,
    cached: bool = False,
) -> RunResult:
    """Train a projection head to align depictions to frozen MIST embeddings.

    Args:
        track: The track config. Identical for both arms except the objective.
        profile: The hardware profile, for the device and the dataloader knobs.
        train_dataset: Training depictions.
        valid_dataset: Validation depictions, scaffold-disjoint from training.
        out_dir: Where checkpoints and TensorBoard logs are written.
        on_epoch: Called with each `EpochResult` as it completes. Progress reporting belongs to the
            caller, since `src/` does not print.
        cached: Whether the datasets yield precomputed backbone features rather than pixels.
    """
    # Seeded from the track, so the two arms see the same initialization and shuffle order. A seed
    # difference between arms would be invisible and would make the comparison one of seeds
    # (invariant 7).
    torch.manual_seed(track.seed)

    device = resolve_device(profile)
    model = AlignmentModel(track.vision_tower, track.projection, target_dim=track.text_tower.embed_dim).to(device)
    # Memory and speed only, so the profile drives both, and both are no-ops while the backbone is
    # frozen. The optimizer is built after these, so it sees the final parameter objects.
    model.set_grad_checkpointing(profile.gradient_checkpointing)
    if profile.compile:
        model = cast("AlignmentModel", torch.compile(model))
    objective = build_objective(track).to(device)
    optimizer = build_optimizer(track, model, objective)

    train_loader = build_loader(train_dataset, track, profile, shuffle=True, cached=cached)
    valid_loader = build_loader(valid_dataset, track, profile, shuffle=False, cached=cached)

    # Training-split target centroid, taken from the cache rather than by iterating the loader: a
    # molecule's target does not depend on which depiction of it was drawn. The matching
    # *prediction* centroid is a function of the weights, so it is recomputed in the epoch loop.
    target_centroid = train_dataset.targets.stack([row.inchikey for row in train_dataset.rows]).mean(0).to(device)
    # Unshuffled, undropped view of the training split, for that centroid only, capped by
    # `eval.centroid_sample`. See `centroid_view`.
    centroid_loader = build_loader(centroid_view(train_dataset, track), track, profile, shuffle=False, cached=cached)

    total_steps = max(len(train_loader) * track.optim.epochs, 1)
    warmup_steps = round(track.optim.warmup_frac * total_steps)

    out_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(out_dir / "tensorboard"))
    checkpoint_path = out_dir / "checkpoint.pt"
    best_path = out_dir / "best.pt"

    results: list[EpochResult] = []
    best_score = -math.inf
    step = 0

    try:
        for epoch in range(track.optim.epochs):
            model.train()
            running = 0.0
            seen = 0

            for batch_inputs, batch_target, batch_keys in train_loader:
                inputs, target = batch_inputs.to(device), batch_target.to(device)

                scale = warmup_cosine(step, warmup_steps, total_steps)
                apply_schedule(optimizer, scale)

                # Forward in the profile's dtype, loss in fp32. See `amp_context`.
                with amp_context(profile):
                    predicted = predict(model, inputs, cached)
                loss = objective(predicted.float(), target, batch_keys)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

                count = inputs.shape[0]
                running += loss.item() * count
                seen += count
                writer.add_scalar("train/loss_step", loss.item(), step)
                # Logged per group: under a trainable backbone the two differ by `backbone_lr_mult`,
                # and a single "train/lr" trace shows only the head's rate while reading as the
                # whole schedule.
                writer.add_scalar("train/lr", optimizer.param_groups[0]["lr"], step)
                if track.optim.backbone_lr_mult != 1.0:
                    writer.add_scalar("train/lr_backbone", optimizer.param_groups[1]["lr"], step)
                # Whatever the objective learns, traced. For Arm A that is the temperature and bias:
                # a temperature that never moves and one that runs away look identical in the loss
                # and nowhere else. Arm B has no such parameters, so this needs no per-arm branch.
                for parameter_name, parameter in objective.named_parameters():
                    writer.add_scalar(f"objective/{parameter_name}", parameter.item(), step)
                step += 1

            train_loss = running / max(seen, 1)
            prediction_centroid = mean_prediction(model, centroid_loader, device, cached)
            valid_loss, valid_cosine, valid_centered = evaluate(
                model, objective, valid_loader, device, target_centroid, prediction_centroid, cached
            )

            writer.add_scalar("train/loss", train_loss, epoch)
            writer.add_scalar("valid/loss", valid_loss, epoch)
            writer.add_scalar("valid/cosine", valid_cosine, epoch)
            writer.add_scalar("valid/centered_cosine", valid_centered, epoch)

            result = EpochResult(
                epoch=epoch,
                train_loss=train_loss,
                valid_loss=valid_loss,
                valid_cosine=valid_cosine,
                valid_centered_cosine=valid_centered,
                steps=step,
            )
            results.append(result)
            if on_epoch is not None:
                on_epoch(result)

            save(checkpoint_path, track, model, objective, epoch=epoch + 1, step=step, optimizer=optimizer)

            # Saved without optimizer state: this checkpoint is for evaluation, and resuming from it
            # would restart Adam's moments anyway.
            score = getattr(result, SELECTION_METRIC)
            if score > best_score:
                best_score = score
                save(best_path, track, model, objective, epoch=epoch + 1, step=step)
    finally:
        writer.close()

    model.eval()
    return RunResult(
        epochs=tuple(results),
        checkpoint=checkpoint_path,
        best_checkpoint=best_path,
        model=model,
        objective=objective,
    )
