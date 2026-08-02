"""Saving and reloading training state.

The property that matters is **round-trip equality of outputs**: a reloaded model must be the same
function of pixels as the model that saved it. One that restores weights but loses, say, the
objective's learned temperature would train and evaluate slightly differently, and nothing would
report it.

The frozen part of the backbone is deliberately **not** stored: 21M parameters byte-identical to the
public checkpoint, so writing it every epoch would make every checkpoint ~85 MB to preserve nothing.
Stored instead is the track config that names it, from which `load` reconstructs the backbone. A
checkpoint is therefore only meaningful together with the timm weights it names, recorded in the
file rather than assumed.

**Whatever does move in the backbone is stored** (v2: LoRA adapters, or the unfrozen top blocks and
final norm). The v1 layout stored `model.head` alone, complete while the backbone was frozen and
silently partial the moment it was not: the file would still load, the model would still run, and be
a different function of pixels than the one that trained. That is precisely the failure round-trip
equality exists to catch, so the layout version is bumped rather than extended in place.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from pydantic import TypeAdapter
from torch import nn

from mdalign.align.objectives import Objective, build_objective
from mdalign.config.models import TrackConfig, effective_lr
from mdalign.towers.vision import AlignmentModel

_TRACK_ADAPTER: TypeAdapter[TrackConfig] = TypeAdapter(TrackConfig)

# Bumped whenever the stored layout changes in a way that would make an older
# file load into a subtly different state rather than fail.
#
# 1 -> 2 at v2: added `backbone`, the trainable backbone tensors. A version-1 file
# is a frozen run and could in principle be read as one with an empty backbone
# dict, but v1 runs are reproducible from a committed track plus profile plus
# `uv.lock`: refusing is cheap, and silently reading a partial file is not.
CHECKPOINT_VERSION = 2


@dataclass
class TrainingState:
    """Everything needed to resume or to reproduce a model's outputs."""

    track: Any
    model: AlignmentModel
    objective: Objective
    epoch: int
    step: int


def save(
    path: Path,
    track: Any,
    model: AlignmentModel,
    objective: Objective,
    epoch: int,
    step: int,
    optimizer: torch.optim.Optimizer | None = None,
) -> None:
    """Write a checkpoint.

    Args:
        path: Destination. Parent directories are created.
        track: The loaded track config, stored so the model can be rebuilt.
        model: The alignment model. The head, plus whatever in the backbone
            trains. Under `projection_only` the backbone entry is empty.
        objective: The objective, stored because Arm A's parameters are learned.
        epoch: Completed epochs.
        step: Completed optimizer steps.
        optimizer: Optimizer state, for resuming. Omitted for eval-only
            checkpoints, which do not need it and are much smaller.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "version": CHECKPOINT_VERSION,
            "track": track.model_dump(mode="json"),
            "head": model.head.state_dict(),
            "backbone": model.trainable_backbone_state(),
            "objective": objective.state_dict(),
            "epoch": epoch,
            "step": step,
            "optimizer": None if optimizer is None else optimizer.state_dict(),
        },
        path,
    )


def load(path: Path, device: torch.device | None = None) -> TrainingState:
    """Read a checkpoint and rebuild the model it describes.

    Raises:
        ValueError: If the file was written by an incompatible version.
    """
    # weights_only=False: the payload holds the track config as plain dicts alongside tensors. The
    # file is a local build artifact, not untrusted input.
    payload = torch.load(path, map_location=device or "cpu", weights_only=False)

    version = payload.get("version")
    if version != CHECKPOINT_VERSION:
        raise ValueError(f"{path} is checkpoint version {version}, this build writes {CHECKPOINT_VERSION}")

    track = _TRACK_ADAPTER.validate_python(payload["track"])
    model = AlignmentModel(track.vision_tower, track.projection, target_dim=track.text_tower.embed_dim)
    model.head.load_state_dict(payload["head"])
    model.load_trainable_backbone_state(payload["backbone"])

    objective = build_objective(track)
    objective.load_state_dict(payload["objective"])

    if device is not None:
        model.to(device)
        objective.to(device)
    model.eval()

    return TrainingState(track=track, model=model, objective=objective, epoch=payload["epoch"], step=payload["step"])


def restore_optimizer(path: Path, optimizer: torch.optim.Optimizer) -> None:
    """Load optimizer state from a checkpoint into an existing optimizer.

    Raises:
        ValueError: If the checkpoint was saved without optimizer state.
    """
    payload = torch.load(path, map_location="cpu", weights_only=False)
    state = payload.get("optimizer")
    if state is None:
        raise ValueError(f"{path} was saved without optimizer state and cannot resume training")
    optimizer.load_state_dict(state)


def build_optimizer(track: Any, model: AlignmentModel, objective: nn.Module) -> torch.optim.Optimizer:
    """Construct the optimizer over everything that trains.

    Three parameter groups, each carrying its own base learning rate in `lr` and a copy in
    `initial_lr`. The schedule scales from `initial_lr`, so the ratios between groups survive every
    step; one rate across all groups would flatten them back together and report nothing. See
    `mdalign.align.train.apply_schedule`.

    1. **The head**, at the track's effective learning rate.
    2. **The trainable backbone**, at `backbone_lr_mult` times that. Empty under `projection_only`,
       so the split is a provable no-op on the v1 path, and the multiplier is validated to be 1.0
       there anyway.
    3. **The objective**, at the head's rate and **no weight decay**. Decoupled decay would pull Arm
       A's `logit_bias` from -10 toward 0, the prior "every pair is equally likely to match", and
       its `logit_scale` toward a temperature of 1. Neither is a regularization target: they are
       calibration parameters the loss is meant to set, and every reference CLIP and SigLIP
       implementation excludes them. Arm B contributes no objective parameters, so this group is
       empty for it.

    Every rate derives from `track.optim`, which `assert_comparable` requires the arms to share, so
    neither can be given a schedule the other did not get (invariant 7).

    Returns:
        An AdamW optimizer over the trainable parameters.
    """
    # Scaled by batch size when the track asks for it, so a batch sweep is not secretly a step-count
    # sweep. See `effective_lr`.
    head_lr = effective_lr(track.optim)
    backbone_lr = head_lr * track.optim.backbone_lr_mult

    groups = [
        {"params": model.head_parameters(), "weight_decay": track.optim.weight_decay, "lr": head_lr},
        {"params": model.backbone_parameters(), "weight_decay": track.optim.weight_decay, "lr": backbone_lr},
        {"params": [p for p in objective.parameters() if p.requires_grad], "weight_decay": 0.0, "lr": head_lr},
    ]
    for group in groups:
        group["initial_lr"] = group["lr"]

    return torch.optim.AdamW(groups, lr=head_lr, weight_decay=track.optim.weight_decay)
