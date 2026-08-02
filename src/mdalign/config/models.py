"""Pydantic models for tracks and profiles.

A **track** is the experiment: which arm, which loss, which hyperparameters. A **profile** is the
machine: device, batch size, workers. A track must run unchanged on a Mac and a rented A100, so a
parameter that changes to move machines belongs in the profile.

Every model is `extra="forbid"` and `frozen=True`: a typo is a startup error, not a silently ignored
key, and the config loaded is the config that ran.

Three fields are typed narrowly enough that the type system enforces an invariant:

- `TextTowerConfig.pooling` admits only `"cls"` (invariant 3).
- `TextTowerConfig.frozen` admits only `True` (invariant 3).
- `TrackConfig` is a discriminated union on `objective`, so an Arm A loss block under `objective:
  predictive` fails to load rather than being ignored.
"""

import math
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

# `model_id` collides with Pydantic's protected `model_` namespace. The name comes from the config
# files, so the namespace guard is dropped rather than the name.
_STRICT = ConfigDict(extra="forbid", frozen=True, protected_namespaces=())


class _Strict(BaseModel):
    """Base for every config model: no unknown keys, no mutation after load."""

    model_config = _STRICT


class TextTowerConfig(_Strict):
    """The frozen MIST tower.

    `pooling` and `frozen` are single-valued on purpose: re-pooling or unfreezing the target both
    arms align to would change what they are compared against (invariant 3).
    """

    model_id: str
    pooling: Literal["cls"]
    frozen: Literal[True]
    embed_dim: int = Field(gt=0)
    # Subtract the training-split target centroid before alignment. It changes what BOTH arms align
    # to, so it is in COMPARABLE_FIELDS and must match across arms (invariant 7).
    center_target: bool = False


class VisionTowerConfig(_Strict):
    """The DINOv2 backbone and how much of it moves.

    `trainable` selects the capacity dial: LoRA keeps the public weights byte-identical, while
    `top_blocks` gives full-rank updates.

    Per-mode fields are validated to be present only for their own mode, since a `lora_rank` under
    `trainable: top_blocks` would otherwise be silently ignored.
    """

    model_id: str
    embed_dim: int = Field(gt=0)
    image_size: int = Field(gt=0)
    trainable: Literal["projection_only", "lora", "top_blocks"]
    # `lora_alpha / lora_rank` is the multiplier applied to the adapter's output, so alpha is held
    # fixed while rank is swept without also changing the effective step size.
    lora_rank: int | None = Field(default=None, gt=0)
    lora_alpha: float | None = Field(default=None, gt=0)
    # How many transformer blocks, counted from the top, are unfrozen.
    top_blocks: int | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def _check_mode_fields(self) -> "VisionTowerConfig":
        """Require exactly the fields the chosen mode uses, and no others."""
        required: dict[str, tuple[str, ...]] = {
            "projection_only": (),
            "lora": ("lora_rank", "lora_alpha"),
            "top_blocks": ("top_blocks",),
        }
        wanted = required[self.trainable]
        for field in wanted:
            if getattr(self, field) is None:
                raise ValueError(f"vision_tower.trainable={self.trainable!r} requires {field}")
        for field in ("lora_rank", "lora_alpha", "top_blocks"):
            if field not in wanted and getattr(self, field) is not None:
                raise ValueError(f"vision_tower.{field} is set but trainable={self.trainable!r} does not use it")
        return self


class ProjectionConfig(_Strict):
    """The head that maps vision features into MIST's space.

    `hidden_dim: null` is a single linear layer, the plain reading of "train only a projection head"
    in the pre-registered result.
    """

    dim: int = Field(gt=0)
    hidden_dim: int | None = Field(default=None, gt=0)
    dropout: float = Field(default=0.0, ge=0.0, lt=1.0)


class OptimConfig(_Strict):
    """Optimizer, schedule, and batch size. Identical across arms (invariant 7).

    `batch_size` is here, not in the profile, because Arm A's loss is computed over the in-batch
    logit matrix: the number of negatives is a condition, not a memory setting, and in the profile
    one `arm_a_siglip.yaml` would silently be a different experiment on a Mac than on the A100. Arm
    B is indifferent, but one loop cannot batch two ways (invariant 7).

    `lr_ref_batch` makes a batch-size sweep mean something. At fixed epochs a larger batch is
    proportionally fewer optimizer steps, so sweeping batch against a pinned `lr` mostly measures
    "fewer steps is worse". `effective_lr` then scales `lr` by `sqrt(batch_size / lr_ref_batch)`.

    `warmup_frac` is a **fraction of the run**, not an absolute step count: total steps depend on
    the dataset size, so a fixed count is a 5% warmup on one run and a 50% warmup on another.
    """

    lr: float = Field(gt=0)
    weight_decay: float = Field(ge=0)
    epochs: int = Field(gt=0)
    warmup_frac: float = Field(ge=0.0, lt=0.5)
    batch_size: int = Field(gt=0)
    lr_ref_batch: int | None = Field(default=None, gt=0)
    # The backbone's learning rate, as a multiple of the head's.
    #
    # **One scalar, not a per-arm schedule, and that is invariant 7 doing work.** Layerwise decay, a
    # separate backbone warmup, or gradient accumulation for Arm A's negative pool would each hand a
    # tuning budget to the batch- and schedule-sensitive arm. It lives in OptimConfig, which
    # `assert_comparable` requires the arms to share.
    backbone_lr_mult: float = Field(default=1.0, gt=0)


def effective_lr(optim: OptimConfig) -> float:
    """The learning rate a run actually uses, after batch-size scaling.

    `lr * sqrt(batch_size / lr_ref_batch)`, the square-root scaling rule, or `lr` unchanged when
    `lr_ref_batch` is unset.

    **A heuristic, and the batch sweep verifies it rather than assuming it**: at one batch size the
    sweep runs a small multiplier sweep around the predicted rate, for **both** arms. If the optimum
    is not near a multiplier of 1.0, the rule is wrong for this setup and the sweep's other points
    inherit that error.
    """
    if optim.lr_ref_batch is None:
        return optim.lr
    return optim.lr * math.sqrt(optim.batch_size / optim.lr_ref_batch)


class EvalConfig(_Strict):
    """How the shared metric is estimated. Identical across arms (invariant 7).

    `centroid_sample` caps how many training depictions the **prediction centroid** is estimated
    from; `null` uses the whole training split. The centroid is a function of the weights, so it is
    recomputed each epoch, which with a **trainable** backbone is a full ViT forward over the split.

    Subsampling **changes how a reported metric is computed**, so it is a track parameter, not a
    profile one: the Mac and the A100 must estimate the metric the same way, and so must the arms.
    The sample is a permutation seeded by the track's seed, which `assert_comparable` requires the
    arms to share, so both arms center on the same depictions.
    """

    centroid_sample: int | None = Field(default=None, gt=0)


class SiglipLossConfig(_Strict):
    """Arm A. Initialization follows the SigLIP paper, with one departure.

    `logit_bias_init: null` derives the bias from the batch size as `log(1/(B-1))`, the log-odds of
    a uniformly drawn pair being a match. The paper's constant -10 is that quantity at **its** batch
    of 16,384, so carrying the constant to a different batch ships an init calibrated for a regime
    the run is not in. A float pins a chosen value instead.
    """

    logit_scale_init: float
    logit_bias_init: float | None = None
    learnable: bool


class PredictiveLossConfig(_Strict):
    """Arm B. Regression onto the frozen MIST vector, no negatives."""

    kind: Literal["smooth_l1", "cosine"]
    beta: float = Field(default=1.0, gt=0)


class _TrackBase(_Strict):
    """Everything both arms must share.

    Invariant 7 says the arms differ only in the objective, enforced by `assert_comparable`, which
    compares exactly this set of fields.
    """

    name: str
    text_tower: TextTowerConfig
    vision_tower: VisionTowerConfig
    projection: ProjectionConfig
    optim: OptimConfig
    eval: EvalConfig = Field(default_factory=EvalConfig)
    seed: int

    @model_validator(mode="after")
    def _check_backbone_lr(self) -> "_TrackBase":
        """Reject `backbone_lr_mult` under `projection_only`, where no parameter group gets it."""
        if self.vision_tower.trainable == "projection_only" and self.optim.backbone_lr_mult != 1.0:
            raise ValueError(
                f"optim.backbone_lr_mult={self.optim.backbone_lr_mult} has no effect under "
                "vision_tower.trainable='projection_only': no backbone parameter trains"
            )
        return self


class SiglipTrack(_TrackBase):
    """Arm A: sigmoid pairwise contrastive alignment."""

    objective: Literal["siglip"]
    loss: SiglipLossConfig


class PredictiveTrack(_TrackBase):
    """Arm B: predictive latent regression."""

    objective: Literal["predictive"]
    loss: PredictiveLossConfig


TrackConfig = Annotated[SiglipTrack | PredictiveTrack, Field(discriminator="objective")]
"""A loaded track. Discriminated on `objective`, so the loss block must match the arm."""


class ProfileConfig(_Strict):
    """The machine. Nothing here may change the experiment.

    `batch_size` is the **precompute** batch, used by `20_precompute_mist.py` and
    `21_precompute_vision.py`, a pure memory knob: the towers are frozen, so their output does not
    depend on chunking. The training batch size is the separate `track.optim.batch_size`.

    `max_molecules` caps the dataset for the bounded local loop; `null` means all of it. It is here
    because it exists so a Mac can exercise the full pipeline, not to define a condition compared.
    """

    name: str
    device: Literal["cuda", "mps", "cpu"]
    dtype: Literal["float32", "bfloat16", "float16"]
    batch_size: int = Field(gt=0)
    num_workers: int = Field(ge=0)
    pin_memory: bool
    gradient_checkpointing: bool
    compile: bool
    max_molecules: int | None = Field(default=None, gt=0)
