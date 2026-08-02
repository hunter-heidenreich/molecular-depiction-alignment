"""Alignment objectives.

The objective is the **only** thing that differs between the two arms (invariant 7): the loop, the
data, the model, and the eval are shared code, and an arm is a choice of `Objective`. Arm A needs
one extra thing from that interface, the batch's InChIKeys, for the label matrix `positive_mask`
builds.
"""

import math
from collections.abc import Sequence
from typing import Any, cast

import torch
from torch import nn

from mdalign.config.models import PredictiveLossConfig, SiglipLossConfig


class Objective(nn.Module):
    """How predicted embeddings are scored against frozen MIST targets.

    A module rather than a function because Arm A carries learnable temperature and bias parameters
    to checkpoint and optimize alongside the projection head.
    """

    def forward(self, predicted: torch.Tensor, target: torch.Tensor, keys: Sequence[str]) -> torch.Tensor:
        """Score a batch of `(batch, dim)` predictions against frozen `(batch, dim)` MIST targets.

        `keys` carries the batch's InChIKeys in row order. Arm A needs them to tell a genuine
        negative from a second depiction of the same molecule; Arm B ignores them. In the shared
        signature so the loop has no per-arm branch.

        Returns:
            A scalar loss.
        """
        raise NotImplementedError


class PredictiveObjective(Objective):
    """Arm B. Regress the frozen MIST embedding directly, with no negatives.

    `cosine` and `smooth_l1` are different targets, not two spellings of one: the first normalizes
    both sides and scores direction only, the second scores the vector including its magnitude.
    """

    def __init__(self, config: PredictiveLossConfig) -> None:
        """Build the objective."""
        super().__init__()
        self.config = config

    def forward(
        self,
        predicted: torch.Tensor,
        target: torch.Tensor,
        keys: Sequence[str] | None = None,
    ) -> torch.Tensor:
        """Score a batch. See `Objective.forward`.

        `keys` is accepted and ignored: this loss is per-row, so batch composition cannot affect it.
        """
        if self.config.kind == "cosine":
            similarity = nn.functional.cosine_similarity(predicted, target, dim=-1)
            return (1.0 - similarity).mean()
        return nn.functional.smooth_l1_loss(predicted, target, beta=self.config.beta)


def positive_mask(keys: Sequence[str], device: torch.device) -> torch.Tensor:
    """Build SigLIP's `+1` / `-1` label matrix from molecular identity, not from batch position.

    The manifest holds several depictions per molecule and batches shuffle over depictions, so two
    rows of one batch routinely carry the same molecule and a byte-identical MIST target. Labelling
    those off-diagonal pairs negative asks the objective to push a vector away from itself. The
    error is systematic, grows with batch size, and Arm B is structurally immune to it, so left in
    place it would surface as "contrastive transfers worse" and be believed.

    Returns:
        A `(batch, batch)` tensor of `+1` where two rows are the same molecule and `-1` elsewhere.
        The diagonal is `+1` by construction.
    """
    numbered: dict[str, int] = {}
    identity = torch.tensor([numbered.setdefault(key, len(numbered)) for key in keys], device=device)
    same = identity[:, None] == identity[None, :]
    return torch.where(same, 1.0, -1.0)


# A batch of one holds no pairs, so the prior the bias encodes is undefined below this.
MIN_BATCH_FOR_A_PRIOR = 2


def default_logit_bias(batch_size: int) -> float:
    """The log-odds that a uniformly drawn in-batch pair is a match.

    `log(1 / (B - 1))`, which is what the SigLIP paper's `-10` *is*: at its batch of 16,384,
    `log(1/16383) = -9.70`. Carrying that constant to another batch size ships a prior calibrated
    for a different experiment. At batch 256 the correct value is -5.54, not -10.

    Raises:
        ValueError: If `batch_size < 2`, where a batch holds no negative pairs and the prior is
            undefined.
    """
    if batch_size < MIN_BATCH_FOR_A_PRIOR:
        raise ValueError(f"batch_size={batch_size} holds no negative pairs, so the bias prior is undefined")
    return math.log(1.0 / (batch_size - 1))


class SiglipObjective(Objective):
    """Arm A. Sigmoid pairwise contrastive alignment.

    Follows the SigLIP paper's loss with two departures. **The target side is frozen and
    precomputed**: MIST is frozen (invariant 3) and only a 197K-parameter head on the image side
    moves, so the logit matrix is reshaped from one side, though the loss is still computed over the
    full matrix. **The label matrix comes from InChIKey, not position**, per `positive_mask`.

    Known and deliberately not worked around: MIST's embeddings sit in a narrow cone (unrelated
    molecules at cosine 0.517), so the logits span a narrow range the learnable temperature has to
    stretch. Centering the targets would widen it, and centering Arm A alone would move a difference
    out of the objective and into the data (invariant 7).
    """

    def __init__(self, config: SiglipLossConfig, batch_size: int) -> None:
        """Build the objective.

        Args:
            config: The track's loss block. `logit_scale_init` is in **log space**, per the paper:
                the committed 2.3026 is log(10), so temperature starts at 10.
            batch_size: Used to derive the bias when `logit_bias_init` is null. The bias is a prior
                on how often a uniformly drawn pair matches, so it cannot be constant across batch
                sizes.

        Raises:
            ValueError: If the batch size is too small to define the prior.
        """
        super().__init__()
        self.config = config
        scale = torch.tensor(config.logit_scale_init)
        bias = torch.tensor(
            default_logit_bias(batch_size) if config.logit_bias_init is None else config.logit_bias_init
        )
        if config.learnable:
            self.logit_scale = nn.Parameter(scale)
            self.logit_bias = nn.Parameter(bias)
        else:
            # Buffers, not plain attributes, so a frozen temperature still moves with `.to(device)`
            # and still round-trips through the checkpoint's `state_dict`.
            self.register_buffer("logit_scale", scale)
            self.register_buffer("logit_bias", bias)

    def forward(self, predicted: torch.Tensor, target: torch.Tensor, keys: Sequence[str]) -> torch.Tensor:
        """Score a batch. See `Objective.forward`.

        Raises:
            ValueError: If `keys` does not describe every row. A short or mismatched key list would
                silently mislabel the matrix.
        """
        if len(keys) != predicted.shape[0]:
            raise ValueError(f"keys describes {len(keys)} rows but the batch has {predicted.shape[0]}")

        # nn.Module.__getattr__ is typed `Tensor | Module`, so these need a cast to be tensors.
        scale = cast("torch.Tensor", self.logit_scale)
        bias = cast("torch.Tensor", self.logit_bias)

        logits = (
            nn.functional.normalize(predicted, dim=-1) @ nn.functional.normalize(target, dim=-1).T
        ) * scale.exp() + bias
        labels = positive_mask(keys, logits.device)

        # The paper's normalization: summed over the matrix, divided by the batch size. Dividing by
        # batch**2 would shrink the loss as the batch grows and silently rescale the learning rate.
        return -nn.functional.logsigmoid(labels * logits).sum() / logits.shape[0]


def build_objective(track: Any) -> Objective:
    """Construct the objective a track asks for.

    Raises:
        ValueError: If the track names an objective with no implementation.
    """
    if track.objective == "predictive":
        return PredictiveObjective(track.loss)
    if track.objective == "siglip":
        return SiglipObjective(track.loss, track.optim.batch_size)
    raise ValueError(f"no objective is implemented for {track.objective!r}")
