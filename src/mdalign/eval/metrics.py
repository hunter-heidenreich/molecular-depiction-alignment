"""Scoring a split, in metrics both arms can be read in.

Arm A's sigmoid loss and Arm B's regression loss are not on the same scale, so the comparison rests
on centered cosine and retrieval, which do not know which objective produced the embeddings.

**The test split is scored here, not in the training loop**, so `train` never sees it.

Two choices, both invisible if made differently:

1. **Everything is centered, each side by its own training-split mean**, including retrieval. Raw
   cosine against MIST is no measure of alignment: unrelated molecules sit at 0.517 and a constant
   predictor scores 0.720. Centering both sides by the *target's* mean reads chance for a correct
   prediction at the wrong scale. See `train.centered_cosine`.
2. **Retrieval is computed over the whole split at once**, not within batches. An in-batch recall
   depends on the batch size, a track parameter that could differ between experiments; a whole-split
   recall depends only on the split, and gets harder as the split grows.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import nn

from mdalign.align.objectives import Objective
from mdalign.align.train import (
    AlignmentDataset,
    build_loader,
    centered_cosine,
    centroid_view,
    mean_prediction,
    predict,
)
from mdalign.config.models import ProfileConfig, TrackConfig
from mdalign.towers.vision import AlignmentModel

# 1 is the headline; 5 shows whether a miss was close.
RECALL_DEPTHS = (1, 5)

# Queries scored against the gallery at once. Peak allocation is `RETRIEVAL_CHUNK * len(gallery)`
# floats, about 0.8 GB at a 100,000-molecule gallery; the unchunked matrix at 1M scale is 80 GB.
RETRIEVAL_CHUNK = 2048


@dataclass(frozen=True)
class SplitScores:
    """What one split scored, for one arm."""

    depictions: int
    molecules: int
    loss: float
    cosine: float
    centered_cosine: float
    recall_at_1: float
    recall_at_5: float

    @property
    def chance_recall_at_1(self) -> float:
        """Recall@1 a model with no information would reach.

        Reported alongside the measured value because it depends on split size, so a recall is not
        comparable across splits without it.
        """
        return 1.0 / self.molecules if self.molecules else 0.0


@dataclass(frozen=True)
class Centroids:
    """The two training-split means `centered_cosine` is defined against.

    Both come from the **training** split. Centering a held-out set by its own mean would leak that
    set's geometry into its own metric.
    """

    target: torch.Tensor
    prediction: torch.Tensor


def training_centroids(
    model: AlignmentModel,
    dataset: AlignmentDataset,
    track: TrackConfig,
    profile: ProfileConfig,
    device: torch.device,
    cached: bool = False,
) -> Centroids:
    """Compute both training centroids for a loaded model, `dataset` being the **training** split.

    Uncapped: every training row enters both centroids. See `centroids_for` for the capped version.
    """
    target = dataset.targets.stack([row.inchikey for row in dataset.rows]).mean(0).to(device)
    loader = build_loader(dataset, track, profile, shuffle=False, cached=cached)
    return Centroids(target=target, prediction=mean_prediction(model, loader, device, cached))


def centroids_for(
    model: AlignmentModel,
    train_dataset: AlignmentDataset,
    track: TrackConfig,
    profile: ProfileConfig,
    device: torch.device,
    cached: bool = False,
) -> Centroids:
    """Training centroids over the **training** split, honouring the track's `eval.centroid_sample`.

    The split of labour matches the training loop exactly, and is not symmetric. The **target**
    centroid is a lookup into the embedding cache, so it is free and always uses every row. The
    **prediction** centroid is a function of the weights and costs a forward pass, so it is the only
    one the cap applies to. With the cap at 50,000 the estimate of a `projection.dim`-wide mean sits
    far below the seed noise the comparison already carries.

    Prefer this to `training_centroids` on the live-pixel path, where a full pass over 1.6M training
    depictions per checkpoint is real money. `training_centroids` cannot be handed a capped view:
    the view is a `torch.utils.data.Subset`, which has no `.targets` attribute to read the target
    centroid from.
    """
    target = train_dataset.targets.stack([row.inchikey for row in train_dataset.rows]).mean(0).to(device)
    loader = build_loader(centroid_view(train_dataset, track), track, profile, shuffle=False, cached=cached)
    return Centroids(target=target, prediction=mean_prediction(model, loader, device, cached))


@dataclass(frozen=True)
class Projections:
    """A whole split, projected, with its loss accumulated batch by batch."""

    predicted: torch.Tensor
    target: torch.Tensor
    keys: list[str]
    loss: float


@torch.no_grad()
def project_split(
    model: AlignmentModel,
    objective: Objective,
    dataset: AlignmentDataset,
    track: TrackConfig,
    profile: ProfileConfig,
    device: torch.device,
    cached: bool = False,
) -> Projections:
    """Run a whole split through the model and collect the results.

    The loss is accumulated **per batch, at the track's batch size**, not computed once over the
    whole split. For Arm B the two agree; for Arm A they do not, because its loss is over the
    in-batch logit matrix, and a whole-split matrix would score every depiction against thousands of
    negatives instead of 255, which is not the quantity training minimized.

    Returns:
        Projections aligned row for row with `keys`, one InChIKey per depiction, so a molecule with
        several depictions appears several times.
    """
    model.eval()
    loader = build_loader(dataset, track, profile, shuffle=False, cached=cached)

    predictions: list[torch.Tensor] = []
    targets: list[torch.Tensor] = []
    keys: list[str] = []
    total_loss = 0.0
    for batch_inputs, batch_target, batch_keys in loader:
        predicted = predict(model, batch_inputs.to(device), cached)
        target = batch_target.to(device)
        predictions.append(predicted)
        targets.append(target)
        keys.extend(batch_keys)
        total_loss += objective(predicted, target, batch_keys).item() * len(batch_keys)

    if not predictions:
        empty = torch.zeros((0, track.projection.dim), device=device)
        return Projections(predicted=empty, target=empty, keys=[], loss=0.0)
    return Projections(
        predicted=torch.cat(predictions),
        target=torch.cat(targets),
        keys=keys,
        loss=total_loss / len(keys),
    )


def retrieval(
    predicted: torch.Tensor,
    keys: Sequence[str],
    gallery: torch.Tensor,
    gallery_keys: Sequence[str],
    centroids: Centroids,
    depths: Sequence[int] = RECALL_DEPTHS,
) -> dict[int, float]:
    """Rank each depiction's projection against every molecule in the split.

    **In-distribution, with random distractors**, so it must not be quoted as the retrieval result:
    invariant 5 requires at-least-90%-Tanimoto distractors for the headline number, which the
    hard-distractor script owns. This one is a cheap arm-comparable signal expected near ceiling.

    Args:
        predicted: A `(depictions, dim)` tensor of projections.
        keys: One InChIKey per row of `predicted`.
        gallery: A `(molecules, dim)` tensor of MIST embeddings.
        gallery_keys: One InChIKey per row of `gallery`, all distinct.
        centroids: The training centroids. Each side is centered by its own, never by the target's
            mean: that drives a scale-free prediction toward a constant, and ranking by a constant
            is chance. See `centered_cosine`.
        depths: The `k` values to report.

    Raises:
        KeyError: If a depiction's molecule is not in the gallery, which would make its rank
            undefined and silently depress recall.
    """
    if not len(keys):
        return dict.fromkeys(depths, 0.0)

    row_of = {key: row for row, key in enumerate(gallery_keys)}
    missing = [key for key in keys if key not in row_of]
    if missing:
        raise KeyError(f"{len(missing)} depictions have no gallery entry, first: {missing[0]}")

    queries = nn.functional.normalize(predicted - centroids.prediction, dim=-1)
    candidates = nn.functional.normalize(gallery - centroids.target, dim=-1)
    correct = torch.tensor([row_of[key] for key in keys], device=queries.device)

    # Chunked over queries: the full similarity matrix is not storable at this project's scales.
    # Only each query's rank survives the chunk, one integer per depiction.
    ranks: list[torch.Tensor] = []
    for start in range(0, queries.shape[0], RETRIEVAL_CHUNK):
        chunk = queries[start : start + RETRIEVAL_CHUNK]
        similarity = chunk @ candidates.T
        correct_score = similarity.gather(1, correct[start : start + RETRIEVAL_CHUNK, None])
        # Rank as "how many candidates beat the right answer". Strictly greater, so an exact tie
        # does not count against it: counting ties as beats would understate recall for a model
        # whose outputs collapsed.
        ranks.append((similarity > correct_score).sum(dim=1))

    rank = torch.cat(ranks)
    return {depth: (rank < depth).float().mean().item() for depth in depths}


def score_split(
    model: AlignmentModel,
    objective: Objective,
    dataset: AlignmentDataset,
    track: TrackConfig,
    profile: ProfileConfig,
    device: torch.device,
    centroids: Centroids,
    cached: bool = False,
) -> SplitScores:
    """Score one split for one arm.

    `centroids` must be the **training** centroids. The reported loss is the arm's own objective,
    not comparable across arms, and is a within-arm sanity number only.
    """
    run = project_split(model, objective, dataset, track, profile, device, cached)
    if not run.keys:
        return SplitScores(0, 0, 0.0, 0.0, 0.0, 0.0, 0.0)

    molecules = sorted({row.inchikey for row in dataset.rows})
    gallery = dataset.targets.stack(molecules).to(device)
    recall = retrieval(run.predicted, run.keys, gallery, molecules, centroids)

    return SplitScores(
        depictions=len(run.keys),
        molecules=len(molecules),
        loss=run.loss,
        cosine=nn.functional.cosine_similarity(run.predicted, run.target, dim=-1).mean().item(),
        centered_cosine=centered_cosine(run.predicted, run.target, centroids.target, centroids.prediction)
        .mean()
        .item(),
        recall_at_1=recall[1],
        recall_at_5=recall[5],
    )
