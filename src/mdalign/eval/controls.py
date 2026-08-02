"""Control baselines: what a model that knows nothing, or almost nothing, scores.

Three floors, each answering a way the pipeline could look like it works while being broken or
trivial:

- **Random embedding** must score at chance. If a random predictor scores above chance, the metric
  is leaking, most likely through the centering.
- **Trivial image statistics** (ink fraction, ink bounding box, mean intensity) carry no chemistry,
  yet ridge-regressed to the MIST target they set a floor any real number must clear. At 1k this was
  +0.1058 centered cosine, a far more informative floor than the random control.
- **A trivial classifier** over a handful of molecules must separate their depictions. If it cannot,
  the image-to-feature pipeline is broken.

All arm-neutral: none of them is either arm's trained model.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn

from mdalign.align.train import centered_cosine
from mdalign.data.pairs import PairRow, molecules_of
from mdalign.eval.linear import ridge_fit
from mdalign.eval.metrics import Centroids, retrieval
from mdalign.towers.features import FeatureCache, image_key
from mdalign.towers.precompute import EmbeddingCache

# A pixel below this 0-255 grey level counts as ink. Depictions are black on white with
# antialiasing, so the threshold only needs to exclude the near-white background; it is not near any
# structural signal.
INK_THRESHOLD = 250

# Number of image statistics. Kept explicit so a change to the feature set is a change to a named
# constant rather than a silently reshaped matrix.
IMAGE_STAT_DIM = 3

# A nearest neighbor needs at least one other depiction to be near.
MIN_FOR_A_NEIGHBOR = 2


@dataclass(frozen=True)
class RandomEmbeddingControl:
    """What a random Gaussian predictor scores through the real metric."""

    depictions: int
    molecules: int
    centered_cosine: float
    recall_at_1: float

    @property
    def chance_recall_at_1(self) -> float:
        """Recall@1 with no information, for comparison."""
        return 1.0 / self.molecules if self.molecules else 0.0


@torch.no_grad()
def random_embedding_control(
    train_rows: Sequence[PairRow],
    test_rows: Sequence[PairRow],
    targets: EmbeddingCache,
    device: torch.device,
    seed: int = 0,
) -> RandomEmbeddingControl:
    """Score random predictions through the exact metric the arms use.

    Centered cosine must land near 0 and retrieval near chance. Anything else means the metric
    rewards noise, which is the leak this catches. The random predictions are centered by their own
    mean and the targets by the training mean, exactly as a real prediction is, so the centering
    itself is under test.

    Args:
        train_rows: Training rows, for the target centroid.
        test_rows: Rows to score.
        targets: The frozen MIST embeddings.
        device: Device to run on.
        seed: Seeds the random predictions.
    """
    test_keys = [row.inchikey for row in test_rows]
    molecules = sorted(molecules_of(test_rows))
    if not test_keys or not molecules:
        return RandomEmbeddingControl(len(test_keys), len(molecules), 0.0, 0.0)

    target = targets.stack(test_keys).to(device)
    generator = torch.Generator().manual_seed(seed)
    predicted = torch.randn(len(test_keys), targets.embed_dim, generator=generator).to(device)

    target_centroid = targets.stack([row.inchikey for row in train_rows]).mean(0).to(device)
    prediction_centroid = predicted.mean(0)
    centroids = Centroids(target=target_centroid, prediction=prediction_centroid)

    cosine = centered_cosine(predicted, target, target_centroid, prediction_centroid).mean().item()
    gallery = targets.stack(molecules).to(device)
    recall = retrieval(predicted, test_keys, gallery, molecules, centroids)

    return RandomEmbeddingControl(
        depictions=len(test_keys),
        molecules=len(molecules),
        centered_cosine=cosine,
        recall_at_1=recall[1],
    )


def image_statistics(rows: Sequence[PairRow]) -> torch.Tensor:
    """Compute the trivial per-depiction statistics: ink, bounding box, intensity.

    None of these carries chemistry, which is exactly the signal a floor is meant to have and a real
    model is meant to beat.

    Returns:
        A `(len(rows), IMAGE_STAT_DIM)` tensor: ink fraction, bounding-box area
        fraction, and mean intensity.
    """
    stats = torch.empty((len(rows), IMAGE_STAT_DIM), dtype=torch.float32)
    for row_index, row in enumerate(rows):
        with Image.open(row.image) as image:
            grey = np.asarray(image.convert("L"), dtype=np.uint8)
        ink = grey < INK_THRESHOLD
        if ink.any():
            rows_with_ink = np.where(ink.any(axis=1))[0]
            cols_with_ink = np.where(ink.any(axis=0))[0]
            height = rows_with_ink[-1] - rows_with_ink[0] + 1
            width = cols_with_ink[-1] - cols_with_ink[0] + 1
            bbox = float(height * width) / grey.size
        else:
            bbox = 0.0
        stats[row_index] = torch.tensor([float(ink.mean()), bbox, float(grey.mean()) / 255.0])
    return stats


@dataclass(frozen=True)
class ImageStatisticsFloor:
    """The centered cosine a chemistry-free ridge on image statistics reaches."""

    depictions: int
    centered_cosine: float


@torch.no_grad()
def image_statistics_floor(
    train_rows: Sequence[PairRow],
    test_rows: Sequence[PairRow],
    targets: EmbeddingCache,
    alpha: float = 1.0,
) -> ImageStatisticsFloor:
    """Ridge-regress the MIST target from three image statistics, score the test.

    Scored by centered cosine, each side centered by its training mean, exactly as the arms are
    scored. This is the floor any headline number must clear.
    """
    if not train_rows or not test_rows:
        return ImageStatisticsFloor(len(test_rows), 0.0)

    x_train = image_statistics(train_rows)
    y_train = targets.stack([row.inchikey for row in train_rows])
    model = ridge_fit(x_train, y_train, alpha)

    x_test = image_statistics(test_rows)
    y_test = targets.stack([row.inchikey for row in test_rows])
    predicted = model.predict(x_test)

    target_centroid = y_train.mean(0)
    prediction_centroid = model.predict(x_train).mean(0)
    cosine = centered_cosine(predicted, y_test, target_centroid, prediction_centroid).mean().item()
    return ImageStatisticsFloor(depictions=len(test_rows), centered_cosine=cosine)


@dataclass(frozen=True)
class TrivialClassifierControl:
    """Whether depictions of a handful of molecules are separable by their features.

    `accuracy` is averaged over several random draws of the handful, because one draw of a few
    molecules is a noisy estimate. `times_chance` is the headline: it is stable across handful sizes
    even where the absolute accuracy is not.
    """

    molecules: int
    depictions: int
    accuracy: float
    draws: int

    @property
    def chance(self) -> float:
        """1-NN accuracy at chance: a random *other* depiction's odds of sharing the molecule.

        The neighbour is drawn from the other `depictions - 1` vectors, not from the other
        molecules, so with `d = depictions / molecules` renders apiece chance is
        `(d - 1) / (depictions - 1)`. Writing it as `1 / (molecules - 1)` overstates chance by
        about `d`, which understates `times_chance` by the same factor: 2x at the usual two
        depictions per molecule. Verified against a pure-noise classifier, whose measured accuracy
        must equal chance by construction.
        """
        if self.molecules <= 1 or self.depictions <= 1:
            return 0.0
        return (self.depictions - self.molecules) / (self.molecules * (self.depictions - 1))

    @property
    def times_chance(self) -> float:
        """How many times chance the classifier reaches. Near 1 means broken."""
        return self.accuracy / self.chance if self.chance else 0.0


@torch.no_grad()
def _one_draw(
    eligible: Sequence[str],
    by_molecule: dict[str, list[PairRow]],
    features: FeatureCache,
    root: Path,
    molecule_sample: int,
    seed: int,
) -> tuple[float, int, int]:
    """One draw of the leave-one-out 1-NN control. Returns (accuracy, molecules, depictions)."""
    generator = torch.Generator().manual_seed(seed)
    order = torch.randperm(len(eligible), generator=generator)[:molecule_sample]
    chosen = [eligible[int(index)] for index in order.tolist()]

    labels: list[int] = []
    vectors: list[torch.Tensor] = []
    for label, key in enumerate(chosen):
        for row in by_molecule[key]:
            vectors.append(features.get(image_key(row, root)))
            labels.append(label)

    if len(vectors) < MIN_FOR_A_NEIGHBOR:
        return 0.0, len(chosen), len(vectors)

    matrix = nn.functional.normalize(torch.stack(vectors), dim=-1)
    similarity = matrix @ matrix.T
    similarity.fill_diagonal_(-torch.inf)
    nearest = similarity.argmax(dim=1)

    label_tensor = torch.tensor(labels)
    accuracy = (label_tensor[nearest] == label_tensor).float().mean().item()
    return accuracy, len(chosen), len(vectors)


def trivial_classifier_control(
    rows: Sequence[PairRow],
    features: FeatureCache,
    root: Path,
    molecule_sample: int = 10,
    draws: int = 20,
    seed: int = 0,
) -> TrivialClassifierControl:
    """Leave-one-out 1-NN over a handful of molecules, on frozen vision features.

    For each depiction of a sampled molecule, find its nearest other depiction by cosine and check
    they share a molecule. Accuracy well above chance means the image-to-feature pipeline maps
    distinct molecules to distinguishable features. Near chance on a handful of distinct molecules
    is a broken pipeline, not a hard problem.

    Averaged over `draws` random handfuls, because one draw of a few molecules is noisy. The
    absolute accuracy falls as the handful grows and the 1-NN task gets harder; `times_chance` is
    the stable signal.

    Args:
        rows: Manifest rows.
        features: The frozen vision-feature cache, keyed by image.
        root: The pair-set root, for building feature keys.
        molecule_sample: Molecules with at least two depictions per handful.
        draws: How many random handfuls to average over.
        seed: Seeds the handfuls; draw `d` uses `seed + d`.
    """
    by_molecule: dict[str, list[PairRow]] = {}
    for row in rows:
        by_molecule.setdefault(row.inchikey, []).append(row)
    eligible = sorted(key for key, molecule_rows in by_molecule.items() if len(molecule_rows) >= MIN_FOR_A_NEIGHBOR)

    if not eligible:
        return TrivialClassifierControl(0, 0, 0.0, 0)

    results = [_one_draw(eligible, by_molecule, features, root, molecule_sample, seed + draw) for draw in range(draws)]
    accuracy = sum(accuracy for accuracy, _, _ in results) / len(results)
    molecules = max(molecules for _, molecules, _ in results)
    depictions = round(sum(depictions for _, _, depictions in results) / len(results))
    return TrivialClassifierControl(molecules=molecules, depictions=depictions, accuracy=accuracy, draws=draws)
