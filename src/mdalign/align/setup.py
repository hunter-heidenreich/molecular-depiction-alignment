"""Assembling the datasets a run needs, identically for every arm.

Split by scaffold, join to the frozen-MIST targets, and optionally swap the live backbone for its
cached features. One copy, because two arms assembling their own data is the most boring way to
violate invariant 7 and would surface only as a difference between the arms.
"""

from dataclasses import dataclass
from pathlib import Path

from mdalign.config.models import TrackConfig
from mdalign.data.pairs import PairDataset, PairRow, molecules_of, read_manifest, split_by_scaffold
from mdalign.towers.features import CachedFeatureDataset
from mdalign.towers.features import read as read_features
from mdalign.towers.precompute import EmbeddingCache
from mdalign.towers.precompute import read as read_embeddings

# What the training loop is allowed to see. `test` is deliberately absent: it is scored by
# `mdalign.eval.metrics` from a checkpoint, never handed to `train`.
TRAINABLE_SPLITS = ("train", "valid")


@dataclass(frozen=True)
class PreparedData:
    """The three splits, plus what a comparison needs to check them."""

    train: PairDataset | CachedFeatureDataset
    valid: PairDataset | CachedFeatureDataset
    test: PairDataset | CachedFeatureDataset
    targets: EmbeddingCache
    cached: bool
    pairs: Path
    rows: list[PairRow]

    @property
    def split_sizes(self) -> tuple[int, int, int]:
        """Depictions per split. Unequal sizes mean the inputs differed."""
        return (len(self.train), len(self.valid), len(self.test))

    @property
    def molecules(self) -> int:
        """Unique molecules across all three splits."""
        return len(molecules_of(self.rows))


def prepare(
    track: TrackConfig,
    pairs: Path,
    embeddings: Path,
    features: Path | None = None,
    limit: int | None = None,
) -> PreparedData:
    """Read a pair set and split it for training.

    Args:
        track: The track config. Supplies the image size, and is checked against
            the feature cache's provenance when one is used.
        pairs: The pair manifest CSV.
        embeddings: Precomputed frozen-MIST embeddings.
        features: Precomputed frozen-vision features. When given, the datasets serve
            those instead of pixels: equivalent while the backbone is frozen, and
            roughly two orders of magnitude faster.
        limit: Cap on molecules, applied to **molecules** rather than rows so a capped
            run holds every depiction of a smaller set rather than a partial view of each.

    Raises:
        ValueError: If a feature cache was built for a different backbone, resolution,
            or trainable mode than this track asks for.
    """
    rows = read_manifest(pairs)
    targets = read_embeddings(embeddings)

    if limit is not None and limit < len(molecules_of(rows)):
        keep = set(sorted(molecules_of(rows))[:limit])
        rows = [row for row in rows if row.inchikey in keep]

    train_rows, valid_rows, test_rows = split_by_scaffold(rows)

    # Target-centering condition. Subtract the training-split centroid from every target, so the
    # objective aligns to centered MIST. Only training rows set the centroid, so valid and test do
    # not leak into their own targets. Nothing downstream needs to know: the eval already centers
    # both sides by the training mean, so a centered-target model is scored consistently:
    # predictions are near zero-mean, and its centered target is what the eval computes from the raw
    # one.
    if track.text_tower.center_target:
        centroid = targets.stack([row.inchikey for row in train_rows]).mean(0)
        targets = targets.centered_by(centroid)

    if features is None:
        size = track.vision_tower.image_size
        return PreparedData(
            train=PairDataset(train_rows, targets, size),
            valid=PairDataset(valid_rows, targets, size),
            test=PairDataset(test_rows, targets, size),
            targets=targets,
            cached=False,
            pairs=pairs,
            rows=rows,
        )

    cache = read_features(features)
    # Refuses a cache built at a different resolution or from a different backbone. Mismatched
    # features would not raise anywhere downstream; the numbers would just come out worse, which
    # looks like a result.
    cache.check_matches(track)
    root = pairs.parent
    return PreparedData(
        train=CachedFeatureDataset(train_rows, root, cache, targets),
        valid=CachedFeatureDataset(valid_rows, root, cache, targets),
        test=CachedFeatureDataset(test_rows, root, cache, targets),
        targets=targets,
        cached=True,
        pairs=pairs,
        rows=rows,
    )
