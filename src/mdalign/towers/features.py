"""Precomputed frozen-vision features, cached to disk.

While `vision_tower.trainable` is `projection_only` the backbone never updates, so its output for an
image is a constant, and recomputing it every epoch spends a ViT forward pass rederiving a number
that cannot have changed.

**This cache is only valid for a frozen backbone.** It records the model id, image size, and
trainable mode it was built with, and `check_matches` refuses a track those do not match. Features
from the wrong resolution would train fine and merely score worse, which reads as a result.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
import torch

from mdalign.config.models import TrackConfig, VisionTowerConfig
from mdalign.data.pairs import PairDataset, PairRow
from mdalign.towers.precompute import EmbeddingCache
from mdalign.towers.vision import VisionTower

CACHE_ARRAYS = ("keys", "features")
PROVENANCE_FIELDS = ("model_id", "image_size", "trainable")


@dataclass(frozen=True)
class FeatureCache:
    """Frozen vision features, one row per depiction, keyed by image path rather than molecule."""

    keys: tuple[str, ...]
    features: torch.Tensor
    model_id: str
    image_size: int
    trainable: str

    def __post_init__(self) -> None:
        if len(self.keys) != self.features.shape[0]:
            raise ValueError(f"cache arrays disagree: {len(self.keys)} keys, {self.features.shape[0]} features")

    @property
    def dim(self) -> int:
        """Width of the cached features."""
        return int(self.features.shape[1])

    @cached_property
    def index(self) -> dict[str, int]:
        """Image key to row number."""
        return {key: row for row, key in enumerate(self.keys)}

    def __len__(self) -> int:
        return len(self.keys)

    def get(self, key: str) -> torch.Tensor:
        """Return one depiction's features, a `(dim,)` float tensor.

        Raises:
            KeyError: If the depiction is not in the cache.
        """
        row = self.index.get(key)
        if row is None:
            raise KeyError(f"{key} is not in the feature cache ({len(self)} depictions)")
        return self.features[row]

    def check_matches(self, track: TrackConfig) -> None:
        """Verify this cache was built for the given track's vision tower.

        Raises:
            ValueError: If the cache was built with a different backbone, resolution, or trainable
                mode.
        """
        wanted = track.vision_tower
        mismatches = [
            f"{field}: cache has {getattr(self, field)!r}, track wants {getattr(wanted, field)!r}"
            for field in PROVENANCE_FIELDS
            if getattr(self, field) != getattr(wanted, field)
        ]
        if mismatches:
            joined = "\n  ".join(mismatches)
            raise ValueError(f"feature cache does not match this track:\n  {joined}")


def image_key(row: PairRow, root: Path) -> str:
    """Return a depiction's key, relative to the pair-set root so the cache survives a move."""
    return str(row.image.relative_to(root))


def build(
    vision: VisionTowerConfig,
    rows: Sequence[PairRow],
    root: Path,
    targets: EmbeddingCache,
    device: torch.device,
    batch_size: int = 64,
    num_workers: int = 4,
    on_progress: Callable[[int, int], None] | None = None,
) -> FeatureCache:
    """Run every depiction through the frozen backbone once.

    Keys are built relative to `root`, and `on_progress` is called with `(encoded, total)` as
    batches complete.

    Raises:
        ValueError: If the track asks for a trainable backbone, which this cache would silently
            freeze.
    """
    if vision.trainable != "projection_only":
        raise ValueError(
            f"vision_tower.trainable={vision.trainable!r} updates the backbone, "
            "so its features are not constant and must not be cached"
        )

    tower = VisionTower(vision).to(device).eval()
    dataset = PairDataset(rows, targets, vision.image_size)
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, drop_last=False
    )

    chunks: list[torch.Tensor] = []
    done = 0
    with torch.no_grad():
        for pixels, _, _ in loader:
            chunks.append(tower(pixels.to(device)).cpu())
            done += pixels.shape[0]
            if on_progress is not None:
                on_progress(done, len(dataset))

    features = torch.cat(chunks, dim=0) if chunks else torch.zeros((0, vision.embed_dim))
    return FeatureCache(
        keys=tuple(image_key(row, root) for row in rows),
        features=features.float(),
        model_id=vision.model_id,
        image_size=vision.image_size,
        trainable=vision.trainable,
    )


def write(cache: FeatureCache, path: Path) -> None:
    """Write a feature cache to a `.npz`, creating parent directories."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        keys=np.array(cache.keys, dtype=np.str_),
        features=cache.features.numpy().astype(np.float32),
        model_id=np.array(cache.model_id),
        image_size=np.array(cache.image_size),
        trainable=np.array(cache.trainable),
    )


def read(path: Path) -> FeatureCache:
    """Read a feature cache written by `write`.

    Raises:
        ValueError: If the file is missing any expected array.
    """
    with np.load(path, allow_pickle=False) as loaded:
        missing = [name for name in (*CACHE_ARRAYS, *PROVENANCE_FIELDS) if name not in loaded]
        if missing:
            raise ValueError(f"{path} is not a feature cache, missing: {', '.join(missing)}")
        return FeatureCache(
            keys=tuple(str(key) for key in loaded["keys"]),
            features=torch.from_numpy(loaded["features"]).float(),
            model_id=str(loaded["model_id"]),
            image_size=int(loaded["image_size"]),
            trainable=str(loaded["trainable"]),
        )


class CachedFeatureDataset(torch.utils.data.Dataset):
    """Depictions as precomputed features, paired with their MIST targets.

    A drop-in replacement for `PairDataset`, yielding `(features, target, inchikey)`.
    """

    def __init__(
        self,
        rows: Sequence[PairRow],
        root: Path,
        features: FeatureCache,
        targets: EmbeddingCache,
    ) -> None:
        """Bind rows to their cached features and targets, keyed relative to `root`.

        Raises:
            KeyError: If any row is missing from either cache.
        """
        keys = [image_key(row, root) for row in rows]
        missing_features = [key for key in keys if key not in features.index]
        if missing_features:
            raise KeyError(
                f"{len(missing_features)} depictions are not in the feature cache, first: {missing_features[0]}"
            )
        missing_targets = {row.inchikey for row in rows} - set(targets.index)
        if missing_targets:
            raise KeyError(
                f"{len(missing_targets)} molecules are not in the embedding cache, first: {sorted(missing_targets)[0]}"
            )

        self.rows = list(rows)
        self.keys = keys
        self.features = features
        self.targets = targets

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, str]:
        """Return `(features, target, inchikey)` for one depiction."""
        row = self.rows[index]
        return self.features.get(self.keys[index]), self.targets.get(row.inchikey), row.inchikey
