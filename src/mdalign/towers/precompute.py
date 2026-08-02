"""Precomputed frozen-MIST embeddings, cached to disk.

MIST is frozen, so its output for a molecule is a constant. Encoding inside the training loop would
burn a forward pass per step, and would let the alignment target depend on the batch a molecule
landed in if pooling or padding were ever wrong.

The cache is a single `.npz` of three parallel arrays, readable without importing this project.
Keyed by InChIKey (invariant 1). Since that is a hash rather than the structure itself, `build`
checks that no two distinct canonical SMILES map to one key, or one molecule's embedding would
silently stand in for another's.
"""

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
import torch

from mdalign.towers.text import MistTextTower

CACHE_ARRAYS = ("inchikeys", "canonical_smiles", "embeddings")


@dataclass(frozen=True)
class EmbeddingCache:
    """Frozen MIST embeddings for a set of molecules, keyed by InChIKey."""

    inchikeys: tuple[str, ...]
    canonical_smiles: tuple[str, ...]
    embeddings: torch.Tensor

    def __post_init__(self) -> None:
        if not (len(self.inchikeys) == len(self.canonical_smiles) == self.embeddings.shape[0]):
            raise ValueError(
                f"cache arrays disagree: {len(self.inchikeys)} keys, "
                f"{len(self.canonical_smiles)} smiles, {self.embeddings.shape[0]} embeddings"
            )

    @property
    def embed_dim(self) -> int:
        """Width of the cached embeddings."""
        return int(self.embeddings.shape[1])

    @cached_property
    def index(self) -> dict[str, int]:
        """InChIKey to row number, cached so `stack` does not rebuild it once per training batch."""
        return {key: row for row, key in enumerate(self.inchikeys)}

    def __len__(self) -> int:
        return len(self.inchikeys)

    def __contains__(self, inchikey: str) -> bool:
        return inchikey in self.index

    def get(self, inchikey: str) -> torch.Tensor:
        """Return one molecule's embedding, a `(embed_dim,)` float tensor.

        Raises:
            KeyError: If the molecule is not in the cache.
        """
        row = self.index.get(inchikey)
        if row is None:
            raise KeyError(f"{inchikey} is not in the cache ({len(self)} molecules)")
        return self.embeddings[row]

    def stack(self, inchikeys: Sequence[str]) -> torch.Tensor:
        """Return a `(len(inchikeys), embed_dim)` float tensor, in the order given.

        Raises:
            KeyError: If any molecule is not in the cache.
        """
        index = self.index
        missing = [key for key in inchikeys if key not in index]
        if missing:
            raise KeyError(f"{len(missing)} molecules are not in the cache, first: {missing[0]}")
        return self.embeddings[[index[key] for key in inchikeys]]

    def centered_by(self, centroid: torch.Tensor) -> "EmbeddingCache":
        """Return a copy with a constant vector subtracted from every embedding.

        Used for target centering (`text_tower.center_target`), which removes the shared MIST offset
        a head would otherwise spend capacity reconstructing. The centroid must be the training
        split's mean only, or a split leaks its own geometry into its target.

        Args:
            centroid: A `(embed_dim,)` vector to subtract.
        """
        return EmbeddingCache(
            inchikeys=self.inchikeys,
            canonical_smiles=self.canonical_smiles,
            embeddings=self.embeddings - centroid,
        )

    def merge(self, other: "EmbeddingCache") -> "EmbeddingCache":
        """Union with another cache, keeping this cache's entry on a key clash.

        OOD retrieval needs one lookup spanning the WildMol queries and the pool the distractors are
        drawn from, which are built as separate caches.
        """
        present = set(self.inchikeys)
        extra = [row for row, key in enumerate(other.inchikeys) if key not in present]
        if not extra:
            return self
        return EmbeddingCache(
            inchikeys=self.inchikeys + tuple(other.inchikeys[row] for row in extra),
            canonical_smiles=self.canonical_smiles + tuple(other.canonical_smiles[row] for row in extra),
            embeddings=torch.cat([self.embeddings, other.embeddings[extra]]),
        )


def build(
    tower: MistTextTower,
    molecules: Iterable[tuple[str, str]],
    batch_size: int = 64,
    on_progress: Callable[[int, int], None] | None = None,
) -> EmbeddingCache:
    """Encode molecules with frozen MIST and collect them into a cache.

    `molecules` are `(inchikey, canonical_smiles)` pairs, order-insensitive; the output is sorted by
    InChIKey so the artifact is byte-stable. Duplicates are collapsed, the input typically being a
    pair manifest with several depictions per molecule. `on_progress` is called with
    `(encoded, total)` as batches complete.

    Raises:
        ValueError: If two distinct canonical SMILES share an InChIKey.
    """
    unique: dict[str, str] = {}
    for inchikey, smiles in molecules:
        existing = unique.setdefault(inchikey, smiles)
        if existing != smiles:
            # Nothing downstream would report one molecule's embedding standing in for another's,
            # so this is an error rather than a warning.
            raise ValueError(f"InChIKey {inchikey} maps to two canonical SMILES: {existing!r} and {smiles!r}")

    keys = sorted(unique)
    smiles = [unique[key] for key in keys]

    chunks: list[torch.Tensor] = []
    for start in range(0, len(smiles), batch_size):
        chunks.append(tower.encode(smiles[start : start + batch_size], batch_size=batch_size))
        if on_progress is not None:
            on_progress(min(start + batch_size, len(smiles)), len(smiles))

    embeddings = torch.cat(chunks, dim=0) if chunks else torch.zeros((0, tower.embed_dim))
    return EmbeddingCache(inchikeys=tuple(keys), canonical_smiles=tuple(smiles), embeddings=embeddings)


def write(cache: EmbeddingCache, path: Path) -> None:
    """Write a cache to a `.npz`, creating parent directories."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        inchikeys=np.array(cache.inchikeys, dtype=np.str_),
        canonical_smiles=np.array(cache.canonical_smiles, dtype=np.str_),
        embeddings=cache.embeddings.numpy().astype(np.float32),
    )


def read(path: Path) -> EmbeddingCache:
    """Read a cache written by `write`.

    Raises:
        ValueError: If the file is missing any of the expected arrays.
    """
    with np.load(path, allow_pickle=False) as loaded:
        missing = [name for name in CACHE_ARRAYS if name not in loaded]
        if missing:
            raise ValueError(f"{path} is not an embedding cache, missing: {', '.join(missing)}")
        return EmbeddingCache(
            inchikeys=tuple(str(key) for key in loaded["inchikeys"]),
            canonical_smiles=tuple(str(smiles) for smiles in loaded["canonical_smiles"]),
            embeddings=torch.from_numpy(loaded["embeddings"]).float(),
        )
