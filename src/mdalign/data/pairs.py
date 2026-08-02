"""The depiction/molecule pair dataset.

Reads the manifest written by `generation/scripts/20_build_pair_set.py`, joins each depiction to its
precomputed frozen-MIST target, and yields tensors.

Two things here are correctness rather than plumbing:

1. **Splits are by molecule, never by row.** The manifest holds several depictions per molecule.
   Splitting rows would put two pictures of the same molecule on both sides of the boundary, the
   same leak a random split causes on the probe sets, and would inflate validation silently.
   `split_by_scaffold` partitions molecules and carries every depiction with its molecule.
2. **Images are padded to square before resizing, not stretched.** Depictions come out at varying
   aspect ratios. A plain resize would change bond-length ratios and ring geometry, a substantial
   part of what the picture says, and would do so differently for tall molecules than for wide ones.
"""

import csv
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from mdalign.data.evalsets import Entry, EvalSet
from mdalign.data.splits import scaffold_split
from mdalign.towers.precompute import EmbeddingCache
from mdalign.towers.vision import IMAGENET_MEAN, IMAGENET_STD

# Depictions are black-on-white line drawings, so the padding that squares them has to be white.
# Zero padding would ring every image in a black border and hand the model a border-width cue
# correlated with aspect ratio.
PAD_COLOR = (255, 255, 255)


@dataclass(frozen=True)
class PairRow:
    """One depiction, keyed to the molecule it depicts."""

    image: Path
    inchikey: str
    canonical_smiles: str
    stereo_preserved: bool
    depiction_index: int


def read_manifest(path: Path) -> list[PairRow]:
    """Read a pair manifest.

    Args:
        path: Path to `pairs.csv`. Image paths inside it are relative to its
            parent directory.

    Returns:
        One `PairRow` per manifest row, in file order.

    Raises:
        ValueError: If the manifest is missing an expected column.
    """
    root = path.parent
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        required = {"image", "inchikey", "canonical_smiles", "stereo_preserved", "depiction_index"}
        missing = required - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path} is missing columns: {', '.join(sorted(missing))}")
        return [
            PairRow(
                image=root / row["image"],
                inchikey=row["inchikey"],
                canonical_smiles=row["canonical_smiles"],
                stereo_preserved=row["stereo_preserved"] == "1",
                depiction_index=int(row["depiction_index"]),
            )
            for row in reader
        ]


def molecules_of(rows: Sequence[PairRow]) -> dict[str, str]:
    """Return the unique molecules a manifest covers, as InChIKey to SMILES.

    Returns:
        One entry per molecule, regardless of how many depictions it has.
    """
    return {row.inchikey: row.canonical_smiles for row in rows}


def split_by_scaffold(
    rows: Sequence[PairRow],
    frac_train: float = 0.8,
    frac_valid: float = 0.1,
) -> tuple[list[PairRow], list[PairRow], list[PairRow]]:
    """Partition depictions so that no molecule or scaffold crosses a boundary.

    Args:
        rows: Manifest rows.
        frac_train: Fraction of molecules for training.
        frac_valid: Fraction for validation. The remainder is test.

    Returns:
        `(train, valid, test)` row lists. Every depiction travels with its
        molecule, so the fractions are approximate at the row level.
    """
    molecules = molecules_of(rows)
    source = EvalSet(
        name="pairs",
        entries=tuple(Entry(inchikey=key, smiles=smiles) for key, smiles in molecules.items()),
        total_rows=len(molecules),
        unkeyable=0,
    )
    split = scaffold_split(source, frac_train=frac_train, frac_valid=frac_valid)

    assignment = {
        entry.inchikey: part for part, entries in enumerate((split.train, split.valid, split.test)) for entry in entries
    }
    parts: tuple[list[PairRow], list[PairRow], list[PairRow]] = ([], [], [])
    for row in rows:
        parts[assignment[row.inchikey]].append(row)
    return parts


def to_tensor(image: Image.Image, size: int) -> torch.Tensor:
    """Pad a depiction to square, resize, and normalize it for DINOv2.

    Args:
        image: The loaded depiction.
        size: Target edge length in pixels.

    Returns:
        A `(3, size, size)` normalized float tensor.
    """
    rgb = image.convert("RGB")
    edge = max(rgb.size)
    if rgb.size != (edge, edge):
        square = Image.new("RGB", (edge, edge), PAD_COLOR)
        square.paste(rgb, ((edge - rgb.width) // 2, (edge - rgb.height) // 2))
        rgb = square
    rgb = rgb.resize((size, size), Image.Resampling.BILINEAR)

    pixels = torch.from_numpy(np.asarray(rgb, dtype=np.uint8).copy()).float().div_(255.0).permute(2, 0, 1)
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    return (pixels - mean) / std


class PairDataset(Dataset[tuple[torch.Tensor, torch.Tensor, str]]):
    """Depictions paired with their frozen-MIST targets."""

    def __init__(self, rows: Sequence[PairRow], cache: EmbeddingCache, image_size: int) -> None:
        """Bind rows to their targets.

        Raises:
            KeyError: If any row's molecule is missing from the cache. Checked up
                front rather than at the first epoch's last batch.
        """
        missing = {row.inchikey for row in rows} - set(cache.index)
        if missing:
            raise KeyError(
                f"{len(missing)} molecules in the manifest are not in the embedding cache, first: {sorted(missing)[0]}"
            )

        self.rows = list(rows)
        self.cache = cache
        self.image_size = image_size

    @property
    def targets(self) -> EmbeddingCache:
        """The MIST cache, under the name `CachedFeatureDataset` also uses.

        Lets the training loop compute a centroid without knowing which of the two dataset types it
        was handed.
        """
        return self.cache

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, str]:
        """Return `(pixels, target, inchikey)` for one depiction."""
        row = self.rows[index]
        with Image.open(row.image) as image:
            pixels = to_tensor(image, self.image_size)
        return pixels, self.cache.get(row.inchikey), row.inchikey
