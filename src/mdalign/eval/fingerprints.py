"""Morgan fingerprints and Tanimoto similarity, for hard-distractor selection.

Invariant 5 requires retrieval distractors to be **hard**, at least 90% Tanimoto, because retrieval
against random distractors scores near 99% recall and measures nothing. This is the machinery that
finds them: ECFP4-style Morgan fingerprints and the Tanimoto similarity between them.

It lives in `eval/` rather than `chem/` on purpose. `chem/` is the molecular identity contract,
shared with the NumPy-1 generation project, and it must stay minimal. Which molecules count as
near-neighbors is an evaluation policy, not part of what makes two SMILES the same molecule, so it
belongs with the eval code that reads it. The harness baselines use it to ask whether MIST separates
near-twins; retrieval reuses it to build the headline's hard distractors.

Fingerprint parameters are pinned here: radius 2 over 2,048 bits is ECFP4, the standard for
drug-like similarity.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from rdkit import DataStructs
from rdkit.Chem import rdFingerprintGenerator
from rdkit.DataStructs.cDataStructs import ExplicitBitVect

from mdalign_chem import parse

# ECFP4: Morgan radius 2, folded to 2,048 bits. Pinned because a fingerprint is only comparable to
# one built with identical parameters, and a silent change to either number would move every
# Tanimoto value without any error.
MORGAN_RADIUS = 2
MORGAN_BITS = 2048

# Invariant 5's threshold. A distractor at or above this Tanimoto is "hard".
HARD_TANIMOTO = 0.90

_GENERATOR = rdFingerprintGenerator.GetMorganGenerator(radius=MORGAN_RADIUS, fpSize=MORGAN_BITS)


def fingerprint(smiles: str) -> ExplicitBitVect:
    """Compute the Morgan fingerprint of one molecule.

    Args:
        smiles: A SMILES string. Parsed through the identity contract so the
            fingerprint is of the same molecule everything else keys on.

    Returns:
        A 2,048-bit ECFP4 fingerprint.

    Raises:
        ValueError: If RDKit cannot parse the SMILES.
    """
    return _GENERATOR.GetFingerprint(parse(smiles))


def fingerprints(smiles: Sequence[str]) -> list[ExplicitBitVect]:
    """Compute Morgan fingerprints for many molecules, in order.

    Returns:
        One fingerprint per input, aligned by index.

    Raises:
        ValueError: If RDKit cannot parse any of the SMILES.
    """
    return [fingerprint(one) for one in smiles]


def tanimoto(first: ExplicitBitVect, second: ExplicitBitVect) -> float:
    """Tanimoto similarity between two fingerprints, in `[0, 1]`."""
    return DataStructs.TanimotoSimilarity(first, second)


def bulk_tanimoto(query: ExplicitBitVect, gallery: Sequence[ExplicitBitVect]) -> list[float]:
    """Tanimoto of one fingerprint against many, in gallery order.

    Uses RDKit's C++ bulk path, which makes an all-pairs neighbor scan tractable at 20K molecules.

    Returns:
        One similarity per gallery entry, aligned by index.
    """
    if not gallery:
        return []
    return list(DataStructs.BulkTanimotoSimilarity(query, list(gallery)))


@dataclass(frozen=True)
class Neighbor:
    """A molecule's nearest structural neighbor, by Tanimoto."""

    row: int
    similarity: float


def pack(fingerprint: ExplicitBitVect) -> np.ndarray:
    """Pack a fingerprint into `MORGAN_BITS / 8` bytes, losslessly."""
    bits = np.zeros((MORGAN_BITS,), dtype=np.uint8)
    DataStructs.ConvertToNumpyArray(fingerprint, bits)
    return np.packbits(bits)


def unpack(packed: np.ndarray) -> ExplicitBitVect:
    """Reconstruct a fingerprint from `pack`. Tanimoto is preserved exactly."""
    bits = np.unpackbits(packed)[:MORGAN_BITS]
    restored = ExplicitBitVect(MORGAN_BITS)
    restored.SetBitsFromList([int(index) for index in np.nonzero(bits)[0]])
    return restored


def write_fingerprints(path: Path, inchikeys: Sequence[str], fingerprints: Sequence[ExplicitBitVect]) -> None:
    """Cache fingerprints keyed by InChIKey, so a 1M pool is computed once.

    Args:
        path: Destination `.npz`. Parent directories are created.
        inchikeys: One key per fingerprint.
        fingerprints: The fingerprints, aligned to `inchikeys`.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    packed = (
        np.stack([pack(fingerprint) for fingerprint in fingerprints])
        if fingerprints
        else np.zeros((0, MORGAN_BITS // 8), dtype=np.uint8)
    )
    np.savez(path, inchikeys=np.array(inchikeys, dtype=np.str_), packed=packed)


def read_fingerprints(path: Path) -> tuple[list[str], list[ExplicitBitVect]]:
    """Read a fingerprint cache written by `write_fingerprints`.

    Returns:
        `(inchikeys, fingerprints)`, aligned.
    """
    with np.load(path, allow_pickle=False) as loaded:
        keys = [str(key) for key in loaded["inchikeys"]]
        packed = loaded["packed"]
    return keys, [unpack(packed[row]) for row in range(len(keys))]


def nearest_neighbor(query_row: int, gallery: Sequence[ExplicitBitVect]) -> Neighbor | None:
    """The most structurally similar molecule to a query, excluding itself.

    Args:
        query_row: Index of the query within `gallery`.
        gallery: All fingerprints, including the query's own at `query_row`.

    Returns:
        The nearest other molecule and its Tanimoto, or `None` if the gallery
        has no molecule other than the query.
    """
    similarities = bulk_tanimoto(gallery[query_row], gallery)
    best: Neighbor | None = None
    for row, similarity in enumerate(similarities):
        if row == query_row:
            continue
        if best is None or similarity > best.similarity:
            best = Neighbor(row=row, similarity=similarity)
    return best
