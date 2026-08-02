"""Sampling training molecules from PubChem.

PubChem is this project's only molecule source: ~124M entries in a single 1.4 GB gzipped TSV. This
module streams that file, filters it to drug-like organics, and reservoir-samples a fixed number of
molecules reproducibly from a seed.

**Sampling is two-stage, for throughput.** The full `DruglikeFilter` check costs roughly half a
millisecond per molecule, so applying it to all 124M compounds would take about 16 hours. Instead
every molecule gets a nanosecond-scale string-only check, survivors are reservoir-sampled into an
oversized pool, and the expensive check runs only on that pool. The sample is still uniform over
molecules passing both checks, because the cheap check runs on every molecule before sampling, not
on a subset.

**Identity comes from the input, not from anything downstream.** Each sampled molecule stores the
canonical SMILES and InChIKey computed here: the key the eval-leakage dedup compares on, and the key
generation must carry through unchanged (invariant 1).
"""

import csv
import gzip
import random
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

from mdalign_chem.filters import DruglikeFilter, FilterCounts
from mdalign_chem.smiles import canonical_smiles, inchikey, kekulization_conventions_agree

# PubChem regenerates this file regularly, so the MANIFEST records the retrieval date and sha256
# rather than treating the URL as a stable identifier.
CID_SMILES_URL = "https://ftp.ncbi.nlm.nih.gov/pubchem/Compound/Extras/CID-SMILES.gz"

# How many cheap-passing molecules to hold per molecule wanted. The pool is filtered expensively
# afterwards, so it has to be big enough that enough survive. Measured acceptance among
# cheap-passers is well above 1 in 4.
DEFAULT_OVERSAMPLE = 4

# Rows between progress callbacks during the streaming scan.
PROGRESS_INTERVAL = 5_000_000


@dataclass(frozen=True)
class Molecule:
    """One sampled training molecule, keyed by its identity."""

    cid: str
    canonical_smiles: str
    inchikey: str


@dataclass
class SampleResult:
    """A sample plus the funnel that produced it.

    The counts are not diagnostics to be logged and discarded. A sample that rejected 95% of its
    input is a different object than one that rejected 20%, and only the funnel distinguishes them,
    so it goes into the decision record.
    """

    molecules: list[Molecule] = field(default_factory=list)
    scanned: int = 0
    cheap: FilterCounts = field(default_factory=FilterCounts)
    full: FilterCounts = field(default_factory=FilterCounts)
    kekulization_divergent: int = 0

    def summary(self) -> str:
        """Human-readable funnel from raw rows to sampled molecules."""
        lines = [
            f"scanned          {self.scanned:,} rows",
            "cheap pre-filter (string only, applied to every row)",
            "  " + self.cheap.summary().replace("\n", "\n  "),
            "full filter (applied to the sampled pool)",
            "  " + self.full.summary().replace("\n", "\n  "),
            f"sampled          {len(self.molecules):,} molecules",
        ]
        if self.molecules:
            rate = self.kekulization_divergent / len(self.molecules)
            lines.append(
                f"kekulization     {self.kekulization_divergent:,}/{len(self.molecules):,} "
                f"({rate:.3%}) diverge between conventions"
            )
        return "\n".join(lines)


def iter_cid_smiles(path: Path) -> Iterator[tuple[str, str]]:
    """Stream `(cid, smiles)` pairs from the gzipped PubChem TSV.

    Never decompresses to disk: the file is ~1.4 GB gzipped and 8-9 GB expanded, and only a 0.17%
    sample is wanted from it.

    Args:
        path: Path to `CID-SMILES.gz`.

    Yields:
        `(cid, smiles)` for each well-formed row. Malformed rows are skipped.
    """
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            cid, _, smiles = line.partition("\t")
            smiles = smiles.strip()
            if smiles:
                yield cid, smiles


def sample(
    rows: Iterator[tuple[str, str]],
    count: int,
    filt: DruglikeFilter | None = None,
    seed: int = 0,
    oversample: int = DEFAULT_OVERSAMPLE,
    limit_scan: int | None = None,
    on_progress: Callable[[int, int], None] | None = None,
) -> SampleResult:
    """Reservoir-sample drug-like molecules from a stream.

    Args:
        rows: `(cid, smiles)` pairs, typically from `iter_cid_smiles`.
        count: How many molecules to return.
        filt: Inclusion filter. Defaults to `DruglikeFilter()`.
        seed: Seeds the reservoir, so a given source file and seed reproduce the
            same sample.
        oversample: Pool size multiplier before the expensive filter runs.
        limit_scan: Stop after this many rows. **Biases the sample** toward low
            CIDs, which skew toward older and more-studied chemistry. For tests
            and dry runs only; anything using it must say so.
        on_progress: Called with `(rows_scanned, pool_size)` periodically.

    Returns:
        The sample and the funnel that produced it.
    """
    filt = filt or DruglikeFilter()
    rng = random.Random(seed)
    result = SampleResult()

    # Stage one: reservoir-sample cheap-passing rows into an oversized pool.
    pool: list[tuple[str, str]] = []
    pool_size = count * oversample
    for cid, smiles in rows:
        if limit_scan is not None and result.scanned >= limit_scan:
            break
        result.scanned += 1
        if on_progress is not None and result.scanned % PROGRESS_INTERVAL == 0:
            on_progress(result.scanned, len(pool))

        reason = filt.cheap_reject_reason(smiles)
        result.cheap.record(reason)
        if reason is not None:
            continue

        # Algorithm R: every cheap-passing row has an equal chance of being held.
        kept = result.cheap.accepted
        if len(pool) < pool_size:
            pool.append((cid, smiles))
        else:
            index = rng.randrange(kept)
            if index < pool_size:
                pool[index] = (cid, smiles)

    # Stage two: the expensive check, on the pool only. Shuffled first so that taking the first
    # `count` survivors is not biased by position in the file.
    rng.shuffle(pool)
    for cid, smiles in pool:
        if len(result.molecules) >= count:
            break
        reason = filt.reject_reason(smiles)
        result.full.record(reason)
        if reason is not None:
            continue

        result.molecules.append(Molecule(cid=cid, canonical_smiles=canonical_smiles(smiles), inchikey=inchikey(smiles)))
        # This rate is wanted over a real sample rather than a hand-picked panel. It is one extra
        # check per accepted molecule.
        if not kekulization_conventions_agree(smiles):
            result.kekulization_divergent += 1

    return result


def write_molecules(molecules: list[Molecule], path: Path) -> None:
    """Write sampled molecules to CSV, sorted by InChIKey.

    Sorted so the file is stable and diffable: the same seed and source produce a byte-identical
    file regardless of reservoir ordering.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["cid", "canonical_smiles", "inchikey"])
        for molecule in sorted(molecules, key=lambda m: m.inchikey):
            writer.writerow([molecule.cid, molecule.canonical_smiles, molecule.inchikey])


def read_molecules(path: Path) -> list[Molecule]:
    """Read molecules back from a CSV written by `write_molecules`."""
    with path.open(newline="", encoding="utf-8") as handle:
        return [
            Molecule(cid=row["cid"], canonical_smiles=row["canonical_smiles"], inchikey=row["inchikey"])
            for row in csv.DictReader(handle)
        ]
