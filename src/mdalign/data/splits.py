"""Scaffold splitting for the MoleculeNet probe sets.

Random splits overstate property-prediction transfer: near-duplicate analogues land on both sides of
the boundary, so the probe is scored partly on molecules it has effectively already seen. A
Bemis-Murcko scaffold split forces generalization to unseen core structures, and the invariant is
testable: **no scaffold appears in more than one split**, so no molecule does either.
"""

import csv
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold

from mdalign.data.evalsets import Entry, EvalSet
from mdalign_chem.smiles import parse

# Acyclic molecules have no Murcko scaffold and RDKit returns "" for them, so they group under this
# key and land in one split together. Deliberate: they share the no-ring-system property, and
# scattering them would put structurally trivial analogues on both sides, the leak this prevents.
ACYCLIC = ""


@dataclass(frozen=True)
class Split:
    """One scaffold-disjoint partition of an evaluation set."""

    name: str
    train: tuple[Entry, ...]
    valid: tuple[Entry, ...]
    test: tuple[Entry, ...]

    @property
    def total(self) -> int:
        """Molecules across all three parts."""
        return len(self.train) + len(self.valid) + len(self.test)

    def describe(self) -> str:
        """One-line summary for the build log."""
        return (
            f"{self.name:<12} train {len(self.train):>5,}  valid {len(self.valid):>5,}  "
            f"test {len(self.test):>5,}  ({self.total:,} total)"
        )


def murcko_scaffold(smiles: str) -> str:
    """Return the Bemis-Murcko scaffold SMILES, or `ACYCLIC` (empty) for a molecule with no rings.

    Raises:
        ValueError: If RDKit cannot parse the string.
    """
    mol = parse(smiles)
    try:
        return MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
    except RuntimeError:
        # RDKit raises a bare "Pre-condition Violation: bad bond stereo" when stripping sidechains
        # removes the atoms a double bond's stereo was defined against, leaving it marked stereo
        # with nothing to be stereo about. Retried with bond stereo cleared rather than skipped: the
        # scaffold is a topological key already requested without chirality, so double-bond geometry
        # does not belong in it either. Only molecules that would otherwise crash take this path, so
        # every other scaffold is unchanged and existing splits stay reproducible.
        stripped = parse(smiles)
        for bond in stripped.GetBonds():
            bond.SetStereo(Chem.BondStereo.STEREONONE)
        return MurckoScaffold.MurckoScaffoldSmiles(mol=stripped, includeChirality=False)


def scaffold_split(
    eval_set: EvalSet,
    frac_train: float = 0.8,
    frac_valid: float = 0.1,
) -> Split:
    """Partition a set so that no scaffold crosses a split boundary.

    Groups are filled largest-first, the standard deterministic construction: common scaffolds
    concentrate in train and the rarer tail goes to valid and test, so the held-out sets are
    genuinely harder rather than merely disjoint. Whatever `frac_train` and `frac_valid` leave goes
    to test. No RNG: the split is a pure function of the molecules and the fractions, so it
    reproduces exactly without a seed.

    Raises:
        ValueError: If the fractions are not a valid partition.
    """
    if not 0 < frac_train < 1 or not 0 <= frac_valid < 1 or frac_train + frac_valid >= 1:
        raise ValueError(f"invalid split fractions: train={frac_train}, valid={frac_valid}")

    # One entry per molecule, keyed by InChIKey. A set can carry the same molecule twice under two
    # SMILES whose Murcko scaffolds differ, which would place it in two splits. Seen on BBBP:
    # ZFXYFBGIUFBOJW appears as two xanthine tautomers whose imidazole N-H sits differently. Keeping
    # the first occurrence, deterministic in entry order, means no molecule crosses a boundary, not
    # only no scaffold.
    groups: dict[str, list[Entry]] = defaultdict(list)
    seen: set[str] = set()
    for entry in eval_set.entries:
        if entry.inchikey in seen:
            continue
        seen.add(entry.inchikey)
        groups[murcko_scaffold(entry.smiles)].append(entry)

    # Largest group first, scaffold string as the tie-break so equal-sized groups order
    # deterministically rather than by dict insertion.
    ordered = sorted(groups.items(), key=lambda item: (-len(item[1]), item[0]))

    # Counted over the groups, not over `eval_set.entries`, because the loop above drops duplicate
    # InChIKeys. Sizing the caps against the pre-dedup count inflates the denominator, so train
    # overshoots its fraction and the held-out parts are squeezed.
    total = sum(len(members) for members in groups.values())
    train_cap = frac_train * total
    valid_cap = (frac_train + frac_valid) * total

    train: list[Entry] = []
    valid: list[Entry] = []
    test: list[Entry] = []
    for _, members in ordered:
        # A group is placed whole; splitting one would put the same scaffold on both sides.
        if len(train) + len(members) <= train_cap:
            train.extend(members)
        elif len(train) + len(valid) + len(members) <= valid_cap:
            valid.extend(members)
        else:
            test.extend(members)

    return Split(name=eval_set.name, train=tuple(train), valid=tuple(valid), test=tuple(test))


def scaffolds_of(entries: tuple[Entry, ...]) -> frozenset[str]:
    """The distinct scaffolds present in a group of entries."""
    return frozenset(murcko_scaffold(entry.smiles) for entry in entries)


def write_split(split: Split, directory: Path) -> None:
    """Write a split to `<directory>/<name>_{train,valid,test}.csv`.

    **Identity keys and scaffolds only, never structures or labels.** The partition is this
    project's own work and is committed so evaluation scores against what the data engine produced
    rather than something recomputed under a different RDKit. The molecules and their measured
    labels belong to the upstream datasets, which are not redistributed here; `load_probe_source`
    reads those from the user's own copy and joins them on the key.

    The splits under `data/processed/splits/` predate the fix to `scaffold_split`'s denominator
    above and are kept as what the reported probe numbers were computed on, so regenerating gives
    the requested fractions and differs from them on BBBP and ESOL.
    """
    directory.mkdir(parents=True, exist_ok=True)
    for part_name, entries in (("train", split.train), ("valid", split.valid), ("test", split.test)):
        path = directory / f"{split.name}_{part_name}.csv"
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["inchikey", "scaffold"])
            for entry in entries:
                writer.writerow([entry.inchikey, murcko_scaffold(entry.smiles)])
