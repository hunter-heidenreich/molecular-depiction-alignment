"""Selecting which molecules enter the training set.

PubChem is ~120M compounds and contains a great deal this project cannot use: salts and mixtures,
inorganics, bare elements, polymers, and structures far outside the size range a 224px depiction can
represent legibly.

Every filter here shapes the training distribution, so each records *why* it exists rather than just
what it excludes, and rejections are counted by reason so the funnel is reportable rather than a
silent drop from 120M to N.
"""

from collections import Counter
from dataclasses import dataclass, field

from mdalign_chem.smiles import can_kekulize, key_of, try_parse

# Elements a drug-like organic molecule is built from. Deliberately narrow: the
# eval sets (WildMol-10k, BBBP, ESOL) are real drug molecules, and training on a
# much wider element distribution would make the OOD slice measure distribution
# shift rather than the synthetic-to-real gap it is meant to measure.
#
# Hydrogen is absent because RDKit leaves it implicit and it is never a heavy
# atom. Selenium and boron are included as they appear in real medicinal
# chemistry, if rarely.
ORGANIC_ELEMENTS = frozenset({"B", "C", "N", "O", "F", "Si", "P", "S", "Cl", "Se", "Br", "I"})


@dataclass
class FilterCounts:
    """Tally of accept/reject decisions, by reason.

    The funnel from a raw source to a training set is a result, not a log line. A sample that
    silently drops 90% of its input is a different sample than one that drops 5%, and only the
    counts distinguish them.
    """

    accepted: int = 0
    rejected: Counter[str] = field(default_factory=Counter)

    @property
    def seen(self) -> int:
        """Total molecules examined."""
        return self.accepted + sum(self.rejected.values())

    def record(self, reason: str | None) -> None:
        """Record one decision. `None` means accepted."""
        if reason is None:
            self.accepted += 1
        else:
            self.rejected[reason] += 1

    def summary(self) -> str:
        """Human-readable funnel, most common rejection first."""
        if not self.seen:
            return "nothing examined"
        lines = [f"seen {self.seen:,}, accepted {self.accepted:,} ({self.accepted / self.seen:.1%})"]
        lines.extend(
            f"  rejected {reason:<20} {count:>10,} ({count / self.seen:.2%})"
            for reason, count in self.rejected.most_common()
        )
        return "\n".join(lines)


@dataclass(frozen=True)
class DruglikeFilter:
    """Accepts single-component drug-like organic molecules.

    Attributes:
        min_heavy_atoms: Below this, a depiction carries too little structure to
            be a meaningful retrieval target. Methane and water are not tasks.
        max_heavy_atoms: Above this, a 224px depiction is illegible and MIST's
            token budget starts to matter. 60 covers essentially all of the
            drug-like eval sets.
    """

    min_heavy_atoms: int = 5
    max_heavy_atoms: int = 60
    allowed_elements: frozenset[str] = ORGANIC_ELEMENTS

    @property
    def _max_smiles_length(self) -> int:
        """Loose character bound for the no-parse pre-filter.

        Ten characters per heavy atom is far more than any real molecule needs (bracketed atoms,
        stereo markers, and ring-closure digits are the expensive cases), so this discards only
        extreme outliers such as polymers and leaves the real bound to `reject_reason`.
        """
        return self.max_heavy_atoms * 10

    def cheap_reject_reason(self, smiles: str) -> str | None:
        """String-only rejection, with no RDKit parse.

        Exists for throughput, and the number is what forces it: the full check costs roughly half a
        millisecond per molecule, which over PubChem's ~120M compounds is about 16 hours. This check
        is nanoseconds, so a scan of the whole file becomes minutes.

        Callers sample cheaply first and apply `reject_reason` only to the sampled pool. That stays
        a uniform sample of molecules passing both checks, because the cheap check is applied to
        every molecule before sampling, not to a subset.

        The length bounds are deliberately loose, an outlier guard rather than the real size filter:
        SMILES length is only a rough proxy for heavy-atom count, and `reject_reason` applies the
        actual bound.

        Returns:
            A short reason code, or None if the molecule may proceed.
        """
        if "." in smiles:
            # Salts and mixtures, the single largest rejection class in PubChem.
            return "multi_component"
        if len(smiles) < self.min_heavy_atoms:
            # A SMILES can never have fewer characters than it has heavy atoms.
            return "too_small"
        if len(smiles) > self._max_smiles_length:
            return "too_large"
        return None

    def reject_reason(self, smiles: str) -> str | None:
        """Why this molecule is excluded, or None if it is accepted.

        Ordered cheapest-check-first, so the common rejections cost the least.
        """
        cheap = self.cheap_reject_reason(smiles)
        if cheap is not None:
            return cheap

        # Parsed once here and reused: the checks below take the molecule rather than the string
        # precisely so this scan does not pay a parse per check across ~120M compounds.
        mol = try_parse(smiles)
        if mol is None:
            return "unparseable"

        atoms = list(mol.GetAtoms())
        heavy = len(atoms)
        if heavy < self.min_heavy_atoms:
            return "too_small"
        if heavy > self.max_heavy_atoms:
            return "too_large"

        symbols = {atom.GetSymbol() for atom in atoms}
        if not symbols <= self.allowed_elements:
            return "disallowed_element"
        if "C" not in symbols:
            # Excludes inorganics that happen to be built from allowed elements, for example
            # phosphates and sulfates with no carbon at all.
            return "no_carbon"

        # Excluded here rather than failing later in the generation loop.
        if not can_kekulize(mol):
            return "not_kekulizable"

        # The dedup key must exist, or this molecule cannot be checked against the eval sets and
        # could carry leakage in undetected.
        if key_of(mol) is None:
            return "no_inchikey"

        return None

    def accepts(self, smiles: str) -> bool:
        """Whether this molecule enters the training set."""
        return self.reject_reason(smiles) is None
