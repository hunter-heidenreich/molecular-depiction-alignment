"""Eval-leakage dedup, and the report that has to be believable.

Invariant 4: training molecules are deduplicated against every evaluation set by InChIKey before any
training run. Overlap silently inflates both retrieval and the OOD slice, which is why the report is
a build artifact, not a log line. Every set also reports how many of its rows produced an identity
key: "zero overlap" over the rows a loader happened to key is a weaker claim than it appears.
"""

from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from mdalign.data.evalsets import EvalSet
from mdalign.data.pubchem import Molecule

# Rows in the PubChem CID-SMILES bulk export the training molecules are drawn from. Used only for
# the chance-overlap baseline, so it wants the pool actually sampled, not PubChem's headline count.
PUBCHEM_COMPOUNDS = 124_001_517


@dataclass(frozen=True)
class Overlap:
    """Overlap between the training set and one evaluation set."""

    eval_name: str
    shared: frozenset[str]
    eval_total_rows: int
    eval_keyed_rows: int

    @property
    def count(self) -> int:
        """How many training molecules appear in this eval set."""
        return len(self.shared)

    @property
    def coverage(self) -> float:
        """Fraction of the eval set that could be checked."""
        return self.eval_keyed_rows / self.eval_total_rows if self.eval_total_rows else 0.0


@dataclass(frozen=True)
class ControlResult:
    """Whether the check can detect leakage that is known to be present.

    At small scale zero overlap is the expected outcome even from a check that does nothing: with
    1,000 training molecules drawn from PubChem's ~124M, the expected chance overlap with
    WildMol-10k is 0.067 molecules, so a broken dedup and a working one report the same thing. Every
    run therefore injects molecules from *the evaluation sets themselves* into a copy of the
    training set and confirms they are caught.
    """

    injected: int
    detected: int

    @property
    def ran(self) -> bool:
        """Whether there was anything to inject.

        Zero injections means every candidate was already in the training set, itself a leakage
        signal rather than a control failure. An inconclusive control must never mask a real
        overlap.
        """
        return self.injected > 0

    @property
    def passed(self) -> bool:
        """Whether every injected molecule was caught."""
        return self.ran and self.injected == self.detected

    @property
    def failed(self) -> bool:
        """Whether the control ran and missed something. The only fatal case."""
        return self.ran and self.injected != self.detected


@dataclass(frozen=True)
class DedupReport:
    """The full leakage picture for one training set."""

    train_count: int
    train_unique: int
    overlaps: tuple[Overlap, ...]
    control: ControlResult | None = None

    @property
    def is_clean(self) -> bool:
        """Whether no training molecule appears in any evaluation set."""
        return all(overlap.count == 0 for overlap in self.overlaps)

    @property
    def leaked(self) -> frozenset[str]:
        """Every training InChIKey found in any evaluation set."""
        return frozenset().union(*(overlap.shared for overlap in self.overlaps)) if self.overlaps else frozenset()

    def expected_overlap_by_chance(self, overlap: Overlap) -> float:
        """Overlap this eval set would show if the training set were drawn at random.

        `train_unique * eval_keyed / PUBCHEM_COMPOUNDS`, the expected intersection of two uniform
        samples from the same pool, directly comparable against `overlap.count`. It scales with the
        training set rather than being a constant: the same measured count means opposite things at
        1k and 1M training molecules.
        """
        return self.train_unique * overlap.eval_keyed_rows / PUBCHEM_COMPOUNDS

    def render(self) -> str:
        """The report, as written to disk."""
        stamp = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
        lines = [
            "# Eval-leakage dedup report",
            "",
            f"Generated {stamp}",
            "",
            "Invariant 4: training molecules must not appear in any evaluation set.",
            "Overlap inflates retrieval and the OOD slice, and it does so silently.",
            "",
            "## Training set",
            "",
            f"- molecules: {self.train_count:,}",
            f"- unique InChIKeys: {self.train_unique:,}",
            "",
            "## Overlap by evaluation set",
            "",
            "| eval set | overlap | eval rows keyable | coverage |",
            "|---|---|---|---|",
        ]
        lines.extend(
            f"| {overlap.eval_name} | **{overlap.count}** | "
            f"{overlap.eval_keyed_rows:,} / {overlap.eval_total_rows:,} | {overlap.coverage:.1%} |"
            for overlap in self.overlaps
        )
        lines += ["", "## Coverage caveat", ""]

        incomplete = [overlap for overlap in self.overlaps if overlap.coverage < 1.0]
        if incomplete:
            lines.append(
                "Not every evaluation row yields an InChIKey, so the overlap counts above "
                "are computed over the keyable subset of each set:"
            )
            lines.append("")
            lines.extend(
                f"- `{overlap.eval_name}`: {overlap.eval_total_rows - overlap.eval_keyed_rows:,} rows "
                f"({1 - overlap.coverage:.1%}) could not be keyed and were not checked."
                for overlap in incomplete
            )
            lines += [
                "",
                "Unkeyable rows are wildcard-bearing or unparseable structures. A wildcard "
                "structure denotes a *family* of molecules, so exact-key identity is not "
                "defined for it; that is a property of the data, not a bug in this check. "
                "The numbers are stated so a zero above is read as "
                "'zero among the rows identity is defined for', which is the honest claim.",
            ]
        else:
            lines.append("Every evaluation row yielded an InChIKey. The overlap counts are complete.")

        lines += ["", "## Positive control", ""]
        if self.control is None:
            lines.append(
                "**Not run.** A zero below is therefore unverified: at this scale a check "
                "that does nothing would also report zero."
            )
        elif not self.control.ran:
            lines.append(
                "**Inconclusive.** Every candidate molecule was already in the training set, "
                "so there was nothing to inject. That is itself a leakage signal; see the "
                "result below."
            )
        elif self.control.passed:
            lines.append(
                f"**Passed.** {self.control.detected}/{self.control.injected} molecules taken from the "
                "evaluation sets and injected into a copy of the training set were caught."
            )
            lines.append("")
            lines.append(
                "This is what makes the counts above meaningful: a check that did nothing "
                "would report zero too, and the control distinguishes 'nothing was found' "
                "from 'nothing can be found'."
            )
            if self.overlaps:
                lines.append("")
                lines.append(
                    "For scale, the overlap expected by chance alone, if the training set were "
                    "drawn uniformly from PubChem's ~124M compounds:"
                )
                lines.append("")
                lines.extend(
                    f"- `{overlap.eval_name}`: {self.expected_overlap_by_chance(overlap):.3g} "
                    f"against a measured {overlap.count}"
                    for overlap in self.overlaps
                )
        else:
            lines.append(
                f"**FAILED.** Only {self.control.detected}/{self.control.injected} injected molecules "
                "were caught. The check is broken and any result below is meaningless."
            )

        lines += ["", "## Result", ""]
        if self.control is not None and self.control.failed:
            lines.append("**INVALID** (positive control failed)")
        else:
            lines.append("**CLEAN**" if self.is_clean else "**LEAKAGE DETECTED**")
        if not self.is_clean:
            lines += [
                "",
                f"{len(self.leaked)} training molecules were found in an evaluation set. "
                "Remove them before any training run.",
                "",
                "The keys themselves are written beside this report rather than into it, as "
                "`.leaked_keys.txt`. A key that matched identifies a molecule in an evaluation "
                "set, and one of those sets may not be redistributed in any form (invariant 2), "
                "whereas this report is a committed artifact.",
            ]
        lines.append("")
        return "\n".join(lines)


def check(
    molecules: list[Molecule],
    eval_sets: list[EvalSet],
    run_control: bool = True,
    control_per_set: int = 3,
) -> DedupReport:
    """Check a training set against every evaluation set.

    Leave `run_control` on for any real build: a zero overlap without it is unverified. Inspect
    `is_clean` and `control` on the returned report before training.
    """
    train_keys = frozenset(molecule.inchikey for molecule in molecules)
    overlaps = tuple(
        Overlap(
            eval_name=eval_set.name,
            shared=train_keys & eval_set.inchikeys,
            eval_total_rows=eval_set.total_rows,
            eval_keyed_rows=len(eval_set.entries),
        )
        for eval_set in eval_sets
    )
    return DedupReport(
        train_count=len(molecules),
        train_unique=len(train_keys),
        overlaps=overlaps,
        control=positive_control(molecules, eval_sets, control_per_set) if run_control else None,
    )


def positive_control(
    molecules: list[Molecule],
    eval_sets: list[EvalSet],
    per_set: int = 3,
) -> ControlResult:
    """Verify the check detects leakage that is deliberately present.

    Molecules already in the training set are skipped, so the injected count is only what genuinely
    had to be found.
    """
    train_keys = frozenset(molecule.inchikey for molecule in molecules)
    injected = [
        Molecule(cid="positive-control", canonical_smiles=entry.smiles, inchikey=entry.inchikey)
        for eval_set in eval_sets
        for entry in eval_set.entries[:per_set]
        if entry.inchikey not in train_keys
    ]
    if not injected:
        return ControlResult(injected=0, detected=0)

    spiked = check(molecules + injected, eval_sets, run_control=False)
    injected_keys = frozenset(molecule.inchikey for molecule in injected)
    return ControlResult(injected=len(injected_keys), detected=len(injected_keys & spiked.leaked))


def remove_leaked(molecules: list[Molecule], report: DedupReport) -> list[Molecule]:
    """Drop training molecules that appear in any evaluation set."""
    leaked = report.leaked
    return [molecule for molecule in molecules if molecule.inchikey not in leaked]


def write_report(report: DedupReport, path: Path) -> None:
    """Write the report to disk as a build artifact.

    Two files. The report carries only counts, so it is safe to commit and publish. The leaked keys
    go to a sibling `.leaked_keys.txt`, out of git, because a matched key is by definition a
    molecule in an evaluation set and one of those sets may not be redistributed in any form
    (invariant 2).
    That file is written only when there is leakage and removed when there is not, so a stale list
    from an earlier run cannot be mistaken for a current one.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report.render(), encoding="utf-8")

    keys_path = path.with_suffix(".leaked_keys.txt")
    if report.is_clean:
        keys_path.unlink(missing_ok=True)
        return
    keys_path.write_text("\n".join(sorted(report.leaked)) + "\n", encoding="utf-8")
