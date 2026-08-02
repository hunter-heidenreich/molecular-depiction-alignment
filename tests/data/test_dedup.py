"""Tests for eval-leakage dedup and its report.

Invariant 4 is a silent inflator: overlap between training and eval molecules raises retrieval and
OOD scores with nothing reporting a problem. So the tests check both that overlap is *found*, and
that the report cannot present a clean result without stating how much of each eval set it could
check.
"""

from pathlib import Path

import pytest

from mdalign.data.dedup import DedupReport, check, remove_leaked, write_report
from mdalign.data.evalsets import Entry, EvalSet
from mdalign.data.pubchem import Molecule

ASPIRIN = "BSYNRYMUTXBXSQ-UHFFFAOYSA-N"
CAFFEINE = "RYYVLZVUVIJVGH-UHFFFAOYSA-N"
ETHANOL = "LFQSCWFLJHTTHZ-UHFFFAOYSA-N"


def molecule(key: str) -> Molecule:
    return Molecule(cid="1", canonical_smiles="CCO", inchikey=key)


def eval_set(name: str, keys: list[str], total_rows: int | None = None) -> EvalSet:
    entries = tuple(Entry(inchikey=key, smiles="CCO") for key in keys)
    rows = len(keys) if total_rows is None else total_rows
    return EvalSet(name=name, entries=entries, total_rows=rows, unkeyable=rows - len(keys))


class TestCheck:
    def test_clean_when_no_molecule_is_shared(self):
        report = check([molecule(ASPIRIN)], [eval_set("wildmol", [CAFFEINE])])

        assert report.is_clean
        assert report.overlaps[0].count == 0

    def test_detects_overlap_when_molecule_is_shared(self):
        report = check([molecule(ASPIRIN), molecule(CAFFEINE)], [eval_set("wildmol", [CAFFEINE])])

        assert not report.is_clean
        assert report.leaked == {CAFFEINE}

    def test_reports_each_eval_set_separately(self):
        report = check(
            [molecule(ASPIRIN), molecule(CAFFEINE)],
            [eval_set("wildmol", [CAFFEINE]), eval_set("bbbp", [ETHANOL])],
        )

        assert [overlap.count for overlap in report.overlaps] == [1, 0]

    def test_leaked_unions_across_sets(self):
        report = check(
            [molecule(ASPIRIN), molecule(CAFFEINE)],
            [eval_set("wildmol", [CAFFEINE]), eval_set("bbbp", [ASPIRIN])],
        )

        assert report.leaked == {ASPIRIN, CAFFEINE}

    def test_clean_when_there_are_no_eval_sets(self):
        """Degenerate, but must not crash the frozenset union."""
        report = check([molecule(ASPIRIN)], [])

        assert report.is_clean
        assert report.leaked == frozenset()

    def test_counts_unique_keys_when_training_set_has_duplicates(self):
        report = check([molecule(ASPIRIN), molecule(ASPIRIN)], [])

        assert report.train_count == 2
        assert report.train_unique == 1


class TestCoverage:
    def test_coverage_is_partial_when_rows_are_unkeyable(self):
        report = check([molecule(ASPIRIN)], [eval_set("wildmol", [CAFFEINE], total_rows=100)])

        assert report.overlaps[0].coverage == pytest.approx(0.01)

    def test_report_states_uncheckable_rows_when_coverage_is_partial(self):
        """A zero that hides 99 unchecked rows must not read as a clean sweep."""
        report = check([molecule(ASPIRIN)], [eval_set("wildmol", [CAFFEINE], total_rows=100)])

        rendered = report.render()

        assert "99 rows" in rendered
        assert "could not be keyed" in rendered
        assert "CLEAN" in rendered

    def test_report_says_complete_when_every_row_is_keyable(self):
        report = check([molecule(ASPIRIN)], [eval_set("bbbp", [CAFFEINE])])

        assert "overlap counts are complete" in report.render()


class TestReport:
    """The report is a committed artifact, so it carries counts and not keys.

    A key that matched is by definition a molecule in an evaluation set, and one of those sets may
    not be redistributed in any form (invariant 2). The report is evidence the check ran; the keys
    are operational output for pruning.
    """

    def test_reports_leakage_without_naming_the_keys(self):
        report = check([molecule(CAFFEINE)], [eval_set("wildmol", [CAFFEINE])])

        rendered = report.render()

        assert "LEAKAGE DETECTED" in rendered
        assert "1 training molecules were found" in rendered
        assert CAFFEINE not in rendered

    def test_written_to_disk_when_requested(self, tmp_path: Path):
        report = check([molecule(ASPIRIN)], [eval_set("bbbp", [CAFFEINE])])
        path = tmp_path / "nested" / "dedup.md"

        write_report(report, path)

        assert "Eval-leakage dedup report" in path.read_text()

    def test_leaked_keys_go_to_a_sibling_file(self, tmp_path: Path):
        report = check([molecule(CAFFEINE)], [eval_set("wildmol", [CAFFEINE])])
        path = tmp_path / "dedup.md"

        write_report(report, path)

        assert path.with_suffix(".leaked_keys.txt").read_text().split() == [CAFFEINE]

    def test_chance_overlap_scales_with_the_training_set(self):
        """The baseline is a function of scale, which is why it is not a constant.

        The same measured count means opposite things at 1k and at 1M: under one expected by chance
        at the small scale, around seventy at the large one.
        """
        small = check([molecule(ASPIRIN)], [eval_set("wildmol", [CAFFEINE])])
        large = DedupReport(train_count=1_000_000, train_unique=999_979, overlaps=small.overlaps, control=small.control)

        assert large.expected_overlap_by_chance(large.overlaps[0]) == pytest.approx(
            small.expected_overlap_by_chance(small.overlaps[0]) * 999_979, rel=1e-9
        )

    def test_a_clean_run_leaves_no_stale_key_file(self, tmp_path: Path):
        path = tmp_path / "dedup.md"
        write_report(check([molecule(CAFFEINE)], [eval_set("wildmol", [CAFFEINE])]), path)

        write_report(check([molecule(ASPIRIN)], [eval_set("wildmol", [CAFFEINE])]), path)

        assert not path.with_suffix(".leaked_keys.txt").exists()


class TestPositiveControl:
    def test_passes_when_check_detects_injected_molecules(self):
        report = check([molecule(ASPIRIN)], [eval_set("wildmol", [CAFFEINE, ETHANOL])])

        assert report.control is not None
        assert report.control.passed
        assert report.control.injected == 2

    def test_report_states_control_passed(self):
        report = check([molecule(ASPIRIN)], [eval_set("wildmol", [CAFFEINE])])

        assert "Positive control" in report.render()
        assert "**Passed.**" in report.render()

    def test_inconclusive_does_not_mask_leakage(self):
        """The edge case: nothing left to inject, but overlap is real.

        If every candidate is already in the training set there is nothing to inject and the control
        cannot run. That must not be reported as a broken check, because the reason it happened is
        itself leakage.
        """
        report = check([molecule(CAFFEINE)], [eval_set("wildmol", [CAFFEINE])])

        assert report.control is not None
        assert not report.control.ran
        assert not report.control.failed

        rendered = report.render()
        assert "Inconclusive" in rendered
        assert "LEAKAGE DETECTED" in rendered
        assert "INVALID" not in rendered

    def test_can_be_disabled_for_speed(self):
        report = check([molecule(ASPIRIN)], [eval_set("wildmol", [CAFFEINE])], run_control=False)

        assert report.control is None
        assert "unverified" in report.render()

    def test_control_does_not_alter_the_reported_overlap(self):
        """Injection happens on a copy; the real result must be untouched."""
        molecules = [molecule(ASPIRIN)]

        report = check(molecules, [eval_set("wildmol", [CAFFEINE])])

        assert report.is_clean
        assert report.train_count == 1
        assert len(molecules) == 1


class TestRemoveLeaked:
    def test_drops_only_leaked_molecules(self):
        molecules = [molecule(ASPIRIN), molecule(CAFFEINE)]
        report = check(molecules, [eval_set("wildmol", [CAFFEINE])])

        cleaned = remove_leaked(molecules, report)

        assert [m.inchikey for m in cleaned] == [ASPIRIN]

    def test_result_is_clean_when_rechecked(self):
        """The point of pruning: a second pass must pass."""
        molecules = [molecule(ASPIRIN), molecule(CAFFEINE)]
        sets = [eval_set("wildmol", [CAFFEINE])]

        cleaned = remove_leaked(molecules, check(molecules, sets))

        assert check(cleaned, sets).is_clean
