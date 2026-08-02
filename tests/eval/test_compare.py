"""Tests for the comparability guards.

The comparison is the deliverable, so what needs defending is not either number but the claim that
they can be subtracted. `assert_comparable` checks the configs; these check the four things two
identically configured runs can still differ in, none of which shows up in the output as anything
but a difference between the arms.
"""

from pathlib import Path

import pytest
from helpers import ARM_A, ARM_B, arm_run, scores

from mdalign.config.load import load_track
from mdalign.eval.compare import ArmResult, assert_runs_comparable, format_comparison


class TestAssertRunsComparable:
    def test_the_committed_arms_pass(self):
        """Two runs differing only in the objective are the intended case."""
        assert_runs_comparable(arm_run(ARM_A), arm_run(ARM_B))

    def test_raises_when_the_pair_sets_differ(self):
        drifted = arm_run(ARM_B, pairs=Path("data/processed/pairs_1k/pairs.csv"))

        with pytest.raises(ValueError, match=r"pair set:"):
            assert_runs_comparable(arm_run(ARM_A), drifted)

    def test_raises_when_the_splits_differ(self):
        """A scaffold split is deterministic, so unequal sizes mean unequal input."""
        drifted = arm_run(ARM_B, split_sizes=(31_918, 3_990, 3_991))

        with pytest.raises(ValueError, match=r"split sizes:"):
            assert_runs_comparable(arm_run(ARM_A), drifted)

    def test_raises_when_one_arm_ran_cached_and_the_other_live(self):
        """Numerically equivalent, and still refused.

        Cached features and a live frozen backbone give identical outputs, so this is not a
        correctness bug. It is exactly the class of asymmetry invariant 7 prohibits, and
        "equivalent" stops being true the moment the backbone unfreezes.
        """
        drifted = arm_run(ARM_B, cached=False)

        with pytest.raises(ValueError, match=r"feature source:"):
            assert_runs_comparable(arm_run(ARM_A), drifted)

    def test_raises_when_an_arm_was_scored_from_the_last_epoch(self):
        drifted = arm_run(ARM_B, checkpoint=Path("runs/compare/arm/checkpoint.pt"))

        with pytest.raises(ValueError, match=r"checkpoint: .*not best\.pt"):
            assert_runs_comparable(arm_run(ARM_A), drifted)

    def test_raises_when_the_configs_differ_outside_the_objective(self):
        """The config-level check still fires through the run-level one."""
        track = load_track(ARM_B)
        drifted = arm_run(ARM_B, track=track.model_copy(update={"seed": 99}))

        with pytest.raises(ValueError, match=r"differ outside the objective"):
            assert_runs_comparable(arm_run(ARM_A), drifted)

    def test_the_message_names_every_field_that_drifted(self):
        """One field at a time is a slow way to fix a broken comparison."""
        drifted = arm_run(ARM_B, cached=False, pairs=Path("other.csv"))

        with pytest.raises(ValueError) as caught:
            assert_runs_comparable(arm_run(ARM_A), drifted)

        assert "pair set:" in str(caught.value)
        assert "feature source:" in str(caught.value)


class TestFormatComparison:
    def test_reports_test_and_validation_for_every_arm(self):
        results = [
            ArmResult(run=arm_run(ARM_A), valid=scores(0.31), test=scores(0.30)),
            ArmResult(run=arm_run(ARM_B), valid=scores(0.49), test=scores(0.48)),
        ]

        table = format_comparison(results)

        assert "arm_a_siglip" in table
        assert "arm_b_predictive" in table
        assert "+0.3000" in table
        assert "+0.4800" in table

    def test_labels_retrieval_as_easy_and_names_its_chance_level(self):
        """Invariant 5 requires hard distractors. This number must not be mistaken for it."""
        table = format_comparison([ArmResult(run=arm_run(), valid=scores(), test=scores())])

        assert "RANDOM distractors" in table
        assert "0.0005" in table

    def test_says_the_table_does_not_license_a_claim(self):
        """The baselines are the gate. This table is read without that context."""
        table = format_comparison([ArmResult(run=arm_run(), valid=scores(), test=scores())])

        assert "harness baselines" in table

    def test_handles_an_empty_result_list(self):
        assert format_comparison([]) == "no arms to compare"
