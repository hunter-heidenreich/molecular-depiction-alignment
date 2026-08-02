"""Tests for the batch-size sweep.

Two things here would be silent. A variant that changes the batch without rescaling the rate turns
the sweep into a step-count sweep, the exact confound the sweep exists to avoid. And a verification
whose optimum sits at an edge of the swept range means the scaling rule is wrong, which must be
reported as a failure rather than as "the best of what we tried".
"""

import pytest
from helpers import ARM_A, ARM_B, arm_run, scores

from mdalign.config.load import load_track
from mdalign.config.models import effective_lr
from mdalign.eval.compare import ArmResult
from mdalign.eval.sweep import SweepPoint, format_sweep, variant, verification_verdict


def point(batch_size: int, lr_multiplier: float = 1.0, centered: float = 0.48) -> SweepPoint:
    track = variant(load_track(ARM_B), batch_size, 256, lr_multiplier)
    return SweepPoint(
        batch_size=batch_size,
        lr_multiplier=lr_multiplier,
        results=(ArmResult(run=arm_run(track=track), valid=scores(centered), test=scores(centered)),),
    )


def two_arm_point(batch_size: int, lr_multiplier: float, arm_a_cc: float, arm_b_cc: float) -> SweepPoint:
    def result(track_path: str, centered: float) -> ArmResult:
        track = variant(load_track(track_path), batch_size, 256, lr_multiplier)
        return ArmResult(run=arm_run(track=track), valid=scores(centered), test=scores(centered))

    return SweepPoint(
        batch_size=batch_size,
        lr_multiplier=lr_multiplier,
        results=(result(ARM_A, arm_a_cc), result(ARM_B, arm_b_cc)),
    )


class TestVariant:
    def test_sets_the_batch_size(self):
        assert variant(load_track(ARM_B), 4096, 256).optim.batch_size == 4096

    def test_rescales_the_rate_for_the_new_batch(self):
        """Without this the sweep measures step count, not batch size."""
        scaled = variant(load_track(ARM_B), 4096, 256)

        assert effective_lr(scaled.optim) == pytest.approx(1.0e-4 * 4.0)

    def test_a_multiplier_moves_the_rate_off_the_prediction(self):
        doubled = variant(load_track(ARM_B), 4096, 256, lr_multiplier=2.0)

        assert effective_lr(doubled.optim) == pytest.approx(1.0e-4 * 8.0)

    def test_names_the_variant_so_runs_do_not_collide(self):
        """Run directories are keyed by name; a collision would overwrite."""
        assert variant(load_track(ARM_B), 4096, 256).name == "arm_b_predictive_b4096"
        assert variant(load_track(ARM_B), 4096, 256, 0.5).name == "arm_b_predictive_b4096_lr0.5x"

    def test_does_not_mutate_the_base_track(self):
        """Tracks are frozen, and the sweep reuses one base for every point."""
        base = load_track(ARM_B)

        variant(base, 16384, 256)

        assert base.optim.batch_size == 256
        assert base.optim.lr_ref_batch is None

    def test_both_arms_scale_identically(self):
        """The rate must not become a thing one arm got and the other did not."""
        arm_a = variant(load_track(ARM_A), 4096, 256)
        arm_b = variant(load_track(ARM_B), 4096, 256)

        assert effective_lr(arm_a.optim) == pytest.approx(effective_lr(arm_b.optim))


class TestVerificationVerdict:
    def test_confirms_when_the_predicted_rate_wins(self):
        points = [point(4096, 0.5, 0.40), point(4096, 1.0, 0.48), point(4096, 2.0, 0.44)]

        assert "confirmed" in verification_verdict(points)
        assert "NOT CONFIRMED" not in verification_verdict(points)

    @pytest.mark.parametrize(
        "best_multiplier",
        [pytest.param(0.5, id="optimum-below-range"), pytest.param(2.0, id="optimum-above-range")],
    )
    def test_reports_failure_when_the_optimum_is_at_an_edge(self, best_multiplier: float):
        """An edge means the true optimum is outside the range that was tried.

        Reporting that as "1.0 was not the best" would understate it: every other point in the sweep
        is then also at the wrong rate.
        """
        points = [point(4096, factor, 0.50 if factor == best_multiplier else 0.40) for factor in (0.5, 1.0, 2.0)]

        verdict = verification_verdict(points)

        assert "NOT CONFIRMED" in verdict
        assert "wrong rate" in verdict

    def test_verifies_each_arm_separately_when_their_optima_differ(self):
        """Arm A peaks at x1.0, Arm B at x2.0, so the check must be per-arm.

        A max-over-arms check picked the higher-scoring arm (always Arm B, whose centered cosine is
        about double) and reported Arm A as whatever Arm B did. Here Arm A's optimum is interior
        (confirmed) and Arm B's is at the edge (not confirmed); both must be reported, or Arm A's
        pass is unseen.
        """
        points = [
            two_arm_point(4096, 0.5, arm_a_cc=0.24, arm_b_cc=0.48),
            two_arm_point(4096, 1.0, arm_a_cc=0.27, arm_b_cc=0.50),
            two_arm_point(4096, 2.0, arm_a_cc=0.26, arm_b_cc=0.52),
        ]

        verdict = verification_verdict(points)

        assert "confirmed for arm_a_siglip" in verdict
        assert "NOT CONFIRMED for arm_b_predictive" in verdict

    def test_says_so_when_the_rule_was_never_checked(self):
        """Silence would read as though the rule had been verified."""
        assert "assumed, not checked" in verification_verdict([])

    def test_raises_when_the_points_span_several_batches(self):
        """Comparing multipliers across batch sizes compares two things at once."""
        with pytest.raises(ValueError, match=r"must share a batch size"):
            verification_verdict([point(1024, 1.0), point(4096, 2.0)])


class TestFormatSweep:
    def test_reports_the_rate_actually_used(self):
        """The scaled rate, not the track's base rate; they differ by design."""
        table = format_sweep([point(4096)], ["arm_b_predictive"])

        assert "4.00e-04" in table

    def test_one_row_per_point(self):
        table = format_sweep([point(256), point(4096)], ["arm_b_predictive"])

        assert "batch 256" in table
        assert "batch 4096" in table

    def test_distinguishes_a_multiplier_row(self):
        table = format_sweep([point(4096, 2.0)], ["arm_b_predictive"])

        assert "lr x2" in table

    def test_says_the_rate_is_scaled(self):
        """Read without that, the rows look like a pinned-rate batch sweep."""
        assert "sqrt-scaled" in format_sweep([point(256)], ["arm_b_predictive"])

    def test_handles_an_empty_sweep(self):
        assert format_sweep([], ["arm_b_predictive"]) == "no sweep points"
