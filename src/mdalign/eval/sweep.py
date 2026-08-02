"""Sweeping batch size across both arms, and checking the scaling rule holds.

Arm A's loss is computed over the in-batch logit matrix, so batch size is an experimental condition
for it and a near no-op for Arm B. That asymmetry is the point of the sweep: it is the one
hyperparameter where the two objectives have genuinely different needs, and they were first compared
at a single batch of 256, an order of magnitude below anything SigLIP has been shown to work at.

**At fixed epochs a larger batch is proportionally fewer optimizer steps**, so a sweep against a
pinned learning rate mostly measures step count. `effective_lr` applies square-root scaling to
compensate. That rule is a heuristic, so the sweep also runs a small multiplier sweep around the
predicted rate at one batch size, for **both** arms, which is what turns the heuristic into
something falsifiable.

Every point is a full comparison, so `assert_runs_comparable` guards each one and the arms cannot
drift apart within a batch.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from mdalign.align.setup import PreparedData
from mdalign.align.train import EpochResult
from mdalign.config.models import ProfileConfig, TrackConfig, effective_lr
from mdalign.eval.compare import ArmResult, assert_runs_comparable, run_arm

# Multipliers applied to the predicted rate at the verification batch. If the best point is at an
# end of this range rather than at 1.0, the square-root rule is not right for this setup and the
# sweep's other points inherit that error.
DEFAULT_LR_MULTIPLIERS = (0.5, 1.0, 2.0)


@dataclass(frozen=True)
class SweepPoint:
    """One (batch size, learning-rate multiplier) setting, for both arms."""

    batch_size: int
    lr_multiplier: float
    results: tuple[ArmResult, ...]

    @property
    def label(self) -> str:
        """How this point is named in the table."""
        if self.lr_multiplier == 1.0:
            return f"batch {self.batch_size}"
        return f"batch {self.batch_size} lr x{self.lr_multiplier}"


def variant(track: TrackConfig, batch_size: int, reference_batch: int, lr_multiplier: float = 1.0) -> TrackConfig:
    """Return the track with a batch size, and a rate scaled to match it.

    The multiplier is folded into the base rate rather than applied afterwards so that the returned
    track is self-describing: what it says is what ran.

    Args:
        track: The base track.
        batch_size: Batch size for this point.
        reference_batch: The batch the base learning rate belongs to.
        lr_multiplier: Extra factor on the scaled rate, for the verification
            sweep. 1.0 is exactly what the square-root rule predicts.

    Returns:
        A new track. The base is frozen and is not modified.
    """
    optim = track.optim.model_copy(
        update={
            "batch_size": batch_size,
            "lr_ref_batch": reference_batch,
            "lr": track.optim.lr * lr_multiplier,
        }
    )
    suffix = f"_b{batch_size}" + (f"_lr{lr_multiplier:g}x" if lr_multiplier != 1.0 else "")
    return track.model_copy(update={"optim": optim, "name": f"{track.name}{suffix}"})


def run_point(
    tracks: Sequence[TrackConfig],
    profile: ProfileConfig,
    data: PreparedData,
    out_dir: Path,
    batch_size: int,
    reference_batch: int,
    lr_multiplier: float = 1.0,
    retrain: bool = False,
    on_epoch: Callable[[EpochResult], None] | None = None,
) -> SweepPoint:
    """Run every arm at one batch size and check they stayed comparable.

    Args:
        tracks: The base tracks, one per arm.
        profile: The hardware profile.
        data: The prepared splits, shared by every arm and every point.
        out_dir: Root for this sweep's run directories.
        batch_size: Batch size for this point.
        reference_batch: The batch the base learning rate belongs to.
        lr_multiplier: Extra factor on the scaled rate.
        retrain: Train even where a matching checkpoint exists.
        on_epoch: Progress callback.

    Raises:
        ValueError: If the arms are not comparable at this point.
    """
    variants = [variant(track, batch_size, reference_batch, lr_multiplier) for track in tracks]
    results = [
        run_arm(track, profile, data, out_dir / track.name, retrain=retrain, on_epoch=on_epoch) for track in variants
    ]

    # Guarded per point rather than once for the sweep: every point is its own comparison, and a
    # point where the arms drifted is not rescued by the others being fine.
    for other in results[1:]:
        assert_runs_comparable(results[0].run, other.run)

    return SweepPoint(batch_size=batch_size, lr_multiplier=lr_multiplier, results=tuple(results))


def format_sweep(points: Sequence[SweepPoint], arms: Sequence[str]) -> str:
    """Render the sweep as one row per point and one column pair per arm.

    Args:
        points: The sweep's points, in run order.
        arms: Arm names, for the column headers.
    """
    if not points:
        return "no sweep points"

    label_width = max(len(point.label) for point in points)
    header = f"{'setting':<{label_width}}  {'lr':>9}" + "".join(f"  {arm[:14]:>14}  {'R@1':>7}" for arm in arms)
    lines = [header, "-" * len(header)]

    for point in points:
        rate = effective_lr(point.results[0].run.track.optim)
        row = f"{point.label:<{label_width}}  {rate:>9.2e}"
        for result in point.results:
            row += f"  {result.test.centered_cosine:>+14.4f}  {result.test.recall_at_1:>7.4f}"
        lines.append(row)

    lines.append("")
    lines.append(
        "Learning rate is sqrt-scaled from the reference batch, so a row compares "
        "batch size rather than step count. Both arms get the same rate at every "
        "point, since Arm B is batch-insensitive and tuning only Arm A would be "
        "the asymmetry invariant 7 exists to catch."
    )
    return "\n".join(lines)


def verification_verdict(points: Sequence[SweepPoint]) -> str:
    """Say whether the square-root rule survived its check, **per arm**.

    The rule predicts the best multiplier is 1.0. A best at an end of the swept range means the true
    optimum is outside it, so the rule is wrong there and every other point in the sweep is at the
    wrong rate.

    Reported per arm, not over the maximum. The arms want different rates (Arm A peaks at the
    predicted rate, Arm B prefers twice it), and Arm B's centered cosine is roughly double Arm A's,
    so a max-over-arms check verifies the rule for Arm B alone and reports Arm A as whatever Arm B
    happened to do.

    Args:
        points: The verification points, all at one batch size.

    Returns:
        One verdict line per arm, for the report.

    Raises:
        ValueError: If the points are not all at one batch size, which would
            make the comparison meaningless.
    """
    if not points:
        return "no verification points; the sqrt scaling rule was assumed, not checked"

    batches = {point.batch_size for point in points}
    if len(batches) != 1:
        raise ValueError(f"verification points must share a batch size, got {sorted(batches)}")

    multipliers = sorted(point.lr_multiplier for point in points)
    lines: list[str] = []
    for arm_index in range(len(points[0].results)):
        best = max(points, key=lambda point, index=arm_index: point.results[index].test.centered_cosine)
        arm = best.results[arm_index].name
        at_an_edge = best.lr_multiplier in (multipliers[0], multipliers[-1])

        verdict = "NOT CONFIRMED" if at_an_edge else "confirmed"
        detail = (
            "the optimum lies outside the swept range, so the rule is wrong for "
            "this arm and its every other point is at the wrong rate"
            if at_an_edge
            else "the predicted rate is the best of those tried"
        )
        lines.append(
            f"sqrt scaling {verdict} for {arm} at batch {best.batch_size}: "
            f"best multiplier x{best.lr_multiplier:g} of {multipliers}, {detail}"
        )
    return "\n".join(lines)
