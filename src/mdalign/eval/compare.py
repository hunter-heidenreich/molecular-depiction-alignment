"""Putting the two arms side by side.

The comparison is the deliverable, so the thing most worth defending is not either number but the
claim that they can be subtracted. `assert_comparable` already checks the configs; that is necessary
and not sufficient, because two identically configured tracks can still be run against different
data, different splits, or different checkpoints.

Everything here raises rather than warns. A comparison that prints a caveat is a comparison someone
will quote without the caveat.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from mdalign.align.checkpoint import load
from mdalign.align.setup import PreparedData
from mdalign.align.train import EpochResult, train
from mdalign.config.load import assert_comparable, resolve_device
from mdalign.config.models import ProfileConfig, TrackConfig
from mdalign.eval.metrics import SplitScores, score_split, training_centroids

# Checkpoint selection is on validation centered cosine, maximized, so the last epoch is not the
# model an arm should be judged on. Both arms load this or the comparison is between two different
# selection rules (invariant 7).
EVAL_CHECKPOINT = "best.pt"


@dataclass(frozen=True)
class ArmRun:
    """One arm's completed run, described well enough to be checked."""

    track: TrackConfig
    checkpoint: Path
    pairs: Path
    cached: bool
    split_sizes: tuple[int, int, int]
    best_epoch: int


@dataclass(frozen=True)
class ArmResult:
    """One arm's scores. `valid` is what selection saw; `test` is the result."""

    run: ArmRun
    valid: SplitScores
    test: SplitScores

    @property
    def name(self) -> str:
        """The track name, which is how the arms are told apart in reports."""
        return self.run.track.name

    @property
    def objective(self) -> str:
        """The arm, which is the only thing the two runs may differ in."""
        return str(self.run.track.objective)


def assert_runs_comparable(first: ArmRun, second: ArmRun) -> None:
    """Check that two completed runs can be compared (invariant 7).

    Beyond the config check, four things can differ between two correctly configured runs and none
    of them would show up in the numbers as anything but a difference between the arms:

    - **Different pair sets.** Same everything, different molecules.
    - **Different splits.** A scaffold split is deterministic given its input, so unequal split
      sizes mean the inputs differed.
    - **Cached versus live features.** Numerically equivalent while the backbone is frozen, so this
      is not a correctness bug. It is checked because it is precisely the class of asymmetry
      invariant 7 exists to prohibit, and because "equivalent" stops being true the moment the
      backbone unfreezes.
    - **Different checkpoints.** Selecting one arm on its best epoch and the other on its last
      applies two rules and reports one comparison.

    Raises:
        ValueError: If the two runs are not comparable. The message names every
            field that differed.
    """
    assert_comparable(first.track, second.track)

    differences: list[str] = []
    if first.pairs != second.pairs:
        differences.append(f"pair set: {first.pairs} != {second.pairs}")
    if first.split_sizes != second.split_sizes:
        differences.append(f"split sizes: {first.split_sizes} != {second.split_sizes}")
    if first.cached != second.cached:
        differences.append(
            f"feature source: {first.track.name} ran "
            f"{'cached' if first.cached else 'live'} and {second.track.name} ran "
            f"{'cached' if second.cached else 'live'}"
        )
    for run in (first, second):
        if run.checkpoint.name != EVAL_CHECKPOINT:
            differences.append(f"checkpoint: {run.track.name} loaded {run.checkpoint.name}, not {EVAL_CHECKPOINT}")

    if differences:
        joined = "\n  ".join(differences)
        raise ValueError(
            f"runs {first.track.name!r} and {second.track.name!r} are not comparable, "
            f"so the arm comparison would be invalid (invariant 7):\n  {joined}"
        )


def run_arm(
    track: TrackConfig,
    profile: ProfileConfig,
    data: PreparedData,
    out_dir: Path,
    retrain: bool = False,
    on_epoch: Callable[[EpochResult], None] | None = None,
) -> ArmResult:
    """Train one arm if it has not been trained, then score it.

    Idempotent: an existing `best.pt` under `out_dir` whose stored track matches the one requested
    is reused, so re-running the comparison after adding an arm does not retrain the arm that
    already finished. A stored track that does **not** match is an error rather than a silent
    retrain, because the usual cause is an edited config pointed at a stale output directory.

    Args:
        track: The arm's track config.
        profile: The hardware profile.
        data: The prepared splits, shared with the other arm.
        out_dir: This arm's output directory. Checkpoints and TensorBoard logs
            land under it.
        retrain: Train even if a matching checkpoint exists.
        on_epoch: Progress callback, forwarded to `train`.

    Raises:
        ValueError: If an existing checkpoint was produced by a different track.
    """
    device = resolve_device(profile)
    checkpoint = out_dir / EVAL_CHECKPOINT

    if checkpoint.exists() and not retrain:
        existing = load(checkpoint, device=device)
        if existing.track != track:
            raise ValueError(
                f"{checkpoint} was produced by track {existing.track.name!r}, which does not match "
                f"the requested {track.name!r}. Point --out-dir elsewhere or pass --retrain."
            )
        state = existing
        best_epoch = existing.epoch
    else:
        result = train(track, profile, data.train, data.valid, out_dir, cached=data.cached, on_epoch=on_epoch)
        # Reloaded rather than reused in memory: the comparison must score the checkpoint a reader
        # could load, not a model that only exists here.
        state = load(result.best_checkpoint, device=device)
        best_epoch = result.best.epoch + 1

    # Both centroids come from the training split, for both splits scored below.
    centroids = training_centroids(state.model, data.train, track, profile, device, data.cached)
    scored = [
        score_split(state.model, state.objective, split, track, profile, device, centroids, data.cached)
        for split in (data.valid, data.test)
    ]

    run = ArmRun(
        track=track,
        checkpoint=checkpoint,
        pairs=data.pairs,
        cached=data.cached,
        split_sizes=data.split_sizes,
        best_epoch=best_epoch,
    )
    return ArmResult(run=run, valid=scored[0], test=scored[1])


def format_comparison(results: Sequence[ArmResult]) -> str:
    """Render the side-by-side table.

    Test is the headline: validation is what checkpoint selection maximized, so quoting it would
    report a number the procedure was chosen to make large. Validation stays in the table so the
    size of that gap is visible.
    """
    if not results:
        return "no arms to compare"

    label_width = max(len(result.name) for result in results)
    header = f"{'arm':<{label_width}}  {'objective':<10}  {'test cc':>9}  {'val cc':>8}  {'R@1':>7}  {'R@5':>7}  epoch"
    lines = [header, "-" * len(header)]
    for result in results:
        lines.append(
            f"{result.name:<{label_width}}  {result.objective:<10}  "
            f"{result.test.centered_cosine:>+9.4f}  {result.valid.centered_cosine:>+8.4f}  "
            f"{result.test.recall_at_1:>7.4f}  {result.test.recall_at_5:>7.4f}  "
            f"{result.run.best_epoch}"
        )

    reference = results[0].test
    lines.append("")
    lines.append(
        f"test split: {reference.depictions:,} depictions of {reference.molecules:,} molecules. "
        f"Centered cosine (cc) has chance 0; raw cosine does not."
    )
    lines.append(
        f"Retrieval is IN-DISTRIBUTION with RANDOM distractors, chance R@1 = "
        f"{reference.chance_recall_at_1:.4f}. Invariant 5 requires 90%-Tanimoto "
        f"distractors for the headline number; that is the hard-distractor script."
    )
    lines.append("This table does not license a claim about which arm is better. The harness baselines are the gate.")
    return "\n".join(lines)
