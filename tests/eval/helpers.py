"""Fixtures shared by the comparison and sweep tests.

A plain module rather than a test file, so importing it does not drag another module's tests into
collection.
"""

from pathlib import Path

from mdalign.config.load import load_track
from mdalign.eval.compare import ArmRun
from mdalign.eval.metrics import SplitScores

CONFIGS = Path(__file__).resolve().parents[2] / "configs"
ARM_A = CONFIGS / "tracks" / "arm_a_siglip.yaml"
ARM_B = CONFIGS / "tracks" / "arm_b_predictive.yaml"


def arm_run(track_path: Path = ARM_B, **overrides: object) -> ArmRun:
    """A finished run, described plausibly enough for the guards to check."""
    defaults = {
        "track": load_track(track_path),
        "checkpoint": Path("runs/compare/arm/best.pt"),
        "pairs": Path("data/processed/pairs_20k/pairs.csv"),
        "cached": True,
        "split_sizes": (31_918, 3_990, 3_990),
        "best_epoch": 292,
    }
    return ArmRun(**{**defaults, **overrides})  # pyright: ignore[reportArgumentType]


def scores(centered: float = 0.49) -> SplitScores:
    """One split's scores, with everything but the headline metric held fixed."""
    return SplitScores(
        depictions=3_990,
        molecules=1_999,
        loss=0.168,
        cosine=0.797,
        centered_cosine=centered,
        recall_at_1=0.71,
        recall_at_5=0.88,
    )
