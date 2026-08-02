"""Tests for the alignment objectives.

These need no checkpoint: an objective is a function of two tensors. That is the point of isolating
it, and why the arms cannot drift apart anywhere else.
"""

import math
from pathlib import Path

import pytest
import torch

from mdalign.align.objectives import (
    PredictiveObjective,
    SiglipObjective,
    build_objective,
    default_logit_bias,
    positive_mask,
)
from mdalign.config.load import load_track
from mdalign.config.models import PredictiveLossConfig, SiglipLossConfig

TRACKS = Path(__file__).resolve().parents[2] / "configs" / "tracks"


def loss_config(kind: str = "smooth_l1", beta: float = 1.0) -> PredictiveLossConfig:
    return PredictiveLossConfig(kind=kind, beta=beta)


def siglip_config(learnable: bool = True, bias: float | None = -10.0) -> SiglipLossConfig:
    return SiglipLossConfig(logit_scale_init=math.log(10.0), logit_bias_init=bias, learnable=learnable)


def siglip(learnable: bool = True, bias: float | None = -10.0, batch_size: int = 256) -> SiglipObjective:
    return SiglipObjective(siglip_config(learnable, bias), batch_size)


class TestPredictiveObjective:
    @pytest.mark.parametrize("kind", [pytest.param("smooth_l1", id="smooth-l1"), pytest.param("cosine", id="cosine")])
    def test_perfect_prediction_scores_zero(self, kind: str):
        objective = PredictiveObjective(loss_config(kind))
        target = torch.randn(4, 8)

        assert objective(target.clone(), target).item() == pytest.approx(0.0, abs=1e-6)

    @pytest.mark.parametrize("kind", [pytest.param("smooth_l1", id="smooth-l1"), pytest.param("cosine", id="cosine")])
    def test_worse_prediction_scores_higher(self, kind: str):
        objective = PredictiveObjective(loss_config(kind))
        target = torch.randn(4, 8)

        close = objective(target + 0.01 * torch.randn(4, 8), target)
        far = objective(target + 2.0 * torch.randn(4, 8), target)

        assert far.item() > close.item()

    def test_returns_a_scalar(self):
        objective = PredictiveObjective(loss_config())

        assert objective(torch.randn(4, 8), torch.randn(4, 8)).shape == ()

    def test_gradients_flow_to_the_prediction(self):
        objective = PredictiveObjective(loss_config())
        predicted = torch.randn(4, 8, requires_grad=True)

        objective(predicted, torch.randn(4, 8)).backward()

        assert predicted.grad is not None
        assert torch.isfinite(predicted.grad).all()

    def test_cosine_ignores_magnitude_and_smooth_l1_does_not(self):
        """Not two spellings of one objective.

        A scaled prediction points the same way but is a different vector. MIST's embeddings sit on
        a near-fixed-radius shell (norms 22.21 to 22.34 across a 1k sample), so the two are closer
        in practice than this suggests, but they are not the same target and the config records
        which one ran.
        """
        target = torch.randn(4, 8)
        scaled = target * 3.0

        assert PredictiveObjective(loss_config("cosine"))(scaled, target).item() == pytest.approx(0.0, abs=1e-6)
        assert PredictiveObjective(loss_config("smooth_l1"))(scaled, target).item() > 0.1

    def test_no_learnable_parameters(self):
        """Arm B contributes none. Arm A contributes two, its temperature and bias."""
        assert list(PredictiveObjective(loss_config()).parameters()) == []


class TestWarmupSchedule:
    """The schedule bug, pinned.

    `warmup_steps: 500` shipped in a 1,000-step run, so half of training was warmup and the rest
    decayed to zero. The head never trained at full learning rate and every number it produced was
    depressed by roughly a third. Nothing
    raised: a warmup that swallows the run is still a valid warmup.
    """

    def test_warmup_is_a_fraction_of_the_run_not_an_absolute_count(self):
        """The same track on a 200-step run and a 20,000-step run.

        An absolute step count cannot satisfy both: total steps depend on the dataset size, which a
        track does not know.
        """
        from mdalign.align.train import warmup_cosine

        track = load_track(TRACKS / "arm_b_predictive.yaml")

        for total in (200, 20_000):
            warmup = round(track.optim.warmup_frac * total)
            assert 0 < warmup < total * 0.5
            # Full learning rate is actually reached, and held for most of the run.
            assert warmup_cosine(warmup, warmup, total) == pytest.approx(1.0, abs=1e-3)

    def test_learning_rate_ramps_then_decays(self):
        from mdalign.align.train import warmup_cosine

        total, warmup = 1000, 50

        assert warmup_cosine(0, warmup, total) < 0.1
        assert warmup_cosine(warmup, warmup, total) == pytest.approx(1.0, abs=1e-3)
        assert warmup_cosine(total, warmup, total) == pytest.approx(0.0, abs=1e-3)

    def test_track_rejects_a_warmup_that_would_swallow_the_run(self):
        """The specific shape of that bug is now unrepresentable."""
        import yaml

        from mdalign.config.models import OptimConfig

        with pytest.raises(ValueError, match=r"less than 0.5"):
            OptimConfig(lr=1e-4, weight_decay=0.05, epochs=10, warmup_frac=0.5, batch_size=256)

        assert yaml.safe_load((TRACKS / "arm_b_predictive.yaml").read_text())["optim"]["warmup_frac"] < 0.5


class TestPositiveMask:
    """The label matrix comes from molecular identity, not batch position.

    The manifest holds several depictions per molecule and batches shuffle over depictions, so
    same-molecule rows land in one batch routinely.
    """

    def test_diagonal_is_positive(self):
        mask = positive_mask(["A", "B", "C"], torch.device("cpu"))

        assert torch.equal(mask.diagonal(), torch.ones(3))

    def test_repeated_molecule_is_positive_off_the_diagonal(self):
        mask = positive_mask(["A", "A", "B"], torch.device("cpu"))

        assert mask[0, 1].item() == 1.0
        assert mask[1, 0].item() == 1.0

    def test_distinct_molecules_are_negative(self):
        mask = positive_mask(["A", "A", "B"], torch.device("cpu"))

        assert mask[0, 2].item() == -1.0
        assert mask[2, 1].item() == -1.0

    def test_all_distinct_keys_give_the_positional_matrix(self):
        """With no repeats it must reduce to the textbook identity mask."""
        mask = positive_mask(["A", "B", "C", "D"], torch.device("cpu"))

        assert torch.equal(mask, 2.0 * torch.eye(4) - 1.0)


class TestSiglipObjective:
    def test_aligned_batch_scores_below_a_misaligned_one(self):
        objective = siglip()
        target = torch.randn(8, 16)
        keys = [f"KEY{index}" for index in range(8)]

        aligned = objective(target.clone(), target, keys)
        misaligned = objective(target.flip(0), target, keys)

        assert aligned.item() < misaligned.item()

    def test_repeated_molecule_is_not_penalized_as_a_negative(self):
        """The same-molecule regression test.

        The same tensors scored two ways. Row 1 is a second depiction of row 0's molecule, so its
        target is byte-identical and its prediction is correct. Told the truth, the objective is
        content. Told the two rows are different molecules, which is what a positional label matrix
        asserts, it penalizes a correct prediction for matching a target it does match.

        Scored at `bias=0` rather than the paper's `-10`, which would make this test vacuous: at
        `t=10, b=-10` a perfectly matched pair has logit `10 * 1 - 10 = 0` exactly, and
        `logsigmoid(+0)` equals `logsigmoid(-0)`, so the label sign is invisible. Training moves off
        that point on the first step, but a test pinned to the init would pass under either label
        matrix. Found by this test failing on a correct implementation.
        """
        objective = siglip(bias=0.0)
        molecules = torch.randn(3, 16)
        target = torch.stack([molecules[0], molecules[0], molecules[1]])

        honest = objective(target.clone(), target, ["A", "A", "B"])
        positional = objective(target.clone(), target, ["A", "A_SECOND_DEPICTION", "B"])

        assert honest.item() < positional.item()

    def test_raises_when_keys_do_not_describe_every_row(self):
        objective = siglip()

        with pytest.raises(ValueError, match=r"keys describes 2 rows but the batch has 4"):
            objective(torch.randn(4, 16), torch.randn(4, 16), ["A", "B"])

    def test_temperature_and_bias_are_learnable_by_default(self):
        objective = siglip()

        names = {name for name, _ in objective.named_parameters()}
        assert names == {"logit_scale", "logit_bias"}

    def test_gradients_reach_the_temperature_and_the_bias(self):
        objective = siglip()

        objective(torch.randn(4, 16), torch.randn(4, 16), ["A", "B", "C", "D"]).backward()

        assert objective.logit_scale.grad is not None
        assert objective.logit_bias.grad is not None

    def test_gradients_flow_to_the_prediction(self):
        objective = siglip()
        predicted = torch.randn(4, 16, requires_grad=True)

        objective(predicted, torch.randn(4, 16), ["A", "B", "C", "D"]).backward()

        assert predicted.grad is not None
        assert torch.isfinite(predicted.grad).all()

    def test_a_frozen_objective_has_no_parameters_but_still_round_trips(self):
        """A non-learnable temperature must survive a checkpoint and a `.to()`."""
        objective = siglip(learnable=False)

        assert list(objective.parameters()) == []
        assert set(objective.state_dict()) == {"logit_scale", "logit_bias"}

    def test_a_single_row_batch_is_finite(self):
        """`drop_last` prevents this in training; evaluation does not drop."""
        objective = siglip()

        loss = objective(torch.randn(1, 16), torch.randn(1, 16), ["A"])

        assert torch.isfinite(loss).all()

    def test_returns_a_scalar(self):
        objective = siglip()

        assert objective(torch.randn(4, 8), torch.randn(4, 8), ["A", "B", "C", "D"]).shape == ()

    def test_ignores_magnitude(self):
        """Both sides are L2-normalized, so only direction can matter."""
        objective = siglip()
        predicted, target = torch.randn(4, 16), torch.randn(4, 16)
        keys = ["A", "B", "C", "D"]

        plain = objective(predicted, target, keys)
        scaled = objective(predicted * 7.0, target, keys)

        assert plain.item() == pytest.approx(scaled.item(), abs=1e-5)

    def test_the_committed_temperature_is_the_papers(self):
        """The temperature init is a universal constant; the bias is not.

        `t' = log(10)` carries across batch sizes. The paper's `b = -10` does not, so the committed
        track derives it. See `TestDefaultLogitBias`.
        """
        track = load_track(TRACKS / "arm_a_siglip.yaml")

        assert track.loss.logit_scale_init == pytest.approx(math.log(10.0), abs=1e-4)


class TestBuildObjective:
    def test_builds_the_predictive_arm(self):
        track = load_track(TRACKS / "arm_b_predictive.yaml")

        assert isinstance(build_objective(track), PredictiveObjective)

    def test_builds_the_siglip_arm(self):
        track = load_track(TRACKS / "arm_a_siglip.yaml")

        assert isinstance(build_objective(track), SiglipObjective)

    def test_both_arms_take_the_same_call(self):
        """One loop calls one signature. A per-arm branch is how they drift."""
        predicted, target = torch.randn(4, 512), torch.randn(4, 512)
        keys = ["A", "B", "C", "D"]

        for name in ("arm_a_siglip", "arm_b_predictive"):
            objective = build_objective(load_track(TRACKS / f"{name}.yaml"))

            assert objective(predicted, target, keys).shape == ()


class TestCheckpointSelection:
    """Selection must be arm-neutral, or the arms are compared under two rules.

    Measured on the 20K set: validation centered cosine peaks at epoch 30 of 40 and slips 0.0068 by
    the end, at every weight_decay from 0.0 to 20.0. That is the cosine schedule's final low-LR
    phase, not overfitting, and free to recover by selecting on validation rather than the last
    epoch.
    """

    def test_selects_on_a_metric_both_arms_share(self):
        """Not validation loss.

        Arm A's sigmoid loss and Arm B's regression loss are on different scales with different
        shapes, so selecting each on its own loss applies a different rule to each arm. Centered
        cosine is the metric both are reported by, and the only arm-neutral choice.
        """
        from mdalign.align.train import SELECTION_METRIC

        assert SELECTION_METRIC == "valid_centered_cosine"
        assert "loss" not in SELECTION_METRIC

    def test_best_is_the_maximum_not_the_last(self):
        from mdalign.align.train import EpochResult, RunResult

        epochs = tuple(
            EpochResult(
                epoch=index,
                train_loss=0.1,
                valid_loss=0.1,
                valid_cosine=0.5,
                valid_centered_cosine=score,
                steps=100 * (index + 1),
            )
            for index, score in enumerate([0.30, 0.49, 0.42])
        )
        result = RunResult(
            epochs=epochs,
            checkpoint=Path("checkpoint.pt"),
            best_checkpoint=Path("best.pt"),
            model=None,  # pyright: ignore[reportArgumentType] - not touched by `best`
            objective=None,  # pyright: ignore[reportArgumentType]
        )

        assert result.best.epoch == 1
        assert result.best.valid_centered_cosine == pytest.approx(0.49)
        assert result.best is not epochs[-1]

    def test_best_is_well_defined_for_a_single_epoch(self):
        from mdalign.align.train import EpochResult, RunResult

        only = EpochResult(
            epoch=0, train_loss=0.1, valid_loss=0.1, valid_cosine=0.5, valid_centered_cosine=0.3, steps=10
        )
        result = RunResult(
            epochs=(only,),
            checkpoint=Path("checkpoint.pt"),
            best_checkpoint=Path("best.pt"),
            model=None,  # pyright: ignore[reportArgumentType]
            objective=None,  # pyright: ignore[reportArgumentType]
        )

        assert result.best is only


class TestDefaultLogitBias:
    """The paper's -10 is a batch-16,384 quantity, not a universal constant.

    An early run used `logit_bias_init: -10.0` at batch 256, where the prior is -5.54. The bias is
    now derived from the batch actually used.
    """

    def test_reproduces_the_papers_value_at_the_papers_batch(self):
        """The check that this is the same quantity, not a coincidence."""
        assert default_logit_bias(16_384) == pytest.approx(-9.704, abs=1e-3)

    @pytest.mark.parametrize(
        ("batch_size", "expected"),
        [
            pytest.param(256, -5.541, id="256"),
            pytest.param(4_096, -8.318, id="4096"),
            pytest.param(32_768, -10.397, id="32768"),
        ],
    )
    def test_tracks_the_batch_size(self, batch_size: int, expected: float):
        assert default_logit_bias(batch_size) == pytest.approx(expected, abs=1e-3)

    def test_raises_when_a_batch_holds_no_negatives(self):
        with pytest.raises(ValueError, match=r"no negative pairs"):
            default_logit_bias(1)

    def test_the_committed_arm_a_track_derives_its_bias(self):
        """Pinned: a swept batch against a fixed bias confounds the two."""
        track = load_track(TRACKS / "arm_a_siglip.yaml")

        assert track.loss.logit_bias_init is None
        assert build_objective(track).logit_bias.item() == pytest.approx(
            default_logit_bias(track.optim.batch_size), abs=1e-5
        )

    def test_an_explicit_bias_still_overrides(self):
        """So the paper's value can be pinned deliberately for a replication."""
        objective = siglip(bias=-10.0, batch_size=256)

        assert objective.logit_bias.item() == pytest.approx(-10.0)
