"""Tests for checkpoint save and reload.

What matters is round-trip equality of outputs: not that the file was written, but that a reloaded
model is the same function of pixels as the model that saved it. A checkpoint that restored weights
but dropped, say, the objective's learned temperature would still load, still run, and quietly
evaluate a different model than the one that trained.

The vision backbone is downloaded by timm, so anything that builds a real model carries `network`.
"""

from contextlib import nullcontext
from pathlib import Path

import pytest
import torch

from mdalign.align.checkpoint import CHECKPOINT_VERSION, build_optimizer, load, restore_optimizer, save
from mdalign.align.objectives import build_objective
from mdalign.align.train import amp_context, apply_schedule
from mdalign.config.load import load_profile, load_track
from mdalign.config.models import effective_lr
from mdalign.towers.vision import AlignmentModel

CONFIGS = Path(__file__).resolve().parents[2] / "configs"
ARM_A = CONFIGS / "tracks" / "arm_a_siglip.yaml"
ARM_B = CONFIGS / "tracks" / "arm_b_predictive.yaml"

pytestmark = pytest.mark.network


@pytest.fixture(scope="module")
def track():
    return load_track(ARM_B)


@pytest.fixture(scope="module")
def siglip_track():
    return load_track(ARM_A)


@pytest.fixture(scope="module")
def model(track) -> AlignmentModel:
    torch.manual_seed(0)
    return AlignmentModel(track.vision_tower, track.projection, target_dim=track.text_tower.embed_dim)


@pytest.fixture(scope="module")
def siglip_model(siglip_track) -> AlignmentModel:
    torch.manual_seed(0)
    return AlignmentModel(
        siglip_track.vision_tower, siglip_track.projection, target_dim=siglip_track.text_tower.embed_dim
    )


@pytest.fixture(scope="module")
def probe(track) -> torch.Tensor:
    torch.manual_seed(1)
    return torch.randn(2, 3, track.vision_tower.image_size, track.vision_tower.image_size)


class TestRoundTrip:
    def test_reloaded_model_produces_identical_outputs(self, track, model: AlignmentModel, probe, tmp_path: Path):
        """Exact equality, not `allclose`. Same weights, same device, same graph
        is deterministic, and tolerating drift would hide the very bug this checks for.
        """
        objective = build_objective(track)
        model.eval()
        with torch.no_grad():
            before = model(probe)

        path = tmp_path / "checkpoint.pt"
        save(path, track, model, objective, epoch=1, step=10)
        with torch.no_grad():
            after = load(path).model(probe)

        assert torch.equal(before, after)

    def test_head_weights_survive_the_round_trip(self, track, model: AlignmentModel, tmp_path: Path):
        path = tmp_path / "checkpoint.pt"
        save(path, track, model, build_objective(track), epoch=1, step=10)

        restored = load(path)

        for original, reloaded in zip(
            model.head.state_dict().values(), restored.model.head.state_dict().values(), strict=True
        ):
            assert torch.equal(original, reloaded)

    def test_progress_counters_survive(self, track, model: AlignmentModel, tmp_path: Path):
        path = tmp_path / "checkpoint.pt"
        save(path, track, model, build_objective(track), epoch=7, step=1234)

        restored = load(path)

        assert restored.epoch == 7
        assert restored.step == 1234

    def test_track_survives_the_round_trip(self, track, model: AlignmentModel, tmp_path: Path):
        """The checkpoint has to know which experiment produced it."""
        path = tmp_path / "checkpoint.pt"
        save(path, track, model, build_objective(track), epoch=1, step=1)

        assert load(path).track == track

    def test_reloaded_model_is_in_eval_mode(self, track, model: AlignmentModel, tmp_path: Path):
        """Loading for evaluation must not leave dropout active."""
        path = tmp_path / "checkpoint.pt"
        save(path, track, model, build_objective(track), epoch=1, step=1)

        assert not load(path).model.training

    def test_backbone_stays_frozen_after_reload(self, track, model: AlignmentModel, tmp_path: Path):
        path = tmp_path / "checkpoint.pt"
        save(path, track, model, build_objective(track), epoch=1, step=1)

        restored = load(path)

        assert all(not p.requires_grad for p in restored.model.tower.parameters())

    def test_backbone_is_not_stored_in_the_file(self, track, model: AlignmentModel, tmp_path: Path):
        """21M frozen parameters identical to the public checkpoint.

        Storing them would make every epoch's checkpoint ~85 MB to preserve nothing. If this starts
        failing, checkpoint size grew by two orders of magnitude and the cause is worth knowing.
        """
        path = tmp_path / "checkpoint.pt"
        save(path, track, model, build_objective(track), epoch=1, step=1)

        assert path.stat().st_size < 5_000_000


class TestVersioning:
    def test_raises_when_version_does_not_match(self, track, model: AlignmentModel, tmp_path: Path):
        path = tmp_path / "checkpoint.pt"
        save(path, track, model, build_objective(track), epoch=1, step=1)
        payload = torch.load(path, weights_only=False)
        payload["version"] = CHECKPOINT_VERSION + 1
        torch.save(payload, path)

        with pytest.raises(ValueError, match=r"checkpoint version"):
            load(path)


class TestOptimizerState:
    def test_optimizer_state_round_trips(self, track, model: AlignmentModel, probe, tmp_path: Path):
        """Resuming without optimizer state restarts Adam's moments at zero."""
        objective = build_objective(track)
        optimizer = build_optimizer(track, model, objective)
        model(probe).sum().backward()
        optimizer.step()

        path = tmp_path / "checkpoint.pt"
        save(path, track, model, objective, epoch=1, step=1, optimizer=optimizer)
        fresh = build_optimizer(track, model, objective)
        restore_optimizer(path, fresh)

        assert fresh.state_dict()["state"].keys() == optimizer.state_dict()["state"].keys()

    def test_raises_when_resuming_from_an_eval_only_checkpoint(self, track, model: AlignmentModel, tmp_path: Path):
        objective = build_objective(track)
        path = tmp_path / "checkpoint.pt"
        save(path, track, model, objective, epoch=1, step=1)

        with pytest.raises(ValueError, match=r"without optimizer state"):
            restore_optimizer(path, build_optimizer(track, model, objective))


class TestBuildOptimizer:
    def test_optimizes_only_trainable_parameters(self, track, model: AlignmentModel):
        """The frozen backbone must not be handed to the optimizer.

        AdamW would allocate two moment buffers per parameter for 21M frozen weights it can never
        update.
        """
        optimizer = build_optimizer(track, model, build_objective(track))

        managed = sum(p.numel() for group in optimizer.param_groups for p in group["params"])
        assert managed == sum(p.numel() for p in model.head.parameters())

    def test_uses_the_tracks_hyperparameters(self, track, model: AlignmentModel):
        optimizer = build_optimizer(track, model, build_objective(track))

        assert optimizer.param_groups[0]["lr"] == pytest.approx(track.optim.lr)
        assert optimizer.param_groups[0]["weight_decay"] == pytest.approx(track.optim.weight_decay)

    def test_optimizes_arm_as_temperature_and_bias(self, siglip_track, siglip_model: AlignmentModel):
        """Arm A's loss has two learned parameters. Left out, they never move."""
        optimizer = build_optimizer(siglip_track, siglip_model, build_objective(siglip_track))

        managed = sum(p.numel() for group in optimizer.param_groups for p in group["params"])
        assert managed == sum(p.numel() for p in siglip_model.head.parameters()) + 2

    def test_the_objectives_parameters_carry_no_weight_decay(self, siglip_track, siglip_model: AlignmentModel):
        """Temperature and bias are calibration, not capacity.

        Decoupled decay would pull `logit_bias` from -10 toward 0, the prior "every pair is equally
        likely to match", and the temperature toward 1. Every reference CLIP and SigLIP
        implementation excludes them.
        """
        optimizer = build_optimizer(siglip_track, siglip_model, build_objective(siglip_track))

        head, backbone, objective = optimizer.param_groups
        assert head["weight_decay"] == pytest.approx(siglip_track.optim.weight_decay)
        assert backbone["weight_decay"] == pytest.approx(siglip_track.optim.weight_decay)
        assert objective["weight_decay"] == pytest.approx(0.0)

    def test_arm_b_contributes_no_objective_parameters(self, track, model: AlignmentModel):
        """So the objective group is empty and the split is a no-op for Arm B."""
        optimizer = build_optimizer(track, model, build_objective(track))

        assert optimizer.param_groups[2]["params"] == []

    def test_the_backbone_group_is_empty_when_frozen(self, track, model: AlignmentModel):
        """So the v2 split is a provable no-op on the v1 path."""
        optimizer = build_optimizer(track, model, build_objective(track))

        assert optimizer.param_groups[1]["params"] == []


class TestSiglipRoundTrip:
    """Arm A stores learned state outside the model, which is easy to drop."""

    def test_the_learned_temperature_survives(self, siglip_track, siglip_model: AlignmentModel, tmp_path: Path):
        objective = build_objective(siglip_track)
        with torch.no_grad():
            objective.logit_scale.add_(1.5)
            objective.logit_bias.sub_(2.0)

        path = tmp_path / "checkpoint.pt"
        save(path, siglip_track, siglip_model, objective, epoch=1, step=1)
        restored = load(path).objective

        assert restored.logit_scale.item() == pytest.approx(objective.logit_scale.item())
        assert restored.logit_bias.item() == pytest.approx(objective.logit_bias.item())

    def test_a_reloaded_arm_a_scores_a_batch_identically(self, siglip_track, siglip_model: AlignmentModel, tmp_path):
        """Weights alone are not enough: the loss carries state too."""
        objective = build_objective(siglip_track)
        with torch.no_grad():
            objective.logit_scale.add_(0.7)
        predicted, target = torch.randn(4, 512), torch.randn(4, 512)
        keys = ["A", "A", "B", "C"]

        path = tmp_path / "checkpoint.pt"
        save(path, siglip_track, siglip_model, objective, epoch=1, step=1)
        before = objective(predicted, target, keys)
        after = load(path).objective(predicted, target, keys)

        assert torch.equal(before, after)


class TestTrainableBackboneRoundTrip:
    """v2: the backbone moves, so a checkpoint that stores only the head is partial.

    The v1 layout would still load and run under a trainable mode, just as a different function of
    pixels than the model that trained, with nothing reporting it: the exact failure round-trip
    equality exists to catch. These run a real optimizer step first, because a checkpoint of an
    untouched LoRA model round-trips even when the adapters are dropped: their initialization is
    zeros.
    """

    @pytest.fixture(
        params=[
            pytest.param("v2_arm_b_predictive_lora", id="lora"),
            pytest.param("v2_arm_b_predictive_top_blocks", id="top_blocks"),
        ]
    )
    def trained(self, request, probe: torch.Tensor):
        """A v2 model one optimizer step away from its initialization."""
        track = load_track(CONFIGS / "tracks" / f"{request.param}.yaml")
        torch.manual_seed(0)
        model = AlignmentModel(track.vision_tower, track.projection, target_dim=track.text_tower.embed_dim)
        objective = build_objective(track)

        optimizer = torch.optim.AdamW(model.trainable_parameters(), lr=1e-2)
        model.train()
        model(probe).pow(2).mean().backward()
        optimizer.step()
        model.eval()

        return track, model, objective

    def test_reloaded_model_produces_identical_outputs(self, trained, probe: torch.Tensor, tmp_path: Path) -> None:
        track, model, objective = trained

        path = tmp_path / "best.pt"
        save(path, track, model, objective, epoch=1, step=1)
        with torch.no_grad():
            before = model(probe)
            after = load(path).model(probe)

        assert torch.equal(before, after)

    def test_the_moved_backbone_weights_are_in_the_file(self, trained, tmp_path: Path) -> None:
        track, model, objective = trained

        path = tmp_path / "best.pt"
        save(path, track, model, objective, epoch=1, step=1)
        stored = torch.load(path, map_location="cpu", weights_only=False)["backbone"]

        assert set(stored) == set(model.trainable_backbone_state())
        assert stored

    def test_the_frozen_backbone_is_still_not_stored(self, trained, tmp_path: Path) -> None:
        """Only what moves. Under LoRA that is 442K parameters, not 21M."""
        track, model, objective = trained

        path = tmp_path / "best.pt"
        save(path, track, model, objective, epoch=1, step=1)

        assert path.stat().st_size < 40_000_000


class TestBackboneLearningRate:
    @pytest.fixture
    def v2_track(self):
        return load_track(CONFIGS / "tracks" / "v2_arm_b_predictive_lora.yaml")

    @pytest.fixture
    def v2_model(self, v2_track) -> AlignmentModel:
        torch.manual_seed(0)
        return AlignmentModel(v2_track.vision_tower, v2_track.projection, target_dim=v2_track.text_tower.embed_dim)

    def test_the_backbone_group_carries_the_scaled_rate(self, v2_track, v2_model: AlignmentModel) -> None:
        optimizer = build_optimizer(v2_track, v2_model, build_objective(v2_track))

        head, backbone, _ = optimizer.param_groups
        assert backbone["lr"] == pytest.approx(head["lr"] * v2_track.optim.backbone_lr_mult)
        assert backbone["params"]

    def test_every_group_records_its_own_base_rate(self, v2_track, v2_model: AlignmentModel) -> None:
        """`apply_schedule` scales from `initial_lr`, so it has to be there."""
        optimizer = build_optimizer(v2_track, v2_model, build_objective(v2_track))

        assert all(group["initial_lr"] == group["lr"] for group in optimizer.param_groups)

    def test_the_schedule_preserves_the_ratio_between_groups(self, v2_track, v2_model: AlignmentModel) -> None:
        """The regression this pins: a loop writing one rate into every group.

        That is what the code did before v2, silently setting backbone and head to the same learning
        rate on the first step of the first unfrozen run, with the config still saying otherwise.
        """
        optimizer = build_optimizer(v2_track, v2_model, build_objective(v2_track))

        apply_schedule(optimizer, 0.25)

        head, backbone, _ = optimizer.param_groups
        assert backbone["lr"] == pytest.approx(head["lr"] * v2_track.optim.backbone_lr_mult)
        assert head["lr"] == pytest.approx(effective_lr(v2_track.optim) * 0.25)


class TestAmpContext:
    """v2 wired `profile.dtype`, which was declared at the start and read by nothing.

    These pin that the fp32 path is a genuine no-op, so every v1 run reproduces exactly, and that
    float16 fails loudly instead of silently underflowing gradients for want of a GradScaler.
    """

    def profile(self, dtype: str, device: str = "cuda"):
        return load_profile(CONFIGS / "profiles" / "a100.yaml").model_copy(update={"dtype": dtype, "device": device})

    def test_returns_a_null_context_for_float32(self) -> None:
        context = amp_context(self.profile("float32", device="cpu"))

        assert isinstance(context, nullcontext)

    @pytest.mark.parametrize(
        "device", [pytest.param("cuda", id="cuda"), pytest.param("cpu", id="cpu"), pytest.param("mps", id="mps")]
    )
    def test_autocasts_for_bfloat16_on_every_device(self, device: str) -> None:
        context = amp_context(self.profile("bfloat16", device=device))

        assert isinstance(context, torch.autocast)

    def test_raises_for_float16(self) -> None:
        with pytest.raises(NotImplementedError, match=r"needs a GradScaler"):
            amp_context(self.profile("float16"))

    def test_the_committed_a100_profile_asks_for_bfloat16(self) -> None:
        """Measured 4.7-6.1x over fp32 on the card."""
        assert load_profile(CONFIGS / "profiles" / "a100.yaml").dtype == "bfloat16"

    def test_the_mac_profile_stays_float32(self) -> None:
        """So the local path is byte-for-byte what v1 ran."""
        assert load_profile(CONFIGS / "profiles" / "mac_mps.yaml").dtype == "float32"
