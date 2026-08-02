"""Tests for track and profile loading.

The config layer's job is to turn a wrong config into a startup error. Two failures here would be
silent and expensive: a typo'd key ignored, and two tracks differing somewhere other than the
objective, which makes the A/B a comparison of two different experiments (invariant 7).
"""

from pathlib import Path

import pytest
import yaml

from mdalign.config.load import assert_comparable, load_profile, load_track, resolve_dtype
from mdalign.config.models import OptimConfig, PredictiveTrack, SiglipTrack, effective_lr

CONFIGS = Path(__file__).resolve().parents[2] / "configs"
ARM_A = CONFIGS / "tracks" / "arm_a_siglip.yaml"
ARM_B = CONFIGS / "tracks" / "arm_b_predictive.yaml"


def write_track(path: Path, **overrides: object) -> Path:
    """Write a copy of Arm B with some keys replaced."""
    loaded = yaml.safe_load(ARM_B.read_text())
    loaded.update(overrides)
    path.write_text(yaml.safe_dump(loaded))
    return path


class TestLoadTrack:
    def test_selects_the_arm_from_the_objective(self):
        assert isinstance(load_track(ARM_A), SiglipTrack)
        assert isinstance(load_track(ARM_B), PredictiveTrack)

    def test_committed_tracks_are_valid(self):
        """The configs in the repo must load. They are the experiment."""
        for path in (ARM_A, ARM_B):
            assert load_track(path).name == path.stem

    def test_raises_when_a_key_is_unknown(self, tmp_path: Path):
        """A typo must not be silently ignored.

        `learning_rate` looks plausible next to `optim.lr` and would do nothing if extras were
        permitted.
        """
        path = write_track(tmp_path / "typo.yaml", learning_rate=0.1)

        with pytest.raises(ValueError, match=r"Extra inputs are not permitted"):
            load_track(path)

    def test_raises_when_the_loss_block_does_not_match_the_arm(self, tmp_path: Path):
        """An Arm A loss under objective: predictive is a real mistake.

        Without the discriminated union this would load, and the mismatched keys would be ignored or
        applied to the wrong objective.
        """
        loaded = yaml.safe_load(ARM_B.read_text())
        loaded["loss"] = {"logit_scale_init": 2.3026, "logit_bias_init": -10.0, "learnable": True}
        path = tmp_path / "mixed.yaml"
        path.write_text(yaml.safe_dump(loaded))

        with pytest.raises(ValueError, match=r"is not a valid track"):
            load_track(path)

    def test_raises_when_objective_is_unknown(self, tmp_path: Path):
        path = write_track(tmp_path / "unknown.yaml", objective="triplet")

        with pytest.raises(ValueError, match=r"is not a valid track"):
            load_track(path)

    @pytest.mark.parametrize(
        ("block", "key", "value"),
        [
            pytest.param("text_tower", "pooling", "mean", id="mean-pooling-forbidden"),
            pytest.param("text_tower", "frozen", False, id="unfrozen-mist-forbidden"),
        ],
    )
    def test_raises_when_a_mist_invariant_is_violated(self, tmp_path: Path, block: str, key: str, value: object):
        """Invariant 3, enforced by the type rather than documented.

        Mean-pooling or unfreezing MIST changes what both arms are aligned to, a different
        experiment wearing the same config filename.
        """
        loaded = yaml.safe_load(ARM_B.read_text())
        loaded[block][key] = value
        path = tmp_path / "bad.yaml"
        path.write_text(yaml.safe_dump(loaded))

        with pytest.raises(ValueError, match=r"is not a valid track"):
            load_track(path)

    def test_raises_when_file_is_not_a_mapping(self, tmp_path: Path):
        path = tmp_path / "list.yaml"
        path.write_text("- a\n- b\n")

        with pytest.raises(ValueError, match=r"does not contain a YAML mapping"):
            load_track(path)

    def test_track_is_frozen_after_loading(self):
        track = load_track(ARM_B)

        with pytest.raises(ValueError, match=r"frozen"):
            track.seed = 99

    def test_center_target_defaults_to_false(self):
        """v1 aligned to raw MIST; centering is an opt-in condition."""
        assert load_track(ARM_B).text_tower.center_target is False


class TestLoadProfile:
    def test_committed_profiles_are_valid(self):
        for name in ("mac_mps", "a100"):
            assert load_profile(CONFIGS / "profiles" / f"{name}.yaml").name == name

    def test_null_max_molecules_means_all(self):
        assert load_profile(CONFIGS / "profiles" / "a100.yaml").max_molecules is None

    def test_raises_when_batch_size_is_not_positive(self, tmp_path: Path):
        loaded = yaml.safe_load((CONFIGS / "profiles" / "mac_mps.yaml").read_text())
        loaded["batch_size"] = 0
        path = tmp_path / "bad.yaml"
        path.write_text(yaml.safe_dump(loaded))

        with pytest.raises(ValueError, match=r"is not a valid profile"):
            load_profile(path)

    def test_dtype_resolves_to_torch(self):
        import torch

        assert resolve_dtype(load_profile(CONFIGS / "profiles" / "mac_mps.yaml")) == torch.float32


class TestAssertComparable:
    def test_the_committed_arms_are_comparable(self):
        """The check that makes invariant 7 real rather than aspirational."""
        assert_comparable(load_track(ARM_A), load_track(ARM_B))

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            pytest.param("seed", 1, id="seed"),
            pytest.param(
                "optim",
                {"lr": 0.5, "weight_decay": 0.05, "epochs": 40, "warmup_frac": 0.05, "batch_size": 256},
                id="optim-lr",
            ),
            pytest.param(
                "optim",
                {"lr": 1.0e-4, "weight_decay": 0.05, "epochs": 40, "warmup_frac": 0.05, "batch_size": 64},
                id="optim-batch-size",
            ),
        ],
    )
    def test_raises_when_arms_differ_outside_the_objective(self, tmp_path: Path, field: str, value: object):
        drifted = load_track(write_track(tmp_path / "drifted.yaml", **{field: value}))

        with pytest.raises(ValueError, match=r"differ outside the objective"):
            assert_comparable(load_track(ARM_A), drifted)

    def test_names_the_differing_field(self, tmp_path: Path):
        """The error has to say what drifted, or it cannot be acted on."""
        drifted = load_track(write_track(tmp_path / "drifted.yaml", seed=42))

        with pytest.raises(ValueError, match=r"seed: 0 != 42"):
            assert_comparable(load_track(ARM_A), drifted)

    def test_allows_a_differing_name(self):
        """The arms are told apart by name; that difference is the point.

        Varies `name` alone. Re-running the committed pair would not test this: they already differ
        in `objective` and `loss`, so it would pass on those exemptions even if `name` had become
        compared.
        """
        track = load_track(ARM_A)

        assert_comparable(track, track.model_copy(update={"name": "renamed"}))

    def test_raises_when_center_target_differs(self):
        """Target-centering changes what both arms align to, so it must match."""
        centered = load_track(ARM_A).text_tower.model_copy(update={"center_target": True})
        drifted = load_track(ARM_A).model_copy(update={"text_tower": centered})

        with pytest.raises(ValueError, match=r"differ outside the objective"):
            assert_comparable(drifted, load_track(ARM_B))


class TestEffectiveLr:
    """Square-root batch scaling, so a batch sweep is not a step-count sweep.

    At fixed epochs a larger batch is proportionally fewer optimizer steps. Measured at 20K: batch
    16 to 256 dropped Arm B from +0.4834 to +0.4316 for that reason alone. Sweeping batch against a
    pinned lr would measure it again and read as a statement about batch size.
    """

    def optim(self, **overrides: object) -> OptimConfig:
        defaults = {"lr": 1.0e-4, "weight_decay": 0.05, "epochs": 40, "warmup_frac": 0.05, "batch_size": 256}
        return OptimConfig(**{**defaults, **overrides})  # pyright: ignore[reportArgumentType]

    def test_unscaled_when_no_reference_batch_is_set(self):
        """The committed tracks predate the sweep and must not silently move."""
        assert effective_lr(self.optim()) == pytest.approx(1.0e-4)

    def test_unscaled_at_the_reference_batch(self):
        assert effective_lr(self.optim(batch_size=256, lr_ref_batch=256)) == pytest.approx(1.0e-4)

    @pytest.mark.parametrize(
        ("batch_size", "factor"),
        [
            pytest.param(1024, 2.0, id="4x-batch-2x-lr"),
            pytest.param(4096, 4.0, id="16x-batch-4x-lr"),
            pytest.param(64, 0.5, id="quarter-batch-half-lr"),
        ],
    )
    def test_scales_with_the_square_root_of_the_batch(self, batch_size: int, factor: float):
        scaled = effective_lr(self.optim(batch_size=batch_size, lr_ref_batch=256))

        assert scaled == pytest.approx(1.0e-4 * factor)

    def test_is_not_linear_scaling(self):
        """Linear is the other common rule and overshoots at large batch.

        Pinned so the two cannot be confused by a later edit: at 16x the batch, linear would give
        16x the rate and square root gives 4x.
        """
        scaled = effective_lr(self.optim(batch_size=4096, lr_ref_batch=256))

        assert scaled == pytest.approx(4.0e-4)
        assert scaled != pytest.approx(16.0e-4)

    def test_both_arms_get_the_same_rate(self):
        """Arm B is batch-insensitive, so any tuning here is tuning for Arm A.

        Deriving from OptimConfig, which assert_comparable forces the arms to share, is what stops
        that becoming a tuning budget one arm got and the other did not (invariant 7).
        """
        arm_a, arm_b = load_track(ARM_A), load_track(ARM_B)

        assert_comparable(arm_a, arm_b)
        assert effective_lr(arm_a.optim) == pytest.approx(effective_lr(arm_b.optim))


class TestVisionTowerModes:
    """v2 added two trainable modes, each with its own required fields.

    The failure this prevents is a `lora_rank` sitting under `top_blocks`, or a
    `trainable: lora` with no rank. Both would load under a permissive config layer and produce a
    run that silently is not the experiment the file describes.
    """

    def vision(self, **overrides: object) -> dict[str, object]:
        base = {
            "model_id": "vit_small_patch14_reg4_dinov2.lvd142m",
            "embed_dim": 384,
            "image_size": 224,
            "trainable": "projection_only",
        }
        base.update(overrides)
        return base

    @pytest.mark.parametrize(
        "path",
        [
            pytest.param("v2_arm_a_siglip_lora", id="arm-a-lora"),
            pytest.param("v2_arm_b_predictive_lora", id="arm-b-lora"),
            pytest.param("v2_arm_a_siglip_top_blocks", id="arm-a-top-blocks"),
            pytest.param("v2_arm_b_predictive_top_blocks", id="arm-b-top-blocks"),
        ],
    )
    def test_committed_v2_tracks_are_valid(self, path: str):
        assert load_track(CONFIGS / "tracks" / f"{path}.yaml")

    @pytest.mark.parametrize(
        ("mode", "missing"),
        [
            pytest.param("lora", "lora_rank", id="lora-needs-rank"),
            pytest.param("top_blocks", "top_blocks", id="top-blocks-needs-count"),
        ],
    )
    def test_raises_when_the_modes_own_field_is_missing(self, tmp_path: Path, mode: str, missing: str):
        with pytest.raises(ValueError, match=rf"requires {missing}"):
            load_track(write_track(tmp_path / "t.yaml", vision_tower=self.vision(trainable=mode)))

    def test_raises_when_a_field_belongs_to_another_mode(self, tmp_path: Path):
        vision = self.vision(trainable="top_blocks", top_blocks=4, lora_rank=16)

        with pytest.raises(ValueError, match=r"lora_rank is set but trainable='top_blocks'"):
            load_track(write_track(tmp_path / "t.yaml", vision_tower=vision))

    def test_raises_when_a_frozen_run_sets_a_lora_rank(self, tmp_path: Path):
        with pytest.raises(ValueError, match=r"lora_rank is set but trainable='projection_only'"):
            load_track(write_track(tmp_path / "t.yaml", vision_tower=self.vision(lora_rank=16)))


class TestBackboneLearningRate:
    def test_raises_when_set_on_a_run_with_no_trainable_backbone(self, tmp_path: Path):
        """A multiplier applying to zero parameters reads as a condition."""
        optim = dict(yaml.safe_load(ARM_B.read_text())["optim"], backbone_lr_mult=0.1)

        with pytest.raises(ValueError, match=r"has no effect under"):
            load_track(write_track(tmp_path / "t.yaml", optim=optim))

    def test_defaults_to_one_so_v1_tracks_load_unchanged(self):
        assert load_track(ARM_B).optim.backbone_lr_mult == pytest.approx(1.0)


class TestV2Comparability:
    """The v2 sweep is four tracks, and the pairs must be comparable within a mode."""

    @pytest.mark.parametrize(
        ("arm_a", "arm_b"),
        [
            pytest.param("v2_arm_a_siglip_lora", "v2_arm_b_predictive_lora", id="lora"),
            pytest.param("v2_arm_a_siglip_top_blocks", "v2_arm_b_predictive_top_blocks", id="top-blocks"),
        ],
    )
    def test_the_committed_v2_arms_are_comparable(self, arm_a: str, arm_b: str):
        assert_comparable(
            load_track(CONFIGS / "tracks" / f"{arm_a}.yaml"), load_track(CONFIGS / "tracks" / f"{arm_b}.yaml")
        )

    def test_raises_when_the_arms_use_different_trainable_modes(self):
        """Comparing a LoRA arm against a top-blocks arm is not an A/B on the objective."""
        lora = load_track(CONFIGS / "tracks" / "v2_arm_a_siglip_lora.yaml")
        top_blocks = load_track(CONFIGS / "tracks" / "v2_arm_b_predictive_top_blocks.yaml")

        with pytest.raises(ValueError, match=r"differ outside the objective"):
            assert_comparable(lora, top_blocks)

    def test_raises_when_the_centroid_sample_differs(self):
        """It changes how a reported metric is computed, so it must match."""
        arm_a = load_track(CONFIGS / "tracks" / "v2_arm_a_siglip_lora.yaml")
        drifted = arm_a.model_copy(update={"eval": arm_a.eval.model_copy(update={"centroid_sample": 100})})

        with pytest.raises(ValueError, match=r"differ outside the objective"):
            assert_comparable(drifted, load_track(CONFIGS / "tracks" / "v2_arm_b_predictive_lora.yaml"))
