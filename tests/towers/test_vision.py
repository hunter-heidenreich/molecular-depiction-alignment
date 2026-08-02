"""Tests for the vision tower's trainable modes.

v1 froze the backbone and the interesting properties were all about the head. v2 moves the backbone,
and these pin what would otherwise fail silently: a mode that unfreezes nothing, an adapter that
perturbs a pretrained backbone before the first step, a stale feature cache read as if it were live,
and a checkpoint that drops the half of the model that moved.

The backbone is downloaded by timm, so anything that builds a real model carries `network`.
"""

from pathlib import Path

import pytest
import timm
import torch

from mdalign.config.load import load_track
from mdalign.config.models import VisionTowerConfig
from mdalign.towers.vision import AlignmentModel, LoRALinear, VisionTower

CONFIGS = Path(__file__).resolve().parents[2] / "configs" / "tracks"
FROZEN = CONFIGS / "arm_b_predictive.yaml"
LORA = CONFIGS / "v2_arm_b_predictive_lora.yaml"
TOP_BLOCKS = CONFIGS / "v2_arm_b_predictive_top_blocks.yaml"

pytestmark = pytest.mark.network

# The 12 blocks of ViT-S/14, so a `top_blocks` request above this must be refused.
BACKBONE_BLOCKS = 12


@pytest.fixture(scope="module")
def pixels() -> torch.Tensor:
    torch.manual_seed(1)
    return torch.randn(2, 3, 224, 224)


def build(path: Path) -> AlignmentModel:
    """Build the model a track describes, seeded so heads match across modes."""
    track = load_track(path)
    torch.manual_seed(0)
    return AlignmentModel(track.vision_tower, track.projection, target_dim=track.text_tower.embed_dim)


class TestLoRA:
    def test_identity_output_when_freshly_initialized(self, pixels: torch.Tensor) -> None:
        frozen = build(FROZEN).eval()
        lora = build(LORA).eval()

        with torch.no_grad():
            baseline = frozen.tower(pixels)
            adapted = lora.tower(pixels)

        # Bit-exact, not approximate: lora_b is zeros, so the update term is exactly zero rather
        # than small. An adapter that merely started "close" would make every v2 run begin from a
        # different function of pixels than the frozen baseline it is compared against.
        assert torch.equal(baseline, adapted)

    def test_adapters_wrap_every_attention_projection(self) -> None:
        model = build(LORA)

        blocks = model.tower.backbone.blocks

        assert len(blocks) == BACKBONE_BLOCKS
        assert all(isinstance(block.attn.qkv, LoRALinear) for block in blocks)
        assert all(isinstance(block.attn.proj, LoRALinear) for block in blocks)

    def test_base_weights_frozen_when_adapted(self) -> None:
        model = build(LORA)

        base_grads = [block.attn.qkv.base.weight.requires_grad for block in model.tower.backbone.blocks]

        assert not any(base_grads)

    def test_scaling_is_alpha_over_rank(self) -> None:
        base = torch.nn.Linear(8, 8)

        adapter = LoRALinear(base, rank=4, alpha=8.0)

        assert adapter.scaling == pytest.approx(2.0)


class TestTopBlocks:
    def test_only_top_blocks_and_final_norm_train(self) -> None:
        model = build(TOP_BLOCKS)
        blocks = model.tower.backbone.blocks

        frozen_below = [p.requires_grad for block in blocks[:-4] for p in block.parameters()]
        trainable_above = [p.requires_grad for block in blocks[-4:] for p in block.parameters()]
        final_norm = [p.requires_grad for p in model.tower.backbone.norm.parameters()]

        assert not any(frozen_below)
        assert all(trainable_above)
        assert all(final_norm)

    def test_patch_embed_stays_frozen(self) -> None:
        model = build(TOP_BLOCKS)

        assert not any(p.requires_grad for p in model.tower.backbone.patch_embed.parameters())

    def test_raises_when_more_blocks_than_the_backbone_has(self) -> None:
        track = load_track(TOP_BLOCKS)
        config = VisionTowerConfig(
            model_id=track.vision_tower.model_id,
            embed_dim=track.vision_tower.embed_dim,
            image_size=track.vision_tower.image_size,
            trainable="top_blocks",
            top_blocks=BACKBONE_BLOCKS + 1,
        )

        with pytest.raises(ValueError, match=r"exceeds the 12 blocks"):
            VisionTower(config)


class TestGradientFlow:
    @pytest.mark.parametrize(
        ("path", "expect_backbone_grads"),
        [
            pytest.param(FROZEN, False, id="projection_only"),
            pytest.param(LORA, True, id="lora"),
            pytest.param(TOP_BLOCKS, True, id="top_blocks"),
        ],
    )
    def test_backbone_receives_gradients_only_when_trainable(
        self, path: Path, expect_backbone_grads: bool, pixels: torch.Tensor
    ) -> None:
        model = build(path)

        model(pixels).pow(2).mean().backward()

        received = [p.grad is not None for p in model.backbone_parameters()]
        # Two claims, kept apart because `bool(received)` reads like "gradients arrived" but only
        # tests that the list is non-empty, while `all()` is vacuously true on an empty one. Frozen
        # mode exposes no trainable backbone parameters; trainable mode exposes some, and every one
        # of them must have a gradient.
        assert bool(received) is expect_backbone_grads
        assert all(received)
        # The head trains in every mode, which is what makes the frozen run the same experiment it
        # was in v1.
        assert all(p.grad is not None for p in model.head_parameters())

    def test_head_parameters_exclude_the_backbone(self) -> None:
        model = build(TOP_BLOCKS)

        head = {id(p) for p in model.head_parameters()}
        backbone = {id(p) for p in model.backbone_parameters()}

        assert not head & backbone
        assert head | backbone == {id(p) for p in model.trainable_parameters()}


class TestTrainMode:
    def test_backbone_stays_in_eval_when_frozen(self) -> None:
        model = build(FROZEN)

        model.train()

        assert not model.tower.backbone.training
        assert model.head.training

    @pytest.mark.parametrize("path", [pytest.param(LORA, id="lora"), pytest.param(TOP_BLOCKS, id="top_blocks")])
    def test_backbone_follows_the_parent_when_trainable(self, path: Path) -> None:
        model = build(path)

        model.train()

        assert model.tower.backbone.training


class TestFeatureCacheGuard:
    @pytest.mark.parametrize("path", [pytest.param(LORA, id="lora"), pytest.param(TOP_BLOCKS, id="top_blocks")])
    def test_from_features_refuses_a_trainable_backbone(self, path: Path) -> None:
        model = build(path)
        features = torch.randn(2, model.tower.embed_dim)

        with pytest.raises(ValueError, match=r"cached features are stale"):
            model.from_features(features)

    def test_from_features_still_works_when_frozen(self) -> None:
        model = build(FROZEN)
        features = torch.randn(2, model.tower.embed_dim)

        projected = model.from_features(features)

        assert projected.shape == (2, 512)


class TestTrainableBackboneState:
    def test_empty_when_frozen(self) -> None:
        assert build(FROZEN).trainable_backbone_state() == {}

    @pytest.mark.parametrize("path", [pytest.param(LORA, id="lora"), pytest.param(TOP_BLOCKS, id="top_blocks")])
    def test_covers_exactly_the_parameters_that_move(self, path: Path) -> None:
        model = build(path)

        stored = set(model.trainable_backbone_state())
        moving = {name for name, p in model.tower.backbone.named_parameters() if p.requires_grad}

        assert stored == moving

    def test_refuses_state_from_a_different_mode(self) -> None:
        lora = build(LORA)
        top_blocks = build(TOP_BLOCKS)

        with pytest.raises(ValueError, match=r"the modes disagree"):
            top_blocks.load_trainable_backbone_state(lora.trainable_backbone_state())


class TestExportBackbone:
    """The release artifact: a backbone `timm` can load with none of this package.

    Merging must change nothing. LoRA folds into the base weights exactly, because the adapter is a
    linear map, so a merged model must be the same function of pixels as the unmerged one. If that
    ever drifts, published weights would quietly not be the model whose numbers were reported.
    """

    @pytest.mark.parametrize(
        "path",
        [
            pytest.param(FROZEN, id="projection_only"),
            pytest.param(LORA, id="lora"),
            pytest.param(TOP_BLOCKS, id="top_blocks"),
        ],
    )
    def test_export_has_exactly_the_timm_keys(self, path: Path) -> None:
        track = load_track(path)
        model = build(path)
        reference = timm.create_model(
            track.vision_tower.model_id,
            pretrained=False,
            num_classes=0,
            img_size=track.vision_tower.image_size,
        )

        assert set(model.export_backbone()) == set(reference.state_dict())

    def test_merged_lora_is_the_same_function_of_pixels(self, pixels: torch.Tensor) -> None:
        track = load_track(LORA)
        model = build(LORA)
        # Train a step so the adapters are non-zero; at init they are exact zeros and merging would
        # trivially agree.
        model.train()
        model(pixels).pow(2).mean().backward()
        torch.optim.AdamW(model.trainable_parameters(), lr=1e-2).step()
        model.eval()

        merged = timm.create_model(
            track.vision_tower.model_id,
            pretrained=False,
            num_classes=0,
            img_size=track.vision_tower.image_size,
        )
        merged.load_state_dict(model.export_backbone())
        merged.eval()

        with torch.no_grad():
            assert torch.allclose(model.tower(pixels), merged(pixels), atol=1e-5)

    def test_the_adapters_are_gone_from_the_export(self) -> None:
        model = build(LORA)

        exported = model.export_backbone()

        assert not [name for name in exported if "lora" in name or ".base." in name]

    def test_merged_weight_equals_the_explicit_update(self) -> None:
        base = torch.nn.Linear(8, 6)
        adapter = LoRALinear(base, rank=4, alpha=8.0)
        with torch.no_grad():
            adapter.lora_b.copy_(torch.randn_like(adapter.lora_b))

        expected = base.weight + (adapter.lora_b @ adapter.lora_a) * adapter.scaling

        assert torch.equal(adapter.merged_weight(), expected)
