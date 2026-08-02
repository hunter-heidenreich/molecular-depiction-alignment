"""Tests for the frozen-vision feature cache.

The cache's entire justification is that the backbone is frozen, so a cached feature is the same
number a live forward pass would produce. If that is not exactly true, every run built on the cache
trains on something subtly different from what the model would see, with nothing downstream saying
so. The load-bearing test here is therefore equivalence, and it needs the real backbone.

The guard against a mismatched cache matters just as much. Features from a different resolution or a
different backbone would still be 384-d floats and would still train; the run would just be quietly
worse, which reads as a result.
"""

from pathlib import Path

import pytest
import torch

from mdalign.config.load import load_track
from mdalign.towers.features import FeatureCache, read, write

CONFIGS = Path(__file__).resolve().parents[2] / "configs"
ARM_B = CONFIGS / "tracks" / "arm_b_predictive.yaml"


@pytest.fixture
def cache() -> FeatureCache:
    torch.manual_seed(0)
    return FeatureCache(
        keys=("images/a.png", "images/b.png", "images/c.png"),
        features=torch.randn(3, 384),
        model_id="vit_small_patch14_reg4_dinov2.lvd142m",
        image_size=224,
        trainable="projection_only",
    )


class TestFeatureCache:
    def test_get_returns_the_matching_row(self, cache: FeatureCache):
        assert torch.equal(cache.get("images/b.png"), cache.features[1])

    def test_raises_when_depiction_is_absent(self, cache: FeatureCache):
        with pytest.raises(KeyError, match=r"is not in the feature cache"):
            cache.get("images/missing.png")

    def test_raises_when_arrays_disagree(self):
        with pytest.raises(ValueError, match=r"cache arrays disagree"):
            FeatureCache(
                keys=("a", "b"),
                features=torch.randn(3, 384),
                model_id="x",
                image_size=224,
                trainable="projection_only",
            )

    def test_keyed_per_depiction_not_per_molecule(self, cache: FeatureCache):
        """Two depictions of one molecule are different pictures.

        Keying by molecule would collapse them, which would discard the reason more than one is
        generated.
        """
        assert len(cache) == 3


class TestRoundTrip:
    def test_features_and_provenance_survive_disk(self, cache: FeatureCache, tmp_path: Path):
        path = tmp_path / "nested" / "features.npz"

        write(cache, path)
        reloaded = read(path)

        assert reloaded.keys == cache.keys
        assert torch.equal(reloaded.features, cache.features)
        assert (reloaded.model_id, reloaded.image_size, reloaded.trainable) == (
            cache.model_id,
            cache.image_size,
            cache.trainable,
        )

    def test_raises_when_file_is_not_a_feature_cache(self, tmp_path: Path):
        import numpy as np

        path = tmp_path / "other.npz"
        np.savez(path, something_else=np.zeros(3))

        with pytest.raises(ValueError, match=r"is not a feature cache"):
            read(path)


class TestProvenanceGuard:
    def test_accepts_a_cache_built_for_this_track(self, cache: FeatureCache):
        cache.check_matches(load_track(ARM_B))

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            pytest.param("image_size", 518, id="wrong-resolution"),
            pytest.param("model_id", "some_other_backbone", id="wrong-backbone"),
            pytest.param("trainable", "lora", id="wrong-trainable-mode"),
        ],
    )
    def test_raises_when_cache_does_not_match_the_track(self, cache: FeatureCache, field: str, value: object):
        """A mismatched cache still trains. It just trains on the wrong thing."""
        wrong = FeatureCache(**{**cache.__dict__, field: value})

        with pytest.raises(ValueError, match=r"does not match this track"):
            wrong.check_matches(load_track(ARM_B))


@pytest.mark.network
class TestEquivalence:
    """The property the whole cache rests on."""

    def test_cached_features_reproduce_a_live_forward_pass(self):
        """If this drifts, every cached run trains against a slightly different
        function than the one the checkpoint claims to be.
        """
        from mdalign.towers.vision import AlignmentModel, VisionTower

        track = load_track(ARM_B)
        torch.manual_seed(0)
        model = AlignmentModel(track.vision_tower, track.projection, target_dim=track.text_tower.embed_dim).eval()
        tower = VisionTower(track.vision_tower).eval()

        pixels = torch.randn(2, 3, track.vision_tower.image_size, track.vision_tower.image_size)
        with torch.no_grad():
            live = model(pixels)
            cached = model.from_features(tower(pixels))

        assert torch.equal(live, cached)

    def test_build_refuses_a_trainable_backbone(self):
        """A cache of a backbone that updates would silently freeze it."""
        from mdalign.towers.features import build

        track = load_track(ARM_B)
        unfreezable = track.vision_tower.model_copy(update={"trainable": "lora"})

        with pytest.raises(ValueError, match=r"must not be cached"):
            build(unfreezable, [], Path.cwd(), None, torch.device("cpu"))
