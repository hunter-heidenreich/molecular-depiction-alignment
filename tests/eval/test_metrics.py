"""Tests for the shared, arm-neutral metrics.

The property worth defending is **scale invariance**. An earlier centered cosine subtracted the
target centroid from both sides, correct only while the prediction lives at the target's scale. Arm
B's `smooth_l1` puts it there; Arm A L2-normalizes inside its loss and so does not constrain the
output norm, and `weight_decay` then shrinks it with nothing opposing.

Measured on the real 20K run: Arm A's head emits norm 6.35 against MIST's 22.28. Under that metric
it scored +0.1088, inside noise of the trivial image-statistics floor of +0.1058, and would have
read as "contrastive alignment learns nothing". Under the fixed metric the same checkpoint scores
+0.3052.

These tests use synthetic tensors, so they pin the invariant, not the number.
"""

from pathlib import Path

import pytest
import torch

from mdalign.align.train import centered_cosine, centroid_view
from mdalign.config.load import load_track
from mdalign.eval import metrics
from mdalign.eval.metrics import Centroids, retrieval

CONFIGS = Path(__file__).resolve().parents[2] / "configs"

SCALES = [
    pytest.param(1.0, id="target-scale"),
    pytest.param(0.5, id="half"),
    pytest.param(0.045, id="unit-norm"),
    pytest.param(0.01, id="tiny"),
]


@pytest.fixture
def targets() -> torch.Tensor:
    """Embeddings in a narrow cone, standing in for MIST's geometry."""
    torch.manual_seed(0)
    return torch.randn(64, 32) + 8.0


class TestCenteredCosine:
    @pytest.mark.parametrize("scale", SCALES)
    def test_an_oracle_scores_one_at_any_prediction_scale(self, targets: torch.Tensor, scale: float):
        """`z = s * y` has cosine exactly 1.0 to its target at every `s`.

        A metric that reads anything else is measuring the norm, not the alignment.
        """
        predicted = targets * scale

        score = centered_cosine(predicted, targets, targets.mean(0), predicted.mean(0))

        assert score.mean().item() == pytest.approx(1.0, abs=1e-4)

    def test_target_centered_definition_collapses_for_a_small_prediction(self, targets: torch.Tensor):
        """The target-centered metric this project shipped and corrected, pinned so it cannot return.

        Centering both sides by the *target* centroid. As the prediction shrinks it approaches the
        constant `-centroid`, and a constant correlates with nothing.
        """
        predicted = targets * 0.045

        target_centered = centered_cosine(predicted, targets, targets.mean(0), targets.mean(0))

        assert abs(target_centered.mean().item()) < 0.1

    def test_a_constant_predictor_scores_near_zero(self, targets: torch.Tensor):
        """Chance must be zero, which is the whole reason for centering.

        A constant predictor centers to the zero vector, so its *direction* is float noise and each
        row scores at random in roughly +/-0.25. What must be zero is the mean, and the tolerance is
        set by the standard error over 64 rows rather than by machine epsilon.
        """
        constant = targets.mean(0).expand_as(targets)

        score = centered_cosine(constant, targets, targets.mean(0), constant.mean(0))

        assert abs(score.mean().item()) < 0.05

    def test_an_anticorrelated_prediction_scores_negative(self, targets: torch.Tensor):
        centroid = targets.mean(0)
        predicted = centroid - (targets - centroid)

        score = centered_cosine(predicted, targets, centroid, predicted.mean(0))

        assert score.mean().item() == pytest.approx(-1.0, abs=1e-4)


class TestRetrieval:
    def test_a_perfect_projection_retrieves_everything(self, targets: torch.Tensor):
        keys = [f"KEY{index}" for index in range(len(targets))]
        centroids = Centroids(target=targets.mean(0), prediction=targets.mean(0))

        recall = retrieval(targets.clone(), keys, targets, keys, centroids)

        assert recall[1] == pytest.approx(1.0)
        assert recall[5] == pytest.approx(1.0)

    @pytest.mark.parametrize("scale", SCALES)
    def test_retrieval_survives_a_rescaled_prediction(self, targets: torch.Tensor, scale: float):
        """Ranking must not depend on the head's output norm either.

        Same failure mode as the metric: centering a shrinking prediction by the target's mean
        drives every query toward one constant vector, and they then all rank the gallery
        identically.
        """
        keys = [f"KEY{index}" for index in range(len(targets))]
        predicted = targets * scale
        centroids = Centroids(target=targets.mean(0), prediction=predicted.mean(0))

        recall = retrieval(predicted, keys, targets, keys, centroids)

        assert recall[1] == pytest.approx(1.0)

    def test_a_random_projection_scores_near_chance(self, targets: torch.Tensor):
        torch.manual_seed(1)
        keys = [f"KEY{index}" for index in range(len(targets))]
        predicted = torch.randn_like(targets)
        centroids = Centroids(target=targets.mean(0), prediction=predicted.mean(0))

        recall = retrieval(predicted, keys, targets, keys, centroids)

        assert recall[1] < 10.0 / len(targets)

    def test_repeated_depictions_of_one_molecule_both_count(self, targets: torch.Tensor):
        """A molecule with two depictions contributes two queries, one gallery row."""
        keys = ["A", "A", "B"]
        predicted = torch.stack([targets[0], targets[0], targets[1]])
        gallery = targets[:2]
        centroids = Centroids(target=gallery.mean(0), prediction=predicted.mean(0))

        recall = retrieval(predicted, keys, gallery, ["A", "B"], centroids)

        assert recall[1] == pytest.approx(1.0)

    def test_raises_when_a_query_has_no_gallery_entry(self, targets: torch.Tensor):
        centroids = Centroids(target=targets.mean(0), prediction=targets.mean(0))

        with pytest.raises(KeyError, match=r"no gallery entry"):
            retrieval(targets[:2], ["A", "MISSING"], targets[:2], ["A", "B"], centroids)

    def test_an_empty_split_does_not_divide_by_zero(self, targets: torch.Tensor):
        centroids = Centroids(target=targets.mean(0), prediction=targets.mean(0))

        recall = retrieval(targets[:0], [], targets, [f"KEY{i}" for i in range(len(targets))], centroids)

        assert recall == {1: 0.0, 5: 0.0}


class TestRetrievalChunking:
    """Chunking is a memory fix and must not be a numerical one.

    The unchunked similarity matrix at 1M scale is roughly 200,000 depictions against a
    100,000-molecule gallery: 2e10 float32 entries, or 80 GB. Only each query's rank survives a
    chunk, one integer per depiction.
    """

    def test_chunked_and_unchunked_agree(self, monkeypatch: pytest.MonkeyPatch):
        """The same inputs across a chunk boundary must give the same recall."""
        torch.manual_seed(2)
        gallery = torch.randn(300, 32) + 8.0
        keys = [f"KEY{index % 300}" for index in range(700)]
        predicted = torch.stack([gallery[index % 300] for index in range(700)]) + 0.3 * torch.randn(700, 32)
        centroids = Centroids(target=gallery.mean(0), prediction=predicted.mean(0))
        gallery_keys = [f"KEY{index}" for index in range(300)]

        monkeypatch.setattr(metrics, "RETRIEVAL_CHUNK", 10_000)
        whole = retrieval(predicted, keys, gallery, gallery_keys, centroids)
        monkeypatch.setattr(metrics, "RETRIEVAL_CHUNK", 64)
        chunked = retrieval(predicted, keys, gallery, gallery_keys, centroids)

        assert chunked == whole

    def test_a_ragged_final_chunk_is_scored(self, monkeypatch: pytest.MonkeyPatch):
        """70 queries at chunk 8 leaves 6 in the last one.

        An off-by-one that dropped the remainder would silently score fewer depictions than the
        split holds and still report a plausible recall.
        """
        torch.manual_seed(3)
        gallery = torch.randn(50, 16) + 8.0
        gallery_keys = [f"KEY{index}" for index in range(50)]
        keys = [f"KEY{index % 50}" for index in range(70)]
        predicted = torch.stack([gallery[index % 50] for index in range(70)])
        centroids = Centroids(target=gallery.mean(0), prediction=predicted.mean(0))

        monkeypatch.setattr(metrics, "RETRIEVAL_CHUNK", 8)
        recall = retrieval(predicted, keys, gallery, gallery_keys, centroids)

        assert recall[1] == pytest.approx(1.0)


class TestCentroidView:
    """The capped centroid, which v2 added because a full pass got expensive.

    With a frozen backbone the prediction centroid is a lookup into a resident tensor and costs
    milliseconds. With a trainable one it is a full ViT forward over every training depiction,
    roughly a third again on top of each epoch at 1M, spent estimating a mean.
    `eval.centroid_sample` caps it.

    These pin that the cap is off by default, so every v1 run reproduces exactly, and that when on
    it is deterministic and identical across arms, which keeps the metric comparable (invariant 7).
    """

    def test_returns_the_whole_split_when_uncapped(self):
        track = load_track(CONFIGS / "tracks" / "arm_b_predictive.yaml")
        dataset = list(range(100))

        assert track.eval.centroid_sample is None
        assert centroid_view(dataset, track) is dataset

    def test_returns_the_whole_split_when_the_cap_exceeds_it(self):
        track = load_track(CONFIGS / "tracks" / "v2_arm_b_predictive_lora.yaml")
        dataset = list(range(10))

        assert centroid_view(dataset, track) is dataset

    def test_caps_to_the_requested_size(self):
        track = load_track(CONFIGS / "tracks" / "v2_arm_b_predictive_lora.yaml")
        dataset = list(range(200_000))

        assert len(centroid_view(dataset, track)) == track.eval.centroid_sample

    def test_is_deterministic_across_calls(self):
        """A different sample per call would make the metric irreproducible."""
        track = load_track(CONFIGS / "tracks" / "v2_arm_b_predictive_lora.yaml")
        dataset = list(range(200_000))

        first = centroid_view(dataset, track)
        second = centroid_view(dataset, track)

        assert list(first.indices) == list(second.indices)

    def test_both_arms_center_on_the_same_depictions(self):
        """Seeded from the track's seed, which assert_comparable makes the arms share."""
        arm_a = load_track(CONFIGS / "tracks" / "v2_arm_a_siglip_lora.yaml")
        arm_b = load_track(CONFIGS / "tracks" / "v2_arm_b_predictive_lora.yaml")
        dataset = list(range(200_000))

        assert list(centroid_view(dataset, arm_a).indices) == list(centroid_view(dataset, arm_b).indices)
