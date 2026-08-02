"""Hard-distractor galleries and retrieval against them."""

import pytest
import torch

from mdalign.eval.distractors import HardGallery, build_galleries, hard_retrieval
from mdalign.eval.fingerprints import fingerprints
from mdalign.eval.metrics import Centroids
from mdalign.towers.precompute import EmbeddingCache


class TestBuildGalleries:
    def test_picks_the_nearest_neighbors_and_excludes_self(self) -> None:
        pool_keys = ["ETHANOL", "PROPANOL", "BUTANOL", "BENZENE"]
        pool = fingerprints(["CCO", "CCCO", "CCCCO", "c1ccccc1"])
        queries = [("ETHANOL", pool[0])]

        galleries = build_galleries(queries, pool_keys, pool, k=2)

        gallery = galleries["ETHANOL"]
        assert "ETHANOL" not in gallery.distractors
        assert len(gallery) == 2
        assert "BENZENE" not in gallery.distractors[:1]

    def test_strict_mode_drops_distant_neighbors(self) -> None:
        pool_keys = ["ETHANOL", "BENZENE", "PYRIDINE"]
        pool = fingerprints(["CCO", "c1ccccc1", "c1ccncc1"])
        queries = [("ETHANOL", pool[0])]

        galleries = build_galleries(queries, pool_keys, pool, k=2, min_tanimoto=0.9)

        assert len(galleries["ETHANOL"]) == 0

    def test_tanimotos_descend(self) -> None:
        pool_keys = ["A", "B", "C", "D"]
        pool = fingerprints(["CCO", "CCCO", "CCCCO", "CCCCCO"])
        queries = [("A", pool[0])]

        gallery = build_galleries(queries, pool_keys, pool, k=3)["A"]

        assert list(gallery.tanimotos) == sorted(gallery.tanimotos, reverse=True)


def _targets(vectors: dict[str, list[float]]) -> EmbeddingCache:
    keys = tuple(vectors)
    return EmbeddingCache(
        inchikeys=keys,
        canonical_smiles=tuple(f"S-{key}" for key in keys),
        embeddings=torch.tensor([vectors[key] for key in keys]),
    )


class TestHardRetrieval:
    def test_perfect_prediction_retrieves_its_own_molecule(self) -> None:
        targets = _targets({"A": [1.0, 0.0, 0.0], "B": [0.0, 1.0, 0.0], "C": [0.0, 0.0, 1.0]})
        galleries = {"A": HardGallery("A", ("B", "C"), (0.5, 0.4))}
        centroids = Centroids(target=torch.zeros(3), prediction=torch.zeros(3))

        scores = hard_retrieval(targets.stack(["A"]), ["A"], targets, galleries, centroids)

        assert scores.recall_at_1 == 1.0
        assert scores.queries == 1
        assert scores.mean_gallery_size == 3.0

    def test_a_wrong_prediction_misses(self) -> None:
        targets = _targets({"A": [1.0, 0.0, 0.0], "B": [0.0, 1.0, 0.0]})
        galleries = {"A": HardGallery("A", ("B",), (0.9,))}
        centroids = Centroids(target=torch.zeros(3), prediction=torch.zeros(3))

        # The query points at B, not A, so A's own target loses to distractor B.
        scores = hard_retrieval(targets.stack(["B"]), ["A"], targets, galleries, centroids)

        assert scores.recall_at_1 == 0.0

    def test_molecules_with_empty_galleries_are_skipped(self) -> None:
        targets = _targets({"A": [1.0, 0.0], "B": [0.0, 1.0]})
        galleries = {"A": HardGallery("A", (), ()), "B": HardGallery("B", ("A",), (0.3,))}
        centroids = Centroids(target=torch.zeros(2), prediction=torch.zeros(2))

        scores = hard_retrieval(targets.stack(["A", "B"]), ["A", "B"], targets, galleries, centroids)

        assert scores.queries == 1
        assert scores.median_distractor_tanimoto == pytest.approx(0.3)

    def test_empty_when_no_molecule_has_a_gallery(self) -> None:
        targets = _targets({"A": [1.0, 0.0]})

        scores = hard_retrieval(targets.stack(["A"]), ["A"], targets, {}, Centroids(torch.zeros(2), torch.zeros(2)))

        assert scores.queries == 0
        assert scores.recall_at_1 == 0.0
