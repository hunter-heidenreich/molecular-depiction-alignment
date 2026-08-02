"""The oracle-retrieval gate must reward a perfect predictor and catch a broken one."""

from pathlib import Path

import pytest
import torch

from mdalign.data.pairs import PairRow
from mdalign.eval import baselines
from mdalign.eval.baselines import mist_similarity_agreement, oracle_retrieval
from mdalign.towers.precompute import EmbeddingCache


def _cache(vectors: dict[str, list[float]]) -> EmbeddingCache:
    keys = tuple(vectors)
    return EmbeddingCache(
        inchikeys=keys,
        canonical_smiles=tuple(f"SMILES-{key}" for key in keys),
        embeddings=torch.tensor([vectors[key] for key in keys]),
    )


def _rows(keys: list[str]) -> list[PairRow]:
    return [
        PairRow(
            image=Path(f"{key}-{index}.png"),
            inchikey=key,
            canonical_smiles=f"SMILES-{key}",
            stereo_preserved=True,
            depiction_index=index,
        )
        for index, key in enumerate(keys)
    ]


class TestOracleRetrieval:
    def test_perfect_predictor_scores_recall_at_1_of_one(self) -> None:
        targets = _cache({"A": [1.0, 0.0], "B": [0.0, 1.0], "C": [1.0, 1.0], "D": [-1.0, 0.5]})
        train = _rows(["A", "B"])
        test = _rows(["C", "C", "D"])

        result = oracle_retrieval(train, test, targets, torch.device("cpu"))

        assert result.recall_at_1 == 1.0
        assert result.is_sound

    def test_every_depiction_counted_when_a_molecule_repeats(self) -> None:
        targets = _cache({"A": [1.0, 0.0], "B": [0.0, 1.0], "C": [1.0, 1.0]})
        train = _rows(["A"])
        test = _rows(["B", "B", "C"])

        result = oracle_retrieval(train, test, targets, torch.device("cpu"))

        assert result.depictions == 3
        assert result.molecules == 2

    def test_not_sound_when_gallery_keys_are_misaligned(self, monkeypatch: pytest.MonkeyPatch) -> None:
        targets = _cache({"A": [1.0, 0.0, 0.0], "B": [0.0, 1.0, 0.0], "C": [0.0, 0.0, 1.0]})
        train = _rows(["A"])
        test = _rows(["B", "C"])

        real_retrieval = baselines.retrieval

        def shuffled(predicted, keys, gallery, gallery_keys, centroids, depths):
            return real_retrieval(predicted, keys, gallery, list(reversed(gallery_keys)), centroids, depths)

        monkeypatch.setattr(baselines, "retrieval", shuffled)
        result = oracle_retrieval(train, test, targets, torch.device("cpu"))

        assert not result.is_sound

    def test_empty_test_split_is_not_sound(self) -> None:
        targets = _cache({"A": [1.0, 0.0], "B": [0.0, 1.0]})

        result = oracle_retrieval(_rows(["A"]), [], targets, torch.device("cpu"))

        assert result.depictions == 0
        assert not result.is_sound


def _chem_cache(molecules: list[tuple[str, list[float]]]) -> EmbeddingCache:
    """A cache with real SMILES to fingerprint and embeddings to score."""
    return EmbeddingCache(
        inchikeys=tuple(f"KEY-{index}" for index in range(len(molecules))),
        canonical_smiles=tuple(smiles for smiles, _ in molecules),
        embeddings=torch.tensor([embedding for _, embedding in molecules]),
    )


# Two structural clusters, each given an embedding aligned to its cluster, so structurally similar
# molecules also sit close in embedding space and MIST-like agreement is present by construction.
# The third coordinate breaks the ties a Pearson correlation needs variance to measure.
_ALCOHOLS = ["CCO", "CCCO", "CCCCO", "CCCCCO"]
_AROMATICS = ["c1ccccc1", "c1ccncc1", "Cc1ccccc1", "CCc1ccccc1"]
_AGREEING = _chem_cache(
    [(smiles, [1.0, 0.0, index * 0.01]) for index, smiles in enumerate(_ALCOHOLS)]
    + [(smiles, [0.0, 1.0, index * 0.01]) for index, smiles in enumerate(_AROMATICS)]
)


class TestMistSimilarityAgreement:
    def test_separates_hard_pairs_from_random_when_embeddings_track_structure(self) -> None:
        result = mist_similarity_agreement(_AGREEING, hard_threshold=0.3, seed=0)

        assert result.queries_scanned == 8
        assert result.hard_neighbor_coverage > 0.0
        assert result.separation > 0.0
        assert result.tanimoto_cosine_pearson > 0.0

    def test_no_hard_neighbors_when_threshold_is_unreachable(self) -> None:
        result = mist_similarity_agreement(_AGREEING, hard_threshold=0.99, seed=0)

        assert result.queries_with_hard_neighbor == 0
        assert result.hard_pair_cosine == 0.0

    def test_degenerate_cache_returns_zeros(self) -> None:
        result = mist_similarity_agreement(_chem_cache([("CCO", [1.0, 0.0])]))

        assert result.queries_scanned == 1
        assert result.separation == 0.0
