"""The control floors: chance for noise, a real floor for image statistics, and a
near-perfect trivial classifier when the pipeline is sound."""

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from mdalign.data.pairs import PairRow
from mdalign.eval.controls import (
    image_statistics,
    random_embedding_control,
    trivial_classifier_control,
)
from mdalign.towers.features import FeatureCache
from mdalign.towers.precompute import EmbeddingCache


def _rows(keys: list[str], root: Path = Path("/pairs")) -> list[PairRow]:
    return [
        PairRow(
            image=root / f"{key}-{index}.png",
            inchikey=key,
            canonical_smiles=f"SMILES-{key}",
            stereo_preserved=True,
            depiction_index=index,
        )
        for index, key in enumerate(keys)
    ]


def _cache(keys: list[str], dim: int = 64, seed: int = 0) -> EmbeddingCache:
    generator = torch.Generator().manual_seed(seed)
    return EmbeddingCache(
        inchikeys=tuple(keys),
        canonical_smiles=tuple(f"SMILES-{key}" for key in keys),
        embeddings=torch.randn(len(keys), dim, generator=generator),
    )


class TestRandomEmbeddingControl:
    def test_scores_near_zero_centered_cosine(self) -> None:
        molecules = [f"M{index}" for index in range(60)]
        targets = _cache(molecules, dim=128)
        train, test = _rows(molecules[:40]), _rows(molecules[40:])

        result = random_embedding_control(train, test, targets, torch.device("cpu"), seed=0)

        assert abs(result.centered_cosine) < 0.2
        assert result.recall_at_1 < 0.2

    def test_empty_test_returns_zeros(self) -> None:
        targets = _cache(["A", "B"])

        result = random_embedding_control(_rows(["A"]), [], targets, torch.device("cpu"))

        assert result.centered_cosine == 0.0


class TestImageStatistics:
    def _write(self, path: Path, array: np.ndarray) -> None:
        Image.fromarray(array, mode="L").save(path)

    def test_all_white_has_no_ink(self, tmp_path: Path) -> None:
        path = tmp_path / "white.png"
        self._write(path, np.full((10, 10), 255, dtype=np.uint8))
        row = PairRow(image=path, inchikey="A", canonical_smiles="C", stereo_preserved=True, depiction_index=0)

        ink, bbox, intensity = image_statistics([row])[0].tolist()

        assert ink == pytest.approx(0.0)
        assert bbox == pytest.approx(0.0)
        assert intensity == pytest.approx(1.0)

    def test_all_black_is_full_ink(self, tmp_path: Path) -> None:
        path = tmp_path / "black.png"
        self._write(path, np.zeros((10, 10), dtype=np.uint8))
        row = PairRow(image=path, inchikey="A", canonical_smiles="C", stereo_preserved=True, depiction_index=0)

        ink, bbox, intensity = image_statistics([row])[0].tolist()

        assert ink == pytest.approx(1.0)
        assert bbox == pytest.approx(1.0)
        assert intensity == pytest.approx(0.0)

    def test_bounding_box_covers_the_ink_extent(self, tmp_path: Path) -> None:
        array = np.full((10, 10), 255, dtype=np.uint8)
        array[0:2, 0:2] = 0
        path = tmp_path / "corner.png"
        self._write(path, array)
        row = PairRow(image=path, inchikey="A", canonical_smiles="C", stereo_preserved=True, depiction_index=0)

        ink, bbox, _ = image_statistics([row])[0].tolist()

        assert ink == pytest.approx(0.04)
        assert bbox == pytest.approx(0.04)


class TestTrivialClassifierControl:
    def test_perfect_when_features_cluster_by_molecule(self) -> None:
        root = Path("/pairs")
        molecules = ["A", "B", "C"]
        centers = {"A": [1.0, 0.0, 0.0], "B": [0.0, 1.0, 0.0], "C": [0.0, 0.0, 1.0]}
        rows: list[PairRow] = []
        keys: list[str] = []
        features: list[list[float]] = []
        for molecule in molecules:
            for index in range(2):
                image = root / f"{molecule}-{index}.png"
                rows.append(
                    PairRow(
                        image=image,
                        inchikey=molecule,
                        canonical_smiles=f"SMILES-{molecule}",
                        stereo_preserved=True,
                        depiction_index=index,
                    )
                )
                keys.append(f"{molecule}-{index}.png")
                jitter = 0.01 * index
                features.append([value + jitter for value in centers[molecule]])

        cache = FeatureCache(
            keys=tuple(keys),
            features=torch.tensor(features),
            model_id="test",
            image_size=224,
            trainable="projection_only",
        )

        result = trivial_classifier_control(rows, cache, root, molecule_sample=10, draws=3, seed=0)

        assert result.molecules == 3
        assert result.accuracy == pytest.approx(1.0)
        # 3 molecules, 6 depictions: the nearest neighbour is drawn from the other 5 vectors, of
        # which exactly 1 shares the query's molecule.
        assert result.chance == pytest.approx(1 / 5)
        assert result.times_chance == pytest.approx(5.0)
