"""The linear probe: it must learn a separable signal and reduce to a floor on noise."""

import csv
from pathlib import Path
from typing import ClassVar

import pytest
import torch

from mdalign.data.pairs import PairRow
from mdalign.eval.probe import (
    TASKS,
    ProbeSplit,
    SplitRows,
    average_by_molecule,
    features_for,
    fit_probe,
    load_probe_split,
)
from mdalign.towers.features import FeatureCache
from mdalign_chem.smiles import inchikey


def _split(labels: dict[str, torch.Tensor]) -> ProbeSplit:
    rows = {
        name: SplitRows(
            inchikeys=tuple(f"{name}-{index}" for index in range(len(label))),
            smiles=tuple("C" for _ in range(len(label))),
            labels=label,
        )
        for name, label in labels.items()
    }
    return ProbeSplit(task=TASKS["bbbp"], train=rows["train"], valid=rows["valid"], test=rows["test"])


def _separable_features(labels: torch.Tensor, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    signal = labels.unsqueeze(1) * 4.0
    noise = torch.randn(len(labels), 8, generator=generator)
    return signal + noise


class TestFitProbeClassification:
    def test_recovers_a_separable_signal(self) -> None:
        labels = {
            name: torch.tensor([0.0, 1.0] * count) for name, count in (("train", 40), ("valid", 10), ("test", 10))
        }
        split = _split(labels)
        features = {
            name: _separable_features(split_rows.labels, seed)
            for seed, (name, split_rows) in enumerate(
                (("train", split.train), ("valid", split.valid), ("test", split.test))
            )
        }

        result = fit_probe(split.task, "test", features, split)

        assert result.metric == "roc_auc"
        assert result.test_score > 0.9
        assert result.baseline_score == 0.5

    def test_scores_near_baseline_on_pure_noise(self) -> None:
        labels = {
            name: torch.tensor([0.0, 1.0] * count) for name, count in (("train", 50), ("valid", 20), ("test", 20))
        }
        split = _split(labels)
        features = {
            name: torch.randn(len(rows.labels), 8, generator=torch.Generator().manual_seed(seed))
            for seed, (name, rows) in enumerate((("train", split.train), ("valid", split.valid), ("test", split.test)))
        }

        result = fit_probe(split.task, "test", features, split)

        assert abs(result.test_score - 0.5) < 0.25


class TestFitProbeRegression:
    def test_beats_the_train_mean_floor_on_a_linear_target(self) -> None:
        def make(n: int, seed: int) -> tuple[SplitRows, torch.Tensor]:
            gen = torch.Generator().manual_seed(seed)
            x = torch.randn(n, 4, generator=gen)
            y = x @ torch.tensor([2.0, -1.0, 0.5, 0.0]) + 0.1 * torch.randn(n, generator=gen)
            rows = SplitRows(tuple(f"m{seed}-{i}" for i in range(n)), tuple("C" for _ in range(n)), y)
            return rows, x

        train_rows, x_train = make(200, 1)
        valid_rows, x_valid = make(50, 2)
        test_rows, x_test = make(50, 3)
        split = ProbeSplit(task=TASKS["esol"], train=train_rows, valid=valid_rows, test=test_rows)
        features = {"train": x_train, "valid": x_valid, "test": x_test}

        result = fit_probe(split.task, "test", features, split)

        assert result.metric == "rmse"
        assert result.test_score < result.baseline_score


class TestFeaturesFor:
    def test_orders_embeddings_to_the_split(self) -> None:
        rows = SplitRows(inchikeys=("B", "A"), smiles=("C", "C"), labels=torch.tensor([0.0, 1.0]))
        embeddings = {"A": torch.tensor([1.0, 0.0]), "B": torch.tensor([0.0, 1.0])}

        stacked = features_for(rows, embeddings)

        assert torch.equal(stacked[0], embeddings["B"])
        assert torch.equal(stacked[1], embeddings["A"])

    def test_raises_on_a_missing_molecule(self) -> None:
        rows = SplitRows(inchikeys=("A", "Z"), smiles=("C", "C"), labels=torch.tensor([0.0, 1.0]))

        with pytest.raises(KeyError, match=r"no embedding"):
            features_for(rows, {"A": torch.tensor([1.0])})


class TestAverageByMolecule:
    def _setup(self) -> tuple[list[PairRow], FeatureCache, Path]:
        root = Path("/probe")
        rows = [
            PairRow(root / "images/A_0.png", "A", "C", True, 0),
            PairRow(root / "images/A_1.png", "A", "C", True, 1),
            PairRow(root / "images/B_0.png", "B", "C", True, 0),
        ]
        cache = FeatureCache(
            keys=("images/A_0.png", "images/A_1.png", "images/B_0.png"),
            features=torch.tensor([[2.0, 0.0], [4.0, 0.0], [1.0, 1.0]]),
            model_id="test",
            image_size=224,
            trainable="projection_only",
        )
        return rows, cache, root

    def test_averages_a_molecules_depictions(self) -> None:
        rows, cache, root = self._setup()

        embeddings = average_by_molecule(rows, cache, root)

        assert torch.equal(embeddings["A"], torch.tensor([3.0, 0.0]))
        assert torch.equal(embeddings["B"], torch.tensor([1.0, 1.0]))

    def test_applies_the_transform_before_averaging(self) -> None:
        rows, cache, root = self._setup()

        embeddings = average_by_molecule(rows, cache, root, transform=lambda v: v * 2)

        assert torch.equal(embeddings["A"], torch.tensor([6.0, 0.0]))


class TestLoadProbeSplit:
    """The split files carry identity keys; structures and labels are joined from the source CSV."""

    SMILES: ClassVar[dict[str, str]] = {"train": "CCO", "valid": "CCC", "test": "CCN"}

    def _partition(self, directory: Path, keys: dict[str, str]) -> None:
        for split, key in keys.items():
            with (directory / f"bbbp_{split}.csv").open("w", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["inchikey", "scaffold"])
                writer.writerow([key, ""])

    def _source(self, directory: Path, keys: dict[str, str]) -> Path:
        (directory / "BBBP.csv").write_text(
            "num,name,p_np,smiles\n" + "".join(f"{i},m{i},1,{self.SMILES[split]}\n" for i, split in enumerate(keys)),
            encoding="utf-8",
        )
        return directory

    def _keys(self) -> dict[str, str]:
        return {split: inchikey(smiles) for split, smiles in self.SMILES.items()}

    def test_labels_are_joined_from_the_source_dataset(self, tmp_path: Path) -> None:
        keys = self._keys()
        self._partition(tmp_path, keys)
        self._source(tmp_path, keys)

        split = load_probe_split("bbbp", tmp_path, tmp_path)

        assert split.task.kind == "classification"
        assert split.train.inchikeys == (keys["train"],)
        assert split.train.smiles == ("CCO",)
        assert split.test.labels.tolist() == [1.0]

    def test_raises_when_the_source_dataset_is_absent(self, tmp_path: Path) -> None:
        self._partition(tmp_path, self._keys())

        with pytest.raises(FileNotFoundError, match=r"not shipped with this repository"):
            load_probe_split("bbbp", tmp_path, tmp_path / "nowhere")

    def test_raises_when_a_key_is_missing_from_the_source(self, tmp_path: Path) -> None:
        """A silent drop here would score the probe on a different molecule set than the partition."""
        keys = self._keys()
        self._partition(tmp_path, keys)
        self._source(tmp_path, {"train": keys["train"]})

        with pytest.raises(ValueError, match=r"absent from the bbbp source"):
            load_probe_split("bbbp", tmp_path, tmp_path)
