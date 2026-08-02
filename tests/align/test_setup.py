"""Data preparation, and the target-centering condition specifically.

The centering must subtract the **training** centroid from every split, or a split leaks its own
geometry into its own target. That is the one thing here that would be silent and wrong, so it is
what these pin.
"""

import csv
from pathlib import Path

import torch

from mdalign.align.setup import prepare
from mdalign.config.load import load_track
from mdalign.towers.precompute import EmbeddingCache, write

CONFIGS = Path(__file__).resolve().parents[2] / "configs"
ARM_B = CONFIGS / "tracks" / "arm_b_predictive.yaml"

# A scaffold-diverse set, so split_by_scaffold populates all three splits.
SMILES = [
    "Cc1ccccc1",
    "CCc1ccccc1",
    "CCCc1ccccc1",
    "Oc1ccccc1",
    "Cc1ccncc1",
    "CCc1ccncc1",
    "Oc1ccncc1",
    "Cc1ccc2ccccc2c1",
    "CCc1ccc2ccccc2c1",
    "CCCCO",
    "CCCCCO",
    "c1ccsc1",
]


def _write_pairs(directory: Path) -> tuple[Path, EmbeddingCache]:
    directory.mkdir(parents=True, exist_ok=True)
    keys = [f"KEY-{i:02d}-AAAAAAAAAA-A" for i in range(len(SMILES))]
    pairs = directory / "pairs.csv"
    with pairs.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image", "inchikey", "canonical_smiles", "stereo_preserved", "depiction_index"])
        for i, (key, smiles) in enumerate(zip(keys, SMILES, strict=True)):
            writer.writerow([f"images/{i}.png", key, smiles, "1", 0])

    torch.manual_seed(0)
    cache = EmbeddingCache(
        inchikeys=tuple(keys),
        canonical_smiles=tuple(SMILES),
        # A non-zero offset, so "centered by the training mean" is visibly not a no-op and not
        # "centered by zero".
        embeddings=torch.randn(len(keys), 8) + 5.0,
    )
    embeddings = directory / "mist.npz"
    write(cache, embeddings)
    return pairs, cache


class TestTargetCentering:
    def test_off_by_default_leaves_targets_raw(self, tmp_path: Path):
        pairs, raw = _write_pairs(tmp_path)

        data = prepare(load_track(ARM_B), pairs, tmp_path / "mist.npz")

        assert torch.equal(data.targets.stack(list(raw.inchikeys)), raw.stack(list(raw.inchikeys)))

    def test_centers_every_split_by_the_training_mean_only(self, tmp_path: Path):
        pairs, raw = _write_pairs(tmp_path)
        centered_track = load_track(ARM_B).model_copy(
            update={"text_tower": load_track(ARM_B).text_tower.model_copy(update={"center_target": True})}
        )

        off = prepare(load_track(ARM_B), pairs, tmp_path / "mist.npz")
        on = prepare(centered_track, pairs, tmp_path / "mist.npz")

        train_keys = [row.inchikey for row in off.train.rows]
        valid_keys = [row.inchikey for row in off.valid.rows]
        train_mean = raw.stack(train_keys).mean(0)

        # The training targets are zero-mean after centering.
        assert torch.allclose(on.targets.stack(train_keys).mean(0), torch.zeros(8), atol=1e-5)
        # Validation was shifted by the TRAINING mean, not its own: raw - train_mean.
        assert torch.allclose(on.targets.stack(valid_keys), raw.stack(valid_keys) - train_mean, atol=1e-5)
        # And so validation is not zero-mean (that would be the leak).
        assert not torch.allclose(on.targets.stack(valid_keys).mean(0), torch.zeros(8), atol=1e-2)
