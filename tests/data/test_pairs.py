"""Tests for the depiction/molecule pair dataset.

One invariant carries this module: **no molecule appears in more than one split.** The manifest
holds several depictions per molecule, so a row-level split would put two pictures of the same
molecule on both sides of the validation boundary. Validation loss would drop, the model would look
like it generalized, and nothing would report a problem.
"""

import csv
from pathlib import Path

import pytest
import torch
from PIL import Image

from mdalign.data.pairs import (
    PairDataset,
    molecules_of,
    read_manifest,
    split_by_scaffold,
    to_tensor,
)
from mdalign.towers.precompute import EmbeddingCache

# Several benzene-cored molecules, several pyridine-cored, some acyclic. Shared cores are what a
# leaky split would scatter across the boundary.
MOLECULES = [
    ("KEYAAAAAAAAAA-AAAAAAAAAA-A", "Cc1ccccc1"),
    ("KEYBBBBBBBBBB-BBBBBBBBBB-B", "CCc1ccccc1"),
    ("KEYCCCCCCCCCC-CCCCCCCCCC-C", "Oc1ccccc1"),
    ("KEYDDDDDDDDDD-DDDDDDDDDD-D", "Nc1ccccc1"),
    ("KEYEEEEEEEEEE-EEEEEEEEEE-E", "Cc1ccncc1"),
    ("KEYFFFFFFFFFF-FFFFFFFFFF-F", "CCc1ccncc1"),
    ("KEYGGGGGGGGGG-GGGGGGGGGG-G", "Cc1ccc2ccccc2c1"),
    ("KEYHHHHHHHHHH-HHHHHHHHHH-H", "CCCCO"),
    ("KEYIIIIIIIIII-IIIIIIIIII-I", "CCCCCO"),
    ("KEYJJJJJJJJJJ-JJJJJJJJJJ-J", "C1CCCCC1"),
]
DEPICTIONS_PER_MOLECULE = 2


@pytest.fixture
def manifest(tmp_path: Path) -> Path:
    """A pair set shaped like the real one, with real (tiny) PNGs on disk."""
    images = tmp_path / "images"
    images.mkdir()
    rows = []
    for key, smiles in MOLECULES:
        for index in range(DEPICTIONS_PER_MOLECULE):
            name = f"{key}_{index}.png"
            # Non-square on purpose: padding behaviour is part of the contract.
            Image.new("RGB", (40, 20), (255, 255, 255)).save(images / name)
            rows.append(
                {
                    "image": f"images/{name}",
                    "inchikey": key,
                    "canonical_smiles": smiles,
                    "kekulized_smiles": smiles,
                    "cxsmiles": smiles,
                    "stereo_preserved": "1" if index == 0 else "0",
                    "depiction_index": index,
                }
            )

    path = tmp_path / "pairs.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


@pytest.fixture
def cache() -> EmbeddingCache:
    torch.manual_seed(0)
    keys = tuple(key for key, _ in MOLECULES)
    return EmbeddingCache(
        inchikeys=keys,
        canonical_smiles=tuple(smiles for _, smiles in MOLECULES),
        embeddings=torch.randn(len(keys), 512),
    )


class TestReadManifest:
    def test_reads_every_row(self, manifest: Path):
        rows = read_manifest(manifest)

        assert len(rows) == len(MOLECULES) * DEPICTIONS_PER_MOLECULE

    def test_image_paths_resolve_relative_to_the_manifest(self, manifest: Path):
        rows = read_manifest(manifest)

        assert all(row.image.exists() for row in rows)

    def test_stereo_flag_is_parsed_as_a_bool(self, manifest: Path):
        rows = read_manifest(manifest)

        assert {row.stereo_preserved for row in rows} == {True, False}

    def test_raises_when_a_column_is_missing(self, tmp_path: Path):
        path = tmp_path / "short.csv"
        path.write_text("image,inchikey\nx.png,KEY\n")

        with pytest.raises(ValueError, match=r"is missing columns"):
            read_manifest(path)


class TestMoleculesOf:
    def test_collapses_depictions_to_molecules(self, manifest: Path):
        assert len(molecules_of(read_manifest(manifest))) == len(MOLECULES)


class TestSplitByScaffold:
    def test_no_molecule_crosses_a_split_boundary(self, manifest: Path):
        """The invariant this module exists for.

        Two depictions of one molecule on opposite sides of the boundary is a leak that shows up as
        good validation loss and nothing else.
        """
        train, valid, test = split_by_scaffold(read_manifest(manifest))

        keys = [{row.inchikey for row in part} for part in (train, valid, test)]
        assert not keys[0] & keys[1]
        assert not keys[0] & keys[2]
        assert not keys[1] & keys[2]

    def test_no_scaffold_crosses_a_split_boundary(self, manifest: Path):
        from mdalign.data.splits import murcko_scaffold

        train, valid, test = split_by_scaffold(read_manifest(manifest))

        scaffolds = [{murcko_scaffold(row.canonical_smiles) for row in part} for part in (train, valid, test)]
        assert not scaffolds[0] & scaffolds[1]
        assert not scaffolds[0] & scaffolds[2]
        assert not scaffolds[1] & scaffolds[2]

    def test_every_depiction_is_placed_exactly_once(self, manifest: Path):
        rows = read_manifest(manifest)

        train, valid, test = split_by_scaffold(rows)

        assert len(train) + len(valid) + len(test) == len(rows)
        placed = sorted(row.image.name for part in (train, valid, test) for row in part)
        assert placed == sorted(row.image.name for row in rows)

    def test_depictions_travel_with_their_molecule(self, manifest: Path):
        parts = split_by_scaffold(read_manifest(manifest))

        for part in parts:
            counts = {}
            for row in part:
                counts[row.inchikey] = counts.get(row.inchikey, 0) + 1
            assert set(counts.values()) <= {DEPICTIONS_PER_MOLECULE}

    def test_split_is_deterministic(self, manifest: Path):
        rows = read_manifest(manifest)

        first = split_by_scaffold(rows)
        second = split_by_scaffold(rows)

        assert [r.image for r in first[2]] == [r.image for r in second[2]]


class TestToTensor:
    def test_shape_and_normalization(self):
        pixels = to_tensor(Image.new("RGB", (40, 20), (255, 255, 255)), size=224)

        assert pixels.shape == (3, 224, 224)
        assert pixels.dtype == torch.float32

    def test_pads_rather_than_stretching(self):
        """A wide image padded to square must not fill the frame.

        Stretching would change bond-length ratios and ring geometry, and differently for tall
        molecules than for wide ones.
        """
        wide = Image.new("RGB", (40, 20), (255, 255, 255))
        wide.paste((0, 0, 0), (0, 0, 40, 20))

        pixels = to_tensor(wide, size=64)

        # The content occupies the middle band; top and bottom rows are padding.
        assert pixels[0, 0, 0] != pixels[0, 32, 32]

    def test_padding_is_white_not_black(self):
        """Zero padding would ring every image in a border correlated with shape.

        The content here is black, so the padded rows can only match white if the padding really is
        white. A white test image would pass whatever the pad colour was.
        """
        wide = Image.new("RGB", (40, 20), (0, 0, 0))
        white = to_tensor(Image.new("RGB", (8, 8), (255, 255, 255)), size=64)

        pixels = to_tensor(wide, size=64)

        assert pixels[0, 0, 0].item() == pytest.approx(white[0, 0, 0].item(), abs=1e-5)
        assert pixels[0, 32, 32].item() != pytest.approx(white[0, 0, 0].item(), abs=1e-5)

    def test_square_images_are_not_padded(self):
        square = Image.new("RGB", (32, 32), (255, 255, 255))

        assert to_tensor(square, size=64).shape == (3, 64, 64)


class TestPairDataset:
    def test_yields_pixels_target_and_key(self, manifest: Path, cache: EmbeddingCache):
        rows = read_manifest(manifest)

        dataset = PairDataset(rows, cache, image_size=64)
        pixels, target, key = dataset[0]

        assert pixels.shape == (3, 64, 64)
        assert target.shape == (512,)
        assert key == rows[0].inchikey

    def test_target_is_the_molecules_own_embedding(self, manifest: Path, cache: EmbeddingCache):
        """Both depictions of a molecule must carry the same target."""
        rows = read_manifest(manifest)
        dataset = PairDataset(rows, cache, image_size=64)

        first, second = dataset[0], dataset[1]

        assert first[2] == second[2]
        assert torch.equal(first[1], second[1])
        assert torch.equal(first[1], cache.get(first[2]))

    def test_length_is_the_depiction_count(self, manifest: Path, cache: EmbeddingCache):
        rows = read_manifest(manifest)

        assert len(PairDataset(rows, cache, image_size=64)) == len(rows)

    def test_raises_up_front_when_a_molecule_is_missing_from_the_cache(self, manifest: Path):
        """Checked at construction, not at the last batch of the first epoch."""
        rows = read_manifest(manifest)
        partial = EmbeddingCache(
            inchikeys=(MOLECULES[0][0],),
            canonical_smiles=(MOLECULES[0][1],),
            embeddings=torch.randn(1, 512),
        )

        with pytest.raises(KeyError, match=r"not in the embedding cache"):
            PairDataset(rows, partial, image_size=64)
