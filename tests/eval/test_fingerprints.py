"""Morgan fingerprints and Tanimoto, the machinery hard distractors are built from."""

from pathlib import Path

import pytest

from mdalign.eval.fingerprints import (
    bulk_tanimoto,
    fingerprint,
    fingerprints,
    nearest_neighbor,
    read_fingerprints,
    tanimoto,
    write_fingerprints,
)


class TestTanimoto:
    def test_identical_molecules_score_one(self) -> None:
        ethanol = fingerprint("CCO")

        assert tanimoto(ethanol, ethanol) == pytest.approx(1.0)

    def test_disjoint_molecules_score_zero(self) -> None:
        assert tanimoto(fingerprint("CCO"), fingerprint("c1ccccc1")) == pytest.approx(0.0)

    def test_similar_molecules_score_between(self) -> None:
        similarity = tanimoto(fingerprint("CCO"), fingerprint("CCCO"))

        assert 0.0 < similarity < 1.0


class TestBulkTanimoto:
    def test_aligns_with_gallery_order(self) -> None:
        gallery = fingerprints(["CCO", "CCCO", "c1ccccc1"])

        similarities = bulk_tanimoto(gallery[0], gallery)

        assert similarities[0] == pytest.approx(1.0)
        assert similarities[2] == pytest.approx(0.0)

    def test_empty_gallery_is_empty(self) -> None:
        assert bulk_tanimoto(fingerprint("CCO"), []) == []


class TestNearestNeighbor:
    def test_excludes_the_query_itself(self) -> None:
        gallery = fingerprints(["CCO", "CCCO", "c1ccccc1"])

        neighbor = nearest_neighbor(0, gallery)

        assert neighbor is not None
        assert neighbor.row == 1

    def test_none_when_no_other_molecule(self) -> None:
        gallery = fingerprints(["CCO"])

        assert nearest_neighbor(0, gallery) is None


class TestFingerprint:
    def test_raises_on_unparseable_smiles(self) -> None:
        with pytest.raises(ValueError, match=r"could not parse"):
            fingerprint("not a molecule (((")


class TestFingerprintCache:
    def test_round_trips_preserving_tanimoto(self, tmp_path: Path) -> None:
        keys = ["A", "B", "C"]
        original = fingerprints(["CCO", "CCCO", "c1ccccc1"])
        path = tmp_path / "fp.npz"

        write_fingerprints(path, keys, original)
        restored_keys, restored = read_fingerprints(path)

        assert restored_keys == keys
        assert all(tanimoto(a, b) == pytest.approx(1.0) for a, b in zip(restored, original, strict=True))

    def test_round_trips_cross_similarity(self, tmp_path: Path) -> None:
        original = fingerprints(["CCO", "CCCO"])
        path = tmp_path / "fp.npz"

        write_fingerprints(path, ["A", "B"], original)
        _, restored = read_fingerprints(path)

        assert tanimoto(restored[0], restored[1]) == pytest.approx(tanimoto(original[0], original[1]))

    def test_empty_cache_round_trips(self, tmp_path: Path) -> None:
        path = tmp_path / "fp.npz"

        write_fingerprints(path, [], [])
        keys, restored = read_fingerprints(path)

        assert keys == []
        assert restored == []
