"""Tests for the frozen-MIST embedding cache.

The cache is the alignment target for every downstream run, so the failures that matter are the
quiet ones: a key mapping to the wrong vector, or a round-trip through disk that changes the
numbers. Neither would raise; both would show up as training results that are merely worse than
expected.

Building a cache needs the real checkpoint, so those tests carry `network`. The cache's own
behaviour is tested against synthetic embeddings, which is faster and tests more.
"""

from pathlib import Path

import pytest
import torch

from mdalign.towers.precompute import EmbeddingCache, build, read, write

KEYS = ("AAAAAAAAAAAAAA-AAAAAAAAAA-A", "BBBBBBBBBBBBBB-BBBBBBBBBB-B", "CCCCCCCCCCCCCC-CCCCCCCCCC-C")
SMILES = ("CCO", "CCCO", "c1ccccc1")


@pytest.fixture
def cache() -> EmbeddingCache:
    torch.manual_seed(0)
    return EmbeddingCache(inchikeys=KEYS, canonical_smiles=SMILES, embeddings=torch.randn(3, 8))


class TestEmbeddingCache:
    def test_length_is_the_molecule_count(self, cache: EmbeddingCache):
        assert len(cache) == 3
        assert cache.embed_dim == 8

    def test_get_returns_the_matching_row(self, cache: EmbeddingCache):
        assert torch.equal(cache.get(KEYS[1]), cache.embeddings[1])

    def test_raises_when_molecule_is_absent(self, cache: EmbeddingCache):
        with pytest.raises(KeyError, match=r"is not in the cache"):
            cache.get("ZZZZZZZZZZZZZZ-ZZZZZZZZZZ-Z")

    def test_stack_preserves_the_requested_order(self, cache: EmbeddingCache):
        """A batch's targets must line up with its images, not with the cache."""
        stacked = cache.stack([KEYS[2], KEYS[0], KEYS[2]])

        assert torch.equal(stacked[0], cache.embeddings[2])
        assert torch.equal(stacked[1], cache.embeddings[0])
        assert torch.equal(stacked[2], cache.embeddings[2])

    def test_stack_raises_when_any_molecule_is_absent(self, cache: EmbeddingCache):
        with pytest.raises(KeyError, match=r"not in the cache"):
            cache.stack([KEYS[0], "ZZZZZZZZZZZZZZ-ZZZZZZZZZZ-Z"])

    def test_contains_reports_membership(self, cache: EmbeddingCache):
        assert KEYS[0] in cache
        assert "ZZZZZZZZZZZZZZ-ZZZZZZZZZZ-Z" not in cache

    def test_merge_unions_and_stacks_across_both(self, cache: EmbeddingCache):
        other = EmbeddingCache(
            inchikeys=("DDDDDDDDDDDDDD-DDDDDDDDDD-D",),
            canonical_smiles=("CCCC",),
            embeddings=torch.ones(1, 8),
        )

        merged = cache.merge(other)

        assert len(merged) == 4
        assert torch.equal(merged.stack([KEYS[0], "DDDDDDDDDDDDDD-DDDDDDDDDD-D"])[1], torch.ones(8))

    def test_merge_keeps_this_cache_on_key_collision(self, cache: EmbeddingCache):
        clashing = EmbeddingCache(inchikeys=(KEYS[0],), canonical_smiles=("XXX",), embeddings=torch.ones(1, 8))

        merged = cache.merge(clashing)

        assert len(merged) == 3
        assert torch.equal(merged.get(KEYS[0]), cache.embeddings[0])

    def test_centered_by_subtracts_and_leaves_this_cache_alone(self, cache: EmbeddingCache):
        centroid = cache.embeddings.mean(0)
        original = cache.embeddings.clone()

        centered = cache.centered_by(centroid)

        assert torch.allclose(centered.embeddings.mean(0), torch.zeros(8), atol=1e-6)
        assert torch.equal(cache.embeddings, original)
        assert centered.inchikeys == cache.inchikeys

    def test_raises_when_arrays_disagree(self):
        with pytest.raises(ValueError, match=r"cache arrays disagree"):
            EmbeddingCache(inchikeys=KEYS, canonical_smiles=SMILES, embeddings=torch.randn(2, 8))


class TestRoundTrip:
    def test_embeddings_are_unchanged_by_a_write_and_read(self, cache: EmbeddingCache, tmp_path: Path):
        """Exact equality, not approximate. Both sides are float32."""
        path = tmp_path / "nested" / "cache.npz"

        write(cache, path)
        reloaded = read(path)

        assert reloaded.inchikeys == cache.inchikeys
        assert reloaded.canonical_smiles == cache.canonical_smiles
        assert torch.equal(reloaded.embeddings, cache.embeddings)

    def test_lookup_survives_the_round_trip(self, cache: EmbeddingCache, tmp_path: Path):
        path = tmp_path / "cache.npz"
        write(cache, path)

        reloaded = read(path)

        for key in KEYS:
            assert torch.equal(reloaded.get(key), cache.get(key))

    def test_raises_when_file_is_not_a_cache(self, tmp_path: Path):
        import numpy as np

        path = tmp_path / "other.npz"
        np.savez(path, something_else=np.zeros(3))

        with pytest.raises(ValueError, match=r"is not an embedding cache"):
            read(path)


class TestBuild:
    """`build` collapses duplicates and guards the one identity failure mode."""

    class FakeTower:
        """Encodes deterministically from the SMILES length. No checkpoint needed."""

        embed_dim = 4

        def encode(self, smiles, batch_size: int = 64) -> torch.Tensor:
            return torch.stack([torch.full((4,), float(len(one))) for one in smiles])

    def test_collapses_duplicate_molecules(self):
        """A pair manifest lists each molecule once per depiction."""
        tower = self.FakeTower()
        pairs = [(KEYS[0], SMILES[0]), (KEYS[0], SMILES[0]), (KEYS[1], SMILES[1])]

        built = build(tower, pairs)

        assert len(built) == 2

    def test_output_is_sorted_by_key(self):
        """Sorted output makes the artifact byte-stable across runs."""
        tower = self.FakeTower()

        built = build(tower, [(KEYS[2], SMILES[2]), (KEYS[0], SMILES[0]), (KEYS[1], SMILES[1])])

        assert built.inchikeys == KEYS

    def test_embeddings_stay_aligned_with_their_keys(self):
        """The failure this guards: a vector filed under the wrong molecule.

        The fake tower encodes SMILES length, so each molecule's expected vector is known and
        shuffling the input must not shuffle the association.
        """
        tower = self.FakeTower()

        built = build(tower, [(KEYS[2], SMILES[2]), (KEYS[0], SMILES[0]), (KEYS[1], SMILES[1])])

        for key, smiles in zip(KEYS, SMILES, strict=True):
            assert built.get(key)[0].item() == pytest.approx(len(smiles))

    def test_raises_when_one_key_maps_to_two_structures(self):
        """InChIKey is a hash, so this must be checked rather than assumed.

        If it happened, one molecule's embedding would silently stand in for another's and every
        downstream number would be quietly wrong.
        """
        tower = self.FakeTower()

        with pytest.raises(ValueError, match=r"maps to two canonical SMILES"):
            build(tower, [(KEYS[0], "CCO"), (KEYS[0], "CCCO")])

    def test_reports_progress_when_callback_given(self):
        tower = self.FakeTower()
        seen: list[tuple[int, int]] = []

        build(tower, list(zip(KEYS, SMILES, strict=True)), batch_size=2, on_progress=lambda d, t: seen.append((d, t)))

        assert seen == [(2, 3), (3, 3)]

    def test_handles_an_empty_input(self):
        built = build(self.FakeTower(), [])

        assert len(built) == 0
        assert built.embed_dim == 4


@pytest.mark.network
class TestAgainstRealMist:
    def test_cache_matches_direct_encoding(self, tmp_path: Path):
        """The cache must hold what the tower would have produced in the loop."""
        from mdalign.towers.text import MistTextTower

        tower = MistTextTower(device="cpu")
        molecules = [("KEY-A", "CCO"), ("KEY-B", "c1ccccc1")]

        built = build(tower, molecules)
        path = tmp_path / "cache.npz"
        write(built, path)
        reloaded = read(path)

        direct = tower.encode(["CCO"])
        assert torch.allclose(reloaded.get("KEY-A"), direct[0], atol=1e-5)
