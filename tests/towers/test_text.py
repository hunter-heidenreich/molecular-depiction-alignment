"""Tests for the frozen MIST text tower.

Everything here downloads the checkpoint, so the whole module is marked `network` and CI skips it.
That is the intended trade: these are the tests that would catch a real regression in the text
tower, and they cannot run without the real weights.
"""

import pytest
import torch

from mdalign.towers.text import MistTextTower, resolve_device

pytestmark = pytest.mark.network


@pytest.fixture(scope="module")
def tower() -> MistTextTower:
    """One tower for the module. Loading costs a download plus a few seconds."""
    return MistTextTower(device="cpu")


class TestResolveDevice:
    def test_honours_request_when_device_given(self):
        assert resolve_device("cpu") == torch.device("cpu")

    def test_returns_a_device_when_auto_detecting(self):
        assert resolve_device().type in {"cuda", "mps", "cpu"}


class TestMistTextTower:
    def test_embed_dim_is_512_when_loaded(self, tower: MistTextTower):
        """512 is what both track configs declare as text_tower.embed_dim."""
        assert tower.embed_dim == 512

    def test_shape_matches_input_when_encoding(self, tower: MistTextTower):
        embeddings = tower.encode(["CCO", "CCCO", "c1ccccc1"])

        assert embeddings.shape == (3, 512)

    def test_model_is_frozen_when_loaded(self, tower: MistTextTower):
        """MIST is never fine-tuned (invariant 3)."""
        assert not tower.model.training
        assert all(not p.requires_grad for p in tower.model.parameters())

    def test_no_pooler_when_loaded(self, tower: MistTextTower):
        """A randomly initialized pooler must not be attached.

        If this fails, `pooler_output` exists and returns noise, and the next person to reach for it
        gets plausible garbage instead of an error.
        """
        assert getattr(tower.model, "pooler", None) is None

    def test_embeddings_are_batch_invariant_when_padding_differs(self, tower: MistTextTower):
        """Padding must not change a molecule's embedding.

        Encoded alone, ethanol is 3 tokens. Encoded beside caffeine it is padded to 28. If attention
        masking were wrong these would differ, and the precomputed cache would depend on batch
        composition.
        """
        alone = tower.encode(["CCO"])
        batched = tower.encode(["CCO", "Cn1cnc2c1c(=O)n(C)c(=O)n2C"])

        assert torch.allclose(alone[0], batched[0], atol=1e-4)

    def test_input_form_does_not_matter_when_smiles_describe_one_molecule(self, tower: MistTextTower):
        """Encoding normalizes, so aromatic and kekulized spellings agree."""
        embeddings = tower.encode(["c1ccccc1", "C1=CC=CC=C1"])

        assert torch.allclose(embeddings[0], embeddings[1], atol=1e-4)

    def test_similar_molecules_score_higher_when_compared(self, tower: MistTextTower):
        """The smoke-test criterion, as a test rather than a script."""
        embeddings = torch.nn.functional.normalize(tower.encode(["CCO", "CCCO", "Cn1cnc2c1c(=O)n(C)c(=O)n2C"]), dim=-1)

        similar = (embeddings[0] @ embeddings[1]).item()
        dissimilar = (embeddings[0] @ embeddings[2]).item()
        assert similar > dissimilar

    def test_raises_when_smiles_is_unparseable(self, tower: MistTextTower):
        with pytest.raises(ValueError, match=r"could not parse SMILES"):
            tower.encode(["not a molecule"])
