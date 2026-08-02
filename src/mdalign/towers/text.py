"""The frozen MIST text tower.

MIST-28M is the alignment target. It is never fine-tuned and never runs in the training loop: one
vector per unique canonical SMILES is precomputed and cached to disk. This module does that
encoding.

Two details are load-bearing, both from MIST's own recipe rather than
convention: pooling is `last_hidden_state[:, 0, :]`, and input is Kekulized. Changing either changes
what "MIST's embedding" means, making the Arm A / Arm B comparison a comparison of two different
targets.
"""

from collections.abc import Sequence
from typing import cast

# Importing smirk registers `SmirkTokenizerFast` with `AutoTokenizer`. The MIST checkpoint declares
# that class in its tokenizer_config.json and it is not a transformers built-in, so without this
# `from_pretrained` below fails with "Tokenizer class SmirkTokenizerFast does not exist".
import smirk  # noqa: F401
import torch
from transformers import AutoModel, AutoTokenizer
from transformers.tokenization_utils_base import PreTrainedTokenizerBase

from mdalign_chem.smiles import kekulized_smiles

MIST_CHECKPOINT = "mist-models/mist-28M-ti624ev1"

# MIST's positional embeddings run to 2048, and RoBERTa-style models reserve two slots via the
# padding-index offset. Sequences are checked rather than truncated: a truncated SMILES is a
# different molecule, and silently embedding one is exactly the failure this project is built to
# avoid.
MAX_TOKENS = 2046


def resolve_device(requested: str | None = None) -> torch.device:
    """Pick a torch device, preferring accelerators when available.

    The training path replaces this with the hardware profile. On its own it keeps the Mac usable
    without a config file.
    """
    if requested is not None:
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class MistTextTower:
    """Encodes SMILES into frozen MIST embeddings.

    The model is loaded in eval mode with gradients disabled and is never unfrozen. Instantiating
    this downloads the checkpoint (~107 MB) on first use.
    """

    def __init__(self, checkpoint: str = MIST_CHECKPOINT, device: str | None = None) -> None:
        """Load the MIST checkpoint and its tokenizer.

        Args:
            checkpoint: HuggingFace model id or local path.
            device: Explicit torch device string, or None to auto-detect.
        """
        self.checkpoint = checkpoint
        self.device = resolve_device(device)

        # The tokenizer comes from the checkpoint, not from smirk's bundled default vocab. The two
        # differ in size (165 vs 159) and the checkpoint's own tokenizer.json is what its embedding
        # matrix was trained against.
        self.tokenizer: PreTrainedTokenizerBase = AutoTokenizer.from_pretrained(checkpoint)

        # AutoModel, not AutoModelForMaskedLM: the encoder is wanted, not the LM
        # head. The resulting "weights not used: lm_head.*" warning is expected.
        #
        # add_pooling_layer=False matters. The checkpoint ships no pooler, so
        # AutoModel would otherwise attach a randomly initialized one and warn
        # about it. Nothing here reads `pooler_output`, but a random pooler on
        # the model is a trap: it produces plausible-looking noise for anyone
        # reaching for the obvious attribute instead of the [CLS] slice that
        # invariant 3 requires. Removing it makes that mistake impossible.
        self.model = AutoModel.from_pretrained(checkpoint, add_pooling_layer=False)
        self.model.eval()
        self.model.requires_grad_(False)
        self.model.to(self.device)

    @property
    def embed_dim(self) -> int:
        """Width of the embeddings this tower produces."""
        return int(self.model.config.hidden_size)

    def tokenize(self, smiles: Sequence[str]) -> dict[str, torch.Tensor]:
        """Kekulize and tokenize a batch of SMILES.

        Args:
            smiles: SMILES strings. Canonical or not; they are normalized here.

        Returns:
            The tokenizer's batch encoding, as tensors on this tower's device.

        Raises:
            ValueError: If any molecule is unparseable, or tokenizes to more than
                `MAX_TOKENS` tokens.
        """
        kekulized = [kekulized_smiles(one) for one in smiles]
        batch = self.tokenizer(kekulized, padding=True, return_tensors="pt")

        # BatchEncoding.__getitem__ is typed as returning `Encoding`, but with return_tensors="pt"
        # the values are tensors.
        length = int(cast("torch.Tensor", batch["input_ids"]).shape[1])
        if length > MAX_TOKENS:
            raise ValueError(f"Batch tokenizes to {length} tokens, over the {MAX_TOKENS} MIST supports")

        return {key: value.to(self.device) for key, value in batch.items()}

    @torch.inference_mode()
    def encode(self, smiles: Sequence[str], batch_size: int = 64) -> torch.Tensor:
        """Embed SMILES with frozen MIST.

        Args:
            smiles: SMILES strings.
            batch_size: Molecules per forward pass.

        Returns:
            A `(len(smiles), embed_dim)` float tensor on the CPU. Not normalized;
            callers wanting cosine similarity normalize themselves.

        Raises:
            ValueError: If any molecule is unparseable or too long.
        """
        chunks: list[torch.Tensor] = []
        for start in range(0, len(smiles), batch_size):
            batch = self.tokenize(smiles[start : start + batch_size])
            hidden = self.model(**batch).last_hidden_state

            # Invariant 3: [CLS] pooling, never mean pooling. MIST's own recipe for its similarity
            # and property heads.
            chunks.append(hidden[:, 0, :].float().cpu())

        return torch.cat(chunks, dim=0)
