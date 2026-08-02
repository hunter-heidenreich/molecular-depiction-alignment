"""The DINOv2 vision tower and the projection head trained on top of it.

The backbone is a generic natural-image model that has never seen a molecule. How much of it moves
is set by `config.trainable`, swept as a condition rather than chosen:

- `projection_only`: frozen throughout, the v1 pre-registered setting.
- `lora`: low-rank adapters on the attention projections, backbone weights still frozen, so the
  public checkpoint stays byte-identical.
- `top_blocks`: the top N transformer blocks unfrozen outright, full rank.

**Resolution is a track parameter, not a profile one.** DINOv2 was trained at 518x518 with patch 14;
running at 224 costs roughly 5x less compute per image and lets the whole loop run on a Mac, at the
price of interpolated position embeddings and a coarser grid. It changes what the model sees, so it
must be identical across the arms and must not change when the run moves to the A100. v2 stays at
224: raising it would confound the unfreeze with a rendering-specific gain.
"""

import math
from collections.abc import Callable
from typing import cast

import timm
import torch
from torch import nn

from mdalign.config.models import ProjectionConfig, VisionTowerConfig

# DINOv2's own normalization: the ImageNet statistics its features were trained against. Depiction
# statistics would move the input off the distribution the frozen weights expect.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class LoRALinear(nn.Module):
    """A frozen `nn.Linear` with a trainable low-rank update beside it.

    Computes `base(x) + (alpha / rank) * B @ A @ x`, the original LoRA formulation. The base weight
    never moves, so the public DINOv2 checkpoint is untouched.

    **`lora_b` initializes to zero, making the adapter an exact no-op at step 0.** A LoRA run
    therefore begins as the identical function of pixels `projection_only` computes, so any
    divergence from the frozen baseline is training, not initialization. Pinned by a test.
    """

    def __init__(self, base: nn.Linear, rank: int, alpha: float) -> None:
        """Wrap a linear layer.

        Args:
            base: The layer to adapt. Its parameters are frozen in place here.
            rank: Inner dimension of the update.
            alpha: Scaling numerator; the applied multiplier is `alpha / rank`, so sweeping rank at
                fixed alpha leaves the update's effective step size alone.
        """
        super().__init__()
        self.base = base
        self.base.requires_grad_(False)
        self.scaling = alpha / rank

        self.lora_a = nn.Parameter(torch.empty(rank, base.in_features))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank))
        # Kaiming on A, zeros on B: the standard pairing.
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the frozen base plus the low-rank update."""
        update = nn.functional.linear(nn.functional.linear(x, self.lora_a), self.lora_b)
        return self.base(x) + update * self.scaling

    def merged_weight(self) -> torch.Tensor:
        """The base weight with the low-rank update folded in.

        `W + (alpha / rank) * B @ A`. The update is a plain linear map, so folding it in is **exact,
        not an approximation**: the merged layer computes the same function this module does, to
        floating-point associativity. Pinned by a test.
        """
        update = self.lora_b @ self.lora_a
        return self.base.weight + update * self.scaling


class VisionTower(nn.Module):
    """A DINOv2 backbone producing one pooled vector per image.

    Under `projection_only` it is frozen and permanently in eval mode, which licenses the feature
    cache: its output is a constant, so precomputing it approximates nothing.
    """

    def __init__(self, config: VisionTowerConfig) -> None:
        """Load the backbone and unfreeze whatever the track asks for.

        Raises:
            ValueError: If the loaded backbone's width does not match the config, or if more blocks
                are requested than the backbone has.
        """
        super().__init__()
        self.config = config

        # num_classes=0 drops the classification head so forward() returns the pooled vector;
        # img_size interpolates the checkpoint's 518 position embeddings to the configured size.
        self.backbone = timm.create_model(
            config.model_id,
            pretrained=True,
            num_classes=0,
            img_size=config.image_size,
        )
        # nn.Module.__getattr__ is typed as returning Tensor | Module, so timm's own attributes need
        # a cast to be read as the ints they are. Same at each hop into timm's submodules below.
        width = cast("int", self.backbone.num_features)
        if width != config.embed_dim:
            raise ValueError(
                f"{config.model_id} produces {width}-d features but the track declares "
                f"vision_tower.embed_dim={config.embed_dim}"
            )

        # Freeze everything first, then re-enable what the mode wants: a mode that unfreezes nothing
        # is frozen by construction, not by whichever branch remembered to disable gradients.
        self.backbone.eval()
        self.backbone.requires_grad_(False)

        if config.trainable == "lora":
            # Config validation guarantees both are set for this mode.
            self._apply_lora(cast("int", config.lora_rank), cast("float", config.lora_alpha))
        elif config.trainable == "top_blocks":
            self._unfreeze_top_blocks(cast("int", config.top_blocks))

    def _apply_lora(self, rank: int, alpha: float) -> None:
        """Wrap each block's attention projections in a LoRA adapter.

        **Attention only, not the MLP.** Attention is where the model decides what to read, so
        re-keying it off ink texture and onto topology is the mechanism being tested; rank is
        already the dial for capacity.
        """
        blocks = cast("nn.ModuleList", self.backbone.blocks)
        for block in blocks:
            attn = cast("nn.Module", block.attn)
            attn.qkv = LoRALinear(cast("nn.Linear", attn.qkv), rank, alpha)
            attn.proj = LoRALinear(cast("nn.Linear", attn.proj), rank, alpha)

    def _unfreeze_top_blocks(self, count: int) -> None:
        """Unfreeze the top `count` transformer blocks and the final norm.

        The final `norm` goes with them: it produces the pooled vector the head reads, and leaving
        it frozen while the blocks beneath it move would hold the output to statistics those blocks
        no longer produce.

        Raises:
            ValueError: If the backbone has fewer blocks than requested.
        """
        blocks = cast("nn.ModuleList", self.backbone.blocks)
        if count > len(blocks):
            raise ValueError(
                f"vision_tower.top_blocks={count} exceeds the {len(blocks)} blocks in {self.config.model_id}"
            )
        for block in blocks[len(blocks) - count :]:
            block.requires_grad_(True)
        cast("nn.Module", self.backbone.norm).requires_grad_(True)

    @property
    def embed_dim(self) -> int:
        """Width of the features this tower produces."""
        return cast("int", self.backbone.num_features)

    @property
    def backbone_trains(self) -> bool:
        """Whether any backbone parameter receives gradients."""
        return self.config.trainable != "projection_only"

    def backbone_parameters(self) -> list[nn.Parameter]:
        """The trainable backbone parameters, for their own optimizer group.

        Empty under `projection_only`, making the optimizer split a no-op on the frozen path.
        """
        return [parameter for parameter in self.backbone.parameters() if parameter.requires_grad]

    def set_grad_checkpointing(self, enable: bool) -> None:
        """Trade recomputation for activation memory in the backbone.

        Driven by the profile, not the track: it changes memory and speed, not what is computed.
        """
        if self.backbone_trains:
            set_checkpointing = cast("Callable[[bool], None]", self.backbone.set_grad_checkpointing)
            set_checkpointing(enable)

    def train(self, mode: bool = True) -> "VisionTower":
        """Follow the parent's mode only when the backbone actually trains.

        `AlignmentModel.train()` recurses into every child. Under `projection_only` the backbone is
        pinned to eval regardless, so a frozen run cannot silently start updating normalization
        statistics if the backbone is ever swapped for one that has them.
        """
        super().train(mode)
        if not self.backbone_trains:
            self.backbone.eval()
        return self

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        """Embed a `(batch, 3, size, size)` normalized image tensor to `(batch, embed_dim)`.

        Under `projection_only` this runs under `no_grad`, so the backbone costs no activation
        memory. `no_grad` and not `inference_mode`, because inference tensors cannot take part in
        autograd and this output feeds the trainable head.
        """
        if self.backbone_trains:
            return self.backbone(pixels)
        with torch.no_grad():
            return self.backbone(pixels)


class ProjectionHead(nn.Module):
    """Maps vision features into MIST's embedding space.

    With `hidden_dim` unset it is a single linear layer, the plain reading of "train only a
    projection head" in the pre-registered result.
    """

    def __init__(self, config: ProjectionConfig, in_dim: int) -> None:
        """Build the head on features of width `in_dim`."""
        super().__init__()
        self.config = config
        if config.hidden_dim is None:
            self.net = nn.Linear(in_dim, config.dim)
        else:
            self.net = nn.Sequential(
                nn.Linear(in_dim, config.hidden_dim),
                nn.GELU(),
                nn.Dropout(config.dropout),
                nn.Linear(config.hidden_dim, config.dim),
            )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Project a `(batch, in_dim)` tensor into `(batch, config.dim)`."""
        return self.net(features)


class AlignmentModel(nn.Module):
    """The trainable model: a backbone plus a projection head.

    Both arms use this unchanged; only the objective differs (invariant 7). How much of the backbone
    moves is a track parameter, identical across the arms too.
    """

    def __init__(self, vision: VisionTowerConfig, projection: ProjectionConfig, target_dim: int) -> None:
        """Assemble the model.

        Raises:
            ValueError: If the projection output does not match `target_dim`, the width of the MIST
                embeddings being aligned to. Checked here so a mismatched track fails at
                construction, not at the first loss computation.
        """
        super().__init__()
        if projection.dim != target_dim:
            raise ValueError(
                f"projection.dim={projection.dim} does not match the text tower's {target_dim}-d embeddings"
            )
        self.tower = VisionTower(vision)
        self.head = ProjectionHead(projection, self.tower.embed_dim)

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        """Embed `(batch, 3, size, size)` pixels into MIST's `(batch, projection.dim)` space."""
        return self.head(self.tower(pixels))

    def from_features(self, features: torch.Tensor) -> torch.Tensor:
        """Project a `(batch, tower.embed_dim)` tensor from `FeatureCache`, skipping the backbone.

        Equivalent to `forward` on the images those features came from, because the backbone is
        frozen: the skipped computation is a constant, not an approximation.

        Raises:
            ValueError: If the backbone trains, making its output a function of the weights rather
                than a constant. The cache would still load and the run would still converge,
                training the head against features the model no longer produces and reporting it as
                an unfrozen run. `prepare` already refuses a cache whose provenance disagrees with
                the track; this is the second lock on that door.
        """
        if self.tower.backbone_trains:
            raise ValueError(
                f"vision_tower.trainable={self.tower.config.trainable!r} updates the backbone, "
                "so cached features are stale the moment training starts; run on pixels"
            )
        return self.head(features)

    def set_grad_checkpointing(self, enable: bool) -> None:
        """Enable activation checkpointing in the backbone. See `VisionTower`."""
        self.tower.set_grad_checkpointing(enable)

    def export_backbone(self) -> dict[str, torch.Tensor]:
        """A complete backbone state dict that `timm` can load directly.

        The release artifact, unlike `trainable_backbone_state`, which stores only what moved. A
        published checkpoint should need none of this package: `timm.create_model(...)`,
        `load_state_dict`, done.

        Under `lora` the adapters are **folded into the base weights**, so the exported model is a
        plain ViT with no adapter modules and no inference overhead. Under `top_blocks` and
        `projection_only` the backbone is already plain and this is a straight copy.
        """
        if self.tower.config.trainable != "lora":
            return {name: tensor.detach().clone() for name, tensor in self.tower.backbone.state_dict().items()}

        merged: dict[str, torch.Tensor] = {}
        adapters = {
            name: module for name, module in self.tower.backbone.named_modules() if isinstance(module, LoRALinear)
        }
        for name, tensor in self.tower.backbone.state_dict().items():
            # `blocks.0.attn.qkv.base.weight` -> `blocks.0.attn.qkv.weight` with the update folded
            # in; `...base.bias` -> `...bias` unchanged, LoRA not touching the bias.
            if name.endswith(".lora_a") or name.endswith(".lora_b"):
                continue
            if ".base." in name:
                owner, _, leaf = name.rpartition(".base.")
                target = f"{owner}.{leaf}"
                merged[target] = adapters[owner].merged_weight() if leaf == "weight" else tensor.detach().clone()
            else:
                merged[name] = tensor.detach().clone()
        return merged

    def trainable_parameters(self) -> list[nn.Parameter]:
        """Return the parameters an optimizer should be given."""
        return [parameter for parameter in self.parameters() if parameter.requires_grad]

    def head_parameters(self) -> list[nn.Parameter]:
        """The projection head's parameters, for their own optimizer group."""
        return [parameter for parameter in self.head.parameters() if parameter.requires_grad]

    def backbone_parameters(self) -> list[nn.Parameter]:
        """The trainable backbone parameters. Empty under `projection_only`."""
        return self.tower.backbone_parameters()

    def trainable_backbone_state(self) -> dict[str, torch.Tensor]:
        """The backbone tensors a checkpoint must carry, keyed as under `tower.backbone`.

        Only the ones that move: LoRA adapters, or the unfrozen top blocks and final norm, and so
        empty when nothing in the backbone trains. The rest is byte-identical to the public timm
        checkpoint the track names, so storing it would make every file ~85 MB to preserve nothing.
        """
        trainable = {name for name, parameter in self.tower.backbone.named_parameters() if parameter.requires_grad}
        return {
            name: tensor.detach().clone()
            for name, tensor in self.tower.backbone.state_dict().items()
            if name in trainable
        }

    def load_trainable_backbone_state(self, state: dict[str, torch.Tensor]) -> None:
        """Restore what `trainable_backbone_state` saved.

        Raises:
            ValueError: If the stored keys do not match what this model expects to train. A
                checkpoint written under one trainable mode and loaded into another would otherwise
                restore a partial model silently.
        """
        expected = set(self.trainable_backbone_state())
        if set(state) != expected:
            raise ValueError(
                f"checkpoint carries {len(state)} trainable backbone tensors but this track "
                f"({self.tower.config.trainable!r}) trains {len(expected)}; the modes disagree"
            )
        if state:
            self.tower.backbone.load_state_dict(state, strict=False)
