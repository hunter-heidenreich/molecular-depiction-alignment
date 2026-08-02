"""Export a trained checkpoint as standalone, publishable weights.

    uv run python scripts/54_export_weights.py \\
        --checkpoint runs/v2_unfrozen_1m_top_blocks/v2_arm_a_siglip_top_blocks/checkpoint.pt \\
        --out-dir release/mdalign-v2-contrastive

A training checkpoint stores only what moved, because this package can rebuild the rest from the
track config. A **published** checkpoint should need none of this
package: `timm.create_model(...)`, `load_state_dict`, and a linear head is the whole contract. So
this writes three files per model:

- `backbone.pt`, a complete ViT state dict keyed exactly as `timm`'s is. Under `lora` the adapters
  are folded into the base weights, which is exact (the adapter is a linear map) and removes LoRA's
  per-block inference overhead.
- `projection_head.pt`, the 197,120-parameter linear map from the 384-d vision feature into MIST's
  512-d space.
- `metadata.json`, recording the track, the epoch, the backbone these weights are a derivative of,
  and the embedding space.

`LICENSE`, `LICENSE.weights` and `NOTICE` are copied in beside them. The obligations attach to the
weights rather than to the repository they were built in, and the weights carry different terms from
the code: research-only, mirroring MIST. See `LICENSE.weights`.

**These weights are a derivative of DINOv2** (`vit_small_patch14_reg4_dinov2`, Apache-2.0), so a
release must carry the Apache-2.0 NOTICE and attribution. The training data is PubChem-only by
construction and MolParser data was never trained on, so nothing propagates from the data side. See
`PROVENANCE.md`.
"""

import argparse
import json
import sys
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="54_export_weights", description="Export publishable standalone weights.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Trained checkpoint to export.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Destination directory.")
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Rebuild the exported backbone with timm and check it reproduces the checkpoint's outputs.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()

    import timm
    import torch

    from mdalign.align.checkpoint import load as load_checkpoint

    state = load_checkpoint(args.checkpoint)
    track = state.track
    args.out_dir.mkdir(parents=True, exist_ok=True)

    backbone = state.model.export_backbone()
    torch.save(backbone, args.out_dir / "backbone.pt")
    torch.save(state.model.head.state_dict(), args.out_dir / "projection_head.pt")

    metadata = {
        "track": track.name,
        "objective": track.objective,
        "epoch": state.epoch,
        "step": state.step,
        "trainable": track.vision_tower.trainable,
        "image_size": track.vision_tower.image_size,
        "backbone_model_id": track.vision_tower.model_id,
        "backbone_parameters": sum(t.numel() for t in backbone.values()),
        "projection_parameters": sum(p.numel() for p in state.model.head.parameters()),
        "embedding_space": {
            "dim": track.projection.dim,
            "target_model": track.text_tower.model_id,
            "pooling": track.text_tower.pooling,
            "note": (
                "Outputs live in the frozen MIST embedding space; MIST is needed to embed molecules for comparison."
            ),
        },
        "license": "research-only; see LICENSE.weights",
        "derivative_of": {
            "model": track.vision_tower.model_id,
            "license": "Apache-2.0",
            "obligation": "NOTICE and attribution must travel with these weights.",
        },
        "alignment_target": {
            "model": track.text_tower.model_id,
            "note": (
                "Trained to predict this model's embeddings. Its published terms are research-only, "
                "which is why these weights carry the same. No parameters of it are included here."
            ),
        },
        "training_data": "PubChem only. MolParser/WildMol used for evaluation only, never trained on.",
    }
    (args.out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    # The weights are a derivative of DINOv2, so the licence and attribution travel with them rather
    # than stay behind in the repository. Copied here rather than left to whoever runs the upload,
    # because this is the only step that knows a release is being produced. `metadata.json` names
    # the obligation; without this it was the only thing discharging it.
    repo_root = Path(__file__).resolve().parent.parent
    for name in ("LICENSE", "LICENSE.weights", "NOTICE"):
        source = repo_root / name
        if not source.exists():
            print(f"FAILED: {source} is missing and a release must carry it.")
            return 1
        (args.out_dir / name).write_text(source.read_text(encoding="utf-8"), encoding="utf-8")

    print(f"wrote {args.out_dir}/")
    print("  LICENSE(.weights)   Apache-2.0 for DINOv2, the research-only terms for these weights")
    print("  NOTICE              the DINOv2 attribution, required to travel with the weights")
    print(f"  backbone.pt         {metadata['backbone_parameters']:,} parameters, timm-loadable")
    print(
        f"  projection_head.pt  {metadata['projection_parameters']:,} parameters -> {track.projection.dim}-d MIST space"
    )
    print(f"  metadata.json       {track.name}, epoch {state.epoch}, trainable={track.vision_tower.trainable}")

    if args.verify:
        # The check that matters: the exported weights must be the same function of pixels as the
        # checkpoint they came from. Merging is exact, so any disagreement here means the export is
        # wrong, not imprecise.
        rebuilt = timm.create_model(
            track.vision_tower.model_id, pretrained=False, num_classes=0, img_size=track.vision_tower.image_size
        )
        rebuilt.load_state_dict(torch.load(args.out_dir / "backbone.pt", weights_only=True))
        rebuilt.eval()
        state.model.eval()

        torch.manual_seed(0)
        pixels = torch.randn(2, 3, track.vision_tower.image_size, track.vision_tower.image_size)
        with torch.no_grad():
            delta = (state.model.tower(pixels) - rebuilt(pixels)).abs().max().item()
        print(f"  verify: max abs difference from the checkpoint {delta:.2e}")
        if delta > 1e-4:
            print("  VERIFY FAILED: the export is not the model it came from", file=sys.stderr)
            return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
