"""Smoke test: does the text tower load and embed anything sensible?

Doubles as the retrieval sanity baseline the harness baselines build on. Two checks:

1. Cosine similarity ranks a chemically similar pair above a dissimilar one. If this fails, MIST is
   loaded wrong, pooled wrong, or fed the wrong strings.
2. The checkpoint's shipped tokenizer.json and smirk agree token for token. smirk wins if they
   diverge, being what MIST was trained with, and a divergence is a finding to record, not shrug
   off.

Exits non-zero if either check fails: this is a gate.
"""

import argparse
import sys

import smirk
import torch
import torch.nn.functional as F

from mdalign.towers.text import MIST_CHECKPOINT, MistTextTower
from mdalign_chem.smiles import kekulized_smiles

# Alcohols of increasing chain length, then three molecules that share nothing with them. The gap
# wants to be obvious, not marginal: a smoke test that passes by 0.01 is not evidence the tower
# works.
PANEL = {
    "ethanol": "CCO",
    "propanol": "CCCO",
    "butanol": "CCCCO",
    "benzene": "c1ccccc1",
    "aspirin": "CC(=O)Oc1ccccc1C(=O)O",
    "caffeine": "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
}

SIMILAR_PAIR = ("ethanol", "propanol")
DISSIMILAR_PAIR = ("ethanol", "caffeine")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="00_smoke_mist",
        description="Verify the frozen MIST text tower loads, embeds, and ranks similarity sensibly.",
    )
    parser.add_argument("--checkpoint", default=MIST_CHECKPOINT, help="HuggingFace model id or local path.")
    parser.add_argument("--device", default=None, help="Force a torch device. Auto-detected by default.")
    return parser


def check_similarity(tower: MistTextTower) -> bool:
    names = list(PANEL)
    embeddings = F.normalize(tower.encode([PANEL[name] for name in names]), dim=-1)
    similarity = embeddings @ embeddings.T

    print("\nCosine similarity")
    width = max(len(name) for name in names)
    print(" " * (width + 2) + "  ".join(f"{name[:6]:>6}" for name in names))
    for row, name in enumerate(names):
        cells = "  ".join(f"{similarity[row, col]:6.3f}" for col in range(len(names)))
        print(f"{name:<{width}}  {cells}")

    similar = similarity[names.index(SIMILAR_PAIR[0]), names.index(SIMILAR_PAIR[1])].item()
    dissimilar = similarity[names.index(DISSIMILAR_PAIR[0]), names.index(DISSIMILAR_PAIR[1])].item()

    print(f"\n  similar     {SIMILAR_PAIR[0]:>10} / {SIMILAR_PAIR[1]:<10} {similar:6.3f}")
    print(f"  dissimilar  {DISSIMILAR_PAIR[0]:>10} / {DISSIMILAR_PAIR[1]:<10} {dissimilar:6.3f}")
    print(f"  gap         {similar - dissimilar:+.3f}")

    passed = similar > dissimilar
    print(f"  {'PASS' if passed else 'FAIL'}: cosine(similar) {'>' if passed else '<='} cosine(dissimilar)")
    return passed


def check_tokenizer_agreement(tower: MistTextTower) -> bool:
    bundled = smirk.SmirkTokenizerFast()

    print("\nTokenizer agreement (checkpoint tokenizer.json vs smirk)")
    divergent: list[str] = []
    for name, raw in PANEL.items():
        molecule = kekulized_smiles(raw)
        from_checkpoint = tower.tokenizer(molecule)["input_ids"]
        from_smirk = bundled(molecule)["input_ids"]

        agrees = from_checkpoint == from_smirk
        if not agrees:
            divergent.append(name)
        print(f"  {'ok  ' if agrees else 'DIFF'}  {name:<10} {len(from_checkpoint):>3} tokens  {molecule}")
        if not agrees:
            print(f"          checkpoint {from_checkpoint}")
            print(f"          smirk      {from_smirk}")

    if divergent:
        print(f"  DIVERGENCE on {len(divergent)}/{len(PANEL)}: {', '.join(divergent)}")
        print("  smirk is authoritative (it is what MIST was trained with). Record the divergence.")
    else:
        print(f"  PASS: identical token ids on all {len(PANEL)} molecules")
    return not divergent


def main() -> int:
    args = build_parser().parse_args()

    print(f"Loading {args.checkpoint}")
    tower = MistTextTower(checkpoint=args.checkpoint, device=args.device)
    print(f"  device      {tower.device}")
    print(f"  embed_dim   {tower.embed_dim}")
    print(f"  torch       {torch.__version__}")

    similarity_ok = check_similarity(tower)
    tokenizer_ok = check_tokenizer_agreement(tower)

    print()
    if similarity_ok and tokenizer_ok:
        print("text tower smoke test: GREEN")
        return 0
    print("text tower smoke test: RED. Nothing downstream is meaningful until this passes.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
