"""Score checkpoints on the test split, at whatever epoch they were saved from.

    uv run python scripts/53_rescore.py \\
        --checkpoints runs/v2_unfrozen_1m_lora/v2_arm_a_siglip_lora/best.pt \\
                      runs/v2_unfrozen_1m_lora/v2_arm_a_siglip_lora/checkpoint.pt \\
        --profile configs/profiles/a100.yaml \\
        --pairs data/processed/pairs_1m/pairs_evalclean.csv \\
        --cache data/processed/pairs_1m/mist_embeddings.npz

**Why this exists.** `31_compare.py` scores each arm from `best.pt`, selected on validation centered
cosine (`SELECTION_METRIC`). That rule is deliberately non-configurable: it is the one scalar both
arms are measured by, so the only arm-neutral thing to select on (invariant 7). In v2 it selected
**epoch 1 of 24 for the contrastive arm, in both trainable modes**: Arm A's centered cosine peaks
almost immediately and then decays while its own loss keeps falling, the documented decoupling
between the two. The comparison table therefore scored a one-epoch model against a fully trained
one.

This script is the reporting fix, not a rule change. It scores checkpoints already on disk, so the
contrastive arm can be quoted at both its selected and its final epoch, as a Pareto pair rather than
a single row. Changing the selection rule after seeing results would be exactly the retrofitting the
pre-registered result exists to prevent.

Every checkpoint goes through one identical procedure, so the rows are comparable. Pass a checkpoint
whose number is already known (Arm B's `best.pt`, say) to get a control row: if it does not
reproduce, the procedure moved and nothing else here can be trusted.
"""

import argparse
import sys
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="53_rescore", description="Score checkpoints on the held-out test split.")
    parser.add_argument("--checkpoints", type=Path, nargs="+", required=True, help="Checkpoints to score.")
    parser.add_argument("--profile", type=Path, required=True, help="Hardware profile YAML.")
    parser.add_argument("--pairs", type=Path, required=True, help="Pair manifest CSV.")
    parser.add_argument("--cache", type=Path, required=True, help="Precomputed frozen-MIST embeddings .npz.")
    parser.add_argument(
        "--features",
        type=Path,
        default=None,
        help="Precomputed frozen-vision features .npz. Omit for v2: a trainable backbone makes them stale.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()

    from mdalign.align.checkpoint import load as load_checkpoint
    from mdalign.align.setup import prepare
    from mdalign.config.load import load_profile, resolve_device
    from mdalign.eval.metrics import centroids_for, score_split

    profile = load_profile(args.profile)
    device = resolve_device(profile)

    print(f"{'checkpoint':<52} {'epoch':>5} {'test cc':>9} {'R@1':>8} {'R@5':>8}")
    print("-" * 86)
    for path in args.checkpoints:
        state = load_checkpoint(path, device=device)
        # A trainable backbone invalidates its own feature cache, so those checkpoints read pixels
        # regardless of what was passed.
        cached = state.track.vision_tower.trainable == "projection_only" and args.features is not None
        data = prepare(state.track, args.pairs, args.cache, args.features if cached else None)

        centroids = centroids_for(state.model, data.train, state.track, profile, device, cached=cached)
        scores = score_split(
            state.model, state.objective, data.test, state.track, profile, device, centroids, cached=cached
        )
        label = f"{path.parent.name}/{path.name}"
        print(
            f"{label:<52} {state.epoch:>5} {scores.centered_cosine:>+9.4f} "
            f"{scores.recall_at_1:>8.4f} {scores.recall_at_5:>8.4f}"
        )

    print("\nRetrieval here is IN-DISTRIBUTION with RANDOM distractors, as in 31_compare.")
    print("Invariant 5 requires hard galleries for a headline number; that is scripts/51 and 52.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
