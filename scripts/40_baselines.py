"""Harness baselines: check the pipeline before any headline number is believed.

Runs the arm-neutral gates from `mdalign.eval.baselines` and `mdalign.eval.controls`, which take no
track and no checkpoint: they measure the shared harness, not either arm.

    uv run python scripts/40_baselines.py \\
        --profile configs/profiles/mac_mps.yaml \\
        --pairs data/processed/pairs_20k/pairs.csv \\
        --embeddings data/processed/pairs_20k/mist_embeddings.npz

The oracle-retrieval gate feeds a perfect predictor (each depiction's own MIST target) through the
retrieval harness. A sound harness scores R@1 = 1.0; anything less is a plumbing defect, and this
script exits non-zero so a broken harness cannot pass silently. Without these, an early run measured
in-distribution retrieval at 33x chance and could not tell a hard problem from a broken harness.
"""

import argparse
import sys
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="40_baselines",
        description="Run the harness baselines on a pair set.",
    )
    parser.add_argument("--profile", type=Path, required=True, help="Hardware profile YAML, for the device.")
    parser.add_argument("--pairs", type=Path, required=True, help="Pair manifest CSV.")
    parser.add_argument("--embeddings", type=Path, required=True, help="Precomputed frozen-MIST embeddings .npz.")
    parser.add_argument(
        "--features",
        type=Path,
        default=None,
        help="Precomputed frozen-vision features .npz. Enables the trivial-classifier control.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()

    from mdalign.config.load import load_profile, resolve_device
    from mdalign.data.pairs import molecules_of, read_manifest, split_by_scaffold
    from mdalign.eval.baselines import mist_similarity_agreement, oracle_retrieval
    from mdalign.eval.controls import (
        image_statistics_floor,
        random_embedding_control,
        trivial_classifier_control,
    )
    from mdalign.towers.features import read as read_features
    from mdalign.towers.precompute import read as read_embeddings

    profile = load_profile(args.profile)
    device = resolve_device(profile)
    rows = read_manifest(args.pairs)
    targets = read_embeddings(args.embeddings)
    train_rows, _, test_rows = split_by_scaffold(rows)

    print(f"Profile:   {profile.name} on {device}")
    print(f"Manifest:  {len(rows):,} depictions of {len(molecules_of(rows)):,} molecules")
    print(f"Targets:   {len(targets):,} molecules, {targets.embed_dim}-d\n")

    oracle = oracle_retrieval(train_rows, test_rows, targets, device)

    print("=" * 58)
    print("Oracle retrieval (perfect predictor through the harness)")
    print(f"  test split   {oracle.depictions:,} depictions of {oracle.molecules:,} molecules")
    print(f"  chance R@1   {oracle.chance_recall_at_1:.4f}")
    print(f"  R@1          {oracle.recall_at_1:.4f}")
    print(f"  R@5          {oracle.recall_at_5:.4f}")

    if not oracle.is_sound:
        print(
            f"\nFAILED: a perfect predictor scored R@1 {oracle.recall_at_1:.4f}, not 1.0. "
            "The retrieval harness is broken; do not trust any retrieval number until it is fixed."
        )
        return 1

    print("\nHarness sound: a perfect predictor retrieves R@1 = 1.0, so a low arm R@1 is a hard problem, not a bug.")

    agreement = mist_similarity_agreement(targets)

    print("\n" + "=" * 58)
    print("MIST as a similarity metric (does MIST cosine track Tanimoto)")
    print(f"  scanned              {agreement.queries_scanned:,} molecules")
    print(f"  with hard neighbor   {agreement.queries_with_hard_neighbor:,} ({agreement.hard_neighbor_coverage:.2%})")
    print(f"  Tanimoto-cosine r    {agreement.tanimoto_cosine_pearson:+.4f}  (full sample)")
    print(f"  random-pair cosine   {agreement.random_pair_cosine:+.4f}")
    print(
        f"  nearest-nbr cosine   {agreement.neighbor_pair_cosine:+.4f}  "
        f"(mean Tanimoto {agreement.neighbor_pair_tanimoto:.3f}, n={agreement.queries_scanned:,})"
    )
    print(f"  nearest-nbr separatn {agreement.neighbor_separation:+.4f}  (robust)")
    print(
        f"  hard-pair cosine     {agreement.hard_pair_cosine:+.4f}  "
        f"(>=90% Tanimoto, n={agreement.queries_with_hard_neighbor}, thin)"
    )

    random_control = random_embedding_control(train_rows, test_rows, targets, device)
    floor = image_statistics_floor(train_rows, test_rows, targets)

    print("\n" + "=" * 58)
    print("Control floors (centered cosine, chance 0)")
    print(f"  random embedding     {random_control.centered_cosine:+.4f}  (must be near 0; else the metric leaks)")
    print(f"  random R@1           {random_control.recall_at_1:.4f}  (chance {random_control.chance_recall_at_1:.4f})")
    print(f"  image statistics     {floor.centered_cosine:+.4f}  (ink, bbox, intensity; any headline must beat this)")

    if args.features is not None:
        features = read_features(args.features)
        classifier = trivial_classifier_control(rows, features, args.pairs.parent)
        print("\n" + "=" * 58)
        print("Trivial classifier (1-NN over a handful of molecules, frozen vision features)")
        print(f"  handful              {classifier.molecules} molecules, {classifier.draws} draws averaged")
        print(
            f"  1-NN accuracy        {classifier.accuracy:.4f}  "
            f"(chance {classifier.chance:.4f}, {classifier.times_chance:.1f}x)"
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
