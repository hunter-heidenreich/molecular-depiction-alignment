"""Train both arms and report them side by side.

    uv run python scripts/31_compare.py \\
        --tracks configs/tracks/arm_a_siglip.yaml configs/tracks/arm_b_predictive.yaml \\
        --profile configs/profiles/mac_mps.yaml \\
        --pairs data/processed/pairs_20k/pairs.csv \\
        --cache data/processed/pairs_20k/mist_embeddings.npz \\
        --features data/processed/pairs_20k/dinov2_224.npz \\
        --out-dir runs/compare

Both arms are handed the **same** `PreparedData`, so they cannot split, shuffle, or join to targets
differently. `assert_runs_comparable` checks the rest before anything is printed, and a failure
there is an error: a comparison that prints a caveat is a comparison someone will quote without the
caveat.

Idempotent: an arm whose `best.pt` already exists under `--out-dir` is reused, so adding a second
arm does not redo the first.
"""

import argparse
import sys
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="31_compare",
        description="Train both arms on one pair set and compare them.",
    )
    parser.add_argument("--tracks", type=Path, nargs="+", required=True, help="Track config YAMLs, one per arm.")
    parser.add_argument("--profile", type=Path, required=True, help="Hardware profile YAML.")
    parser.add_argument("--pairs", type=Path, required=True, help="Pair manifest CSV.")
    parser.add_argument("--cache", type=Path, required=True, help="Precomputed MIST embeddings .npz.")
    parser.add_argument(
        "--features",
        type=Path,
        default=None,
        help="Precomputed vision features .npz. Much faster, and equivalent while the backbone is frozen.",
    )
    parser.add_argument("--out-dir", type=Path, required=True, help="Root for each arm's checkpoints and logs.")
    parser.add_argument("--limit", type=int, default=None, help="Train on only the first N molecules.")
    parser.add_argument("--retrain", action="store_true", help="Retrain even if a matching checkpoint exists.")
    return parser


def main() -> int:
    args = build_parser().parse_args()

    from mdalign.align.setup import prepare
    from mdalign.config.load import assert_comparable, load_profile, load_track
    from mdalign.eval.compare import assert_runs_comparable, format_comparison, run_arm

    tracks = [load_track(path) for path in args.tracks]
    profile = load_profile(args.profile)

    if len(tracks) < 2:
        print("Need at least two tracks to compare.", file=sys.stderr)
        return 2

    # Configs are checked before any training, so a mismatched pair costs a second rather than two
    # full runs; the run-level check needs finished runs and comes after.
    for other in tracks[1:]:
        assert_comparable(tracks[0], other)

    cap = args.limit if args.limit is not None else profile.max_molecules
    data = prepare(tracks[0], args.pairs, args.cache, args.features, limit=cap)

    print(f"Profile:   {profile.name} on {profile.device}")
    print(f"Pairs:     {len(data.rows):,} depictions of {data.molecules:,} molecules from {args.pairs}")
    print(f"Split:     train {data.split_sizes[0]:,}  valid {data.split_sizes[1]:,}  test {data.split_sizes[2]:,}")
    print(f"Features:  {'cached ' + str(args.features) if data.cached else 'live backbone'}")
    if cap is not None:
        print(f"LIMIT:     capped at {cap:,} molecules")
    print()

    results = []
    for track in tracks:
        print(f"--- {track.name} ({track.objective}), {track.optim.epochs} epochs at batch {track.optim.batch_size}")
        result = run_arm(
            track,
            profile,
            data,
            args.out_dir / track.name,
            retrain=args.retrain,
            on_epoch=lambda e: (
                print(f"  epoch {e.epoch + 1:>4}  train {e.train_loss:.5f}  centered {e.valid_centered_cosine:+.4f}")
                if (e.epoch + 1) % 20 == 0
                else None
            ),
        )
        results.append(result)
        print(f"  scored from {result.run.checkpoint} (epoch {result.run.best_epoch})\n")

    # The guard that makes the table meaningful.
    for other in results[1:]:
        assert_runs_comparable(results[0].run, other.run)

    print(format_comparison(results))
    return 0


if __name__ == "__main__":
    sys.exit(main())
