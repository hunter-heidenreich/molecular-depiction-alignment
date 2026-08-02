"""Sweep batch size across both arms, and check the learning-rate rule holds.

    uv run python scripts/32_sweep_batch.py \\
        --tracks configs/tracks/arm_a_siglip.yaml configs/tracks/arm_b_predictive.yaml \\
        --profile configs/profiles/mac_mps.yaml \\
        --pairs data/processed/pairs_1m/pairs.csv \\
        --cache data/processed/pairs_1m/mist_embeddings.npz \\
        --features data/processed/pairs_1m/dinov2_224.npz \\
        --out-dir runs/sweep_batch \\
        --batch-sizes 256 1024 4096 16384 \\
        --verify-lr-at 4096

Batch size is an experimental condition for Arm A and a near no-op for Arm B, which is why it lives
in the track and is swept rather than guessed. At fixed epochs a larger batch is fewer optimizer
steps, so the learning rate is square-root scaled from `--reference-batch`; `--verify-lr-at` then
sweeps multipliers at one batch, **for both arms**, to check that rule rather than assume it.

Idempotent, through `run_arm`: a point whose checkpoints already exist and whose stored track
matches is scored rather than retrained.
"""

import argparse
import sys
from pathlib import Path

DEFAULT_BATCH_SIZES = (256, 1024, 4096, 16384)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="32_sweep_batch",
        description="Sweep batch size for both arms, with sqrt learning-rate scaling.",
    )
    parser.add_argument("--tracks", type=Path, nargs="+", required=True, help="Track config YAMLs, one per arm.")
    parser.add_argument("--profile", type=Path, required=True, help="Hardware profile YAML.")
    parser.add_argument("--pairs", type=Path, required=True, help="Pair manifest CSV.")
    parser.add_argument("--cache", type=Path, required=True, help="Precomputed MIST embeddings .npz.")
    parser.add_argument("--features", type=Path, default=None, help="Precomputed vision features .npz.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Root for the sweep's run directories.")
    parser.add_argument(
        "--batch-sizes",
        type=int,
        nargs="+",
        default=list(DEFAULT_BATCH_SIZES),
        help=f"Batch sizes to sweep. Default {' '.join(str(size) for size in DEFAULT_BATCH_SIZES)}.",
    )
    parser.add_argument(
        "--reference-batch",
        type=int,
        default=256,
        help="The batch the track's lr belongs to. Rates are sqrt-scaled from here. Default 256.",
    )
    parser.add_argument(
        "--verify-lr-at",
        type=int,
        default=None,
        help="Batch size at which to sweep lr multipliers, checking the sqrt rule. Omit to skip the check.",
    )
    parser.add_argument(
        "--lr-multipliers",
        type=float,
        nargs="+",
        default=None,
        help="Multipliers for --verify-lr-at. Default 0.5 1.0 2.0.",
    )
    parser.add_argument("--limit", type=int, default=None, help="Train on only the first N molecules.")
    parser.add_argument("--retrain", action="store_true", help="Retrain even where a checkpoint exists.")
    return parser


def main() -> int:
    args = build_parser().parse_args()

    from mdalign.align.setup import prepare
    from mdalign.config.load import assert_comparable, load_profile, load_track
    from mdalign.eval.sweep import DEFAULT_LR_MULTIPLIERS, format_sweep, run_point, verification_verdict

    tracks = [load_track(path) for path in args.tracks]
    profile = load_profile(args.profile)

    if len(tracks) < 2:
        print("Need at least two tracks to sweep.", file=sys.stderr)
        return 2
    for other in tracks[1:]:
        assert_comparable(tracks[0], other)

    cap = args.limit if args.limit is not None else profile.max_molecules
    data = prepare(tracks[0], args.pairs, args.cache, args.features, limit=cap)

    print(f"Profile:   {profile.name} on {profile.device}")
    print(f"Pairs:     {len(data.rows):,} depictions of {data.molecules:,} molecules")
    print(f"Split:     train {data.split_sizes[0]:,}  valid {data.split_sizes[1]:,}  test {data.split_sizes[2]:,}")
    print(f"Features:  {'cached' if data.cached else 'live backbone'}")
    print(f"Sweep:     batch {args.batch_sizes}, lr sqrt-scaled from {args.reference_batch}")
    print()

    multipliers = args.lr_multipliers or list(DEFAULT_LR_MULTIPLIERS)
    plan = [(size, 1.0) for size in args.batch_sizes]
    if args.verify_lr_at is not None:
        plan += [(args.verify_lr_at, factor) for factor in multipliers if factor != 1.0]

    points = []
    for batch_size, factor in plan:
        print(f"--- batch {batch_size}, lr x{factor:g}")
        point = run_point(
            tracks,
            profile,
            data,
            args.out_dir,
            batch_size=batch_size,
            reference_batch=args.reference_batch,
            lr_multiplier=factor,
            retrain=args.retrain,
        )
        points.append(point)
        for result in point.results:
            print(f"  {result.name}: test {result.test.centered_cosine:+.4f}  R@1 {result.test.recall_at_1:.4f}")
        print()

    print(format_sweep(points, [track.name for track in tracks]))

    if args.verify_lr_at is not None:
        verification = [point for point in points if point.batch_size == args.verify_lr_at]
        print()
        print(verification_verdict(verification))

    return 0


if __name__ == "__main__":
    sys.exit(main())
