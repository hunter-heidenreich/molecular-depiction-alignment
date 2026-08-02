"""Train a projection head to align depictions to frozen MIST embeddings.

The development loop: on ~1k molecules, loss decreases, a checkpoint round-trips, and evaluation
runs to completion.

    uv run python scripts/30_train.py \\
        --track configs/tracks/arm_b_predictive.yaml \\
        --profile configs/profiles/mac_mps.yaml \\
        --pairs data/processed/pairs_1k/pairs.csv \\
        --cache data/processed/pairs_1k/mist_embeddings.npz \\
        --out-dir runs/arm_b

The checkpoint round-trip is verified here rather than left to a test, because it has to hold for
the model this run produced, not a fixture.
"""

import argparse
import sys
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="30_train",
        description="Train one arm on a pair set.",
    )
    parser.add_argument("--track", type=Path, required=True, help="Track config YAML.")
    parser.add_argument("--profile", type=Path, required=True, help="Hardware profile YAML.")
    parser.add_argument("--pairs", type=Path, required=True, help="Pair manifest CSV.")
    parser.add_argument("--cache", type=Path, required=True, help="Precomputed MIST embeddings .npz.")
    parser.add_argument(
        "--features",
        type=Path,
        default=None,
        help="Precomputed vision features .npz from 21_precompute_vision. Much faster; the backbone is frozen.",
    )
    parser.add_argument("--out-dir", type=Path, required=True, help="Where checkpoints and logs are written.")
    parser.add_argument("--epochs", type=int, default=None, help="Override the track's epoch count.")
    parser.add_argument("--limit", type=int, default=None, help="Train on only the first N molecules. Reported loudly.")
    return parser


def main() -> int:
    args = build_parser().parse_args()

    import torch

    from mdalign.align.checkpoint import load
    from mdalign.align.setup import prepare
    from mdalign.align.train import train
    from mdalign.config.load import load_profile, load_track, resolve_device

    track = load_track(args.track)
    profile = load_profile(args.profile)
    if args.epochs is not None:
        track = track.model_copy(update={"optim": track.optim.model_copy(update={"epochs": args.epochs})})

    print(f"Track:     {track.name} ({track.objective})")
    print(f"Profile:   {profile.name} on {profile.device}")
    print(f"Batch:     {track.optim.batch_size} (from the track; it sets Arm A's negative count)")

    # Applied to molecules, not rows: a capped run is fewer molecules with all their depictions, not
    # a partial view of each. Announced whenever it fires, since a silent cap once truncated a 20K
    # run to 1k while reporting success, every number describing a dataset twenty times smaller than
    # the one on the command line.
    cap = args.limit if args.limit is not None else profile.max_molecules
    data = prepare(track, args.pairs, args.cache, args.features, limit=cap)
    train_set, valid_set = data.train, data.valid
    cached = data.cached

    print(f"Pairs:     {len(data.rows):,} depictions of {data.molecules:,} molecules")
    print(
        f"Split:     train {data.split_sizes[0]:,}  valid {data.split_sizes[1]:,}  "
        f"test {data.split_sizes[2]:,} (by scaffold; test is scored by 31_compare, not here)"
    )
    print(f"Features:  {'cached from ' + str(args.features) if cached else 'live backbone'}")
    if cap is not None:
        source = "--limit" if args.limit is not None else f"profile {profile.name!r} max_molecules"
        print(f"LIMIT:     {source} caps this run at {cap:,} molecules")

    print(f"\nTraining {track.optim.epochs} epochs\n")
    result = train(
        track,
        profile,
        train_set,
        valid_set,
        args.out_dir,
        cached=cached,
        on_epoch=lambda e: print(
            f"  epoch {e.epoch + 1:>3}  train {e.train_loss:.5f}  valid {e.valid_loss:.5f}  "
            f"cosine {e.valid_cosine:+.4f}  centered {e.valid_centered_cosine:+.4f}"
        ),
    )

    # Round-trip: the reloaded model must be the same function of pixels as the model that just
    # trained. Compared against the in-memory model, not against a second reload, which would agree
    # even if saving dropped something.
    device = resolve_device(profile)
    probe = torch.stack([train_set[index][0] for index in range(min(4, len(train_set)))]).to(device)
    with torch.no_grad():
        run = (lambda m: m.from_features(probe)) if cached else (lambda m: m(probe))
        trained_output = run(result.model)
        reloaded_output = run(load(result.checkpoint, device=device).model)
    round_trips = torch.equal(trained_output, reloaded_output)

    first, last, best = result.epochs[0], result.epochs[-1], result.best
    verdict = "decreased" if result.loss_decreased else "DID NOT DECREASE"
    print(f"\n{'=' * 58}")
    print(f"loss       {first.train_loss:.5f} -> {last.train_loss:.5f} ({verdict})")
    print(f"cosine     {first.valid_cosine:+.4f} -> {last.valid_cosine:+.4f} raw (chance is ~0.52, centroid ~0.72)")
    print(
        f"centered   {first.valid_centered_cosine:+.4f} -> {last.valid_centered_cosine:+.4f} "
        f"on held-out scaffolds (chance is 0)"
    )
    print(
        f"best       {best.valid_centered_cosine:+.4f} centered at epoch {best.epoch + 1} "
        f"({best.valid_centered_cosine - last.valid_centered_cosine:+.4f} vs final)"
    )
    print(f"checkpoint {result.checkpoint} ({'round-trips' if round_trips else 'DOES NOT ROUND-TRIP'}), last epoch")
    print(f"           {result.best_checkpoint}, best epoch -- load THIS for evaluation")
    print(f"tensorboard uv run tensorboard --logdir {args.out_dir / 'tensorboard'}")

    return 0 if result.loss_decreased and round_trips else 1


if __name__ == "__main__":
    sys.exit(main())
