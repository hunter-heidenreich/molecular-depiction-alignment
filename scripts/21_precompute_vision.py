"""Precompute frozen DINOv2 features for a pair set.

The backbone never updates while `vision_tower.trainable` is `projection_only`, so its output for a
given image is constant, and recomputing it every epoch spends a ViT forward pass on a number that
cannot have changed.

    uv run python scripts/21_precompute_vision.py \\
        --track configs/tracks/arm_b_predictive.yaml \\
        --profile configs/profiles/mac_mps.yaml \\
        --pairs data/processed/pairs_20k/pairs.csv \\
        --out data/processed/pairs_20k/dinov2_224.npz

On the 20K set this turns a 332s epoch into milliseconds: the difference between iterating on the
comparison and running it overnight.

**This is a track-specific artifact**, unlike the MIST cache. Features depend on the backbone and
the resolution, so a track that changes either needs its own file. The cache records both and
refuses a track it does not match, since wrong-resolution features would train perfectly well and
just score worse.
"""

import argparse
import sys
import time
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="21_precompute_vision",
        description="Encode a pair set's depictions with the frozen vision backbone.",
    )
    parser.add_argument("--track", type=Path, required=True, help="Track config YAML.")
    parser.add_argument("--profile", type=Path, required=True, help="Hardware profile YAML.")
    parser.add_argument("--pairs", type=Path, required=True, help="Pair manifest CSV.")
    parser.add_argument("--cache", type=Path, default=None, help="MIST cache. Defaults to the pair set's own.")
    parser.add_argument("--out", type=Path, required=True, help="Destination .npz.")
    parser.add_argument("--force", action="store_true", help="Re-encode even if a matching cache exists.")
    return parser


def main() -> int:
    args = build_parser().parse_args()

    from mdalign.config.load import load_profile, load_track, resolve_device
    from mdalign.data.pairs import read_manifest
    from mdalign.towers import features as feat
    from mdalign.towers.precompute import read as read_targets

    track = load_track(args.track)
    profile = load_profile(args.profile)
    rows = read_manifest(args.pairs)
    root = args.pairs.parent

    targets_path = args.cache or root / "mist_embeddings.npz"
    targets = read_targets(targets_path)

    print(f"Track:     {track.name}, {track.vision_tower.model_id} at {track.vision_tower.image_size}px")
    print(f"Profile:   {profile.name} on {profile.device}")
    print(f"Manifest:  {len(rows):,} depictions")

    if args.out.exists() and not args.force:
        existing = feat.read(args.out)
        keys = {feat.image_key(row, root) for row in rows}
        try:
            existing.check_matches(track)
        except ValueError as exc:
            print(f"\nExisting cache is for a different track, re-encoding.\n  {exc}")
        else:
            if not keys - set(existing.index):
                print(f"\nCache at {args.out} already covers all {len(rows):,} depictions. Use --force to re-encode.")
                return 0
            print(f"Cache exists but is missing {len(keys - set(existing.index)):,} depictions; re-encoding.")

    device = resolve_device(profile)
    started = time.perf_counter()
    cache = feat.build(
        track.vision_tower,
        rows,
        root,
        targets,
        device=device,
        batch_size=profile.batch_size,
        num_workers=profile.num_workers,
        on_progress=lambda done, total: (
            print(f"  {done:,}/{total:,}") if done % (profile.batch_size * 50) == 0 or done == total else None
        ),
    )
    elapsed = time.perf_counter() - started

    feat.write(cache, args.out)

    # Read back and re-check provenance rather than trusting the write. This is the artifact every
    # downstream run trains on.
    reloaded = feat.read(args.out)
    try:
        reloaded.check_matches(track)
    except ValueError as exc:
        # Reported the same way as the length check below. Left bare, a provenance mismatch would
        # exit on a traceback while its sibling prints and returns 1, so one class of corrupt
        # artifact would surface two different ways.
        print(f"FAILED: {exc}")
        return 1
    if len(reloaded) != len(cache):
        print(f"FAILED: wrote {len(cache)} rows, read back {len(reloaded)}")
        return 1

    print(f"\n{'=' * 58}")
    print(f"encoded    {len(cache):,} depictions in {elapsed:.1f}s ({len(cache) / elapsed:.0f}/s)")
    print(f"shape      {tuple(cache.features.shape)}")
    print(f"cache      {args.out} ({args.out.stat().st_size / 1e6:.1f} MB)")
    print(f"built for  {cache.model_id} at {cache.image_size}px, trainable={cache.trainable}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
