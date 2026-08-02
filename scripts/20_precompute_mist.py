"""Precompute frozen MIST embeddings for a pair set.

MIST never runs in the training loop. This encodes every unique molecule in a pair manifest once and
writes the vectors to a `.npz`.

    uv run python scripts/20_precompute_mist.py \\
        --profile configs/profiles/mac_mps.yaml \\
        --pairs data/processed/pairs_1k/pairs.csv \\
        --out data/processed/pairs_1k/mist_embeddings.npz

Idempotent: a cache already covering the manifest is left alone. MIST is frozen, so re-encoding
would spend the download and forward passes for identical vectors.

No `--track`: this artifact is the alignment target both arms share, so it must not depend on which
arm runs (invariant 7). The checkpoint the track names is pinned in `mdalign.towers.text` and
verified against the cache when a run loads it.
"""

import argparse
import sys
import time
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="20_precompute_mist",
        description="Encode a pair set's molecules with frozen MIST and cache the vectors.",
    )
    parser.add_argument("--profile", type=Path, required=True, help="Hardware profile YAML.")
    parser.add_argument("--pairs", type=Path, required=True, help="Pair manifest CSV.")
    parser.add_argument("--out", type=Path, required=True, help="Destination .npz.")
    parser.add_argument("--force", action="store_true", help="Re-encode even if the cache already covers the manifest.")
    return parser


def main() -> int:
    args = build_parser().parse_args()

    from mdalign.config.load import load_profile, resolve_device
    from mdalign.data.pairs import molecules_of, read_manifest
    from mdalign.towers.precompute import build, read, write
    from mdalign.towers.text import MistTextTower

    profile = load_profile(args.profile)
    rows = read_manifest(args.pairs)
    molecules = molecules_of(rows)
    print(f"Profile:   {profile.name} on {profile.device}")
    print(f"Manifest:  {len(rows):,} depictions of {len(molecules):,} molecules")

    if args.out.exists() and not args.force:
        existing = read(args.out)
        if not set(molecules) - set(existing.index):
            print(f"\nCache at {args.out} already covers all {len(molecules):,} molecules. Use --force to re-encode.")
            return 0
        print(f"Cache exists but is missing {len(set(molecules) - set(existing.index)):,} molecules; re-encoding.")

    tower = MistTextTower(device=str(resolve_device(profile)))
    print(f"Tower:     {tower.checkpoint} on {tower.device}, {tower.embed_dim}-d")

    def report_progress(done: int, total: int) -> None:
        if done % (profile.batch_size * 8) == 0 or done == total:
            print(f"  {done:,}/{total:,}")

    started = time.perf_counter()
    cache = build(
        tower,
        molecules.items(),
        batch_size=profile.batch_size,
        on_progress=report_progress,
    )
    elapsed = time.perf_counter() - started

    write(cache, args.out)

    # Read back rather than trust the write. This cache is the alignment target for every downstream
    # run, so a truncated or mis-shaped file would surface as bad training results rather than as a
    # bad file.
    reloaded = read(args.out)
    if len(reloaded) != len(cache) or reloaded.embed_dim != cache.embed_dim:
        print(f"FAILED: wrote {len(cache)}x{cache.embed_dim}, read back {len(reloaded)}x{reloaded.embed_dim}")
        return 1

    norms = cache.embeddings.norm(dim=-1)
    print(f"\n{'=' * 58}")
    print(f"encoded    {len(cache):,} molecules in {elapsed:.1f}s ({len(cache) / elapsed:.1f}/s)")
    print(f"shape      {tuple(cache.embeddings.shape)}")
    print(f"norms      min {norms.min():.3f}  mean {norms.mean():.3f}  max {norms.max():.3f}")
    print(f"cache      {args.out} ({args.out.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
