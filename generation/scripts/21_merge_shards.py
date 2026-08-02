"""Merge sharded pair manifests into the single `pairs.csv` the trainer reads.

    cd generation && uv run python scripts/21_merge_shards.py --out-dir ../data/processed/pairs_1m

Shards render into one image directory and write `pairs.shard{I}.csv` each. This concatenates them
while **verifying the shards were disjoint**: a repeated image path would mean two processes
rendered the same depiction, silently duplicating rows and inflating whichever split they land in. A
stride-based shard cannot produce that, so a duplicate here means the shard arguments were wrong.

Idempotent: an existing `pairs.csv` is left alone unless --force is given.
"""

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

MANIFEST_COLUMNS = [
    "image",
    "inchikey",
    "canonical_smiles",
    "kekulized_smiles",
    "cxsmiles",
    "stereo_preserved",
    "depiction_index",
]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="21_merge_shards",
        description="Concatenate sharded pair manifests, checking the shards were disjoint.",
    )
    parser.add_argument("--out-dir", type=Path, required=True, help="Pair set directory holding pairs.shard*.csv.")
    parser.add_argument("--force", action="store_true", help="Overwrite an existing pairs.csv.")
    return parser


def main() -> int:
    args = build_parser().parse_args()

    shards = sorted(args.out_dir.glob("pairs.shard*.csv"))
    if not shards:
        print(f"No pairs.shard*.csv under {args.out_dir}")
        return 1

    merged = args.out_dir / "pairs.csv"
    if merged.exists() and not args.force:
        print(f"{merged} already exists. Pass --force to overwrite.")
        return 0

    rows: list[dict[str, str]] = []
    for shard in shards:
        with shard.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            missing = set(MANIFEST_COLUMNS) - set(reader.fieldnames or ())
            if missing:
                print(f"{shard} is missing columns: {', '.join(sorted(missing))}")
                return 1
            shard_rows = list(reader)
        print(f"  {shard.name}: {len(shard_rows):,} depictions")
        rows.extend(shard_rows)

    repeated = [image for image, count in Counter(row["image"] for row in rows).items() if count > 1]
    if repeated:
        print(f"\n{len(repeated):,} image paths appear in more than one shard, first: {repeated[0]}")
        print("The shards were not disjoint. Check the --shard/--shards arguments used to render.")
        return 1

    with merged.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    molecules = len({row["inchikey"] for row in rows})
    preserved = sum(int(row["stereo_preserved"]) for row in rows)
    print(f"\n{'=' * 58}")
    print(f"merged     {len(shards)} shards into {merged}")
    print(f"           {len(rows):,} depictions of {molecules:,} molecules, no duplicates")
    print(f"stereo     {preserved:,}/{len(rows):,} round-trip to the input InChIKey")
    return 0


if __name__ == "__main__":
    sys.exit(main())
