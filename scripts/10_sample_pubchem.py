"""Sample training molecules from PubChem.

PubChem is the only molecule source. This downloads the bulk CID-SMILES file if absent, streams it,
filters to drug-like organics, and writes a reproducible sample keyed by canonical SMILES and
InChIKey. Idempotent: an existing download is reused, and an existing output is left alone unless
--force.

    uv run python scripts/10_sample_pubchem.py --count 1000 --out data/processed/train_molecules_1k.csv

The download is ~1.4 GB and a full scan takes several minutes. --limit-scan makes a fast biased
sample for smoke-testing the pipeline, not for a real build.
"""

import argparse
import sys
from pathlib import Path

from mdalign.data.download import download, sha256_of
from mdalign.data.pubchem import (
    CID_SMILES_URL,
    iter_cid_smiles,
    sample,
    write_molecules,
)
from mdalign_chem.filters import DruglikeFilter


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="10_sample_pubchem",
        description="Download, filter, and sample training molecules from PubChem.",
    )
    parser.add_argument("--count", type=int, default=1000, help="Molecules to sample. Default 1000.")
    parser.add_argument("--out", type=Path, required=True, help="Output CSV path.")
    parser.add_argument("--source", type=Path, default=None, help="Existing CID-SMILES.gz, else it is downloaded.")
    parser.add_argument("--seed", type=int, default=0, help="Sampling seed. Same seed plus source reproduces the set.")
    parser.add_argument("--min-heavy-atoms", type=int, default=5)
    parser.add_argument("--max-heavy-atoms", type=int, default=60)
    parser.add_argument("--oversample", type=int, default=4, help="Pool multiplier before the expensive filter.")
    parser.add_argument(
        "--limit-scan",
        type=int,
        default=None,
        help="Stop scanning after N rows. BIASED toward low CIDs; smoke tests only.",
    )
    parser.add_argument("--force", action="store_true", help="Rewrite the output even if it exists.")
    return parser


def main() -> int:
    args = build_parser().parse_args()

    if args.out.exists() and not args.force:
        print(f"{args.out} already exists. Use --force to rewrite.")
        return 0

    def show_bytes(seen: int, total: int) -> None:
        if total:
            print(f"\r  {seen / 1e9:.2f} / {total / 1e9:.2f} GB ({seen / total:.0%})", end="", flush=True)

    def show_rows(scanned: int, pooled: int) -> None:
        print(f"  scanned {scanned:,} rows, pool {pooled:,}")

    if args.source is None:
        print(f"Source: {CID_SMILES_URL}")
        source, checksum = download(CID_SMILES_URL, on_progress=show_bytes)
        print()
    else:
        source = args.source
        checksum = sha256_of(source)
    print(f"  path   {source}")
    print(f"  sha256 {checksum}")

    if args.limit_scan:
        print(f"\n!! --limit-scan {args.limit_scan:,}: sample is biased toward low CIDs. Not a real build.")

    filt = DruglikeFilter(min_heavy_atoms=args.min_heavy_atoms, max_heavy_atoms=args.max_heavy_atoms)
    print(f"\nSampling {args.count:,} molecules (seed {args.seed})")
    result = sample(
        iter_cid_smiles(source),
        count=args.count,
        filt=filt,
        seed=args.seed,
        oversample=args.oversample,
        limit_scan=args.limit_scan,
        on_progress=show_rows,
    )

    print(f"\n{result.summary()}")

    if len(result.molecules) < args.count:
        print(f"\nFAILED: wanted {args.count:,}, got {len(result.molecules):,}. Raise --oversample and rerun.")
        return 1

    write_molecules(result.molecules, args.out)
    print(f"\nWrote {len(result.molecules):,} molecules to {args.out}")
    print(f"  sha256 {sha256_of(args.out)}")
    print("\nRecord the source sha256 and this output in data/MANIFEST.yaml.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
