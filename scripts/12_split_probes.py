"""Scaffold-split the MoleculeNet probe sets.

Random splits overstate property-prediction transfer. This writes a Bemis-Murcko scaffold split for
BBBP, ESOL, BACE (both label forms), Lipophilicity, and two Tox21 endpoints as build artifacts, so
evaluation scores against exactly the partition the data engine produced.

    uv run python scripts/12_split_probes.py --out-dir data/processed/splits

Deterministic and seedless: the split is a pure function of the molecules and the fractions. BACE's
two forms share their molecules in the same file order, so the split places them identically and
both probes score the same molecule in the same split. Requires the probe CSVs, which the dedup step
downloads.
"""

import argparse
import sys
from pathlib import Path

from mdalign.data.evalsets import TOX21_ENDPOINTS, load_bace, load_bbbp, load_esol, load_lipophilicity, load_tox21
from mdalign.data.splits import scaffold_split, scaffolds_of, write_split


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="12_split_probes",
        description="Write scaffold splits for the MoleculeNet probe sets.",
    )
    parser.add_argument("--raw-dir", type=Path, default=Path("data/external"), help="Where the probe CSVs live.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Where split CSVs are written.")
    parser.add_argument("--frac-train", type=float, default=0.8)
    parser.add_argument("--frac-valid", type=float, default=0.1)
    return parser


def main() -> int:
    args = build_parser().parse_args()

    sources = [
        (load_bbbp, args.raw_dir / "BBBP.csv"),
        (load_esol, args.raw_dir / "delaney-processed.csv"),
        (lambda path: load_bace(path, "class"), args.raw_dir / "bace.csv"),
        (lambda path: load_bace(path, "reg"), args.raw_dir / "bace.csv"),
        (load_lipophilicity, args.raw_dir / "Lipophilicity.csv"),
        *[
            (lambda path, ep=endpoint: load_tox21(path, ep), args.raw_dir / "tox21.csv.gz")
            for endpoint in TOX21_ENDPOINTS
        ],
    ]
    missing = [path for _, path in sources if not path.exists()]
    if missing:
        print("Missing probe CSVs. Run scripts/11_dedup_eval_sets.py first:")
        for path in missing:
            print(f"  {path}")
        return 1

    failed = False
    for loader, path in sources:
        split = scaffold_split(loader(path), frac_train=args.frac_train, frac_valid=args.frac_valid)
        write_split(split, args.out_dir)

        train, valid, test = (scaffolds_of(part) for part in (split.train, split.valid, split.test))
        leaks = len(train & valid) + len(train & test) + len(valid & test)

        print(split.describe())
        print(f"  scaffolds     train {len(train):,}  valid {len(valid):,}  test {len(test):,}")
        print(
            f"  fractions     {len(split.train) / split.total:.1%} / "
            f"{len(split.valid) / split.total:.1%} / {len(split.test) / split.total:.1%}"
        )
        if leaks:
            print(f"  LEAK: {leaks} scaffolds appear in more than one split. The split is invalid.")
            failed = True
        else:
            print("  no scaffold appears in more than one split")

    if failed:
        return 1
    print(f"\nWrote splits to {args.out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
