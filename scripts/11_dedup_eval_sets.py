"""Fetch the evaluation sets and check the training set against them.

Produces the dedup report: zero InChIKey overlap between training molecules and every evaluation
set. Idempotent, reusing already-downloaded sources.

    uv run python scripts/11_dedup_eval_sets.py \\
        --molecules data/processed/train_molecules_1k.csv \\
        --report data/processed/dedup_report.md

WildMol-10k is non-commercial and evaluation-only, downloaded here only to be checked against. It
must never reach a training set or be redistributed (invariant 2, `PROVENANCE.md`).
"""

import argparse
import sys
from pathlib import Path

from mdalign.data.dedup import check, remove_leaked, write_report
from mdalign.data.download import download, sha256_of
from mdalign.data.evalsets import (
    BACE_URL,
    BBBP_URL,
    ESOL_URL,
    LIPO_URL,
    MOLPARSER_REPO,
    TOX21_ENDPOINTS,
    TOX21_URL,
    WILDMOL_FILE,
    load_bace,
    load_bbbp,
    load_esol,
    load_lipophilicity,
    load_tox21,
    load_wildmol,
)
from mdalign.data.pubchem import read_molecules, write_molecules


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="11_dedup_eval_sets",
        description="Download eval sets and report training/eval InChIKey overlap.",
    )
    parser.add_argument("--molecules", type=Path, required=True, help="Training molecules CSV.")
    parser.add_argument("--report", type=Path, required=True, help="Where to write the dedup report.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/external"), help="Where eval sources land.")
    parser.add_argument(
        "--prune",
        type=Path,
        default=None,
        help="If leakage is found, write a cleaned molecule CSV here instead of only failing.",
    )
    return parser


def fetch_wildmol(raw_dir: Path) -> Path:
    dest = raw_dir / "wildmol-10k.parquet"
    if dest.exists():
        return dest

    from huggingface_hub import hf_hub_download

    print(f"  fetching {MOLPARSER_REPO}/{WILDMOL_FILE} (~292 MB)")
    cached = hf_hub_download(repo_id=MOLPARSER_REPO, filename=WILDMOL_FILE, repo_type="dataset")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(Path(cached).read_bytes())
    return dest


def main() -> int:
    args = build_parser().parse_args()

    molecules = read_molecules(args.molecules)
    print(f"Training molecules: {len(molecules):,} from {args.molecules}")

    def show_bytes(seen: int, total: int) -> None:
        if total:
            print(f"\r  {seen / 1e6:.0f} / {total / 1e6:.0f} MB", end="", flush=True)

    print("\nEvaluation sets")
    bbbp_path, _ = download(BBBP_URL, args.raw_dir / "BBBP.csv", on_progress=show_bytes)
    esol_path, _ = download(ESOL_URL, args.raw_dir / "delaney-processed.csv", on_progress=show_bytes)
    bace_path, _ = download(BACE_URL, args.raw_dir / "bace.csv", on_progress=show_bytes)
    lipo_path, _ = download(LIPO_URL, args.raw_dir / "Lipophilicity.csv", on_progress=show_bytes)
    tox21_path, _ = download(TOX21_URL, args.raw_dir / "tox21.csv.gz", on_progress=show_bytes)
    wildmol_path = fetch_wildmol(args.raw_dir)

    # BACE's two label forms share molecules, so the classification form's keys cover both. Tox21's
    # two endpoints label different subsets, so both are checked.
    eval_sets = [
        load_wildmol(wildmol_path),
        load_bbbp(bbbp_path),
        load_esol(esol_path),
        load_bace(bace_path, "class"),
        load_lipophilicity(lipo_path),
        *[load_tox21(tox21_path, endpoint) for endpoint in TOX21_ENDPOINTS],
    ]
    for eval_set in eval_sets:
        print(f"  {eval_set.describe()}")

    print("\nChecksums for data/MANIFEST.yaml")
    for path in (wildmol_path, bbbp_path, esol_path, bace_path, lipo_path, tox21_path):
        print(f"  {path.name:<26} {sha256_of(path)}")

    report = check(molecules, eval_sets)
    write_report(report, args.report)
    print(f"\nReport written to {args.report}")

    print("\nOverlap")
    for overlap in report.overlaps:
        print(f"  {overlap.eval_name:<12} {overlap.count:>4} shared   ({overlap.coverage:.1%} of rows keyable)")

    control = report.control
    if control is not None:
        verdict = "passed" if control.passed else ("FAILED" if control.failed else "inconclusive")
        print(f"\nPositive control: {verdict} ({control.detected}/{control.injected} injected molecules caught)")
        if control.failed:
            print("The check cannot detect known leakage. Any zero above is meaningless.")
            return 1

    if report.is_clean:
        print("\nCLEAN: no training molecule appears in any evaluation set.")
        return 0

    print(f"\nLEAKAGE: {len(report.leaked)} training molecules appear in an evaluation set.")
    if args.prune is None:
        print("Rerun with --prune <path> to write a cleaned set. Do not train until this is zero.")
        return 1

    cleaned = remove_leaked(molecules, report)
    write_molecules(cleaned, args.prune)
    print(f"Wrote {len(cleaned):,} cleaned molecules to {args.prune} (removed {len(molecules) - len(cleaned):,}).")
    print("Rerun this script against the cleaned file to confirm it is clean.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
