"""Extract WildMol-10k real depictions into a pair manifest for the OOD slice.

WildMol-10k is real literature depictions with SMILES, the out-of-distribution counterpart to the
synthetic RanDepict training images. This decodes the embedded PNGs to disk and writes a manifest in
the training pipeline's own shape, so the MIST and DINOv2 precompute scripts run over it unchanged.

    uv run python scripts/50_extract_wildmol.py \\
        --parquet data/external/wildmol-10k.parquet \\
        --out-dir data/processed/wildmol

**Evaluation only.** MolParser data is non-commercial and must never reach a training set or be
redistributed (invariant 2, PROVENANCE.md). The extracted images live under gitignored `data/` and
never leave it.

Rows with wildcard atoms yield no InChIKey and are counted, not hidden. Identity is keyed on the
cleaned input SMILES, never re-derived, as the training pipeline keys on its input (invariant 1).
"""

import argparse
import csv
import sys
from pathlib import Path

MANIFEST_COLUMNS = ["image", "inchikey", "canonical_smiles", "stereo_preserved", "depiction_index"]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="50_extract_wildmol", description="Extract WildMol-10k depictions and manifest."
    )
    parser.add_argument("--parquet", type=Path, required=True, help="WildMol-10k parquet.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Where images/ and pairs.csv are written.")
    return parser


def main() -> int:
    args = build_parser().parse_args()

    import pyarrow.parquet as pq

    from mdalign.data.evalsets import core_smiles
    from mdalign_chem import canonical_smiles, try_inchikey

    table = pq.read_table(args.parquet, columns=["image", "SMILES"])
    images = table.column("image").to_pylist()
    captions = table.column("SMILES").to_pylist()

    image_dir = args.out_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, object]] = []
    next_index: dict[str, int] = {}
    unkeyable = 0
    unparseable = 0

    for image, caption in zip(images, captions, strict=True):
        cleaned = core_smiles(caption)
        key = try_inchikey(cleaned)
        if key is None:
            unkeyable += 1
            continue
        try:
            canonical = canonical_smiles(cleaned)
        except ValueError:
            unparseable += 1
            continue

        index = next_index.get(key, 0)
        next_index[key] = index + 1
        name = f"{key}_{index}.png"
        path = image_dir / name
        if not path.exists():
            path.write_bytes(image["bytes"])
        # Real depictions, so stereo round-trip is not verified as it is for RanDepict output; the
        # column exists for manifest compatibility and retrieval never reads it.
        rows.append(
            {
                "image": f"images/{name}",
                "inchikey": key,
                "canonical_smiles": canonical,
                "stereo_preserved": "1",
                "depiction_index": index,
            }
        )

    manifest = args.out_dir / "pairs.csv"
    with manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Source:     {len(captions):,} rows from {args.parquet}")
    print(f"Keyable:    {len(rows):,} depictions of {len(next_index):,} molecules")
    print(f"Skipped:    {unkeyable:,} unkeyable (wildcards), {unparseable:,} unparseable")
    print(f"Manifest:   {manifest}")
    print(f"Images:     {image_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
