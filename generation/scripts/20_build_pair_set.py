"""Build the depiction/molecule pair set.

Reads a molecule CSV from the sampling step, renders depictions with RanDepict, and writes one row
per depiction keyed by the molecule's canonical SMILES and InChIKey.

    cd generation && uv run python scripts/20_build_pair_set.py \\
        --molecules ../data/processed/train_molecules_1k.csv \\
        --out-dir ../data/processed/pairs_1k \\
        --per-molecule 2

Three findings from the throughput benchmark are enforced here rather than rediscovered:

1. **RanDepict is fed Kekulized SMILES.** Aromatic input fails most depictions outright. This is the
   same encoding MIST wants.
2. **Identity comes from the input molecule, never from the returned cxSMILES.** RanDepict drops
   stereochemistry in roughly 80% of depictions of a stereocentre molecule, so a key re-derived from
   its output would silently flatten stereoisomers.
3. **The cxSMILES is coerced with `str()`.** It arrives as a jpype `java.lang.String` that RDKit
   rejects with an opaque error.

Coordinates are stored even though v1 ignores them: nearly free now, expensive to regenerate later,
and the whole basis of a possible coordinate-grounding follow-on.

Idempotent and resumable: depictions already on disk are skipped, and manifest rows are written as
they are produced rather than at the end, so an interrupted run resumes with nothing stranded behind
it.

**Sharded.** One process renders roughly 173,000 depictions per hour, so a 1M molecule set at 2
depictions each is about 11 hours single-process. `--shards N --shard I` takes the `I`th of `N`
disjoint strides through the molecule list, so N processes can render into one `--out-dir`
concurrently. Images cannot collide, being named by InChIKey over disjoint strides; each shard
writes its own `pairs.shard{I}.csv`, merged afterwards by `21_merge_shards.py`.

The RanDepict seed is offset by the shard index, or every shard would draw the same sequence of
style choices. **A sharded run is therefore not byte-identical to an unsharded one at the same
seed**, so the shard count is part of what reproduces a pair set, and `data/MANIFEST.yaml` records
it.
"""

import argparse
import csv
import sys
import time
from pathlib import Path

from rdkit import RDLogger

from mdalign_chem.smiles import kekulized_smiles, try_inchikey

RDLogger.DisableLog("rdApp.*")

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
        prog="20_build_pair_set",
        description="Render depictions for a molecule set and write the pair manifest.",
    )
    parser.add_argument("--molecules", type=Path, required=True, help="Molecule CSV from the sampling step.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Where images and the manifest are written.")
    parser.add_argument("--per-molecule", type=int, default=2, help="Depictions per molecule. Default 2.")
    parser.add_argument("--seed", type=int, default=0, help="RanDepict seed. Offset by --shard; see the docstring.")
    parser.add_argument("--limit", type=int, default=None, help="Only process the first N molecules.")
    parser.add_argument("--shards", type=int, default=1, help="Split the molecule set into this many disjoint parts.")
    parser.add_argument("--shard", type=int, default=0, help="Which part this process renders, 0-based.")
    return parser


def check_jvm() -> str | None:
    """Return an error message if RanDepict's JVM will not be found.

    RanDepict reaches CDK through jpype, and without a discoverable JVM the failure is a
    CalledProcessError raised several frames inside jpype's finder, naming neither the cause nor the
    fix. On macOS a Homebrew JDK is not registered with `/usr/libexec/java_home`, so JAVA_HOME has
    to be exported in the current shell and often is not.
    """
    import jpype

    try:
        jpype.getDefaultJVMPath()
    except Exception:  # noqa: BLE001 - any finder failure means the same thing
        return (
            "No JVM found. RanDepict reaches CDK through jpype and cannot run without one.\n"
            "  brew install openjdk@17\n"
            "  export JAVA_HOME=/opt/homebrew/opt/openjdk@17\n"
            "JAVA_HOME must be set in the shell running this script; a Homebrew JDK is not\n"
            "registered with /usr/libexec/java_home, so jpype cannot discover it otherwise."
        )
    return None


def main() -> int:
    args = build_parser().parse_args()

    problem = check_jvm()
    if problem:
        print(problem)
        return 1

    if not 0 <= args.shard < args.shards:
        print(f"--shard {args.shard} is out of range for --shards {args.shards}")
        return 2

    with args.molecules.open(newline="", encoding="utf-8") as handle:
        molecules = list(csv.DictReader(handle))
    if args.limit:
        molecules = molecules[: args.limit]

    total = len(molecules)
    if args.shards > 1:
        # A stride, not a contiguous block, so every shard sees the same mix of whatever ordering
        # the molecule file happens to carry.
        molecules = molecules[args.shard :: args.shards]
        print(f"Shard:     {args.shard} of {args.shards}, {len(molecules):,} of {total:,} molecules")
    print(f"Molecules: {len(molecules):,} from {args.molecules}")

    image_dir = args.out_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.out_dir / ("pairs.csv" if args.shards == 1 else f"pairs.shard{args.shard}.csv")

    from PIL import Image
    from RanDepict import RandomDepictor

    # Offset per shard, or every shard draws the same style sequence. This is why a sharded run is
    # not byte-identical to an unsharded one at the same seed.
    seed = args.seed + args.shard
    depictor = RandomDepictor(seed=seed)

    written = 0
    failures: list[str] = []
    stereo_lost = 0
    skipped = 0
    started = time.perf_counter()

    # Each row is written AND flushed as it is produced. Images land on disk one at a time and the
    # resume path skips any image that already exists, so any row still sitting in a buffer when a
    # run is killed describes a depiction that is skipped on the next run and therefore never
    # recorded. Buffering the rows at all reopens that window, just narrower: flushing per 100
    # molecules would strand up to a buffer's worth. A flush costs nothing against a render, which
    # is four orders of magnitude slower. Append rather than overwrite, so a resumed run keeps
    # earlier rows.
    exists = manifest_path.exists()
    with manifest_path.open("a" if exists else "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_COLUMNS)
        if not exists:
            writer.writeheader()

        for position, molecule in enumerate(molecules):
            canonical = molecule["canonical_smiles"]
            key = molecule["inchikey"]

            # Kekulized once per molecule, not once per depiction: it is the same string every time
            # and RanDepict's randomness is in the rendering.
            try:
                kekulized = kekulized_smiles(canonical)
            except ValueError as exc:
                failures.append(f"{key}: {exc}")
                continue

            for index in range(args.per_molecule):
                image_name = f"{key}_{index}.png"
                image_path = image_dir / image_name
                if image_path.exists():
                    skipped += 1
                    continue

                try:
                    image, cxsmiles = depictor.random_depiction_with_coordinates(kekulized)
                except Exception as exc:  # noqa: BLE001 - a failed depiction is data, not a crash
                    failures.append(f"{key}: {type(exc).__name__}: {exc}")
                    continue

                # RanDepict returns None for the image on some molecules *without* raising. Found on
                # the first real 1k run; the hand-picked panel was too small and too clean to hit
                # it. Unchecked, it reaches Image.fromarray as an opaque AttributeError several
                # frames later, and a manifest row is written for an image that does not exist.
                if image is None:
                    failures.append(f"{key}: RanDepict returned no image")
                    continue

                # jpype java.lang.String -> str, or RDKit rejects it downstream.
                cxsmiles = str(cxsmiles)
                Image.fromarray(image).save(image_path)

                # Recorded, never used as the key. A depiction that lost its wedge bonds is still a
                # depiction of the input molecule; it just does not show all of it. Storing the flag
                # makes that measurable downstream.
                depicted_key = try_inchikey(cxsmiles.split(" |")[0])
                preserved = depicted_key == key
                if not preserved:
                    stereo_lost += 1

                writer.writerow(
                    {
                        "image": f"images/{image_name}",
                        "inchikey": key,
                        "canonical_smiles": canonical,
                        "kekulized_smiles": kekulized,
                        "cxsmiles": cxsmiles,
                        "stereo_preserved": int(preserved),
                        "depiction_index": index,
                    }
                )
                written += 1
                handle.flush()

            if (position + 1) % 100 == 0:
                rate = (position + 1) / (time.perf_counter() - started)
                print(f"  {position + 1:,}/{len(molecules):,} molecules ({rate:.1f}/s)")

        handle.flush()

    elapsed = time.perf_counter() - started
    print(f"\n{'=' * 58}")
    print(f"wrote      {written:,} depictions in {elapsed:.1f}s")
    if skipped:
        print(f"skipped    {skipped:,} already on disk")
    if failures:
        print(f"failed     {len(failures):,}")
        for failure in failures[:5]:
            print(f"  {failure}")
    if written:
        print(f"stereo     {written - stereo_lost:,}/{written:,} depictions round-trip to the input InChIKey")
        print("           (the remainder lost wedge bonds; identity is keyed on the input)")
    print(f"\nmanifest   {manifest_path}")
    print(f"images     {image_dir}")

    return 1 if not written and not skipped else 0


if __name__ == "__main__":
    sys.exit(main())
