"""Benchmark: how fast is RanDepict, and does it preserve molecular identity?

The dataset size for this project is chosen from the number this script prints, not from ambition.
It also spot-checks the invariant-1 contract while it has the depictions in hand: RanDepict may
kekulize or otherwise transform internally, so the cxSMILES it hands back is compared by InChIKey
against the molecule that went in. The data engine enforces that contract properly; this is the
cheapest place to learn whether it will be a problem.

Runs in the nested generation environment, which cannot import `mdalign`:

    cd generation && uv run python scripts/01_bench_depict.py --n 100
"""

import argparse
import statistics
import time
from pathlib import Path

from rdkit import RDLogger

from mdalign_chem.smiles import kekulized_smiles, try_inchikey

# RanDepict is chatty on stderr for molecules it handles fine.
RDLogger.DisableLog("rdApp.*")

# Drug-like molecules spanning roughly 9 to 60 heavy atoms: depiction cost scales with molecule
# size, and a benchmark on ethanol alone would produce a throughput number that does not survive
# contact with a real PubChem sample.
PANEL = [
    "CCO",
    "c1ccccc1",
    "CC(=O)Oc1ccccc1C(=O)O",
    "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
    "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
    "CN1CCC[C@H]1c1cccnc1",
    "Clc1ccccc1C1=NCC(=O)Nc2ccc(Cl)cc12",
    "CC(=O)Nc1ccc(O)cc1",
    "OC(=O)c1ccccc1O",
    "CN(C)CCCN1c2ccccc2Sc2ccc(Cl)cc21",
    "CC12CCC3c4ccc(O)cc4CCC3C1CCC2O",
    "COc1cc2c(cc1OC)C(=O)C(Cc1ccc(OC)c(OC)c1)C2",
    "CC(C)(C)NCC(O)c1ccc(O)c(CO)c1",
    "CN1C(=O)N(C)c2ncn(C)c2C1=O",
    "CCCCNC(=O)c1ccc(N)cc1",
    "CC1(C)SC2C(NC(=O)Cc3ccccc3)C(=O)N2C1C(=O)O",
    "CO[C@@H]1[C@H](O)[C@@H](CO)O[C@H]1n1cnc2c1ncnc2N",
    "CC(C)NCC(O)COc1cccc2ccccc12",
    "CCN(CC)CCNC(=O)c1ccc(N)cc1OC",
    "CC(=O)OC1=CC=CC=C1C(=O)Oc1ccccc1",
]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="01_bench_depict",
        description="Time RanDepict and extrapolate to a dataset size.",
    )
    parser.add_argument("--n", type=int, default=100, help="Depictions to time. Default 100.")
    parser.add_argument("--seed", type=int, default=0, help="RanDepict seed.")
    parser.add_argument("--save-samples", type=int, default=0, help="Write this many sample PNGs.")
    parser.add_argument("--sample-dir", type=Path, default=Path("samples"), help="Where to write samples.")
    parser.add_argument(
        "--aromatic-input",
        action="store_true",
        help="Feed aromatic SMILES instead of Kekulized. Reproduces the measurement showing this is much worse.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()

    from RanDepict import RandomDepictor

    print(f"Timing {args.n} depictions over a {len(PANEL)}-molecule panel, single process\n")

    # The first call starts the JVM and warms the CDK/Indigo/PIKAChU backends. Folding that into the
    # per-depiction mean would badly understate steady-state throughput at n=100, so it is measured
    # and reported separately.
    started = time.perf_counter()
    depictor = RandomDepictor(seed=args.seed)
    _ = depictor.random_depiction_with_coordinates(PANEL[0])
    warmup = time.perf_counter() - started
    print(f"Warmup (JVM start + first depiction): {warmup:.2f} s\n")

    if args.save_samples:
        args.sample_dir.mkdir(parents=True, exist_ok=True)

    durations: list[float] = []
    failures: list[str] = []
    identity_ok = 0
    identity_checked = 0

    for index in range(args.n):
        smiles = PANEL[index % len(PANEL)]
        expected = try_inchikey(smiles)

        # The CDK backend refuses aromatic input outright ("Cannot write Kekule SMILES output due to
        # aromatic bond with unset bond order"), and the depictions that do survive round-trip to
        # the wrong molecule more often. Measured: 6/20 vs 16/20 depicted, 4/6 vs 15/16 identity
        # preserved. Kekulized is the correct input form for the render path, and the form MIST
        # wants for the text path.
        rendered = smiles if args.aromatic_input else kekulized_smiles(smiles)

        start = time.perf_counter()
        try:
            image, cxsmiles = depictor.random_depiction_with_coordinates(rendered)
        except Exception as exc:  # noqa: BLE001 - a failed depiction is data, not a crash
            failures.append(f"{smiles}: {type(exc).__name__}: {exc}")
            continue
        durations.append(time.perf_counter() - start)

        # str() is required, not cosmetic: the CDK backend returns a jpype java.lang.String that
        # RDKit's Boost.Python bindings reject outright. The pair builder must coerce before
        # storing, or the cxSMILES column fills with JVM proxy objects.
        cxsmiles = str(cxsmiles)

        if expected is not None:
            identity_checked += 1
            if try_inchikey(cxsmiles.split(" |")[0]) == expected:
                identity_ok += 1

        if index < args.save_samples:
            from PIL import Image

            Image.fromarray(image).save(args.sample_dir / f"{index:03d}.png")

        if (index + 1) % 25 == 0:
            print(f"  {index + 1}/{args.n}")

    if not durations:
        print("\nEvery depiction failed. Nothing to report.")
        for failure in failures[:5]:
            print(f"  {failure}")
        return 1

    total = sum(durations)
    mean = statistics.mean(durations)
    per_hour = 3600.0 / mean

    print(f"\n{'=' * 58}")
    print(f"{len(durations)} depictions in {total:.1f} s ({len(failures)} failed)")
    print(f"  mean      {mean * 1000:8.1f} ms")
    print(f"  median    {statistics.median(durations) * 1000:8.1f} ms")
    print(f"  min/max   {min(durations) * 1000:.1f} / {max(durations) * 1000:.1f} ms")
    print(f"  rate      {1.0 / mean:8.2f} depictions/s")
    print(f"            {per_hour:8.0f} depictions/hour (1 process)")

    cores = 8
    print(f"\nExtrapolation, single process (divide by workers if generation is parallelized, ~{cores} cores here)")
    for size in (10_000, 100_000, 200_000, 500_000, 1_000_000):
        hours = size / per_hour
        parallel = hours / cores
        print(f"  {size:>9,} molecules   {hours:7.1f} h   ({parallel:5.1f} h on {cores} workers)")

    print("\nIdentity preservation (invariant 1 spot check)")
    if identity_checked:
        print(f"  cxSMILES round-trips to the same InChIKey: {identity_ok}/{identity_checked}")
        if identity_ok < identity_checked:
            print("  MISMATCHES FOUND. Canonicalization must reconcile this before any pair set is built.")
    else:
        print("  nothing checked")

    if failures:
        print(f"\n{len(failures)} failures, first few:")
        for failure in failures[:5]:
            print(f"  {failure}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
