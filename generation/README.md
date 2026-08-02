# generation

Depiction generation for `molecular-depiction-alignment`. A **separate uv project**, not a workspace member and not an extra of the parent.

## Why it is separate

RanDepict depends on `imgaug`, which calls `np.sctypes`, removed in NumPy 2.0. The training stack requires NumPy 2.x. The two cannot share an environment.

A uv workspace member would not fix this either: workspace members resolve against a single lockfile, so one member cannot pin `numpy<2` while the root pins `numpy>=2`. Only a fully separate project with its own lock can hold both.

## Setup

Needs a JVM (RanDepict reaches CDK through jpype).

```bash
brew install openjdk@17
export JAVA_HOME=/opt/homebrew/opt/openjdk@17

cd generation
uv sync
```

## Commands

```bash
uv run python scripts/01_bench_depict.py --n 300                 # throughput + identity check
uv run python scripts/01_bench_depict.py --n 100 --save-samples 6  # eyeball the depictions
uv run python scripts/01_bench_depict.py --n 100 --aromatic-input  # reproduce the bad measurement
```

Lint and typecheck run from the parent project, which covers this directory too:

```bash
cd .. && uv run ruff check . && uv run basedpyright
```

## Pins that are not preferences

All three are load-bearing, and `pyproject.toml` says what breaks without each.

- **`numpy<2`**: RanDepict does not import at all above it.
- **`epam-indigo==1.11.0`**: newer Indigo dropped the `render-superatom-mode` option RanDepict sets. Because RanDepict picks a backend at random per depiction, newer versions fail on a *subset* of molecules rather than breaking outright: 40/40 at 1.11.0, 30/40 at 1.19.0, 24/40 at 1.45.0.
- **`rdkit==2026.3.4`**: must match the parent's `uv.lock` exactly. RDKit determines canonical-SMILES and InChIKey output, which is the identity key shared with the MIST path (invariant 1) and the key the eval-leakage dedup compares on. Drift here would be silent.

## Two things the data engine needs to know

1. **Feed RanDepict Kekulized SMILES.** Aromatic input fails most depictions outright (CDK: "molecule should be Kekulized"). Conveniently, this is the same encoding MIST wants.
2. **The identity key comes from the input SMILES, never from the returned cxSMILES.** RanDepict drops stereochemistry in most depictions of a stereocentre molecule. It never returns a *different* molecule, but the returned cxSMILES honestly reflects a drawing with no wedge bond. Also `str()` it first: it arrives as a jpype `java.lang.String` that RDKit rejects.

## The shared identity contract

This project and the root both depend on `mdalign-chem` (at `../chem`), a standalone rdkit-only package holding canonical SMILES, InChIKey, Kekulization, and the drug-like filter. It exists because these two environments cannot import each other but must agree on what molecule they are talking about.

Its golden-value tests run in **both** environments: `generation/`'s `testpaths` includes `../chem/tests` deliberately, so drift between the two fails here as well as in the root project.

The kekulizer was originally duplicated between the two. It is not any more.
