# mdalign-chem

The molecular identity contract. One copy, depended on by path from both the root training project and `generation/`.

## Why it is its own package

These two projects cannot import each other. The root needs NumPy 2 for torch; `generation/` needs NumPy 1 for RanDepict. But they must agree on **what molecule they are talking about**: the string that renders an image and the string fed to MIST have to resolve to the same identity, and the eval-leakage dedup compares on that identity.

This was originally solved by duplicating the kekulizer. Two copies of the identity rule in one tree is precisely the drift invariant 1 exists to prevent, so it was extracted here.

## The dependency rule

**RDKit and nothing else.** Anything added here must install cleanly in both environments, and their dependency sets are mutually incompatible. Practically: no torch, no transformers, no pydantic, no NumPy pin.

RDKit is pinned exactly (`==2026.3.4`), not floored. It determines canonical-SMILES and InChIKey output, so a floor would let the two environments resolve different builds and drift silently.

## What is in it

- `smiles.py` — `canonical_smiles` and `inchikey` (the identity key), `kekulized_smiles` (a *derived encoding*, never a key), and `parse`.
- `filters.py` — `DruglikeFilter`, which decides what enters the training set, and `FilterCounts`, which makes the funnel reportable instead of a silent drop.

## Tests run in both environments

`chem/tests/` is included in the `testpaths` of **both** the root project and `generation/`. That is deliberate: the thing these tests protect is that the two environments agree, so running them in only one would leave the drift untested.

```bash
uv run pytest                      # from the repo root
cd generation && uv run pytest     # same tests, NumPy 1 environment
```
