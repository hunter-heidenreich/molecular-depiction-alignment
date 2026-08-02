"""The OOD slice: hard-distractor retrieval on WildMol-10k real depictions.

The out-of-distribution test the whole project is aimed at: does alignment learned on synthetic
RanDepict images transfer to real literature depictions? Each WildMol depiction is the query; its
gallery is its own MIST target plus hard distractors drawn from the 1M training pool, exactly as
in-distribution (scripts/51). Both arms are scored against the same galleries, beside their
in-distribution numbers.

    uv run python scripts/52_retrieval_ood.py \\
        --profile configs/profiles/mac_mps.yaml \\
        --wildmol-dir data/processed/wildmol \\
        --pool-pairs data/processed/pairs_1m/pairs_evalclean.csv \\
        --pool-embeddings data/processed/pairs_1m/mist_embeddings.npz \\
        --pool-features data/processed/pairs_1m/dinov2_224.npz \\
        --checkpoint runs/sweep_batch/arm_a_siglip_b256/best.pt \\
                     runs/sweep_batch/arm_b_predictive_b256/best.pt

**Evaluation only.** WildMol is MolParser data, never trained on or redistributed (invariant 2). The
centroids that center the metric come from the training pool, never from WildMol, so the OOD set
never leaks its own geometry into its score.
"""

import argparse
import sys
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="52_retrieval_ood", description="OOD hard retrieval on WildMol-10k.")
    parser.add_argument("--profile", type=Path, required=True, help="Hardware profile YAML.")
    parser.add_argument("--wildmol-dir", type=Path, required=True, help="Extracted WildMol dir (pairs.csv, caches).")
    parser.add_argument("--pool-pairs", type=Path, required=True, help="Training pool pair manifest, for centroids.")
    parser.add_argument("--pool-embeddings", type=Path, required=True, help="Training pool frozen-MIST .npz.")
    parser.add_argument(
        "--pool-features",
        type=Path,
        default=None,
        help="Training pool frozen-vision .npz. Omit for v2: a trainable backbone makes cached features stale.",
    )
    parser.add_argument("--checkpoint", type=Path, nargs="+", required=True, help="Trained best.pt per arm.")
    parser.add_argument("--fingerprints", type=Path, default=None, help="Pool fingerprint cache. Defaults beside pool.")
    parser.add_argument("--k", type=int, default=63, help="Distractors per query (gallery size is k + 1).")
    parser.add_argument(
        "--dinov2", default="dinov2_224.npz", help="WildMol DINOv2 feature cache filename under --wildmol-dir."
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()

    import torch

    from mdalign.align.checkpoint import load as load_checkpoint
    from mdalign.align.setup import prepare
    from mdalign.align.train import build_loader, predict
    from mdalign.config.load import load_profile, resolve_device
    from mdalign.data.pairs import PairDataset, read_manifest
    from mdalign.eval.distractors import HARD_TANIMOTO, build_galleries, hard_retrieval
    from mdalign.eval.fingerprints import fingerprint, read_fingerprints
    from mdalign.eval.metrics import centroids_for
    from mdalign.towers.features import image_key
    from mdalign.towers.features import read as read_features
    from mdalign.towers.precompute import read as read_embeddings

    profile = load_profile(args.profile)
    device = resolve_device(profile)
    fingerprint_path = args.fingerprints or args.pool_pairs.parent / "fingerprints.npz"

    # WildMol side: the real depictions and their molecules' MIST targets.
    wildmol_rows = read_manifest(args.wildmol_dir / "pairs.csv")
    wildmol_targets = read_embeddings(args.wildmol_dir / "mist_embeddings.npz")
    # Only read when some checkpoint can use it: a v2 run has no valid feature cache, and reading
    # one here would invite pointing at a stale file.
    wildmol_features = read_features(args.wildmol_dir / args.dinov2) if args.pool_features else None

    # Pool side: MIST targets to draw distractor targets from, and cached fingerprints to find the
    # distractors. Merged so one lookup covers a query's own target and its pool distractors.
    pool_targets = read_embeddings(args.pool_embeddings)
    targets = wildmol_targets.merge(pool_targets)
    pool_keys, pool_fingerprints = read_fingerprints(fingerprint_path)
    print(f"Pool:    {len(pool_keys):,} fingerprints, {len(pool_targets):,} targets")

    # One query per WildMol molecule, fingerprinted from its own SMILES.
    molecules = {row.inchikey: row.canonical_smiles for row in wildmol_rows}
    query_fingerprints = [(key, fingerprint(smiles)) for key, smiles in molecules.items()]
    print(f"WildMol: {len(wildmol_rows):,} depictions of {len(molecules):,} molecules\n")

    modes = {
        "nearest": build_galleries(query_fingerprints, pool_keys, pool_fingerprints, k=args.k),
        "strict>=0.90": build_galleries(
            query_fingerprints, pool_keys, pool_fingerprints, k=args.k, min_tanimoto=HARD_TANIMOTO
        ),
    }

    print(f"{'arm':<18}  {'mode':<12}  {'R@1':>7}  {'R@5':>7}  {'chance':>7}  {'q':>6}  {'gal':>5}  medTani")
    print("-" * 82)
    for checkpoint in args.checkpoint:
        state = load_checkpoint(checkpoint, device=device)

        # v1 checkpoints keep the cached fast path; v2 must run the backbone live, because a
        # trainable backbone makes its own cache stale the moment training starts. `from_features`
        # refuses the cache outright, so this branch is what makes the OOD gate runnable for v2.
        cached = state.track.vision_tower.trainable == "projection_only" and args.pool_features is not None

        # Centroids from the training pool, never from WildMol (no leakage).
        pool = prepare(state.track, args.pool_pairs, args.pool_embeddings, args.pool_features if cached else None)
        centroids = centroids_for(state.model, pool.train, state.track, profile, device, cached=cached)

        keys = [row.inchikey for row in wildmol_rows]
        if cached:
            assert wildmol_features is not None
            features = wildmol_features.features.new_empty((len(wildmol_rows), wildmol_features.dim))
            for row_index, row in enumerate(wildmol_rows):
                features[row_index] = wildmol_features.get(image_key(row, args.wildmol_dir))
            predicted = predict(state.model, features.to(device), cached=True)
        else:
            # Unshuffled, so predictions stay aligned with `keys` row for row.
            dataset = PairDataset(wildmol_rows, wildmol_targets, state.track.vision_tower.image_size)
            batches = []
            with torch.no_grad():
                for pixels, _, _ in build_loader(dataset, state.track, profile, shuffle=False):
                    batches.append(predict(state.model, pixels.to(device), cached=False))
            predicted = torch.cat(batches)

        for mode, galleries in modes.items():
            scores = hard_retrieval(predicted, keys, targets, galleries, centroids)
            print(
                f"{state.track.name:<18}  {mode:<12}  {scores.recall_at_1:>7.4f}  {scores.recall_at_5:>7.4f}  "
                f"{scores.chance_recall_at_1:>7.4f}  {scores.queries:>6,}  {scores.mean_gallery_size:>5.1f}  "
                f"{scores.median_distractor_tanimoto:.3f}"
            )

    print("\nOOD = WildMol-10k real depictions. Distractors and centroids come from the training pool, not WildMol.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
