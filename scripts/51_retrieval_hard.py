"""Hard-distractor retrieval: the headline retrieval eval (invariant 5).

Each query molecule is scored against a gallery of its nearest structural neighbors instead of the
whole split, so retrieval measures whether the encoder resolves fine detail rather than gross
dissimilarity. Two galleries per query: nearest-available (top-K by Tanimoto, full coverage) and
strict (only neighbors at or above the invariant-5 threshold, the hardest cases).

    uv run python scripts/51_retrieval_hard.py \\
        --profile configs/profiles/mac_mps.yaml \\
        --pairs data/processed/pairs_1m/pairs_evalclean.csv \\
        --embeddings data/processed/pairs_1m/mist_embeddings.npz \\
        --features data/processed/pairs_1m/dinov2_224.npz \\
        --checkpoint runs/sweep_batch/arm_a_siglip_b256/best.pt \\
                     runs/sweep_batch/arm_b_predictive_b256/best.pt

Pool fingerprints are cached beside the pair set, so a 1M pool is computed once. Queries are sampled
from the held-out test split, and both arms score against the same galleries.
"""

import argparse
import sys
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="51_retrieval_hard", description="Hard-distractor retrieval for both arms.")
    parser.add_argument("--profile", type=Path, required=True, help="Hardware profile YAML.")
    parser.add_argument("--pairs", type=Path, required=True, help="Pair manifest CSV.")
    parser.add_argument("--embeddings", type=Path, required=True, help="Precomputed frozen-MIST embeddings .npz.")
    parser.add_argument(
        "--features",
        type=Path,
        default=None,
        help="Precomputed frozen-vision features .npz. Omit for v2: a trainable backbone makes them stale.",
    )
    parser.add_argument("--checkpoint", type=Path, nargs="+", required=True, help="Trained best.pt per arm.")
    parser.add_argument("--fingerprints", type=Path, default=None, help="Fingerprint cache. Defaults beside --pairs.")
    parser.add_argument("--queries", type=int, default=2000, help="Query molecules sampled from the test split.")
    parser.add_argument("--k", type=int, default=63, help="Distractors per query (gallery size is k + 1).")
    parser.add_argument("--seed", type=int, default=0, help="Seeds the query sample.")
    return parser


def main() -> int:
    args = build_parser().parse_args()

    import random

    from mdalign.align.checkpoint import load as load_checkpoint
    from mdalign.align.setup import prepare
    from mdalign.config.load import load_profile, resolve_device
    from mdalign.eval.distractors import HARD_TANIMOTO, build_galleries, hard_retrieval
    from mdalign.eval.fingerprints import fingerprints as compute_fingerprints
    from mdalign.eval.fingerprints import read_fingerprints, write_fingerprints
    from mdalign.eval.metrics import centroids_for, project_split
    from mdalign.towers.precompute import read as read_embeddings

    profile = load_profile(args.profile)
    device = resolve_device(profile)
    fingerprint_path = args.fingerprints or args.pairs.parent / "fingerprints.npz"

    # Pool fingerprints, keyed by InChIKey, computed once. Every molecule in the embedding cache is
    # a candidate distractor.
    targets = read_embeddings(args.embeddings)
    if fingerprint_path.exists():
        pool_keys, pool_fingerprints = read_fingerprints(fingerprint_path)
        print(f"Pool:   reused {len(pool_keys):,} fingerprints from {fingerprint_path}")
    else:
        print(f"Pool:   computing {len(targets):,} fingerprints (once)...")
        pool_keys = list(targets.inchikeys)
        pool_fingerprints = compute_fingerprints(targets.canonical_smiles)
        write_fingerprints(fingerprint_path, pool_keys, pool_fingerprints)
        print(f"        cached to {fingerprint_path}")
    fingerprint_of = dict(zip(pool_keys, pool_fingerprints, strict=True))

    first = load_checkpoint(args.checkpoint[0], device=device)
    # A trainable backbone makes its own feature cache stale, so v2 checkpoints run live on pixels.
    # `AlignmentModel.from_features` refuses the cache outright, so without this the invariant-5
    # headline number could not be produced for v2. The split is deterministic given the manifest,
    # so both arms see the same queries and the same galleries either way.
    cached = first.track.vision_tower.trainable == "projection_only" and args.features is not None
    data = prepare(first.track, args.pairs, args.embeddings, args.features if cached else None)
    test_molecules = sorted({row.inchikey for row in data.test.rows})
    rng = random.Random(args.seed)
    sample = rng.sample(test_molecules, min(args.queries, len(test_molecules)))
    query_fingerprints = [(key, fingerprint_of[key]) for key in sample]
    print(f"Query:  {len(sample):,} molecules from the {len(test_molecules):,}-molecule test split\n")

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
        centroids = centroids_for(state.model, data.train, state.track, profile, device, cached=cached)
        run = project_split(state.model, state.objective, data.test, state.track, profile, device, cached=cached)
        for mode, galleries in modes.items():
            scores = hard_retrieval(run.predicted, run.keys, targets, galleries, centroids)
            print(
                f"{state.track.name:<18}  {mode:<12}  {scores.recall_at_1:>7.4f}  {scores.recall_at_5:>7.4f}  "
                f"{scores.chance_recall_at_1:>7.4f}  {scores.queries:>6,}  {scores.mean_gallery_size:>5.1f}  "
                f"{scores.median_distractor_tanimoto:.3f}"
            )

    print("\nnearest = top-K by Tanimoto (full coverage); strict = only >=90%-Tanimoto neighbors (hardest, thin).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
