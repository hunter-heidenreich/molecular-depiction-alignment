"""Linear probe: does an embedding predict molecular properties?

Fits the MoleculeNet linear probe on the `--tasks` named, scaffold-split, from one `--source`. The
seven tasks are `bbbp`, `esol`, `bace_class`, `bace_reg`, `lipo`, `tox21_nr_aromatase` and
`tox21_sr_mmp`; `--tasks` defaults to `bbbp esol`.

The committed splits carry identity keys only, so the source datasets must be present under
`--raw-dir` (default `data/external`, populated by `scripts/11_dedup_eval_sets.py`) for the labels
to be joined onto them.

The sources:

- `mist`: the frozen MIST embedding of each molecule. The upper reference: MIST is what the vision
  arms are aligned to, so no aligned embedding can probe better.
- `dinov2`: the frozen DINOv2 feature of each molecule's depictions, averaged per molecule. What the
  backbone already carried before any alignment.
- `aligned`: each depiction's DINOv2 feature run through a trained projection head (`--checkpoint`,
  one per arm), then averaged per molecule. The arm comparison: how much of the raw-DINOv2-to-MIST
  gap each objective closes.

    uv run python scripts/41_probe.py --profile configs/profiles/mac_mps.yaml \\
        --split-dir data/processed/splits --source mist --tasks bbbp esol

    uv run python scripts/41_probe.py --profile configs/profiles/mac_mps.yaml \\
        --split-dir data/processed/splits --source aligned \\
        --checkpoint runs/aligned_20k/arm_a_siglip/best.pt \\
                     runs/aligned_20k/arm_b_predictive/best.pt

The `dinov2` and `aligned` sources read depictions from `{probe-dir}/probe_{render_group}/` (the
render group is the task name, except BACE's two forms share one `probe_bace/`). MIST embeddings
cache to `{task}_mist.npz` beside the splits. Idempotent.
"""

import argparse
import sys
from pathlib import Path
from typing import Any


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="41_probe", description="Fit the MoleculeNet linear probe from one source.")
    parser.add_argument("--profile", type=Path, required=True, help="Hardware profile YAML, for the device.")
    parser.add_argument("--split-dir", type=Path, required=True, help="Directory of {task}_{split}.csv files.")
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("data/external"),
        help="Downloaded source datasets. The split files carry keys only; labels are joined from here.",
    )
    parser.add_argument(
        "--source", choices=["mist", "dinov2", "aligned"], default="mist", help="Embedding source to probe."
    )
    parser.add_argument(
        "--probe-dir",
        type=Path,
        default=Path("data/processed"),
        help="Root holding probe_{task}/ rendered depictions, for the dinov2 and aligned sources.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        nargs="+",
        default=[],
        help="Trained best.pt per arm, for the aligned source. One row per checkpoint and task.",
    )
    parser.add_argument("--tasks", nargs="+", default=["bbbp", "esol"], help="Probe tasks to run.")
    parser.add_argument(
        "--dinov2",
        default="dinov2_224.npz",
        help="DINOv2 feature cache filename under probe_{task}/, for the dinov2 and aligned sources.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()

    import torch

    from mdalign.align.checkpoint import load as load_checkpoint
    from mdalign.config.load import load_profile, resolve_device
    from mdalign.data.pairs import read_manifest
    from mdalign.eval.probe import (
        ProbeResult,
        average_by_molecule,
        average_by_molecule_live,
        features_for,
        fit_probe,
        load_probe_split,
    )
    from mdalign.towers.features import read as read_features
    from mdalign.towers.precompute import build, read, write
    from mdalign.towers.text import MistTextTower

    if args.source == "aligned" and not args.checkpoint:
        print("--source aligned requires at least one --checkpoint")
        return 2

    profile = load_profile(args.profile)
    device = resolve_device(profile)

    # Loaded once rather than per task. The label carries the arm so the report tells the
    # checkpoints apart.
    heads: list[tuple[str, object]] = []
    # Track kept beside each head: it decides whether that checkpoint uses the cached features or
    # reads pixels.
    tracks: dict[str, Any] = {}
    for checkpoint in args.checkpoint:
        state = load_checkpoint(checkpoint, device=device)
        label = f"aln:{state.track.objective}"
        heads.append((label, state.model.eval()))
        tracks[label] = state.track

    tower: MistTextTower | None = None
    results: list[ProbeResult] = []

    for task in args.tasks:
        split = load_probe_split(task, args.split_dir, args.raw_dir)

        # Each source produces one or more (label, {inchikey: embedding}) specs.
        specs: list[tuple[str, dict[str, torch.Tensor]]] = []

        if args.source == "mist":
            molecules = {
                key: smiles
                for rows in (split.train, split.valid, split.test)
                for key, smiles in zip(rows.inchikeys, rows.smiles, strict=True)
            }
            cache_path = args.split_dir / f"{task}_mist.npz"
            cache = read(cache_path) if cache_path.exists() else None
            if cache is None or set(molecules) - set(cache.inchikeys):
                if tower is None:
                    tower = MistTextTower(device=str(device))
                    print(f"Tower:  {tower.checkpoint} on {tower.device}, {tower.embed_dim}-d\n")
                cache = build(tower, molecules.items(), batch_size=profile.batch_size)
                write(cache, cache_path)
                print(f"{task}: encoded {len(cache):,} molecules, cached to {cache_path}")
            else:
                print(f"{task}: reused MIST cache at {cache_path} ({len(cache):,} molecules)")
            specs.append(("mist", {key: cache.embeddings[row] for row, key in enumerate(cache.inchikeys)}))
        else:
            probe_dir = args.probe_dir / f"probe_{split.task.render_group}"
            rows = read_manifest(probe_dir / "pairs.csv")
            feature_cache = read_features(probe_dir / args.dinov2)
            molecule_count = len({row.inchikey for row in rows})
            print(f"{task}: {len(rows):,} depictions of {molecule_count:,} molecules, {feature_cache.dim}-d DINOv2")

            if args.source == "dinov2":
                # The raw-DINOv2 baseline row. Always cached, and legitimately so: this source IS
                # the frozen backbone, whatever the checkpoints do.
                specs.append(("dinov2", average_by_molecule(rows, feature_cache, probe_dir)))
            else:
                for label, model in heads:
                    # A trainable backbone makes the cache stale and `from_features` refuses it, so
                    # v2 checkpoints read the depictions themselves. Same averaging over a
                    # molecule's depictions either way.
                    track = tracks[label]
                    if track.vision_tower.trainable == "projection_only":

                        def project(vector: torch.Tensor, model: object = model) -> torch.Tensor:
                            with torch.no_grad():
                                return model.from_features(vector.unsqueeze(0).to(device)).squeeze(0).cpu()  # pyright: ignore[reportAttributeAccessIssue]

                        specs.append((label, average_by_molecule(rows, feature_cache, probe_dir, transform=project)))
                    else:
                        specs.append(
                            (
                                label,
                                average_by_molecule_live(rows, model, track.vision_tower.image_size, device),
                            )
                        )

        for label, embeddings in specs:
            features = {
                name: features_for(split_rows, embeddings)
                for name, split_rows in (("train", split.train), ("valid", split.valid), ("test", split.test))
            }
            results.append(fit_probe(split.task, label, features, split))

    print("\n" + "=" * 74)
    print(f"{'task':<6}  {'source':<14}  {'metric':<8}  {'test':>8}  {'baseline':>8}  {'valid':>8}  hyperparam")
    print("-" * 74)
    for result in results:
        print(
            f"{result.task:<6}  {result.source:<14}  {result.metric:<8}  "
            f"{result.test_score:>8.4f}  {result.baseline_score:>8.4f}  {result.valid_score:>8.4f}  "
            f"{result.hyperparameter:g}"
        )
    print(
        "\nClassification metric is ROC-AUC (higher better, baseline 0.5); "
        "regression is RMSE (lower better, baseline is train-mean)."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
