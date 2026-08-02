"""The MoleculeNet linear probe, the actual deliverable of the arm comparison.

Freeze an embedding, fit only a linear head on a property, and score it scaffold-split, so the head
cannot pass by memorizing a scaffold it also trained on.

The **same linear model is used for every source and both arms**, run three ways: on the aligned
vision embedding, on raw DINOv2, and on MIST directly, so the aligned number is read against what
the frozen backbone already carried and against its alignment target (invariant 7).

Ridge for regression, logistic regression for classification, each with its regularization swept on
the validation split and the winner scored once on test. The closed-form ridge in `eval/linear.py`
is a different tool for a different job (the alignment ceiling), and is not reused here on purpose.
"""

import csv
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score, root_mean_squared_error
from sklearn.preprocessing import StandardScaler

from mdalign.data.evalsets import Entry, load_probe_source
from mdalign.data.pairs import PairRow, to_tensor
from mdalign.towers.features import FeatureCache, image_key

# Regularization swept on validation. Ridge's alpha is larger for more regularization and logistic
# regression's C is smaller, so the grids run in opposite directions on purpose.
RIDGE_ALPHAS = (0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0)
LOGISTIC_CS = (0.001, 0.01, 0.1, 1.0, 10.0, 100.0)


@dataclass(frozen=True)
class TaskSpec:
    """A probe task: its kind, its metric, and which direction is better.

    `render_group` names the depiction set the `dinov2` and `aligned` sources read from
    (`probe_{render_group}/`). It is normally the task name, but tasks over identical or overlapping
    molecule sets share one rendered set.
    """

    name: str
    kind: str
    metric: str
    greater_is_better: bool
    render_group: str


TASKS = {
    "bbbp": TaskSpec(name="bbbp", kind="classification", metric="roc_auc", greater_is_better=True, render_group="bbbp"),
    "esol": TaskSpec(name="esol", kind="regression", metric="rmse", greater_is_better=False, render_group="esol"),
    # Both BACE label forms cover the same molecules, so they share one render. See load_bace.
    "bace_class": TaskSpec(
        name="bace_class", kind="classification", metric="roc_auc", greater_is_better=True, render_group="bace"
    ),
    "bace_reg": TaskSpec(
        name="bace_reg", kind="regression", metric="rmse", greater_is_better=False, render_group="bace"
    ),
    "lipo": TaskSpec(name="lipo", kind="regression", metric="rmse", greater_is_better=False, render_group="lipo"),
    # The two Tox21 endpoints label different molecule subsets, so their splits differ, but they
    # share one render (the union of both subsets).
    "tox21_nr_aromatase": TaskSpec(
        name="tox21_nr_aromatase", kind="classification", metric="roc_auc", greater_is_better=True, render_group="tox21"
    ),
    "tox21_sr_mmp": TaskSpec(
        name="tox21_sr_mmp", kind="classification", metric="roc_auc", greater_is_better=True, render_group="tox21"
    ),
}


@dataclass(frozen=True)
class SplitRows:
    """One split of a probe task: parallel molecules and labels."""

    inchikeys: tuple[str, ...]
    smiles: tuple[str, ...]
    labels: torch.Tensor


@dataclass(frozen=True)
class ProbeSplit:
    """A probe task's three scaffold-disjoint splits."""

    task: TaskSpec
    train: SplitRows
    valid: SplitRows
    test: SplitRows


def load_probe_split(task: str, split_dir: Path, raw_dir: Path) -> ProbeSplit:
    """Read a scaffold-split probe task, joining committed keys to labels from the source dataset.

    The split files carry identity keys only. Structures and measured labels belong to the upstream
    datasets and are not redistributed here, so they are read from the user's own copy under
    `raw_dir` and joined on InChIKey. The partition stays fixed by the committed files however the
    source file happens to be ordered.

    Args:
        task: A key of `TASKS`.
        split_dir: Directory holding the `{task}_{split}.csv` partition files.
        raw_dir: Directory holding the downloaded source datasets, usually `data/external`.

    Raises:
        KeyError: If the task is not one of the known probe tasks.
        FileNotFoundError: If the source dataset has not been downloaded.
        ValueError: If a key in the partition is absent from the source dataset. That means the two
            have diverged, and every number below would be computed on the wrong molecules.
    """
    spec = TASKS[task]
    source = load_probe_source(task, raw_dir)

    # First occurrence per key, matching how `scaffold_split` deduplicated when the partition was
    # built, so a set carrying one molecule under two SMILES resolves the same way on both sides.
    by_key: dict[str, Entry] = {}
    for entry in source.entries:
        by_key.setdefault(entry.inchikey, entry)

    def read(split: str) -> SplitRows:
        path = split_dir / f"{task}_{split}.csv"
        with path.open(newline="", encoding="utf-8") as handle:
            keys = [row["inchikey"] for row in csv.DictReader(handle)]
        missing = [key for key in keys if key not in by_key]
        if missing:
            raise ValueError(
                f"{len(missing)} of {len(keys)} keys in {path.name} are absent from the {task} source "
                f"dataset (first: {missing[0]}). The committed partition and the source have diverged."
            )
        entries = [by_key[key] for key in keys]
        # Filtering unlabelled entries instead would leave `labels` shorter than `inchikeys` with
        # nothing reporting it, and every probe score would then be read off a shifted array.
        unlabelled = [key for key, entry in zip(keys, entries, strict=True) if entry.label is None]
        if unlabelled:
            raise ValueError(f"{len(unlabelled)} molecules in {path.name} have no label (first: {unlabelled[0]})")
        return SplitRows(
            tuple(keys),
            tuple(entry.smiles for entry in entries),
            torch.tensor([entry.label for entry in entries]),
        )

    return ProbeSplit(task=spec, train=read("train"), valid=read("valid"), test=read("test"))


@dataclass(frozen=True)
class ProbeResult:
    """One probe: one source, one task, scored on validation and test."""

    task: str
    source: str
    kind: str
    metric: str
    hyperparameter: float
    valid_score: float
    test_score: float
    baseline_score: float
    n_train: int
    n_test: int


def _score(spec: TaskSpec, labels: np.ndarray, prediction: np.ndarray) -> float:
    """Score a prediction under the task's metric."""
    if spec.kind == "classification":
        return float(roc_auc_score(labels, prediction))
    return float(root_mean_squared_error(labels, prediction))


def _baseline(spec: TaskSpec, train_labels: np.ndarray, test_labels: np.ndarray) -> float:
    """The floor a constant predictor reaches: 0.5 AUC, or train-mean RMSE.

    Every reported scalar is quoted against this, so a score is read against what a predictor
    carrying no information gets.
    """
    if spec.kind == "classification":
        return 0.5
    constant = np.full_like(test_labels, float(train_labels.mean()), dtype=float)
    return float(root_mean_squared_error(test_labels, constant))


def fit_probe(
    spec: TaskSpec,
    source: str,
    features: dict[str, torch.Tensor],
    split: ProbeSplit,
) -> ProbeResult:
    """Fit the linear probe for one source and task, selecting on validation.

    Features are standardized by the training split's statistics, so the swept regularization means
    the same thing across sources of different width and scale. The regularization is chosen by the
    validation metric and the winner is scored once on the test split, never selected on it.

    `features` maps `"train"` / `"valid"` / `"test"` to `(n, dim)` tensors aligned row for row with
    `split`'s molecules; `source` is a label for the report.
    """
    scaler = StandardScaler().fit(features["train"].numpy())
    x_train = np.asarray(scaler.transform(features["train"].numpy()))
    x_valid = np.asarray(scaler.transform(features["valid"].numpy()))
    x_test = np.asarray(scaler.transform(features["test"].numpy()))

    y_train = split.train.labels.numpy()
    y_valid = split.valid.labels.numpy()
    y_test = split.test.labels.numpy()

    def predict(model: Any, x: np.ndarray) -> np.ndarray:
        if spec.kind == "classification":
            return model.predict_proba(x)[:, 1]
        return model.predict(x)

    def build(hyperparameter: float) -> Any:
        if spec.kind == "classification":
            return LogisticRegression(C=hyperparameter, max_iter=2000)
        return Ridge(alpha=hyperparameter)

    grid = LOGISTIC_CS if spec.kind == "classification" else RIDGE_ALPHAS
    best: tuple[float, float, Any] | None = None
    for hyperparameter in grid:
        model = build(hyperparameter).fit(x_train, y_train)
        valid_score = _score(spec, y_valid, predict(model, x_valid))
        better = best is None or (valid_score > best[1] if spec.greater_is_better else valid_score < best[1])
        if better:
            best = (hyperparameter, valid_score, model)

    assert best is not None
    hyperparameter, valid_score, model = best
    return ProbeResult(
        task=spec.name,
        source=source,
        kind=spec.kind,
        metric=spec.metric,
        hyperparameter=hyperparameter,
        valid_score=valid_score,
        test_score=_score(spec, y_test, predict(model, x_test)),
        baseline_score=_baseline(spec, y_train, y_test),
        n_train=len(y_train),
        n_test=len(y_test),
    )


def average_by_molecule(
    rows: Sequence[PairRow],
    features: FeatureCache,
    root: Path,
    transform: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> dict[str, torch.Tensor]:
    """One embedding per molecule, averaged over its depictions.

    A molecule has several depictions and so several feature vectors, but the probe scores one
    embedding per molecule, matching the MIST-direct source. Averaging over depictions is
    deliberate: it factors out the depiction style measured as 54% of DINOv2's feature variance.

    `transform` runs the projection head per depiction for the aligned-vision source; `None` leaves
    the raw backbone feature, the raw-DINOv2 source.

    Returns:
        InChIKey to the mean (optionally transformed) embedding.
    """
    grouped: dict[str, list[torch.Tensor]] = {}
    for row in rows:
        vector = features.get(image_key(row, root))
        grouped.setdefault(row.inchikey, []).append(transform(vector) if transform is not None else vector)
    return {key: torch.stack(vectors).mean(0) for key, vectors in grouped.items()}


def average_by_molecule_live(
    rows: Sequence[PairRow],
    model: Any,
    image_size: int,
    device: torch.device,
    batch_size: int = 64,
) -> dict[str, torch.Tensor]:
    """One embedding per molecule, read from pixels instead of a feature cache.

    The counterpart to `average_by_molecule`: a trainable backbone makes its own feature cache stale
    the moment training starts, and `AlignmentModel.from_features` refuses it outright, so a v2
    checkpoint has to be probed from pixels.

    `model` must already be loaded and on `device`. `image_size` is the edge length images are
    resized to, from the track. `batch_size` is a memory knob only: the model is in eval mode, so
    batching cannot change the result.

    Returns:
        InChIKey to the mean aligned embedding.
    """
    grouped: dict[str, list[torch.Tensor]] = {}
    model.eval()
    with torch.no_grad():
        for start in range(0, len(rows), batch_size):
            chunk = rows[start : start + batch_size]
            pixels = []
            for row in chunk:
                with Image.open(row.image) as image:
                    pixels.append(to_tensor(image, image_size))
            projected = model(torch.stack(pixels).to(device)).cpu()
            for row, vector in zip(chunk, projected, strict=True):
                grouped.setdefault(row.inchikey, []).append(vector)
    return {key: torch.stack(vectors).mean(0) for key, vectors in grouped.items()}


def features_for(
    split: SplitRows, embeddings: Sequence[tuple[str, torch.Tensor]] | dict[str, torch.Tensor]
) -> torch.Tensor:
    """Stack a source's embeddings, keyed by InChIKey, to match a split's molecule order.

    Returns:
        A `(len(split), dim)` tensor aligned with `split.inchikeys`.

    Raises:
        KeyError: If any of the split's molecules has no embedding.
    """
    lookup = dict(embeddings) if not isinstance(embeddings, dict) else embeddings
    missing = [key for key in split.inchikeys if key not in lookup]
    if missing:
        raise KeyError(f"{len(missing)} probe molecules have no embedding, first: {missing[0]}")
    return torch.stack([lookup[key] for key in split.inchikeys])
