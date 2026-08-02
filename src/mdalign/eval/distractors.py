"""Hard-distractor retrieval, the headline retrieval eval (invariant 5).

Retrieval against random distractors measures nothing: MIST separates molecules by structure, so a
random distractor sits far from the query and is rejected trivially. The honest test gives each
query a gallery of its nearest structural neighbors, where the image encoder must resolve fine
detail to pick the right molecule.

Two definitions of "hard", because a uniform drug-like sample cannot supply the strict one for most
molecules (measured: only 0.1% have a >=90%-Tanimoto neighbor at 20K):

- **nearest-available**: each query's top-K neighbors by Tanimoto, whatever the achieved similarity.
  Full coverage, and the achieved Tanimoto is reported so the difficulty is not overstated.
- **strict**: only neighbors at or above the invariant-5 threshold. Faithful to the invariant, but
  covers the small subset of molecules that have such neighbors, which is itself the finding.

Both build the same per-query gallery structure and are scored the same way. The query is a
depiction's projected embedding; the gallery is the query molecule's own MIST target plus its
distractors' targets; recall@k asks whether the depiction retrieves its own molecule against its
near-twins.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
from rdkit.DataStructs.cDataStructs import ExplicitBitVect
from torch import nn

from mdalign.eval.fingerprints import HARD_TANIMOTO, bulk_tanimoto
from mdalign.eval.metrics import RECALL_DEPTHS, Centroids
from mdalign.towers.precompute import EmbeddingCache


@dataclass(frozen=True)
class HardGallery:
    """One query molecule's distractors and the Tanimoto each achieved."""

    query: str
    distractors: tuple[str, ...]
    tanimotos: tuple[float, ...]

    def __len__(self) -> int:
        return len(self.distractors)


def build_galleries(
    queries: Sequence[tuple[str, ExplicitBitVect]],
    pool_keys: Sequence[str],
    pool_fingerprints: Sequence[ExplicitBitVect],
    k: int,
    min_tanimoto: float = 0.0,
) -> dict[str, HardGallery]:
    """Find each query's hardest distractors from a pool.

    For every query molecule, ranks the pool by Tanimoto and keeps the top `k` other molecules (at
    or above `min_tanimoto`). `min_tanimoto=0.0` is the nearest-available mode; `HARD_TANIMOTO` is
    the strict mode, where a query with no qualifying neighbor gets an empty gallery.

    Uses a partial sort, so the cost is linear in the pool per query rather than `n log n`, which is
    what makes a 1M pool affordable.

    Args:
        queries: `(inchikey, fingerprint)` for each query molecule.
        pool_keys: InChIKey of each pool molecule.
        pool_fingerprints: Fingerprint of each pool molecule, aligned to
            `pool_keys`.
        k: Distractors per query.
        min_tanimoto: Keep only distractors at or above this Tanimoto.

    Returns:
        InChIKey to its gallery. Galleries can be empty under the strict mode.
    """
    pool_keys = list(pool_keys)
    galleries: dict[str, HardGallery] = {}
    # One extra so a query that is its own nearest match (it is in the pool) can be dropped without
    # shrinking the gallery below k.
    want = min(k + 1, len(pool_fingerprints))

    for query_key, query_fingerprint in queries:
        similarities = np.asarray(bulk_tanimoto(query_fingerprint, pool_fingerprints), dtype=np.float32)
        top = np.argpartition(-similarities, want - 1)[:want]
        top = top[np.argsort(-similarities[top])]

        picked_keys: list[str] = []
        picked_tanimotos: list[float] = []
        for row in top:
            candidate = pool_keys[int(row)]
            similarity = float(similarities[row])
            if candidate == query_key or similarity < min_tanimoto:
                continue
            picked_keys.append(candidate)
            picked_tanimotos.append(similarity)
            if len(picked_keys) == k:
                break

        galleries[query_key] = HardGallery(query_key, tuple(picked_keys), tuple(picked_tanimotos))

    return galleries


@dataclass(frozen=True)
class HardRetrievalScores:
    """Recall against per-query hard galleries, with the achieved difficulty."""

    queries: int
    depictions: int
    mean_gallery_size: float
    chance_recall_at_1: float
    recall_at_1: float
    recall_at_5: float
    median_distractor_tanimoto: float
    mean_distractor_tanimoto: float


@torch.no_grad()
def hard_retrieval(
    predicted: torch.Tensor,
    keys: Sequence[str],
    targets: EmbeddingCache,
    galleries: dict[str, HardGallery],
    centroids: Centroids,
    depths: Sequence[int] = RECALL_DEPTHS,
) -> HardRetrievalScores:
    """Score each depiction against its own molecule's hard gallery.

    Each depiction's gallery is its molecule's MIST target plus its distractors' targets. Both sides
    are centered as in `metrics.retrieval`: the query by the prediction centroid, the targets by the
    target centroid. A depiction retrieves correctly at k when fewer than k distractors outscore its
    own target.

    Depictions whose molecule has an empty gallery are skipped, so under the strict mode `queries`
    reports how many molecules had any qualifying distractor. A one-molecule gallery is not a
    retrieval task.

    Args:
        predicted: `(depictions, dim)` projected embeddings.
        keys: One query InChIKey per row of `predicted`.
        targets: The frozen MIST embeddings, for the gallery targets.
        galleries: Query InChIKey to its `HardGallery`.
        centroids: Training centroids, each side centered by its own.
        depths: Recall depths to report.

    Returns:
        The scores, with the achieved distractor Tanimoto for context.
    """
    ranks: list[int] = []
    tanimotos: list[float] = []
    gallery_sizes: list[int] = []
    scored_molecules: set[str] = set()

    device = predicted.device
    rows_by_molecule: dict[str, list[int]] = {}
    for row, key in enumerate(keys):
        rows_by_molecule.setdefault(key, []).append(row)

    for molecule, rows in rows_by_molecule.items():
        gallery = galleries.get(molecule)
        if gallery is None or not gallery.distractors:
            continue

        members = [molecule, *gallery.distractors]
        candidates = nn.functional.normalize(targets.stack(members).to(device) - centroids.target, dim=-1)
        queries = nn.functional.normalize(predicted[rows] - centroids.prediction, dim=-1)

        # Column 0 is the correct molecule; a distractor beats it when it scores strictly higher,
        # matching metrics.retrieval's tie handling.
        scores = queries @ candidates.T
        correct = scores[:, :1]
        ranks.extend(int(beat) for beat in (scores[:, 1:] > correct).sum(dim=1).tolist())

        scored_molecules.add(molecule)
        tanimotos.extend(gallery.tanimotos)
        gallery_sizes.extend([len(members)] * len(rows))

    if not ranks:
        return HardRetrievalScores(0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    rank_tensor = torch.tensor(ranks)
    recall = {depth: (rank_tensor < depth).float().mean().item() for depth in depths}
    return HardRetrievalScores(
        queries=len(scored_molecules),
        depictions=len(ranks),
        mean_gallery_size=float(np.mean(gallery_sizes)),
        # Averaged per query rather than taken as one over the mean size. The two agree only when
        # every gallery is the same size, which holds in `nearest` mode (always k+1) and fails in
        # `strict` mode, where galleries truncate to whatever passes the threshold. There
        # 1/mean(size) understates chance several-fold, against a mean(1/size) that is exact.
        chance_recall_at_1=float(np.mean([1.0 / size for size in gallery_sizes])),
        recall_at_1=recall[1],
        recall_at_5=recall[5],
        median_distractor_tanimoto=float(np.median(tanimotos)) if tanimotos else 0.0,
        mean_distractor_tanimoto=float(np.mean(tanimotos)) if tanimotos else 0.0,
    )


__all__ = ["HARD_TANIMOTO", "HardGallery", "HardRetrievalScores", "build_galleries", "hard_retrieval"]
