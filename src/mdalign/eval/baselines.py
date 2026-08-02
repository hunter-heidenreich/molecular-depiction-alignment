"""Harness baselines that run before any headline number is believed.

They answer one question: when a score is low, is the problem hard or is the pipeline broken? None
is a model, and none takes a track or a checkpoint. They read the frozen MIST targets and the
retrieval harness directly, so a number here is a property of the data and the scoring code, not of
Arm A or Arm B. If a check that cannot be wrong comes out wrong, the code is wrong, and nothing
about alignment is claimed until it is fixed.
"""

import random
from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import nn

from mdalign.data.pairs import PairRow, molecules_of
from mdalign.eval.fingerprints import HARD_TANIMOTO, fingerprints, nearest_neighbor, tanimoto
from mdalign.eval.metrics import RECALL_DEPTHS, Centroids, retrieval
from mdalign.towers.precompute import EmbeddingCache

# A perfect predictor must retrieve every depiction's own molecule first. Exact, not a threshold:
# the query equals its gallery entry, so its self-similarity is the unique maximum and a miss is a
# plumbing defect.
ORACLE_RECALL_AT_1 = 1.0

# A pair, and so a similarity or a correlation, needs at least two molecules.
MIN_FOR_A_PAIR = 2


@dataclass(frozen=True)
class OracleRetrieval:
    """What the retrieval harness scores for a perfect predictor.

    An oracle at 1.0 means the arms' low retrieval is a property of their outputs, not a scoring
    bug.
    """

    depictions: int
    molecules: int
    recall_at_1: float
    recall_at_5: float

    @property
    def chance_recall_at_1(self) -> float:
        """Recall@1 a model with no information would reach on this gallery."""
        return 1.0 / self.molecules if self.molecules else 0.0

    @property
    def is_sound(self) -> bool:
        """Whether the harness rewarded the perfect predictor as it must."""
        return self.recall_at_1 == ORACLE_RECALL_AT_1


@torch.no_grad()
def oracle_retrieval(
    train_rows: Sequence[PairRow],
    test_rows: Sequence[PairRow],
    targets: EmbeddingCache,
    device: torch.device,
    depths: Sequence[int] = RECALL_DEPTHS,
) -> OracleRetrieval:
    """Score the retrieval harness with a perfect predictor.

    Runs the exact `retrieval` path the arms are scored on, with each depiction's projection
    replaced by its own molecule's frozen MIST target. Every query then equals its gallery entry, so
    `recall_at_1` is 1.0 unless the harness mis-maps a gallery key, gathers the wrong row, or
    centers the two sides differently, which are the failures this exists to catch.

    Both sides are centered by the **training** target centroid: the prediction *is* the target, so
    `Centroids(target, target)` is the correct value for a perfect predictor rather than a shortcut,
    and centering the scored split by its own mean would leak its geometry.

    Returns:
        The oracle scores. `is_sound` is the thing to assert on.
    """
    train_keys = [row.inchikey for row in train_rows]
    centroid = targets.stack(train_keys).mean(0).to(device)
    centroids = Centroids(target=centroid, prediction=centroid)

    test_keys = [row.inchikey for row in test_rows]
    molecules = sorted(molecules_of(test_rows))
    if not test_keys or not molecules:
        return OracleRetrieval(len(test_keys), len(molecules), 0.0, 0.0)

    predicted = targets.stack(test_keys).to(device)
    gallery = targets.stack(molecules).to(device)
    recall = retrieval(predicted, test_keys, gallery, molecules, centroids, depths)

    return OracleRetrieval(
        depictions=len(test_keys),
        molecules=len(molecules),
        recall_at_1=recall[1],
        recall_at_5=recall[5],
    )


@dataclass(frozen=True)
class MistSimilarityAgreement:
    """Whether MIST's embedding space is a usable molecular-similarity metric.

    The naive form, MIST-text to MIST-text retrieval, is degenerate: a molecule's own target
    retrieves itself at cosine 1.0 and beats even its nearest structural twin, so it measures
    nothing. This compares MIST cosine on hard structural pairs (a molecule and its
    at-least-90%-Tanimoto neighbor) against random pairs instead. If MIST separates near-twins, the
    target is sound and the bottleneck is the image alignment, so the hard-distractor retrieval is a
    fair test; if it does not, the target itself is part of the ceiling.
    """

    queries_scanned: int
    queries_with_hard_neighbor: int
    hard_pair_cosine: float
    neighbor_pair_cosine: float
    neighbor_pair_tanimoto: float
    random_pair_cosine: float
    hard_below_random_rate: float
    tanimoto_cosine_pearson: float

    @property
    def separation(self) -> float:
        """How much closer a hard structural pair sits than a random pair.

        Read alongside `queries_with_hard_neighbor`: in a diverse drug-like set the hard cohort can
        be tiny, making this a thin estimate and `neighbor_separation` the robust one.
        """
        return self.hard_pair_cosine - self.random_pair_cosine

    @property
    def neighbor_separation(self) -> float:
        """How much closer a molecule's nearest structural neighbor sits.

        Over every query's top neighbor whatever its Tanimoto, so it is measured on the full sample
        rather than the rare hard cohort. The robust statement of whether MIST cosine tracks
        structure.
        """
        return self.neighbor_pair_cosine - self.random_pair_cosine

    @property
    def hard_neighbor_coverage(self) -> float:
        """Fraction of scanned molecules that have any hard structural neighbor.

        Bounds retrieval: if few molecules have a 90%-Tanimoto neighbor in the set, the
        hard-distractor retrieval is thin no matter how well MIST separates the pairs that exist.
        """
        return self.queries_with_hard_neighbor / self.queries_scanned if self.queries_scanned else 0.0


def _pearson(first: torch.Tensor, second: torch.Tensor) -> float:
    """Pearson correlation between two 1-D tensors, 0.0 if either is constant."""
    if first.numel() < MIN_FOR_A_PAIR:
        return 0.0
    first_centered = first - first.mean()
    second_centered = second - second.mean()
    denominator = first_centered.norm() * second_centered.norm()
    if denominator == 0:
        return 0.0
    return float((first_centered @ second_centered) / denominator)


@torch.no_grad()
def mist_similarity_agreement(
    targets: EmbeddingCache,
    query_sample: int = 2000,
    random_pairs_per_query: int = 4,
    seed: int = 0,
    hard_threshold: float = HARD_TANIMOTO,
) -> MistSimilarityAgreement:
    """Measure whether MIST cosine tracks Tanimoto structural similarity.

    Cosine is centered by the cache's global mean because raw cosine against MIST is offset by the
    narrow cone: unrelated molecules already sit near 0.5, so a raw number would overstate every
    similarity uniformly.

    Args:
        targets: The frozen MIST embeddings, with the SMILES to fingerprint.
        query_sample: How many molecules to scan for a nearest neighbor. The scan is one
            bulk-Tanimoto pass per query against the whole set, so this bounds the cost.
        random_pairs_per_query: Random partners drawn per query, for the random-pair baseline and
            the low-Tanimoto end of the correlation.
        seed: Seeds both the query sample and the random partners.
        hard_threshold: Tanimoto at or above which a neighbor is "hard" (invariant 5).

    Returns:
        The agreement summary. A large `separation` and a low `hard_below_random_rate` mean MIST is
        usable.
    """
    count = len(targets)
    if count < MIN_FOR_A_PAIR:
        return MistSimilarityAgreement(count, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    fps = fingerprints(targets.canonical_smiles)
    centroid = targets.embeddings.mean(0)
    unit = nn.functional.normalize(targets.embeddings - centroid, dim=-1)

    rng = random.Random(seed)
    queries = sorted(rng.sample(range(count), min(query_sample, count)))

    hard_cosines: list[float] = []
    neighbor_cosines: list[float] = []
    neighbor_tanimotos: list[float] = []
    random_cosines: list[float] = []
    hard_below_random = 0
    tanimoto_all: list[float] = []
    cosine_all: list[float] = []

    for query in queries:
        neighbor = nearest_neighbor(query, fps)
        if neighbor is None:
            continue
        neighbor_cosine = float(unit[query] @ unit[neighbor.row])
        neighbor_cosines.append(neighbor_cosine)
        neighbor_tanimotos.append(neighbor.similarity)
        tanimoto_all.append(neighbor.similarity)
        cosine_all.append(neighbor_cosine)

        partners = [row for row in rng.sample(range(count), random_pairs_per_query + 1) if row != query][
            :random_pairs_per_query
        ]
        partner_cosines = [float(unit[query] @ unit[partner]) for partner in partners]
        random_cosines.extend(partner_cosines)
        cosine_all.extend(partner_cosines)
        # Random Tanimoto is measured rather than assumed zero: drug-like sets have a non-trivial
        # floor and the correlation needs the real value.
        tanimoto_all.extend(tanimoto(fps[query], fps[partner]) for partner in partners)

        if neighbor.similarity >= hard_threshold:
            hard_cosines.append(neighbor_cosine)
            # Against the mean of this query's random partners, not one of them: a single draw
            # leaves the rate sqrt(random_pairs_per_query) times noisier than the sampling implies.
            if partner_cosines and neighbor_cosine < sum(partner_cosines) / len(partner_cosines):
                hard_below_random += 1

    def mean(values: list[float]) -> float:
        return sum(values) / len(values) if values else 0.0

    overlap = hard_below_random / len(hard_cosines) if hard_cosines else 0.0
    pearson = _pearson(torch.tensor(tanimoto_all), torch.tensor(cosine_all))

    return MistSimilarityAgreement(
        queries_scanned=len(queries),
        queries_with_hard_neighbor=len(hard_cosines),
        hard_pair_cosine=mean(hard_cosines),
        neighbor_pair_cosine=mean(neighbor_cosines),
        neighbor_pair_tanimoto=mean(neighbor_tanimotos),
        random_pair_cosine=mean(random_cosines),
        hard_below_random_rate=overlap,
        tanimoto_cosine_pearson=pearson,
    )
