"""Loading the evaluation sets. None of them is trained on.

WildMol-10k (MolParser `test_simple_10k`) is the OOD slice: real depictions from patents and papers,
non-commercial, evaluation-only, never redistributed (invariant 2). The rest are MoleculeNet via
DeepChem, giving seven linear-probe points across five datasets.

Not every row yields an InChIKey, so every loader records `total_rows` beside the keys it recovered.
A dedup report that dropped unkeyable rows and announced "zero overlap" would be measuring only the
subset it could read.
"""

import csv
import gzip
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import pyarrow.parquet as pq

from mdalign_chem.smiles import try_inchikey

# MolParser-7M on HuggingFace. The project uses the paper's name, WildMol-10k, for the subset the
# repo config calls `test_simple_10k`.
MOLPARSER_REPO = "UniParser/MolParser-7M"
WILDMOL_FILE = "test_simple_10k/train-00000-of-00001.parquet"

# MoleculeNet CSVs as published by DeepChem (MIT).
BBBP_URL = "https://deepchemdata.s3.us-west-1.amazonaws.com/datasets/BBBP.csv"
ESOL_URL = "https://deepchemdata.s3.us-west-1.amazonaws.com/datasets/delaney-processed.csv"
BACE_URL = "https://deepchemdata.s3.us-west-1.amazonaws.com/datasets/bace.csv"
LIPO_URL = "https://deepchemdata.s3.us-west-1.amazonaws.com/datasets/Lipophilicity.csv"
TOX21_URL = "https://deepchemdata.s3.us-west-1.amazonaws.com/datasets/tox21.csv.gz"

# A within-dataset property contrast: NR-Aromatase is enzyme inhibition, SR-MMP is a cellular-stress
# physiology readout. Both are read cleanly by MIST-direct, unlike NR-AR, which sits at the floor
# and cannot separate the arms.
TOX21_ENDPOINTS = ("NR-Aromatase", "SR-MMP")


def tox21_task_name(endpoint: str) -> str:
    """The probe-task name for a Tox21 endpoint, e.g. `"NR-AR"` to `"tox21_nr_ar"`.

    Split filenames are built from this, so `load_tox21` and `PROBE_SOURCES` must derive it the
    same way or a task would look for a file the splitter never wrote.
    """
    return f"tox21_{endpoint.lower().replace('-', '_')}"


# Measured octanol/water logD at pH 7.4. Unlike ESOL, the file carries no model-output column.
LIPO_TARGET_COLUMN = "exp"

# BACE ships a binary inhibitor flag and the continuous pIC50 it was thresholded from, on the same
# molecules under one scaffold split. Probing both gives a second classification point beside BBBP
# and a second regression point beside ESOL, read on identical molecules.
BACE_TARGETS = ("class", "reg")

# MolParser captions are "<core><sep>" plus optional annotation tags describing abbreviations and
# R-groups. Only the core is a molecule.
EXTENDED_SMILES_SEPARATOR = "<sep>"

# The other solubility column, "ESOL predicted log solubility in mols per litre", is Delaney's own
# model's output. Probing against it would regress one model's predictions rather than measurement.
ESOL_TARGET_COLUMN = "measured log solubility in mols per litre"


@dataclass(frozen=True)
class Entry:
    """One evaluation molecule."""

    inchikey: str
    smiles: str
    label: float | None = None


@dataclass(frozen=True)
class EvalSet:
    """An evaluation set, with the coverage of its identity keys.

    Attributes:
        name: Short name used in the dedup report.
        entries: Rows that yielded an InChIKey.
        total_rows: Rows in the source file, including unkeyable ones.
        unkeyable: Rows that yielded no InChIKey.
    """

    name: str
    entries: tuple[Entry, ...]
    total_rows: int
    unkeyable: int

    @property
    def inchikeys(self) -> frozenset[str]:
        """The distinct identity keys in this set."""
        return frozenset(entry.inchikey for entry in self.entries)

    @property
    def coverage(self) -> float:
        """Fraction of source rows that yielded an InChIKey."""
        return len(self.entries) / self.total_rows if self.total_rows else 0.0

    def describe(self) -> str:
        """One-line coverage summary for the dedup report."""
        return (
            f"{self.name:<12} {len(self.inchikeys):>6,} unique keys  "
            f"from {len(self.entries):,}/{self.total_rows:,} rows ({self.coverage:.1%} keyable)"
        )


def _build(name: str, rows: Sequence[tuple[str, float | None]]) -> EvalSet:
    """Key a set of `(smiles, label)` rows, counting what could not be keyed."""
    entries: list[Entry] = []
    unkeyable = 0
    for smiles, label in rows:
        key = try_inchikey(smiles)
        if key is None:
            unkeyable += 1
            continue
        entries.append(Entry(inchikey=key, smiles=smiles, label=label))
    return EvalSet(name=name, entries=tuple(entries), total_rows=len(rows), unkeyable=unkeyable)


def load_bbbp(path: Path) -> EvalSet:
    """Load MoleculeNet BBBP (blood-brain barrier penetration, binary), labelled 1.0 for penetrant.

    About 11 of its ~2,050 SMILES are unparseable, a long-known defect in the published CSV. Counted
    as unkeyable rather than repaired, so the loss is visible in the coverage report instead of
    being silently patched.
    """
    with path.open(newline="", encoding="utf-8") as handle:
        rows = [(row["smiles"], float(row["p_np"])) for row in csv.DictReader(handle)]
    return _build("bbbp", rows)


def load_esol(path: Path) -> EvalSet:
    """Load MoleculeNet ESOL / Delaney, labelled with *measured* log aqueous solubility.

    Raises:
        ValueError: If the measured-solubility column is absent, meaning the file changed shape and
            the target may silently be Delaney's model output.
    """
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or ESOL_TARGET_COLUMN not in reader.fieldnames:
            raise ValueError(f"ESOL CSV has no {ESOL_TARGET_COLUMN!r} column; refusing to guess a target")
        rows = [(row["smiles"], float(row[ESOL_TARGET_COLUMN])) for row in reader]
    return _build("esol", rows)


def load_bace(path: Path, target: str) -> EvalSet:
    """Load MoleculeNet BACE (BACE-1 inhibition) under one of its two label forms.

    Rows are read in file order and unchanged between forms, so a deterministic scaffold split
    places both identically and the two probes score the same molecules under two objectives.

    Args:
        path: Path to `bace.csv`.
        target: `"class"` for the binary inhibitor label, or `"reg"` for the continuous `pIC50`.

    Returns:
        The eval set, named `bace_class` or `bace_reg`.

    Raises:
        ValueError: If `target` is not in `BACE_TARGETS`, or the expected column is absent.
    """
    if target not in BACE_TARGETS:
        raise ValueError(f"BACE target must be one of {BACE_TARGETS}, got {target!r}")
    column = "Class" if target == "class" else "pIC50"
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or column not in reader.fieldnames or "mol" not in reader.fieldnames:
            raise ValueError(f"BACE CSV has no {column!r} or 'mol' column; refusing to guess a target")
        rows = [(row["mol"], float(row[column])) for row in reader]
    return _build(f"bace_{target}", rows)


def load_lipophilicity(path: Path) -> EvalSet:
    """Load MoleculeNet Lipophilicity, labelled with measured octanol/water logD.

    Raises:
        ValueError: If the target or SMILES column is absent, meaning the file changed shape.
    """
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames or []
        if LIPO_TARGET_COLUMN not in fields or "smiles" not in fields:
            raise ValueError(f"Lipophilicity CSV has no {LIPO_TARGET_COLUMN!r} or 'smiles' column; refusing to guess")
        rows = [(row["smiles"], float(row[LIPO_TARGET_COLUMN])) for row in reader]
    return _build("lipo", rows)


def load_tox21(path: Path, endpoint: str) -> EvalSet:
    """Load one endpoint of MoleculeNet Tox21, labelled 1.0 for active.

    Tox21 is a 12-assay panel with sparse labels: a molecule carries a label only for the assays it
    was run in, so each endpoint is a different subset of the 7,831 molecules. Rows with no label
    for this endpoint are dropped, which is the standard single-task read.

    Args:
        path: Path to `tox21.csv.gz` (gzipped, as DeepChem publishes it).
        endpoint: The assay column, e.g. `"NR-AR"`.

    Returns:
        The eval set, named `tox21_<endpoint>` lowercased with hyphens as underscores.

    Raises:
        ValueError: If the endpoint or the SMILES column is absent.
    """
    with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames or []
        if endpoint not in fields or "smiles" not in fields:
            raise ValueError(f"Tox21 CSV has no {endpoint!r} or 'smiles' column; refusing to guess a target")
        # A blank cell means the molecule was not run in this assay, not that it is inactive.
        rows = [(row["smiles"], float(row[endpoint])) for row in reader if row[endpoint] != ""]
    return _build(tox21_task_name(endpoint), rows)


def core_smiles(caption: str) -> str:
    """Strip MolParser's extended-SMILES annotations down to the core molecule.

    Captions look like `CCO<sep>` or `*C1SC=NC=1<sep><a>0:<dum></a><r>0:R[20]</r>`.
    """
    return caption.split(EXTENDED_SMILES_SEPARATOR, 1)[0].strip()


@dataclass(frozen=True)
class ProbeSource:
    """Where a probe task's data comes from and how to read it.

    Attributes:
        filename: Basename under the raw-data directory. Two tasks may share one file.
        url: Where the downloader fetches it from.
        loader: Builds the `EvalSet`, with any per-task argument already bound.
    """

    filename: str
    url: str
    loader: Callable[[Path], EvalSet]


# The single registry behind every probe task: the downloader fetches from it, the splitter
# iterates it, and the probe loader reads through it. They must agree, because the committed splits
# carry identity keys only, so a task resolving to the wrong file would silently label molecules
# from another dataset. Adding a task means adding one entry here and nothing else.
PROBE_SOURCES: dict[str, ProbeSource] = {
    "bbbp": ProbeSource("BBBP.csv", BBBP_URL, load_bbbp),
    "esol": ProbeSource("delaney-processed.csv", ESOL_URL, load_esol),
    **{
        f"bace_{target}": ProbeSource("bace.csv", BACE_URL, partial(load_bace, target=target))
        for target in BACE_TARGETS
    },
    "lipo": ProbeSource("Lipophilicity.csv", LIPO_URL, load_lipophilicity),
    **{
        tox21_task_name(endpoint): ProbeSource("tox21.csv.gz", TOX21_URL, partial(load_tox21, endpoint=endpoint))
        for endpoint in TOX21_ENDPOINTS
    },
}


def probe_downloads() -> list[tuple[str, str]]:
    """The distinct `(url, filename)` pairs behind the probe tasks, in registry order.

    Deduplicated, since BACE's two label forms and Tox21's two endpoints each share one file.
    """
    seen: dict[str, str] = {}
    for source in PROBE_SOURCES.values():
        seen.setdefault(source.filename, source.url)
    return [(url, filename) for filename, url in seen.items()]


def load_probe_source(task: str, raw_dir: Path) -> EvalSet:
    """Load the source dataset backing a probe task, from the user's own copy under `raw_dir`.

    The labels are not redistributed with this repository, so they are read from the file the user
    downloaded. `data/MANIFEST.yaml` carries the URL and checksum for each.

    Raises:
        KeyError: If `task` is not a known probe task.
        FileNotFoundError: If the source file is not present, naming what to fetch.
    """
    source = PROBE_SOURCES[task]
    path = raw_dir / source.filename
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. The probe labels are not shipped with this repository; "
            f"run scripts/11_dedup_eval_sets.py to fetch the source datasets, or see data/MANIFEST.yaml."
        )
    return source.loader(path)


def load_wildmol(path: Path) -> EvalSet:
    """Load WildMol-10k from its MolParser parquet, unlabelled.

    **Evaluation only.** Non-commercial; must never reach a training set or be redistributed
    (invariant 2, PROVENANCE.md). Roughly 7% of rows carry wildcard atoms, yield no InChIKey, and
    are counted rather than hidden.
    """
    captions = pq.read_table(path, columns=["SMILES"]).column("SMILES").to_pylist()
    return _build("wildmol-10k", [(core_smiles(caption), None) for caption in captions])
