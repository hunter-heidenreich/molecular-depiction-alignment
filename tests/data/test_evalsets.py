"""Tests for the evaluation-set loaders.

Two things here would corrupt results silently if wrong: parsing MolParser's extended-SMILES down to
the wrong structure, and probing ESOL against Delaney's own model output instead of the measured
values.
"""

import gzip
from pathlib import Path

import pytest

from mdalign.data.evalsets import (
    ESOL_TARGET_COLUMN,
    PROBE_SOURCES,
    core_smiles,
    load_bace,
    load_bbbp,
    load_esol,
    load_lipophilicity,
    load_probe_source,
    load_tox21,
    probe_downloads,
)
from mdalign.eval.probe import TASKS


class TestCoreSmiles:
    @pytest.mark.parametrize(
        ("caption", "expected"),
        [
            pytest.param("CCO<sep>", "CCO", id="plain"),
            pytest.param("*C1SC=NC=1<sep><a>0:<dum></a><r>0:R[20]</r>", "*C1SC=NC=1", id="markush-annotated"),
            pytest.param("CCO<sep><a>35:N</a>", "CCO", id="abbreviation-tag"),
            pytest.param("CCO", "CCO", id="no-separator"),
            pytest.param("  CCO  <sep>", "CCO", id="whitespace"),
        ],
    )
    def test_extracts_structure_when_caption_is_annotated(self, caption: str, expected: str):
        assert core_smiles(caption) == expected


class TestLoadBbbp:
    @pytest.fixture
    def path(self, tmp_path: Path) -> Path:
        csv_path = tmp_path / "BBBP.csv"
        csv_path.write_text(
            "num,name,p_np,smiles\n"
            "1,aspirin,1,CC(=O)Oc1ccccc1C(=O)O\n"
            "2,caffeine,0,Cn1cnc2c1c(=O)n(C)c(=O)n2C\n"
            "3,broken,1,not-a-molecule\n"
        )
        return csv_path

    def test_keys_parseable_rows_when_loaded(self, path: Path):
        loaded = load_bbbp(path)

        assert len(loaded.entries) == 2
        assert loaded.total_rows == 3

    def test_counts_unparseable_rows_rather_than_hiding_them(self, path: Path):
        """BBBP's broken SMILES are a known upstream defect, reported not repaired."""
        loaded = load_bbbp(path)

        assert loaded.unkeyable == 1
        assert loaded.coverage == pytest.approx(2 / 3)

    def test_labels_are_read_when_loaded(self, path: Path):
        labels = {entry.label for entry in load_bbbp(path).entries}

        assert labels == {0.0, 1.0}


class TestLoadEsol:
    @pytest.fixture
    def path(self, tmp_path: Path) -> Path:
        csv_path = tmp_path / "delaney.csv"
        csv_path.write_text(
            f"Compound ID,ESOL predicted log solubility in mols per litre,{ESOL_TARGET_COLUMN},smiles\n"
            "aspirin,-1.11,-2.22,CC(=O)Oc1ccccc1C(=O)O\n"
            "caffeine,-3.33,-4.44,Cn1cnc2c1c(=O)n(C)c(=O)n2C\n"
        )
        return csv_path

    def test_uses_measured_column_not_predicted(self, path: Path):
        """The predicted column is Delaney's own model output.

        Regressing against it would score a model against another model rather than against reality,
        and would look like a strong result.
        """
        labels = sorted(entry.label for entry in load_esol(path).entries if entry.label is not None)

        assert labels == [-4.44, -2.22]

    def test_raises_when_measured_column_is_missing(self, tmp_path: Path):
        csv_path = tmp_path / "changed.csv"
        csv_path.write_text("Compound ID,ESOL predicted log solubility in mols per litre,smiles\nx,-1.11,CCO\n")

        with pytest.raises(ValueError, match=r"refusing to guess a target"):
            load_esol(csv_path)


class TestLoadLipophilicity:
    @pytest.fixture
    def path(self, tmp_path: Path) -> Path:
        csv_path = tmp_path / "Lipophilicity.csv"
        csv_path.write_text(
            "CMPD_CHEMBLID,exp,smiles\nCHEMBL1,3.54,CC(=O)Oc1ccccc1C(=O)O\nCHEMBL2,-1.18,Cn1cnc2c1c(=O)n(C)c(=O)n2C\n"
        )
        return csv_path

    def test_reads_measured_logd(self, path: Path):
        labels = sorted(entry.label for entry in load_lipophilicity(path).entries if entry.label is not None)

        assert labels == [-1.18, 3.54]

    def test_names_the_set_lipo(self, path: Path):
        assert load_lipophilicity(path).name == "lipo"

    def test_raises_when_target_column_is_missing(self, tmp_path: Path):
        csv_path = tmp_path / "changed.csv"
        csv_path.write_text("CMPD_CHEMBLID,smiles\nCHEMBL1,CCO\n")

        with pytest.raises(ValueError, match=r"refusing to guess"):
            load_lipophilicity(csv_path)


class TestLoadTox21:
    @pytest.fixture
    def path(self, tmp_path: Path) -> Path:
        gz_path = tmp_path / "tox21.csv.gz"
        with gzip.open(gz_path, "wt", encoding="utf-8", newline="") as handle:
            handle.write(
                "NR-Aromatase,SR-MMP,mol_id,smiles\n"
                "1,,m1,CC(=O)Oc1ccccc1C(=O)O\n"
                "0,1,m2,Cn1cnc2c1c(=O)n(C)c(=O)n2C\n"
                ",0,m3,c1ccccc1\n"
            )
        return gz_path

    def test_reads_gzipped_endpoint_and_drops_unlabeled_rows(self, path: Path):
        """A blank cell means the assay was not run, not that it is inactive."""
        loaded = load_tox21(path, "NR-Aromatase")

        labels = sorted(entry.label for entry in loaded.entries if entry.label is not None)
        assert labels == [0.0, 1.0]

    def test_endpoints_select_different_subsets(self, path: Path):
        """Each endpoint labels a different subset, so the two probes differ."""
        assert len(load_tox21(path, "NR-Aromatase").entries) == 2
        assert len(load_tox21(path, "SR-MMP").entries) == 2

    def test_name_normalizes_the_endpoint(self, path: Path):
        assert load_tox21(path, "NR-Aromatase").name == "tox21_nr_aromatase"
        assert load_tox21(path, "SR-MMP").name == "tox21_sr_mmp"

    def test_raises_when_endpoint_is_absent(self, path: Path):
        with pytest.raises(ValueError, match=r"refusing to guess a target"):
            load_tox21(path, "NR-ER")


class TestLoadBace:
    @pytest.fixture
    def path(self, tmp_path: Path) -> Path:
        csv_path = tmp_path / "bace.csv"
        csv_path.write_text(
            "mol,CID,Class,Model,pIC50\nCC(=O)Oc1ccccc1C(=O)O,1,1,Train,7.5\nCn1cnc2c1c(=O)n(C)c(=O)n2C,2,0,Test,4.2\n"
        )
        return csv_path

    def test_reads_binary_label_for_the_class_form(self, path: Path):
        labels = sorted(entry.label for entry in load_bace(path, "class").entries if entry.label is not None)

        assert labels == [0.0, 1.0]

    def test_reads_continuous_label_for_the_reg_form(self, path: Path):
        labels = sorted(entry.label for entry in load_bace(path, "reg").entries if entry.label is not None)

        assert labels == [4.2, 7.5]

    def test_names_carry_the_target_form(self, path: Path):
        assert load_bace(path, "class").name == "bace_class"
        assert load_bace(path, "reg").name == "bace_reg"

    def test_both_forms_cover_the_same_molecules(self, path: Path):
        """The two probes must score the same molecules, differing only in label."""
        assert load_bace(path, "class").inchikeys == load_bace(path, "reg").inchikeys

    def test_raises_on_an_unknown_target(self, path: Path):
        with pytest.raises(ValueError, match=r"BACE target must be one of"):
            load_bace(path, "regression")

    def test_raises_when_the_label_column_is_missing(self, tmp_path: Path):
        """A changed file shape must fail loudly, not silently target the wrong column."""
        csv_path = tmp_path / "changed.csv"
        csv_path.write_text("mol,CID,Model\nCCO,1,Train\n")

        with pytest.raises(ValueError, match=r"refusing to guess a target"):
            load_bace(csv_path, "class")


class TestProbeSources:
    """The registry that maps a probe task to its file and loader.

    Its own comment says a disagreement here "would silently label a molecule from the wrong
    dataset", which is exactly the failure that produces a plausible wrong number rather than a
    crash: the committed splits carry keys only, so a task pointed at the wrong file joins labels
    that parse fine and mean nothing.
    """

    def test_every_probe_task_has_a_source(self):
        assert set(PROBE_SOURCES) == set(TASKS)

    @pytest.mark.parametrize(
        ("task", "filename"),
        [
            ("bbbp", "BBBP.csv"),
            ("esol", "delaney-processed.csv"),
            ("bace_class", "bace.csv"),
            ("bace_reg", "bace.csv"),
            ("lipo", "Lipophilicity.csv"),
            ("tox21_nr_aromatase", "tox21.csv.gz"),
            ("tox21_sr_mmp", "tox21.csv.gz"),
        ],
    )
    def test_task_resolves_to_its_own_dataset(self, task: str, filename: str):
        assert PROBE_SOURCES[task].filename == filename
        assert PROBE_SOURCES[task].url.endswith(filename)

    def test_downloads_are_deduplicated_by_filename(self):
        """Seven tasks, five files: BACE's two forms and Tox21's two endpoints each share one."""
        downloads = probe_downloads()

        assert len(downloads) == 5
        assert len({filename for _, filename in downloads}) == 5

    def test_missing_source_names_what_to_fetch(self, tmp_path: Path):
        with pytest.raises(FileNotFoundError, match=r"not shipped with this repository"):
            load_probe_source("bbbp", tmp_path)
