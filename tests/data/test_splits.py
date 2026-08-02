"""Tests for scaffold splitting.

One invariant carries this module: no scaffold may appear in more than one split. A leak there
inflates the linear probe exactly the way a random split would, which is the reason scaffold
splitting exists, and nothing downstream reports it.
"""

import pytest
from rdkit import Chem

from mdalign.data.evalsets import Entry, EvalSet
from mdalign.data.splits import ACYCLIC, murcko_scaffold, scaffold_split, scaffolds_of

# Deliberately structured: several benzene-cored molecules, several pyridine-cored, a couple of
# fused systems, and some acyclic ones. The shared cores are what a leaky split would scatter across
# the boundary.
FAMILIES = {
    "benzene": ["Cc1ccccc1", "CCc1ccccc1", "CCCc1ccccc1", "Oc1ccccc1", "Nc1ccccc1", "Clc1ccccc1"],
    "pyridine": ["Cc1ccncc1", "CCc1ccncc1", "Oc1ccncc1", "Nc1ccncc1"],
    "naphthalene": ["Cc1ccc2ccccc2c1", "CCc1ccc2ccccc2c1"],
    "acyclic": ["CCCCO", "CCCCCO", "CCCCCCO"],
}


def build_set(name: str = "probe") -> EvalSet:
    entries = tuple(
        Entry(inchikey=f"KEY-{index}", smiles=smiles, label=float(index))
        for index, smiles in enumerate(smiles for family in FAMILIES.values() for smiles in family)
    )
    return EvalSet(name=name, entries=entries, total_rows=len(entries), unkeyable=0)


class TestMurckoScaffold:
    @pytest.mark.parametrize(
        ("smiles", "expected"),
        [
            pytest.param("Cc1ccccc1", "c1ccccc1", id="toluene-to-benzene"),
            pytest.param("CCc1ccccc1", "c1ccccc1", id="ethylbenzene-to-benzene"),
            pytest.param("Cc1ccncc1", "c1ccncc1", id="methylpyridine-to-pyridine"),
            pytest.param("CCCCO", ACYCLIC, id="acyclic-has-none"),
        ],
    )
    def test_strips_substituents_when_computing_core(self, smiles: str, expected: str):
        assert murcko_scaffold(smiles) == expected

    def test_analogues_share_a_scaffold(self):
        """The premise: a random split would separate these, a scaffold split cannot."""
        scaffolds = {murcko_scaffold(s) for s in FAMILIES["benzene"]}

        assert len(scaffolds) == 1

    def test_raises_when_smiles_is_unparseable(self):
        with pytest.raises(ValueError, match=r"could not parse SMILES"):
            murcko_scaffold("not a molecule")

    @pytest.mark.parametrize(
        "smiles",
        [
            pytest.param("CCOc1ccc(-c2n[nH]c(=S)n2N/N=C/C(Cl)=C/c2ccccc2)cc1", id="thiadiazole-hydrazone"),
            pytest.param("CC(C)NCCCNC(=O)C1=C/C=C\\C=C/C=C\\1", id="cyclooctatetraene-amide"),
            pytest.param("C=C(/C=c1/cc(NC(=O)c2ccc(F)cc2)nc/c1=C/C)/C(C=N)=C(/C)CN1CCCCC1", id="polyene-pyridine"),
        ],
    )
    def test_returns_a_scaffold_when_stripping_breaks_double_bond_stereo(self, smiles: str):
        """RDKit raises a bare RuntimeError on these, not a ValueError.

        Stripping sidechains removes the atoms a double bond's stereo was defined against, leaving
        the bond marked stereo with nothing to be stereo about, and RDKit fails a C++ pre-condition
        rather than raising something catchable by type.

        Found at 20K scale (4 of 19,993 molecules) after passing cleanly at 1k, so it would have
        crashed a later split rather than the development one. A scaffold split that dies partway
        through is no number rather than a wrong one, the better failure of the two, but still a
        build that stops.
        """
        scaffold = murcko_scaffold(smiles)

        assert scaffold
        assert Chem.MolFromSmiles(scaffold) is not None

    def test_stereo_fallback_does_not_change_ordinary_scaffolds(self):
        """The fix must only affect molecules that would otherwise crash.

        Scaffolds computed before it must be identical, or every split committed so far silently
        stops being reproducible.
        """
        for smiles, expected in (("Cc1ccccc1", "c1ccccc1"), ("C/C=C/c1ccccc1", "c1ccccc1")):
            assert murcko_scaffold(smiles) == expected


class TestScaffoldSplit:
    def test_no_scaffold_crosses_a_split_boundary(self):
        """The invariant the whole module exists for."""
        split = scaffold_split(build_set())

        train, valid, test = (scaffolds_of(part) for part in (split.train, split.valid, split.test))
        assert not train & valid
        assert not train & test
        assert not valid & test

    def test_every_molecule_is_placed_exactly_once(self):
        source = build_set()

        split = scaffold_split(source)

        assert split.total == len(source.entries)
        placed = [entry.inchikey for entry in split.train + split.valid + split.test]
        assert sorted(placed) == sorted(entry.inchikey for entry in source.entries)

    def test_a_molecule_with_two_scaffolds_lands_in_one_split(self):
        """A duplicate InChIKey can carry two SMILES with two Murcko scaffolds.

        BBBP's ZFXYFBGIUFBOJW is one xanthine written as two tautomers whose scaffolds differ.
        Placing each entry by its own scaffold would cross the boundary; deduping by molecule
        prevents it.
        """
        base = build_set().entries
        duplicate = (
            Entry(inchikey="DUP", smiles="Cc1ccccc1", label=1.0),
            Entry(inchikey="DUP", smiles="Cc1ccncc1", label=1.0),
        )
        entries = base + duplicate
        source = EvalSet(name="dup", entries=entries, total_rows=len(entries), unkeyable=0)

        split = scaffold_split(source)

        holding = [
            part_name
            for part_name, part in (("train", split.train), ("valid", split.valid), ("test", split.test))
            if "DUP" in {entry.inchikey for entry in part}
        ]
        assert len(holding) == 1
        assert split.total == len({entry.inchikey for entry in entries})

    def test_fractions_are_measured_against_the_deduplicated_set(self):
        """Duplicates must not inflate the denominator the caps are sized on.

        `total` counted `eval_set.entries`, which includes duplicate InChIKeys that the grouping
        loop then drops. Caps sized on the larger number let train run past its fraction and
        squeezed the held-out parts. It reached the committed splits: BBBP landed at 82.7% train
        against a requested 80%, and ESOL at 80.8%, those being the two sets carrying duplicates.

        Every entry here is its own scaffold, so packing is fine-grained enough that group size does
        not quantize the fraction.
        """
        rings = [f"C1{'C' * (size - 1)}1" for size in range(3, 23)]
        unique = tuple(Entry(inchikey=f"KEY-{index}", smiles=smiles, label=1.0) for index, smiles in enumerate(rings))
        duplicates = tuple(Entry(inchikey=entry.inchikey, smiles=entry.smiles, label=1.0) for entry in unique[:10])
        entries = unique + duplicates
        source = EvalSet(name="dup", entries=entries, total_rows=len(entries), unkeyable=0)

        split = scaffold_split(source, frac_train=0.8, frac_valid=0.1)

        placed = split.total
        assert placed == len({entry.inchikey for entry in entries})
        assert len(split.train) / placed <= 0.9
        assert split.test, "the held-out part must not be squeezed to nothing"

    def test_largest_scaffold_group_lands_in_train(self):
        """Common cores go to train; the rare tail is what gets held out."""
        split = scaffold_split(build_set())

        assert "c1ccccc1" in scaffolds_of(split.train)

    def test_split_is_deterministic_without_a_seed(self):
        first = scaffold_split(build_set())
        second = scaffold_split(build_set())

        assert [e.inchikey for e in first.test] == [e.inchikey for e in second.test]

    def test_partition_ignores_labels(self):
        """BACE's two forms differ only in label and must split identically.

        The classification and regression probes share molecules; if the label touched the partition
        they would score different held-out sets, and any arm difference between the forms would be
        a split artifact.
        """
        molecules = [(entry.inchikey, entry.smiles) for entry in build_set().entries]
        as_class = EvalSet(
            name="c",
            entries=tuple(Entry(key, smiles, label=1.0) for key, smiles in molecules),
            total_rows=len(molecules),
            unkeyable=0,
        )
        as_reg = EvalSet(
            name="r",
            entries=tuple(Entry(key, smiles, label=float(i)) for i, (key, smiles) in enumerate(molecules)),
            total_rows=len(molecules),
            unkeyable=0,
        )

        class_split = scaffold_split(as_class)
        reg_split = scaffold_split(as_reg)

        for part in ("train", "valid", "test"):
            assert [e.inchikey for e in getattr(class_split, part)] == [e.inchikey for e in getattr(reg_split, part)]

    def test_train_is_the_largest_part(self):
        split = scaffold_split(build_set(), frac_train=0.8, frac_valid=0.1)

        assert len(split.train) >= len(split.valid)
        assert len(split.train) >= len(split.test)

    @pytest.mark.parametrize(
        ("frac_train", "frac_valid"),
        [
            pytest.param(0.0, 0.1, id="zero-train"),
            pytest.param(1.0, 0.0, id="all-train"),
            pytest.param(0.9, 0.2, id="sums-above-one"),
            pytest.param(-0.1, 0.5, id="negative"),
        ],
    )
    def test_raises_when_fractions_are_not_a_partition(self, frac_train: float, frac_valid: float):
        with pytest.raises(ValueError, match=r"invalid split fractions"):
            scaffold_split(build_set(), frac_train=frac_train, frac_valid=frac_valid)

    def test_acyclic_molecules_stay_together(self):
        """They share the empty scaffold, so they cannot be separated."""
        split = scaffold_split(build_set())

        parts_holding_acyclic = [
            part for part in (split.train, split.valid, split.test) if ACYCLIC in scaffolds_of(part)
        ]
        assert len(parts_holding_acyclic) == 1

    def test_handles_a_set_where_every_molecule_is_unique(self):
        entries = tuple(
            Entry(inchikey=f"K{i}", smiles=s, label=0.0)
            for i, s in enumerate(["c1ccccc1", "c1ccncc1", "c1ccsc1", "c1ccoc1", "C1CCCCC1"])
        )
        source = EvalSet(name="tiny", entries=entries, total_rows=5, unkeyable=0)

        split = scaffold_split(source)

        assert split.total == 5
