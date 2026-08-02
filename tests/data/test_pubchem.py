"""Tests for PubChem sampling.

The property worth protecting is that the two-stage sample is still *uniform*. Sampling cheaply into
a pool and then filtering expensively is a throughput optimization, and a positional bias in it
would quietly over-represent low CIDs (older, more-studied chemistry) with nothing downstream
reporting a problem.
"""

import gzip
from pathlib import Path

import pytest

from mdalign.data.pubchem import (
    Molecule,
    iter_cid_smiles,
    read_molecules,
    sample,
    write_molecules,
)

# Real drug-like molecules, all of which pass DruglikeFilter, so the tests exercise sampling rather
# than filtering.
ACCEPTABLE = [
    "CC(=O)Oc1ccccc1C(=O)O",
    "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
    "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
    "CC(=O)Nc1ccc(O)cc1",
    "CN1CCC[C@H]1c1cccnc1",
    "OC(=O)c1ccccc1O",
    "CC(C)NCC(O)COc1cccc2ccccc12",
    "CCN(CC)CCNC(=O)c1ccc(N)cc1OC",
]


@pytest.fixture
def source(tmp_path: Path) -> Path:
    """A gzipped CID-SMILES file shaped like PubChem's, with junk mixed in."""
    path = tmp_path / "CID-SMILES.gz"
    lines = []
    for index in range(200):
        smiles = ACCEPTABLE[index % len(ACCEPTABLE)]
        lines.append(f"{index}\t{smiles}")
        # Salts and tiny molecules, which the cheap filter must reject.
        lines.append(f"{index + 10000}\t{smiles}.[Na+]")
        lines.append(f"{index + 20000}\tCCO")
    path.write_bytes(gzip.compress(("\n".join(lines) + "\n").encode()))
    return path


class TestIterCidSmiles:
    def test_yields_pairs_when_file_is_well_formed(self, source: Path):
        rows = list(iter_cid_smiles(source))

        assert len(rows) == 600
        assert rows[0] == ("0", "CC(=O)Oc1ccccc1C(=O)O")

    def test_skips_rows_when_smiles_is_missing(self, tmp_path: Path):
        path = tmp_path / "partial.gz"
        path.write_bytes(gzip.compress(b"1\tCCO\n2\t\n3\n4\tCCCO\n"))

        assert [cid for cid, _ in iter_cid_smiles(path)] == ["1", "4"]


class TestSample:
    def test_returns_requested_count_when_enough_pass(self, source: Path):
        result = sample(iter_cid_smiles(source), count=20, seed=0)

        assert len(result.molecules) == 20

    def test_rejects_salts_and_small_molecules_in_cheap_stage(self, source: Path):
        result = sample(iter_cid_smiles(source), count=20, seed=0)

        assert result.scanned == 600
        assert result.cheap.rejected["multi_component"] == 200
        # Ethanol is 3 characters, under the cheap length guard, so it never reaches a parse. Only
        # the 200 real drug-like rows survive stage one.
        assert result.cheap.rejected["too_small"] == 200
        assert result.cheap.accepted == 200

    def test_identity_is_computed_when_molecule_sampled(self, source: Path):
        result = sample(iter_cid_smiles(source), count=5, seed=0)

        for molecule in result.molecules:
            assert len(molecule.inchikey) == 27
            assert molecule.canonical_smiles

    def test_same_seed_gives_same_sample(self, source: Path):
        first = sample(iter_cid_smiles(source), count=15, seed=7)
        second = sample(iter_cid_smiles(source), count=15, seed=7)

        assert [m.cid for m in first.molecules] == [m.cid for m in second.molecules]

    def test_different_seed_gives_different_sample(self, source: Path):
        first = sample(iter_cid_smiles(source), count=15, seed=1)
        second = sample(iter_cid_smiles(source), count=15, seed=2)

        assert [m.cid for m in first.molecules] != [m.cid for m in second.molecules]

    def test_sample_is_not_biased_toward_early_rows(self, source: Path):
        """The property the two-stage design could plausibly break.

        With a pool smaller than the number of eligible rows, a naive implementation returns only
        the first `pool_size` molecules. Averaged over seeds, sampled CIDs should straddle the whole
        0-199 range rather than cluster at the start.
        """
        selected = [
            int(molecule.cid)
            for seed in range(12)
            for molecule in sample(iter_cid_smiles(source), count=10, oversample=2, seed=seed).molecules
        ]

        assert max(selected) > 150
        assert sum(cid > 100 for cid in selected) > len(selected) * 0.25

    def test_stops_early_when_limit_scan_given(self, source: Path):
        result = sample(iter_cid_smiles(source), count=5, seed=0, limit_scan=30)

        assert result.scanned == 30

    def test_counts_kekulization_divergence_when_sampling(self, source: Path):
        """Caffeine is the known divergent case and is in the panel."""
        result = sample(iter_cid_smiles(source), count=40, seed=0)

        assert result.kekulization_divergent > 0

    def test_returns_short_when_pool_cannot_satisfy_count(self, source: Path):
        result = sample(iter_cid_smiles(source), count=500, seed=0)

        assert len(result.molecules) < 500


class TestRoundTrip:
    def test_molecules_survive_write_then_read(self, tmp_path: Path):
        molecules = [
            Molecule(cid="1", canonical_smiles="CCO", inchikey="LFQSCWFLJHTTHZ-UHFFFAOYSA-N"),
            Molecule(cid="2", canonical_smiles="CCCO", inchikey="BDERNNFJNOPAEC-UHFFFAOYSA-N"),
        ]
        path = tmp_path / "molecules.csv"

        write_molecules(molecules, path)

        assert read_molecules(path) == sorted(molecules, key=lambda m: m.inchikey)

    def test_output_is_byte_stable_when_input_order_differs(self, tmp_path: Path):
        """Sorted output makes the artifact diffable across runs."""
        molecules = [
            Molecule(cid="1", canonical_smiles="CCO", inchikey="LFQSCWFLJHTTHZ-UHFFFAOYSA-N"),
            Molecule(cid="2", canonical_smiles="CCCO", inchikey="BDERNNFJNOPAEC-UHFFFAOYSA-N"),
        ]
        first, second = tmp_path / "a.csv", tmp_path / "b.csv"

        write_molecules(molecules, first)
        write_molecules(list(reversed(molecules)), second)

        assert first.read_bytes() == second.read_bytes()
