"""Tests for the training-set inclusion filter.

Every rejection here shapes the training distribution, so the tests are written against the *reason*
rather than a bare boolean. A filter that rejects the right molecule for the wrong reason reports a
misleading funnel, and the funnel is what the sampling decision record is built from.
"""

import pytest

from mdalign_chem.filters import DruglikeFilter, FilterCounts


@pytest.fixture
def filt() -> DruglikeFilter:
    return DruglikeFilter()


class TestDruglikeFilter:
    @pytest.mark.parametrize(
        "smiles",
        [
            pytest.param("CC(=O)Oc1ccccc1C(=O)O", id="aspirin"),
            pytest.param("Cn1cnc2c1c(=O)n(C)c(=O)n2C", id="caffeine"),
            pytest.param("CN1CCC[C@H]1c1cccnc1", id="nicotine-stereo"),
            pytest.param("CC(C)Cc1ccc(cc1)C(C)C(=O)O", id="ibuprofen"),
            pytest.param("CC1(C)SC2C(NC(=O)Cc3ccccc3)C(=O)N2C1C(=O)O", id="penicillin-sulfur"),
            pytest.param("Clc1ccccc1C1=NCC(=O)Nc2ccc(Cl)cc12", id="halogenated"),
        ],
    )
    def test_accepts_when_molecule_is_druglike(self, filt: DruglikeFilter, smiles: str):
        assert filt.reject_reason(smiles) is None

    @pytest.mark.parametrize(
        ("smiles", "reason"),
        [
            pytest.param("CCO.[Na+]", "multi_component", id="salt"),
            pytest.param("CCO.CCN", "multi_component", id="mixture"),
            pytest.param("not a molecule", "unparseable", id="garbage"),
            pytest.param("CCO", "too_small", id="ethanol-3-heavy-atoms"),
            pytest.param("C", "too_small", id="methane"),
            # Both of these are sized past min_heavy_atoms on purpose, so the reason they trip is
            # the element check and not the size check.
            pytest.param("CCCCC[Fe]", "disallowed_element", id="organoiron"),
            pytest.param("OP(=O)(O)OP(=O)(O)O", "no_carbon", id="pyrophosphate"),
            pytest.param("C" * 100, "too_large", id="c100-chain"),
        ],
    )
    def test_rejects_with_reason_when_molecule_is_unsuitable(self, filt: DruglikeFilter, smiles: str, reason: str):
        assert filt.reject_reason(smiles) == reason

    def test_multi_component_checked_before_parse_when_smiles_is_both(self, filt: DruglikeFilter):
        """Ordering matters for the funnel, not just for speed.

        Salts are the largest rejection class in PubChem. Attributed to a later reason, the funnel
        would misreport where the input actually goes.
        """
        assert filt.reject_reason("CCO.[Na+]") == "multi_component"

    def test_boundaries_are_inclusive_when_at_heavy_atom_limits(self):
        narrow = DruglikeFilter(min_heavy_atoms=3, max_heavy_atoms=3)

        assert narrow.reject_reason("CCO") is None
        assert narrow.reject_reason("CCCO") == "too_large"
        assert narrow.reject_reason("CC") == "too_small"

    def test_accepts_is_consistent_with_reject_reason(self, filt: DruglikeFilter):
        assert filt.accepts("CC(=O)Oc1ccccc1C(=O)O")
        assert not filt.accepts("CCO.[Na+]")

    def test_filter_is_hashable_when_constructed(self, filt: DruglikeFilter):
        """Frozen so it can be shared across worker processes without copying."""
        assert hash(filt) == hash(DruglikeFilter())


class TestFilterCounts:
    def test_tallies_by_reason_when_decisions_recorded(self):
        counts = FilterCounts()

        counts.record(None)
        counts.record("multi_component")
        counts.record("multi_component")
        counts.record("too_small")

        assert counts.accepted == 1
        assert counts.seen == 4
        assert counts.rejected["multi_component"] == 2

    def test_summary_reports_nothing_when_empty(self):
        assert FilterCounts().summary() == "nothing examined"

    def test_summary_names_the_largest_rejection_first(self):
        counts = FilterCounts()
        counts.record("too_small")
        for _ in range(5):
            counts.record("multi_component")

        first_rejection_line = counts.summary().splitlines()[1]
        assert "multi_component" in first_rejection_line
