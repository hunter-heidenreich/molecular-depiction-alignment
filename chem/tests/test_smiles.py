"""Tests for the canonical SMILES identity contract.

The property that matters most is that kekulization does not change molecular identity. MIST is fed
Kekulized SMILES while every artifact is keyed by canonical SMILES, so if those two ever drifted
apart the text tower would be embedding a different molecule than the one the image depicts, with
nothing downstream reporting an error.
"""

import pytest
from rdkit import Chem

from mdalign_chem.smiles import (
    can_kekulize,
    canonical_smiles,
    inchikey,
    kekulized_smiles,
    key_of,
    parse,
    try_parse,
)

# Chosen to exercise aromaticity, since that is what kekulization rewrites. Aromatic rings (benzene,
# pyridine), fused systems (naphthalene, caffeine), a molecule with no ring at all (ethanol), and
# one with both (aspirin).
AROMATIC_PANEL = [
    pytest.param("c1ccccc1", id="benzene"),
    pytest.param("c1ccncc1", id="pyridine"),
    pytest.param("c1ccc2ccccc2c1", id="naphthalene"),
    pytest.param("Cn1cnc2c1c(=O)n(C)c(=O)n2C", id="caffeine"),
    pytest.param("CC(=O)Oc1ccccc1C(=O)O", id="aspirin"),
    pytest.param("CCO", id="ethanol"),
    pytest.param("C[C@H](N)C(=O)O", id="l-alanine-stereo"),
]


class TestCanonicalSmiles:
    @pytest.mark.parametrize(
        ("written", "equivalent"),
        [
            pytest.param("c1ccccc1", "C1=CC=CC=C1", id="aromatic-vs-kekule"),
            pytest.param("CCO", "OCC", id="reversed-traversal"),
            pytest.param("C(C)O", "CCO", id="branch-notation"),
        ],
    )
    def test_same_output_when_inputs_describe_one_molecule(self, written: str, equivalent: str):
        assert canonical_smiles(written) == canonical_smiles(equivalent)

    @pytest.mark.parametrize("smiles", AROMATIC_PANEL)
    def test_output_unchanged_when_applied_twice(self, smiles: str):
        once = canonical_smiles(smiles)

        assert canonical_smiles(once) == once

    def test_raises_when_smiles_is_unparseable(self):
        with pytest.raises(ValueError, match=r"could not parse SMILES"):
            canonical_smiles("not a molecule")


class TestKekulizedSmiles:
    @pytest.mark.parametrize("smiles", AROMATIC_PANEL)
    def test_identity_preserved_when_molecule_is_kekulized(self, smiles: str):
        """The contract the whole two-tower setup rests on.

        Kekulization changes the string but must not change the molecule, so the kekulized form has
        to round-trip to the same InChIKey as its canonical form. If this ever fails, MIST is
        reading a different molecule than the one being depicted.
        """
        kekulized = kekulized_smiles(smiles)

        assert inchikey(kekulized) == inchikey(smiles)
        assert canonical_smiles(kekulized) == canonical_smiles(smiles)

    @pytest.mark.parametrize("smiles", AROMATIC_PANEL)
    def test_no_aromatic_atoms_written_when_kekulized(self, smiles: str):
        """Aromatic flags are cleared, so the output uses explicit bond orders.

        Guards against a partially-kekulized string, which would put two bond conventions into the
        same token stream that MIST was trained on one of.

        Read back with `sanitize=False` deliberately: sanitization re-perceives aromaticity, so a
        sanitized re-parse would report aromatic atoms for a correctly kekulized string and assert
        nothing. Unsanitized, the flags reflect what the string itself spells.
        """
        kekulized = kekulized_smiles(smiles)

        as_written = Chem.MolFromSmiles(kekulized, sanitize=False)
        assert [atom.GetSymbol() for atom in as_written.GetAtoms() if atom.GetIsAromatic()] == []

    @pytest.mark.parametrize(
        ("smiles", "expected"),
        [
            pytest.param("Cn1cnc2c1c(=O)n(C)c(=O)n2C", "CN1C(=O)C2=C(N=CN2C)N(C)C1=O", id="caffeine"),
            pytest.param("c1ccccc1", "C1=CC=CC=C1", id="benzene"),
            pytest.param("CC(=O)Oc1ccccc1C(=O)O", "CC(=O)OC1=CC=CC=C1C(=O)O", id="aspirin"),
        ],
    )
    def test_matches_upstream_recipe_when_molecule_is_aromatic(self, smiles: str, expected: str):
        """Pins the exact strings MIST's own demo code produces.

        These are golden values, deliberately. Adding `clearAromaticFlags=True` to
        `kekulized_smiles` looks like a tidy-up and passes every other test in this file, but it
        moves the affected molecules away from MIST's reference implementation by more than adenine
        sits from guanine.

        Caffeine is the case that catches it. Benzene and aspirin are unaffected and are kept as
        controls: the divergence is *rare* (1 of 37 on a panel deliberately stocked with fused
        heteroaromatics) and follows no obvious structural rule, which is why this is a pinned
        golden value rather than a property test. There is no cheap predicate for "molecules this
        would break", so the guard has to be the one molecule known to catch it.
        """
        assert kekulized_smiles(smiles) == expected

    def test_differs_from_canonical_when_molecule_is_aromatic(self):
        """Confirms the panel is actually exercising kekulization, not a no-op."""
        assert kekulized_smiles("c1ccccc1") != canonical_smiles("c1ccccc1")

    def test_raises_when_smiles_is_unparseable(self):
        with pytest.raises(ValueError, match=r"could not parse SMILES"):
            kekulized_smiles("not a molecule")


class TestInchikey:
    @pytest.mark.parametrize("smiles", AROMATIC_PANEL)
    def test_key_is_standard_length_when_molecule_is_valid(self, smiles: str):
        key = inchikey(smiles)

        assert len(key) == 27
        assert key.count("-") == 2

    def test_keys_differ_when_stereochemistry_differs(self):
        """Stereoisomers must not collide, or dedup would drop real molecules."""
        assert inchikey("C[C@H](N)C(=O)O") != inchikey("C[C@@H](N)C(=O)O")

    def test_raises_when_smiles_is_unparseable(self):
        with pytest.raises(ValueError, match=r"could not parse SMILES"):
            inchikey("not a molecule")


class TestMolLevelPrimitives:
    """The mol-taking forms callers use when they already hold a parsed molecule.

    They exist so a hot loop pays one parse rather than one per check, which is why every one of
    them must agree exactly with the string-level function built on top of it.
    """

    @pytest.mark.parametrize("smiles", AROMATIC_PANEL)
    def test_key_of_agrees_with_inchikey_when_molecule_is_valid(self, smiles: str):
        assert key_of(parse(smiles)) == inchikey(smiles)

    @pytest.mark.parametrize(
        "smiles",
        [
            pytest.param("*C1SC=NC=1", id="markush-ring"),
            pytest.param("[*]CC", id="wildcard-substituent"),
        ],
    )
    def test_key_of_is_none_when_molecule_has_a_wildcard_atom(self, smiles: str):
        """RDKit signals this by returning an empty string rather than raising."""
        assert key_of(parse(smiles)) is None

    def test_try_parse_is_none_when_smiles_is_unparseable(self):
        assert try_parse("not a molecule") is None

    @pytest.mark.parametrize("smiles", AROMATIC_PANEL)
    def test_try_parse_matches_parse_when_smiles_is_valid(self, smiles: str):
        assert Chem.MolToSmiles(try_parse(smiles)) == Chem.MolToSmiles(parse(smiles))

    @pytest.mark.parametrize("smiles", AROMATIC_PANEL)
    def test_can_kekulize_agrees_with_kekulized_smiles_when_molecule_is_valid(self, smiles: str):
        mol = parse(smiles)

        assert can_kekulize(mol) is True
        kekulized_smiles(smiles)  # the string form must not raise where the probe says it will not

    @pytest.mark.parametrize("smiles", ["c1ccccc1", "c1ccncc1", "Cn1cnc2c1c(=O)n(C)c(=O)n2C"])
    def test_bond_orders_are_unchanged_when_can_kekulize_is_called(self, smiles: str):
        """It probes on a copy, so a caller can keep using the aromatic form afterwards.

        Asserted on bond types rather than on the round-tripped SMILES: `MolToSmiles` re-perceives
        aromaticity, so it prints `c1ccccc1` whether or not the molecule was kekulized in place,
        and a test written that way passes even with the defensive copy removed.
        """
        mol = parse(smiles)
        before = [bond.GetBondType() for bond in mol.GetBonds()]
        assert Chem.BondType.AROMATIC in before

        can_kekulize(mol)

        assert [bond.GetBondType() for bond in mol.GetBonds()] == before
