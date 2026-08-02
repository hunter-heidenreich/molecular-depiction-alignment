"""Canonical SMILES identity, and the derived encodings built from it.

One molecular identity keys every artifact: the canonical SMILES from `canonical_smiles`, and its
`inchikey`. It is what makes the image path and the MIST path refer to the same molecule
(invariant 1), and what the eval-leakage dedup compares on. `kekulized_smiles` is deliberately *not*
part of it: MIST's tokenizer input is kekulized, but that string is a derived encoding computed at
tokenization time, never a key.

Every function here except `try_inchikey` raises on input RDKit cannot parse. Returning `None` for a
bad molecule is how a bad molecule reaches a training set: the caller writes `if mol:` once, forgets
it elsewhere, and the row silently disappears or silently propagates.
"""

from rdkit import Chem
from rdkit.Chem.rdchem import KekulizeException, Mol


def parse(smiles: str) -> Mol:
    """Parse a SMILES string into an RDKit molecule.

    Raises:
        ValueError: If RDKit cannot parse the string.
    """
    mol = try_parse(smiles)
    if mol is None:
        raise ValueError(f"RDKit could not parse SMILES: {smiles!r}")
    return mol


def try_parse(smiles: str) -> Mol | None:
    """Parse a SMILES string, or None if RDKit cannot read it.

    For callers that treat an unparseable string as data rather than an error, such as the
    drug-like filter counting a rejection reason. Prefer `parse` everywhere else.
    """
    return Chem.MolFromSmiles(smiles)


def key_of(mol: Mol) -> str | None:
    """The InChIKey for an already-parsed molecule, or None if one cannot be derived.

    The mol-level primitive the string-level functions are built on, so a caller holding a parsed
    molecule does not pay a second parse to get its key. RDKit signals failure here by returning an
    empty string rather than raising, which is the detail this exists to keep in one place.
    """
    return Chem.MolToInchiKey(mol) or None


def can_kekulize(mol: Mol) -> bool:
    """Whether RDKit can kekulize an already-parsed molecule.

    Tested on a copy, so `mol` is left in its aromatic form. A molecule that fails here can be
    neither rendered by CDK nor tokenized for MIST, both of which want the Kekulized form.
    """
    try:
        Chem.Kekulize(Chem.Mol(mol))
    except KekulizeException:
        return False
    return True


def canonical_smiles(smiles: str) -> str:
    """Return the canonical SMILES for a molecule, the identity key every artifact is keyed on.

    Raises:
        ValueError: If RDKit cannot parse the string.
    """
    return Chem.MolToSmiles(parse(smiles))


def inchikey(smiles: str) -> str:
    """Return the 27-character InChIKey for a molecule.

    The dedup key for the eval-leakage report, preferred over canonical SMILES: a fixed-width hash,
    stable across RDKit builds in a way canonical SMILES output is not guaranteed to be.

    Raises:
        ValueError: If RDKit cannot parse the string or cannot derive a key.
    """
    key = key_of(parse(smiles))
    if key is None:
        raise ValueError(f"RDKit could not derive an InChIKey for SMILES: {smiles!r}")
    return key


def try_inchikey(smiles: str) -> str | None:
    """InChIKey for a molecule, or None if one cannot be derived.

    The exception to this module's raise-on-bad-input rule, for the eval sets, where failure is
    *expected*: MolParser's real subsets carry Markush structures with wildcard atoms (`*`), which
    RDKit parses happily but which have no InChIKey by construction.

    Callers must report how many rows returned None. Silently dropping unkeyable rows and declaring
    "zero overlap" over the remainder is the exact failure the dedup report is written to avoid.
    """
    mol = try_parse(smiles)
    return key_of(mol) if mol is not None else None


def kekulized_smiles(smiles: str) -> str:
    """Return the Kekulized SMILES for a molecule, the form MIST's tokenizer is fed.

    A *derived encoding*, never an identity: it must not key an artifact, nor be stored in place of
    `canonical_smiles`.

    Mirrors MIST's published recipe, `Chem.Kekulize(mol)` then `MolToSmiles(kekuleSmiles=True)`,
    including its omission of `clearAromaticFlags=True`. Setting the flag changes the emitted string
    for 6.7% of drug-like PubChem molecules: same molecule, different token stream. The divergence
    is molecule-dependent rather than a uniform offset. Same reasoning as invariant 3 on [CLS]
    pooling.

    Raises:
        ValueError: If RDKit cannot parse or cannot kekulize the molecule.
    """
    mol = parse(smiles)
    try:
        Chem.Kekulize(mol)
    except KekulizeException as exc:
        raise ValueError(f"RDKit could not kekulize SMILES: {smiles!r}") from exc
    return Chem.MolToSmiles(mol, kekuleSmiles=True)


def kekulization_conventions_agree(smiles: str) -> bool:
    """Whether both Kekulization conventions emit the same string.

    A diagnostic, not part of the contract: whether the tidier-looking alternative
    (`clearAromaticFlags=True`) would have produced the same token stream as `kekulized_smiles`.

    Raises:
        ValueError: If RDKit cannot parse or cannot kekulize the molecule.
    """
    mirrored = kekulized_smiles(smiles)

    alternative = parse(smiles)
    try:
        Chem.Kekulize(alternative, clearAromaticFlags=True)
    except KekulizeException as exc:
        raise ValueError(f"RDKit could not kekulize SMILES: {smiles!r}") from exc

    return mirrored == Chem.MolToSmiles(alternative, kekuleSmiles=True)
