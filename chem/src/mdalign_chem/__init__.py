"""The molecular identity contract.

Shared by the training stack (`mdalign`) and the depiction generator (`mdalign-generation`), which
cannot import each other: one needs NumPy 2 for torch, the other NumPy 1 for RanDepict.

Both sides must agree on what molecule they are talking about: the render path and the MIST path key
on the same canonical SMILES and InChIKey (invariant 1), and the eval-leakage dedup compares on that
key. Two copies of these functions in one tree is exactly the drift the invariant is written to
prevent, so there is one copy and both projects depend on it by path.
"""

from mdalign_chem.filters import DruglikeFilter, FilterCounts
from mdalign_chem.smiles import (
    can_kekulize,
    canonical_smiles,
    inchikey,
    kekulization_conventions_agree,
    kekulized_smiles,
    key_of,
    parse,
    try_inchikey,
    try_parse,
)

__all__ = [
    "DruglikeFilter",
    "FilterCounts",
    "can_kekulize",
    "canonical_smiles",
    "inchikey",
    "kekulization_conventions_agree",
    "kekulized_smiles",
    "key_of",
    "parse",
    "try_inchikey",
    "try_parse",
]
