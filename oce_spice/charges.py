"""Charge extraction for SPICE 2.0 — needed for the Madelung-feature ablation.

Two sources of per-atom charge:

  1. MBIS partial charges (mbis_charges dataset) when the SPICE record
     stores them.  These are per-conformer (n_conf, n_atoms) since MBIS
     partitioning depends on the geometry.
  2. Formal charges parsed from the canonical SMILES with atom maps
     when MBIS is absent (e.g. ion-pair dimers in DES370K such as
     C#C.[Na+] do not have mbis_charges).  These are static per parent.

The two are *not* on the same scale: MBIS gives fractional charges
that often integrate to less than the total ionic charge of an
ion-pair dimer because some density is shared.  For a Madelung feature
intended as a single regression column, we use formal charges
exclusively when the parent has any non-zero formal charge (ionic
parents) and zero charges otherwise.  This keeps the feature
mathematically consistent across the dataset and isolates the effect
that this letter actually argues about: long-range Coulomb that is
absent from the LCAO σ-bonding form.
"""
from __future__ import annotations

import numpy as np
from rdkit import Chem


def formal_charges_from_smiles(smi: str, expected_Z: list[int]
                                 ) -> np.ndarray | None:
    """Parse a SPICE SMILES (with atom maps) and return formal charges
    aligned to the SPICE atomic_numbers ordering.

    SPICE canonical SMILES carry atom-map labels [X:i] where i is
    1..N_atoms in SPICE order.  Returns None if the alignment fails
    (rare; logged by the caller).
    """
    params = Chem.SmilesParserParams()
    params.removeHs = False
    mol = Chem.MolFromSmiles(smi, params)
    if mol is None:
        return None
    by_map: dict[int, tuple[int, int]] = {}
    for atom in mol.GetAtoms():
        m = atom.GetAtomMapNum()
        if m == 0:
            return None
        by_map[m] = (atom.GetAtomicNum(), atom.GetFormalCharge())
    n = len(expected_Z)
    if sorted(by_map.keys()) != list(range(1, n + 1)):
        return None
    aligned_Z = [by_map[i + 1][0] for i in range(n)]
    if aligned_Z != list(expected_Z):
        return None
    return np.array([by_map[i + 1][1] for i in range(n)], dtype=float)


def parent_total_formal_charge(smi: str) -> int:
    """Sum of formal charges of a SMILES (counts ions both ways)."""
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return 0
    return sum(int(a.GetFormalCharge()) for a in mol.GetAtoms())
