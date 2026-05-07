"""Convert SPICE molecules to the OCE dataset format and cache as JSON.

A SPICE molecule has many conformers (10-100+ for small mol, ~1k for some
larger systems).  We treat each (molecule, conformer) pair as an
independent training example.  The training target is the per-atom DFT
energy (already in eV after loader conversion).

Caching:
    data/spice/dipeptides_subset.json — list of SpiceConformer dicts
                                         with elements, positions, energy
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.data import chemical_symbols

from oce_spice.loader import (load_subset_metadata, list_subsets,
                                        SpiceMolecule)


REPO = Path(__file__).resolve().parents[2]
SPICE_HDF5 = REPO / "data" / "spice" / "SPICE-2.0.1.hdf5"


@dataclass
class SpiceConformer:
    """A single (molecule, conformer) snapshot ready for OCE training."""
    name: str                  # "<mol_name>__<conf_idx>"
    parent: str                # mol_name
    subset: str
    smiles: str
    elements: list[str]
    positions: list[list[float]]   # in Å
    n_atoms: int
    energy_eV: float           # total DFT (ωB97M-D3BJ/def2-TZVPPD)
    energy_per_atom: float
    formation_eV: float | None # if available
    formation_per_atom: float | None
    conformer_idx: int


def conformer_to_atoms(c: SpiceConformer) -> Atoms:
    return Atoms(symbols=c.elements, positions=c.positions, pbc=False)


def build_dataset_from_subset(
        subset_substring: str = "Dipeptides",
        cache_name: str | None = None,
        max_molecules: int | None = 200,
        max_conformers_per_mol: int = 10) -> list[SpiceConformer]:
    """Extract a subset of SPICE molecules + cache as JSON.

    `subset_substring` matches against the SPICE 'subset' attribute
    (e.g., "Dipeptides", "Solvated Amino Acids", "PubChem", "DES").
    """
    cache = REPO / "data" / "spice" / (
        cache_name or f"subset_{subset_substring.lower().replace(' ', '_')}.json")
    if cache.exists():
        raw = json.loads(cache.read_text())
        return [SpiceConformer(**c) for c in raw]

    print(f"Loading subset '{subset_substring}' from {SPICE_HDF5.name} ...")
    t0 = time.perf_counter()
    mols = load_subset_metadata(
        SPICE_HDF5, subset_name=subset_substring,
        max_molecules=max_molecules,
        max_conformers_per_mol=max_conformers_per_mol)
    print(f"  loaded {len(mols)} molecules in {time.perf_counter()-t0:.1f}s")

    confs: list[SpiceConformer] = []
    for m in mols:
        elements = [chemical_symbols[int(z)] for z in m.atomic_numbers]
        for ci in range(m.n_conformers):
            E = float(m.energies_eV[ci])
            form = (float(m.formation_eV[ci])
                    if m.formation_eV is not None else None)
            confs.append(SpiceConformer(
                name=f"{m.name}__c{ci}",
                parent=m.name,
                subset=m.subset,
                smiles=m.smiles,
                elements=elements,
                positions=m.positions_A[ci].tolist(),
                n_atoms=m.n_atoms,
                energy_eV=E,
                energy_per_atom=E / m.n_atoms,
                formation_eV=form,
                formation_per_atom=(form / m.n_atoms) if form is not None
                                     else None,
                conformer_idx=ci,
            ))
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps([asdict(c) for c in confs], indent=2))
    print(f"  cached {len(confs)} conformers → {cache}")
    return confs


def load_spice_dataset(cache_path: str | Path) -> list[SpiceConformer]:
    raw = json.loads(Path(cache_path).read_text())
    return [SpiceConformer(**c) for c in raw]


if __name__ == "__main__":
    """Smoke test: list subsets, build a small dipeptide dataset.

    Run AFTER the full HDF5 has finished downloading.
    """
    if not SPICE_HDF5.exists():
        print(f"SPICE HDF5 not yet at {SPICE_HDF5}")
        exit(1)

    print("Listing SPICE subsets ...")
    subs = list_subsets(SPICE_HDF5)
    print(f"\nSubsets found: {len(subs)}")
    for name, mols in sorted(subs.items(),
                              key=lambda kv: -len(kv[1])):
        print(f"  {len(mols):>6d}  {name[:80]}")
