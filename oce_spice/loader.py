"""HDF5 loader for SPICE 2.0.1.

The SPICE dataset is a single ~37 GB HDF5 file with one group per
molecule.  Each group has these standard datasets (units in parentheses):

    smiles                  — canonical SMILES (str)
    subset                  — which subset the molecule belongs to (str)
    atomic_numbers          — Z per atom (int, n_atoms)
    conformations           — positions for each conformer (Bohr,
                              n_conformers × n_atoms × 3)
    formation_energy        — formation energy (Hartree, n_conformers)
    dft_total_energy        — total DFT energy (Hartree, n_conformers)
    dft_total_gradient      — gradient (Hartree/Bohr, n_conformers × n_atoms × 3)
    mbis_charges            — MBIS partial charges
    ...

The "subset" attribute classifies molecules into:
    "SPICE Dipeptides Single Points Dataset v1.3"
    "SPICE PubChem Set 1 Single Points Dataset v1.3"
    "SPICE DES Monomers Single Points Dataset v1.1"
    "SPICE DES370K Single Points Dataset v1.0"
    "SPICE Solvated Amino Acids Single Points Dataset v1.1"
    ... and more

Energies are in Hartree throughout SPICE; we convert to eV.

Geometries are in Bohr; we convert to Å for ASE compatibility.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np


HARTREE_TO_EV = 27.211386245988
BOHR_TO_ANG = 0.5291772105638411


@dataclass
class SpiceMolecule:
    """One SPICE molecule (multiple conformers share the same connectivity)."""
    name: str            # group name in HDF5
    smiles: str
    subset: str
    atomic_numbers: np.ndarray     # (n_atoms,)
    n_atoms: int
    n_conformers: int
    energies_eV: np.ndarray        # (n_conformers,) total DFT energies
    formation_eV: np.ndarray | None  # formation energies if available
    positions_A: np.ndarray        # (n_conformers, n_atoms, 3) in Å


def _decode(b):
    if isinstance(b, bytes):
        return b.decode()
    if isinstance(b, np.ndarray) and b.dtype.kind in ("S", "O"):
        return b.item().decode() if isinstance(b.item(), bytes) else str(b.item())
    return str(b)


def inspect_hdf5(path: str | Path, n_show: int = 3) -> dict:
    """Quick inspection: list groups, datasets, sample sizes.

    Useful for debugging that the file is what we expect."""
    path = Path(path)
    info = dict(path=str(path), exists=path.exists(),
                 size_GB=path.stat().st_size / 1e9 if path.exists() else 0)
    if not path.exists():
        return info
    with h5py.File(path, "r") as f:
        groups = list(f.keys())
        info["n_groups"] = len(groups)
        info["sample_groups"] = groups[:n_show]
        # Inspect first group
        if groups:
            g = f[groups[0]]
            info["sample_datasets"] = list(g.keys())
            info["sample_attrs"] = dict(g.attrs.items()) if hasattr(g, "attrs") else {}
            info["sample_n_conformers"] = (
                g["conformations"].shape[0] if "conformations" in g else None)
            info["sample_subset"] = (
                _decode(g["subset"][()]) if "subset" in g else None)
    return info


def list_subsets(path: str | Path,
                  cache: Path | None = None) -> dict[str, list[str]]:
    """Walk every group and group by `subset` attribute.

    Returns dict mapping subset name → list of molecule (group) names.
    Caches the result to JSON because walking 110k groups takes ~1-2 min.
    """
    import json
    path = Path(path)
    if cache is None:
        cache = path.parent / f"{path.stem}_subset_index.json"
    if cache.exists():
        return json.loads(cache.read_text())

    by_subset: dict[str, list[str]] = defaultdict(list)
    with h5py.File(path, "r") as f:
        n = len(f)
        for i, name in enumerate(f.keys()):
            try:
                sub = _decode(f[name]["subset"][()])
            except Exception:
                sub = "(no subset)"
            by_subset[sub].append(name)
            if (i + 1) % 5000 == 0:
                print(f"  walked {i+1}/{n}")
    cache.write_text(json.dumps(dict(by_subset), indent=2))
    print(f"  saved subset index → {cache}")
    return dict(by_subset)


def load_subset_metadata(path: str | Path,
                           subset_name: str | None = None,
                           name_filter: list[str] | None = None,
                           max_molecules: int | None = None,
                           max_conformers_per_mol: int | None = None
                           ) -> list[SpiceMolecule]:
    """Load lightweight metadata + energies + positions for a subset.

    Args:
        path: HDF5 file path
        subset_name: filter by subset attribute (substring match);
                     if None and name_filter is None, loads everything
        name_filter: explicit list of group names to load
        max_molecules: cap molecule count (sampled in encounter order)
        max_conformers_per_mol: cap conformers per molecule
    """
    path = Path(path)
    out: list[SpiceMolecule] = []
    with h5py.File(path, "r") as f:
        if name_filter is not None:
            names = [n for n in name_filter if n in f]
        else:
            names = list(f.keys())
        for i, name in enumerate(names):
            if max_molecules is not None and len(out) >= max_molecules:
                break
            g = f[name]
            try:
                sub = _decode(g["subset"][()])
            except Exception:
                sub = "?"
            if subset_name is not None and subset_name not in sub:
                continue
            try:
                Z = np.asarray(g["atomic_numbers"][()])
                positions = np.asarray(g["conformations"][()])  # Bohr
                E = np.asarray(g["dft_total_energy"][()])  # Hartree
                smiles = _decode(g["smiles"][()])
                form = (np.asarray(g["formation_energy"][()])
                         if "formation_energy" in g else None)
            except Exception as exc:
                print(f"  WARN: skipping {name}: {exc}")
                continue
            n_conf = positions.shape[0]
            if max_conformers_per_mol is not None:
                n_conf = min(n_conf, max_conformers_per_mol)
                positions = positions[:n_conf]
                E = E[:n_conf]
                if form is not None:
                    form = form[:n_conf]
            out.append(SpiceMolecule(
                name=name, smiles=smiles, subset=sub,
                atomic_numbers=Z, n_atoms=len(Z), n_conformers=n_conf,
                energies_eV=E * HARTREE_TO_EV,
                formation_eV=(form * HARTREE_TO_EV) if form is not None else None,
                positions_A=positions * BOHR_TO_ANG,
            ))
    return out


if __name__ == "__main__":
    """Inspect the downloaded file (after download completes)."""
    SPICE = Path(__file__).resolve().parents[2] / "data" / "spice" / "SPICE-2.0.1.hdf5"
    info = inspect_hdf5(SPICE)
    print("SPICE 2.0.1 inspection:")
    for k, v in info.items():
        print(f"  {k}: {v}")
