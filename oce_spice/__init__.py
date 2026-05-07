"""SPICE 2.0.1 integration for OCE.

Loads molecules from the SPICE HDF5 dataset (Eastman et al. 2023, 2024),
extracts subsets (dipeptides, drug-like, ion-pair dimers), converts
them to ASE Atoms, and trains OCE using the dataset's *own*
DFT-quality reference energies (ωB97M-D3BJ/def2-TZVPPD).

Modules:
    loader.py            — HDF5 inspection + lazy subset extraction
    dataset.py           — SPICE → ASE Atoms + per-conformer cache
    train.py             — train Ridge / Ridge-GC / SA-GC on SPICE
    charges.py           — formal-charge extraction from SPICE SMILES
    madelung_ablation.py — DES370K Madelung-feature ablation
"""
from oce_spice.loader import (inspect_hdf5, list_subsets,
                                load_subset_metadata,
                                SpiceMolecule)
from oce_spice.dataset import (build_dataset_from_subset,
                                 load_spice_dataset,
                                 SpiceConformer,
                                 conformer_to_atoms)

__all__ = [
    "inspect_hdf5", "list_subsets", "load_subset_metadata",
    "SpiceMolecule", "SpiceConformer",
    "build_dataset_from_subset", "load_spice_dataset",
    "conformer_to_atoms",
]
