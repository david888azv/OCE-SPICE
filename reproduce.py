#!/usr/bin/env python3
"""End-to-end reproduction driver for the OCE / SPICE 2.0 results
reported in:

  D. L. Azevedo, "Sparse Linear Surrogates Match Neural-Network
  Potentials on the SPICE Biomolecular Benchmark with Three Orders of
  Magnitude Smaller Training Sets", J. Phys. Chem. Lett. (submitted).

Usage:
    python reproduce.py             # all subsets + Madelung ablation
    python reproduce.py dipeptides
    python reproduce.py pubchem1
    python reproduce.py des370k
    python reproduce.py madelung    # DES370K Madelung-feature ablation
    python reproduce.py 4F          # 3F vs 4F ablation on dipeptides

Pre-requisite:
    SPICE-2.0.1.hdf5 placed in data/spice/  (see data/spice/README.md).

First-run wall-clock time (single AMD Ryzen 9 7950X thread):
    dipeptides   ~3 min  (subset extraction + 414-feature ridge)
    pubchem1     ~4 min
    des370k      ~5 min
    madelung      <30 s  (uses DES370K cache)
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent
SPICE_HDF5 = REPO / "data" / "spice" / "SPICE-2.0.1.hdf5"


def banner(s: str):
    print()
    print("=" * 78)
    print(s)
    print("=" * 78)


def ensure_spice():
    if not SPICE_HDF5.exists():
        print(f"\nSPICE-2.0.1.hdf5 not found at {SPICE_HDF5}")
        print(f"See data/spice/README.md for download instructions.")
        sys.exit(1)


def build_subset(substring: str, cache_name: str,
                  max_molecules: int | None,
                  max_conformers_per_mol: int):
    from oce_spice.dataset import build_dataset_from_subset
    return build_dataset_from_subset(
        subset_substring=substring,
        cache_name=cache_name,
        max_molecules=max_molecules,
        max_conformers_per_mol=max_conformers_per_mol,
    )


def run_dipeptides():
    banner("SPICE Dipeptides — main result of the Letter")
    ensure_spice()
    build_subset("Dipeptides", "subset_dipeptides.json",
                  max_molecules=None, max_conformers_per_mol=5)
    from oce_spice import train
    train.main(subset_cache="subset_dipeptides.json", include_dihedrals=False)


def run_pubchem1():
    banner("SPICE PubChem Set 1 — drug-like generalisation")
    ensure_spice()
    build_subset("PubChem", "subset_pubchem1.json",
                  max_molecules=500, max_conformers_per_mol=5)
    from oce_spice import train
    train.main(subset_cache="subset_pubchem1.json", include_dihedrals=False)


def run_des370k():
    banner("SPICE DES370K — non-covalent / ion-pair dimers")
    ensure_spice()
    build_subset("DES370K", "subset_des370k.json",
                  max_molecules=500, max_conformers_per_mol=10)
    from oce_spice import train
    train.main(subset_cache="subset_des370k.json", include_dihedrals=False)


def run_madelung():
    banner("DES370K Madelung-feature ablation (SI §5)")
    ensure_spice()
    if not (REPO / "data" / "spice" / "subset_des370k.json").exists():
        run_des370k()
    from oce_spice import madelung_ablation
    madelung_ablation.main()


def run_4F_ablation():
    banner("Dipeptides 3F vs 4F (SI §4)")
    ensure_spice()
    build_subset("Dipeptides", "subset_dipeptides.json",
                  max_molecules=None, max_conformers_per_mol=5)
    from oce_spice import train
    train.main(subset_cache="subset_dipeptides.json", include_dihedrals=True)


TARGETS = {
    "dipeptides": run_dipeptides,
    "pubchem1":   run_pubchem1,
    "des370k":    run_des370k,
    "madelung":   run_madelung,
    "4F":         run_4F_ablation,
}


def main(argv: list[str]):
    if not argv:
        targets = ["dipeptides", "pubchem1", "des370k", "madelung"]
    else:
        targets = argv
        for t in targets:
            if t not in TARGETS:
                print(f"Unknown target: {t}")
                print(f"Available: {', '.join(TARGETS)}")
                sys.exit(2)

    t0 = time.perf_counter()
    for t in targets:
        TARGETS[t]()
    print(f"\nTotal wall-clock: {time.perf_counter() - t0:.1f} s")


if __name__ == "__main__":
    main(sys.argv[1:])
