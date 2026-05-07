# OCE-SPICE — Orbital Cluster Expansion on the SPICE 2.0 Biomolecular Benchmark

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.20068240.svg)](https://doi.org/10.5281/zenodo.20068240)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python ≥ 3.10](https://img.shields.io/badge/python-≥3.10-blue.svg)](https://www.python.org/downloads/)

Reproducibility package for the *J. Phys. Chem. Lett.* Letter:

> **"Sparse Linear Surrogates Match Neural-Network Potentials on the
> SPICE Biomolecular Benchmark with Three Orders of Magnitude Smaller
> Training Sets"**
> D. L. Azevedo, *J. Phys. Chem. Lett.* (submitted, 2026).

<p align="center">
  <img src="logos/unb_marca.jpg" alt="Universidade de Brasília" height="100"/>
</p>

---

## Author

**Prof. David L. Azevedo** — Institute of Physics, University of Brasília (UnB)
E-mail: david888azv@unb.br
ORCID: [0000-0002-3456-554X](https://orcid.org/0000-0002-3456-554X)

---

## Main Findings

The **Orbital Cluster Expansion (OCE)** is a strictly linear regression
on physics-motivated local features derived from atomic orbital
eigenenergies, bond geometry and angles. It extends the cluster
expansion formalism — long established for alloy thermodynamics — to
molecular systems with covalent connectivity. On the SPICE 2.0
biomolecular benchmark (ωB97M-D3BJ/def2-TZVPPD level), it reproduces
the accuracy of state-of-the-art neural-network interatomic potentials
while training on **three orders of magnitude fewer reference points**.

### Headline result — SPICE Dipeptides (677 molecules, natural amino acids)

| metric                             | OCE Ridge (this work) | MACE-OFF       | ANI-2x         |
|------------------------------------|:---------------------:|:--------------:|:--------------:|
| Parent-stratified RMSE [meV/atom]  | **27**                | 18             | 30             |
| Training conformations             | **2.7 × 10³**         | ~10⁵           | ~5 × 10⁶       |
| Spearman ρ                         | **0.9999**            | —              | —              |
| Linear coefficients                | **414**               | ~10⁶ params    | ~10⁵ params    |

### Additional contributions established in the Letter

- **Dual-regime behaviour.** Across three independent SPICE subsets
  (Dipeptides, PubChem-1, DES370K), inter-molecular ranking is
  preserved (ρ ≈ 1) while intra-conformer ranking collapses to random.
  We attribute this to the locality of any cluster-expansion-derived
  basis with finite spatial range, and supply a structural argument
  in §3 of the Letter.

- **Madelung-feature ablation (DES370K).** Appending one explicit
  Coulomb feature to the design matrix reduces the total RMSE on
  ion-pair dimers from **588 to 488 meV/atom (−17 %)**, with the
  fitted regression coefficient *J<sub>M</sub>* = 0.84 — i.e. the
  feature is absorbed at near-physical scale. The neutral-only RMSE
  drops from 335 to **85 meV/atom (−75 %)**, demonstrating that the
  explicit electrostatic term frees the localised basis from
  compensating for missing physics on ionic training points.

- **Methodological transferability.** All inputs to the basis are
  obtained from a single semi-empirical (xtb GFN2) calculation per
  chemical element — no DFT in the chain — so the basis itself
  carries no hidden DFT-derived information.

---

## Requirements

- Python **≥ 3.10**
- Disk space: ~40 GB for the SPICE 2.0.1 HDF5 archive (download
  separately; see `data/spice/README.md`)
- Memory: ~8 GB during DES370K feature computation
- A modern CPU; results in the Letter were generated on a single AMD
  Ryzen 9 7950X workstation. Total wall-clock for the four
  reproduction targets is under 20 minutes from a fresh checkout.

Python dependencies are pinned in `requirements.txt` and exposed via
`pyproject.toml`:

```
ase==3.22.1   scikit-learn==1.4   numpy>=1.26   scipy>=1.11
h5py>=3.10    matplotlib>=3.8     rdkit>=2024.03
```

---

## Reproducing the Letter results

### 1. Clone and install

```bash
git clone https://github.com/david888azv/OCE-SPICE.git
cd OCE-SPICE
pip install -r requirements.txt
# or, equivalently:
pip install -e .
```

### 2. Download the SPICE 2.0.1 dataset

The file `SPICE-2.0.1.hdf5` (~37.5 GB) is *not* redistributed in this
repository. Obtain it from the official Zenodo record and place it in
`data/spice/`:

```bash
mkdir -p data/spice
cd data/spice
# Download from https://doi.org/10.5281/zenodo.10975225
# (the file you need is named SPICE-2.0.1.hdf5)
```

### 3. Run the reproduction driver

```bash
# All four key results in one command:
python reproduce.py

# Or individually:
python reproduce.py dipeptides     # § main text Table 1, Fig 2A
python reproduce.py pubchem1       # § main text Fig 2B,C
python reproduce.py des370k        # § main text Fig 2C, SI §3
python reproduce.py madelung       # § SI §5  Madelung-feature ablation
python reproduce.py 4F             # § SI §4  3F vs 4F ablation
```

Numerical results are saved to `results/data/*.json`; parity plots are
written to `results/plots/*.png`.

---

## Repository layout

```
OCE-SPICE/
├── README.md                       — this file
├── LICENSE                          — MIT
├── pyproject.toml                   — package specification
├── requirements.txt                 — pinned dependencies
├── reproduce.py                     — end-to-end reproduction driver
├── oce/                             — core OCE methodology
│   ├── correlations.py              · 1F/2F/3F/4F + Madelung feature
│   ├── figures.py                   · figure enumeration + bond perception
│   ├── atomic_table.py              · element-wise xtb orbital reference
│   ├── fit.py                       · ridge / OLS fitting
│   └── selection.py                 · ridge-CV, ridge-GC, SA-GC, lasso
├── oce_spice/                       — SPICE 2.0 pipeline
│   ├── loader.py                    · HDF5 lazy subset extraction
│   ├── dataset.py                   · per-conformer JSON cache
│   ├── train.py                     · train + evaluate + plot
│   ├── charges.py                   · formal-charge SMILES parser
│   └── madelung_ablation.py         · DES370K Coulomb-feature study
├── data/
│   ├── atoms/atomic_table.json      · element-wise xtb orbital reference
│   └── spice/README.md              · SPICE-2.0.1.hdf5 download instructions
├── figures/
│   └── _make_method_figure.py       · regenerates Fig 1 + TOC graphic
├── results/
│   └── README.md                    · output structure description
├── docs/                            — supplementary documents
└── logos/                           — funder logos
```

---

## Citing this work

If you use this code or build upon the OCE methodology, please cite
the Letter:

```bibtex
@article{Azevedo2026OCE,
  author  = {Azevedo, D. L.},
  title   = {Sparse Linear Surrogates Match Neural-Network Potentials
             on the SPICE Biomolecular Benchmark with Three Orders of
             Magnitude Smaller Training Sets},
  journal = {The Journal of Physical Chemistry Letters},
  year    = {2026},
  note    = {submitted}
}
```

The SPICE 2.0 dataset:

```bibtex
@misc{Eastman2024SPICE2,
  author       = {Eastman, P. and Behara, P. K. and Dotson, D. L. and others},
  title        = {{SPICE 2.0.1}: A Dataset for Training Machine Learning Potentials},
  year         = {2024},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.10975225}
}
```

---

## Acknowledgments

This work was partially supported by the Distrito Federal Research
Foundation (FAPDF) through Calls 04/2017 and 09/2022, which provided
financial and equipment support, and by the Brazilian National
Council for Scientific and Technological Development (CNPq) through
research productivity grant 306456/2025-7 (PQ-C). Computational
resources were provided by the National High-Performance Computing
Center in São Paulo (CENAPAD-SP).

<p align="center">
  <img src="logos/cnpq.png" alt="CNPq" height="60"/>&nbsp;&nbsp;&nbsp;
  <img src="logos/fapdf.png" alt="FAPDF" height="60"/>
</p>

---

**OCE-SPICE** v1.0.0 | May 2026 | Prof. David L. Azevedo | Universidade de Brasília (UnB)

---
