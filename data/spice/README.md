# SPICE 2.0.1 dataset

The reproduction of the *J. Phys. Chem. Lett.* results requires the
**SPICE 2.0.1** HDF5 archive (~37.5 GB). It is **not** redistributed in
this repository.

## Download

The official source is the Zenodo deposition by Eastman *et al.*:

> https://doi.org/10.5281/zenodo.10975225

Place the file **`SPICE-2.0.1.hdf5`** in this directory:

```
data/spice/SPICE-2.0.1.hdf5
```

After the file is in place, the reproduction driver `reproduce.py`
will (a) build a per-subset JSON cache of conformations and energies,
(b) compute OCE features, (c) train ridge / ridge-GC, and (d) run
the Madelung-feature ablation on DES370K.

The first run takes ~20 minutes of wall-clock time (subset extraction
+ feature computation). Subsequent runs reuse the cached files and
complete in under one minute per subset.

## Citation for the dataset

> Peter Eastman, Pavan Kumar Behara, David L. Dotson, *et al.*
> "SPICE 2.0.1: A Dataset for Training Machine Learning Potentials".
> Zenodo, 2024. https://doi.org/10.5281/zenodo.10975225
