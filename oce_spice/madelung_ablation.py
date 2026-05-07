"""Madelung ablation on the SPICE DES370K subset.

Loads the cached DES370K conformers and 1F+2F+3F features (already on
disk), computes per-conformer Madelung energy from formal charges
parsed from each parent's canonical SMILES, then trains ridge with and
without the Madelung column appended to the design matrix.  Reports
inter RMSE / ρ and per-parent MAE on the held-out test parents
(parent-stratified split, identical to the reference benchmark).

Run from repo root:
    python -m oce_spice.madelung_ablation
"""
from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import h5py
from scipy.stats import spearmanr

from oce.correlations import madelung_feature
from oce_spice.charges import (formal_charges_from_smiles,
                                         parent_total_formal_charge)
from oce_spice.dataset import (SpiceConformer, load_spice_dataset)
from oce_spice.train import stratified_by_parent

REPO = Path(__file__).resolve().parents[2]
HDF5 = REPO / "data" / "spice" / "SPICE-2.0.1.hdf5"
CACHE_DIR = REPO / "data" / "spice"
RES_DIR = REPO / "results" / "spice" / "data"


def _decode(b):
    if isinstance(b, bytes):
        return b.decode()
    if isinstance(b, np.ndarray) and b.dtype.kind in ("S", "O"):
        return b.item().decode() if isinstance(b.item(), bytes) else str(b.item())
    return str(b)


def build_charge_table(parent_names: list[str],
                        cache: Path) -> dict[str, np.ndarray]:
    """Map parent_name → formal-charge vector (one value per atom).

    For neutral parents (sum of formal charges = 0), the vector is all
    zeros and the Madelung feature will collapse to zero.  Cached as
    JSON since SMILES parsing for 500 parents is fast but worth
    persisting.
    """
    if cache.exists():
        raw = json.loads(cache.read_text())
        return {k: np.asarray(v, dtype=float) for k, v in raw.items()}
    out: dict[str, list[float]] = {}
    n_ionic = 0
    n_skip = 0
    with h5py.File(HDF5, "r") as f:
        for name in parent_names:
            g = f[name]
            smi_raw = g["smiles"][()]
            smi = _decode(smi_raw[0] if smi_raw.shape != () else smi_raw)
            Z = list(g["atomic_numbers"][()])
            q = formal_charges_from_smiles(smi, Z)
            if q is None:
                n_skip += 1
                out[name] = [0.0] * len(Z)
            else:
                out[name] = q.tolist()
                if abs(sum(q)) > 0 or any(abs(qi) > 0 for qi in q):
                    n_ionic += 1
    cache.write_text(json.dumps(out, indent=2))
    print(f"  formal-charge table cached → {cache}")
    print(f"  parents with non-zero formal charges: {n_ionic}/{len(parent_names)}"
          f"  (skipped due to atom-map mismatch: {n_skip})")
    return {k: np.asarray(v, dtype=float) for k, v in out.items()}


def compute_madelung_column(confs: list[SpiceConformer],
                              charge_table: dict[str, np.ndarray],
                              r_min: float = 1.5) -> np.ndarray:
    """Per-conformer per-atom Madelung energy in eV/atom."""
    out = np.zeros(len(confs), dtype=float)
    for i, c in enumerate(confs):
        q = charge_table.get(c.parent)
        if q is None or len(q) != c.n_atoms or not np.any(q):
            continue
        E = madelung_feature(np.asarray(c.positions), q, r_min=r_min)
        out[i] = E / c.n_atoms
    return out


def fit_ridge(Xtr, ytr, Xte, yte):
    """Match the production pipeline: RidgeCV over α ∈ logspace(-4, 2, 25)."""
    from sklearn.linear_model import RidgeCV
    reg = RidgeCV(alphas=np.logspace(-4, 2, 25), fit_intercept=True)
    reg.fit(Xtr, ytr)
    return reg, reg.predict(Xte)


def per_parent_mae(yhat, y, conformers, top_n: int = 8):
    err = yhat - y
    by_parent = defaultdict(list)
    for i, c in enumerate(conformers):
        by_parent[c.parent].append(i)
    rows = []
    for p, idxs in by_parent.items():
        if len(idxs) < 2:
            continue
        e = err[idxs]
        rows.append((p, len(idxs), float(np.mean(np.abs(e))),
                       float(np.std(e))))
    rows.sort(key=lambda r: -r[2])
    return rows[:top_n]


def report(label: str, yhat, y, conformers, ionic_mask):
    err = yhat - y
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    rho, _ = spearmanr(y, yhat)
    print(f"\n=== {label} ===")
    print(f"  n_test       = {len(y)}")
    print(f"  RMSE         = {rmse * 1000:7.2f} meV/atom")
    print(f"  MAE          = {mae * 1000:7.2f} meV/atom")
    print(f"  Spearman ρ   = {rho:.4f}")
    if ionic_mask.any():
        e_ion = err[ionic_mask]
        e_neu = err[~ionic_mask]
        print(f"  ionic test n = {ionic_mask.sum():4d}   "
              f"RMSE = {np.sqrt((e_ion**2).mean()) * 1000:7.2f}   "
              f"MAE = {np.abs(e_ion).mean() * 1000:7.2f}")
        if (~ionic_mask).any():
            print(f"  neutral test n={(~ionic_mask).sum():4d}   "
                  f"RMSE = {np.sqrt((e_neu**2).mean()) * 1000:7.2f}   "
                  f"MAE = {np.abs(e_neu).mean() * 1000:7.2f}")
    print(f"  worst-fitted parents (top 8):")
    for p, n, m, s in per_parent_mae(yhat, y, conformers):
        print(f"    {p:32s}  n={n:3d}  MAE={m * 1000:8.1f} meV  σ={s * 1000:7.1f}")
    return dict(rmse=rmse, mae=mae, spearman=float(rho),
                 ionic_rmse=float(np.sqrt((err[ionic_mask] ** 2).mean()))
                 if ionic_mask.any() else None,
                 neutral_rmse=float(np.sqrt((err[~ionic_mask] ** 2).mean()))
                 if (~ionic_mask).any() else None)


def main():
    cache_path = CACHE_DIR / "subset_des370k.json"
    feat_cache = CACHE_DIR / "subset_des370k_features.json"
    charge_cache = CACHE_DIR / "subset_des370k_formal_charges.json"

    if not cache_path.exists():
        raise SystemExit(f"DES370K cache missing: {cache_path}")
    if not feat_cache.exists():
        raise SystemExit(f"DES370K feature cache missing: {feat_cache}")

    print("=" * 78)
    print("OCE DES370K   |   Madelung-feature ablation")
    print("=" * 78)

    confs = load_spice_dataset(cache_path)
    print(f"\nLoaded {len(confs)} conformers from {cache_path.name}")

    feats_raw = json.loads(feat_cache.read_text())
    per_atom_pi = [{tuple(eval(k)): v for k, v in d["pi"]} for d in feats_raw]
    print(f"Loaded {len(per_atom_pi)} feature vectors")

    all_keys: set = set()
    for pi in per_atom_pi:
        all_keys.update(pi.keys())
    keys = sorted(all_keys)
    X_base = np.array([[pi.get(k, 0.0) for k in keys] for pi in per_atom_pi])
    y = np.array([c.energy_per_atom for c in confs])
    print(f"Baseline design matrix: X_base = {X_base.shape}")

    parent_names = sorted({c.parent for c in confs})
    print(f"\nBuilding formal-charge table for {len(parent_names)} parents ...")
    t0 = time.perf_counter()
    qtab = build_charge_table(parent_names, charge_cache)
    print(f"  built in {time.perf_counter() - t0:.1f}s")

    ionic_parents = {p for p, v in qtab.items() if np.any(np.abs(v) > 0)}
    print(f"  ionic parents (non-zero formal charges): {len(ionic_parents)}")

    print("\nComputing per-conformer Madelung column ...")
    t0 = time.perf_counter()
    mad = compute_madelung_column(confs, qtab, r_min=1.5)
    print(f"  done in {time.perf_counter() - t0:.1f}s")
    nz = (np.abs(mad) > 1e-9).sum()
    print(f"  non-zero Madelung values: {nz} of {len(mad)} conformers")
    print(f"  Madelung range: [{mad.min() * 1000:.1f}, "
          f"{mad.max() * 1000:.1f}] meV/atom")

    train_idx, test_idx = stratified_by_parent(confs, test_frac=0.20, seed=42)
    print(f"\nSplit: {len(train_idx)} train / {len(test_idx)} test conformers")

    train_confs = [confs[i] for i in train_idx]
    test_confs = [confs[i] for i in test_idx]
    Xtr_base, Xte_base = X_base[train_idx], X_base[test_idx]
    ytr, yte = y[train_idx], y[test_idx]
    mad_tr, mad_te = mad[train_idx], mad[test_idx]

    ionic_mask_test = np.array([c.parent in ionic_parents for c in test_confs])
    print(f"Test ionic conformers: {ionic_mask_test.sum()}/{len(test_confs)}")

    print("\n--- Baseline ridge (1F+2F+3F, RidgeCV α-search) ---")
    t0 = time.perf_counter()
    reg, yhat = fit_ridge(Xtr_base, ytr, Xte_base, yte)
    print(f"  fit in {time.perf_counter() - t0:.1f}s, n_features = {Xtr_base.shape[1]}, α = {reg.alpha_:.3g}")
    base = report("baseline (1F+2F+3F)", yhat, yte, test_confs, ionic_mask_test)

    print("\n--- Ridge with Madelung column (RidgeCV α-search) ---")
    Xtr_m = np.hstack([Xtr_base, mad_tr.reshape(-1, 1)])
    Xte_m = np.hstack([Xte_base, mad_te.reshape(-1, 1)])
    t0 = time.perf_counter()
    reg_m, yhat_m = fit_ridge(Xtr_m, ytr, Xte_m, yte)
    j_mad = float(reg_m.coef_[-1])
    print(f"  fit in {time.perf_counter() - t0:.1f}s, n_features = {Xtr_m.shape[1]}, α = {reg_m.alpha_:.3g}")
    print(f"  J_Madelung = {j_mad:.4f}  (a value near 1 means the Coulomb "
          f"feature is being absorbed at near-physical scale)")
    extd = report("ridge + Madelung (1F+2F+3F+M)", yhat_m, yte, test_confs,
                    ionic_mask_test)

    print("\n" + "=" * 78)
    print("Improvement summary (test set)")
    print("=" * 78)
    drmse = (base["rmse"] - extd["rmse"]) * 1000
    print(f"  Total RMSE:    {base['rmse']*1000:7.2f}  →  "
          f"{extd['rmse']*1000:7.2f} meV/atom   "
          f"({drmse:+.2f}, {drmse/(base['rmse']*1000)*100:+.1f}%)")
    if base["ionic_rmse"] and extd["ionic_rmse"]:
        di = (base["ionic_rmse"] - extd["ionic_rmse"]) * 1000
        print(f"  Ionic RMSE:    {base['ionic_rmse']*1000:7.2f}  →  "
              f"{extd['ionic_rmse']*1000:7.2f} meV/atom   "
              f"({di:+.2f}, {di/(base['ionic_rmse']*1000)*100:+.1f}%)")
    if base["neutral_rmse"] and extd["neutral_rmse"]:
        dn = (base["neutral_rmse"] - extd["neutral_rmse"]) * 1000
        print(f"  Neutral RMSE:  {base['neutral_rmse']*1000:7.2f}  →  "
              f"{extd['neutral_rmse']*1000:7.2f} meV/atom   "
              f"({dn:+.2f}, {dn/(base['neutral_rmse']*1000)*100:+.1f}%)")

    out_json = RES_DIR / "subset_des370k_madelung_ablation.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(
        dict(n_train=len(train_idx), n_test=len(test_idx),
             n_features_base=Xtr_base.shape[1],
             n_features_extended=Xtr_m.shape[1],
             n_ionic_parents=len(ionic_parents),
             ionic_test_conformers=int(ionic_mask_test.sum()),
             J_madelung=j_mad,
             baseline=base, extended=extd),
        indent=2))
    print(f"\nSaved → {out_json}")


if __name__ == "__main__":
    main()
