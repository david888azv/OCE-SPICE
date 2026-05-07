"""Train OCE on SPICE 2.0 reference DFT energies (ωB97M-D3BJ/def2-TZVPPD).

We use SPICE's own DFT-quality energies as the regression target:

  - Reference is genuine DFT (range-separated hybrid + dispersion +
    triple-zeta basis).
  - Conformations include MD/quench-sampled geometries with diverse
    energetics (not just gas-phase minima).
  - Per-atom energy targets are intrinsically less smooth than gas-phase
    reference energies.

Pipeline:
    1. Load cached SPICE conformers from data/spice/subset_*.json
    2. Compute OCE features (1F + 2F + 3F + optionally 4F) per conformer
    3. Stratify by parent molecule (so all conformers of one molecule go
       either entirely to train or entirely to test — this is a TRUE
       generalisation test, not just conformer interpolation)
    4. Fit Ridge / Ridge-GC / SA-GC[5x]
    5. Report RMSE/MAE/Spearman per parent + per atom-count bin
"""
from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import kendalltau, spearmanr

from oce.atomic_table import load_table
from oce.correlations import (collect_feature_keys,
                              correlations_for_molecule)
from oce.figures import enumerate_figures
from oce.selection import (METHODS, gc_weights, fit_ridge_gc,
                           fit_sa_multiseed)
from oce_spice.dataset import (SpiceConformer, conformer_to_atoms,
                                         load_spice_dataset)


REPO = Path(__file__).resolve().parents[2]
OUT_PLOTS = REPO / "results" / "spice" / "plots"
OUT_DATA = REPO / "results" / "spice" / "data"


def per_atom_features(conformer: SpiceConformer, atomic_table: dict,
                       include_dihedrals: bool = False) -> dict:
    """Per-atom OCE features for a SPICE conformer.

    Uses molecular `oce.figures` (no PBC since SPICE is gas-phase).
    Per-atom normalisation: divide each Π_F by N_atoms so feature
    magnitudes are intensive and comparable across molecules of
    different sizes.
    """
    atoms = conformer_to_atoms(conformer)
    one, two, three, four = enumerate_figures(
        atoms, atomic_table, include_dihedrals=include_dihedrals)
    four_arg = four if include_dihedrals else None
    cv = correlations_for_molecule(one, two, atomic_table,
                                     three_figs=three, four_figs=four_arg)
    n = len(atoms)
    return {k: v / n for k, v in cv.pi.items()}


def stratified_by_parent(conformers: list[SpiceConformer],
                          test_frac: float = 0.20,
                          seed: int = 42
                          ) -> tuple[list[int], list[int]]:
    """Split such that ALL conformers of a given parent molecule go
    entirely to train OR entirely to test.

    This is the conservative choice: tests true generalisation to
    UNSEEN molecules, not just unseen conformers of seen molecules
    (the latter would be "interpolation").
    """
    parents = defaultdict(list)
    for i, c in enumerate(conformers):
        parents[c.parent].append(i)
    parent_names = sorted(parents.keys())
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(parent_names))
    cut = int(len(parent_names) * (1 - test_frac))
    train_parents = set(parent_names[i] for i in perm[:cut])
    test_parents = set(parent_names[i] for i in perm[cut:])
    train_idx = [i for i, c in enumerate(conformers)
                  if c.parent in train_parents]
    test_idx = [i for i, c in enumerate(conformers)
                 if c.parent in test_parents]
    return train_idx, test_idx


def evaluate(yhat, y, conformers, label: str):
    err = yhat - y
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    rho, _ = spearmanr(y, yhat)
    tau, _ = kendalltau(y, yhat)
    print(f"\n=== {label} ===")
    print(f"  n = {len(y)}")
    print(f"  RMSE = {rmse*1000:.2f} meV/atom")
    print(f"  MAE  = {mae*1000:.2f} meV/atom")
    print(f"  Spearman ρ = {rho:.4f}")
    print(f"  Kendall  τ = {tau:.4f}")

    # Per-parent breakdown (top mismatches)
    by_parent = defaultdict(list)
    for i, c in enumerate(conformers):
        by_parent[c.parent].append(i)
    parent_errors = []
    for p, idxs in by_parent.items():
        if len(idxs) < 2:
            continue
        errs_loc = err[idxs]
        parent_errors.append((p, len(idxs),
                                float(np.mean(np.abs(errs_loc))),
                                float(np.std(errs_loc))))
    parent_errors.sort(key=lambda x: -x[2])
    print(f"\n  worst-fitted parents (top 8):")
    for p, n, m, sd in parent_errors[:8]:
        print(f"    {p:30s}  n={n:3d}  MAE={m*1000:5.1f} meV  σ={sd*1000:5.1f}")
    return dict(rmse=rmse, mae=mae, spearman=float(rho),
                 kendall=float(tau),
                 yhat=yhat.tolist(), y=y.tolist())


def main(subset_cache: str = "subset_dipeptides.json",
         include_dihedrals: bool = False):
    OUT_PLOTS.mkdir(parents=True, exist_ok=True)
    OUT_DATA.mkdir(parents=True, exist_ok=True)
    table = load_table(REPO / "data" / "atoms" / "atomic_table.json")

    print("=" * 78)
    print(f"OCE on SPICE 2.0 dipeptides (training target = native DFT energy)")
    print("=" * 78)

    # 1) Load cached subset
    cache_path = REPO / "data" / "spice" / subset_cache
    if not cache_path.exists():
        raise SystemExit(f"Run dataset.py first to build {cache_path}")
    confs = load_spice_dataset(cache_path)
    print(f"\nLoaded {len(confs)} conformers from {cache_path.name}")
    print(f"  unique parents: {len(set(c.parent for c in confs))}")
    print(f"  unique subsets: {set(c.subset for c in confs)}")

    # 2) Compute features
    print(f"\nComputing OCE features (per-atom, include_dihedrals={include_dihedrals}) ...")
    feat_cache = REPO / "data" / "spice" / (
        f"{cache_path.stem}_features"
        f"{'_4F' if include_dihedrals else ''}.json")
    if feat_cache.exists():
        feats_raw = json.loads(feat_cache.read_text())
        per_atom_pi = [{tuple(eval(k)): v for k, v in d["pi"]}
                        for d in feats_raw]
        print(f"  loaded cached features ({len(per_atom_pi)})")
    else:
        per_atom_pi = []
        t0 = time.perf_counter()
        for i, c in enumerate(confs):
            try:
                pi = per_atom_features(c, table,
                                         include_dihedrals=include_dihedrals)
            except Exception as exc:
                print(f"    WARN: {c.name} → {exc}")
                pi = {}
            per_atom_pi.append(pi)
            if (i + 1) % 200 == 0:
                print(f"    [{i+1}/{len(confs)}]  "
                      f"{time.perf_counter()-t0:.1f}s elapsed")
        out = [{"pi": [(repr(k), v) for k, v in pi.items()]}
                for pi in per_atom_pi]
        feat_cache.write_text(json.dumps(out, indent=2))
        print(f"  cached → {feat_cache} "
              f"({time.perf_counter()-t0:.1f}s total)")

    # 3) Build design matrix
    all_keys: set = set()
    for pi in per_atom_pi:
        all_keys.update(pi.keys())
    keys = sorted(all_keys)
    X = np.array([[pi.get(k, 0.0) for k in keys] for pi in per_atom_pi])
    y = np.array([c.energy_per_atom for c in confs])
    print(f"\nDesign matrix: X={X.shape}  "
          f"y range = [{y.min():.4f}, {y.max():.4f}] eV/atom")

    # 4) Stratified split by parent
    train_idx, test_idx = stratified_by_parent(confs, test_frac=0.20)
    print(f"\nSplit: {len(train_idx)} train conformers / "
          f"{len(test_idx)} test conformers")
    print(f"   train parents: {len(set(confs[i].parent for i in train_idx))}")
    print(f"   test parents:  {len(set(confs[i].parent for i in test_idx))}")
    Xtr, ytr = X[train_idx], y[train_idx]
    Xte, yte = X[test_idx], y[test_idx]
    train_confs = [confs[i] for i in train_idx]
    test_confs = [confs[i] for i in test_idx]

    # 5) Fit Ridge / Ridge-GC / SA-GC
    formulas = [c.parent for c in train_confs]  # group by parent for GC
    w_gc = gc_weights(ytr, formulas, T=0.05)  # 50 meV (within-conformer spread)
    print(f"  GC weights: min={w_gc.min():.2g} max={w_gc.max():.2g} "
          f"mean={w_gc.mean():.2g}")

    print(f"\n--- Fitting models ---")
    results: dict[str, dict] = {}

    t0 = time.perf_counter()
    r_ridge = METHODS["ridge"](Xtr, ytr)
    print(f"  ridge:    n_feat={r_ridge.n_features:4d}  "
          f"CV-RMSE={r_ridge.cv_rmse*1000:.2f} meV/atom  "
          f"t={time.perf_counter()-t0:.1f}s")
    results["ridge"] = evaluate(r_ridge.predict(Xte), yte, test_confs,
                                  "ridge (test)")

    t0 = time.perf_counter()
    r_rgc = fit_ridge_gc(Xtr, ytr, sample_weight=w_gc)
    print(f"  ridge_gc: n_feat={r_rgc.n_features:4d}  "
          f"CV-RMSE={r_rgc.cv_rmse*1000:.2f} meV/atom  "
          f"t={time.perf_counter()-t0:.1f}s")
    results["ridge_gc"] = evaluate(r_rgc.predict(Xte), yte, test_confs,
                                     "ridge_gc (test)")

    if X.shape[1] <= 400:  # SA on huge feature spaces is slow
        t0 = time.perf_counter()
        r_sgc, sa_stats = fit_sa_multiseed(Xtr, ytr, n_seeds=5,
                                              sample_weight=w_gc)
        print(f"  sa_gc:    n_feat={r_sgc.n_features:4d}  "
              f"CV-RMSE={r_sgc.cv_rmse*1000:.2f} meV/atom  "
              f"Jaccard={sa_stats['jaccard_mean']:.2f}  "
              f"t={time.perf_counter()-t0:.1f}s")
        results["sa_gc[5x]"] = evaluate(r_sgc.predict(Xte), yte, test_confs,
                                          "sa_gc[5x] (test)")

    # 6) Plots
    fig, axes = plt.subplots(1, len(results), figsize=(6 * len(results), 5),
                               sharey=True)
    if len(results) == 1:
        axes = [axes]
    for ax, (mname, r) in zip(axes, results.items()):
        yhat = np.array(r["yhat"])
        ax.scatter(np.array(r["y"]) * 1000, yhat * 1000,
                   color="steelblue", s=15, alpha=0.5,
                   edgecolors="black", linewidth=0.2)
        lo = min(min(r["y"]), yhat.min()) * 1000 - 50
        hi = max(max(r["y"]), yhat.max()) * 1000 + 50
        ax.plot([lo, hi], [lo, hi], "k--", alpha=0.5)
        ax.set_xlabel("SPICE DFT truth [meV/atom]")
        if ax is axes[0]:
            ax.set_ylabel("OCE prediction [meV/atom]")
        ax.set_title(f"{mname}\nRMSE={r['rmse']*1000:.1f} meV/atom, "
                      f"ρ={r['spearman']:.3f}")
        ax.grid(alpha=0.3)
    fig.suptitle(f"OCE on SPICE 2.0  (subset={cache_path.stem}, "
                  f"X={X.shape}, train={len(train_idx)}, test={len(test_idx)})")
    fig.tight_layout()
    out = OUT_PLOTS / f"{cache_path.stem}_parity.png"
    fig.savefig(out, dpi=140)
    print(f"\nSaved → {out}")

    # Save analysis
    summary = dict(
        n_train=len(train_idx), n_test=len(test_idx),
        n_features=X.shape[1],
        n_train_parents=len(set(c.parent for c in train_confs)),
        n_test_parents=len(set(c.parent for c in test_confs)),
        results={m: {k: v for k, v in r.items()
                      if k not in ("yhat", "y")}
                  for m, r in results.items()},
    )
    out_json = OUT_DATA / f"{cache_path.stem}_results.json"
    out_json.write_text(json.dumps(summary, indent=2))
    print(f"Saved → {out_json}")

    print("\n" + "=" * 78)
    print(f"SPICE training summary  (subset = {cache_path.stem})")
    print("=" * 78)
    print(f"{'method':12s} {'n_feat':>6s} {'RMSE':>10s} {'MAE':>10s} "
          f"{'Spearman':>10s} {'Kendall':>10s}")
    for m, r in results.items():
        print(f"{m:12s} {results[m].get('n_features', '-'):>6} "
              f"{r['rmse']*1000:>7.2f} m {r['mae']*1000:>7.2f} m "
              f"{r['spearman']:>10.4f} {r['kendall']:>10.4f}")


if __name__ == "__main__":
    main()
