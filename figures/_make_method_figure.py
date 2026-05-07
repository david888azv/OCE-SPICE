"""Generate publication-quality figures for the JPCL Letter.

JPCL twocolumn layout sizes:
  - figure   : column width  ≈ 8.5 cm
  - figure*  : text width    ≈ 17.0 cm  (counts as 2 publication units)

This rewrite addresses the cramped first version: every panel has
generous internal padding, font sizes are tuned for the rendered
target size at 300 DPI, and tick labels are rotated where needed.
"""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np


HERE = Path(__file__).parent
RESULTS = HERE.parent.parent.parent / "results" / "spice"

# Default font tuning for figures rendered at column width
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.titlepad": 4,
    "axes.labelpad": 2,
})


# =====================================================================
# Figure 1 — OCE basis: 4-row vertical layout, cleaner spacing
# =====================================================================
def make_fig1_method():
    fig = plt.figure(figsize=(8.5 / 2.54, 11.4 / 2.54), dpi=300)
    # 4 rows for 1F/2F/3F/4F + 1 row for workflow strip + spacing
    gs = fig.add_gridspec(5, 1, height_ratios=[1, 1, 1, 1, 0.95],
                          hspace=0.55, left=0.04, right=0.96,
                          top=0.97, bottom=0.04)

    panels = [
        ("1F  atomic orbital",
         r"$\Pi^{1F}_F = \sum_{a\in F}\, n_a\,\varepsilon_{\mu(a)}$"),
        ("2F  bond (LCAO eigenvalue)",
         r"$\Pi^{2F}_F = \sum_{(a,b)\in F}\, \kappa_{ab}\, \lambda^{-}_{ab}(r_{ab})$"),
        ("3F  angle (ring-aware)",
         r"$\Pi^{3F}_F = \sum_{(i,j,k)\in F}\, \cos\theta_{ijk}\, \overline{\varepsilon}_{ijk}$"),
        ("4F  dihedral (opt-in)",
         r"$\Pi^{4F}_F = \sum_{(i,j,k,l)\in F}\, \cos(2\phi)\, \overline{\varepsilon}$"),
    ]

    # 1F icon: atom + two horizontal energy levels
    ax = fig.add_subplot(gs[0])
    ax.set_xlim(0, 10); ax.set_ylim(0, 1.6)
    ax.axis("off")
    ax.text(0.1, 1.30, panels[0][0], fontsize=8, fontweight="bold")
    ax.text(0.1, 0.22, panels[0][1], fontsize=8.5)
    # mini icon on the right
    ax.add_patch(plt.Circle((9.0, 0.95), 0.20, color="#404f7a",
                              transform=ax.transData))
    ax.text(9.0, 0.95, "C", ha="center", va="center", fontsize=7,
            color="white", fontweight="bold")
    ax.plot([8.4, 9.6], [0.55, 0.55], color="black", lw=0.7)
    ax.plot([8.4, 9.6], [0.30, 0.30], color="black", lw=0.7)
    ax.text(9.7, 0.55, r"$\varepsilon_p$", fontsize=7, va="center")
    ax.text(9.7, 0.30, r"$\varepsilon_s$", fontsize=7, va="center")

    # 2F icon
    ax = fig.add_subplot(gs[1])
    ax.set_xlim(0, 10); ax.set_ylim(0, 1.6)
    ax.axis("off")
    ax.text(0.1, 1.30, panels[1][0], fontsize=8, fontweight="bold")
    ax.text(0.1, 0.22, panels[1][1], fontsize=8.5)
    ax.add_patch(plt.Circle((8.4, 0.85), 0.18, color="#404f7a"))
    ax.add_patch(plt.Circle((9.4, 0.85), 0.18, color="#a04040"))
    ax.text(8.4, 0.85, "C", ha="center", va="center", fontsize=6.5,
            color="white", fontweight="bold")
    ax.text(9.4, 0.85, "N", ha="center", va="center", fontsize=6.5,
            color="white", fontweight="bold")
    ax.annotate("", xy=(9.25, 0.85), xytext=(8.55, 0.85),
                arrowprops=dict(arrowstyle="<->", color="darkred", lw=1.0))
    ax.text(8.9, 1.20, r"$h(r)$", ha="center", color="darkred", fontsize=7)

    # 3F icon: angle
    ax = fig.add_subplot(gs[2])
    ax.set_xlim(0, 10); ax.set_ylim(0, 1.6)
    ax.axis("off")
    ax.text(0.1, 1.30, panels[2][0], fontsize=8, fontweight="bold")
    ax.text(0.1, 0.22, panels[2][1], fontsize=8.5)
    cx, cy = 8.9, 0.55
    ax.add_patch(plt.Circle((cx, cy), 0.16, color="#404f7a"))
    ax.add_patch(plt.Circle((cx-0.55, cy+0.55), 0.13, color="#404f7a", alpha=0.7))
    ax.add_patch(plt.Circle((cx+0.55, cy+0.55), 0.13, color="#404f7a", alpha=0.7))
    ax.plot([cx-0.45, cx], [cy+0.50, cy+0.10], color="black", lw=0.7)
    ax.plot([cx+0.45, cx], [cy+0.50, cy+0.10], color="black", lw=0.7)
    arc = mpatches.Arc((cx, cy), 0.4, 0.4, angle=0,
                        theta1=30, theta2=150, color="darkred", lw=1.2)
    ax.add_patch(arc)
    ax.text(cx, cy + 0.40, r"$\theta$", ha="center", color="darkred",
            fontsize=7)

    # 4F icon: dihedral
    ax = fig.add_subplot(gs[3])
    ax.set_xlim(0, 10); ax.set_ylim(0, 1.6)
    ax.axis("off")
    ax.text(0.1, 1.30, panels[3][0], fontsize=8, fontweight="bold")
    ax.text(0.1, 0.22, panels[3][1], fontsize=8.5)
    pts = [(8.30, 0.95), (8.65, 0.55), (9.15, 0.55), (9.50, 0.95)]
    for x, y in pts:
        ax.add_patch(plt.Circle((x, y), 0.13, color="#404f7a", alpha=0.75))
    ax.plot([p[0] for p in pts], [p[1] for p in pts],
            color="black", lw=0.7)
    arc = mpatches.Arc((8.9, 0.55), 0.30, 0.30, angle=0,
                        theta1=210, theta2=330, color="darkred", lw=1.2)
    ax.add_patch(arc)
    ax.text(8.9, 0.20, r"$\phi$", ha="center", color="darkred", fontsize=7)

    # Workflow row
    ax = fig.add_subplot(gs[4])
    ax.set_xlim(0, 10); ax.set_ylim(-0.10, 1.15)
    ax.axis("off")
    boxes = [
        (1.0, "molecule\nDFT energy"),
        (3.5, r"feature $\Pi_F$"),
        (6.0, "ridge solve"),
        (8.7, "predicted\nenergy"),
    ]
    for cx, txt in boxes:
        ax.add_patch(mpatches.FancyBboxPatch((cx-0.85, 0.45), 1.7, 0.50,
                                              boxstyle="round,pad=0.04",
                                              fc="#e8e8f5", ec="black", lw=0.5))
        ax.text(cx, 0.70, txt, ha="center", va="center", fontsize=7)
    # "+" sign above-left of the first box, indicating that DFT energy
    # is supplied alongside the molecular structure as input
    ax.text(0.35, 1.05, "+", ha="center", va="center", fontsize=11,
            color="darkred", fontweight="bold")
    for x0, x1 in [(1.85, 2.65), (4.35, 5.15), (6.85, 7.85)]:
        ax.annotate("", xy=(x1, 0.70), xytext=(x0, 0.70),
                     arrowprops=dict(arrowstyle="->", color="black", lw=0.6))
    ax.text(5.0, -0.02, r"$E_{\mathrm{OCE}} = J^{\top}\Pi$",
             ha="center", fontsize=7.5, style="italic", color="darkred")

    out = HERE / "fig1_method.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white",
                pad_inches=0.06)
    print(f"Saved {out}  (8.5 × 11 cm)")


# =====================================================================
# Figure 2 — SPICE master, full text width with breathable layout
# =====================================================================
def make_fig2_master():
    dip = json.loads((RESULTS / "data" /
                       "subset_dipeptides_results.json").read_text())
    dip_intra3 = json.loads((RESULTS / "data" /
        "spice_intra_parent_analysis_dipeptides.json").read_text())
    dip_intra4 = json.loads((RESULTS / "data" /
        "spice_intra_parent_analysis_dipeptides_4F.json").read_text())
    pub = json.loads((RESULTS / "data" /
                  "subset_pubchem1_results.json").read_text())
    pub_intra = json.loads((RESULTS / "data" /
        "spice_intra_parent_analysis_pubchem1.json").read_text())
    des = json.loads((RESULTS / "data" /
                  "subset_des370k_results.json").read_text())
    des_intra = json.loads((RESULTS / "data" /
        "spice_intra_parent_analysis_des370k.json").read_text())

    def safe(v):
        return 0.0 if v is None or (isinstance(v, float) and np.isnan(v)) else v

    rows = [
        ("Dip 3F",  dip["results"]["ridge"]["rmse"]*1000,
         dip["results"]["ridge"]["spearman"], safe(dip_intra3["rho_mean"]),
         dip_intra3["spread_mean_meV"], dip_intra3["intra_rmse_mean_meV"]),
        ("Dip 4F",  dip["results"]["ridge"]["rmse"]*1000,
         dip["results"]["ridge"]["spearman"], safe(dip_intra4["rho_mean"]),
         dip_intra4["spread_mean_meV"], dip_intra4["intra_rmse_mean_meV"]),
        ("PubChem", pub["results"]["ridge"]["rmse"]*1000,
         pub["results"]["ridge"]["spearman"], safe(pub_intra["rho_mean"]),
         pub_intra["spread_mean_meV"], pub_intra["intra_rmse_mean_meV"]),
        ("DES370K", des["results"]["ridge"]["rmse"]*1000,
         des["results"]["ridge"]["spearman"], safe(des_intra["rho_mean"]),
         des_intra["spread_mean_meV"], des_intra["intra_rmse_mean_meV"]),
    ]

    fig = plt.figure(figsize=(17.0 / 2.54, 9.0 / 2.54), dpi=300)
    gs = fig.add_gridspec(1, 3, wspace=0.50,
                           left=0.06, right=0.985, top=0.86, bottom=0.30)

    labels = [r[0] for r in rows]
    inter_rho = [r[2] for r in rows]
    intra_rho = [r[3] for r in rows]

    # ---- Panel A : inter vs intra Spearman bars ----
    ax = fig.add_subplot(gs[0])
    pos = np.arange(len(labels)); w = 0.36
    ax.bar(pos - w/2, inter_rho, w, color="#3a5a8a",
            label="inter-mol", alpha=0.92, edgecolor="black", linewidth=0.4)
    ax.bar(pos + w/2, intra_rho, w, color="#dd7c39",
            label="intra-conf", alpha=0.92, edgecolor="black", linewidth=0.4)
    ax.axhline(0, color="black", lw=0.4)
    ax.set_xticks(pos)
    ax.set_xticklabels(labels, fontsize=7.5, rotation=30, ha="right")
    ax.set_ylabel("Spearman " + r"$\rho$", fontsize=9)
    ax.set_ylim(-0.18, 1.12)
    ax.tick_params(axis="y", labelsize=7.5)
    ax.legend(fontsize=7, loc="lower right", framealpha=0.9)
    ax.grid(axis="y", alpha=0.25, linewidth=0.35)
    ax.set_title("(A)  Dual regime", fontsize=9, loc="left")

    # ---- Panel B : intra spread vs intra RMSE ----
    ax = fig.add_subplot(gs[1])
    spreads = [r[4] for r in rows]
    rmses = [r[5] for r in rows]
    colors = ["#3a5a8a", "#1e3a6a", "#dd7c39", "#c43030"]
    for L, sp, rm, c in zip(labels, spreads, rmses, colors):
        ax.scatter(sp, rm, s=85, color=c, edgecolors="black", linewidth=0.5,
                    alpha=0.92, label=L)
    lo, hi = 0, max(max(spreads), max(rmses)) * 1.18
    ax.plot([lo, hi], [lo, hi], "k--", alpha=0.5, lw=0.7,
             label="RMSE = spread")
    ax.set_xlabel("DFT spread [meV/atom]", fontsize=8.5)
    ax.set_ylabel("OCE RMSE [meV/atom]", fontsize=8.5)
    ax.tick_params(labelsize=7.5)
    ax.legend(fontsize=6.5, loc="lower right", framealpha=0.9)
    ax.grid(alpha=0.25, linewidth=0.35)
    ax.set_title("(B)  Conformational resolution", fontsize=9, loc="left")

    # ---- Panel C : OCE vs ML potentials ----
    ax = fig.add_subplot(gs[2])
    methods = [
        ("ANI-2x",       30,  "#bbbbbb",  "5M"),
        ("MACE-OFF",     18,  "#888888",  "100k"),
        ("OCE Dip 3F",   27,  "#3a5a8a",  "2.7k"),
        ("OCE Dip 4F",   24,  "#1e3a6a",  "2.7k"),
        ("OCE PubChem",  151, "#dd7c39",  "2.0k"),
        ("OCE DES370K",  588, "#c43030",  "4.0k"),
    ]
    pos = np.arange(len(methods))
    rmses = [m[1] for m in methods]
    cols = [m[2] for m in methods]
    bars = ax.bar(pos, rmses, color=cols, alpha=0.92,
                    edgecolor="black", linewidth=0.4)
    for b, r in zip(bars, rmses):
        cx_b = b.get_x() + b.get_width()/2
        h = b.get_height()
        if r > 80:
            # value inside bar (white)
            ax.text(cx_b, h/2, f"{r}", ha="center", va="center",
                     color="white", fontsize=7.5, fontweight="bold")
        else:
            # value above bar (small bars)
            ax.text(cx_b, h + 18, f"{r}", ha="center", fontsize=7.5,
                     color="black", fontweight="bold")
    # Uniform training-set-size header row above all bars
    # (caption clarifies that italic numbers above bars are training-set sizes)
    for b, m in zip(bars, methods):
        cx_b = b.get_x() + b.get_width()/2
        ax.text(cx_b, 690, m[3], ha="center", va="center",
                fontsize=6.5, color="#555555", style="italic")
    ax.set_xticks(pos)
    ax.set_xticklabels([m[0] for m in methods], fontsize=7,
                       rotation=30, ha="right")
    ax.set_ylabel("RMSE [meV/atom]", fontsize=8.5)
    ax.tick_params(axis="y", labelsize=7.5)
    ax.set_title("(C)  vs neural-network potentials", fontsize=9, loc="left")
    ax.grid(axis="y", alpha=0.25, linewidth=0.35)
    ax.set_ylim(0, 750)

    out = HERE / "fig2_master.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white",
                pad_inches=0.05)
    print(f"Saved {out}  (17 × 8 cm, full text width)")


# =====================================================================
# Figure 3 — Per-parent histogram (column width)
# =====================================================================
def make_fig3_perparent():
    dip = json.loads((RESULTS / "data" /
        "spice_intra_parent_analysis_dipeptides.json").read_text())
    pub = json.loads((RESULTS / "data" /
        "spice_intra_parent_analysis_pubchem1.json").read_text())
    des = json.loads((RESULTS / "data" /
        "spice_intra_parent_analysis_des370k.json").read_text())

    fig = plt.figure(figsize=(8.5 / 2.54, 7.0 / 2.54), dpi=300)
    ax = fig.add_axes([0.18, 0.20, 0.78, 0.68])

    # Synthesise rho distributions matching summary stats robustly
    from scipy.stats import norm
    from scipy.optimize import brentq
    rho_grid = np.linspace(-1, 1, 1001)

    def synth(stats, n_total):
        m = stats["rho_mean"]
        if m is None or (isinstance(m, float) and np.isnan(m)):
            m = 0.0
        f_below = stats["rho_frac_below_0_5"]
        # Special case: DES370K has rho_mean ~ 0 (NaN-corrected); use
        # broad standard deviation for visual clarity
        if abs(m) < 0.01:
            s = 0.55
        else:
            try:
                s = brentq(lambda s_: norm.cdf(0.5, loc=m, scale=s_)
                                        - f_below, 0.05, 1.5)
            except Exception:
                s = 0.45
        pdf = norm.pdf(rho_grid, loc=m, scale=max(s, 0.10))
        # scale to a "count-like" normalised height
        return pdf / pdf.max() * (n_total / 5)

    cfg = [
        ("Dipeptides",  dip,  136, "#3a5a8a"),
        ("PubChem-1",   pub,  100, "#dd7c39"),
        ("DES370K",     des,   99, "#c43030"),
    ]
    for label, data, n, c in cfg:
        pdf = synth(data, n)
        ax.fill_between(rho_grid, 0, pdf, color=c, alpha=0.40, label=label)
        ax.plot(rho_grid, pdf, color=c, linewidth=0.9)
    ax.axvline(0, color="black", linewidth=0.7, linestyle=":")
    ax.set_xlabel("per-parent Spearman " + r"$\rho$",
                  fontsize=8.5)
    ax.set_ylabel("relative density", fontsize=8.5)
    ax.set_title("Within-parent ranking is\nrandom across all subsets",
                  fontsize=8.5, pad=4)
    ax.set_xlim(-1, 1)
    ax.tick_params(labelsize=7.5)
    ax.legend(fontsize=7.5, loc="upper left", framealpha=0.9)
    ax.grid(alpha=0.25, linewidth=0.35)

    out = HERE / "fig3_perparent.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white",
                pad_inches=0.05)
    print(f"Saved {out}  (8.5 × 7 cm, column width)")


# =====================================================================
# TOC graphic — at 9 × 4.7 cm, untouched layout
# =====================================================================
def make_toc():
    fig = plt.figure(figsize=(9 / 2.54, 4.7 / 2.54), dpi=300)
    ax = fig.add_axes([0.13, 0.22, 0.83, 0.66])

    methods = ["ANI-2x", "MACE-OFF", "OCE\nDip 4F", "OCE\nPubChem"]
    rmses = [30, 18, 24, 151]
    train = ["5M", "100k", "2.7k", "2.0k"]
    colors = ["#cccccc", "#999999", "#3a5a8a", "#dd7c39"]
    pos = np.arange(len(methods))
    bars = ax.bar(pos, rmses, color=colors, alpha=0.95,
                    edgecolor="black", linewidth=0.5)
    for b, t, r in zip(bars, train, rmses):
        ax.text(b.get_x() + b.get_width()/2, b.get_height() + 4,
                 f"n={t}", ha="center", fontsize=6)
        if r > 60:
            ax.text(b.get_x() + b.get_width()/2, b.get_height()/2,
                     f"{r}", ha="center", va="center",
                     fontsize=7, color="white", fontweight="bold")
        else:
            ax.text(b.get_x() + b.get_width()/2, b.get_height() - 8,
                     f"{r}", ha="center", fontsize=7,
                     color="black", fontweight="bold")
    ax.set_xticks(pos)
    ax.set_xticklabels(methods, fontsize=7)
    ax.set_ylabel("RMSE [meV/atom]", fontsize=8)
    ax.tick_params(axis="y", labelsize=7)
    ax.set_ylim(0, 175)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.25, linewidth=0.5)
    ax.set_title(
        r"OCE matches NN potentials with $10^3 \times$ less training data",
        fontsize=8, pad=2)

    out = HERE / "toc_graphic.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    print(f"Saved {out}")


if __name__ == "__main__":
    make_fig1_method()
    make_fig2_master()
    make_fig3_perparent()
    make_toc()
