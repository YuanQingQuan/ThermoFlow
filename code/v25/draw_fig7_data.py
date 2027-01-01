"""Data-level reproduction of Fig. 7 from the frozen release artifacts.

This is not a pixel-identical redraw of the submitted figure.  It plots the
same three data panels from:
  * data/benchmarks/exp1_two_band_bte.json       (panel a)
  * data/benchmarks/exp2_blind_validation.json   (panel b)
  * data/benchmarks/v25_fig6_fig7c_results.json  (panel c, fig7c_info_theory)

The submitted PDF remains the authoritative artwork; this script exists so the
figure's numbers can be inspected and replotted from the release alone.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm

ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "data/benchmarks"
OUT = ROOT / "outputs/figures/Fig7_Theory_Blind_reproduced.pdf"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.0,
    "axes.titlesize": 8.5,
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.2,
    "ytick.labelsize": 7.2,
    "legend.fontsize": 6.8,
    "axes.linewidth": 0.8,
    "pdf.fonttype": 42,
})


def main():
    e1 = json.loads((BENCH / "exp1_two_band_bte.json").read_text())
    e2 = json.loads((BENCH / "exp2_blind_validation.json").read_text())
    e3 = json.loads((BENCH / "v25_fig6_fig7c_results.json").read_text())["fig7c_info_theory"]

    fig, axes = plt.subplots(1, 3, figsize=(12.4, 3.8), dpi=220)
    fig.subplots_adjust(left=0.055, right=0.985, top=0.86, bottom=0.16, wspace=0.30)

    # ---- Panel a: two-band BTE phase diagram ----
    ax = axes[0]
    kL = np.asarray(e1["grid_kL"], float)
    Eg = np.asarray(e1["grid_Eg"], float)
    ratio = np.asarray([[np.nan if v is None else v for v in row] for row in e1["grid_ratio"]], float)
    pi = np.asarray([[np.nan if v is None else v for v in row] for row in e1["grid_pi"]], float)
    norm = TwoSlopeNorm(vmin=0.80, vcenter=1.0, vmax=1.30)
    im = ax.pcolormesh(kL, Eg, ratio, cmap="RdBu_r", norm=norm, shading="auto")
    ax.contour(kL, Eg, pi, levels=[1.0], colors="k", linewidths=1.1, linestyles="--")
    ax.set_xscale("log")
    ax.set_xlabel(r"$\kappa_{L,300}$ (W m$^{-1}$ K$^{-1}$)")
    ax.set_ylabel(r"$E_g$ (eV)")
    ax.set_title(r"Two-band BTE: $T_{\min}/T_{S,\mathrm{peak}}$", fontweight="bold")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label(r"$T_{\min}/T_{S,\mathrm{peak}}$", fontsize=7.5)
    ax.text(0.03, 0.95, "a", transform=ax.transAxes, fontsize=13, fontweight="bold", va="top")

    # ---- Panel b: prospective blind test ----
    ax = axes[1]
    pts = e2["paired_scatter"]
    tk = np.asarray([p["T_kmin"] for p in pts], float)
    ts = np.asarray([p["T_Speak"] for p in pts], float)
    ax.scatter(tk, ts, s=18, c="#0072B2", alpha=0.75, edgecolor="white", linewidth=0.3)
    lo = min(tk.min(), ts.min()) - 20
    hi = max(tk.max(), ts.max()) + 20
    ax.plot([lo, hi], [lo, hi], "k--", lw=0.9, label=r"$T_{\min}=T_{S,\mathrm{peak}}$")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel(r"$T_{\min}$ (K)")
    ax.set_ylabel(r"$T_{S,\mathrm{peak}}$ (K)")
    ax.set_title(f"Prospective blind: N={len(pts)}, rho={e2['reg2_spearman_rho']:.3f}", fontweight="bold")
    ax.legend(frameon=False, loc="upper left")
    ax.text(0.03, 0.95, "b", transform=ax.transAxes, fontsize=13, fontweight="bold", va="top")

    ins = ax.inset_axes([0.58, 0.10, 0.38, 0.30])
    bins = e2["kappa_upturn_bins"]
    xs = np.arange(len(bins))
    ins.bar(xs, [b["pct"] for b in bins], color=["#009E73"] * (len(bins) - 1) + ["#D55E00"], width=0.65)
    ins.set_xticks(xs)
    ins.set_xticklabels([b["bin"] for b in bins], fontsize=6.2)
    ins.set_ylabel("upturn %", fontsize=6.5)
    ins.tick_params(axis="y", labelsize=6.0)
    ins.spines["top"].set_visible(False)
    ins.spines["right"].set_visible(False)

    # ---- Panel c: information bounds ----
    ax = axes[2]
    styles = {
        "oot_strict_clean": ("Unseen", "#0072B2", "o"),
        "external_clean": ("External", "#009E73", "s"),
        "local_all": ("LFA-467", "#D55E00", "^"),
    }
    for key, (label, color, marker) in styles.items():
        c = e3["cohorts"][key]
        ks = [0] + [r["k"] for r in c["posthoc_schur"]]
        r2 = [c["r2_zero_shot_grid"]] + [r["R2_bayes"] for r in c["posthoc_schur"]]
        ax.plot(ks, r2, marker=marker, color=color, lw=1.3, ms=4.2, label=f"{label} post-hoc")
        fk = sorted(int(k) for k in c["frozen_transfer"]["train"])
        fr = [c["frozen_transfer"]["train"][str(k)]["R2"] for k in fk]
        ax.plot([0] + fk, [c["r2_zero_shot_grid"]] + fr, marker=marker, color=color,
                lw=0.9, ls="--", ms=3.2, alpha=0.8, label=f"{label} frozen prior")
    ax.set_xlabel("probes $k$")
    ax.set_ylabel(r"$R^2_\Delta$")
    ax.set_ylim(0.62, 1.00)
    ax.set_title("Frozen-covariance information bound", fontweight="bold")
    ax.legend(frameon=False, fontsize=6.0, loc="lower right")
    ax.text(0.03, 0.95, "c", transform=ax.transAxes, fontsize=13, fontweight="bold", va="top")

    fig.savefig(OUT)
    plt.close(fig)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
