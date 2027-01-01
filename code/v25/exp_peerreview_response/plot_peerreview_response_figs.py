# -*- coding: utf-8 -*-
"""Generate 2 publication-grade supplementary composite figures in exact manuscript style
(matching FigS1_V25_Audit.pdf: Okabe-Ito palette, DejaVu Sans, crisp spines & grid):
  - FigS_PR1_Ablation_OOD_Noise.pdf/.png (6 panels a-f):
      a: V25 ablations, classical POD(4), & parameter-matched MLP across cohorts
      b: Stratified (Full V25 - V25 tree stream) win/loss boundary across provenance & OOD tail
      c: Near-ambient anchor noise propagation (0-5%): V25 vs clipped cold-slope
      d: Anchor step guidance (dT01) under 3% anchor noise
      e: Real Cp(T) corpus audit (588 curves, 11,969 pts): Debye-Sommerfeld vs constant Cp
      f: Representative real Netzsch LFA-467 raw transient pulse waveforms
  - FigS_PR2_Active_Conformal_DOA.pdf/.png (6 panels a-f):
      a: Active acquisition (B=0.5) vs D-Optimal & 50-seed random violin distributions
      b: Netzsch LFA-467 4-sample carousel (m=4) Wall-Time vs Accuracy Pareto frontier
      c: Conformal sharpness (50% & 90% median relative half-width %) vs physical scatter
      d: Temporal drift (LFA 2023+) & prospective blind (276 curves) 90% conformal coverage
      e: Domain of applicability along extrapolation horizon Tq/T1
      f: Domain of applicability along near-ambient cold slope |s0|
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "code"))

from pulse_therm.learning.evaluate_curve_study import local_reference

OUT = ROOT / "outputs/peerreview_response"

# Exact FigS1_V25_Audit.pdf visual system (Okabe-Ito colorblind-safe palette)
mpl.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.2,
    "axes.labelsize": 9.6,
    "axes.titlesize": 10.4,
    "xtick.labelsize": 8.2,
    "ytick.labelsize": 8.2,
    "legend.fontsize": 7.5,
    "axes.linewidth": 0.9,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_TEAL = "#009E73"
C_PURPLE = "#CC79A7"
C_GOLD = "#E69F00"
C_GRAY = "#7F8C8D"
C_NAVY = "#1F3A5F"


def style_ax(ax, panel_label: str, title: str, grid_axis: str = "y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis:
        ax.grid(axis=grid_axis, linestyle="--", alpha=0.30, linewidth=0.7)
        ax.set_axisbelow(True)
    ax.set_title(title, fontweight="bold", pad=8)
    ax.text(-0.13, 1.07, panel_label, transform=ax.transAxes, fontsize=14.0, fontweight="bold", va="bottom", ha="left")


def plot_fig2_ablation_noise():
    ab = pd.read_csv(OUT / "exp1_v25_ablations_and_pod.csv")
    st = pd.read_csv(OUT / "exp1_v25_vs_gbdt_stratified.csv")
    ns = pd.read_csv(OUT / "exp4a_anchor_noise_propagation.csv")
    sp = pd.read_csv(OUT / "exp4a_anchor_noise_by_dT01.csv")
    cp = pd.read_csv(OUT / "exp4b_cp_bridge_audit.csv")

    fig, axes = plt.subplots(2, 3, figsize=(14.4, 8.4), dpi=220)
    plt.subplots_adjust(left=0.08, right=0.985, top=0.925, bottom=0.09, wspace=0.29, hspace=0.38)

    # Panel a: V25 ablations, POD(4), & param-matched MLP
    ax = axes[0, 0]
    short_names = [
        "POD(4)+Ridge", "POD(4)+GBDT", "Param-MLP", "Basis (uncon.)",
        "Basis (V25)", "V25 tree stream", "V25 no-gate", "Full V25"
    ][:len(ab)]
    y_pos = np.arange(len(ab))
    h = 0.26
    ax.barh(y_pos + h, np.clip(ab["unseen_r2"], -0.5, 1.0), h, label="Unseen pubs", color=C_BLUE, edgecolor="white", linewidth=0.5)
    ax.barh(y_pos, np.clip(ab["new10_r2"], -0.5, 1.0), h, label="10 New DBs", color=C_GOLD, edgecolor="white", linewidth=0.5)
    ax.barh(y_pos - h, np.clip(ab["local_r2"], -0.5, 1.0), h, label="LFA-467", color=C_TEAL, edgecolor="white", linewidth=0.5)
    ax.axvline(0.0, color="#333", linewidth=0.8)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(short_names, fontsize=7.9)
    ax.set_xlim(-0.55, 0.92)
    ax.set_xlabel(r"Zero-shot $R^2_{\Delta}$ (clipped at $-0.5$)")
    ax.legend(loc="lower right", frameon=False, ncol=1)
    style_ax(ax, "a", "V25 ablations, POD & param-matched MLP", grid_axis="x")

    # Panel b: Stratified (Full V25 - V25 tree stream) win/loss boundary
    ax = axes[0, 1]
    loc_v25 = float(ab.loc[ab["method"].str.contains("Full"), "local_r2"].iloc[0])
    loc_gb = float(ab.loc[ab["method"].str.contains("tree stream"), "local_r2"].iloc[0])
    def _get_delta(cohort, axis, substr):
        return float(st[(st["cohort"] == cohort) & (st["axis"] == axis) & (st["bin"].str.contains(substr, regex=False))]["delta_v25_minus_gbdt"].iloc[0])

    labs = ["Starry\nHoldout", "6 Seen\nLibs", "10 New\nDBs", "Unseen\nTop-10%", "Unseen\n≥2.5×", "LFA-467\n(All)"]
    vals = [
        _get_delta("external", "provenance", "Starrydata2"),
        _get_delta("external", "provenance", "6_Seen"),
        _get_delta("external", "provenance", "10_New"),
        _get_delta("unseen", "s_OOD", "Top-10"),
        _get_delta("unseen", "Tq/T1", ">=2.5x"),
        loc_v25 - loc_gb,
    ]
    cols = [C_TEAL if v >= 0 else C_ORANGE for v in vals]
    x = np.arange(len(vals))
    bars = ax.bar(x, vals, color=cols, width=0.58, edgecolor="white", linewidth=0.6)
    ax.axhline(0.0, color="#333", linewidth=0.8)
    for b, v in zip(bars, vals):
        ax.text(
            b.get_x() + b.get_width() / 2,
            v + (0.0011 if v >= 0 else -0.0011),
            f"{v:+.3f}",
            ha="center",
            va="bottom" if v >= 0 else "top",
            fontsize=7.6,
            fontweight="bold",
            color=C_NAVY if v >= 0 else C_ORANGE,
        )
    ax.set_ylim(-0.011, 0.036)
    ax.set_xticks(x)
    ax.set_xticklabels(labs, fontsize=7.6)
    ax.set_ylabel(r"$\Delta R^2_{\Delta}$ (Full V25 $-$ V25 tree stream)")
    style_ax(ax, "b", "OOD win/loss boundary vs V25 tree stream", grid_axis="y")

    # Panel c: Near-ambient anchor noise propagation (0-5%)
    ax = axes[0, 2]
    for cohort, clab, col, mk in [("unseen", "Unseen", C_BLUE, "o"), ("external", "External", C_GOLD, "s"), ("local", "LFA-467", C_TEAL, "^")]:
        s = ns[ns["cohort"] == cohort]
        ax.plot(s["anchor_noise_pct"], s["v25_r2_mean"], f"-{mk}", color=col, lw=2.0, ms=5.0, markeredgecolor="white", markeredgewidth=0.5, label=f"V25 ({clab})")
        ax.plot(s["anchor_noise_pct"], np.clip(s["cold_slope_r2_mean"], -2.2, 1.0), f"--{mk}", color=col, lw=1.3, ms=4.0, alpha=0.72, label=f"Cold-slope ({clab})")
    ax.axhline(0.0, color="#333", linewidth=0.8, linestyle=":")
    ax.set_ylim(-2.65, 0.92)
    ax.set_xlabel(r"Near-ambient anchor $(y_0, y_1)$ noise (%)")
    ax.set_ylabel(r"Zero-shot $R^2_{\Delta}$ (clipped at $-2.2$)")
    ax.legend(loc="lower left", frameon=False, ncol=2, fontsize=6.6)
    style_ax(ax, "c", "Near-ambient anchor noise propagation", grid_axis="y")

    # Panel d: Cold-step span dT01 at 3% anchor noise
    ax = axes[1, 0]
    sp_u = sp[sp["cohort"] == "unseen"]
    x = np.arange(len(sp_u))
    w = 0.36
    b1 = ax.bar(x - w / 2, sp_u["v25_medape"], w, color=C_BLUE, edgecolor="white", linewidth=0.6, label="PhysBasisOp-V25")
    b2 = ax.bar(x + w / 2, sp_u["cold_slope_medape"], w, color=C_ORANGE, edgecolor="white", linewidth=0.6, label="Clipped cold-slope")
    for bar in b1:
        v = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.4, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=C_NAVY)
    for bar in b2:
        v = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.4, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.2, color="#444")
    ax.set_ylim(0, 25.0)
    ax.set_xticks(x)
    ax.set_xticklabels([s.replace(">=", "≥") for s in sp_u["dT01_bin"]])
    ax.set_xlabel(r"Near-ambient anchor step $\Delta T_{01} = T_1 - T_0$")
    ax.set_ylabel("MedAPE at 3% anchor noise (%)")
    ax.legend(loc="upper right", frameon=False)
    style_ax(ax, "d", r"Anchor step guidance ($\Delta T_{01} \geq 40$ K)", grid_axis="y")

    # Panel e: Real Cp(T) corpus audit
    ax = axes[1, 1]
    cp_sub = cp.iloc[1:]
    x = np.arange(len(cp_sub))
    w = 0.36
    b1 = ax.bar(x - w / 2, cp_sub["cp_bridge_medape_pct"], w, color=C_TEAL, edgecolor="white", linewidth=0.6, label="Debye–Sommerfeld bridge")
    b2 = ax.bar(x + w / 2, cp_sub["const_cp_medape_pct"], w, color=C_GRAY, edgecolor="white", linewidth=0.6, label=r"Constant $C_p$ assumption")
    for bar in b1:
        v = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.6, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=C_NAVY)
    for bar in b2:
        v = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.6, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.4, color="#444")
    ax.set_ylim(0, 38.5)
    ax.set_xticks(x)
    ax.set_xticklabels(["1.0–1.5×", "1.5–2.0×", "≥2.0×"])
    ax.set_xlabel(r"Temperature ratio $T_q / T_1$")
    ax.set_ylabel(r"Relative $\Delta C_p$ MedAPE (%)")
    ax.legend(loc="upper left", frameon=False)
    style_ax(ax, "e", r"Real $C_p(T)$ audit (588 curves, 11,969 pts)", grid_axis="y")

    # Panel f: Representative real Netzsch LFA-467 raw transient pulse waveforms
    ax = axes[1, 2]
    tl = local_reference()[0]
    waves = tl["curves"]
    t_norm = np.linspace(0, 1, waves.shape[-1])
    picks = [0, 120, 310, 520]
    wcols = [C_BLUE, C_TEAL, C_GOLD, C_ORANGE]
    for pi, col in zip(picks, wcols):
        w1 = waves[pi, 1, 0, :]
        t1_raw = float(tl["support_T"][pi, 1])
        t1k = t1_raw + 273.15 if t1_raw < 200.0 else t1_raw
        ax.plot(t_norm, w1, color=col, lw=1.7, label=f"Spec #{pi} ({t1k:.0f} K)")
    ax.set_xlabel(r"Normalized pulse time $t / t_{\mathrm{end}}$")
    ax.set_ylabel("Normalized LFA-467 detector signal")
    ax.legend(loc="lower right", frameon=False, fontsize=7.4)
    style_ax(ax, "f", "Representative LFA-467 raw pulse waveforms", grid_axis="y")

    for target_pdf, target_png in [
        (OUT / "FigS_PR1_Ablation_OOD_Noise.pdf", OUT / "FigS_PR1_Ablation_OOD_Noise.png"),
    ]:
        fig.savefig(target_pdf)
        fig.savefig(target_png, dpi=220)
    plt.close(fig)


def plot_fig3_active_conformal_doa():
    pol = pd.read_csv(OUT / "exp2_active_dopt_comparison.csv")
    seeds = pd.read_csv(OUT / "exp2_random_50seeds.csv")
    par = pd.read_csv(OUT / "exp2_lfa_walltime_pareto.csv")
    conf = pd.read_csv(OUT / "exp3_conformal_sharpness_temporal.csv")
    doa = pd.read_csv(OUT / "exp5a_domain_of_applicability_4d.csv")

    fig, axes = plt.subplots(2, 3, figsize=(14.4, 8.4), dpi=220)
    plt.subplots_adjust(left=0.07, right=0.985, top=0.925, bottom=0.09, wspace=0.29, hspace=0.38)

    # Panel a: Active acquisition at B=0.5 (50-seed random violin + D-Optimal + V25 UQ)
    ax = axes[0, 0]
    cohorts = ["Unseen_Pubs", "External_Clean", "ThirdParty_16", "New_10_DBs"]
    clabs = ["Unseen\npubs", "External\nclean", "16 Third-\nparty", "10 New\nDBs"]
    x = np.arange(len(cohorts))
    data_v = [seeds[seeds["cohort"] == c]["r2"].values for c in cohorts]
    vp = ax.violinplot(data_v, positions=x, widths=0.46, showmedians=True)
    for body in vp["bodies"]:
        body.set_facecolor(C_GRAY)
        body.set_edgecolor("#555")
        body.set_alpha(0.45)
    for part in ("cbars", "cmins", "cmaxes", "cmedians"):
        if part in vp:
            vp[part].set_color("#444")
            vp[part].set_linewidth(1.0)
    dopt_y = [float(pol[(pol["cohort"] == c) & (pol["budget"] == 0.5) & (pol["policy"] == "D-Optimal_Design")]["r2"].iloc[0]) for c in cohorts]
    v25_y = [float(pol[(pol["cohort"] == c) & (pol["budget"] == 0.5) & (pol["policy"] == "V25_Calibrated_UQ")]["r2"].iloc[0]) for c in cohorts]
    ax.scatter(x, dopt_y, color=C_PURPLE, edgecolor="white", linewidth=0.6, marker="D", s=52, zorder=5, label="D-Optimal design")
    ax.scatter(x, v25_y, color=C_BLUE, edgecolor="white", linewidth=0.6, marker="o", s=64, zorder=6, label="V25 calibrated UQ")
    ax.scatter([], [], color=C_GRAY, alpha=0.55, s=48, label="Random (50 seeds)")
    for xi, vy in zip(x, v25_y):
        ax.text(xi, vy + 0.024, f"{vy:.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=C_NAVY)
    ax.set_ylim(0.28, 1.04)
    ax.set_xticks(x)
    ax.set_xticklabels(clabs)
    ax.set_ylabel(r"Half-budget ($B=0.5$) $R^2_{\Delta}$")
    ax.legend(loc="lower left", frameon=False)
    style_ax(ax, "a", "Active acquisition vs D-Optimal & random", grid_axis="y")

    # Panel b: LFA-467 Multi-sample carousel (m=4) Wall-Time Pareto
    ax = axes[0, 1]
    for cname, clab, col, mk in [("External_Clean", "External clean", C_BLUE, "o"), ("New_10_DBs", "10 New DBs", C_TEAL, "s")]:
        s = par[(par["cohort"] == cname) & (par["carousel_m"] == 4) & (par["policy"] == "V25_UQ_Batched")]
        s2 = par[(par["cohort"] == cname) & (par["carousel_m"] == 4) & (par["policy"] == "V25_UQ_2/1/0_Batched")]
        ax.plot(100.0 - s["time_saved_vs_full6_pct"], s["r2"], f"-{mk}", color=col, lw=2.0, ms=5.0, markeredgecolor="white", markeredgewidth=0.5, label=f"{clab} (0/1 batched)")
        ax.scatter(100.0 - s2["time_saved_vs_full6_pct"], s2["r2"], color=C_ORANGE if cname == "External_Clean" else C_GOLD, marker="*", s=145, edgecolor="#111", lw=0.7, zorder=7, label=f"{clab} (2/1/0 batched)")
    ax.annotate("543.6 h vs 628.3 h\n($R^2_\\Delta=0.974$)", xy=(31.5, 0.9737), xytext=(15.5, 0.44),
                fontsize=7.3, fontweight="bold", color=C_NAVY,
                arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=0.9))
    ax.set_xlabel("LFA-467 furnace wall time (% of full 6-step, $m=4$)")
    ax.set_ylabel(r"Pooled $R^2_{\Delta}$")
    ax.set_ylim(0.10, 1.04)
    ax.legend(loc="lower right", frameon=False, fontsize=7.0)
    style_ax(ax, "b", "LFA-467 carousel ($m=4$) wall-time Pareto", grid_axis="y")

    # Panel c: Conformal Sharpness (50% & 90% median relative half-width %)
    ax = axes[0, 2]
    c_list = ["Unseen_Pubs", "External_Clean", "External_10_New_DBs", "LFA467_All", "LFA467_Temporal_2023+"]
    c_labs = ["Unseen", "External", "10 New\nDBs", "LFA-467", "LFA\n2023+"]
    blind_rows = conf[conf["cohort"].str.startswith("Prospective_Blind")]
    if len(blind_rows) > 0:
        c_list.append(blind_rows["cohort"].iloc[0])
        c_labs.append("Blind\n2026")
    hw50 = [float(conf[(conf["cohort"] == c) & (conf["method"] == "OOD_Modulated_Conformal_50")]["med_rel_hw_pct"].iloc[0]) for c in c_list]
    hw90 = [float(conf[(conf["cohort"] == c) & (conf["method"] == "OOD_Modulated_Conformal_90")]["med_rel_hw_pct"].iloc[0]) for c in c_list]
    x = np.arange(len(c_list))
    w = 0.36
    ax.bar(x - w / 2, hw50, w, color=C_BLUE, edgecolor="white", linewidth=0.6, label="50% interval half-width")
    ax.bar(x + w / 2, hw90, w, color=C_TEAL, edgecolor="white", linewidth=0.6, label="90% interval half-width")
    ax.axhspan(3, 5, color=C_GRAY, alpha=0.22, label="LFA repeatability (3–5%)")
    ax.axhspan(20, 26, color=C_GOLD, alpha=0.18, label="Cross-lab scatter (20–26%)")
    for xi, v90 in zip(x, hw90):
        ax.text(xi + w / 2, v90 + 0.6, f"{v90:.1f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=C_NAVY)
    ax.set_ylim(0, 42.0)
    ax.set_xticks(x)
    ax.set_xticklabels(c_labs, fontsize=7.6)
    ax.set_ylabel("Median relative half-width (%)")
    ax.legend(loc="upper right", frameon=False, ncol=1, fontsize=6.9)
    style_ax(ax, "c", "Conformal sharpness vs physical scatter", grid_axis="y")

    # Panel d: Empirical 90% coverage across temporal drift & blind cohorts
    ax = axes[1, 0]
    cov_u = [float(conf[(conf["cohort"] == c) & (conf["method"] == "Unmodulated_Conformal_90")]["empirical_cov_pct"].iloc[0]) for c in c_list]
    cov_m = [float(conf[(conf["cohort"] == c) & (conf["method"] == "OOD_Modulated_Conformal_90")]["empirical_cov_pct"].iloc[0]) for c in c_list]
    ax.plot(x, cov_u, "--s", color=C_GRAY, lw=1.5, ms=4.8, label="Unmodulated conformal")
    ax.plot(x, cov_m, "-o", color=C_BLUE, lw=2.1, ms=5.5, markeredgecolor="white", markeredgewidth=0.5, label="OOD-modulated conformal")
    ax.axhline(90.0, color=C_ORANGE, lw=1.1, ls=":", label="Nominal 90% target")
    for xi, cm in zip(x, cov_m):
        ax.text(xi, cm + 1.0, f"{cm:.1f}%", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=C_NAVY)
    ax.set_xlim(-0.45, len(c_list) - 0.55)
    ax.set_xticks(x)
    ax.set_xticklabels(c_labs, fontsize=7.6)
    ax.set_ylim(75, 100.5)
    ax.set_ylabel("Empirical 90% coverage (%)")
    ax.legend(loc="lower left", frameon=False)
    style_ax(ax, "d", "Temporal drift & prospective blind coverage", grid_axis="y")

    # Panel e: 4D DOA - Tq/T1 ratio
    ax = axes[1, 1]
    d_t = doa[doa["axis"] == "Tq/T1_ratio"]
    xt = np.arange(len(d_t))
    b1 = ax.bar(xt - 0.19, d_t["medape_pct"], 0.36, color=C_BLUE, edgecolor="white", linewidth=0.6, label="MedAPE (%)")
    b2 = ax.bar(xt + 0.19, d_t["severe50_pct"], 0.36, color=C_ORANGE, edgecolor="white", linewidth=0.6, label="Severe >50% (%)")
    for bar in b2:
        v = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.2, color=C_ORANGE, fontweight="bold")
    ax.set_ylim(0, 30.0)
    ax.set_xticks(xt)
    ax.set_xticklabels([s.replace("x", "×").replace(">=", "≥") for s in d_t["bin"]], fontsize=7.8)
    ax.set_xlabel(r"Extrapolation horizon $T_q / T_1$")
    ax.set_ylabel("Error / failure rate (%)")
    ax.legend(loc="upper left", frameon=False)
    style_ax(ax, "e", "Domain of applicability: temperature horizon", grid_axis="y")

    # Panel f: 4D DOA - Cold slope |s0|
    ax = axes[1, 2]
    d_s = doa[doa["axis"] == "Cold_Slope_|s0|"]
    xs = np.arange(len(d_s))
    b1 = ax.bar(xs - 0.19, d_s["medape_pct"], 0.36, color=C_TEAL, edgecolor="white", linewidth=0.6, label="MedAPE (%)")
    b2 = ax.bar(xs + 0.19, d_s["severe50_pct"], 0.36, color=C_GOLD, edgecolor="white", linewidth=0.6, label="Severe >50% (%)")
    for bar in b2:
        v = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.35, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=C_NAVY)
    ax.set_ylim(0, 14.5)
    ax.set_xticks(xs)
    ax.set_xticklabels(["0–0.3\n(Flat)", "0.3–0.7\n(Mod.)", "0.7–1.2\n(Umklapp)", "≥1.2\n(Steep)"], fontsize=7.8)
    ax.set_xlabel(r"Near-ambient cold slope $|s_0|$")
    ax.set_ylabel("Error / failure rate (%)")
    ax.legend(loc="upper left", frameon=False)
    style_ax(ax, "f", "Domain of applicability: cold-slope regime", grid_axis="y")

    for target_pdf, target_png in [
        (OUT / "FigS_PR2_Active_Conformal_DOA.pdf", OUT / "FigS_PR2_Active_Conformal_DOA.png"),
    ]:
        fig.savefig(target_pdf)
        fig.savefig(target_png, dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    plot_fig2_ablation_noise()
    plot_fig3_active_conformal_doa()
    print("Saved FigS_PR1_Ablation_OOD_Noise and FigS_PR2_Active_Conformal_DOA in outputs/peerreview_response/")
