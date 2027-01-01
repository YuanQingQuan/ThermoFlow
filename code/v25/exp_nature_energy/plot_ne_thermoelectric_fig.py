# -*- coding: utf-8 -*-
"""Generate 6-panel publication-grade figure for the Nature Energy thermoelectric suite."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = ROOT / "outputs/nature_energy"
DATA = json.loads((OUT_DIR / "ne_thermoelectric_results.json").read_text(encoding="utf-8"))

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.4,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_NAVY = "#1B365D"
C_TEAL = "#008080"
C_CORAL = "#D95F02"
C_RED = "#B2182B"
C_GRAY = "#7F8C8D"
C_BLUE = "#3B7EA1"
C_GOLD = "#E6AB02"


def panel_label(ax, ch):
    ax.text(-0.14, 1.07, ch, transform=ax.transAxes, fontsize=11.5, fontweight="bold", va="top", ha="left")


def main():
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 7.6), dpi=300)
    plt.subplots_adjust(left=0.055, right=0.985, top=0.915, bottom=0.10, wspace=0.38, hspace=0.38)

    oot = DATA["unseen_publications"]
    ext = DATA["external_clean"]

    # ---------------- Panel a: Exp NE-1 zT_max MAE & zT(T) R2 ----------------
    ax = axes[0, 0]
    panel_label(ax, "a")
    m_keys = ["1_over_T", "ConstAnchor", "ColdSlope", "ThermoFlow_0p", "ThermoFlow_1p", "ThermoFlow_2p"]
    m_lbls = ["1/T", "Const", "Cold\nSlope", "TF\n(k=0)", "TF\n(k=1)", "TF\n(k=2)"]
    x = np.arange(len(m_keys))
    w = 0.36
    y_oot = [oot["methods"][k]["zt_max_MAE"] for k in m_keys]
    y_ext = [ext["methods"][k]["zt_max_MAE"] for k in m_keys]
    b1 = ax.bar(x - w / 2, y_oot, w, color=C_NAVY, label="Unseen pubs (n=1,054)", edgecolor="white", linewidth=0.5)
    b2 = ax.bar(x + w / 2, y_ext, w, color=C_TEAL, label="External clean (n=701)", edgecolor="white", linewidth=0.5)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.008, f"{h:.2f}", ha="center", va="bottom", fontsize=6.5)
    ax.set_xticks(x)
    ax.set_xticklabels(m_lbls)
    ax.set_ylabel(r"$zT_{\max}$ MAE (lower is better)")
    ax.set_ylim(0, 0.50)
    ax.set_title(r"Full $zT(T)$ & peak $zT_{\max}$ recovery", fontweight="bold")
    ax.legend(frameon=False, loc="upper right")
    ax.text(0.54, 0.62, "Zero-shot zT R²:\n0.963 (Unseen)\n0.908 (External)", transform=ax.transAxes,
            fontsize=7.3, bbox=dict(boxstyle="round,pad=0.3", facecolor="#F4F8FB", edgecolor=C_TEAL, lw=0.7))

    # ---------------- Panel b: Exp NE-2 T_opt MAE & Operational zT Retention ----------------
    ax = axes[0, 1]
    panel_label(ax, "b")
    t_oot = [oot["methods"][k]["Topt_MAE_K"] for k in m_keys]
    t_ext = [ext["methods"][k]["Topt_MAE_K"] for k in m_keys]
    ax.bar(x - w / 2, t_oot, w, color=C_NAVY, label="Unseen pubs", edgecolor="white", linewidth=0.5)
    ax.bar(x + w / 2, t_ext, w, color=C_TEAL, label="External clean", edgecolor="white", linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(m_lbls)
    ax.set_ylabel(r"Optimal temperature $T_{\mathrm{opt}}$ MAE (K)")
    ax.set_ylim(0, 38)
    ax.set_title(r"Optimal operating $T_{\mathrm{opt}}$ & $zT$ retention", fontweight="bold")

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ret_oot = [oot["methods"][k]["Topt_zT_retained_mean_pct"] for k in m_keys]
    ret_ext = [ext["methods"][k]["Topt_zT_retained_mean_pct"] for k in m_keys]
    ax2.plot(x, ret_oot, "o-", color=C_CORAL, lw=1.6, ms=4.5, label=r"Retained $zT$ (Unseen)")
    ax2.plot(x, ret_ext, "s--", color=C_RED, lw=1.4, ms=4.0, label=r"Retained $zT$ (Ext.)")
    ax2.set_ylabel(r"Operational $zT_{\mathrm{true}}(\hat{T}_{\mathrm{opt}})/zT_{\max}$ (%)", color=C_RED)
    ax2.set_ylim(94.5, 100.3)
    ax2.tick_params(axis="y", colors=C_RED)
    ax.text(0.03, 0.14, r"Upturn law: $T_{\min}(\kappa) \leq T_{\mathrm{opt}}$" "\n90.1% Unseen | 87.9% Ext.",
            transform=ax.transAxes, fontsize=7.0,
            bbox=dict(boxstyle="round,pad=0.28", facecolor="#FFF8F0", edgecolor=C_CORAL, lw=0.7))
    ax2.legend(frameon=False, loc="lower right", fontsize=6.8)

    # ---------------- Panel c: Exp NE-3 Top-10% Screening Recall & zT>=1.0 F1 ----------------
    ax = axes[0, 2]
    panel_label(ax, "c")
    r10_oot = [oot["methods"][k]["top10_recall"] * 100 for k in m_keys]
    r10_ext = [ext["methods"][k]["top10_recall"] * 100 for k in m_keys]
    ax.plot(x, r10_oot, "o-", color=C_NAVY, lw=2.0, ms=5.5, label="Top-10% Recall (Unseen)")
    ax.plot(x, r10_ext, "s-", color=C_TEAL, lw=2.0, ms=5.5, label="Top-10% Recall (External)")
    f1_oot = [oot["methods"][k]["screening_thresholds"]["zt_ge_1.0"]["f1"] * 100 for k in m_keys]
    f1_ext = [ext["methods"][k]["screening_thresholds"]["zt_ge_1.0"]["f1"] * 100 for k in m_keys]
    ax.plot(x, f1_oot, "^--", color=C_CORAL, lw=1.4, ms=4.5, label=r"$zT_{\max} \geq 1.0$ F1 (Unseen)")
    ax.plot(x, f1_ext, "d--", color=C_GOLD, lw=1.4, ms=4.5, label=r"$zT_{\max} \geq 1.0$ F1 (External)")
    ax.axhline(90.0, color=C_GRAY, ls=":", lw=0.9)
    for idx in (0, 3, 4, 5):
        ax.annotate(f"{r10_ext[idx]:.1f}%", (x[idx], r10_ext[idx]), textcoords="offset points",
                    xytext=(0, -13 if idx in (0, 5) else 7), ha="center", fontsize=6.8, color=C_TEAL, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(m_lbls)
    ax.set_ylabel("Screening performance (%)")
    ax.set_ylim(42, 102)
    ax.set_title("High-zT material ranking & screening", fontweight="bold")
    ax.legend(frameon=False, loc="lower right", fontsize=6.8)

    # ---------------- Panel d: Exp NE-4 Device Efficiency Error Propagation ----------------
    ax = axes[1, 0]
    panel_label(ax, "d")
    e_oot = [oot["methods"][k]["eta_ioffe_MAE_pp"] for k in m_keys]
    e_ext = [ext["methods"][k]["eta_ioffe_MAE_pp"] for k in m_keys]
    b1 = ax.bar(x - w / 2, e_oot, w, color=C_NAVY, label=r"Ioffe $\eta_{\max}$ (Unseen)", edgecolor="white", linewidth=0.5)
    b2 = ax.bar(x + w / 2, e_ext, w, color=C_TEAL, label=r"Ioffe $\eta_{\max}$ (External)", edgecolor="white", linewidth=0.5)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.03, f"{h:.2f}", ha="center", va="bottom", fontsize=6.4)
    ax.set_xticks(x)
    ax.set_xticklabels(m_lbls)
    ax.set_ylabel(r"Device efficiency $\eta_{\max}$ MAE (pp)")
    ax.set_ylim(0, 1.98)
    ax.set_title(r"Device conversion efficiency $\eta_{\max}$ error", fontweight="bold")
    ax.legend(frameon=False, loc="upper right", fontsize=7.0)
    # Inset showing kappa error propagation curve
    ins = ax.inset_axes([0.46, 0.38, 0.50, 0.42])
    ep = oot["eta_error_propagation"]
    ks = [5, 10, 20, 30, 50]
    u_err = [ep[f"kappa_err_{k}pct"]["eta_MAE_pp_underest"] for k in ks]
    o_err = [ep[f"kappa_err_{k}pct"]["eta_MAE_pp_overest"] for k in ks]
    ins.plot(ks, u_err, "o-", color=C_RED, lw=1.3, ms=3.5, label=r"$-\Delta\kappa$")
    ins.plot(ks, o_err, "s--", color=C_BLUE, lw=1.2, ms=3.2, label=r"$+\Delta\kappa$")
    ins.set_xlabel(r"$|\Delta\kappa|$ (%)", fontsize=6.5, labelpad=1)
    ins.set_ylabel(r"$\Delta\eta$ (pp)", fontsize=6.5, labelpad=1)
    ins.tick_params(labelsize=6.0)
    ins.spines["top"].set_visible(False)
    ins.spines["right"].set_visible(False)
    ins.legend(frameon=False, fontsize=6.0, loc="upper left")
    ins.set_title(r"$\kappa \to \eta$ sensitivity", fontsize=6.8, pad=2)

    # ---------------- Panel e: Exp NE-5 Cross-Chemical-System Per-Family Blind Test ----------------
    ax = axes[1, 1]
    panel_label(ax, "e")
    fams = ["HalfHeusler", "Skutterudite", "Cu_Chalcogenide", "Mg_Zintl_Silicide", "Bi2Te3_Chalcogenide", "PbTe_Chalcogenide", "Oxide_Compound"]
    flbls = ["Half-Heusler", "Skutterudite", "Cu-Chalc.", "Mg-Zintl", "Bi2Te3", "PbTe", "Oxide"]
    f_1t = [oot["per_family"][f]["1_over_T"]["zt_max_MAE"] for f in fams]
    f_tf0 = [oot["per_family"][f]["ThermoFlow_0p"]["zt_max_MAE"] for f in fams]
    f_tf1 = [oot["per_family"][f]["ThermoFlow_1p"]["zt_max_MAE"] for f in fams]
    y = np.arange(len(fams))
    h = 0.26
    ax.barh(y - h, f_1t, h, color="#C9CDD2", label="1/T scaling", edgecolor="white", linewidth=0.4)
    ax.barh(y, f_tf0, h, color=C_CORAL, label="ThermoFlow (k=0)", edgecolor="white", linewidth=0.4)
    ax.barh(y + h, f_tf1, h, color=C_TEAL, label="ThermoFlow (k=1)", edgecolor="white", linewidth=0.4)
    ax.set_yticks(y)
    ax.set_yticklabels(flbls)
    ax.invert_yaxis()
    ax.set_xlabel(r"$zT_{\max}$ MAE across material families")
    ax.set_title("Cross-family & unseen-formula transfer", fontweight="bold")
    ax.legend(frameon=False, loc="lower right", fontsize=6.8)
    ax.text(0.45, 0.42, "Unseen Formulas (n=774/405):\nk=0 Top-10%: 83.1% / 80.0%\nk=1 Top-10%: 94.8% / 95.0%",
            transform=ax.transAxes, fontsize=6.8,
            bbox=dict(boxstyle="round,pad=0.28", facecolor="#F4F8FB", edgecolor=C_NAVY, lw=0.7))

    # ---------------- Panel f: Exp NE-6 Budget vs Decision-Error Pareto (External Clean) ----------------
    ax = axes[1, 2]
    panel_label(ax, "f")
    bp = ext["budget_pareto"]
    saved = [r["time_saved_vs_6step_pct"] for r in bp["PF_x_UQ_VOI"]]
    rec_rd = [r["top10_recall"] * 100 for r in bp["Random"]]
    rec_uq = [r["top10_recall"] * 100 for r in bp["ThermoFlow_UQ"]]
    rec_vi = [r["top10_recall"] * 100 for r in bp["PF_x_UQ_VOI"]]

    ax.plot(saved, rec_rd, "o--", color=C_GRAY, lw=1.5, ms=4.5, label="Random sampling")
    ax.plot(saved, rec_uq, "s-", color=C_BLUE, lw=1.8, ms=5.0, label="ThermoFlow UQ")
    ax.plot(saved, rec_vi, "D-", color=C_RED, lw=2.2, ms=5.5, label=r"$\mathrm{PF}\times\mathrm{UQ}$ (VOI)")
    # Highlight VOI 2/1/0 stratified star
    v210 = bp["VOI_210_B1"]
    ax.scatter([v210["time_saved_vs_6step_pct"]], [v210["top10_recall"] * 100], marker="*", s=160,
               color=C_GOLD, edgecolor=C_NAVY, lw=0.9, zorder=6, label="VOI 2/1/0 (B=1.0)")
    ax.annotate("B=0.2: 86.9% time saved\n91.4% Top-10% Recall!",
                xy=(saved[1], rec_vi[1]), xytext=(saved[1] - 25, rec_vi[1] - 6.5),
                arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.0),
                fontsize=7.0, fontweight="bold", color=C_RED,
                bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFF5F5", edgecolor=C_RED, lw=0.7))
    ax.set_xlabel("LFA-467 furnace time saved vs 6-step sweep (%)")
    ax.set_ylabel("Top-10% thermoelectric screening recall (%)")
    ax.set_xlim(48, 95)
    ax.set_ylim(79, 97)
    ax.set_title("Budget vs screening reliability Pareto (Ext.)", fontweight="bold")
    ax.legend(frameon=False, loc="lower left", fontsize=6.8)

    fig.suptitle("Nature Energy Thermoelectric Screening, Device Efficiency & Budget–Decision Pareto Evaluation (ThermoFlow)",
                 fontsize=11.5, fontweight="bold", y=0.98)

    pdf_path = OUT_DIR / "Fig_NE_Thermoelectric_Screening_draft.pdf"
    png_path = OUT_DIR / "Fig_NE_Thermoelectric_Screening_draft.png"
    fig.savefig(pdf_path, dpi=300)
    fig.savefig(png_path, dpi=300)
    plt.close(fig)
    print("Saved:", pdf_path, png_path)


if __name__ == "__main__":
    main()
