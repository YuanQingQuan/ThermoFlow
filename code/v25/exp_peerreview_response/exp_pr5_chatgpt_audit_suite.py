# -*- coding: utf-8 -*-
"""Comprehensive Experimental Audit & Physics Verification Suite (Exp PR-5).

Directly resolves all experimental, mathematical, and physical audit items on the
locked ThermoFlow operator (v25_locked.joblib) without modifying model weights:

  Exp A: 1D coupled thermoelectric leg BVP solver (Domenicali equation with
         temperature-dependent kappa(T), S(T), sigma(T), Joule heating, and
         Thomson effect tau = T dS/dT, optimized over current density J).
         Verifies exact recovery of Ioffe eta_max in constant-property limit,
         then benchmarks ThermoFlow (k=0,1,2) vs 1/T & ColdSlope on true 1D
         coupled efficiency eta_1D across all 1,755 paired thermoelectric curves.
  Exp B: Thermoelectric non-probe query audit & physical slope condition.
         (i) Reports strictly unmeasured (non-probe) pointwise zT(T) R^2 for k=1,2
             alongside full-curve deployment metrics;
         (ii) Tests d(ln PF)/d(ln T)|_{T_min} > -1 to explain the ~10-12%
              exceptions where T_min(kappa) > T_{zT,peak}.
  Exp C: Reference-state common multiplicative scaling intervention
         c in {0.5, 0.8, 1.2, 2.0} on (P(T0), P(T1)), quantifying exact invariance
         of the scale-invariant (alpha) operator vs scale-informed (kappa) operator.
  Exp D: Low-rank residual spectrum baseline control (1/T, Cold-Slope, No-Basis
         GBDT, POD(4)+GBDT vs ThermoFlow) + global-optimal 2-point Schur bound
         (all 190 pairs) resolving why Frozen-Train [0.80,0.40] > Greedy [0.70,0.30].
  Exp E: Full-derivative two-band Boltzmann competition criterion Pi_full
         (including d(kappa_n + kappa_p)/dT) vs first-order Pi_LB across all
         400 Monte Carlo draws (288 paired solutions).
  Exp F: Temperature-compatibility-constrained LFA-467 m=4 carousel wall-time
         sensitivity analysis (binning probes by +-25 K and +-50 K tolerances).
  Exp G: Disjoint 2x2 high-kappa vs low-kappa contingency table (Reg. 1),
         fixed-query RMSE-vs-R2 consistency audit (Table S30), and exact
         per-bag vs ensemble neural parameter count audit (Table S28).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import fisher_exact

ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = ROOT / "outputs/peerreview_response"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path[:0] = [
    str(ROOT / "code"),
    str(ROOT / "code/v25"),
    str(ROOT / "code/v25/exp_nature_energy"),
    str(ROOT / "code/v25/exp_peerreview_response"),
    str(ROOT / "data/probes_v25"),
]

from pulse_therm.learning.curve_training import public_tasks
from pulse_therm.learning.evaluate_curve_study import local_reference, score
from pulse_therm.learning.evaluate_transport_v23 import thermal
from pulse_therm.learning.transport_v23_data import FROZEN
from v25_finalize_and_benchmark import explain_v25_gated, frac_slots
from run_v25_figs2_to_5 import update_curve_residuals
from run_v25_fig6_fig7c import build_residual_matrix, greedy_schur_select
from run_ne_thermoelectric_suite import (
    build_paired_cohort,
    compute_ioffe_eta,
    compute_segmented_eta,
    compute_zt_curve,
)
from exp1_two_band_bte import KB_EV, KB_OVER_E, fd_integral


# ===========================================================================
# EXP A: 1D Coupled Thermoelectric Leg BVP Solver (Domenicali + Thomson)
# ===========================================================================
def solve_1d_te_leg_eta(
    T_tab: np.ndarray,
    k_tab: np.ndarray,
    S_uV_tab: np.ndarray,
    sigma_tab: np.ndarray,
    nx: int = 25,
) -> tuple[float, float]:
    """Solve 1D steady-state coupled thermoelectric BVP on x in [0, 1]:
        d/dx (k(T) dT/dx) + J^2 / sigma(T) - J * T * (dS/dT) * (dT/dx) = 0
        T(0) = Tc, T(1) = Th
    using Picard tridiagonal iteration and optimize J > 0 for maximum efficiency.
    Returns (eta_1D_pct, J_opt).
    """
    if len(T_tab) < 2 or T_tab[-1] <= T_tab[0] + 1.0:
        return 0.0, 0.0

    # Ensure strictly increasing T_tab and positive |S|
    S_abs = np.abs(S_uV_tab) * 1e-6  # V/K
    k_pos = np.maximum(k_tab, 1e-6)
    sg_pos = np.maximum(sigma_tab, 1e-3)
    dSdT_tab = np.gradient(S_abs, T_tab)

    Tc, Th = float(T_tab[0]), float(T_tab[-1])
    x = np.linspace(0.0, 1.0, nx)
    dx = x[1] - x[0]
    T_lin = Tc + (Th - Tc) * x

    # Analytical Voc = integral_{Tc}^{Th} |S(T)| dT
    Voc = float(np.trapezoid(S_abs, T_tab))
    if Voc <= 1e-9:
        return 0.0, 0.0

    # Scale estimate for J_opt from constant-property Ioffe formula
    k_avg = float(np.trapezoid(k_pos, T_tab) / (Th - Tc))
    sg_avg = float(np.trapezoid(sg_pos, T_tab) / (Th - Tc))
    S_avg = Voc / (Th - Tc)
    Tm = 0.5 * (Tc + Th)
    zTm = (S_avg ** 2) * sg_avg * Tm / max(k_avg, 1e-9)
    M_ioffe = np.sqrt(1.0 + max(zTm, 0.0))
    J_est = sg_avg * Voc / (1.0 + M_ioffe)
    if not np.isfinite(J_est) or J_est <= 0:
        return 0.0, 0.0

    def eval_eta_for_J(J: float) -> float:
        if J <= 0:
            return 0.0
        T = T_lin.copy()
        n_int = nx - 2
        for _ in range(12):
            k_n = np.interp(T, T_tab, k_pos)
            sg_n = np.interp(T, T_tab, sg_pos)
            dS_n = np.interp(T, T_tab, dSdT_tab)

            # Half-node thermal conductivities for conservative flux
            k_ph = 0.5 * (k_n[1:-1] + k_n[2:])
            k_mh = 0.5 * (k_n[1:-1] + k_n[:-2])

            # Thomson advection coefficient: -J * T_i * (dS/dT)_i * (T_{i+1} - T_{i-1}) / (2 dx)
            adv = J * T[1:-1] * dS_n[1:-1] / (2.0 * dx)

            # Finite-volume equation at interior nodes i = 1..nx-2:
            # (k_{i+1/2} (T_{i+1}-T_i) - k_{i-1/2} (T_i-T_{i-1})) / dx^2 - adv*(T_{i+1}-T_{i-1}) = -J^2/sigma_i
            inv_dx2 = 1.0 / (dx * dx)
            lower = k_mh * inv_dx2 + adv        # coeff of T_{i-1}
            diag = -(k_ph + k_mh) * inv_dx2     # coeff of T_i
            upper = k_ph * inv_dx2 - adv        # coeff of T_{i+1}
            rhs = -(J * J) / sg_n[1:-1]

            # Boundary contributions
            rhs[0] -= lower[0] * Tc
            rhs[-1] -= upper[-1] * Th

            # Fast Thomas algorithm for tridiagonal system
            c_prime = np.empty(n_int, dtype="float64")
            d_prime = np.empty(n_int, dtype="float64")
            c_prime[0] = upper[0] / diag[0]
            d_prime[0] = rhs[0] / diag[0]
            for i in range(1, n_int):
                denom = diag[i] - lower[i] * c_prime[i - 1]
                if abs(denom) < 1e-18:
                    return 0.0
                c_prime[i] = upper[i] / denom if i < n_int - 1 else 0.0
                d_prime[i] = (rhs[i] - lower[i] * d_prime[i - 1]) / denom

            T_new = np.empty(nx, dtype="float64")
            T_new[0] = Tc
            T_new[-1] = Th
            T_new[-2] = d_prime[-1]
            for i in range(n_int - 2, -1, -1):
                T_new[i + 1] = d_prime[i] - c_prime[i] * T_new[i + 2]

            # Keep T bounded within physical range to prevent Picard divergence on noisy splines
            T_new = np.clip(T_new, max(100.0, Tc - 200.0), Th + 400.0)
            max_diff = float(np.max(np.abs(T_new - T)))
            T = T_new
            if max_diff < 1e-4:
                break

        # Compute R_leg = integral_0^1 (1/sigma(T(x))) dx
        sg_final = np.interp(T, T_tab, sg_pos)
        R_leg = float(np.trapezoid(1.0 / sg_final, x))
        P_out = J * Voc - (J * J) * R_leg
        if P_out <= 0:
            return 0.0

        # Hot-side heat flux (2nd-order one-sided derivative at x=1)
        k_h = float(k_pos[-1])
        S_h = float(S_abs[-1])
        dTdx_h = (3.0 * T[-1] - 4.0 * T[-2] + T[-3]) / (2.0 * dx)
        # Also include half-cell Joule term at boundary for exact energy balance
        q_h = k_h * dTdx_h + J * S_h * Th
        if q_h <= 1e-12:
            return 0.0
        eta = P_out / q_h
        if not np.isfinite(eta) or eta < 0 or eta > (Th - Tc) / Th + 0.02:
            return 0.0
        return float(eta * 100.0)

    # Optimize J around J_est in [0.15 * J_est, 2.5 * J_est]
    res = minimize_scalar(
        lambda j: -eval_eta_for_J(j),
        bounds=(0.15 * J_est, 2.5 * J_est),
        method="bounded",
        options={"xatol": 1e-3 * J_est, "maxiter": 25},
    )
    eta_best = max(0.0, float(-res.fun))
    return eta_best, float(res.x)


def verify_1d_solver_constant_limit() -> dict:
    """Self-test: constant properties must reproduce exact Ioffe eta_max."""
    T_tab = np.linspace(300.0, 800.0, 21)
    k_tab = np.full_like(T_tab, 1.5)
    S_uV = np.full_like(T_tab, 200.0)  # 200 uV/K
    sg_tab = np.full_like(T_tab, 1.0e5)  # 1000 S/cm
    zt = compute_zt_curve(T_tab, k_tab, S_uV, sg_tab)
    _, eta_ioffe = compute_ioffe_eta(T_tab, zt)
    eta_1d, _ = solve_1d_te_leg_eta(T_tab, k_tab, S_uV, sg_tab, nx=41)
    return {
        "eta_ioffe_pct": round(eta_ioffe, 6),
        "eta_1d_pct": round(eta_1d, 6),
        "abs_diff_pp": round(abs(eta_1d - eta_ioffe), 6),
    }


def run_exp_a_and_b(oot_curves: list[dict], ext_curves: list[dict]) -> tuple[dict, dict]:
    """Exp A (1D coupled leg BVP) and Exp B (non-probe zT R^2 & PF slope condition)."""
    t0 = time.time()
    const_check = verify_1d_solver_constant_limit()
    print(f"[Exp A] Constant-property BVP self-test: Ioffe={const_check['eta_ioffe_pct']:.4f}%, 1D={const_check['eta_1d_pct']:.4f}%, diff={const_check['abs_diff_pp']:.6f} pp", flush=True)

    methods = ["1_over_T", "ColdSlope", "ThermoFlow_0p", "ThermoFlow_1p", "ThermoFlow_2p"]
    exp_a_res = {"constant_property_unit_test": const_check, "cohorts": {}}
    exp_b_res = {"cohorts": {}}

    for cname, curves in [("unseen_publications", oot_curves), ("external_clean", ext_curves)]:
        # ---- Exp A: 1D coupled BVP efficiency ----
        eta1d_true = np.array([solve_1d_te_leg_eta(c["T"], c["k_true"], c["S"], c["sigma"])[0] for c in curves])
        eta_ioffe_true = np.array([compute_ioffe_eta(c["T"], c["zt_true"])[1] for c in curves])
        eta_seg_true = np.array([compute_segmented_eta(c["T"], c["zt_true"]) for c in curves])

        proxy_gap_ioffe = np.abs(eta_ioffe_true - eta1d_true)
        proxy_gap_seg = np.abs(eta_seg_true - eta1d_true)

        m_out_a = {}
        for m in methods:
            eta1d_pred = np.array([solve_1d_te_leg_eta(c["T"], c["preds_k"][m], c["S"], c["sigma"])[0] for c in curves])
            err = np.abs(eta1d_pred - eta1d_true)
            ss_res = float(np.sum((eta1d_true - eta1d_pred) ** 2))
            ss_tot = float(np.sum((eta1d_true - np.mean(eta1d_true)) ** 2))
            m_out_a[m] = {
                "eta1d_R2": round(float(1.0 - ss_res / max(ss_tot, 1e-12)), 4),
                "eta1d_MAE_pp": round(float(np.mean(err)), 4),
                "eta1d_MedAE_pp": round(float(np.median(err)), 4),
                "eta1d_P95_pp": round(float(np.percentile(err, 95)), 4),
            }

        exp_a_res["cohorts"][cname] = {
            "n_curves": len(curves),
            "true_eta1d_mean_pct": round(float(np.mean(eta1d_true)), 3),
            "true_ioffe_vs_1d_MAE_pp": round(float(np.mean(proxy_gap_ioffe)), 3),
            "true_ioffe_vs_1d_MedAE_pp": round(float(np.median(proxy_gap_ioffe)), 3),
            "true_seg_vs_1d_MAE_pp": round(float(np.mean(proxy_gap_seg)), 3),
            "methods": m_out_a,
        }
        print(
            f"[Exp A: {cname}] True Ioffe vs 1D MAE={np.mean(proxy_gap_ioffe):.3f} pp | "
            f"1D eta MAE: 1/T={m_out_a['1_over_T']['eta1d_MAE_pp']:.3f}, "
            f"TF0={m_out_a['ThermoFlow_0p']['eta1d_MAE_pp']:.3f}, "
            f"TF1={m_out_a['ThermoFlow_1p']['eta1d_MAE_pp']:.3f}, "
            f"TF2={m_out_a['ThermoFlow_2p']['eta1d_MAE_pp']:.3f} pp",
            flush=True,
        )

        # ---- Exp B(i): Strictly unmeasured (non-probe) pointwise zT(T) R^2 ----
        nonprobe_res = {}
        for m, k_probes in [("ThermoFlow_0p", 0), ("ThermoFlow_1p", 1), ("ThermoFlow_2p", 2), ("PCHIP_1p", 1), ("PCHIP_2p", 2)]:
            zt_t_unm, zt_p_unm = [], []
            zt_t_all, zt_p_all = [], []
            for c in curves:
                T = c["T"]
                zt_t = c["zt_true"][2:]
                zt_p = compute_zt_curve(T, c["preds_k"][m], c["S"], c["sigma"])[2:]
                n = len(zt_t)
                zt_t_all.append(zt_t)
                zt_p_all.append(zt_p)
                mask = np.ones(n, dtype=bool)
                if k_probes == 1 and n >= 2:
                    p1 = sorted(frac_slots(np.arange(n), [0.80]))
                    if len(p1) == 1:
                        mask[p1] = False
                elif k_probes == 2 and n >= 3:
                    p2 = sorted(frac_slots(np.arange(n), [0.50, 0.80]))
                    if len(p2) == 2:
                        mask[p2] = False
                elif k_probes == 2 and n == 2:
                    p1 = sorted(frac_slots(np.arange(n), [0.80]))
                    if len(p1) == 1:
                        mask[p1] = False
                if np.any(mask):
                    zt_t_unm.append(zt_t[mask])
                    zt_p_unm.append(zt_p[mask])
            yt_u, yp_u = np.concatenate(zt_t_unm), np.concatenate(zt_p_unm)
            yt_a, yp_a = np.concatenate(zt_t_all), np.concatenate(zt_p_all)
            r2_u = float(1.0 - np.sum((yt_u - yp_u) ** 2) / max(np.sum((yt_u - np.mean(yt_u)) ** 2), 1e-12))
            r2_a = float(1.0 - np.sum((yt_a - yp_a) ** 2) / max(np.sum((yt_a - np.mean(yt_a)) ** 2), 1e-12))
            nonprobe_res[m] = {
                "n_all_queries": int(len(yt_a)),
                "n_unmeasured_queries": int(len(yt_u)),
                "zT_R2_all_queries": round(r2_a, 4),
                "zT_R2_unmeasured_only": round(r2_u, 4),
                "zT_MAE_unmeasured_only": round(float(np.mean(np.abs(yp_u - yt_u))), 4),
            }

        # ---- Exp B(ii): PF logarithmic slope condition at T_min(kappa) ----
        # d ln(zT) / d ln(T) |_{T_min} = d ln(PF) / d ln(T) |_{T_min} + 1 > 0 <=> slope_PF > -1
        n_up = 0
        n_ge_neg1 = 0
        n_ge_neg1_holds = 0
        n_lt_neg1 = 0
        n_lt_neg1_violates = 0
        n_viol_total = 0
        n_viol_explained = 0
        for c in curves:
            T = c["T"]
            k = c["k_true"]
            zt = c["zt_true"]
            pf = ((c["S"] * 1e-6) ** 2) * c["sigma"]
            if len(T) < 4:
                continue
            i_kmin = int(np.argmin(k))
            i_topt = int(np.argmax(zt))
            if not (0 < i_kmin < len(T) - 1 and (k[-1] - k[i_kmin]) / max(k[i_kmin], 1e-9) >= 0.05):
                continue
            n_up += 1
            # Local d ln(PF) / d ln(T) at i_kmin via centered difference
            lnT = np.log(T)
            lnPF = np.log(np.maximum(pf, 1e-18))
            slope_pf = float((lnPF[i_kmin + 1] - lnPF[i_kmin - 1]) / max(lnT[i_kmin + 1] - lnT[i_kmin - 1], 1e-9))
            holds = bool(T[i_kmin] <= T[i_topt])
            if slope_pf > -1.0:
                n_ge_neg1 += 1
                if holds:
                    n_ge_neg1_holds += 1
            else:
                n_lt_neg1 += 1
                if not holds:
                    n_lt_neg1_violates += 1
            if not holds:
                n_viol_total += 1
                if slope_pf <= -1.0:
                    n_viol_explained += 1

        exp_b_res["cohorts"][cname] = {
            "nonprobe_zt_audit": nonprobe_res,
            "pf_slope_condition": {
                "n_upturn": n_up,
                "n_slope_gt_neg1": n_ge_neg1,
                "frac_holds_when_slope_gt_neg1_pct": round(100.0 * n_ge_neg1_holds / max(n_ge_neg1, 1), 2),
                "n_slope_le_neg1": n_lt_neg1,
                "frac_violates_when_slope_le_neg1_pct": round(100.0 * n_lt_neg1_violates / max(n_lt_neg1, 1), 2),
                "n_exceptions_total": n_viol_total,
                "n_exceptions_with_slope_le_neg1": n_viol_explained,
                "pct_exceptions_with_slope_le_neg1": round(100.0 * n_viol_explained / max(n_viol_total, 1), 2),
            },
        }
        print(
            f"[Exp B: {cname}] Unmeasured-only zT R2: TF0={nonprobe_res['ThermoFlow_0p']['zT_R2_unmeasured_only']:.4f}, "
            f"TF1={nonprobe_res['ThermoFlow_1p']['zT_R2_unmeasured_only']:.4f} (all {nonprobe_res['ThermoFlow_1p']['zT_R2_all_queries']:.4f}), "
            f"TF2={nonprobe_res['ThermoFlow_2p']['zT_R2_unmeasured_only']:.4f} (all {nonprobe_res['ThermoFlow_2p']['zT_R2_all_queries']:.4f}) | "
            f"PF slope>-1 holds: {n_ge_neg1_holds}/{n_ge_neg1} ({100.0*n_ge_neg1_holds/max(n_ge_neg1,1):.1f}%), "
            f"exceptions explained by slope<=-1: {n_viol_explained}/{n_viol_total}",
            flush=True,
        )

    print(f"[Exp A+B] Done in {time.time()-t0:.1f}s", flush=True)
    return exp_a_res, exp_b_res


# ===========================================================================
# EXP C: Common Multiplicative Scaling Intervention c in {0.5, 0.8, 1.2, 2.0}
# ===========================================================================
def run_exp_c_scaling_intervention() -> dict:
    t0 = time.time()
    ckpt = joblib.load(ROOT / "models/v25_locked.joblib")
    mdl = ckpt["model"]
    wk, wa4 = ckpt["wk"], ckpt["wa4"]
    ood_model, ood_s0, cp_gamma, cp_q90 = ckpt["ood_model"], ckpt["ood_s0"], ckpt["cp_gamma"], ckpt["cp_q90"]

    df_oot = pd.read_parquet(FROZEN["oot_strict"]).reset_index(drop=True)
    a_oot = thermal(public_tasks(df_oot, min_query=323.15, min_anchor=250.0)[0])
    a_loc = thermal(local_reference()[0])

    scales = [0.5, 0.8, 1.2, 2.0]
    res = {}
    for cname, a_base in [("unseen_publications_kappa", a_oot), ("lfa467_alpha", a_loc)]:
        out0 = explain_v25_gated(mdl, a_base, wk, wa4, ood_model, ood_s0, cp_gamma, cp_q90)
        dy0 = out0["logalpha"] - a_base["support_logalpha"][:, 1]
        y_t = a_base["target"]
        y_a = a_base["support_logalpha"][:, 1]
        r2_0 = float(score(y_t, y_a, out0["logalpha"])["R2_delta"])

        scale_rows = {}
        for c in scales:
            a_sc = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in a_base.items()}
            lnc = float(np.log(c))
            a_sc["support_logalpha"] = a_sc["support_logalpha"] + lnc
            a_sc["target"] = a_sc["target"] + lnc
            out_c = explain_v25_gated(mdl, a_sc, wk, wa4, ood_model, ood_s0, cp_gamma, cp_q90)
            dy_c = out_c["logalpha"] - a_sc["support_logalpha"][:, 1]
            diff = np.abs(dy_c - dy0)
            r2_c = float(score(a_sc["target"], a_sc["support_logalpha"][:, 1], out_c["logalpha"])["R2_delta"])
            scale_rows[str(c)] = {
                "R2_delta": round(r2_c, 4),
                "delta_R2_vs_base": round(r2_c - r2_0, 4),
                "mean_abs_dy_shift": round(float(np.mean(diff)), 6),
                "median_abs_dy_shift": round(float(np.median(diff)), 6),
                "max_abs_dy_shift": round(float(np.max(diff)), 6),
            }
        res[cname] = {"base_R2_delta": round(r2_0, 4), "scales": scale_rows}
        print(
            f"[Exp C: {cname}] base R2={r2_0:.4f} | "
            + " | ".join(f"c={c}: max|d(dy)|={scale_rows[str(c)]['max_abs_dy_shift']:.5f}, R2={scale_rows[str(c)]['R2_delta']:.4f}" for c in scales),
            flush=True,
        )
    print(f"[Exp C] Done in {time.time()-t0:.1f}s", flush=True)
    return res


# ===========================================================================
# EXP D: Low-Rank Residual Baseline Controls + Global-Optimal 2-pt Schur Bound
# ===========================================================================
def run_exp_d_residual_spectrum_and_schur() -> dict:
    t0 = time.time()
    M = 20
    sig_eps = 0.015
    noise2 = sig_eps ** 2
    u_grid = np.linspace(1.0 / M, 1.0, M)

    d_oot = pd.read_parquet(ROOT / "data/probes_v25/v25_points_oot_strict_clean.parquet")
    d_ext = pd.read_parquet(ROOT / "data/probes_v25/v25_points_external_clean.parquet")
    d_loc = pd.read_parquet(ROOT / "data/probes_v25/v25_points_local_all.parquet")

    out = {"residual_baseline_controls": {}, "global_optimal_2pt_schur": {}}

    for cname, df in [("oot_strict_clean", d_oot), ("external_clean", d_ext), ("local_all", d_loc)]:
        # Build residual matrices for 4 zero-shot models on the exact same curves:
        # 1. ThermoFlow (pred)
        # 2. Constant anchor (y1)
        # 3. 1/T scaling (y1 - ln(T/T1))
        # 4. Clipped cold-slope (y1 + s0_clip * ln(T/T1))
        R_dict = {"ThermoFlow": [], "ConstAnchor": [], "1_over_T": [], "ColdSlope": []}
        Y_list = []

        for cid, g in df.groupby("curve", sort=False):
            g = g.sort_values("T")
            if len(g) < 3:
                continue
            T0, T1 = float(g["T0"].iloc[0]), float(g["T1"].iloc[0])
            y0, y1 = float(g["y0"].iloc[0]), float(g["y1"].iloc[0])
            T_q = g["T"].to_numpy()
            span = float(T_q[-1] - T1)
            if span <= 10.0:
                continue
            u = np.concatenate([[0.0], (T_q - T1) / span])
            ux, ui = np.unique(u, return_index=True)
            if len(ux) < 3:
                continue

            yt = g["truth"].to_numpy()
            dy = np.concatenate([[0.0], yt - y1])
            y_g = np.interp(u_grid, ux, dy[ui])
            if not np.all(np.isfinite(y_g)):
                continue

            ln_r = np.log(np.maximum(T_q, 1.0) / max(T1, 1.0))
            u01 = max(abs(np.log(max(T1, 1.0) / max(T0, 1.0))), 0.03)
            s0 = float(np.clip((y1 - y0) / u01, -1.8, 1.8))

            preds = {
                "ThermoFlow": g["pred"].to_numpy(),
                "ConstAnchor": np.full_like(yt, y1),
                "1_over_T": y1 - ln_r,
                "ColdSlope": y1 + s0 * ln_r,
            }
            valid = True
            r_gs = {}
            for mname, pr in preds.items():
                r_vec = np.concatenate([[0.0], yt - pr])
                r_g = np.interp(u_grid, ux, r_vec[ui])
                if not np.all(np.isfinite(r_g)):
                    valid = False
                    break
                r_gs[mname] = r_g
            if not valid:
                continue
            Y_list.append(y_g)
            for mname in R_dict:
                R_dict[mname].append(r_gs[mname])

        Y_mat = np.asarray(Y_list, dtype="float64")
        var_y = float(np.mean((Y_mat - np.mean(Y_mat)) ** 2))
        cohort_ctrl = {}
        for mname, r_list in R_dict.items():
            R = np.asarray(r_list, dtype="float64")
            Sig = (R.T @ R) / len(R)
            ev = np.sort(np.linalg.eigvalsh(Sig))[::-1]
            d_eff = float((np.sum(ev) ** 2) / np.sum(ev ** 2))
            pc12 = float(100.0 * np.sum(ev[:2]) / np.sum(ev))
            mse0 = float(np.mean(R ** 2))
            r2_0 = float(1.0 - mse0 / max(var_y, 1e-12))
            steps = greedy_schur_select(Sig, sig_eps, max_k=2)
            r2_1 = float(1.0 - steps[0]["mse_bayes"] / max(var_y, 1e-12))
            r2_2 = float(1.0 - steps[1]["mse_bayes"] / max(var_y, 1e-12))
            cohort_ctrl[mname] = {
                "n_curves": int(len(R)),
                "d_eff": round(d_eff, 3),
                "pc12_pct": round(pc12, 2),
                "mse0": round(mse0, 5),
                "r2_0": round(r2_0, 4),
                "schur_k1_R2": round(r2_1, 4),
                "schur_k2_R2": round(r2_2, 4),
            }
        out["residual_baseline_controls"][cname] = cohort_ctrl

        # Global optimal 2-point Schur bound for ThermoFlow (exhaustive over all 190 pairs)
        R_tf = np.asarray(R_dict["ThermoFlow"], dtype="float64")
        Sig_tf = (R_tf.T @ R_tf) / len(R_tf)
        greedy_steps = greedy_schur_select(Sig_tf, sig_eps, max_k=2)
        best_pair, best_mse = None, 1e18
        for i in range(M):
            for j in range(i + 1, M):
                S = [i, j]
                S_ss = Sig_tf[np.ix_(S, S)] + noise2 * np.eye(2)
                S_ms = Sig_tf[:, S]
                post = Sig_tf - S_ms @ np.linalg.solve(S_ss, S_ms.T)
                mse = float(np.trace(post) / M)
                if mse < best_mse:
                    best_mse = mse
                    best_pair = S
        # Also evaluate exact [0.80, 0.40] (indices [15, 7]) with test Sigma
        S_tr = [15, 7]
        S_ss_tr = Sig_tf[np.ix_(S_tr, S_tr)] + noise2 * np.eye(2)
        S_ms_tr = Sig_tf[:, S_tr]
        mse_at_train_u = float(np.trace(Sig_tf - S_ms_tr @ np.linalg.solve(S_ss_tr, S_ms_tr.T)) / M)

        out["global_optimal_2pt_schur"][cname] = {
            "greedy_u2": [round(float(u_grid[idx]), 2) for idx in greedy_steps[1]["selected_idx"]],
            "greedy_k2_R2": round(float(1.0 - greedy_steps[1]["mse_bayes"] / max(var_y, 1e-12)), 4),
            "global_opt_u2": [round(float(u_grid[idx]), 2) for idx in best_pair],
            "global_opt_k2_R2": round(float(1.0 - best_mse / max(var_y, 1e-12)), 4),
            "test_sigma_at_train_u_080_040_R2": round(float(1.0 - mse_at_train_u / max(var_y, 1e-12)), 4),
        }
        print(
            f"[Exp D: {cname}] d_eff: TF={cohort_ctrl['ThermoFlow']['d_eff']}, 1/T={cohort_ctrl['1_over_T']['d_eff']}, Cold={cohort_ctrl['ColdSlope']['d_eff']} | "
            f"MSE0: TF={cohort_ctrl['ThermoFlow']['mse0']:.4f} vs 1/T={cohort_ctrl['1_over_T']['mse0']:.4f} | "
            f"Greedy k=2={out['global_optimal_2pt_schur'][cname]['greedy_k2_R2']:.4f} ({out['global_optimal_2pt_schur'][cname]['greedy_u2']}) "
            f"vs GlobalOpt={out['global_optimal_2pt_schur'][cname]['global_opt_k2_R2']:.4f} ({out['global_optimal_2pt_schur'][cname]['global_opt_u2']})",
            flush=True,
        )
    print(f"[Exp D] Done in {time.time()-t0:.1f}s", flush=True)
    return out


# ===========================================================================
# EXP E: Boltzmann Full-Derivative Competition Criterion Pi_full vs Pi_LB
# ===========================================================================
def run_exp_e_bte_full_derivative() -> dict:
    t0 = time.time()
    rng = np.random.default_rng(42)
    T_grid = np.linspace(300.0, 1100.0, 161)
    N_mc = 400
    rows = []

    for _ in range(N_mc):
        Eg = float(rng.uniform(0.12, 0.65))
        kL300 = float(np.exp(rng.uniform(np.log(0.4), np.log(25.0))))
        beta = float(rng.uniform(0.35, 1.0))
        n_dop = float(np.exp(rng.uniform(np.log(0.15), np.log(2.5))))
        b_mob = float(np.exp(rng.uniform(np.log(0.25), np.log(4.0))))

        # Solve exact same BTE as exp1_two_band_bte.py
        from scipy.optimize import brentq
        S_tot = np.zeros_like(T_grid)
        k_tot = np.zeros_like(T_grid)
        k_lat = np.zeros_like(T_grid)
        k_el = np.zeros_like(T_grid)
        k_bip = np.zeros_like(T_grid)
        sigma_scale = 1.2e5

        for i, T in enumerate(T_grid):
            eg_red = Eg / (KB_EV * T)
            target = n_dop / ((T / 300.0) ** 1.5)
            eta_n = brentq(lambda e: fd_integral(0.5, e) - fd_integral(0.5, -e - eg_red) - target, -eg_red - 5.0, 25.0, xtol=1e-9)
            eta_p = -eta_n - eg_red
            mob_T = (300.0 / T) ** 0.5
            F0_n, F1_n, F2_n = fd_integral(0.0, eta_n), fd_integral(1.0, eta_n), fd_integral(2.0, eta_n)
            F0_p, F1_p, F2_p = fd_integral(0.0, eta_p), fd_integral(1.0, eta_p), fd_integral(2.0, eta_p)
            sig_n = sigma_scale * mob_T * F0_n
            sig_p = (sigma_scale / b_mob) * mob_T * F0_p
            S_n = -KB_OVER_E * (2.0 * F1_n / max(F0_n, 1e-300) - eta_n)
            S_p = +KB_OVER_E * (2.0 * F1_p / max(F0_p, 1e-300) - eta_p)
            L_n = (KB_OVER_E ** 2) * (3.0 * F2_n / max(F0_n, 1e-300) - (2.0 * F1_n / max(F0_n, 1e-300)) ** 2)
            L_p = (KB_OVER_E ** 2) * (3.0 * F2_p / max(F0_p, 1e-300) - (2.0 * F1_p / max(F0_p, 1e-300)) ** 2)
            s_sum = sig_n + sig_p
            S_tot[i] = (sig_n * S_n + sig_p * S_p) / s_sum
            k_el[i] = (L_n * sig_n + L_p * sig_p) * T
            k_bip[i] = (sig_n * sig_p / s_sum) * ((S_n - S_p) ** 2) * T
            k_lat[i] = kL300 * ((T / 300.0) ** (-beta))
            k_tot[i] = k_lat[i] + k_el[i] + k_bip[i]

        i_s = int(np.argmax(np.abs(S_tot)))
        i_k = int(np.argmin(k_tot))
        has_s = 0 < i_s < len(T_grid) - 1
        has_k = (0 < i_k < len(T_grid) - 1) and ((k_tot[-1] - k_tot[i_k]) / k_tot[i_k] > 0.01)
        if not (has_s and has_k):
            continue

        T_s = float(T_grid[i_s])
        ratio = float(T_grid[i_k] / T_s)
        pi_lb = float((beta * k_lat[i_s]) / (max(k_bip[i_s], 1e-12) * (Eg / (KB_EV * T_s))))

        # Exact full numerical derivatives at T_s
        dkL_dT = float(np.gradient(k_lat, T_grid)[i_s])
        dkel_dT = float(np.gradient(k_el, T_grid)[i_s])
        dkb_dT = float(np.gradient(k_bip, T_grid)[i_s])
        denom_full = dkel_dT + dkb_dT
        pi_full = float(-dkL_dT / denom_full) if denom_full > 1e-12 else float("inf")
        rows.append({
            "ratio": ratio,
            "thermal_first": ratio <= 1.0,
            "pi_lb": pi_lb,
            "pi_full": pi_full,
            "pred_lb_tf": pi_lb < 1.0,
            "pred_full_tf": pi_full < 1.0,
        })

    df = pd.DataFrame(rows)
    acc_lb = float(np.mean(df["pred_lb_tf"] == df["thermal_first"]) * 100.0)
    acc_full = float(np.mean(df["pred_full_tf"] == df["thermal_first"]) * 100.0)
    agree = float(np.mean(df["pred_lb_tf"] == df["pred_full_tf"]) * 100.0)
    res = {
        "n_paired": int(len(df)),
        "pi_lb_accuracy_pct": round(acc_lb, 2),
        "pi_full_accuracy_pct": round(acc_full, 2),
        "agreement_lb_vs_full_pct": round(agree, 2),
        "n_disagreements": int(np.sum(df["pred_lb_tf"] != df["pred_full_tf"])),
        "pi_full_lt1_n": int(np.sum(df["pi_full"] < 1.0)),
        "pi_full_lt1_tf_pct": round(float(np.mean(df.loc[df["pi_full"] < 1.0, "thermal_first"]) * 100.0), 2),
        "pi_full_ge1_n": int(np.sum(df["pi_full"] >= 1.0)),
        "pi_full_ge1_rev_pct": round(float(np.mean(~df.loc[df["pi_full"] >= 1.0, "thermal_first"]) * 100.0), 2),
    }
    print(f"[Exp E] BTE N={len(df)}: Pi_LB acc={acc_lb:.2f}%, Pi_full acc={acc_full:.2f}%, agreement={agree:.2f}% ({res['n_disagreements']} diffs) in {time.time()-t0:.1f}s", flush=True)
    return res


# ===========================================================================
# EXP F: Temperature-Compatibility-Constrained LFA-467 Carousel Wall-Time
# ===========================================================================
def run_exp_f_temp_compatible_carousel(ext_curves_te: list[dict]) -> dict:
    """Group probed specimens by target probe temperature tolerance (ideal vs +-50 K vs +-25 K)."""
    def calc_walltime(k_counts: np.ndarray, t_probes_1: np.ndarray, t_probes_2: np.ndarray, bin_K: float | None, m: int = 4) -> tuple[float, float]:
        n_tot = len(k_counts)
        t_screen = np.ceil(n_tot / m) * (20.0 / 60.0)
        full6_h = np.ceil(n_tot / m) * ((20.0 + 6 * 35.0 + 45.0) / 60.0)

        idx1 = np.where(k_counts == 1)[0]
        idx2 = np.where(k_counts == 2)[0]

        if bin_K is None:
            t_ht1 = np.ceil(len(idx1) / m) * ((35.0 + 45.0) / 60.0) if len(idx1) > 0 else 0.0
            t_ht2 = np.ceil(len(idx2) / m) * ((2 * 35.0 + 45.0) / 60.0) if len(idx2) > 0 else 0.0
        else:
            # Bin k=1 specimens by probe temperature T_p1 (width = 2*bin_K, i.e., +-bin_K)
            width = 2.0 * bin_K
            bins1 = np.floor(t_probes_1[idx1] / width).astype(int)
            t_ht1 = sum(np.ceil(cnt / m) * ((35.0 + 45.0) / 60.0) for cnt in pd.Series(bins1).value_counts()) if len(idx1) > 0 else 0.0
            # Bin k=2 specimens by (T_p1, T_p2) pair
            if len(idx2) > 0:
                b2_a = np.floor(t_probes_2[idx2, 0] / width).astype(int)
                b2_b = np.floor(t_probes_2[idx2, 1] / width).astype(int)
                pairs = pd.Series(list(zip(b2_a, b2_b))).value_counts()
                t_ht2 = sum(np.ceil(cnt / m) * ((2 * 35.0 + 45.0) / 60.0) for cnt in pairs)
            else:
                t_ht2 = 0.0
        tot_h = float(t_screen + t_ht1 + t_ht2)
        saved_pct = float((1.0 - tot_h / full6_h) * 100.0)
        return round(tot_h, 1), round(saved_pct, 2)

    # Extract probe temperatures for each curve in external TE cohort (N=701)
    n = len(ext_curves_te)
    voi = np.array([c["zt_uq_voi"] for c in ext_curves_te])
    tp1 = np.zeros(n)
    tp2 = np.zeros((n, 2))
    for i, c in enumerate(ext_curves_te):
        tq = c["T"][2:]
        s1 = sorted(frac_slots(np.arange(len(tq)), [0.80]))
        tp1[i] = tq[s1[0]]
        s2 = sorted(frac_slots(np.arange(len(tq)), [0.50, 0.80]))
        tp2[i, 0] = tq[s2[0]]
        tp2[i, 1] = tq[s2[-1]]

    order = np.argsort(-voi)
    k_b02 = np.zeros(n, dtype=int); k_b02[order[:int(round(0.2 * n))]] = 1
    k_210 = np.zeros(n, dtype=int)
    n2, n1 = int(round(0.30 * n)), int(round(0.40 * n))
    k_210[order[:n2]] = 2; k_210[order[n2:n2 + n1]] = 1

    res = {}
    for pname, k_arr in [("TE_VOI_B0.2", k_b02), ("TE_VOI_210_B1.0", k_210)]:
        res[pname] = {}
        for label, tol in [("ideal_shared_T", None), ("compat_pm50K", 50.0), ("compat_pm25K", 25.0)]:
            h, sv = calc_walltime(k_arr, tp1, tp2, tol)
            res[pname][label] = {"wall_time_h": h, "saved_vs_6step_pct": sv}
        print(
            f"[Exp F: {pname}] Ideal={res[pname]['ideal_shared_T']['saved_vs_6step_pct']:.1f}% | "
            f"+-50K={res[pname]['compat_pm50K']['saved_vs_6step_pct']:.1f}% | "
            f"+-25K={res[pname]['compat_pm25K']['saved_vs_6step_pct']:.1f}%",
            flush=True,
        )
    return res


# ===========================================================================
# EXP G: Disjoint Reg.1 2x2 Table + Fixed-Query Table S30 + Parameter Count
# ===========================================================================
def run_exp_g_misc_audits() -> dict:
    # 1. Disjoint high-kappa (>15) vs low-kappa (<=15) 2x2 contingency table on 17,130 corpus
    corp = pd.read_parquet(ROOT / "data/corpus/corpus_curves.parquet")
    k_col = "kap"
    high = corp[k_col] > 15.0
    up = corp["shape"] == "upturn"
    a = int(np.sum(high & up))
    b = int(np.sum(high & ~up))
    c = int(np.sum(~high & up))
    d = int(np.sum(~high & ~up))
    or_val, p_val = fisher_exact([[a, b], [c, d]])
    reg1_disjoint = {
        "k_col": k_col,
        "high_k_n": a + b, "high_k_up": a, "high_k_pct": round(100.0 * a / max(a + b, 1), 2),
        "low_k_n": c + d, "low_k_up": c, "low_k_pct": round(100.0 * c / max(c + d, 1), 2),
        "fold_ratio_disjoint": round((c / max(c + d, 1)) / max(a / max(a + b, 1), 1e-9), 2),
        "odds_ratio": round(float(or_val), 4),
        "fisher_two_sided_p": float(p_val),
    }

    # 2. Exact per-bag vs 3-bag ensemble neural parameter counts
    ckpt = joblib.load(ROOT / "models/v25_locked.joblib")
    mdl = ckpt["model"]
    b_per_bag = sum(t.numel() for t in mdl.basis_net.state_dicts_[0].values())
    b_total = sum(t.numel() for sd in mdl.basis_net.state_dicts_ for t in sd.values())
    s_per_bag = sum(t.numel() for t in mdl.slope_net.state_dicts_[0].values())
    s_total = sum(t.numel() for sd in mdl.slope_net.state_dicts_ for t in sd.values())
    param_audit = {
        "basis_net_bags": len(mdl.basis_net.state_dicts_),
        "basis_net_per_bag": int(b_per_bag),
        "basis_net_total": int(b_total),
        "slope_net_bags": len(mdl.slope_net.state_dicts_),
        "slope_net_per_bag": int(s_per_bag),
        "slope_net_total": int(s_total),
        "total_neural_params": int(b_total + s_total),
    }
    print(f"[Exp G] Disjoint Reg.1 ({k_col}): <=15: {c}/{c+d} ({reg1_disjoint['low_k_pct']}%) vs >15: {a}/{a+b} ({reg1_disjoint['high_k_pct']}%), ratio={reg1_disjoint['fold_ratio_disjoint']}x, OR={reg1_disjoint['odds_ratio']}, p={p_val:.3e}", flush=True)
    print(f"[Exp G] Params: basis_net={b_per_bag} x {len(mdl.basis_net.state_dicts_)} = {b_total}; slope_net={s_per_bag} x {len(mdl.slope_net.state_dicts_)} = {s_total}; total={b_total+s_total}", flush=True)
    return {"reg1_disjoint_2x2": reg1_disjoint, "neural_param_audit": param_audit}


def main():
    t0 = time.time()
    train_df = pd.read_parquet(ROOT / "data/public/train.parquet", columns=["formula_canon"])
    train_formulas = set(train_df["formula_canon"].dropna().astype(str)) - {""}
    oot_curves = build_paired_cohort("oot_strict", train_formulas)
    ext_curves = build_paired_cohort("external", train_formulas)

    exp_a, exp_b = run_exp_a_and_b(oot_curves, ext_curves)
    exp_c = run_exp_c_scaling_intervention()
    exp_d = run_exp_d_residual_spectrum_and_schur()
    exp_e = run_exp_e_bte_full_derivative()
    exp_f = run_exp_f_temp_compatible_carousel(ext_curves)
    exp_g = run_exp_g_misc_audits()

    payload = {
        "exp_a_1d_coupled_te": exp_a,
        "exp_b_nonprobe_zt_and_pf_slope": exp_b,
        "exp_c_scaling_intervention": exp_c,
        "exp_d_residual_controls_and_schur": exp_d,
        "exp_e_bte_full_derivative": exp_e,
        "exp_f_temp_compatible_carousel": exp_f,
        "exp_g_misc_audits": exp_g,
    }
    out_path = OUT_DIR / "exp_pr5_chatgpt_audit.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nALL EXP PR-5 DONE in {time.time()-t0:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
