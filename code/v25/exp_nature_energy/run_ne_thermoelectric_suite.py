# -*- coding: utf-8 -*-
"""Nature Energy Thermoelectric Screening & Device Evaluation Suite.

Evaluates the locked ThermoFlow operator (v25_locked.joblib + canonical 0.5*(PCHIP+GP)
probe updating) on six energy-material screening and device-level benchmarks:
  Exp NE-1: Full zT(T) curve and zT_max / zT_avg recovery (k = 0, 1, 2 probes)
  Exp NE-2: Optimal operating temperature T_opt prediction & operational zT retention
  Exp NE-3: High-performance thermoelectric material ranking & Top-K screening
  Exp NE-4: Device conversion efficiency (Ioffe eta_max & segmented eta_seg) error propagation
  Exp NE-5: Cross-chemical-system blind test (Unseen formulas, 10 families, 2026 blind cohort)
  Exp NE-6: Experimental budget vs. decision-error Pareto frontier (incl. PF x UQ & LFA wall time)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, kendalltau
from sklearn.metrics import roc_auc_score, f1_score, precision_score, recall_score

ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = ROOT / "outputs/nature_energy"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path[:0] = [
    str(ROOT / "code"),
    str(ROOT / "code/v25"),
    str(ROOT / "data/probes_v25"),
]

from run_v25_figs2_to_5 import update_curve_residuals, pure_pchip_or_flat
from v25_finalize_and_benchmark import frac_slots


# ---------------------------------------------------------------------------
# Physical helpers: zT(T), Ioffe eta_max, segmented eta_seg
# ---------------------------------------------------------------------------
def compute_zt_curve(T: np.ndarray, kappa: np.ndarray, S_uV: np.ndarray, sigma_Sm: np.ndarray) -> np.ndarray:
    """Compute zT(T) = (S * 1e-6)^2 * sigma * T / kappa."""
    pf = ((S_uV * 1e-6) ** 2) * sigma_Sm
    return (pf * T) / np.maximum(kappa, 1e-9)


def compute_ioffe_eta(T: np.ndarray, zt: np.ndarray) -> tuple[float, float]:
    """Return (zT_avg, Ioffe eta_max in %) over [T_c, T_h]."""
    if len(T) < 2 or T[-1] <= T[0]:
        return float(np.mean(zt)), 0.0
    tc, th = float(T[0]), float(T[-1])
    zt_avg = float(np.trapezoid(zt, T) / (th - tc))
    zt_avg = max(zt_avg, 0.0)
    m = np.sqrt(1.0 + zt_avg)
    carnot = (th - tc) / th
    eta = carnot * (m - 1.0) / (m + tc / th)
    return zt_avg, float(eta * 100.0)


def compute_segmented_eta(T: np.ndarray, zt: np.ndarray) -> float:
    """Return continuously segmented thermoelectric leg efficiency eta_seg in %."""
    if len(T) < 2 or T[-1] <= T[0]:
        return 0.0
    zt_pos = np.maximum(zt, 0.0)
    m = np.sqrt(1.0 + zt_pos)
    integrand = ((m - 1.0) / (m + 1.0)) / np.maximum(T, 1.0)
    integral = float(np.trapezoid(integrand, T))
    eta = 1.0 - np.exp(-integral)
    return float(eta * 100.0)


def ndcg_at_k(y_true: np.ndarray, y_pred: np.ndarray, k: int) -> float:
    """Compute NDCG@k with non-negative relevance = max(y_true, 0)."""
    k = min(k, len(y_true))
    if k <= 0:
        return 0.0
    rel = np.maximum(y_true, 0.0)
    order_pred = np.argsort(-y_pred)[:k]
    order_ideal = np.argsort(-rel)[:k]
    discounts = 1.0 / np.log2(np.arange(2, k + 2))
    dcg = float(np.sum(rel[order_pred] * discounts))
    idcg = float(np.sum(rel[order_ideal] * discounts))
    return dcg / idcg if idcg > 0 else 0.0


# ---------------------------------------------------------------------------
# Data assembly: pair v25_points_* with public/*.parquet (S, sigma, formula)
# ---------------------------------------------------------------------------
def build_paired_cohort(name: str, train_formulas: set[str]) -> list[dict]:
    pub = pd.read_parquet(ROOT / f"data/public/{name}.parquet").reset_index(drop=True)
    pts = pd.read_parquet(ROOT / f"data/probes_v25/v25_points_{name}_clean.parquet")

    # Build exact (T0, T1, ln k0, ln k1) lookup from public table
    pub_lookup = {}
    for idx, r in pub.iterrows():
        if not bool(r.get("has_elec", False)):
            continue
        tk = np.asarray(r["tk"], float)
        yv = np.asarray(r["y"], float)
        sv = np.asarray(r["seebeck"], float)
        sg = np.asarray(r["sigma"], float)
        ok = np.isfinite(tk) & np.isfinite(yv) & (yv > 0) & (tk >= 250)
        if ok.sum() < 3:
            continue
        tk, yv, sv, sg = tk[ok], yv[ok], sv[ok], sg[ok]
        order = np.argsort(tk)
        tk, yv, sv, sg = tk[order], yv[order], sv[order], sg[order]
        key = (round(float(tk[0]), 2), round(float(tk[1]), 2), round(float(np.log(yv[0])), 4), round(float(np.log(yv[1])), 4))
        if key not in pub_lookup:
            pub_lookup[key] = (idx, tk, yv, sv, sg, r)

    curves = []
    n_excluded_zt = 0
    for cid, g in pts.groupby("curve", sort=False):
        g = g.sort_values("T")
        T0, T1 = float(g["T0"].iloc[0]), float(g["T1"].iloc[0])
        y0, y1 = float(g["y0"].iloc[0]), float(g["y1"].iloc[0])
        key = (round(T0, 2), round(T1, 2), round(y0, 4), round(y1, 4))
        if key not in pub_lookup:
            continue
        idx, tk_all, kv_all, sv_all, sg_all, pub_row = pub_lookup[key]

        # Match each query point T_q to public electrical arrays (nearest T within 1 K)
        t_q = g["T"].to_numpy(float)
        y_q = g["truth"].to_numpy(float)
        pred_v25 = g["pred"].to_numpy(float)
        ci90_hw = g["ci90_hw"].to_numpy(float)
        ood_vec = g["ood"].to_numpy(float)
        ep_vec = g["ep_std"].to_numpy(float)

        # Anchor electrical values at T0, T1
        s0, sg0 = float(sv_all[0]), float(sg_all[0])
        s1, sg1 = float(sv_all[1]), float(sg_all[1])
        if not (np.isfinite(s0) and np.isfinite(s1) and np.isfinite(sg0) and np.isfinite(sg1) and sg0 > 0 and sg1 > 0):
            continue

        s_q = np.empty(len(t_q), float)
        sg_q = np.empty(len(t_q), float)
        valid_q = np.ones(len(t_q), dtype=bool)
        for j, tj in enumerate(t_q):
            di = np.abs(tk_all - tj)
            best = int(np.argmin(di))
            if di[best] <= 1.5 and np.isfinite(sv_all[best]) and np.isfinite(sg_all[best]) and sg_all[best] > 0:
                s_q[j] = float(sv_all[best])
                sg_q[j] = float(sg_all[best])
            else:
                valid_q[j] = False

        if valid_q.sum() < 2 or not np.all(valid_q):
            # Require all query points on the curve to have valid electrical data for clean full-curve zT
            continue

        # Full curve arrays (2 near-ambient anchors + all query points)
        T_full = np.concatenate([[T0, T1], t_q])
        ln_k_true = np.concatenate([[y0, y1], y_q])
        k_true = np.exp(ln_k_true)
        S_full = np.concatenate([[s0, s1], s_q])
        sg_full = np.concatenate([[sg0, sg1], sg_q])

        if np.any(np.abs(S_full) > 2500.0):
            n_excluded_zt += 1
            continue

        zt_true = compute_zt_curve(T_full, k_true, S_full, sg_full)
        zt_max_true = float(np.max(zt_true))
        if not np.isfinite(zt_max_true) or zt_max_true <= 0.001 or zt_max_true > 4.0:
            n_excluded_zt += 1
            continue

        # Analytical zero-shot baselines on query points
        u_q = np.log(np.maximum(t_q, 1.0) / max(T1, 1.0))
        u01 = max(abs(np.log(max(T1, 1.0) / max(T0, 1.0))), 0.03)
        s0_slope = float(np.clip((y1 - y0) / u01, -1.8, 1.8))

        pred_1overT = y1 - u_q  # kappa ~ 1/T => ln(k/k1) = -ln(T/T1)
        pred_const = np.full_like(y_q, y1)
        pred_cold = y1 + s0_slope * u_q

        # Canonical 1-probe (0.80) and 2-probe (0.50, 0.80) predictions
        n = len(t_q)
        p1_slots = sorted(frac_slots(np.arange(n), [0.80]))
        p2_slots = sorted(frac_slots(np.arange(n), [0.50, 0.80]))

        if n >= 2 and len(p1_slots) == 1:
            pred_tf_1p = update_curve_residuals(T1, t_q, pred_v25, y_q, p1_slots, mode="mix")
            pred_pchip_1p = pure_pchip_or_flat(T0, y0, T1, y1, t_q, y_q, p1_slots)
        else:
            pred_tf_1p = pred_v25.copy()
            pred_pchip_1p = pred_const.copy()

        if n >= 3 and len(p2_slots) == 2:
            pred_tf_2p = update_curve_residuals(T1, t_q, pred_v25, y_q, p2_slots, mode="mix")
            pred_pchip_2p = pure_pchip_or_flat(T0, y0, T1, y1, t_q, y_q, p2_slots)
            has_2p = True
        else:
            pred_tf_2p = pred_tf_1p.copy()
            pred_pchip_2p = pred_pchip_1p.copy()
            has_2p = False

        # Combine anchor + query predictions (clip log-k to reasonable bounds to avoid numerical overflow in 1/T or cold-slope)
        def full_k(pq):
            return np.exp(np.clip(np.concatenate([[y0, y1], pq]), -8.0, 12.0))

        preds_k = {
            "1_over_T": full_k(pred_1overT),
            "ConstAnchor": full_k(pred_const),
            "ColdSlope": full_k(pred_cold),
            "ThermoFlow_0p": full_k(pred_v25),
            "PCHIP_1p": full_k(pred_pchip_1p),
            "ThermoFlow_1p": full_k(pred_tf_1p),
            "PCHIP_2p": full_k(pred_pchip_2p),
            "ThermoFlow_2p": full_k(pred_tf_2p),
        }

        formula = str(pub_row.get("formula_canon") or "")
        pf_full = ((S_full * 1e-6) ** 2) * sg_full
        pf_T_max = float(np.max(pf_full * T_full))
        uq_score = float(np.mean(ci90_hw))
        # Physics-guided thermoelectric value-of-information score:
        # expected uncertainty in zT_max ~ max_T [PF(T)*T / k_hat(T) * ci90_hw(T)]
        zt_hat0 = compute_zt_curve(T_full, preds_k["ThermoFlow_0p"], S_full, sg_full)
        ci_full = np.concatenate([[0.0, 0.0], ci90_hw])
        zt_uq_voi = float(np.max(zt_hat0 * np.expm1(np.clip(ci_full, 0.0, 2.5))))

        curves.append({
            "curve": int(cid),
            "doi": str(pub_row.get("doi") or g["group"].iloc[0]),
            "source": str(g["source"].iloc[0]),
            "family": str(g["family"].iloc[0]),
            "shape": str(g["shape"].iloc[0]),
            "formula": formula,
            "is_unseen_formula": (formula != "" and formula not in train_formulas),
            "T": T_full,
            "k_true": k_true,
            "S": S_full,
            "sigma": sg_full,
            "zt_true": zt_true,
            "preds_k": preds_k,
            "has_2p": has_2p,
            "n_queries": n,
            "uq_score": uq_score,
            "pf_T_max": pf_T_max,
            "zt_uq_voi": zt_uq_voi,
            "k_T1": float(np.exp(y1)),
        })

    print(f"[{name}] Paired thermoelectric curves: {len(curves)} (excluded {n_excluded_zt} unphysical zT/S)", flush=True)
    return curves


# ---------------------------------------------------------------------------
# Exp NE-1, NE-2, NE-3, NE-4 evaluator for a list of curves & method name
# ---------------------------------------------------------------------------
def evaluate_methods(curves: list[dict], methods: list[str]) -> dict:
    out = {}
    for m in methods:
        zt_true_pts, zt_pred_pts = [], []
        zt_max_t, zt_max_p = [], []
        zt_avg_t, zt_avg_p = [], []
        topt_t, topt_p = [], []
        zt_retained_ratio = []
        zt_op_loss = []
        eta_ioffe_t, eta_ioffe_p = [], []
        eta_seg_t, eta_seg_p = [], []

        for c in curves:
            T = c["T"]
            zt_t = c["zt_true"]
            k_p = c["preds_k"][m]
            zt_p = compute_zt_curve(T, k_p, c["S"], c["sigma"])
            # Cap extreme unphysical predictions from analytical blow-ups at 20.0 only for finite R2?
            # No — report raw exact metrics for fair comparison, plus robust MedAPE/MAE!
            zt_true_pts.append(zt_t[2:])  # query points only (excluding anchors)
            zt_pred_pts.append(zt_p[2:])

            idx_t = int(np.argmax(zt_t))
            idx_p = int(np.argmax(zt_p))
            zt_max_t.append(float(zt_t[idx_t]))
            zt_max_p.append(float(zt_p[idx_p]))
            topt_t.append(float(T[idx_t]))
            topt_p.append(float(T[idx_p]))

            # Operational decision quality: true zT achieved if operated at predicted T_opt
            zt_at_pred_opt = float(zt_t[idx_p])
            zt_retained_ratio.append(zt_at_pred_opt / max(float(zt_t[idx_t]), 1e-9))
            zt_op_loss.append(float(zt_t[idx_t]) - zt_at_pred_opt)

            zav_t, ei_t = compute_ioffe_eta(T, zt_t)
            zav_p, ei_p = compute_ioffe_eta(T, zt_p)
            zt_avg_t.append(zav_t)
            zt_avg_p.append(zav_p)
            eta_ioffe_t.append(ei_t)
            eta_ioffe_p.append(ei_p)

            eta_seg_t.append(compute_segmented_eta(T, zt_t))
            eta_seg_p.append(compute_segmented_eta(T, zt_p))

        zt_tp = np.concatenate(zt_true_pts)
        zt_pp = np.concatenate(zt_pred_pts)
        zt_mt, zt_mp = np.array(zt_max_t), np.array(zt_max_p)
        zt_at, zt_ap = np.array(zt_avg_t), np.array(zt_avg_p)
        tt, tp = np.array(topt_t), np.array(topt_p)
        eit, eip = np.array(eta_ioffe_t), np.array(eta_ioffe_p)
        est, esp = np.array(eta_seg_t), np.array(eta_seg_p)

        def r2_fn(yt, yp):
            ss_res = np.sum((yt - yp) ** 2)
            ss_tot = np.sum((yt - np.mean(yt)) ** 2)
            return float(1.0 - ss_res / max(ss_tot, 1e-12))

        ape_pts = np.abs(zt_pp - zt_tp) / np.maximum(zt_tp, 1e-9) * 100.0
        ape_max = np.abs(zt_mp - zt_mt) / np.maximum(zt_mt, 1e-9) * 100.0
        topt_err = np.abs(tp - tt)
        eta_err = np.abs(eip - eit)
        seg_err = np.abs(esp - est)

        # Screening & ranking metrics
        n_c = len(zt_mt)
        rho_max = float(spearmanr(zt_mt, zt_mp).statistic) if n_c >= 3 else np.nan
        tau_max = float(kendalltau(zt_mt, zt_mp).statistic) if n_c >= 3 else np.nan
        rho_avg = float(spearmanr(zt_at, zt_ap).statistic) if n_c >= 3 else np.nan
        rho_eta = float(spearmanr(eit, eip).statistic) if n_c >= 3 else np.nan

        def top_frac_recall(yt, yp, frac):
            k = max(1, int(round(frac * len(yt))))
            true_top = set(np.argsort(-yt)[:k])
            pred_top = set(np.argsort(-yp)[:k])
            return float(len(true_top & pred_top) / k)

        # High-zT classification (zT_max >= 1.0 and >= 1.5)
        cls_metrics = {}
        for thr in (1.0, 1.5):
            y_bin = (zt_mt >= thr).astype(int)
            p_bin = (zt_mp >= thr).astype(int)
            if 0 < y_bin.sum() < len(y_bin):
                auc = float(roc_auc_score(y_bin, zt_mp))
                prec = float(precision_score(y_bin, p_bin, zero_division=0))
                rec = float(recall_score(y_bin, p_bin, zero_division=0))
                f1 = float(f1_score(y_bin, p_bin, zero_division=0))
                fnr = float(1.0 - rec)
                cls_metrics[f"zt_ge_{thr}"] = {
                    "n_pos": int(y_bin.sum()), "auc": auc, "precision": prec,
                    "recall": rec, "f1": f1, "fnr": fnr,
                }

        out[m] = {
            "n_curves": int(n_c),
            "n_query_pts": int(len(zt_tp)),
            # Exp NE-1: zT(T) & zT_max
            "zt_pts_R2": r2_fn(zt_tp, zt_pp),
            "zt_pts_MAE": float(np.mean(np.abs(zt_pp - zt_tp))),
            "zt_pts_MedAPE_pct": float(np.median(ape_pts)),
            "zt_max_R2": r2_fn(zt_mt, zt_mp),
            "zt_max_MAE": float(np.mean(np.abs(zt_mp - zt_mt))),
            "zt_max_MedAPE_pct": float(np.median(ape_max)),
            "zt_max_severe_gt30_pct": float(np.mean(ape_max > 30.0) * 100.0),
            "zt_avg_R2": r2_fn(zt_at, zt_ap),
            "zt_avg_MAE": float(np.mean(np.abs(zt_ap - zt_at))),
            # Exp NE-2: Optimal operating temperature T_opt
            "Topt_MAE_K": float(np.mean(topt_err)),
            "Topt_MedAE_K": float(np.median(topt_err)),
            "Topt_within_25K_pct": float(np.mean(topt_err <= 25.0) * 100.0),
            "Topt_within_50K_pct": float(np.mean(topt_err <= 50.0) * 100.0),
            "Topt_within_100K_pct": float(np.mean(topt_err <= 100.0) * 100.0),
            "Topt_zT_retained_mean_pct": float(np.mean(zt_retained_ratio) * 100.0),
            "Topt_zT_retained_p10_pct": float(np.percentile(zt_retained_ratio, 10) * 100.0),
            "Topt_zT_op_loss_mean": float(np.mean(zt_op_loss)),
            # Exp NE-3: Ranking & Top-K screening
            "rank_spearman_ztmax": rho_max,
            "rank_kendall_ztmax": tau_max,
            "rank_spearman_ztavg": rho_avg,
            "rank_spearman_eta": rho_eta,
            "ndcg_50": ndcg_at_k(zt_mt, zt_mp, 50),
            "ndcg_100": ndcg_at_k(zt_mt, zt_mp, 100),
            "top5_recall": top_frac_recall(zt_mt, zt_mp, 0.05),
            "top10_recall": top_frac_recall(zt_mt, zt_mp, 0.10),
            "top20_recall": top_frac_recall(zt_mt, zt_mp, 0.20),
            "screening_thresholds": cls_metrics,
            # Exp NE-4: Device conversion efficiency
            "eta_ioffe_R2": r2_fn(eit, eip),
            "eta_ioffe_MAE_pp": float(np.mean(eta_err)),
            "eta_ioffe_MedAE_pp": float(np.median(eta_err)),
            "eta_ioffe_P95_pp": float(np.percentile(eta_err, 95)),
            "eta_ioffe_true_mean_pct": float(np.mean(eit)),
            "eta_seg_R2": r2_fn(est, esp),
            "eta_seg_MAE_pp": float(np.mean(seg_err)),
            "eta_seg_P95_pp": float(np.percentile(seg_err, 95)),
        }
    return out


# ---------------------------------------------------------------------------
# Exp NE-2b: Physical link between T_min(kappa), T_S_peak, and T_opt(zT)
# ---------------------------------------------------------------------------
def analyze_tmin_topt_physics(curves: list[dict]) -> dict:
    rows = []
    for c in curves:
        T = c["T"]
        k = c["k_true"]
        S = np.abs(c["S"])
        zt = c["zt_true"]
        if len(T) < 4:
            continue
        i_kmin = int(np.argmin(k))
        i_speak = int(np.argmax(S))
        i_topt = int(np.argmax(zt))
        # V-shaped thermal upturn: interior minimum of kappa
        if 0 < i_kmin < len(T) - 1 and (k[-1] - k[i_kmin]) / max(k[i_kmin], 1e-9) >= 0.05:
            rows.append({
                "T_min": float(T[i_kmin]),
                "T_Speak": float(T[i_speak]),
                "T_opt": float(T[i_topt]),
                "has_interior_Speak": 0 < i_speak < len(T) - 1,
                "has_interior_Topt": 0 < i_topt < len(T) - 1,
            })
    df = pd.DataFrame(rows)
    if df.empty:
        return {}
    df_int = df[df["has_interior_Topt"]]
    return {
        "n_upturn_curves": int(len(df)),
        "n_interior_Topt": int(len(df_int)),
        "spearman_Tmin_Topt": float(spearmanr(df["T_min"], df["T_opt"]).statistic),
        "median_ratio_Tmin_over_Topt": float(np.median(df["T_min"] / df["T_opt"])),
        "frac_Tmin_le_Topt_pct": float(np.mean(df["T_min"] <= df["T_opt"]) * 100.0),
        "median_Topt_minus_Tmin_K": float(np.median(df["T_opt"] - df["T_min"])),
        "interior_spearman_Tmin_Topt": float(spearmanr(df_int["T_min"], df_int["T_opt"]).statistic) if len(df_int) >= 5 else np.nan,
        "interior_median_ratio_Tmin_over_Topt": float(np.median(df_int["T_min"] / df_int["T_opt"])) if len(df_int) >= 5 else np.nan,
        "interior_frac_Tmin_le_Topt_pct": float(np.mean(df_int["T_min"] <= df_int["T_opt"]) * 100.0) if len(df_int) >= 5 else np.nan,
    }


# ---------------------------------------------------------------------------
# Exp NE-4b: Analytical & empirical d(eta)/d(ln kappa) sensitivity
# ---------------------------------------------------------------------------
def analyze_eta_error_propagation(curves: list[dict]) -> dict:
    # Perturb true kappa(T) uniformly by +-5%, +-10%, +-20%, +-50% and measure exact |Delta eta_max|
    deltas = [0.05, 0.10, 0.20, 0.30, 0.50]
    res = {}
    for d in deltas:
        errs_pos, errs_neg = [], []
        for c in curves:
            T = c["T"]
            _, e0 = compute_ioffe_eta(T, c["zt_true"])
            _, ep = compute_ioffe_eta(T, c["zt_true"] / (1.0 + d))
            _, en = compute_ioffe_eta(T, c["zt_true"] / max(1.0 - d, 0.05))
            errs_pos.append(abs(ep - e0))
            errs_neg.append(abs(en - e0))
        res[f"kappa_err_{int(d*100)}pct"] = {
            "eta_MAE_pp_overest": float(np.mean(errs_pos)),
            "eta_MAE_pp_underest": float(np.mean(errs_neg)),
            "eta_P95_pp_underest": float(np.percentile(errs_neg, 95)),
        }
    return res


# ---------------------------------------------------------------------------
# Exp NE-5: Cross-chemical-system blind test (Unseen formula, Per-family, 2026 Blind)
# ---------------------------------------------------------------------------
def run_2026_blind_zt(train_dois: set[str]) -> dict:
    """Evaluate locked v25_locked.joblib on zero-overlap 2026 Starrydata2 paired curves."""
    import joblib
    from pulse_therm.learning.public_multi_corpus import featurize_formula_v9 as formula_features
    from v25_finalize_and_benchmark import explain_v25_gated

    df_raw = pd.read_csv(ROOT / "data/blind/starrydata_20261201_selected.csv.gz")

    def parse_arr(s):
        return np.asarray(json.loads(str(s)), dtype="float64")

    grouped = {}
    for _, r in df_raw.iterrows():
        doi = str(r.get("DOI") or "").strip().lower()
        if doi in train_dois:
            continue
        py = str(r.get("prop_y") or "").strip().lower()
        key = (str(r.get("SID")), doi, str(r.get("sample_id")), str(r.get("composition")))
        if key not in grouped:
            grouped[key] = {"doi": doi, "composition": str(r.get("composition") or "")}
        try:
            x = parse_arr(r["x"])
            y = parse_arr(r["y"])
        except Exception:
            continue
        if len(x) < 4 or len(x) != len(y):
            continue
        if "thermal conductivity" in py and "lattice" not in py:
            grouped[key]["k"] = (x, y)
        elif "seebeck" in py:
            grouped[key]["s"] = (x, y, str(r.get("unit_y") or ""))
        elif "electrical conductivity" in py:
            grouped[key]["sg"] = (x, y, str(r.get("unit_y") or ""))
        elif "electrical resistivity" in py:
            grouped[key]["rho"] = (x, y, str(r.get("unit_y") or ""))

    ckpt = joblib.load(ROOT / "models/v25_locked.joblib")
    mdl = ckpt["model"]
    wk, wa4 = ckpt["wk"], ckpt["wa4"]
    ood_model, ood_s0, cp_gamma, cp_q90 = ckpt["ood_model"], ckpt["ood_s0"], ckpt["cp_gamma"], ckpt["cp_q90"]

    prepped = []
    sup_T, sup_y, q_T, tgt, mfs, cids = [], [], [], [], [], []
    for cid_b, (key, d) in enumerate(grouped.items()):
        if "k" not in d or "s" not in d or ("sg" not in d and "rho" not in d):
            continue
        tk, kv = d["k"]
        ok = np.isfinite(tk) & np.isfinite(kv) & (tk >= 250) & (kv > 0.01) & (kv <= 5000)
        tk, kv = tk[ok], kv[ok]
        order = np.argsort(tk)
        tk, kv = tk[order], kv[order]
        ux, uidx = np.unique(tk, return_index=True)
        tk, kv = tk[uidx], kv[uidx]
        if len(tk) < 4 or tk[1] - tk[0] < 1.0:
            continue

        ts, sv, su = d["s"]
        os_ = np.argsort(ts)
        ts, sv = ts[os_], sv[os_]
        if np.nanmedian(np.abs(sv)) < 0.01:
            sv = sv * 1e6
        if "sg" in d:
            tsg, sgv, sgu = d["sg"]
            osg = np.argsort(tsg)
            tsg, sgv = tsg[osg], sgv[osg]
        else:
            tr, rv, ru = d["rho"]
            orr = np.argsort(tr)
            tsg, sgv = tr[orr], 1.0 / np.maximum(rv[orr], 1e-12)
        if tk[0] < max(ts[0], tsg[0]) - 20 or tk[-1] > min(ts[-1], tsg[-1]) + 20:
            continue
        S_interp = np.interp(tk, ts, sv)
        sg_interp = np.interp(tk, tsg, sgv)
        if np.any(sg_interp <= 0) or np.any(np.abs(S_interp) > 2500):
            continue

        zt_true = compute_zt_curve(tk, kv, S_interp, sg_interp)
        if not np.all(np.isfinite(zt_true)) or np.max(zt_true) <= 0.001 or np.max(zt_true) > 4.0:
            continue

        ys = np.log(kv)
        try:
            mf = np.asarray(formula_features(d["composition"]), dtype="float64")
            mf = np.pad(mf, (0, max(0, 23 - len(mf))))[:23]
        except Exception:
            mf = np.zeros(23, dtype="float64")

        start_idx = len(q_T)
        for j in range(2, len(tk)):
            sup_T.append([tk[0], tk[1]])
            sup_y.append([ys[0], ys[1]])
            q_T.append(tk[j])
            tgt.append(ys[j])
            mfs.append(mf)
            cids.append(cid_b)
        end_idx = len(q_T)
        prepped.append((d, tk, kv, ys, S_interp, sg_interp, zt_true, start_idx, end_idx))

    if not prepped:
        print("[Blind_20261201] Paired thermoelectric curves: 0", flush=True)
        return {"n_curves": 0}

    n_q = len(q_T)
    a_blind = {
        "support_T": np.asarray(sup_T, dtype="float64"),
        "support_logalpha": np.asarray(sup_y, dtype="float64"),
        "query_T": np.asarray(q_T, dtype="float64"),
        "target": np.asarray(tgt, dtype="float64"),
        "mat_feats": np.asarray(mfs, dtype="float64"),
        "is_alpha": np.zeros(n_q, dtype="float64"),
        "sup_elec": np.zeros((n_q, 6), dtype="float64"),
        "q_elec": np.zeros((n_q, 6), dtype="float64"),
        "sup_wave": np.zeros((n_q, 18), dtype="float64"),
        "mids": np.asarray(cids, dtype=object),
    }
    out_b = explain_v25_gated(mdl, a_blind, wk, wa4, ood_model, ood_s0, cp_gamma, cp_q90)
    all_pred = np.asarray(out_b["logalpha"], dtype="float64")

    blind_curves = []
    for d, tk, kv, ys, S_interp, sg_interp, zt_true, s_i, e_i in prepped:
        T0, T1 = float(tk[0]), float(tk[1])
        y0, y1 = float(ys[0]), float(ys[1])
        t_q, y_q = tk[2:], ys[2:]
        pred_v25 = all_pred[s_i:e_i]

        u_q = np.log(np.maximum(t_q, 1.0) / max(T1, 1.0))
        u01 = max(abs(np.log(max(T1, 1.0) / max(T0, 1.0))), 0.03)
        s0_slope = float(np.clip((y1 - y0) / u01, -1.8, 1.8))

        n = len(t_q)
        p1_slots = sorted(frac_slots(np.arange(n), [0.80]))
        p2_slots = sorted(frac_slots(np.arange(n), [0.50, 0.80]))
        pred_tf_1p = update_curve_residuals(T1, t_q, pred_v25, y_q, p1_slots, mode="mix") if (n >= 2 and len(p1_slots) == 1) else pred_v25.copy()
        pred_pchip_1p = pure_pchip_or_flat(T0, y0, T1, y1, t_q, y_q, p1_slots) if (n >= 2 and len(p1_slots) == 1) else np.full_like(y_q, y1)
        pred_tf_2p = update_curve_residuals(T1, t_q, pred_v25, y_q, p2_slots, mode="mix") if (n >= 3 and len(p2_slots) == 2) else pred_tf_1p.copy()
        pred_pchip_2p = pure_pchip_or_flat(T0, y0, T1, y1, t_q, y_q, p2_slots) if (n >= 3 and len(p2_slots) == 2) else pred_pchip_1p.copy()

        def full_k(pq):
            return np.exp(np.clip(np.concatenate([[y0, y1], pq]), -8.0, 12.0))

        blind_curves.append({
            "T": tk, "k_true": kv, "S": S_interp, "sigma": sg_interp, "zt_true": zt_true,
            "doi": d["doi"], "formula": d["composition"],
            "preds_k": {
                "1_over_T": full_k(y1 - u_q),
                "ConstAnchor": full_k(np.full_like(y_q, y1)),
                "ColdSlope": full_k(y1 + s0_slope * u_q),
                "ThermoFlow_0p": full_k(pred_v25),
                "PCHIP_1p": full_k(pred_pchip_1p),
                "ThermoFlow_1p": full_k(pred_tf_1p),
                "PCHIP_2p": full_k(pred_pchip_2p),
                "ThermoFlow_2p": full_k(pred_tf_2p),
            },
        })

    print(f"[Blind_20261201] Paired thermoelectric curves: {len(blind_curves)}", flush=True)
    methods = ["1_over_T", "ConstAnchor", "ColdSlope", "ThermoFlow_0p", "PCHIP_1p", "ThermoFlow_1p", "PCHIP_2p", "ThermoFlow_2p"]
    return {
        "n_curves": len(blind_curves),
        "n_dois": len({c["doi"] for c in blind_curves}),
        "metrics": evaluate_methods(blind_curves, methods),
    }


# ---------------------------------------------------------------------------
# Exp NE-6: Experimental Budget vs. Decision-Error Pareto Frontier
# ---------------------------------------------------------------------------
def lfa_carousel_walltime_hours(k_counts: np.ndarray, m: int = 4) -> tuple[float, float]:
    """Netzsch LFA-467 m=4 carousel wall time (hours) and % saved vs full 6-step sweep.
    Same parameters as Table S25: 20 min near-ambient screen, 35 min/high-T step, 45 min reload.
    """
    n_tot = len(k_counts)
    # Near-ambient screening for all specimens
    t_screen = np.ceil(n_tot / m) * (20.0 / 60.0)
    # Batched high-T runs by probe count (k=0 bypasses furnace!)
    n1 = int(np.sum(k_counts == 1))
    n2 = int(np.sum(k_counts == 2))
    t_ht1 = np.ceil(n1 / m) * ((35.0 + 45.0) / 60.0) if n1 > 0 else 0.0
    t_ht2 = np.ceil(n2 / m) * ((2 * 35.0 + 45.0) / 60.0) if n2 > 0 else 0.0
    total_h = float(t_screen + t_ht1 + t_ht2)
    full6_h = float(np.ceil(n_tot / m) * ((20.0 + 6 * 35.0 + 45.0) / 60.0))
    saved_pct = float((1.0 - total_h / full6_h) * 100.0)
    return total_h, saved_pct


def evaluate_budget_allocation(curves: list[dict], k_counts: np.ndarray) -> dict:
    zt_mt, zt_mp = [], []
    topt_err, eta_err = [], []
    for c, k in zip(curves, k_counts):
        key = "ThermoFlow_0p" if k == 0 else ("ThermoFlow_1p" if k == 1 else "ThermoFlow_2p")
        T = c["T"]
        zt_t = c["zt_true"]
        zt_p = compute_zt_curve(T, c["preds_k"][key], c["S"], c["sigma"])
        it, ip = int(np.argmax(zt_t)), int(np.argmax(zt_p))
        zt_mt.append(float(zt_t[it]))
        zt_mp.append(float(zt_p[ip]))
        topt_err.append(abs(float(T[ip]) - float(T[it])))
        _, et = compute_ioffe_eta(T, zt_t)
        _, ep = compute_ioffe_eta(T, zt_p)
        eta_err.append(abs(ep - et))
    zt_mt, zt_mp = np.array(zt_mt), np.array(zt_mp)
    k10 = max(1, int(round(0.10 * len(zt_mt))))
    top10_rec = float(len(set(np.argsort(-zt_mt)[:k10]) & set(np.argsort(-zt_mp)[:k10])) / k10)
    rho = float(spearmanr(zt_mt, zt_mp).statistic)
    wall_h, saved_pct = lfa_carousel_walltime_hours(k_counts)
    return {
        "avg_budget": float(np.mean(k_counts)),
        "wall_time_h": wall_h,
        "time_saved_vs_6step_pct": saved_pct,
        "top10_recall": top10_rec,
        "spearman_ztmax": rho,
        "zt_max_MAE": float(np.mean(np.abs(zt_mp - zt_mt))),
        "Topt_MAE_K": float(np.mean(topt_err)),
        "eta_ioffe_MAE_pp": float(np.mean(eta_err)),
    }


def run_budget_pareto(curves: list[dict]) -> dict:
    n = len(curves)
    budgets = [0.0, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0]
    uq_scores = np.array([c["uq_score"] for c in curves])
    voi_scores = np.array([c["zt_uq_voi"] for c in curves])

    def allocate_from_scores(scores: np.ndarray, B: float) -> np.ndarray:
        k_arr = np.zeros(n, dtype=int)
        if B <= 0:
            return k_arr
        if B <= 1.0:
            n_probe = int(round(B * n))
            order = np.argsort(-scores)
            k_arr[order[:n_probe]] = 1
        else:
            # All get >=1, top (B-1)*n get 2; or stratified 2/1/0 at B=1.0
            k_arr[:] = 1
            n_extra = int(round((B - 1.0) * n))
            order = np.argsort(-scores)
            k_arr[order[:n_extra]] = 2
        return k_arr

    out = {"budgets": budgets, "Random": [], "ThermoFlow_UQ": [], "PF_x_UQ_VOI": []}
    rng = np.random.default_rng(42)

    for B in budgets:
        # Random (20 seeds mean)
        rand_runs = []
        for _ in range(20):
            r_scores = rng.random(n)
            rand_runs.append(evaluate_budget_allocation(curves, allocate_from_scores(r_scores, B)))
        out["Random"].append({k: float(np.mean([r[k] for r in rand_runs])) for k in rand_runs[0]})
        out["ThermoFlow_UQ"].append(evaluate_budget_allocation(curves, allocate_from_scores(uq_scores, B)))
        out["PF_x_UQ_VOI"].append(evaluate_budget_allocation(curves, allocate_from_scores(voi_scores, B)))

    # Also add stratified 2/1/0 at B=1.0 for VOI and UQ (top 30% -> 2, mid 40% -> 1, bottom 30% -> 0)
    for label, sc in [("UQ_210_B1", uq_scores), ("VOI_210_B1", voi_scores)]:
        k_arr = np.zeros(n, dtype=int)
        order = np.argsort(-sc)
        n2 = int(round(0.30 * n))
        n1 = int(round(0.40 * n))
        k_arr[order[:n2]] = 2
        k_arr[order[n2:n2 + n1]] = 1
        out[label] = evaluate_budget_allocation(curves, k_arr)

    return out


# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------
def main():
    t0 = time.time()
    train_df = pd.read_parquet(ROOT / "data/public/train.parquet", columns=["formula_canon", "doi"])
    train_formulas = set(train_df["formula_canon"].dropna().astype(str)) - {""}
    train_dois = set(train_df["doi"].dropna().astype(str).str.strip().str.lower()) - {""}
    print(f"Training formulas: {len(train_formulas)}, Training DOIs: {len(train_dois)}", flush=True)

    oot_curves = build_paired_cohort("oot_strict", train_formulas)
    ext_curves = build_paired_cohort("external", train_formulas)

    methods = [
        "1_over_T", "ConstAnchor", "ColdSlope",
        "ThermoFlow_0p", "PCHIP_1p", "ThermoFlow_1p", "PCHIP_2p", "ThermoFlow_2p",
    ]

    results = {}
    for cname, curves in [("unseen_publications", oot_curves), ("external_clean", ext_curves)]:
        print(f"\n=== Running Exp NE-1..6 on {cname} (N={len(curves)}) ===", flush=True)
        res_m = evaluate_methods(curves, methods)
        # Unseen formula subset
        uf_curves = [c for c in curves if c["is_unseen_formula"]]
        sf_curves = [c for c in curves if not c["is_unseen_formula"]]
        # Per-family breakdown (families with >= 25 paired curves)
        fam_res = {}
        fams = sorted({c["family"] for c in curves})
        for fam in fams:
            fc = [c for c in curves if c["family"] == fam]
            if len(fc) >= 25:
                fam_res[fam] = evaluate_methods(fc, ["1_over_T", "ColdSlope", "ThermoFlow_0p", "ThermoFlow_1p", "ThermoFlow_2p"])

        results[cname] = {
            "n_curves": len(curves),
            "n_unseen_formula": len(uf_curves),
            "n_seen_formula": len(sf_curves),
            "methods": res_m,
            "unseen_formulas": evaluate_methods(uf_curves, methods) if len(uf_curves) >= 10 else {},
            "seen_formulas": evaluate_methods(sf_curves, methods) if len(sf_curves) >= 10 else {},
            "per_family": fam_res,
            "tmin_topt_physics": analyze_tmin_topt_physics(curves),
            "eta_error_propagation": analyze_eta_error_propagation(curves),
            "budget_pareto": run_budget_pareto(curves),
        }

        # Print concise headline table
        print(f"  Method          | zT R2  | zTmax MAE | Topt MAE | zT Ret% | Top10% Rec | Spearman | eta MAE(pp)")
        for m in methods:
            r = res_m[m]
            print(f"  {m:15s} | {r['zt_pts_R2']:6.3f} |   {r['zt_max_MAE']:6.4f}  | {r['Topt_MAE_K']:6.1f} K | {r['Topt_zT_retained_mean_pct']:6.2f}% |   {r['top10_recall']*100:5.1f}%   |  {r['rank_spearman_ztmax']:6.4f}  |   {r['eta_ioffe_MAE_pp']:5.3f}")

    # Prospective 2026 zero-overlap blind cohort
    print("\n=== Running Exp NE-5c on Prospective 2026 Blind Cohort ===", flush=True)
    results["prospective_blind_2026"] = run_2026_blind_zt(train_dois)
    if results["prospective_blind_2026"].get("n_curves", 0) > 0:
        for m in ["1_over_T", "ColdSlope", "ThermoFlow_0p", "ThermoFlow_1p", "ThermoFlow_2p"]:
            r = results["prospective_blind_2026"]["metrics"][m]
            print(f"  [Blind] {m:15s} | zTmax MAE={r['zt_max_MAE']:.4f} | Topt MAE={r['Topt_MAE_K']:.1f} K | Top10%={r['top10_recall']*100:.1f}% | rho={r['rank_spearman_ztmax']:.4f} | eta MAE={r['eta_ioffe_MAE_pp']:.3f} pp")

    out_json = OUT_DIR / "ne_thermoelectric_results.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nSaved full results to {out_json} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
