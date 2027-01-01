"""Run full PhysBasisOp-V25 experimental suite for Fig. 6, Table 2, Table S19, Fig. 7c & Table S22.

Reads cached V25 predictions from scratch/v25/v25_points_*.parquet.
Computes:
  1. Fig 6a: Per-database 0/1/2-probe R2_delta across all 16 overlap-cleaned third-party DBs
     (partitioned into 6 held-out training libraries + 10 newly curated databases), plus Pure PCHIP.
  2. Fig 6d-f & Table 2 & Table S19: Active measurement acquisition replay with V25 at B=0.5
     (UQ-only, UQ+Risk vs Random [5 seeds], High-T Span, Farthest-Point Diversity) and B=1.0
     (2/1/0 adaptive vs Uniform 1-pt) across unseen, external clean, and 16 clean third-party DBs.
  3. Fig 6g-h: Local LFA-467 transfer progression (zero-shot V25 -> nested LOAO supervised residual
     calibration [both 43 .mdb archives and 35 specimen clusters] -> 1-pt -> 2-pt), LOAO jackknife
     across 20 multi-curve archives, and has_chem=0 (125 curves) vs has_chem=1 (35 curves).
  4. Fig 7c & Table S22: Residual spectral effective rank d_eff, post-hoc Schur-complement Bayes bound,
     marginal mutual information, and strictly out-of-sample frozen Sigma_train / Sigma_val transfer
     computed strictly on PhysBasisOp-V25 zero-shot residuals.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
from sklearn.ensemble import HistGradientBoostingRegressor

ROOT = Path(__file__).resolve().parents[2]
SCRATCH_V25 = ROOT / "data/probes_v25"
OUT_DIR = ROOT / "outputs/v25"
OUT_DIR.mkdir(parents=True, exist_ok=True)
sys.path[:0] = [str(ROOT / "code"), str(ROOT / "code/v25"), str(SCRATCH_V25)]

from train_v25_final import BASIS_V25_NAMES, NEW_10_DBS, SEEN_6_LIBS
from run_v25_figs2_to_5 import gp_rbf_predict, pure_pchip_or_flat, update_curve_residuals
from v25_finalize_and_benchmark import frac_slots
from pulse_therm.learning.evaluate_curve_study import local_reference, score


def eval_curve_probe_preds(df: pd.DataFrame, k_per_curve: dict[int, int], mode: str = "mix"):
    """Evaluate mixed-budget policy where curve cid gets 0, 1, or 2 probes."""
    yt_all, ya_all, pr_all = [], [], []
    n_probes_used = 0
    for cid, g in df.groupby("curve", sort=False):
        g = g.sort_values("T")
        n = len(g)
        t_q = g["T"].to_numpy()
        y_q = g["truth"].to_numpy()
        a_q = g["anchor"].to_numpy()
        b_q = g["pred"].to_numpy()
        T1 = float(g["T1"].iloc[0])
        k = k_per_curve.get(int(cid), 0)
        if k == 0 or n <= 1:
            yt_all.append(y_q); ya_all.append(a_q); pr_all.append(b_q)
            continue
        if k == 1 or n == 2:
            probes = sorted(frac_slots(np.arange(n), [0.80]))
            if len(probes) >= n:
                yt_all.append(y_q); ya_all.append(a_q); pr_all.append(b_q)
                continue
        else:
            probes = sorted(frac_slots(np.arange(n), [0.50, 0.80]))
            if len(probes) >= n:
                probes = sorted(frac_slots(np.arange(n), [0.80]))
        mask = np.ones(n, dtype=bool)
        mask[probes] = False
        if not np.any(mask):
            yt_all.append(y_q); ya_all.append(a_q); pr_all.append(b_q)
            continue
        n_probes_used += len(probes)
        pv = update_curve_residuals(T1, t_q, b_q, y_q, probes, mode=mode)
        yt_all.append(y_q[mask]); ya_all.append(a_q[mask]); pr_all.append(pv[mask])

    yt = np.concatenate(yt_all)
    ya = np.concatenate(ya_all)
    pr = np.concatenate(pr_all)
    sc = score(yt, ya, pr)
    ape = np.abs(np.exp(pr) - np.exp(yt)) / np.maximum(np.exp(yt), 1e-12) * 100.0
    return {
        "n_points": int(len(yt)),
        "n_probes": int(n_probes_used),
        "R2_delta": float(sc["R2_delta"]),
        "RMSE": float(np.sqrt(np.mean((pr - yt) ** 2))),
        "MedAPE": float(sc["MedAPE_pct"]),
        "P95_APE": float(np.percentile(ape, 95)),
        "err_gt15_pct": float(np.mean(ape > 15.0) * 100.0),
    }


def run_fig6a_third_party(d_ext: pd.DataFrame):
    """Per-database 0/1/2-probe R2_delta across all 16 clean third-party DBs."""
    d_tp = d_ext[~d_ext["source"].str.startswith("Starrydata2")].copy()
    per_db = {}
    for src, g in d_tp.groupby("source"):
        prov = "seen_6_libs" if src in SEEN_6_LIBS else ("new_10_dbs" if src in NEW_10_DBS else "other")
        s0 = score(g["truth"].to_numpy(), g["anchor"].to_numpy(), g["pred"].to_numpy())
        # 1-probe and 2-probe
        cids = list(g["curve"].unique())
        r1 = eval_curve_probe_preds(g, {int(c): 1 for c in cids}, mode="mix")
        r2 = eval_curve_probe_preds(g, {int(c): 2 for c in cids}, mode="mix")
        # Pure PCHIP at 2 probes on identical scored points
        yt_p, ya_p, pp_p = [], [], []
        for cid, cg in g.groupby("curve", sort=False):
            cg = cg.sort_values("T")
            n = len(cg)
            if n <= 2:
                continue
            probes = sorted(frac_slots(np.arange(n), [0.50, 0.80]))
            if len(probes) < 2:
                continue
            mask = np.ones(n, dtype=bool); mask[probes] = False
            if not np.any(mask):
                continue
            pp = pure_pchip_or_flat(float(cg["T0"].iloc[0]), float(cg["y0"].iloc[0]),
                                    float(cg["T1"].iloc[0]), float(cg["y1"].iloc[0]),
                                    cg["T"].to_numpy(), cg["truth"].to_numpy(), probes, kind="pure_pchip")
            yt_p.append(cg["truth"].to_numpy()[mask]); ya_p.append(cg["anchor"].to_numpy()[mask]); pp_p.append(pp[mask])
        pchip2 = float(score(np.concatenate(yt_p), np.concatenate(ya_p), np.concatenate(pp_p))["R2_delta"]) if yt_p else float("nan")

        per_db[str(src)] = {
            "provenance": prov,
            "n_curves": int(g["curve"].nunique()),
            "n_points": int(len(g)),
            "r2_0p": float(s0["R2_delta"]),
            "r2_1p": float(r1["R2_delta"]),
            "r2_2p": float(r2["R2_delta"]),
            "pchip_2p": pchip2,
            "medape_0p": float(s0["MedAPE_pct"]),
            "medape_2p": float(r2["MedAPE"]),
        }
    return per_db


def farthest_point_order(X: np.ndarray, k_select: int, seed: int = 42) -> np.ndarray:
    """Greedy k-center (farthest-point) diversity selection in standardized feature space."""
    n = len(X)
    if k_select >= n:
        return np.arange(n)
    # Standardize
    mu = X.mean(axis=0, keepdims=True)
    sd = np.maximum(X.std(axis=0, keepdims=True), 1e-6)
    Z = (X - mu) / sd
    # Start from point farthest from centroid
    d0 = np.sum(Z ** 2, axis=1)
    selected = [int(np.argmax(d0))]
    min_dist = np.sum((Z - Z[selected[0]]) ** 2, axis=1)
    for _ in range(1, k_select):
        nxt = int(np.argmax(min_dist))
        selected.append(nxt)
        d_new = np.sum((Z - Z[nxt]) ** 2, axis=1)
        min_dist = np.minimum(min_dist, d_new)
    return np.asarray(selected, dtype=int)


def run_fig6def_active_acquisition(d_oot: pd.DataFrame, d_ext: pd.DataFrame):
    """Fig 6d-f, Table 2 & Table S19: Active acquisition at B=0.5 and B=1.0."""
    d_tp = d_ext[~d_ext["source"].str.startswith("Starrydata2")].copy()
    d_new10 = d_ext[d_ext["source"].isin(NEW_10_DBS)].copy()
    cohorts = {
        "oot_strict_clean": d_oot,
        "external_clean": d_ext,
        "third_party_16_clean": d_tp,
        "new_10_dbs_clean": d_new10,
    }
    out = {}
    for cname, df in cohorts.items():
        # Build per-curve pre-heating descriptors (strictly zero-shot!)
        c_rows = []
        for cid, g in df.groupby("curve", sort=False):
            g = g.sort_values("T")
            dy_p = g["dy_pred"].to_numpy()
            late_rise = float(dy_p[-1] - np.min(dy_p)) if len(dy_p) >= 2 else 0.0
            # Pre-heating uncertainty score: max/90th-pct ci90_hw over query grid
            uq = float(np.quantile(g["ci90_hw"].to_numpy(), 0.90))
            ood = float(np.quantile(g["ood"].to_numpy(), 0.90))
            # Upturn risk proxy from V25 zero-shot predicted curve + bipolar basis + low-kappa prior
            k_T1 = float(np.exp(g["y1"].iloc[0]))
            low_k_prior = 1.0 / (1.0 + (k_T1 / 5.0))
            risk = float(1.0 + 0.5 * max(late_rise, 0.0) + 0.25 * low_k_prior)
            c_rows.append({
                "cid": int(cid),
                "n": int(len(g)),
                "uq": uq,
                "uq_risk": uq * risk,
                "hiT_span": float(np.log(g["T"].max() / max(g["T1"].iloc[0], 1.0))),
                "low_k": -float(g["y1"].iloc[0]),
                "y1": float(g["y1"].iloc[0]),
                "T1": float(g["T1"].iloc[0]),
                "Tmax": float(g["T"].max()),
                "s0": float((g["y1"].iloc[0] - g["y0"].iloc[0]) / max(np.log(g["T1"].iloc[0] / g["T0"].iloc[0]), 0.03)),
            })
        cdf = pd.DataFrame(c_rows)
        n_c = len(cdf)
        k_half = int(round(0.5 * n_c))

        # --- Budget B = 0.5 ---
        # 1. Random (5 seeds)
        rand_runs = []
        for sd in range(5):
            rng = np.random.default_rng(1000 + sd)
            chosen = set(rng.choice(cdf["cid"].to_numpy(), size=k_half, replace=False).tolist())
            kmap = {int(c): (1 if int(c) in chosen else 0) for c in cdf["cid"]}
            rand_runs.append(eval_curve_probe_preds(df, kmap))
        rand_r2 = float(np.mean([r["R2_delta"] for r in rand_runs]))
        rand_rmse = float(np.mean([r["RMSE"] for r in rand_runs]))
        rand_p95 = float(np.mean([r["P95_APE"] for r in rand_runs]))
        rand_gt15 = float(np.mean([r["err_gt15_pct"] for r in rand_runs]))

        # 2. High-T span baseline
        top_span = set(cdf.nlargest(k_half, "hiT_span")["cid"].tolist())
        res_span = eval_curve_probe_preds(df, {int(c): (1 if int(c) in top_span else 0) for c in cdf["cid"]})

        # 3. Farthest-point diversity baseline (k-center in [y1, T1, Tmax, s0, hiT_span])
        X_div = cdf[["y1", "T1", "Tmax", "s0", "hiT_span"]].to_numpy(dtype="float64")
        fp_idx = farthest_point_order(X_div, k_half)
        top_div = set(cdf.iloc[fp_idx]["cid"].tolist())
        res_div = eval_curve_probe_preds(df, {int(c): (1 if int(c) in top_div else 0) for c in cdf["cid"]})

        # 4. High-k prior alone
        top_lowk = set(cdf.nlargest(k_half, "low_k")["cid"].tolist())
        res_lowk = eval_curve_probe_preds(df, {int(c): (1 if int(c) in top_lowk else 0) for c in cdf["cid"]})

        # 5. Pure V25 UQ
        top_uq = set(cdf.nlargest(k_half, "uq")["cid"].tolist())
        res_uq = eval_curve_probe_preds(df, {int(c): (1 if int(c) in top_uq else 0) for c in cdf["cid"]})

        # 6. V25 UQ + Risk
        top_uqr = set(cdf.nlargest(k_half, "uq_risk")["cid"].tolist())
        res_uqr = eval_curve_probe_preds(df, {int(c): (1 if int(c) in top_uqr else 0) for c in cdf["cid"]})

        # --- Budget B = 1.0 ---
        res_unif1 = eval_curve_probe_preds(df, {int(c): 1 for c in cdf["cid"]})
        # Adaptive 2/1/0 (top 30% -> 2, middle 40% -> 1, bottom 30% -> 0)
        order_uqr = cdf.sort_values("uq_risk", ascending=False)["cid"].to_numpy()
        n30 = int(round(0.30 * n_c))
        n70 = int(round(0.70 * n_c))
        kmap_210 = {}
        for rank, c in enumerate(order_uqr):
            if rank < n30:
                kmap_210[int(c)] = 2
            elif rank < n70:
                kmap_210[int(c)] = 1
            else:
                kmap_210[int(c)] = 0
        res_210 = eval_curve_probe_preds(df, kmap_210)

        out[cname] = {
            "n_curves": int(n_c),
            "B05": {
                "random_mean": {"R2_delta": rand_r2, "RMSE": rand_rmse, "P95_APE": rand_p95, "err_gt15_pct": rand_gt15},
                "highT_span": res_span,
                "farthest_point": res_div,
                "low_kappa_prior": res_lowk,
                "pure_uq": res_uq,
                "uq_plus_risk": res_uqr,
                "uqr_rmse_vs_random_pct": float(100.0 * (1.0 - res_uqr["RMSE"] / max(rand_rmse, 1e-9))),
                "uq_rmse_vs_random_pct": float(100.0 * (1.0 - res_uq["RMSE"] / max(rand_rmse, 1e-9))),
                "uqr_rmse_vs_diversity_pct": float(100.0 * (1.0 - res_uqr["RMSE"] / max(res_div["RMSE"], 1e-9))),
                "uqr_rmse_vs_span_pct": float(100.0 * (1.0 - res_uqr["RMSE"] / max(res_span["RMSE"], 1e-9))),
            },
            "B10": {
                "uniform_1pt": res_unif1,
                "adaptive_210": res_210,
                "diff_R2": float(res_210["R2_delta"] - res_unif1["R2_delta"]),
                "rmse_change_pct": float(100.0 * (res_210["RMSE"] / max(res_unif1["RMSE"], 1e-9) - 1.0)),
            },
        }
        print(f"Active [{cname:20s}] B0.5: Rand={rand_r2:.4f}, Div={res_div['R2_delta']:.4f}, UQ={res_uq['R2_delta']:.4f}, UQ+R={res_uqr['R2_delta']:.4f} (RMSE vs Rand -{out[cname]['B05']['uqr_rmse_vs_random_pct']:.1f}%, vs Div -{out[cname]['B05']['uqr_rmse_vs_diversity_pct']:.1f}%) | B1.0: Unif={res_unif1['R2_delta']:.4f} vs 210={res_210['R2_delta']:.4f}", flush=True)
    return out


def run_fig6gh_lfa(d_loc: pd.DataFrame):
    """Fig 6g-h: LFA-467 nested LOAO supervised residual calibration, 1p/2p, jackknife, has_chem split."""
    tasks, c = local_reference()
    # Map curve -> has_chem from material_features (any non-zero stoichiometry descriptor)
    mf = np.asarray(tasks.get("material_features", np.zeros((len(tasks["query_T"]), 1))), dtype="float64")
    has_chem_arr = np.any(np.abs(mf) > 1e-9, axis=1)
    c_has_chem = has_chem_arr[c.rows[:, 0]]
    d = d_loc.copy()
    d["has_chem"] = c_has_chem[d["curve"].to_numpy()]
    d["dlnT"] = np.log(d["T"] / np.maximum(d["T1"], 1.0))
    d["s0"] = (d["y1"] - d["y0"]) / np.maximum(np.log(d["T1"] / np.maximum(d["T0"], 1.0)), 0.03)
    d["res"] = d["truth"] - d["pred"]

    # Zero-shot overall & has_chem split
    s_all = score(d["truth"].to_numpy(), d["anchor"].to_numpy(), d["pred"].to_numpy())
    m_hc0 = ~d["has_chem"].to_numpy()
    m_hc1 = d["has_chem"].to_numpy()
    s_hc0 = score(d.loc[m_hc0, "truth"].to_numpy(), d.loc[m_hc0, "anchor"].to_numpy(), d.loc[m_hc0, "pred"].to_numpy()) if m_hc0.any() else {"R2_delta": float("nan"), "MedAPE_pct": float("nan")}
    s_hc1 = score(d.loc[m_hc1, "truth"].to_numpy(), d.loc[m_hc1, "anchor"].to_numpy(), d.loc[m_hc1, "pred"].to_numpy()) if m_hc1.any() else {"R2_delta": float("nan"), "MedAPE_pct": float("nan")}

    # Nested Leave-One-Archive-Out supervised residual calibration on V25 residuals
    feat_cols = ["T1", "T", "dlnT", "y1", "s0", "dy_pred", "ep_std", "ood"]
    X = d[feat_cols].to_numpy(dtype="float64")
    y_res = d["res"].to_numpy(dtype="float64")
    archives = d["group"].to_numpy()
    uniq_arch = np.unique(archives)
    pred_loao = np.zeros(len(d), dtype="float64")
    for arch in uniq_arch:
        m_te = archives == arch
        m_tr = ~m_te
        reg = HistGradientBoostingRegressor(max_iter=120, max_depth=3, learning_rate=0.05, min_samples_leaf=15, l2_regularization=5.0, random_state=42)
        reg.fit(X[m_tr], y_res[m_tr])
        # Smooth gate so T1 stays exact
        g_gate = np.tanh(np.abs(d.loc[m_te, "dlnT"].to_numpy()) / 0.015)
        pred_loao[m_te] = d.loc[m_te, "pred"].to_numpy() + g_gate * reg.predict(X[m_te])
    s_loao = score(d["truth"].to_numpy(), d["anchor"].to_numpy(), pred_loao)

    # 1-probe and 2-probe on V25
    cids = list(d["curve"].unique())
    r1 = eval_curve_probe_preds(d, {int(ci): 1 for ci in cids}, mode="mix")
    r2 = eval_curve_probe_preds(d, {int(ci): 2 for ci in cids}, mode="mix")

    # Jackknife stability across the 20 multi-curve archives (>=2 curves) at 2-probe
    arch_counts = d.groupby("group")["curve"].nunique()
    multi_archs = sorted(arch_counts[arch_counts >= 2].index.tolist())
    jk_r2s = []
    for drop_a in multi_archs:
        sub = d[d["group"] != drop_a]
        sub_cids = list(sub["curve"].unique())
        jk_r2s.append(eval_curve_probe_preds(sub, {int(ci): 2 for ci in sub_cids}, mode="mix")["R2_delta"])

    print(f"LFA-467 V25: zero-shot={s_all['R2_delta']:.4f} (has_chem=0 [{d.loc[m_hc0,'curve'].nunique()}c]: {s_hc0['R2_delta']:.4f}, MedAPE={s_hc0['MedAPE_pct']:.2f}%; has_chem=1 [{d.loc[m_hc1,'curve'].nunique()}c]: {s_hc1['R2_delta']:.4f}, MedAPE={s_hc1['MedAPE_pct']:.2f}%) -> LOAO cal={s_loao['R2_delta']:.4f} -> 1p={r1['R2_delta']:.4f} -> 2p={r2['R2_delta']:.4f} (JK [{min(jk_r2s):.4f}, {max(jk_r2s):.4f}] over {len(multi_archs)} multi-curve archs)", flush=True)
    return {
        "n_archives": int(len(uniq_arch)),
        "n_multi_curve_archives": int(len(multi_archs)),
        "zero_shot": s_all,
        "has_chem_0": {"n_curves": int(d.loc[m_hc0, "curve"].nunique()), **s_hc0},
        "has_chem_1": {"n_curves": int(d.loc[m_hc1, "curve"].nunique()), **s_hc1},
        "loao_residual_cal": s_loao,
        "one_probe": r1,
        "two_probe": r2,
        "jackknife_2p": {"min": float(min(jk_r2s)), "max": float(max(jk_r2s)), "mean": float(np.mean(jk_r2s)), "n_multi": int(len(multi_archs))},
    }


def build_residual_matrix(df: pd.DataFrame, M: int = 20):
    """Interpolate V25 zero-shot residual r(u) and true dy(u) onto uniform u in (0, 1] grid."""
    u_grid = np.linspace(1.0 / M, 1.0, M)
    R_list, Y_list = [], []
    for cid, g in df.groupby("curve", sort=False):
        g = g.sort_values("T")
        if len(g) < 3:
            continue
        T1 = float(g["T1"].iloc[0])
        T_q = g["T"].to_numpy()
        span = float(T_q[-1] - T1)
        if span <= 10.0:
            continue
        u = np.concatenate([[0.0], (T_q - T1) / span])
        r = np.concatenate([[0.0], g["truth"].to_numpy() - g["pred"].to_numpy()])
        dy = np.concatenate([[0.0], g["truth"].to_numpy() - g["anchor"].to_numpy()])
        ux, ui = np.unique(u, return_index=True)
        if len(ux) < 3:
            continue
        r_g = np.interp(u_grid, ux, r[ui])
        y_g = np.interp(u_grid, ux, dy[ui])
        if np.all(np.isfinite(r_g)) and np.all(np.isfinite(y_g)):
            R_list.append(r_g)
            Y_list.append(y_g)
    return np.asarray(R_list, dtype="float64"), np.asarray(Y_list, dtype="float64"), u_grid


def greedy_schur_select(Sigma: np.ndarray, sig_eps: float, max_k: int = 3):
    M = Sigma.shape[0]
    noise2 = sig_eps ** 2
    sel = []
    steps = []
    tr0 = float(np.trace(Sigma))
    for k in range(1, max_k + 1):
        best_j, best_mse = -1, 1e18
        for j in range(M):
            if j in sel:
                continue
            cand = sel + [j]
            S_ss = Sigma[np.ix_(cand, cand)] + noise2 * np.eye(len(cand))
            S_ms = Sigma[:, cand]
            post = Sigma - S_ms @ np.linalg.solve(S_ss, S_ms.T)
            mse = float(np.trace(post) / M)
            if mse < best_mse:
                best_mse = mse
                best_j = j
        sel.append(best_j)
        S_ss = Sigma[np.ix_(sel, sel)]
        _, logdet = np.linalg.slogdet(np.eye(len(sel)) + S_ss / noise2)
        mi_bits = float(0.5 * logdet / np.log(2.0))
        steps.append({"k": k, "selected_idx": list(sel), "mse_bayes": best_mse, "mse_reduction_pct": float(100.0 * (1.0 - best_mse / max(tr0 / M, 1e-12))), "mi_bits": mi_bits})
    return steps


def run_fig7c_info_theory(d_tr, d_va, d_oot, d_ext, d_loc, sig_eps: float = 0.015):
    """Fig 7c & Table S22: V25 residual effective rank, post-hoc Schur bound & frozen Sigma_train/val transfer."""
    M = 20
    R_tr, Y_tr, u_grid = build_residual_matrix(d_tr, M)
    R_va, Y_va, _ = build_residual_matrix(d_va, M)
    tests = {}
    for name, df in [("oot_strict_clean", d_oot), ("external_clean", d_ext), ("local_all", d_loc)]:
        R_te, Y_te, _ = build_residual_matrix(df, M)
        tests[name] = (R_te, Y_te)

    # Train & Val covariances (uncentered second moment E[r r^T] so zero-mean residual field is exact)
    Sig_tr = (R_tr.T @ R_tr) / len(R_tr)
    Sig_va = (R_va.T @ R_va) / len(R_va)
    ev_tr = np.sort(np.linalg.eigvalsh(Sig_tr))[::-1]
    ev_va = np.sort(np.linalg.eigvalsh(Sig_va))[::-1]
    tr_steps = greedy_schur_select(Sig_tr, sig_eps, max_k=3)
    va_steps = greedy_schur_select(Sig_va, sig_eps, max_k=3)

    out = {
        "M": M,
        "sigma_eps": sig_eps,
        "train_prior": {
            "n_curves": int(len(R_tr)),
            "d_eff": float((np.sum(ev_tr) ** 2) / np.sum(ev_tr ** 2)),
            "pc12_pct": float(100.0 * np.sum(ev_tr[:2]) / np.sum(ev_tr)),
            "u_star": [float(u_grid[i]) for i in tr_steps[-1]["selected_idx"]],
        },
        "val_prior": {
            "n_curves": int(len(R_va)),
            "d_eff": float((np.sum(ev_va) ** 2) / np.sum(ev_va ** 2)),
            "pc12_pct": float(100.0 * np.sum(ev_va[:2]) / np.sum(ev_va)),
            "u_star": [float(u_grid[i]) for i in va_steps[-1]["selected_idx"]],
        },
        "cohorts": {},
    }

    noise2 = sig_eps ** 2
    for name, (R_te, Y_te) in tests.items():
        Sig_te = (R_te.T @ R_te) / len(R_te)
        ev_te = np.sort(np.linalg.eigvalsh(Sig_te))[::-1]
        d_eff = float((np.sum(ev_te) ** 2) / np.sum(ev_te ** 2))
        pc12 = float(100.0 * np.sum(ev_te[:2]) / np.sum(ev_te))
        var_y = float(np.mean((Y_te - np.mean(Y_te)) ** 2))
        mse0 = float(np.mean(R_te ** 2))
        r2_0 = float(1.0 - mse0 / max(var_y, 1e-12))
        ph_steps = greedy_schur_select(Sig_te, sig_eps, max_k=3)
        for st in ph_steps:
            st["u_star"] = [float(u_grid[i]) for i in st["selected_idx"]]
            st["R2_bayes"] = float(1.0 - st["mse_bayes"] / max(var_y, 1e-12))

        # Strictly out-of-sample frozen transfer from Sigma_train and Sigma_val
        frozen_res = {}
        for pname, Sig_p, p_steps in [("train", Sig_tr, tr_steps), ("val", Sig_va, va_steps)]:
            f_k = {}
            for k in [1, 2, 3]:
                S = p_steps[k - 1]["selected_idx"]
                K_gain = Sig_p[:, S] @ np.linalg.inv(Sig_p[np.ix_(S, S)] + noise2 * np.eye(k))
                R_hat = R_te[:, S] @ K_gain.T
                # Include analytical observation-noise penalty sigma_eps^2 * tr(K^T K) / M
                noise_pen = float(noise2 * np.trace(K_gain.T @ K_gain) / M)
                mse_f = float(np.mean((R_te - R_hat) ** 2) + noise_pen)
                f_k[str(k)] = {
                    "u_star": [float(u_grid[i]) for i in S],
                    "mse": mse_f,
                    "mse_reduction_pct": float(100.0 * (1.0 - mse_f / max(mse0, 1e-12))),
                    "R2": float(1.0 - mse_f / max(var_y, 1e-12)),
                }
            frozen_res[pname] = f_k

        out["cohorts"][name] = {
            "n_curves": int(len(R_te)),
            "d_eff": d_eff,
            "pc12_pct": pc12,
            "snr1": float(ev_te[0] / noise2),
            "r2_zero_shot_grid": r2_0,
            "posthoc_schur": ph_steps,
            "frozen_transfer": frozen_res,
        }
        print(f"InfoTheory [{name:16s}] N={len(R_te):4d}, d_eff={d_eff:.3f}, PC1-2={pc12:.2f}%, PostHoc k=1/2 R2={ph_steps[0]['R2_bayes']:.4f}/{ph_steps[1]['R2_bayes']:.4f} | Frozen-Train k=1/2 R2={frozen_res['train']['1']['R2']:.4f}/{frozen_res['train']['2']['R2']:.4f} (-{frozen_res['train']['1']['mse_reduction_pct']:.1f}%/-{frozen_res['train']['2']['mse_reduction_pct']:.1f}% MSE)", flush=True)
    return out


def main():
    t0 = time.time()
    d_tr = pd.read_parquet(SCRATCH_V25 / "v25_points_train.parquet")
    d_va = pd.read_parquet(SCRATCH_V25 / "v25_points_val.parquet")
    d_oot = pd.read_parquet(SCRATCH_V25 / "v25_points_oot_strict_clean.parquet")
    d_ext = pd.read_parquet(SCRATCH_V25 / "v25_points_external_clean.parquet")
    d_loc = pd.read_parquet(SCRATCH_V25 / "v25_points_local_all.parquet")

    print("Running Fig 6a per-database 16 clean third-party...", flush=True)
    fig6a = run_fig6a_third_party(d_ext)

    print("Running Fig 6d-f & Table 2 active acquisition replay...", flush=True)
    fig6def = run_fig6def_active_acquisition(d_oot, d_ext)

    print("Running Fig 6g-h LFA-467 transfer & LOAO...", flush=True)
    fig6gh = run_fig6gh_lfa(d_loc)

    print("Running Fig 7c & Table S22 info theory & frozen-covariance transfer...", flush=True)
    fig7c = run_fig7c_info_theory(d_tr, d_va, d_oot, d_ext, d_loc)

    out = {
        "fig6a_third_party_16": fig6a,
        "fig6def_active_acquisition": fig6def,
        "fig6gh_lfa_transfer": fig6gh,
        "fig7c_info_theory": fig7c,
    }
    out_p = OUT_DIR / "v25_fig6_fig7c_results.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"ALL DONE in {time.time()-t0:.1f}s -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
