# -*- coding: utf-8 -*-
"""Peer-Review Response Exp 2 (P0):
Active Acquisition Upgrade (cf. ARROWS3 R2/R3, log-GP R2):
1. Classical D-optimal experimental design baseline (log-det of 10-basis Fisher info matrix)
2. 50-seed bootstrap/random distribution (violin stats: mean, median, IQR, P5, P95)
3. Real Netzsch LFA-467 multi-sample carousel
The probe update here is a deliberately fast linear/Hermite surrogate.  It is
used only for policy ranking and wall-time accounting; absolute R2 values are
not interchangeable with the canonical 0.5(PCHIP+GP) protocol of main Table 2.
 (m in {1, 4, 6} samples/run) Wall-Time Pareto frontier
   comparing full 6-step sweep vs uniform 1/2-probe vs V25 risk-stratified batch loading.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "code/v25"))

from train_v25_final import NEW_10_DBS, SEEN_6_LIBS

OUT = ROOT / "outputs/peerreview_response"
OUT.mkdir(parents=True, exist_ok=True)

BASIS_COLS = [
    "b_cold_slope_damped", "b_umklapp_log", "b_recip_t", "b_alloy_sat",
    "b_quad_curv", "b_bipolar_020", "b_bipolar_040", "b_rad_t3",
    "b_cryo_peak", "b_debye_cp",
]


def one_probe_update(df_c: pd.DataFrame) -> np.ndarray:
    """Fast 1-probe linear+Hermite surrogate at the 0.80 query position."""
    t = df_c["T"].values
    t1 = float(df_c["T1"].iloc[0])
    y1 = float(df_c["y1"].iloc[0])
    y0 = float(df_c["y0"].iloc[0])
    t0 = float(df_c["T0"].iloc[0])
    y_true = df_c["truth"].values
    y_pred0 = df_c["pred"].values
    n = len(t)
    if n < 2:
        return y_pred0.copy()
    idx_p = int(round(0.80 * (n - 1)))
    tp = t[idx_p]
    yp = y_true[idx_p]
    res_p = yp - y_pred0[idx_p]
    # Linear residual shift anchored at T1
    frac = np.clip((t - t1) / max(tp - t1, 1.0), 0.0, 1.5)
    y_lin = y_pred0 + frac * res_p
    # Quadratic Hermite in log T
    u01 = max(abs(np.log(max(t1, 1.0) / max(t0, 1.0))), 0.03)
    s0 = np.clip((y1 - y0) / u01, -1.8, 1.8)
    up = max(np.log(max(tp, 1.0) / max(t1, 1.0)), 0.03)
    c2 = (yp - y1 - s0 * up) / (up ** 2)
    uq = np.log(np.maximum(t, 1.0) / max(t1, 1.0))
    y_herm = y1 + s0 * uq + c2 * (uq ** 2)
    out = 0.5 * y_lin + 0.5 * y_herm
    out[idx_p] = yp
    return out


def two_probe_update(df_c: pd.DataFrame) -> np.ndarray:
    """Fast 2-probe piecewise-linear surrogate at T1, 0.50, and 0.80; not the Table 2 PCHIP+GP mix."""
    t = df_c["T"].values
    t1 = float(df_c["T1"].iloc[0])
    y_true = df_c["truth"].values
    y_pred0 = df_c["pred"].values
    n = len(t)
    if n < 3:
        return one_probe_update(df_c)
    i1 = int(round(0.50 * (n - 1)))
    i2 = int(round(0.80 * (n - 1)))
    if i1 == i2:
        return one_probe_update(df_c)
    xs = np.array([t1, t[i1], t[i2]])
    rs = np.array([0.0, y_true[i1] - y_pred0[i1], y_true[i2] - y_pred0[i2]])
    r_interp = np.interp(t, xs, rs)
    out = y_pred0 + r_interp
    out[i1] = y_true[i1]
    out[i2] = y_true[i2]
    return out


def prepare_curve_table(df: pd.DataFrame) -> pd.DataFrame:
    """Precompute 0/1/2-probe SSE, SST, D-optimal score, UQ score, high-T span per curve."""
    records = []
    for c, g in df.groupby("curve", sort=False):
        g = g.sort_values("T")
        y = g["truth"].values
        y1 = g["y1"].values
        p0 = g["pred"].values
        p1 = one_probe_update(g)
        p2 = two_probe_update(g)
        dy = y - y1

        # D-optimal Fisher information score over 10 physical bases: log det(I + B^T B / sigma^2)
        B = g[BASIS_COLS].values.astype("float64")
        sigma2 = 0.05 ** 2
        info = np.eye(B.shape[1]) + (B.T @ B) / sigma2
        sign, logdet = np.linalg.slogdet(info)
        d_opt = float(logdet) if sign > 0 else 0.0

        uq_score = float(np.mean(g["ci90_hw"].values))
        t_span = float(g["T"].max() - g["T1"].iloc[0])
        k1 = float(np.exp(g["y1"].iloc[0]))
        n_pts = len(g)

        records.append({
            "curve": c,
            "n_pts": n_pts,
            "sse0": float(np.sum((p0 - y) ** 2)),
            "sse1": float(np.sum((p1 - y) ** 2)),
            "sse2": float(np.sum((p2 - y) ** 2)),
            "sum_dy": float(np.sum(dy)),
            "sum_dy2": float(np.sum(dy ** 2)),
            "d_opt": d_opt,
            "uq": uq_score,
            "t_span": t_span,
            "inv_k1": 1.0 / max(k1, 0.05),
            "p95_err0": float(np.quantile(np.abs(np.exp(p0 - y) - 1.0), 0.95) * 100.0),
            "p95_err1": float(np.quantile(np.abs(np.exp(p1 - y) - 1.0), 0.95) * 100.0),
        })
    return pd.DataFrame(records)


def eval_allocation(cdf: pd.DataFrame, alloc: np.ndarray) -> tuple[float, float]:
    """alloc in {0, 1, 2} per curve -> pooled R2_delta and log RMSE."""
    sse = np.where(alloc == 0, cdf["sse0"].values, np.where(alloc == 1, cdf["sse1"].values, cdf["sse2"].values))
    total_n = float(cdf["n_pts"].sum())
    total_sse = float(np.sum(sse))
    sum_dy = float(cdf["sum_dy"].sum())
    sum_dy2 = float(cdf["sum_dy2"].sum())
    sst = max(sum_dy2 - (sum_dy ** 2) / total_n, 1e-12)
    r2 = 1.0 - total_sse / sst
    rmse = float(np.sqrt(total_sse / total_n))
    return r2, rmse


def simulate_walltime_hours(alloc: np.ndarray, carousel_m: int,
                            t_ambient_min: float = 20.0,
                            t_step_min: float = 35.0,
                            t_cool_swap_min: float = 45.0) -> float:
    """Physical Netzsch LFA-467 furnace wall-time model with m-sample carousel.
    - All specimens receive 2 near-ambient reference points (ambient batch: m samples/run).
    - Specimens with alloc==0 skip high-T furnace runs completely.
    - Specimens with alloc==1 are batched m per furnace run (1 high-T step + cooldown/swap).
    - Specimens with alloc==2 are batched m per furnace run (2 high-T steps + cooldown/swap).
    - Full-curve baseline: all specimens batched m per furnace run (6 high-T steps + cooldown/swap).
    """
    n_total = len(alloc)
    n0 = int(np.sum(alloc == 0))
    n1 = int(np.sum(alloc == 1))
    n2 = int(np.sum(alloc == 2))
    # Near-ambient screening for all specimens
    t_amb = np.ceil(n_total / carousel_m) * t_ambient_min
    # High-T batches grouped by probe count
    t_ht1 = np.ceil(n1 / carousel_m) * (1 * t_step_min + t_cool_swap_min) if n1 > 0 else 0.0
    t_ht2 = np.ceil(n2 / carousel_m) * (2 * t_step_min + t_cool_swap_min) if n2 > 0 else 0.0
    return float((t_amb + t_ht1 + t_ht2) / 60.0)


def main():
    t0 = time.time()
    oot_df = pd.read_parquet(ROOT / "data/probes_v25/v25_points_oot_strict_clean.parquet")
    ext_df = pd.read_parquet(ROOT / "data/probes_v25/v25_points_external_clean.parquet")
    tp16_df = ext_df[ext_df["source"].isin(SEEN_6_LIBS | NEW_10_DBS)].copy()
    new10_df = ext_df[ext_df["source"].isin(NEW_10_DBS)].copy()

    cohorts = {
        "Unseen_Pubs": oot_df,
        "External_Clean": ext_df,
        "ThirdParty_16": tp16_df,
        "New_10_DBs": new10_df,
    }

    policy_rows = []
    seed_rows = []
    pareto_rows = []

    for cname, df in cohorts.items():
        cdf = prepare_curve_table(df)
        N = len(cdf)
        k_half = N // 2

        # Deterministic policies at B = 0.5
        det_scores = {
            "High-kappa_Prior": cdf["inv_k1"].values,
            "High-T_Span": cdf["t_span"].values,
            "D-Optimal_Design": cdf["d_opt"].values,
            "V25_Calibrated_UQ": cdf["uq"].values,
        }
        # 50-seed Random at B = 0.5
        rng = np.random.default_rng(2026)
        rand_r2s, rand_rmses = [], []
        for s in range(50):
            alloc = np.zeros(N, dtype=int)
            alloc[rng.choice(N, size=k_half, replace=False)] = 1
            r2, rmse = eval_allocation(cdf, alloc)
            rand_r2s.append(r2)
            rand_rmses.append(rmse)
            seed_rows.append({"cohort": cname, "budget": 0.5, "policy": "Random_50seeds", "seed": s, "r2": r2, "rmse": rmse})

        rand_mean_rmse = float(np.mean(rand_rmses))
        policy_rows.append({
            "cohort": cname, "n_curves": N, "budget": 0.5, "policy": "Random (50 seeds)",
            "r2": round(float(np.mean(rand_r2s)), 4),
            "r2_iqr": f"[{np.quantile(rand_r2s, 0.25):.4f}, {np.quantile(rand_r2s, 0.75):.4f}]",
            "r2_p05_p95": f"[{np.quantile(rand_r2s, 0.05):.4f}, {np.quantile(rand_r2s, 0.95):.4f}]",
            "rmse": round(rand_mean_rmse, 4),
            "rmse_vs_random_pct": 0.0,
        })

        for pname, sc in det_scores.items():
            alloc = np.zeros(N, dtype=int)
            top_idx = np.argsort(sc)[::-1][:k_half]
            alloc[top_idx] = 1
            r2, rmse = eval_allocation(cdf, alloc)
            policy_rows.append({
                "cohort": cname, "n_curves": N, "budget": 0.5, "policy": pname,
                "r2": round(r2, 4), "r2_iqr": "deterministic", "r2_p05_p95": "deterministic",
                "rmse": round(rmse, 4),
                "rmse_vs_random_pct": round((rmse - rand_mean_rmse) / rand_mean_rmse * 100.0, 2),
            })

        # B = 1.0: Uniform 1-pt vs D-Optimal 2/1/0 vs V25 UQ 2/1/0
        alloc_uni = np.ones(N, dtype=int)
        r2_u, rmse_u = eval_allocation(cdf, alloc_uni)
        policy_rows.append({
            "cohort": cname, "n_curves": N, "budget": 1.0, "policy": "Uniform_1pt",
            "r2": round(r2_u, 4), "r2_iqr": "deterministic", "r2_p05_p95": "deterministic",
            "rmse": round(rmse_u, 4), "rmse_vs_random_pct": 0.0,
        })
        for pname, sc in [("D-Optimal_2/1/0", cdf["d_opt"].values), ("V25_UQ_2/1/0", cdf["uq"].values)]:
            order = np.argsort(sc)[::-1]
            n2 = int(0.30 * N)
            n0 = n2
            alloc = np.ones(N, dtype=int)
            alloc[order[:n2]] = 2
            alloc[order[N - n0:]] = 0
            r2, rmse = eval_allocation(cdf, alloc)
            policy_rows.append({
                "cohort": cname, "n_curves": N, "budget": 1.0, "policy": pname,
                "r2": round(r2, 4), "r2_iqr": "deterministic", "r2_p05_p95": "deterministic",
                "rmse": round(rmse, 4),
                "rmse_vs_random_pct": round((rmse - rmse_u) / rmse_u * 100.0, 2),
            })

        # Wall-Time Pareto Sweep on External_Clean and New_10_DBs across carousel m in {1, 4, 6}
        if cname in ("External_Clean", "New_10_DBs"):
            full6_base = {}
            for m in (1, 4, 6):
                # Full 6-step sweep time
                t_full6 = float((np.ceil(N / m) * (20.0 + 6 * 35.0 + 45.0)) / 60.0)
                full6_base[m] = t_full6
                # Sweep budget fractions f in [0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0] for V25 UQ vs Random vs Uniform
                order = np.argsort(cdf["uq"].values)[::-1]
                for frac in (0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0):
                    k = int(round(frac * N))
                    alloc = np.zeros(N, dtype=int)
                    if k > 0:
                        alloc[order[:k]] = 1
                    r2, rmse = eval_allocation(cdf, alloc)
                    wt = simulate_walltime_hours(alloc, m)
                    pareto_rows.append({
                        "cohort": cname, "carousel_m": m, "policy": "V25_UQ_Batched",
                        "budget_pts_per_curve": frac, "r2": round(r2, 4), "rmse": round(rmse, 4),
                        "wall_time_hours": round(wt, 2),
                        "time_saved_vs_full6_pct": round((1.0 - wt / t_full6) * 100.0, 1),
                    })
                # Also 2/1/0 adaptive at B=1.0
                n2 = int(0.30 * N)
                alloc_210 = np.ones(N, dtype=int)
                alloc_210[order[:n2]] = 2
                alloc_210[order[N - n2:]] = 0
                r2_210, rmse_210 = eval_allocation(cdf, alloc_210)
                wt_210 = simulate_walltime_hours(alloc_210, m)
                pareto_rows.append({
                    "cohort": cname, "carousel_m": m, "policy": "V25_UQ_2/1/0_Batched",
                    "budget_pts_per_curve": 1.0, "r2": round(r2_210, 4), "rmse": round(rmse_210, 4),
                    "wall_time_hours": round(wt_210, 2),
                    "time_saved_vs_full6_pct": round((1.0 - wt_210 / t_full6) * 100.0, 1),
                })

    pol_df = pd.DataFrame(policy_rows)
    pol_df.insert(1, "probe_protocol", "fast linear/Hermite surrogate")
    seed_df = pd.DataFrame(seed_rows)
    par_df = pd.DataFrame(pareto_rows)

    pol_df.to_csv(OUT / "exp2_active_dopt_comparison.csv", index=False)
    seed_df.to_csv(OUT / "exp2_random_50seeds.csv", index=False)
    par_df.to_csv(OUT / "exp2_lfa_walltime_pareto.csv", index=False)

    print("=== EXP 2A: ACTIVE ACQUISITION (WITH D-OPTIMAL & 50-SEED RANDOM) ===")
    print(pol_df.to_string(index=False))
    print("\n=== EXP 2B: LFA-467 CAROUSEL WALL-TIME PARETO (m=4 samples/run) ===")
    print(par_df[par_df["carousel_m"] == 4].to_string(index=False))
    print(f"\nEXP 2 DONE in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
