"""Run PhysBasisOp-V25 supplementary experiments:
  1. Table S5: Unseen vs seen canonical chemical formula generalization on oot_strict_clean & external_clean.
  2. Table S10: Fixed-query subset comparison (k=0, 1, 2 on identical non-probe query points).
  3. Table S13: Genuine Leave-One-Family-Out (LOFO) cross-validation across 8 chemically distinct families
     using the exact-anchored V25 architecture (bounded 10-basis net + smooth-gated GBDTs).
  4. Table S17: CPU inference latency (single-curve and batched ms/curve) for locked PhysBasisOp-V25.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from lightgbm import LGBMRegressor
import xgboost as xgb
from scipy.interpolate import PchipInterpolator

ROOT = Path(__file__).resolve().parents[2]
SCRATCH_V25 = ROOT / "data/probes_v25"
OUT_DIR = ROOT / "outputs/v25"
OUT_DIR.mkdir(parents=True, exist_ok=True)
sys.path[:0] = [str(ROOT / "code"), str(ROOT / "code/v25"), str(SCRATCH_V25)]

from train_v25_final import (
    BASIS_V25_NAMES,
    BaggedBoundedBasisNetV25,
    PhysBasisOpV25Final,
    _BoundedBasisMLP,
    _build_tree_feats,
    build_curve_features_v25,
    phys_basis_v25,
)
from run_v25_figs2_to_5 import pure_pchip_or_flat, update_curve_residuals
from v25_finalize_and_benchmark import explain_v25_gated, frac_slots, smooth_gate
from pulse_therm.learning.curve_training import public_tasks
from pulse_therm.learning.evaluate_curve_study import local_reference, score
from pulse_therm.learning.evaluate_transport_v23 import thermal
from pulse_therm.learning.phys_ai_v20 import build_inv_features_v20, build_kappa_features_v20, extract_causal_anchor_stats
from pulse_therm.learning.transport_v23_data import FROZEN

torch.set_num_threads(8)
LOCKED_PATH = ROOT / "models/v25_locked.joblib"


def run_table_s5_unseen_formulas():
    tr_raw = pd.read_parquet(FROZEN["train"]).reset_index(drop=True)
    oot_raw = pd.read_parquet(FROZEN["oot_strict"]).reset_index(drop=True)
    ext_raw = pd.read_parquet(FROZEN["external"]).reset_index(drop=True)

    fcol = "formula_canon" if "formula_canon" in tr_raw.columns else ("formula" if "formula" in tr_raw.columns else None)
    if fcol is None:
        return {"note": "no formula column found"}
    tr_formulas = set(tr_raw[fcol].dropna().astype(str).str.strip())

    out = {}
    for name, raw in [("oot_strict_clean", oot_raw), ("external_clean", ext_raw)]:
        d = pd.read_parquet(SCRATCH_V25 / f"v25_points_{name}.parquet")
        if "formula_canon" in d.columns:
            d["f_str"] = d["formula_canon"].fillna("").astype(str).str.strip()
        else:
            # Map via curve index in raw (for oot_strict_clean, public_tasks filters T1>=250, Tq>=323.15)
            opts = dict(min_query=323.15, min_anchor=250.0) if name == "oot_strict_clean" else {}
            t_tmp, c_tmp = public_tasks(raw, **opts)
            mids_arr = np.asarray(t_tmp.get("mids", np.arange(len(t_tmp["query_T"]))), dtype=int)
            c_mids = mids_arr[c_tmp.rows[:, 0]]
            raw_f = raw[fcol].fillna("").astype(str).str.strip().to_numpy()
            d["f_str"] = raw_f[c_mids[d["curve"].to_numpy()]]
        is_unseen = ~d["f_str"].isin(tr_formulas) & (d["f_str"] != "")
        is_seen = d["f_str"].isin(tr_formulas)
        s_un = score(d.loc[is_unseen, "truth"].to_numpy(), d.loc[is_unseen, "anchor"].to_numpy(), d.loc[is_unseen, "pred"].to_numpy())
        s_se = score(d.loc[is_seen, "truth"].to_numpy(), d.loc[is_seen, "anchor"].to_numpy(), d.loc[is_seen, "pred"].to_numpy())
        out[name] = {
            "unseen_formula": {"n_curves": int(d.loc[is_unseen, "curve"].nunique()), "n_points": int(is_unseen.sum()), **s_un},
            "seen_formula": {"n_curves": int(d.loc[is_seen, "curve"].nunique()), "n_points": int(is_seen.sum()), **s_se},
        }
        print(f"Table S5 [{name}]: unseen_formula ({out[name]['unseen_formula']['n_curves']}c) R2={s_un['R2_delta']:.4f}, MedAPE={s_un['MedAPE_pct']:.2f}% | seen_formula ({out[name]['seen_formula']['n_curves']}c) R2={s_se['R2_delta']:.4f}", flush=True)
    return out


def run_table_s10_fixed_query():
    """Evaluate k=0, 1, 2 on the EXACT SAME non-probe query points (those not chosen as 50% or 80% probes)."""
    out = {}
    for name in ["oot_strict_clean", "external_clean", "local_all"]:
        d = pd.read_parquet(SCRATCH_V25 / f"v25_points_{name}.parquet")
        yt_all, ya_all, p0_all, p1_all, p2_all, pp1_all, pp2_all = [], [], [], [], [], [], []
        n_c = 0
        for cid, g in d.groupby("curve", sort=False):
            g = g.sort_values("T")
            n = len(g)
            if n <= 2:
                continue
            pr2 = sorted(frac_slots(np.arange(n), [0.50, 0.80]))
            pr1 = sorted(frac_slots(np.arange(n), [0.80]))
            if len(pr2) < 2:
                continue
            mask = np.ones(n, dtype=bool)
            mask[pr2] = False
            if not np.any(mask):
                continue
            n_c += 1
            t_q = g["T"].to_numpy()
            y_q = g["truth"].to_numpy()
            a_q = g["anchor"].to_numpy()
            b_q = g["pred"].to_numpy()
            T0, y0, T1, y1 = float(g["T0"].iloc[0]), float(g["y0"].iloc[0]), float(g["T1"].iloc[0]), float(g["y1"].iloc[0])

            p1 = update_curve_residuals(T1, t_q, b_q, y_q, pr1, mode="mix")
            p2 = update_curve_residuals(T1, t_q, b_q, y_q, pr2, mode="mix")
            pp1 = pure_pchip_or_flat(T0, y0, T1, y1, t_q, y_q, pr1, kind="pure_pchip")
            pp2 = pure_pchip_or_flat(T0, y0, T1, y1, t_q, y_q, pr2, kind="pure_pchip")

            yt_all.append(y_q[mask]); ya_all.append(a_q[mask])
            p0_all.append(b_q[mask]); p1_all.append(p1[mask]); p2_all.append(p2[mask])
            pp1_all.append(pp1[mask]); pp2_all.append(pp2[mask])

        yt = np.concatenate(yt_all); ya = np.concatenate(ya_all)
        out[name] = {
            "n_curves": int(n_c),
            "n_fixed_points": int(len(yt)),
            "k0_v25": score(yt, ya, np.concatenate(p0_all)),
            "k1_v25": score(yt, ya, np.concatenate(p1_all)),
            "k2_v25": score(yt, ya, np.concatenate(p2_all)),
            "k1_pchip": score(yt, ya, np.concatenate(pp1_all)),
            "k2_pchip": score(yt, ya, np.concatenate(pp2_all)),
        }
        print(f"Table S10 fixed-query [{name:16s}] ({len(yt):5d} pts): k0={out[name]['k0_v25']['R2_delta']:.4f} -> k1={out[name]['k1_v25']['R2_delta']:.4f} (PCHIP {out[name]['k1_pchip']['R2_delta']:.4f}) -> k2={out[name]['k2_v25']['R2_delta']:.4f} (PCHIP {out[name]['k2_pchip']['R2_delta']:.4f})", flush=True)
    return out


def run_table_s13_lofo():
    """Genuine Leave-One-Family-Out CV across top 8 chemically distinct material families with V25 architecture."""
    tr_raw = pd.read_parquet(FROZEN["train"]).reset_index(drop=True)
    # Filter to real kappa curves for clean family evaluation
    if "channel" in tr_raw.columns:
        tr_k = tr_raw[tr_raw["channel"].astype(str).str.lower() == "kappa"].reset_index(drop=True)
    else:
        tr_k = tr_raw
    fam_counts = tr_k["family"].value_counts()
    # Exclude Unknown/Other/Other_Compound and pick top 8 chemically distinct families
    fams = [f for f in fam_counts.index if str(f).lower() not in {"unknown", "other", "other_compound", "nan", ""}][:8]
    print(f"Table S13 LOFO families ({len(fams)}): {fams}", flush=True)

    tasks_all, c_all = public_tasks(tr_k, min_query=323.15, min_anchor=250.0)
    t_th = thermal(tasks_all)
    B_all, st_all = phys_basis_v25(t_th, cp_bridge=None)
    X_cur_all = build_curve_features_v25(t_th, st_all, scale_invariant=False)
    X_inv_all, X_kap_all = _build_tree_feats(t_th, None, B_all)
    y1_all = st_all["y1"]
    dln_all = st_all["dlnT_1q"]
    g_all = smooth_gate(dln_all)
    n_tot = len(y1_all)
    y_all = np.zeros(n_tot, dtype="float64")
    row_fam = np.empty(n_tot, dtype=object)
    row_cid = np.empty(n_tot, dtype=int)
    ii, jj = np.where(c_all.valid)
    idx = c_all.rows[ii, jj]
    y_all[idx] = c_all.target[c_all.valid]
    dy_all = y_all - y1_all
    row_fam[idx] = c_all.family[ii]
    row_cid[idx] = ii

    lofo_res = {}
    for fam in fams:
        t0 = time.time()
        m_te = (row_fam == fam)
        m_tr = ~m_te
        if m_te.sum() < 50:
            continue
        # Train fast exact-anchored V25 (2-bag BoundedBasisNet + smooth-gated LGBM + XGB) strictly without held-out family
        bnet = BaggedBoundedBasisNetV25(n_bags=2, epochs=22, hidden=144, seed=42)
        bnet.fit(X_cur_all[m_tr], B_all[m_tr], dy_all[m_tr], np.ones(int(m_tr.sum()), dtype="float64"))
        dy_b_te, _, _ = bnet.predict_detail(X_cur_all[m_te], B_all[m_te])

        lgb = LGBMRegressor(n_estimators=500, num_leaves=47, learning_rate=0.05, subsample=0.85, colsample_bytree=0.80, reg_lambda=8.0, min_child_samples=40, random_state=42, n_jobs=8, verbose=-1)
        lgb.fit(X_inv_all[m_tr], dy_all[m_tr])
        dy_l_te = g_all[m_te] * lgb.predict(X_inv_all[m_te])

        xgr = xgb.XGBRegressor(n_estimators=450, max_depth=6, learning_rate=0.05, subsample=0.85, colsample_bytree=0.80, reg_lambda=8.0, random_state=42, n_jobs=8, tree_method="hist")
        xgr.fit(X_kap_all[m_tr], dy_all[m_tr])
        dy_x_te = g_all[m_te] * xgr.predict(X_kap_all[m_te])

        dy_pred = 0.35 * dy_b_te + 0.325 * dy_l_te + 0.325 * dy_x_te
        pred_te = y1_all[m_te] + dy_pred
        invT_te = y1_all[m_te] - dln_all[m_te]
        cold_te = y1_all[m_te] + st_all["s_cold_clip"][m_te] * dln_all[m_te]

        s0 = score(y_all[m_te], y1_all[m_te], pred_te)
        s_inv = score(y_all[m_te], y1_all[m_te], invT_te)
        s_cold = score(y_all[m_te], y1_all[m_te], cold_te)

        # 1-probe and 2-probe on held-out family
        df_f = pd.DataFrame({
            "curve": row_cid[m_te],
            "T": np.asarray(tasks_all["query_T"], dtype="float64")[m_te],
            "T1": np.asarray(tasks_all["support_T"], dtype="float64")[m_te, 1],
            "truth": y_all[m_te],
            "anchor": y1_all[m_te],
            "pred": pred_te,
        })
        yt1, ya1, p1_l, yt2, ya2, p2_l = [], [], [], [], [], []
        for cid, g in df_f.groupby("curve", sort=False):
            g = g.sort_values("T")
            n = len(g)
            if n <= 1:
                continue
            t_q, y_q, a_q, b_q = g["T"].to_numpy(), g["truth"].to_numpy(), g["anchor"].to_numpy(), g["pred"].to_numpy()
            T1 = float(g["T1"].iloc[0])
            pr1 = sorted(frac_slots(np.arange(n), [0.80]))
            m1 = np.ones(n, dtype=bool); m1[pr1] = False
            if np.any(m1):
                p1 = update_curve_residuals(T1, t_q, b_q, y_q, pr1, mode="mix")
                yt1.append(y_q[m1]); ya1.append(a_q[m1]); p1_l.append(p1[m1])
            if n > 2:
                pr2 = sorted(frac_slots(np.arange(n), [0.50, 0.80]))
                m2 = np.ones(n, dtype=bool); m2[pr2] = False
                if len(pr2) == 2 and np.any(m2):
                    p2 = update_curve_residuals(T1, t_q, b_q, y_q, pr2, mode="mix")
                    yt2.append(y_q[m2]); ya2.append(a_q[m2]); p2_l.append(p2[m2])

        r2_1p = float(score(np.concatenate(yt1), np.concatenate(ya1), np.concatenate(p1_l))["R2_delta"])
        r2_2p = float(score(np.concatenate(yt2), np.concatenate(ya2), np.concatenate(p2_l))["R2_delta"])
        lofo_res[str(fam)] = {
            "n_curves": int(df_f["curve"].nunique()),
            "n_points": int(len(df_f)),
            "invT_R2": float(s_inv["R2_delta"]),
            "cold_slope_R2": float(s_cold["R2_delta"]),
            "v25_0p_R2": float(s0["R2_delta"]),
            "v25_1p_R2": r2_1p,
            "v25_2p_R2": r2_2p,
        }
        print(f"  LOFO [{fam:22s}] ({df_f['curve'].nunique():4d}c): 1/T={s_inv['R2_delta']:+.3f}, Cold={s_cold['R2_delta']:+.3f}, V25 0p={s0['R2_delta']:+.4f} -> 1p={r2_1p:.4f} -> 2p={r2_2p:.4f} ({time.time()-t0:.1f}s)", flush=True)
    return lofo_res


def run_table_s17_latency():
    ck = joblib.load(LOCKED_PATH)
    mdl, wk, wa4 = ck["model"], ck["wk"], ck["wa4"]
    ood_model, ood_s0, cp_gamma, cp_q90 = ck["ood_model"], ck["ood_s0"], ck["cp_gamma"], ck["cp_q90"]
    oot_raw = pd.read_parquet(FROZEN["oot_strict"]).reset_index(drop=True)
    tasks, c = public_tasks(oot_raw, min_query=323.15, min_anchor=250.0)
    n_curves = len(c.family)
    # Warm-up
    _ = explain_v25_gated(mdl, tasks, wk, wa4, ood_model, ood_s0, cp_gamma, cp_q90)
    t0 = time.perf_counter()
    for _ in range(3):
        _ = explain_v25_gated(mdl, tasks, wk, wa4, ood_model, ood_s0, cp_gamma, cp_q90)
    dt_batch = (time.perf_counter() - t0) / 3.0
    ms_per_curve_batch = float(dt_batch * 1000.0 / n_curves)
    ms_per_point_batch = float(dt_batch * 1000.0 / len(tasks["query_T"]))

    # Single-curve latency (average over 20 curves)
    single_times = []
    for ci in range(20):
        rows = c.rows[ci, c.valid[ci]]
        sub_t = {k: np.asarray(v)[rows] for k, v in tasks.items()}
        ts = time.perf_counter()
        _ = explain_v25_gated(mdl, sub_t, wk, wa4, ood_model, ood_s0, cp_gamma, cp_q90)
        single_times.append((time.perf_counter() - ts) * 1000.0)
    res = {
        "n_curves_batch": int(n_curves),
        "n_points_batch": int(len(tasks["query_T"])),
        "batch_total_s": float(dt_batch),
        "batch_ms_per_curve": ms_per_curve_batch,
        "batch_ms_per_point": ms_per_point_batch,
        "single_curve_median_ms": float(np.median(single_times)),
        "single_curve_mean_ms": float(np.mean(single_times)),
    }
    print(f"Table S17 Latency: batched={ms_per_curve_batch:.2f} ms/curve ({ms_per_point_batch:.3f} ms/pt), single-curve median={res['single_curve_median_ms']:.1f} ms", flush=True)
    return res


def main():
    t0 = time.time()
    out = {
        "table_s5_unseen_formulas": run_table_s5_unseen_formulas(),
        "table_s10_fixed_query": run_table_s10_fixed_query(),
        "table_s17_latency": run_table_s17_latency(),
        "table_s13_lofo": run_table_s13_lofo(),
    }
    out_p = OUT_DIR / "v25_supp_results.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"ALL SUPP DONE in {time.time()-t0:.1f}s -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
