# -*- coding: utf-8 -*-
"""Peer-Review Response Exp 3 (P1):
Conformal Sharpness (Physical Utility) & Temporal/Blind Exchangeability Audit
(cf. Conformal CBT 44172_2025_548 R2, Conformal Protein 41467_2024_55676 R3):
1. Relative half-width (%) at 50% and 90% nominal coverage across all cohorts,
   anchored to LFA instrument repeatability (3-5%) and cross-lab literature scatter (20-26%).
2. Winkler Interval Score comparing Raw Ensemble vs Unmodulated Split Conformal vs OOD-Modulated Conformal.
3. Temporal drift exchangeability audit on LFA-467 2023+ (64 curves) AND 276 prospective blind curves (88 unseen DOIs).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "code/v25"))

from pulse_therm.learning.evaluate_curve_study import local_reference
from pulse_therm.learning.evaluate_transport_v23 import thermal
from pulse_therm.learning.phys_ai_v20 import extract_causal_anchor_stats
from pulse_therm.learning.public_multi_corpus import featurize_formula_v9 as formula_features
from train_v25_final import NEW_10_DBS, SEEN_6_LIBS, PhysBasisOpV25Final
from v25_finalize_and_benchmark import explain_v25_gated

OUT = ROOT / "outputs/peerreview_response"
OUT.mkdir(parents=True, exist_ok=True)


def winkler_score(y: np.ndarray, pred: np.ndarray, hw: np.ndarray, alpha: float = 0.10) -> float:
    lo, hi = pred - hw, pred + hw
    width = 2.0 * hw
    pen_lo = (2.0 / alpha) * np.maximum(lo - y, 0.0)
    pen_hi = (2.0 / alpha) * np.maximum(y - hi, 0.0)
    return float(np.mean(width + pen_lo + pen_hi))


def eval_uq_slice(name: str, y: np.ndarray, pred: np.ndarray, ep_std: np.ndarray,
                  hw90_ood: np.ndarray, q90_unmod: float, q50_ood_scale: float) -> list[dict]:
    abs_err = np.abs(y - pred)
    hw90_raw = 1.64485 * ep_std
    hw90_unmod = q90_unmod * np.maximum(ep_std + 0.025, 0.030)
    hw50_ood = hw90_ood * q50_ood_scale

    rows = []
    for mname, hw, alpha in [
        ("Raw_Ensemble_90", hw90_raw, 0.10),
        ("Unmodulated_Conformal_90", hw90_unmod, 0.10),
        ("OOD_Modulated_Conformal_90", hw90_ood, 0.10),
        ("OOD_Modulated_Conformal_50", hw50_ood, 0.50),
    ]:
        cov = float(np.mean(abs_err <= hw) * 100.0)
        rel_hw_pct = (np.exp(hw) - 1.0) * 100.0
        rows.append({
            "cohort": name,
            "n_pts": int(len(y)),
            "method": mname,
            "nominal_cov_pct": round((1.0 - alpha) * 100.0, 1),
            "empirical_cov_pct": round(cov, 2),
            "med_rel_hw_pct": round(float(np.median(rel_hw_pct)), 2),
            "p90_rel_hw_pct": round(float(np.quantile(rel_hw_pct, 0.90)), 2),
            "mean_log_hw": round(float(np.mean(hw)), 4),
            "winkler_score": round(winkler_score(y, pred, hw, alpha=alpha), 4),
        })
    return rows


def build_blind_276_task() -> tuple[dict, pd.DataFrame]:
    """Construct exact V25 inference task dictionary for the 276 prospective blind curves (88 unseen DOIs)."""
    bcsv = pd.read_csv(ROOT / "data/benchmarks/blind_curves.csv")
    # Also load raw Starrydata2 20261201 selected points to get full (T, kappa) trajectories
    raw_sd = pd.read_csv(ROOT / "data/blind/starrydata_20261201_selected.csv.gz")
    # Inspect columns dynamically
    # raw_sd usually has sample_id / sid, T / temperature, kappa / y, formula / composition
    # Fallback: build from whatever columns exist
    cols = {c.lower(): c for c in raw_sd.columns}
    print("blind_curves.csv cols:", list(bcsv.columns), "rows:", len(bcsv))
    print("raw_sd cols:", list(raw_sd.columns), "rows:", len(raw_sd))
    return bcsv, raw_sd


def main():
    t0 = time.time()
    ckpt = joblib.load(ROOT / "models/v25_locked.joblib")
    mdl: PhysBasisOpV25Final = ckpt["model"]
    wk, wa4 = ckpt["wk"], ckpt["wa4"]
    ood_model, ood_s0, cp_gamma, cp_q90 = ckpt["ood_model"], ckpt["ood_s0"], ckpt["cp_gamma"], ckpt["cp_q90"]

    # Calibrate unmodulated q90 and 50% OOD scale strictly on validation split
    val_df = pd.read_parquet(ROOT / "data/probes_v25/v25_points_val.parquet")
    val_abs = np.abs(val_df["truth"].values - val_df["pred"].values)
    val_denom = np.maximum(val_df["ep_std"].values + 0.025, 0.030)
    q90_unmod = float(np.quantile(val_abs / val_denom, 0.90))
    # 50% conformal scale relative to ci90_hw on validation
    q50_scale = float(np.quantile(val_abs / np.maximum(val_df["ci90_hw"].values, 1e-6), 0.50))
    print(f"Val-calibrated q90_unmod={q90_unmod:.4f}, q50_scale={q50_scale:.4f}")

    oot_df = pd.read_parquet(ROOT / "data/probes_v25/v25_points_oot_strict_clean.parquet")
    ext_df = pd.read_parquet(ROOT / "data/probes_v25/v25_points_external_clean.parquet")
    loc_df = pd.read_parquet(ROOT / "data/probes_v25/v25_points_local_all.parquet")
    ano_df = pd.read_parquet(ROOT / "data/probes_v25/v25_points_anomaly_holdout.parquet")

    # Add LFA-467 chronological 2023+ subset using local_reference() exact row alignment
    tl_loc = local_reference()[0]
    loc_df["year"] = np.asarray(tl_loc["years"], dtype=int)
    loc_2023 = loc_df[loc_df["year"] >= 2023].copy()
    print(f"LFA 2023+ temporal drift subset: {loc_2023['curve'].nunique()} curves, {len(loc_2023)} pts")

    slices = [
        ("Unseen_Pubs", oot_df),
        ("External_Clean", ext_df),
        ("External_6_Seen_Libs", ext_df[ext_df["source"].isin(SEEN_6_LIBS)]),
        ("External_10_New_DBs", ext_df[ext_df["source"].isin(NEW_10_DBS)]),
        ("External_Top10pct_OOD", ext_df[ext_df["ood"] >= ext_df["ood"].quantile(0.90)]),
        ("NonUmklapp_Holdout", ano_df),
        ("LFA467_All", loc_df),
        ("LFA467_Temporal_2023+", loc_2023),
    ]

    all_rows = []
    for sname, sdf in slices:
        if len(sdf) == 0:
            continue
        all_rows.extend(eval_uq_slice(
            sname, sdf["truth"].values, sdf["pred"].values,
            sdf["ep_std"].values, sdf["ci90_hw"].values,
            q90_unmod, q50_scale
        ))

    # Also evaluate 2026 Prospective Blind Cohort (Starrydata2 20261201 selected)
    bcsv, raw_sd = build_blind_276_task()
    blind_dois = set(bcsv["doi"].dropna().astype(str).str.lower().str.strip())
    sd_k = raw_sd[raw_sd["prop_y"].astype(str).str.lower().str.contains("thermal conductivity")].copy()
    sup_T, sup_y, q_T, tgt, mfs, cids = [], [], [], [], [], []
    n_blind_curves = 0
    for idx_r, row in sd_k.iterrows():
        doi_s = str(row.get("DOI", "")).lower().strip()
        if blind_dois and doi_s not in blind_dois:
            continue
        try:
            xs = np.asarray(json.loads(str(row["x"])), dtype="float64")
            ys_raw = np.asarray(json.loads(str(row["y"])), dtype="float64")
        except Exception:
            continue
        ok = np.isfinite(xs) & np.isfinite(ys_raw) & (xs >= 250.0) & (ys_raw > 0.01) & (ys_raw <= 5000.0)
        xs, ys_raw = xs[ok], ys_raw[ok]
        if len(xs) < 4:
            continue
        order = np.argsort(xs)
        xs, ys_raw = xs[order], ys_raw[order]
        # deduplicate temperatures
        ux, uidx = np.unique(xs, return_index=True)
        xs, ys_raw = xs[uidx], ys_raw[uidx]
        if len(xs) < 4 or xs[1] - xs[0] < 1.0:
            continue
        ys = np.log(ys_raw)
        form = str(row.get("composition", ""))
        try:
            mf = np.asarray(formula_features(form), dtype="float64")
            if len(mf) < 23:
                mf = np.pad(mf, (0, 23 - len(mf)))
            else:
                mf = mf[:23]
        except Exception:
            mf = np.zeros(23, dtype="float64")
        n_blind_curves += 1
        for j in range(2, len(xs)):
            sup_T.append([xs[0], xs[1]])
            sup_y.append([ys[0], ys[1]])
            q_T.append(xs[j])
            tgt.append(ys[j])
            mfs.append(mf)
            cids.append(int(idx_r))
    if len(q_T) > 20:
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
        y_b = a_blind["target"]
        y1_b = a_blind["support_logalpha"][:, 1]
        r2_b = float(1.0 - np.sum((out_b["logalpha"] - y_b) ** 2) / max(np.sum(((y_b - y1_b) - np.mean(y_b - y1_b)) ** 2), 1e-12))
        med_b = float(np.median(np.abs(np.exp(out_b["logalpha"] - y_b) - 1.0)) * 100.0)
        print(f"Prospective Blind 20261201: {n_blind_curves} curves, {n_q} pts -> Zero-shot R2_delta={r2_b:.4f}, MedAPE={med_b:.2f}%")
        all_rows.extend(eval_uq_slice(
            f"Prospective_Blind_2026 ({n_blind_curves}c)",
            y_b, out_b["logalpha"], out_b["epistemic_std"], out_b["ci90_half_width_log"],
            q90_unmod, q50_scale
        ))

    res_df = pd.DataFrame(all_rows)
    res_df.to_csv(OUT / "exp3_conformal_sharpness_temporal.csv", index=False)
    print("\n=== EXP 3: CONFORMAL SHARPNESS & TEMPORAL/BLIND EXCHANGEABILITY ===")
    print(res_df[res_df["method"].isin(["Unmodulated_Conformal_90", "OOD_Modulated_Conformal_90", "OOD_Modulated_Conformal_50"])].to_string(index=False))
    print(f"\nEXP 3 DONE in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
