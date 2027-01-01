# -*- coding: utf-8 -*-
"""Peer-Review Response Exp 4 & 5 (P1):
4A. Near-ambient anchor noise propagation (y0, y1 noise in {0, 1, 2, 3, 5}% x 10 repeats)
    stratified by cold step span dT01 = T1 - T0: PhysBasisOp-V25 vs Clipped Cold-Slope vs PureSlope.
4B. Real experimental Cp(T) corpus audit (830 curves in cp_rho_corpus.parquet) quantifying
    Debye-Sommerfeld CpBridgeV10 relative-change error (MedAPE, P90, R2).
5A. 4D continuous Domain of Applicability (DOA) error phase diagram along pre-computable axes:
    (1) Extrapolation ratio Tq/T1, (2) Nearest-neighbor chemical distance to training set,
    (3) Cold step span dT01, (4) Cold slope magnitude |s0|.
5B. End-to-end Compute, Memory, Latency & Furnace Break-Even Cost Audit.
"""
from __future__ import annotations

import json
import os
import platform
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "code/v25"))

from pulse_therm.learning.public_multi_corpus import featurize_formula_v9 as formula_features
from pulse_therm.learning.phys_ai_v10 import _quantum_cp_log
from pulse_therm.learning.curve_training import public_tasks
from pulse_therm.learning.evaluate_curve_study import local_reference
from pulse_therm.learning.evaluate_transport_v23 import thermal
from pulse_therm.learning.phys_ai_v20 import extract_causal_anchor_stats
from pulse_therm.learning.transport_v23_data import FROZEN
from train_v25_final import PhysBasisOpV25Final
from v25_finalize_and_benchmark import explain_v25_gated

OUT = ROOT / "outputs/peerreview_response"
OUT.mkdir(parents=True, exist_ok=True)


def r2_delta(y: np.ndarray, y1: np.ndarray, pred: np.ndarray) -> float:
    dy = y - y1
    return float(1.0 - np.sum((pred - y) ** 2) / max(np.sum((dy - np.mean(dy)) ** 2), 1e-12))


def medape(y: np.ndarray, pred: np.ndarray) -> float:
    return float(np.median(np.abs(np.exp(pred - y) - 1.0)) * 100.0)


def subset_task(a: dict, keep_mask: np.ndarray) -> dict:
    n = len(a["target"])
    return {k: (v[keep_mask] if isinstance(v, np.ndarray) and len(v) == n else v) for k, v in a.items()}


def exp4a_anchor_noise(mdl, wk, wa4, ood_model, ood_s0, cp_gamma, cp_q90, cohorts: dict[str, dict]):
    """Inject independent multiplicative Gaussian noise on (y0, y1) and compare V25 vs Clipped Cold-Slope."""
    noise_levels = [0.0, 0.01, 0.02, 0.03, 0.05]
    n_rep = 8
    rows = []
    span_rows = []

    for cname in ("unseen", "external", "local"):
        a = cohorts[cname]
        y_true = a["target"]
        st0 = extract_causal_anchor_stats(a)
        y1_clean = st0["y1"]
        dt01 = st0["t1_k"] - st0["t0_k"]

        for sigma in noise_levels:
            reps = 1 if sigma == 0.0 else n_rep
            r2_v25_l, r2_cs_l, med_v25_l, med_cs_l = [], [], [], []
            rng = np.random.default_rng(1000 + int(sigma * 1000))

            # Track span-stratified at sigma=0.03
            span_acc = {}
            for rep in range(reps):
                a_noisy = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in a.items()}
                if sigma > 0.0:
                    # Curve-consistent noise on (y0, y1) so all queries of the same curve share the same noisy anchors
                    uniq_c, inv = np.unique(a["mids"], return_inverse=True)
                    eps = rng.normal(0.0, sigma, size=(len(uniq_c), 2))
                    a_noisy["support_logalpha"] = a["support_logalpha"] + eps[inv]

                out = explain_v25_gated(mdl, a_noisy, wk, wa4, ood_model, ood_s0, cp_gamma, cp_q90)
                st_n = extract_causal_anchor_stats(a_noisy)
                pred_v25 = out["logalpha"]
                pred_cs = st_n["y1"] + st_n["s_cold_clip"] * st_n["dlnT_1q"]

                # Evaluate against clean ground-truth y_true and clean anchor y1_clean
                r2_v25_l.append(r2_delta(y_true, y1_clean, pred_v25))
                r2_cs_l.append(r2_delta(y_true, y1_clean, pred_cs))
                med_v25_l.append(medape(y_true, pred_v25))
                med_cs_l.append(medape(y_true, pred_cs))

                if abs(sigma - 0.03) < 1e-9:
                    for lo, hi, lab in [(0, 40, "<40 K"), (40, 70, "40-70 K"), (70, 100, "70-100 K"), (100, 9999, ">=100 K")]:
                        m = (dt01 >= lo) & (dt01 < hi)
                        if m.sum() >= 25:
                            span_acc.setdefault(lab, []).append((
                                r2_delta(y_true[m], y1_clean[m], pred_v25[m]),
                                r2_delta(y_true[m], y1_clean[m], pred_cs[m]),
                                medape(y_true[m], pred_v25[m]),
                                medape(y_true[m], pred_cs[m]),
                                int(m.sum()),
                            ))

            rows.append({
                "cohort": cname,
                "anchor_noise_pct": round(sigma * 100.0, 1),
                "v25_r2_mean": round(float(np.mean(r2_v25_l)), 4),
                "v25_r2_std": round(float(np.std(r2_v25_l)), 4),
                "cold_slope_r2_mean": round(float(np.mean(r2_cs_l)), 4),
                "cold_slope_r2_std": round(float(np.std(r2_cs_l)), 4),
                "r2_gain_v25_vs_cs": round(float(np.mean(r2_v25_l) - np.mean(r2_cs_l)), 4),
                "v25_medape": round(float(np.mean(med_v25_l)), 2),
                "cold_slope_medape": round(float(np.mean(med_cs_l)), 2),
            })
            for lab, vals in span_acc.items():
                arr = np.asarray(vals)
                span_rows.append({
                    "cohort": cname, "noise_pct": 3.0, "dT01_bin": lab, "n_pts": int(arr[0, 4]),
                    "v25_r2": round(float(np.mean(arr[:, 0])), 4),
                    "cold_slope_r2": round(float(np.mean(arr[:, 1])), 4),
                    "v25_medape": round(float(np.mean(arr[:, 2])), 2),
                    "cold_slope_medape": round(float(np.mean(arr[:, 3])), 2),
                })

    df_noise = pd.DataFrame(rows)
    df_span = pd.DataFrame(span_rows)
    df_noise.to_csv(OUT / "exp4a_anchor_noise_propagation.csv", index=False)
    df_span.to_csv(OUT / "exp4a_anchor_noise_by_dT01.csv", index=False)
    return df_noise, df_span


def exp4b_cp_bridge_audit(mdl: PhysBasisOpV25Final) -> pd.DataFrame:
    """Audit Debye-Sommerfeld CpBridgeV10 accuracy on 830 real experimental Cp(T) curves."""
    cp_df = pd.read_parquet(ROOT / "data/auxiliary/cp_rho_corpus.parquet")
    cb = mdl.cp_bridge
    true_dln, pred_dln, fams, ratios = [], [], [], []
    n_curves_used = 0

    for _, row in cp_df.iterrows():
        tk = np.asarray(row["tk"], dtype="float64")
        cp = np.asarray(row["cp_j_kgk"], dtype="float64")
        ok = np.isfinite(tk) & np.isfinite(cp) & (tk >= 250.0) & (cp > 10.0)
        tk, cp = tk[ok], cp[ok]
        if len(tk) < 4:
            continue
        order = np.argsort(tk)
        tk, cp = tk[order], cp[order]
        form = str(row.get("formula_canon") or row.get("composition") or "")
        try:
            mf = np.asarray(formula_features(form), dtype="float64")
            if len(mf) < 23:
                mf = np.pad(mf, (0, 23 - len(mf)))
            else:
                mf = mf[:23]
        except Exception:
            mf = np.zeros(23, dtype="float64")
        t1 = tk[0]
        cp1 = cp[0]
        tqs = tk[1:]
        cps = cp[1:]
        # Call CpBridgeV10.predict_params + _quantum_cp_log
        mfs = np.tile(mf, (len(tqs), 1))
        t1s = np.full(len(tqs), t1)
        theta_d, c_anh = cb.predict_params(mfs)
        d_pred = _quantum_cp_log(tqs, theta_d, mfs, c_anh) - _quantum_cp_log(t1s, theta_d, mfs, c_anh)
        d_true = np.log(cps / cp1)
        true_dln.extend(d_true.tolist())
        pred_dln.extend(np.asarray(d_pred, dtype="float64").tolist())
        fams.extend([str(row.get("family", "other"))] * len(tqs))
        ratios.extend((tqs / t1).tolist())
        n_curves_used += 1

    t_arr = np.asarray(true_dln)
    p_arr = np.asarray(pred_dln)
    r_arr = np.asarray(ratios)
    rel_err = np.abs(np.exp(p_arr - t_arr) - 1.0) * 100.0
    const_rel_err = np.abs(np.exp(0.0 - t_arr) - 1.0) * 100.0
    r2_cp = float(1.0 - np.sum((p_arr - t_arr) ** 2) / max(np.sum((t_arr - np.mean(t_arr)) ** 2), 1e-12))

    rows = [{
        "slice": f"All_Real_Cp ({n_curves_used} curves)",
        "n_pts": int(len(t_arr)),
        "cp_bridge_medape_pct": round(float(np.median(rel_err)), 2),
        "cp_bridge_p90_ape_pct": round(float(np.quantile(rel_err, 0.90)), 2),
        "const_cp_medape_pct": round(float(np.median(const_rel_err)), 2),
        "const_cp_p90_ape_pct": round(float(np.quantile(const_rel_err, 0.90)), 2),
        "cp_bridge_r2": round(r2_cp, 4),
    }]
    for lo, hi, lab in [(1.0, 1.5, "Tq/T1 1.0-1.5x"), (1.5, 2.0, "Tq/T1 1.5-2.0x"), (2.0, 99.0, "Tq/T1 >=2.0x")]:
        m = (r_arr >= lo) & (r_arr < hi)
        if m.sum() >= 20:
            rows.append({
                "slice": lab, "n_pts": int(m.sum()),
                "cp_bridge_medape_pct": round(float(np.median(rel_err[m])), 2),
                "cp_bridge_p90_ape_pct": round(float(np.quantile(rel_err[m], 0.90)), 2),
                "const_cp_medape_pct": round(float(np.median(const_rel_err[m])), 2),
                "const_cp_p90_ape_pct": round(float(np.quantile(const_rel_err[m], 0.90)), 2),
                "cp_bridge_r2": round(float(1.0 - np.sum((p_arr[m] - t_arr[m]) ** 2) / max(np.sum((t_arr[m] - np.mean(t_arr[m])) ** 2), 1e-12)), 4),
            })
    df_cp = pd.DataFrame(rows)
    df_cp.to_csv(OUT / "exp4b_cp_bridge_audit.csv", index=False)
    return df_cp


def exp5a_doa_4d(tr: dict, oot: dict, ext: dict, oot_df: pd.DataFrame, ext_df: pd.DataFrame) -> pd.DataFrame:
    """4D continuous Domain of Applicability error phase diagram along pre-computable axes."""
    # Compute nearest-neighbor standardized chemical distance from train curves
    tr_mf_df = pd.DataFrame(tr["mat_feats"])
    tr_mf_df["mid"] = tr["mids"]
    tr_uniq = tr_mf_df.drop_duplicates("mid").drop(columns=["mid"]).values.astype("float64")
    scaler = StandardScaler()
    tr_s = np.clip(scaler.fit_transform(tr_uniq), -5.0, 5.0)
    nn = NearestNeighbors(n_neighbors=1, metric="euclidean").fit(tr_s)

    def curve_chem_dist(a: dict) -> dict:
        dfm = pd.DataFrame(a["mat_feats"])
        dfm["mid"] = a["mids"]
        u = dfm.drop_duplicates("mid")
        xs = np.clip(scaler.transform(u.drop(columns=["mid"]).values.astype("float64")), -5.0, 5.0)
        dists, _ = nn.kneighbors(xs)
        return dict(zip(u["mid"].values, dists[:, 0]))

    d_oot = curve_chem_dist(oot)
    d_ext = curve_chem_dist(ext)

    comb = pd.concat([
        oot_df.assign(cohort="unseen", chem_dist=oot_df["mid"].map(d_oot)),
        ext_df.assign(cohort="external", chem_dist=ext_df["mid"].map(d_ext)),
    ], ignore_index=True)

    comb["t_ratio"] = comb["T"] / np.maximum(comb["T1"], 1.0)
    comb["dT01"] = comb["T1"] - comb["T0"]
    comb["abs_s0"] = np.abs(comb["cold_slope"])
    comb["ape_pct"] = np.abs(np.exp(comb["pred"] - comb["truth"]) - 1.0) * 100.0

    axes = [
        ("Tq/T1_ratio", "t_ratio", [(1.0, 1.4, "1.0-1.4x"), (1.4, 1.8, "1.4-1.8x"), (1.8, 2.3, "1.8-2.3x"), (2.3, 3.0, "2.3-3.0x"), (3.0, 99.0, ">=3.0x")]),
        ("Chem_NN_Dist", "chem_dist", [(0.0, 0.2, "0.0-0.2 (Seen)"), (0.2, 1.0, "0.2-1.0 (Near)"), (1.0, 2.5, "1.0-2.5 (Mid)"), (2.5, 5.0, "2.5-5.0 (Far)"), (5.0, 999.0, ">=5.0 (OOD)")]),
        ("Cold_Span_dT01", "dT01", [(0.0, 30.0, "<30 K"), (30.0, 60.0, "30-60 K"), (60.0, 100.0, "60-100 K"), (100.0, 9999.0, ">=100 K")]),
        ("Cold_Slope_|s0|", "abs_s0", [(0.0, 0.3, "0.0-0.3 (Flat)"), (0.3, 0.7, "0.3-0.7 (Mod)"), (0.7, 1.2, "0.7-1.2 (Umklapp)"), (1.2, 99.0, ">=1.2 (Steep)")]),
    ]
    rows = []
    for aname, col, bins in axes:
        for lo, hi, lab in bins:
            sub = comb[(comb[col] >= lo) & (comb[col] < hi)]
            if len(sub) < 30:
                continue
            r2 = r2_delta(sub["truth"].values, sub["anchor"].values, sub["pred"].values)
            cov90 = float(np.mean(np.abs(sub["truth"] - sub["pred"]) <= sub["ci90_hw"]) * 100.0)
            rows.append({
                "axis": aname, "bin": lab, "n_pts": int(len(sub)),
                "r2_delta": round(r2, 4),
                "medape_pct": round(float(sub["ape_pct"].median()), 2),
                "p90_ape_pct": round(float(sub["ape_pct"].quantile(0.90)), 2),
                "severe50_pct": round(float(np.mean(sub["ape_pct"] > 50.0) * 100.0), 2),
                "cov90_pct": round(cov90, 2),
            })
    df_doa = pd.DataFrame(rows)
    df_doa.to_csv(OUT / "exp5a_domain_of_applicability_4d.csv", index=False)
    return df_doa


def exp5b_compute_audit(mdl, wk, wa4, ood_model, ood_s0, cp_gamma, cp_q90, oot: dict, df_oot: pd.DataFrame | None = None) -> dict:
    """Measure exact model size, parameter count, CPU batched & single-curve latency, and furnace break-even."""
    model_bytes = (ROOT / "models/v25_locked.joblib").stat().st_size
    n_basis_params = sum(t.numel() for sd in mdl.basis_net.state_dicts_ for t in sd.values())
    n_slope_params = sum(t.numel() for sd in mdl.slope_net.state_dicts_ for t in sd.values())

    # Warm-up
    a_warm = subset_task(oot, np.arange(len(oot["target"])) < 64)
    _ = explain_v25_gated(mdl, a_warm, wk, wa4, ood_model, ood_s0, cp_gamma, cp_q90)

    # Batched throughput on the full unseen cohort.  Use the same three-run
    # mean as Supplementary Table S17 so the two latency reports are identical.
    t_s = time.perf_counter()
    for _ in range(3):
        _ = explain_v25_gated(mdl, oot, wk, wa4, ood_model, ood_s0, cp_gamma, cp_q90)
    t_batch = (time.perf_counter() - t_s) / 3.0
    n_curves = len(np.unique(oot["mids"]))

    # Single-curve latency on the first 20 curves, as in Table S17.
    single_ms = []
    uniq = np.unique(oot["mids"])
    for c in uniq[:20]:
        a_one = subset_task(oot, oot["mids"] == c)
        t_s = time.perf_counter()
        _ = explain_v25_gated(mdl, a_one, wk, wa4, ood_model, ood_s0, cp_gamma, cp_q90)
        single_ms.append((time.perf_counter() - t_s) * 1000.0)
    t_single_ms = float(np.median(single_ms))

    # End-to-end CPU latency (raw dataframe -> public_tasks feature construction -> thermal -> explain_v25_gated + UQ)
    e2e_batch_sec = None
    e2e_batch_ms = None
    e2e_single_ms = None
    e2e_speedup = None
    if df_oot is not None:
        t_s = time.perf_counter()
        for _ in range(3):
            a_e2e = thermal(public_tasks(df_oot, min_query=323.15, min_anchor=250.0)[0])
            _ = explain_v25_gated(mdl, a_e2e, wk, wa4, ood_model, ood_s0, cp_gamma, cp_q90)
        e2e_batch_sec = (time.perf_counter() - t_s) / 3.0
        e2e_batch_ms = e2e_batch_sec / n_curves * 1000.0

        e2e_singles = []
        id_col = "record_uid" if "record_uid" in df_oot.columns else df_oot.columns[0]
        sample_ids = df_oot[id_col].dropna().unique()[:20]
        for cid in sample_ids:
            df_one = df_oot[df_oot[id_col] == cid]
            t_s = time.perf_counter()
            a_one_e2e = thermal(public_tasks(df_one, min_query=323.15, min_anchor=250.0)[0])
            if len(a_one_e2e["target"]) > 0:
                _ = explain_v25_gated(mdl, a_one_e2e, wk, wa4, ood_model, ood_s0, cp_gamma, cp_q90)
                e2e_singles.append((time.perf_counter() - t_s) * 1000.0)
        if e2e_singles:
            e2e_single_ms = float(np.median(e2e_singles))
            e2e_speedup = int(round((35.0 * 60.0 * 1000.0) / max(e2e_single_ms, 0.01)))

    # Table S17 is the canonical latency estimate (same host, isolated run).
    # Report it alongside this run's wall time; absolute wall time is
    # load-dependent and must not be quoted as a competing headline value.
    supp = json.loads((ROOT / "data/benchmarks/v25_supp_results.json").read_text(encoding="utf8"))
    canonical = supp["table_s17_latency"]
    canonical_batch = float(canonical["batch_ms_per_curve"])
    canonical_single = float(canonical["single_curve_median_ms"])

    audit = {
        "cpu": platform.processor() or platform.machine(),
        "os": f"{platform.system()} {platform.release()}",
        "python": platform.python_version(),
        "checkpoint_mb": round(model_bytes / (1024 ** 2), 2),
        "neural_basis_params": int(n_basis_params),
        "neural_slope_params": int(n_slope_params),
        "total_neural_params": int(n_basis_params + n_slope_params),
        "tree_experts_count": 9,
        "batched_n_curves": int(n_curves),
        "batched_n_queries": int(len(oot["target"])),
        "canonical_batch_ms_per_curve": round(canonical_batch, 3),
        "canonical_single_curve_median_ms": round(canonical_single, 1),
        "this_run_batched_total_sec": round(t_batch, 3),
        "this_run_batched_ms_per_curve": round(t_batch / n_curves * 1000.0, 3),
        "this_run_batched_ms_per_point": round(t_batch / len(oot["target"]) * 1000.0, 3),
        "this_run_single_curve_median_ms": round(t_single_ms, 1),
        "this_run_single_curve_mean_ms": round(float(np.mean(single_ms)), 1),
        "e2e_batched_total_sec": round(e2e_batch_sec, 3) if e2e_batch_sec is not None else None,
        "e2e_batched_ms_per_curve": round(e2e_batch_ms, 3) if e2e_batch_ms is not None else None,
        "e2e_single_curve_median_ms": round(e2e_single_ms, 2) if e2e_single_ms is not None else None,
        "e2e_speedup_vs_single_lfa_step": e2e_speedup,
        "lfa467_single_temp_step_min": 35.0,
        "speedup_vs_single_lfa_step": int(round((35.0 * 60.0 * 1000.0) / max(canonical_single, 0.01))),
        "latency_note": "canonical_* values match Table S17 (core predictor); e2e_* values time full feature construction + model + conformal UQ; wall times are host-load-dependent",
    }
    (OUT / "exp5b_compute_cost_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return audit


def main():
    t0 = time.time()
    ckpt = joblib.load(ROOT / "models/v25_locked.joblib")
    mdl: PhysBasisOpV25Final = ckpt["model"]
    wk, wa4 = ckpt["wk"], ckpt["wa4"]
    ood_model, ood_s0, cp_gamma, cp_q90 = ckpt["ood_model"], ckpt["ood_s0"], ckpt["cp_gamma"], ckpt["cp_q90"]

    audit_can = json.loads((ROOT / "data/benchmarks/canonical_audit.json").read_text(encoding="utf-8"))
    ov_uids = set(audit_can["manifest"]["ext_overlap_uids"])
    df_oot = pd.read_parquet(FROZEN["oot_strict"])
    df_ext = pd.read_parquet(FROZEN["external"])
    df_ext_clean = df_ext[~df_ext["record_uid"].astype(str).isin(ov_uids)].copy()

    tr = thermal(public_tasks(pd.read_parquet(FROZEN["train"]))[0])
    oot_clean = thermal(public_tasks(df_oot, min_query=323.15, min_anchor=250.0)[0])
    ext_clean = thermal(public_tasks(df_ext_clean)[0])
    loc = thermal(local_reference()[0])

    oot_df = pd.read_parquet(ROOT / "data/probes_v25/v25_points_oot_strict_clean.parquet")
    ext_df = pd.read_parquet(ROOT / "data/probes_v25/v25_points_external_clean.parquet")
    cohorts = {"unseen": oot_clean, "external": ext_clean, "local": loc}

    print("Running Exp 4A: Anchor noise propagation...")
    df_noise, df_span = exp4a_anchor_noise(mdl, wk, wa4, ood_model, ood_s0, cp_gamma, cp_q90, cohorts)
    print("\n=== EXP 4A: NEAR-AMBIENT ANCHOR NOISE PROPAGATION ===")
    print(df_noise.to_string(index=False))
    print("\n=== EXP 4A (STRATIFIED BY dT01 AT 3% ANCHOR NOISE) ===")
    print(df_span.to_string(index=False))

    print("\nRunning Exp 4B: Real Cp(T) corpus audit...")
    df_cp = exp4b_cp_bridge_audit(mdl)
    print("=== EXP 4B: REAL Cp(T) CORPUS AUDIT (DEBYE-SOMMERFELD BRIDGE) ===")
    print(df_cp.to_string(index=False))

    print("\nRunning Exp 5A: 4D Domain of Applicability...")
    df_doa = exp5a_doa_4d(tr, oot_clean, ext_clean, oot_df, ext_df)
    print("=== EXP 5A: 4D CONTINUOUS DOMAIN OF APPLICABILITY ===")
    print(df_doa.to_string(index=False))

    print("\nRunning Exp 5B: Compute & Latency Audit...")
    audit = exp5b_compute_audit(mdl, wk, wa4, ood_model, ood_s0, cp_gamma, cp_q90, oot_clean, df_oot=df_oot)
    print("=== EXP 5B: COMPUTE & COST AUDIT ===")
    print(json.dumps(audit, indent=2))
    print(f"\nEXP 4 & 5 DONE in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
