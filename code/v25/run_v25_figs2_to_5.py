"""Run full PhysBasisOp-V25 experimental suite for Figs. 2g-i, 3a-g, 4a-i, 5a/i & Table S16.

All computations use strictly the locked PhysBasisOp-V25 model (zero-leakage,
exact-anchored, strict thermal-only) on overlap-cleaned cohorts.
Outputs:
  - scratch/v25/v25_points_<cohort>.parquet  (cached V25 predictions for downstream scripts)
  - scratch/v25/v25_figs2_to_5_results.json  (complete structured metrics)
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
from scipy.interpolate import PchipInterpolator
from scipy.stats import norm, spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
SCRATCH_V25 = ROOT / "data/probes_v25"
OUT_DIR = ROOT / "outputs/v25"
OUT_DIR.mkdir(parents=True, exist_ok=True)
sys.path[:0] = [str(ROOT / "code"), str(ROOT / "code/v25"), str(SCRATCH_V25)]

from train_v25_final import (
    BASIS_V25_NAMES,
    NEW_10_DBS,
    SEEN_6_LIBS,
    BaggedBoundedBasisNetV25,
    PhysBasisOpV25Final,
    _BoundedBasisMLP,
)
from v25_canonical_audit import canon_doi, unified_fingerprint
from v25_finalize_and_benchmark import explain_v25_gated, frac_slots
from pulse_therm.learning.curve_training import public_tasks
from pulse_therm.learning.evaluate_curve_study import local_reference, pad, score
from pulse_therm.learning.evaluate_transport_v23 import thermal, y_ref
from pulse_therm.learning.phys_ai_v20 import extract_causal_anchor_stats
from pulse_therm.learning.transport_v23_data import FROZEN

torch.set_num_threads(8)
LOCKED_PATH = ROOT / "models/v25_locked.joblib"


def gp_rbf_predict(x_obs: np.ndarray, y_obs: np.ndarray, x_q: np.ndarray, ls: float = 0.55, noise: float = 0.025) -> np.ndarray:
    x_obs = np.asarray(x_obs, dtype="float64")
    y_obs = np.asarray(y_obs, dtype="float64")
    x_q = np.asarray(x_q, dtype="float64")
    K = np.exp(-0.5 * ((x_obs[:, None] - x_obs[None, :]) / ls) ** 2) + (noise ** 2) * np.eye(len(x_obs))
    Ks = np.exp(-0.5 * ((x_q[:, None] - x_obs[None, :]) / ls) ** 2)
    alpha = np.linalg.solve(K, y_obs)
    return Ks @ alpha


def update_curve_residuals(T1: float, t_q: np.ndarray, base_q: np.ndarray, y_q: np.ndarray, probe_slots: list[int], mode: str = "mix", noise_vec: np.ndarray | None = None) -> np.ndarray:
    """Non-retraining update anchored at r(T1) = 0 (exact anchor)."""
    if len(probe_slots) == 0:
        return base_q.copy()
    lnT1 = np.log(max(T1, 1.0))
    lnT_q = np.log(np.maximum(t_q, 1.0))
    x_q = lnT_q - lnT1

    obs_y = y_q[probe_slots].copy()
    if noise_vec is not None:
        obs_y = obs_y + noise_vec[probe_slots]

    if mode == "flat":
        # Constant-value interpolation (nearest/piecewise constant or linear in log-space anchored at y1=base(T1))
        # Match project's flat baseline: piecewise linear/constant from anchor y1 + probes
        # Here we compute pure PCHIP on y itself (model-free PCHIP) and flat (piecewise constant / linear from y1)
        pass

    x_obs = np.concatenate([[0.0], x_q[probe_slots]])
    r_obs = np.concatenate([[0.0], obs_y - base_q[probe_slots]])
    order = np.argsort(x_obs)
    x_obs = x_obs[order]
    r_obs = r_obs[order]
    # deduplicate x_obs
    uniq_x, uniq_idx = np.unique(x_obs, return_index=True)
    x_obs, r_obs = uniq_x, r_obs[uniq_idx]
    if len(x_obs) < 2:
        return base_q.copy()

    if len(x_obs) == 2:
        # Linear slope from (0, 0) to (x1, r1), clamped flat or damped beyond x1
        slope = r_obs[1] / max(x_obs[1], 1e-6)
        r_pchip = np.where(x_q <= x_obs[1], slope * x_q, r_obs[1] + 0.5 * slope * (x_q - x_obs[1]))
    else:
        pchip = PchipInterpolator(x_obs, r_obs, extrapolate=True)
        r_pchip = pchip(x_q)

    if mode == "pchip":
        return base_q + r_pchip
    elif mode == "mix":
        r_gp = gp_rbf_predict(x_obs, r_obs, x_q)
        return base_q + 0.5 * (r_pchip + r_gp)
    else:
        raise ValueError(mode)


def pure_pchip_or_flat(T0: float, y0: float, T1: float, y1: float, t_q: np.ndarray, y_q: np.ndarray, probe_slots: list[int], kind: str = "pure_pchip", noise_vec: np.ndarray | None = None) -> np.ndarray:
    if len(probe_slots) == 0:
        return np.full_like(y_q, y1)
    obs_y = y_q[probe_slots].copy()
    if noise_vec is not None:
        obs_y = obs_y + noise_vec[probe_slots]
    lnT_q = np.log(np.maximum(t_q, 1.0))
    if kind == "flat":
        # Anchor-constant prior updated by same residual interpolator (PCHIP on y - y1)
        x_obs = np.concatenate([[np.log(max(T1, 1.0))], lnT_q[probe_slots]])
        v_obs = np.concatenate([[y1], obs_y])
    else:
        # Pure PCHIP using (T0, y0), (T1, y1) + probes
        x_obs = np.concatenate([[np.log(max(T0, 1.0)), np.log(max(T1, 1.0))], lnT_q[probe_slots]])
        v_obs = np.concatenate([[y0, y1], obs_y])
    order = np.argsort(x_obs)
    x_obs, v_obs = x_obs[order], v_obs[order]
    ux, ui = np.unique(x_obs, return_index=True)
    x_obs, v_obs = ux, v_obs[ui]
    if len(x_obs) < 2:
        return np.full_like(y_q, y1)
    if kind == "flat" and len(x_obs) == 2:
        # Flat baseline: linear between T1 and Tp, constant beyond Tp
        slope = (v_obs[1] - v_obs[0]) / max(x_obs[1] - x_obs[0], 1e-6)
        return np.where(lnT_q <= x_obs[1], v_obs[0] + slope * (lnT_q - x_obs[0]), v_obs[1])
    return PchipInterpolator(x_obs, v_obs, extrapolate=True)(lnT_q)


def classify_curve_shape(T_full: np.ndarray, y_full: np.ndarray) -> str:
    """Noise-tolerant shape classification matching corpus protocol (log step 0.02, rise 0.05)."""
    order = np.argsort(T_full)
    y = y_full[order]
    if len(y) < 3:
        return "monotonic_decrease" if y[-1] <= y[0] else "monotonic_increase"
    dy_steps = np.diff(y)
    # Check monotonic decrease / increase with 0.02 tolerance
    if np.all(dy_steps <= 0.02):
        return "monotonic_decrease"
    if np.all(dy_steps >= -0.02):
        return "monotonic_increase"
    imin = int(np.argmin(y))
    imax = int(np.argmax(y))
    # V-shaped upturn: drops then rises >= 0.05 after min
    if 0 < imin < len(y) - 1 and (y[-1] - y[imin]) >= 0.05 and (y[0] - y[imin]) >= 0.02:
        return "v_upturn"
    # Non-monotonic peak: rises then drops >= 0.05 after max
    if 0 < imax < len(y) - 1 and (y[imax] - y[0]) >= 0.02 and (y[imax] - y[-1]) >= 0.05:
        return "non_monotonic_peak"
    return "multi_extremum"


def load_clean_cohorts():
    """Load all 6 cohorts with canonical zero-overlap filtering on external."""
    tr_raw = pd.read_parquet(FROZEN["train"]).reset_index(drop=True)
    va_raw = pd.read_parquet(FROZEN["val"]).reset_index(drop=True)
    oot_raw = pd.read_parquet(FROZEN["oot_strict"]).reset_index(drop=True)
    ext_raw = pd.read_parquet(FROZEN["external"]).reset_index(drop=True)
    ano_raw = pd.read_parquet(FROZEN["anomaly_holdout"]).reset_index(drop=True)

    # Canonical DOI & fingerprint sets from train+val
    tv_dois = set(tr_raw["doi"].map(canon_doi)) | set(va_raw["doi"].map(canon_doi))
    tv_dois.discard("")
    tv_fps = set(tr_raw.apply(unified_fingerprint, axis=1)) | set(va_raw.apply(unified_fingerprint, axis=1))

    ext_dois = ext_raw["doi"].map(canon_doi)
    ext_fps = ext_raw.apply(unified_fingerprint, axis=1)
    keep_ext = ~(ext_dois.isin(tv_dois) | ext_fps.isin(tv_fps))
    ext_clean = ext_raw.loc[keep_ext].reset_index(drop=True)
    print(f"External clean: {len(ext_clean)} / {len(ext_raw)} curves (removed {(~keep_ext).sum()})", flush=True)

    return {
        "train": tr_raw,
        "val": va_raw,
        "oot_strict_clean": oot_raw,
        "external_clean": ext_clean,
        "anomaly_holdout": ano_raw,
        "local_all": None,
    }


def export_all_v25_points(ck, cohorts):
    mdl = ck["model"]
    wk, wa4 = ck["wk"], ck["wa4"]
    ood_model, ood_s0, cp_gamma, cp_q90 = ck["ood_model"], ck["ood_s0"], ck["cp_gamma"], ck["cp_q90"]

    exported = {}
    for name, raw in cohorts.items():
        out_p = SCRATCH_V25 / f"v25_points_{name}.parquet"
        if out_p.exists():
            exported[name] = pd.read_parquet(out_p)
            print(f"Loaded cached {name:18s}: {exported[name]['curve'].nunique():5d} curves, {len(exported[name]):6d} pts", flush=True)
            continue
        t0 = time.time()
        if raw is None:
            tasks, c = local_reference()
        else:
            opts = dict(min_query=323.15, min_anchor=250.0) if name == "oot_strict_clean" else {}
            tasks, c = public_tasks(raw, **opts)
        exp = explain_v25_gated(mdl, tasks, wk, wa4, ood_model, ood_s0, cp_gamma, cp_q90)
        st = extract_causal_anchor_stats(thermal(tasks))
        cold_pred = st["y1"] + st["s_cold_clip"] * st["dlnT_1q"]

        valid = c.valid
        ii, jj = np.where(valid)
        idx = c.rows[ii, jj]
        ref = y_ref(c)

        # Curve metadata
        n_c = len(c.family)
        if raw is None:
            dois = np.asarray([str(g) for g in c.group], dtype=object)
            sources = np.asarray(["LFA467"] * n_c, dtype=object)
            formulas = np.asarray([str(x) for x in tasks.get("formula", [""] * len(idx))], dtype=object)
        else:
            # Map curve index to raw row via curve_id or mid
            mids = np.asarray(tasks.get("mids", np.arange(len(idx)))).astype(str)
            dois_arr = np.asarray(tasks.get("groups", [""] * len(idx))).astype(str)
            dois = dois_arr[c.rows[:, 0]]
            if "source" in raw.columns:
                src_map = dict(zip(raw["mid"].astype(str), raw["source"].astype(str))) if "mid" in raw.columns else {}
                c_mids = mids[c.rows[:, 0]]
                sources = np.asarray([src_map.get(m, "Starrydata2") for m in c_mids], dtype=object)
            else:
                sources = np.asarray(["Starrydata2"] * n_c, dtype=object)

        # Classify shape of each curve
        shapes = []
        for ci in range(n_c):
            v = c.valid[ci]
            T_full = np.concatenate([c.support[ci, :2], c.t[ci, v]])
            y_full = np.concatenate([c.measured[ci, :2], c.target[ci, v]])
            shapes.append(classify_curve_shape(T_full, y_full))
        shapes = np.asarray(shapes, dtype=object)

        df = pd.DataFrame({
            "curve": ii,
            "slot": jj,
            "T0": c.support[ii, 0],
            "y0": c.measured[ii, 0],
            "T1": c.support[ii, 1],
            "y1": c.measured[ii, 1],
            "T": c.t[valid],
            "truth": c.target[valid],
            "anchor": ref[valid],
            "pred": exp["logalpha"][idx],
            "dy_pred": exp["dy_pred"][idx],
            "cold_slope": cold_pred[idx],
            "ep_std": exp["epistemic_std"][idx],
            "ood": exp["causal_ood_score"][idx],
            "ci90_hw": exp["ci90_half_width_log"][idx],
            "family": c.family[ii],
            "group": np.asarray([str(g) for g in c.group], dtype=object)[ii],
            "source": sources[ii],
            "shape": shapes[ii],
        })
        if raw is not None and "mids" in tasks:
            df["mid"] = np.asarray(tasks["mids"])[idx].astype(str)
        for k, bname in enumerate(BASIS_V25_NAMES):
            df[f"c_{bname}"] = exp["basis_coefs"][idx, k]
            df[f"b_{bname}"] = exp["basis_values"][idx, k]

        out_p = SCRATCH_V25 / f"v25_points_{name}.parquet"
        df.to_parquet(out_p, index=False)
        s0 = score(df["truth"].to_numpy(), df["anchor"].to_numpy(), df["pred"].to_numpy())
        print(f"Exported {name:18s}: {df['curve'].nunique():5d} curves, {len(df):6d} pts, R2_0={s0['R2_delta']:+.4f} ({time.time()-t0:.1f}s)", flush=True)
        exported[name] = df
    return exported


def run_svd_fig2(exported):
    """Fig 2g-i: SVD on V25 10 basis coefficients across held-out test curves."""
    dfs = []
    for name in ["oot_strict_clean", "external_clean", "local_all"]:
        d = exported[name].copy()
        d["cohort"] = name
        dfs.append(d)
    all_df = pd.concat(dfs, ignore_index=True)
    coef_cols = [f"c_{b}" for b in BASIS_V25_NAMES]
    curve_coefs = all_df.groupby(["cohort", "curve"])[coef_cols].mean().reset_index()
    X = curve_coefs[coef_cols].to_numpy(dtype="float64")
    # Standardized SVD
    Xs = StandardScaler().fit_transform(X)
    _, s_std, vt_std = np.linalg.svd(Xs, full_matrices=False)
    evr_std = (s_std ** 2) / np.sum(s_std ** 2)
    # Centered unstandardized SVD
    Xc = X - X.mean(axis=0, keepdims=True)
    _, s_cen, _ = np.linalg.svd(Xc, full_matrices=False)
    evr_cen = (s_cen ** 2) / np.sum(s_cen ** 2)
    # Excluding sparse cryo_peak & debye_cp
    active8 = [c for c in coef_cols if c not in ("c_cryo_peak", "c_debye_cp")]
    X8 = StandardScaler().fit_transform(curve_coefs[active8].to_numpy(dtype="float64"))
    _, s8, _ = np.linalg.svd(X8, full_matrices=False)
    evr_8 = (s8 ** 2) / np.sum(s8 ** 2)

    return {
        "n_test_curves": int(len(curve_coefs)),
        "basis_names": BASIS_V25_NAMES,
        "std_evr": evr_std.tolist(),
        "std_cum4": float(np.sum(evr_std[:4])),
        "std_cum6": float(np.sum(evr_std[:6])),
        "cen_cum4": float(np.sum(evr_cen[:4])),
        "cen_cum6": float(np.sum(evr_cen[:6])),
        "active8_cum4": float(np.sum(evr_8[:4])),
        "active8_cum6": float(np.sum(evr_8[:6])),
        "top4_dominant_basis": [BASIS_V25_NAMES[int(np.argmax(np.abs(vt_std[i])))] for i in range(4)],
    }


def eval_probes_on_df(df: pd.DataFrame, fracs: list[float], mode: str = "mix", noise_std: float = 0.0, seed: int = 42, strict_min_pts: int = 1):
    """Evaluate V25+mode, Flat, and Pure PCHIP on identical non-probe query points."""
    rng = np.random.default_rng(seed)
    yt_all, ya_all, pv_all, pf_all, pp_all, shape_all = [], [], [], [], [], []
    n_curves_scored = 0
    for cid, g in df.groupby("curve", sort=False):
        g = g.sort_values("T")
        n = len(g)
        if n <= len(fracs) or n < strict_min_pts:
            continue
        t_q = g["T"].to_numpy()
        y_q = g["truth"].to_numpy()
        a_q = g["anchor"].to_numpy()
        b_q = g["pred"].to_numpy()
        T0, y0, T1, y1 = float(g["T0"].iloc[0]), float(g["y0"].iloc[0]), float(g["T1"].iloc[0]), float(g["y1"].iloc[0])
        sh = str(g["shape"].iloc[0])

        probes = sorted(frac_slots(np.arange(n), fracs))
        if len(probes) < len(fracs):
            continue
        mask = np.ones(n, dtype=bool)
        mask[probes] = False
        if not np.any(mask):
            continue
        n_curves_scored += 1
        noise_vec = rng.normal(0.0, noise_std, size=n) if noise_std > 0 else None

        pv = update_curve_residuals(T1, t_q, b_q, y_q, probes, mode=mode, noise_vec=noise_vec)
        pf = pure_pchip_or_flat(T0, y0, T1, y1, t_q, y_q, probes, kind="flat", noise_vec=noise_vec)
        pp = pure_pchip_or_flat(T0, y0, T1, y1, t_q, y_q, probes, kind="pure_pchip", noise_vec=noise_vec)

        yt_all.append(y_q[mask])
        ya_all.append(a_q[mask])
        pv_all.append(pv[mask])
        pf_all.append(pf[mask])
        pp_all.append(pp[mask])
        shape_all.extend([sh] * int(mask.sum()))

    groups = np.concatenate([np.full(len(arr), i) for i, arr in enumerate(yt_all)])
    yt = np.concatenate(yt_all)
    ya = np.concatenate(ya_all)
    pv = np.concatenate(pv_all)
    pf = np.concatenate(pf_all)
    pp = np.concatenate(pp_all)
    sh_arr = np.asarray(shape_all, dtype=object)

    res = {
        "n_curves": int(n_curves_scored),
        "n_points": int(len(yt)),
        "coverage": float(len(yt) / len(df)),
        "v25": score(yt, ya, pv),
        "flat": score(yt, ya, pf),
        "pure_pchip": score(yt, ya, pp),
        "by_shape": {},
    }
    from v25_finalize_and_benchmark import doi_cluster_bootstrap_r2
    for label, estimate in [("v25", pv), ("pure_pchip", pp)]:
        _, lo, hi = doi_cluster_bootstrap_r2(yt, ya, estimate, groups)
        res[label].update(ci_lo=lo, ci_hi=hi)
    for sh in ["monotonic_decrease", "v_upturn", "monotonic_increase", "non_monotonic_peak"]:
        m = sh_arr == sh
        if m.sum() >= 15:
            res["by_shape"][sh] = {
                "n_points": int(m.sum()),
                "v25_R2": float(score(yt[m], ya[m], pv[m])["R2_delta"]),
                "flat_R2": float(score(yt[m], ya[m], pf[m])["R2_delta"]),
                "pchip_R2": float(score(yt[m], ya[m], pp[m])["R2_delta"]),
                "gain_vs_flat": float(score(yt[m], ya[m], pv[m])["R2_delta"] - score(yt[m], ya[m], pf[m])["R2_delta"]),
                "gain_vs_pchip": float(score(yt[m], ya[m], pv[m])["R2_delta"] - score(yt[m], ya[m], pp[m])["R2_delta"]),
            }
    return res


def run_fig3_and_fig4_probes(exported):
    # Fig 3a-f: all 6 datasets at k=2 (50%/80%)
    fig3_six = {}
    for name in ["train", "val", "oot_strict_clean", "external_clean", "anomaly_holdout", "local_all"]:
        fig3_six[name] = eval_probes_on_df(exported[name], [0.50, 0.80], mode="mix")

    # Fig 3g: budget scaling k = 0..5 on oot, external, local
    frac_map = {
        0: [],
        1: [0.80],
        2: [0.50, 0.80],
        3: [0.33, 0.67, 0.90],
        4: [0.25, 0.50, 0.75, 0.92],
        5: [0.20, 0.40, 0.60, 0.80, 0.95],
    }
    fig3g_budget = {}
    for name in ["oot_strict_clean", "external_clean", "local_all"]:
        fig3g_budget[name] = {}
        for k, frs in frac_map.items():
            if k == 0:
                d = exported[name]
                s_v25 = score(d["truth"].to_numpy(), d["anchor"].to_numpy(), d["pred"].to_numpy())
                s_flat = score(d["truth"].to_numpy(), d["anchor"].to_numpy(), d["anchor"].to_numpy())
                fig3g_budget[name]["0"] = {"n_points": int(len(d)), "v25_R2": float(s_v25["R2_delta"]), "flat_R2": float(s_flat["R2_delta"]), "pchip_R2": float(s_flat["R2_delta"])}
            else:
                r = eval_probes_on_df(exported[name], frs, mode="mix")
                fig3g_budget[name][str(k)] = {
                    "n_points": r["n_points"],
                    "v25_R2": float(r["v25"]["R2_delta"]),
                    "flat_R2": float(r["flat"]["R2_delta"]),
                    "pchip_R2": float(r["pure_pchip"]["R2_delta"]),
                    "v25_MedAPE": float(r["v25"]["MedAPE_pct"]),
                }

    # Fig 4a: morphology-stratified k=1 @ 0.80
    fig4a_morph = {}
    for name in ["oot_strict_clean", "external_clean", "local_all"]:
        r1 = eval_probes_on_df(exported[name], [0.80], mode="mix")
        fig4a_morph[name] = r1["by_shape"]

    # Fig 4b: single-point placement sweep 5%..95% on oot_strict_clean
    sweep_fracs = [0.05, 0.15, 0.25, 0.35, 0.50, 0.65, 0.75, 0.85, 0.95]
    fig4b_sweep = {}
    v25_vals, flat_vals, pchip_vals = [], [], []
    for f in sweep_fracs:
        r = eval_probes_on_df(exported["oot_strict_clean"], [f], mode="mix")
        fig4b_sweep[f"{f:.2f}"] = {
            "v25_R2": float(r["v25"]["R2_delta"]),
            "flat_R2": float(r["flat"]["R2_delta"]),
            "pchip_R2": float(r["pure_pchip"]["R2_delta"]),
        }
        v25_vals.append(r["v25"]["R2_delta"])
        flat_vals.append(r["flat"]["R2_delta"])
        pchip_vals.append(r["pure_pchip"]["R2_delta"])
    v25_span = float(max(v25_vals) - min(v25_vals))
    flat_span = float(max(flat_vals) - min(flat_vals))
    pchip_span = float(max(pchip_vals) - min(pchip_vals))
    fig4b_summary = {
        "v25_range": v25_span,
        "flat_range": flat_span,
        "pchip_range": pchip_span,
        "sensitivity_reduction_vs_flat_pct": float(100.0 * (1.0 - v25_span / max(flat_span, 1e-9))),
        "sensitivity_reduction_vs_pchip_pct": float(100.0 * (1.0 - v25_span / max(pchip_span, 1e-9))),
        "lead_at_05_vs_flat": float(v25_vals[0] - flat_vals[0]),
        "lead_at_05_vs_pchip": float(v25_vals[0] - pchip_vals[0]),
        "sweep": fig4b_sweep,
    }

    # Fig 4c: Noise robustness (3% and 5% Gaussian noise in log-space) at k=1@0.80 and k=2@0.50,0.80
    fig4c_noise = {}
    for noise_pct in [3, 5]:
        ns = noise_pct / 100.0
        fig4c_noise[f"{noise_pct}pct"] = {}
        for name in ["oot_strict_clean", "external_clean", "local_all"]:
            # average over 5 seeds
            v1, f1, p1, v2, f2, p2 = [], [], [], [], [], []
            for sd in range(5):
                r1 = eval_probes_on_df(exported[name], [0.80], mode="mix", noise_std=ns, seed=100 + sd)
                r2 = eval_probes_on_df(exported[name], [0.50, 0.80], mode="mix", noise_std=ns, seed=200 + sd)
                v1.append(r1["v25"]["R2_delta"]); f1.append(r1["flat"]["R2_delta"]); p1.append(r1["pure_pchip"]["R2_delta"])
                v2.append(r2["v25"]["R2_delta"]); f2.append(r2["flat"]["R2_delta"]); p2.append(r2["pure_pchip"]["R2_delta"])
            fig4c_noise[f"{noise_pct}pct"][name] = {
                "k1_v25": float(np.mean(v1)), "k1_flat": float(np.mean(f1)), "k1_pchip": float(np.mean(p1)),
                "k2_v25": float(np.mean(v2)), "k2_flat": float(np.mean(f2)), "k2_pchip": float(np.mean(p2)),
            }

    return fig3_six, fig3g_budget, fig4a_morph, fig4b_summary, fig4c_noise


def run_fig4de_upturn(exported):
    """Fig 4d-e: 5-fold DOI-grouped CV upturn prediction using V25 zero-shot features vs Goldsmid-Sharp."""
    bg = pd.read_csv(ROOT / "assets/figure_data/bipolar_gap_curves.csv")
    # Match V25 zero-shot curve features from oot_strict_clean and external_clean by (doi, T1, Tmax)
    # Build per-curve V25 upturn features on oot + external
    rows = []
    for name in ["oot_strict_clean", "external_clean"]:
        d = exported[name]
        for cid, g in d.groupby("curve", sort=False):
            g = g.sort_values("T")
            dy_p = g["dy_pred"].to_numpy()
            # Predicted upturn indicators from V25 zero-shot curve:
            # 1. late rise = dy_p[-1] - min(dy_p)
            # 2. late slope = (dy_p[-1] - dy_p[max(0, len(dy_p)-2)])
            # 3. bipolar basis coefs c_bipolar_020, c_bipolar_040, c_quad_curv
            late_rise = float(dy_p[-1] - np.min(dy_p)) if len(dy_p) >= 2 else 0.0
            end_dy = float(dy_p[-1])
            min_dy = float(np.min(dy_p))
            cold_s = float((g["y1"].iloc[0] - g["y0"].iloc[0]) / max(np.log(g["T1"].iloc[0] / g["T0"].iloc[0]), 0.03))
            rows.append({
                "doi": canon_doi(g["group"].iloc[0]),
                "T1": float(g["T1"].iloc[0]),
                "Tmax": float(g["T"].max()),
                "k_T1": float(np.exp(g["y1"].iloc[0])),
                "v25_late_rise": late_rise,
                "v25_end_dy": end_dy,
                "v25_min_dy": min_dy,
                "v25_cold_s": cold_s,
                "c_bip20": float(g["c_bipolar_020"].mean()),
                "c_bip40": float(g["c_bipolar_040"].mean()),
                "c_quad": float(g["c_quad_curv"].mean()),
                "c_umk": float(g["c_umklapp_log"].mean()),
                "v25_upt_obs": int(g["shape"].iloc[0] == "v_upturn"),
            })
    v25_c = pd.DataFrame(rows)
    # Match to bipolar_gap_curves.csv on canonical DOI + nearest (T1, Tmax)
    bg["doi_c"] = bg["doi"].map(canon_doi)
    v25_by_doi = {k: grp for k, grp in v25_c.groupby("doi")}
    matched_feats = []
    matched_idx = []
    for i, r in bg.iterrows():
        grp = v25_by_doi.get(r["doi_c"])
        if grp is None or len(grp) == 0:
            continue
        dist = np.abs(grp["T1"] - r["T1"]) / 50.0 + np.abs(grp["Tmax"] - r["Tmax"]) / 100.0 + np.abs(np.log(np.maximum(grp["k_T1"], 1e-6)) - np.log(max(r["k_T1"], 1e-6)))
        best = int(dist.idxmin())
        if float(dist.loc[best]) < 0.8:
            matched_idx.append(i)
            matched_feats.append(grp.loc[best])
    m_bg = bg.loc[matched_idx].reset_index(drop=True)
    m_v25 = pd.DataFrame(matched_feats).reset_index(drop=True)

    # Evaluate on curves with valid Eg_GS (same paired subset as Fig 4d)
    valid_eg = m_bg["Eg_GS"].notna() & np.isfinite(m_bg["Eg_GS"])
    sub_bg = m_bg.loc[valid_eg].reset_index(drop=True)
    sub_v25 = m_v25.loc[valid_eg].reset_index(drop=True)
    y = sub_bg["upturn"].to_numpy(dtype=int)
    groups = sub_bg["doi_c"].to_numpy()

    X_v25 = sub_v25[["v25_late_rise", "v25_end_dy", "v25_min_dy", "v25_cold_s", "c_bip20", "c_bip40", "c_quad", "c_umk"]].to_numpy()
    X_v25 = np.column_stack([X_v25, np.log(np.maximum(sub_bg["k_T1"].to_numpy(), 1e-6)), sub_bg["Tmax"].to_numpy() / 1000.0])
    X_eg = sub_bg[["Eg_GS"]].to_numpy()
    X_comb = np.column_stack([X_v25, X_eg])

    gkf = GroupKFold(n_splits=5)
    p_v25 = np.zeros(len(y))
    p_comb = np.zeros(len(y))
    for tr_i, te_i in gkf.split(X_v25, y, groups):
        sc1 = StandardScaler().fit(X_v25[tr_i])
        clf1 = LogisticRegression(C=0.5, max_iter=500).fit(sc1.transform(X_v25[tr_i]), y[tr_i])
        p_v25[te_i] = clf1.predict_proba(sc1.transform(X_v25[te_i]))[:, 1]

        sc2 = StandardScaler().fit(X_comb[tr_i])
        clf2 = LogisticRegression(C=0.5, max_iter=500).fit(sc2.transform(X_comb[tr_i]), y[tr_i])
        p_comb[te_i] = clf2.predict_proba(sc2.transform(X_comb[te_i]))[:, 1]

    auc_k = float(roc_auc_score(y, -np.log(np.maximum(sub_bg["k_T1"].to_numpy(), 1e-6))))
    auc_eg = float(roc_auc_score(y, -sub_bg["Eg_GS"].to_numpy()))
    auc_v25 = float(roc_auc_score(y, p_v25))
    auc_comb = float(roc_auc_score(y, p_comb))

    # Paired DOI-clustered bootstrap p-value: V25 vs Goldsmid-Sharp
    uniq_g = np.unique(groups)
    rng = np.random.default_rng(42)
    diffs = []
    for _ in range(1000):
        samp = rng.choice(uniq_g, size=len(uniq_g), replace=True)
        # fast mask via group index
        idx_b = np.concatenate([np.where(groups == g)[0] for g in samp])
        if len(np.unique(y[idx_b])) < 2:
            continue
        diffs.append(roc_auc_score(y[idx_b], p_v25[idx_b]) - roc_auc_score(y[idx_b], -sub_bg["Eg_GS"].to_numpy()[idx_b]))
    diffs = np.asarray(diffs)
    z_stat = float(np.mean(diffs) / max(np.std(diffs), 1e-9))
    p_val = float(2.0 * (1.0 - norm.cdf(abs(z_stat))))

    # Top-400 enrichment on ALL matched curves (using 5-fold DOI CV over full m_bg)
    y_all = m_bg["upturn"].to_numpy(dtype=int)
    g_all = m_bg["doi_c"].to_numpy()
    X_all = m_v25[["v25_late_rise", "v25_end_dy", "v25_min_dy", "v25_cold_s", "c_bip20", "c_bip40", "c_quad", "c_umk"]].to_numpy()
    X_all = np.column_stack([X_all, np.log(np.maximum(m_bg["k_T1"].to_numpy(), 1e-6)), m_bg["Tmax"].to_numpy() / 1000.0])
    p_all = np.zeros(len(y_all))
    for tr_i, te_i in gkf.split(X_all, y_all, g_all):
        sc = StandardScaler().fit(X_all[tr_i])
        clf = LogisticRegression(C=0.5, max_iter=500).fit(sc.transform(X_all[tr_i]), y_all[tr_i])
        p_all[te_i] = clf.predict_proba(sc.transform(X_all[te_i]))[:, 1]
    order_top = np.argsort(-p_all)
    top400_rate = float(np.mean(y_all[order_top[:400]]))
    base_rate = float(np.mean(y_all))

    return {
        "n_matched_all": int(len(m_bg)),
        "n_paired_eg": int(len(sub_bg)),
        "n_dois_paired": int(len(uniq_g)),
        "auc_kT1": auc_k,
        "auc_goldsmid_sharp": auc_eg,
        "auc_v25": auc_v25,
        "auc_v25_plus_eg": auc_comb,
        "v25_vs_eg_z": z_stat,
        "v25_vs_eg_p": p_val,
        "top400_upturn_rate": top400_rate,
        "baseline_upturn_rate": base_rate,
        "top400_enrichment": float(top400_rate / max(base_rate, 1e-9)),
    }


def run_fig4f_to_i_and_s16(ck, exported):
    """Fig 4f-i & Table S16: multi-level ECE, NLPD, conditional 90% coverage, selective prediction."""
    ood_s0, cp_gamma = float(ck["ood_s0"]), float(ck["cp_gamma"])
    # Calibrate split-conformal quantiles on val for levels [0.50, 0.60, 0.70, 0.80, 0.90, 0.95]
    d_val = exported["val"]
    val_err = np.abs(d_val["truth"].to_numpy() - d_val["pred"].to_numpy())
    val_denom = np.maximum(d_val["ep_std"].to_numpy() + 0.025, 0.030) * (1.0 + cp_gamma * np.maximum(d_val["ood"].to_numpy() - ood_s0, 0.0))
    val_scores = val_err / val_denom

    levels = [0.50, 0.60, 0.70, 0.80, 0.90, 0.95]
    q_levels = {lv: float(np.quantile(val_scores, lv)) for lv in levels}

    res = {"q_levels": q_levels, "cohorts": {}, "conditional_90": {}, "selective": {}}
    for name in ["oot_strict_clean", "external_clean", "local_all"]:
        d = exported[name]
        err = np.abs(d["truth"].to_numpy() - d["pred"].to_numpy())
        ep = d["ep_std"].to_numpy()
        ood = d["ood"].to_numpy()
        denom = np.maximum(ep + 0.025, 0.030) * (1.0 + cp_gamma * np.maximum(ood - ood_s0, 0.0))
        hw90 = d["ci90_hw"].to_numpy()

        rho_ep = float(spearmanr(ep, err).statistic)
        rho_hw = float(spearmanr(hw90, err).statistic)

        # Raw Gaussian vs Conformal multi-level calibration
        raw_covs, conf_covs = {}, {}
        for lv in levels:
            z = float(norm.ppf(0.5 + 0.5 * lv))
            raw_covs[f"{int(lv*100)}"] = float(np.mean(err <= z * np.maximum(ep, 1e-4)))
            conf_covs[f"{int(lv*100)}"] = float(np.mean(err <= q_levels[lv] * denom))
        ece_raw = float(np.mean([abs(raw_covs[f"{int(lv*100)}"] - lv) for lv in levels]))
        ece_conf = float(np.mean([abs(conf_covs[f"{int(lv*100)}"] - lv) for lv in levels]))

        # Gaussian NLPD: raw sigma = max(ep, 0.01) vs calibrated sigma = hw90 / 1.64485
        sig_raw = np.maximum(ep, 0.01)
        sig_cal = np.maximum(hw90 / 1.6448536, 0.01)
        nlpd_raw = float(np.mean(0.5 * np.log(2 * np.pi * sig_raw ** 2) + 0.5 * (err / sig_raw) ** 2))
        nlpd_cal = float(np.mean(0.5 * np.log(2 * np.pi * sig_cal ** 2) + 0.5 * (err / sig_cal) ** 2))

        res["cohorts"][name] = {
            "spearman_ep_err": rho_ep,
            "spearman_hw_err": rho_hw,
            "cov90": float(np.mean(err <= hw90)),
            "raw_covs": raw_covs,
            "conf_covs": conf_covs,
            "ece_raw": ece_raw,
            "ece_conf": ece_conf,
            "ece_reduction_x": float(ece_raw / max(ece_conf, 1e-9)),
            "nlpd_raw": nlpd_raw,
            "nlpd_cal": nlpd_cal,
        }

        # Selective prediction at retention [1.0, 0.9, 0.8, 0.7, 0.6, 0.5]
        sel = {}
        yt, ya, pr = d["truth"].to_numpy(), d["anchor"].to_numpy(), d["pred"].to_numpy()
        order = np.argsort(hw90)
        for frac in [1.0, 0.9, 0.8, 0.7, 0.6, 0.5]:
            k_keep = max(10, int(round(frac * len(order))))
            idx_k = order[:k_keep]
            sel[f"{int(frac*100)}"] = float(score(yt[idx_k], ya[idx_k], pr[idx_k])["R2_delta"])
        res["selective"][name] = sel

    # Conditional 90% coverage slices (Table S16 Part B)
    d_oot = exported["oot_strict_clean"]
    d_ext = exported["external_clean"]
    d_pub = pd.concat([d_oot, d_ext], ignore_index=True)
    err_pub = np.abs(d_pub["truth"].to_numpy() - d_pub["pred"].to_numpy())
    hw_pub = d_pub["ci90_hw"].to_numpy()

    m_upt = d_pub["shape"].to_numpy() == "v_upturn"
    m_hiT = (d_pub["T"].to_numpy() >= 900.0) | ((d_pub["T"].to_numpy() / np.maximum(d_pub["T1"].to_numpy(), 1.0)) >= 2.5)
    err_ext = np.abs(d_ext["truth"].to_numpy() - d_ext["pred"].to_numpy())
    hw_ext = d_ext["ci90_hw"].to_numpy()
    m_ood10 = d_ext["ood"].to_numpy() >= np.quantile(d_ext["ood"].to_numpy(), 0.90)
    m_tet = d_ext["source"].to_numpy() == "Tetrahedrite_2025"
    m_new10 = d_ext["source"].isin(NEW_10_DBS).to_numpy()

    res["conditional_90"] = {
        "v_upturn_pub": {"n": int(m_upt.sum()), "cov90": float(np.mean(err_pub[m_upt] <= hw_pub[m_upt]))},
        "extreme_hiT_pub": {"n": int(m_hiT.sum()), "cov90": float(np.mean(err_pub[m_hiT] <= hw_pub[m_hiT]))},
        "top10_ood_ext": {"n": int(m_ood10.sum()), "cov90": float(np.mean(err_ext[m_ood10] <= hw_ext[m_ood10]))},
        "tetrahedrite_2025": {"n": int(m_tet.sum()), "cov90": float(np.mean(err_ext[m_tet] <= hw_ext[m_tet]))},
        "new_10_dbs": {"n": int(m_new10.sum()), "cov90": float(np.mean(err_ext[m_new10] <= hw_ext[m_new10]))},
    }
    return res


def run_fig5_family_and_sse(exported):
    """Fig 5a (material-family zero-shot R2 vs cold-slope) & Fig 5i (SSE decomposition)."""
    # Fig 5a: pooled oot_strict_clean + external_clean per family
    d_pub = pd.concat([exported["oot_strict_clean"], exported["external_clean"]], ignore_index=True)
    fam_res = {}
    for fam, g in d_pub.groupby("family"):
        if len(g) < 50:
            continue
        yt, ya, pr, cs = g["truth"].to_numpy(), g["anchor"].to_numpy(), g["pred"].to_numpy(), g["cold_slope"].to_numpy()
        fam_res[str(fam)] = {
            "n_curves": int(g["curve"].nunique()),
            "n_points": int(len(g)),
            "v25_R2": float(score(yt, ya, pr)["R2_delta"]),
            "cold_slope_R2": float(score(yt, ya, cs)["R2_delta"]),
            "v25_MedAPE": float(score(yt, ya, pr)["MedAPE_pct"]),
        }

    # Fig 5i: Exact SSE decomposition on oot_strict_clean, external_clean, local_all
    sse_res = {}
    for name in ["oot_strict_clean", "external_clean", "local_all"]:
        d = exported[name].copy()
        d["res"] = d["truth"] - d["pred"]
        total_sse = float(np.sum(d["res"].to_numpy() ** 2))
        grp_mean = d.groupby("group")["res"].transform("mean").to_numpy()
        cur_mean = d.groupby("curve")["res"].transform("mean").to_numpy()
        sse_grp = float(np.sum(grp_mean ** 2))
        sse_cur_within_grp = float(np.sum((cur_mean - grp_mean) ** 2))
        sse_shape = float(np.sum((d["res"].to_numpy() - cur_mean) ** 2))
        sse_offset = sse_grp + sse_cur_within_grp
        sse_res[name] = {
            "total_sse": total_sse,
            "group_offset_pct": float(100.0 * sse_grp / max(total_sse, 1e-12)),
            "curve_offset_pct": float(100.0 * sse_cur_within_grp / max(total_sse, 1e-12)),
            "total_offset_pct": float(100.0 * sse_offset / max(total_sse, 1e-12)),
            "shape_residual_pct": float(100.0 * sse_shape / max(total_sse, 1e-12)),
        }
    return {"families": fam_res, "sse_decomposition": sse_res}


def main():
    t0 = time.time()
    print("Loading locked PhysBasisOp-V25...", flush=True)
    ck = joblib.load(LOCKED_PATH)
    cohorts = load_clean_cohorts()
    exported = export_all_v25_points(ck, cohorts)

    print("Running Fig 2g-i SVD...", flush=True)
    fig2_svd = run_svd_fig2(exported)
    print(f"  SVD 10 bases (N={fig2_svd['n_test_curves']}): cum4={fig2_svd['std_cum4']*100:.1f}%, cum6={fig2_svd['std_cum6']*100:.1f}%, active8_cum4={fig2_svd['active8_cum4']*100:.1f}%, cen_cum4={fig2_svd['cen_cum4']*100:.1f}%", flush=True)

    print("Running Fig 3a-g & Fig 4a-c probe/placement/noise experiments...", flush=True)
    fig3_six, fig3g_budget, fig4a_morph, fig4b_sweep, fig4c_noise = run_fig3_and_fig4_probes(exported)

    print("Running Fig 4d-e upturn prediction (5-fold DOI CV)...", flush=True)
    fig4de = run_fig4de_upturn(exported)
    print(f"  Upturn AUC: V25={fig4de['auc_v25']:.3f} vs GS={fig4de['auc_goldsmid_sharp']:.3f} (p={fig4de['v25_vs_eg_p']:.2e}), comb={fig4de['auc_v25_plus_eg']:.3f}, Top400={fig4de['top400_upturn_rate']*100:.1f}% ({fig4de['top400_enrichment']:.2f}x)", flush=True)

    print("Running Fig 4f-i & Table S16 uncertainty calibration...", flush=True)
    fig4_uq = run_fig4f_to_i_and_s16(ck, exported)

    print("Running Fig 5a/i family map & SSE decomposition...", flush=True)
    fig5_res = run_fig5_family_and_sse(exported)

    out = {
        "fig2_svd": fig2_svd,
        "fig3_six_datasets_2p": fig3_six,
        "fig3g_budget_scaling": fig3g_budget,
        "fig4a_morphology_1p": fig4a_morph,
        "fig4b_placement_sweep": fig4b_sweep,
        "fig4c_noise_robustness": fig4c_noise,
        "fig4de_upturn_roc": fig4de,
        "fig4_uq_s16": fig4_uq,
        "fig5_family_and_sse": fig5_res,
    }
    out_path = OUT_DIR / "v25_figs2_to_5_results.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"ALL DONE in {time.time()-t0:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
