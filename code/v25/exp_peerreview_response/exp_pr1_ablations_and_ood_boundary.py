# -*- coding: utf-8 -*-
"""Peer-Review Response Exp 1 (P0):
1. Classical POD/PCA (k=4) + Ridge and POD/PCA (k=4) + GBDT surrogates (cf. NeuberNet R2)
2. Parameter-matched random MLP control on exact V25 training/test splits (cf. NMI 01283 R1)
3. V25 component ablations: w/o smooth gate (anchor drift audit), w/o non-negativity/bounds,
   Basis-only, V25 internal tree stream, Full V25 (cf. PINO-LBM R1/R2, SFO-CGH R1)
4. Stratified win/loss boundary of (V25 - No-basis GBDT) vs s_OOD, Tq/T1, and cohort/source
   with DOI-clustered bootstrap 95% CIs.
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
import torch.nn as nn
from scipy.interpolate import interp1d
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "code/v25"))

from pulse_therm.learning.curve_training import public_tasks
from pulse_therm.learning.evaluate_curve_study import local_reference
from pulse_therm.learning.evaluate_transport_v23 import thermal
from pulse_therm.learning.phys_ai_v20 import build_inv_features_v20, build_kappa_features_v20, extract_causal_anchor_stats
from pulse_therm.learning.transport_v23_data import FROZEN
from train_v25_final import (
    NEW_10_DBS,
    SEEN_6_LIBS,
    PhysBasisOpV25Final,
    build_curve_features_v25,
    phys_basis_v25,
)
from v25_finalize_and_benchmark import (
    doi_cluster_bootstrap_r2,
    doi_paired_bootstrap_diff,
    explain_v25_gated,
    smooth_gate,
)

OUT = ROOT / "outputs/peerreview_response"
OUT.mkdir(parents=True, exist_ok=True)


def r2_delta(y: np.ndarray, y1: np.ndarray, pred: np.ndarray) -> float:
    dy = y - y1
    return float(1.0 - np.sum((pred - y) ** 2) / max(np.sum((dy - np.mean(dy)) ** 2), 1e-12))


def medape(y: np.ndarray, pred: np.ndarray) -> float:
    return float(np.median(np.abs(np.exp(pred - y) - 1.0)) * 100.0)


def severe50_rate(df_curve: pd.DataFrame) -> float:
    # Per-curve error at Tmax
    idx = df_curve.groupby("curve")["T"].idxmax()
    sub = df_curve.loc[idx]
    err = np.abs(np.exp(sub["pred"] - sub["truth"]) - 1.0)
    return float(np.mean(err > 0.50) * 100.0)


def load_cohorts():
    tr = thermal(public_tasks(pd.read_parquet(FROZEN["train"]))[0])
    va = thermal(public_tasks(pd.read_parquet(FROZEN["val"]))[0])

    # Apply exact canonical overlap mask BEFORE public_tasks (matches v25_finalize_and_benchmark.py)
    can = json.loads((ROOT / "data/benchmarks/canonical_audit.json").read_text(encoding="utf-8"))
    ov_uids = set(can["manifest"]["ext_overlap_uids"])

    df_oot = pd.read_parquet(FROZEN["oot_strict"])
    df_ext = pd.read_parquet(FROZEN["external"])
    df_ext_clean = df_ext[~df_ext["record_uid"].astype(str).isin(ov_uids)].copy()

    oot_clean = thermal(public_tasks(df_oot, min_query=323.15, min_anchor=250.0)[0])
    ext_clean = thermal(public_tasks(df_ext_clean)[0])
    new10 = thermal(public_tasks(df_ext_clean[df_ext_clean["source"].isin(NEW_10_DBS)])[0])
    loc = thermal(local_reference()[0])
    return {"train": tr, "val": va, "unseen": oot_clean, "external": ext_clean, "new10": new10, "local": loc}


def fit_pod_surrogate(tr: dict, cohorts: dict[str, dict], n_modes: int = 4) -> dict[str, dict[str, np.ndarray]]:
    """Classical POD/PCA (k=4) over normalized log-temperature span u in [0,1] + Ridge / HGBDT surrogate."""
    u_grid = np.linspace(0.0, 1.0, 16)
    st_tr = extract_causal_anchor_stats(tr)
    # Build curve matrix on normalized span u = ln(Tq/T1) / ln(Tmax/T1)
    curves_tr = tr["mids"]
    t1_tr = st_tr["t1_k"]
    tq_tr = st_tr["tq_k"]
    dy_tr = tr["target"] - st_tr["y1"]
    X_curve_tr = build_curve_features_v25(tr, st_tr, scale_invariant=True)

    df_tr = pd.DataFrame({"c": curves_tr, "dln": st_tr["dlnT_1q"], "dy": dy_tr, "idx": np.arange(len(dy_tr))})
    mat_rows, feat_rows, max_dln_rows = [], [], []
    for c, g in df_tr.groupby("c", sort=False):
        if len(g) < 3:
            continue
        dln_max = float(g["dln"].max())
        if dln_max < 0.05:
            continue
        u = np.concatenate([[0.0], g["dln"].values / dln_max])
        y = np.concatenate([[0.0], g["dy"].values])
        order = np.argsort(u)
        u, y = u[order], y[order]
        # deduplicate u
        _, uidx = np.unique(u, return_index=True)
        u, y = u[uidx], y[uidx]
        if len(u) < 3:
            continue
        f_interp = interp1d(u, y, kind="linear", fill_value="extrapolate")
        mat_rows.append(f_interp(u_grid))
        first_i = int(g["idx"].iloc[0])
        feat_rows.append(X_curve_tr[first_i])
        max_dln_rows.append(dln_max)

    Y_mat = np.asarray(mat_rows, dtype="float64")
    X_feat = np.asarray(feat_rows, dtype="float64")
    pca = PCA(n_components=n_modes, random_state=42)
    Z_tr = pca.fit_transform(Y_mat)  # (N_curves, k)
    scaler = StandardScaler()
    Xs_tr = np.clip(scaler.fit_transform(X_feat), -4.0, 4.0)

    # 1) POD + Ridge
    ridge = Ridge(alpha=10.0)
    ridge.fit(Xs_tr, Z_tr)

    # 2) POD + HGBDT (one per mode)
    gb_models = []
    for j in range(n_modes):
        gb = HistGradientBoostingRegressor(max_iter=250, max_depth=6, learning_rate=0.05, l2_regularization=5.0, random_state=42 + j)
        gb.fit(Xs_tr, Z_tr[:, j])
        gb_models.append(gb)

    # Reconstruct predictions on all test cohorts
    preds = {"pod_ridge": {}, "pod_gbdt": {}}
    # Estimate typical dln_max per curve from curve's own max query dln (fair upper bound for POD grid)
    for cname, a in cohorts.items():
        if cname in ("train", "val"):
            continue
        st = extract_causal_anchor_stats(a)
        X_c = build_curve_features_v25(a, st, scale_invariant=True)
        Xs = np.clip(scaler.transform(X_c), -4.0, 4.0)
        Z_r = ridge.predict(Xs)
        Z_g = np.column_stack([m.predict(Xs) for m in gb_models])

        Y_r = pca.inverse_transform(Z_r)  # (N_pts, 16)
        Y_g = pca.inverse_transform(Z_g)
        # Ensure exact 0 at u=0
        Y_r = Y_r - Y_r[:, [0]]
        Y_g = Y_g - Y_g[:, [0]]

        # Map each query point onto u_grid using curve max dln
        df_q = pd.DataFrame({"c": a["mids"], "dln": st["dlnT_1q"]})
        dln_max = df_q.groupby("c")["dln"].transform("max").values
        u_q = np.clip(st["dlnT_1q"] / np.maximum(dln_max, 0.05), 0.0, 1.0)
        # Vectorized linear interpolation on uniform u_grid
        pos = u_q * (len(u_grid) - 1)
        lo = np.floor(pos).astype(int)
        hi = np.minimum(lo + 1, len(u_grid) - 1)
        w = pos - lo
        row_idx = np.arange(len(u_q))
        dy_r = (1.0 - w) * Y_r[row_idx, lo] + w * Y_r[row_idx, hi]
        dy_g = (1.0 - w) * Y_g[row_idx, lo] + w * Y_g[row_idx, hi]
        dy_r[np.abs(st["dlnT_1q"]) < 1e-9] = 0.0
        dy_g[np.abs(st["dlnT_1q"]) < 1e-9] = 0.0
        preds["pod_ridge"][cname] = st["y1"] + dy_r
        preds["pod_gbdt"][cname] = st["y1"] + dy_g
    return preds, float(np.sum(pca.explained_variance_ratio_))


class _ParamMatchedMLP(nn.Module):
    """Exact parameter-matched plain MLP control (no physical basis, direct scalar dy output)."""
    def __init__(self, in_dim: int, hidden: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(0.10),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(0.10),
            nn.Linear(hidden, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def fit_param_matched_mlp(tr: dict, va: dict, cohorts: dict[str, dict], target_params: int) -> tuple[dict[str, np.ndarray], int]:
    """Train a 3-bag parameter-matched plain MLP with identical inputs and smooth gate."""
    def make_X(a):
        st = extract_causal_anchor_stats(a)
        xc = build_curve_features_v25(a, st, scale_invariant=True)
        dln = st["dlnT_1q"][:, None]
        tq_log = np.log(np.maximum(st["tq_k"], 10.0) / 300.0)[:, None]
        return np.hstack([xc, dln, tq_log]).astype("float32"), st

    X_tr, st_tr = make_X(tr)
    y_tr = (tr["target"] - st_tr["y1"]).astype("float32")
    in_dim = X_tr.shape[1]

    # Solve hidden width so 3-bag total params ~= target_params
    best_h, best_diff = 128, 10**9
    for h in range(64, 320, 4):
        m = _ParamMatchedMLP(in_dim, h)
        p = 3 * sum(x.numel() for x in m.parameters())
        if abs(p - target_params) < best_diff:
            best_diff, best_h = abs(p - target_params), h
    actual_params = 3 * sum(x.numel() for x in _ParamMatchedMLP(in_dim, best_h).parameters())

    scaler = StandardScaler()
    Xs_tr = np.clip(scaler.fit_transform(X_tr), -4.0, 4.0).astype("float32")

    torch.set_num_threads(4)
    X_t = torch.from_numpy(Xs_tr)
    y_t = torch.from_numpy(y_tr)
    g_t = torch.from_numpy(smooth_gate(st_tr["dlnT_1q"]).astype("float32"))
    n, bs = len(Xs_tr), 2048
    models = []
    for b in range(3):
        torch.manual_seed(42 + b * 17)
        net = _ParamMatchedMLP(in_dim, best_h)
        opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=2e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=18)
        net.train()
        for _ in range(18):
            perm = torch.randperm(n)
            for i0 in range(0, n, bs):
                idx = perm[i0 : i0 + bs]
                pred = g_t[idx] * net(X_t[idx])
                yb = y_t[idx]
                loss = 0.65 * torch.mean((pred - yb) ** 2) + 0.35 * torch.nn.functional.huber_loss(pred, yb, delta=0.25)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
            sched.step()
        net.eval()
        models.append(net)

    preds = {}
    with torch.no_grad():
        for cname, a in cohorts.items():
            if cname in ("train", "val"):
                continue
            X_c, st = make_X(a)
            Xs = np.clip(scaler.transform(X_c), -4.0, 4.0).astype("float32")
            g = smooth_gate(st["dlnT_1q"])
            xt = torch.from_numpy(Xs)
            dy = np.mean([net(xt).numpy() for net in models], axis=0) * g
            dy[np.abs(st["dlnT_1q"]) < 1e-9] = 0.0
            preds[cname] = st["y1"] + dy
    return preds, actual_params


def fit_unconstrained_basis_ablation(tr: dict, cohorts: dict[str, dict], cp_bridge) -> dict[str, np.ndarray]:
    """Ablation: V25 basis net WITHOUT non-negativity & bounding constraints (raw linear coefs on 10 bases)."""
    B_tr, st_tr = phys_basis_v25(tr, cp_bridge=cp_bridge)
    X_tr = build_curve_features_v25(tr, st_tr, scale_invariant=True)
    y_tr = (tr["target"] - st_tr["y1"]).astype("float32")
    scaler = StandardScaler()
    Xs_tr = np.clip(scaler.fit_transform(X_tr), -4.0, 4.0).astype("float32")
    in_dim = Xs_tr.shape[1]

    class _UnconstrainedBasisNet(nn.Module):
        def __init__(self, d):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(d, 144), nn.LayerNorm(144), nn.SiLU(), nn.Dropout(0.10),
                nn.Linear(144, 144), nn.LayerNorm(144), nn.SiLU(), nn.Dropout(0.10),
                nn.Linear(144, 10),
            )
        def forward(self, x):
            return self.net(x)

    torch.set_num_threads(4)
    X_t = torch.from_numpy(Xs_tr)
    B_t = torch.from_numpy(B_tr.astype("float32"))
    y_t = torch.from_numpy(y_tr)
    n, bs = len(Xs_tr), 2048
    nets = []
    for b in range(3):
        torch.manual_seed(100 + b)
        net = _UnconstrainedBasisNet(in_dim)
        opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=2e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=18)
        net.train()
        for _ in range(18):
            perm = torch.randperm(n)
            for i0 in range(0, n, bs):
                idx = perm[i0 : i0 + bs]
                c = net(X_t[idx])
                pred = torch.sum(c * B_t[idx], dim=1)
                yb = y_t[idx]
                loss = 0.65 * torch.mean((pred - yb) ** 2) + 0.35 * torch.nn.functional.huber_loss(pred, yb, delta=0.25)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
            sched.step()
        net.eval()
        nets.append(net)

    preds = {}
    with torch.no_grad():
        for cname, a in cohorts.items():
            if cname in ("train", "val"):
                continue
            B_c, st = phys_basis_v25(a, cp_bridge=cp_bridge)
            X_c = build_curve_features_v25(a, st, scale_invariant=True)
            Xs = np.clip(scaler.transform(X_c), -4.0, 4.0).astype("float32")
            xt = torch.from_numpy(Xs)
            c_mean = np.mean([net(xt).numpy() for net in nets], axis=0)
            dy = np.sum(c_mean * B_c, axis=1)
            dy[np.abs(st["dlnT_1q"]) < 1e-9] = 0.0
            preds[cname] = st["y1"] + dy
    return preds


def main():
    t0 = time.time()
    ckpt = joblib.load(ROOT / "models/v25_locked.joblib")
    mdl: PhysBasisOpV25Final = ckpt["model"]
    wk, wa4 = ckpt["wk"], ckpt["wa4"]
    ood_model, ood_s0, cp_gamma, cp_q90 = ckpt["ood_model"], ckpt["ood_s0"], ckpt["cp_gamma"], ckpt["cp_q90"]

    # Count exact parameters in V25 neural basis networks
    n_params_basis = sum(t.numel() for sd in mdl.basis_net.state_dicts_ for t in sd.values())
    n_params_slope = sum(t.numel() for sd in mdl.slope_net.state_dicts_ for t in sd.values())
    print(f"V25 basis_net params={n_params_basis:,}, slope_net params={n_params_slope:,}")

    cohorts = load_cohorts()
    print({k: len(v["target"]) for k, v in cohorts.items()})

    # 1. Evaluate locked V25, Basis-only, No-basis GBDT, and Un-gated V25 (anchor drift audit)
    v25_out = {}
    ungated_preds = {}
    nobasis_gbdt_preds = {}
    basis_only_preds = {}
    anchor_drift_stats = {}

    for cname in ("unseen", "external", "new10", "local"):
        a = cohorts[cname]
        out = explain_v25_gated(mdl, a, wk, wa4, ood_model, ood_s0, cp_gamma, cp_q90)
        v25_out[cname] = out

        cur = mdl._raw_experts(a)
        st = cur["st"]
        y1 = st["y1"]
        is_a = np.asarray(a.get("is_alpha", np.zeros(len(y1))), dtype="float64") > 0.5
        # No-basis GBDT: normalized tree weights only (columns 2,3,4,5 for kappa; 2,3,4 for alpha)
        g = smooth_gate(st["dlnT_1q"])
        w_tree_k = wk[2:] / np.sum(wk[2:])
        w_tree_a = wa4[1:] / np.sum(wa4[1:])
        dy_tree_k = g * (w_tree_k[0] * cur["dy_cat"] + w_tree_k[1] * cur["dy_li"] + w_tree_k[2] * cur["dy_xi"] + w_tree_k[3] * cur["dy_kt"])
        dy_tree_a = g * (w_tree_a[0] * cur["dy_cat"] + w_tree_a[1] * cur["dy_li"] + w_tree_a[2] * cur["dy_xi"])
        nobasis_gbdt_preds[cname] = y1 + np.where(is_a, dy_tree_a, dy_tree_k)

        # Basis-only: basis + slope normalized
        w_phys_k = wk[:2] / np.sum(wk[:2])
        dy_phys = np.where(is_a, cur["dy_s"], w_phys_k[0] * cur["dy_b"] + w_phys_k[1] * cur["dy_s"])
        basis_only_preds[cname] = y1 + dy_phys

        # Un-gated V25 (g == 1 everywhere, even at Tq == T1)
        E_ug_k = np.column_stack([cur["dy_b"], cur["dy_s"], cur["dy_cat"], cur["dy_li"], cur["dy_xi"], cur["dy_kt"]])
        E_ug_a = E_ug_k[:, [1, 2, 3, 4]]
        dy_ug = np.where(is_a, E_ug_a @ wa4, E_ug_k @ wk)
        ungated_preds[cname] = y1 + dy_ug

        # Exact anchor audit at Tq == T1 (first 500 points)
        a_anc = {k: (v[:500].copy() if isinstance(v, np.ndarray) and len(v) == len(y1) else v) for k, v in a.items()}
        a_anc["query_T"] = a_anc["support_T"][:, 1].copy()
        out_anc = explain_v25_gated(mdl, a_anc, wk, wa4, ood_model, ood_s0, cp_gamma, cp_q90)
        cur_anc = mdl._raw_experts(a_anc)
        is_a_anc = np.asarray(a_anc.get("is_alpha", np.zeros(len(cur_anc["st"]["y1"]))), dtype="float64") > 0.5
        E_anc_k = np.column_stack([cur_anc["dy_b"], cur_anc["dy_s"], cur_anc["dy_cat"], cur_anc["dy_li"], cur_anc["dy_xi"], cur_anc["dy_kt"]])
        E_anc_a = E_anc_k[:, [1, 2, 3, 4]]
        dy_anc_ug = np.where(is_a_anc, E_anc_a @ wa4, E_anc_k @ wk)
        anchor_drift_stats[cname] = {
            "gated_max_abs_err": float(np.max(np.abs(out_anc["dy_pred"]))),
            "ungated_med_abs_err_pct": float(np.median(np.abs(np.exp(dy_anc_ug) - 1.0)) * 100.0),
            "ungated_max_abs_err_pct": float(np.max(np.abs(np.exp(dy_anc_ug) - 1.0)) * 100.0),
        }

    # 2. Classical POD/PCA(k=4) + Ridge and POD/PCA(k=4) + GBDT
    print("Fitting POD/PCA(k=4) surrogates...")
    pod_preds, pod_var = fit_pod_surrogate(cohorts["train"], cohorts, n_modes=4)
    print(f"POD 4-mode explained variance on train grid: {pod_var*100:.2f}%")

    # 3. Parameter-matched plain MLP (matched to basis_net params)
    print("Fitting parameter-matched plain MLP...")
    pm_mlp_preds, pm_actual_params = fit_param_matched_mlp(cohorts["train"], cohorts["val"], cohorts, n_params_basis)
    print(f"Param-matched MLP actual params: {pm_actual_params:,} (target {n_params_basis:,})")

    # 4. Unconstrained basis ablation (no non-negativity/bounds)
    print("Fitting unconstrained basis net ablation...")
    uncon_basis_preds = fit_unconstrained_basis_ablation(cohorts["train"], cohorts, mdl.cp_bridge)

    # Assemble master ablation table
    methods = {
        "POD(4) + Ridge": pod_preds["pod_ridge"],
        "POD(4) + GBDT": pod_preds["pod_gbdt"],
        f"Param-matched MLP ({pm_actual_params:,} params)": pm_mlp_preds,
        "Basis-only (unconstrained, no bounds)": uncon_basis_preds,
        "Basis-only (bounded V25)": basis_only_preds,
        "V25 tree stream (internal, gated)": nobasis_gbdt_preds,
        "V25 w/o smooth gate": ungated_preds,
        "Full PhysBasisOp-V25 (locked)": {c: v25_out[c]["logalpha"] for c in ("unseen", "external", "new10", "local")},
    }

    rows = []
    for mname, mp in methods.items():
        row = {"method": mname}
        for cname in ("unseen", "external", "new10", "local"):
            a = cohorts[cname]
            st = extract_causal_anchor_stats(a)
            r2, lo, hi = doi_cluster_bootstrap_r2(a["target"], st["y1"], mp[cname], a["groups"], B=1000, seed=42)
            row[f"{cname}_r2"] = round(r2, 4)
            row[f"{cname}_ci"] = f"[{lo:.3f}, {hi:.3f}]"
            row[f"{cname}_medape"] = round(medape(a["target"], mp[cname]), 2)
        rows.append(row)
    ablation_df = pd.DataFrame(rows)
    ablation_df.to_csv(OUT / "exp1_v25_ablations_and_pod.csv", index=False)
    print("\n=== EXP 1A: V25 ABLATIONS & CLASSICAL POD / PARAM-MATCHED CONTROLS ===")
    print(ablation_df[["method", "unseen_r2", "external_r2", "new10_r2", "local_r2", "local_medape"]].to_string(index=False))

    # 5. Stratified Win/Loss boundary: V25 vs No-basis GBDT across s_OOD quantiles & Tq/T1 bins
    strat_rows = []
    for cname in ("unseen", "external", "local"):
        a = cohorts[cname]
        st = extract_causal_anchor_stats(a)
        p_v25 = v25_out[cname]["logalpha"]
        p_gb = nobasis_gbdt_preds[cname]
        s_ood = v25_out[cname]["causal_ood_score"]
        ratio = st["tq_k"] / np.maximum(st["t1_k"], 1.0)
        y, y1, grp = a["target"], st["y1"], a["groups"]

        # By s_OOD bins (quantiles)
        qs = np.quantile(s_ood, [0.0, 0.25, 0.50, 0.75, 0.90, 1.0])
        labels = ["Q1 (0-25% ID)", "Q2 (25-50%)", "Q3 (50-75%)", "Q4 (75-90%)", "Top-10% OOD Tail"]
        for i, lab in enumerate(labels):
            lo_q, hi_q = qs[i], qs[i + 1]
            mask = (s_ood >= lo_q) & (s_ood <= hi_q if i == len(labels) - 1 else s_ood < hi_q)
            if mask.sum() < 20:
                continue
            r_v = r2_delta(y[mask], y1[mask], p_v25[mask])
            r_g = r2_delta(y[mask], y1[mask], p_gb[mask])
            strat_rows.append({
                "cohort": cname, "axis": "s_OOD", "bin": lab, "n_pts": int(mask.sum()),
                "v25_r2": round(r_v, 4), "nobasis_gbdt_r2": round(r_g, 4),
                "delta_v25_minus_gbdt": round(r_v - r_g, 4),
                "v25_medape": round(medape(y[mask], p_v25[mask]), 2),
                "gbdt_medape": round(medape(y[mask], p_gb[mask]), 2),
            })

        # By extrapolation temperature ratio Tq/T1
        t_bins = [(1.0, 1.5, "1.0-1.5x"), (1.5, 2.0, "1.5-2.0x"), (2.0, 2.5, "2.0-2.5x"), (2.5, 99.0, ">=2.5x")]
        for lo_t, hi_t, lab in t_bins:
            mask = (ratio >= lo_t) & (ratio < hi_t)
            if mask.sum() < 20:
                continue
            r_v = r2_delta(y[mask], y1[mask], p_v25[mask])
            r_g = r2_delta(y[mask], y1[mask], p_gb[mask])
            strat_rows.append({
                "cohort": cname, "axis": "Tq/T1", "bin": lab, "n_pts": int(mask.sum()),
                "v25_r2": round(r_v, 4), "nobasis_gbdt_r2": round(r_g, 4),
                "delta_v25_minus_gbdt": round(r_v - r_g, 4),
                "v25_medape": round(medape(y[mask], p_v25[mask]), 2),
                "gbdt_medape": round(medape(y[mask], p_gb[mask]), 2),
            })

    # External breakdown by sub-provenance (Starrydata2 vs 6 Seen Libs vs 10 New DBs)
    a_ext = cohorts["external"]
    st_ext = extract_causal_anchor_stats(a_ext)
    srcs = a_ext["sources"]
    sub_groups = [
        ("Starrydata2_Holdout", ~np.isin(srcs, list(SEEN_6_LIBS | NEW_10_DBS))),
        ("6_Seen_Libraries", np.isin(srcs, list(SEEN_6_LIBS))),
        ("10_New_Databases", np.isin(srcs, list(NEW_10_DBS))),
    ]
    for lab, mask in sub_groups:
        r_v = r2_delta(a_ext["target"][mask], st_ext["y1"][mask], v25_out["external"]["logalpha"][mask])
        r_g = r2_delta(a_ext["target"][mask], st_ext["y1"][mask], nobasis_gbdt_preds["external"][mask])
        strat_rows.append({
            "cohort": "external", "axis": "provenance", "bin": lab, "n_pts": int(mask.sum()),
            "v25_r2": round(r_v, 4), "nobasis_gbdt_r2": round(r_g, 4),
            "delta_v25_minus_gbdt": round(r_v - r_g, 4),
            "v25_medape": round(medape(a_ext["target"][mask], v25_out["external"]["logalpha"][mask]), 2),
            "gbdt_medape": round(medape(a_ext["target"][mask], nobasis_gbdt_preds["external"][mask]), 2),
        })

    strat_df = pd.DataFrame(strat_rows)
    strat_df.to_csv(OUT / "exp1_v25_vs_gbdt_stratified.csv", index=False)
    print("\n=== EXP 1B: V25 vs NO-BASIS GBDT STRATIFIED BOUNDARY ===")
    print(strat_df.to_string(index=False))

    summary = {
        "pod_4mode_explained_var": pod_var,
        "v25_basis_net_params": n_params_basis,
        "v25_slope_net_params": n_params_slope,
        "param_matched_mlp_params": pm_actual_params,
        "anchor_drift_stats": anchor_drift_stats,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (OUT / "exp1_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nAnchor drift stats: {json.dumps(anchor_drift_stats, indent=2)}")
    print(f"EXP 1 DONE in {summary['elapsed_sec']}s")


if __name__ == "__main__":
    main()
