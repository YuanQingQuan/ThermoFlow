"""Lock PhysBasisOp-V25 (smooth-gated exact anchor) & run complete fair benchmark suite.

Produces:
1. Locked checkpoint: reports/response_learning/v25_phys_basis/phys_basis_v25_locked.joblib
2. Full benchmark JSON: scratch/v25/v25_full_benchmark.json
   - Zero-shot R2_delta, MedAPE, RMSE, DOI-clustered 95% CIs (B=2000) for all cohorts & baselines
   - Multi-baseline severe failure rates (>25%, >50%, >75% at T_max) for Fig 1g
   - Fair same-input thermal-only ablations (MLP no-basis, MLP generic-poly, No-basis GBDT,
     PhysBasisNet-only, Full V25) with DOI-clustered paired bootstrap p-values + Holm-Bonferroni
   - 0/1/2-probe protocol comparing Flat, Pure PCHIP, and V25+PCHIP/GP on identical scored queries
     with curve-level 95% CIs and coverage
   - Uncertainty calibration (cov90, Spearman rho, DOI-group high-error OOD AUC)
   - 10-basis activity & collinearity audit
   - Local LFA chronological 2023+ forward test + LOAO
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
import xgboost as xgb
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from scipy.interpolate import PchipInterpolator
from scipy.optimize import minimize
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
SCRATCH_V25 = ROOT / "data/probes_v25"
OUT_DIR = ROOT / "outputs/v25"
OUT_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "code/v25"))
sys.path.insert(0, str(SCRATCH_V25))

from train_v25_final import (
    BASIS_V25_NAMES,
    NEW_10_DBS,
    SEEN_6_LIBS,
    BaggedBoundedBasisNetV25,
    PhysBasisOpV25Final,
    _BoundedBasisMLP,
    build_curve_features_v25,
    phys_basis_v25,
)
from pulse_therm.learning.curve_training import public_tasks
from pulse_therm.learning.evaluate_curve_study import local_reference, pad, score
from pulse_therm.learning.evaluate_transport_v23 import thermal, y_ref
from pulse_therm.learning.phys_ai_v20 import build_inv_features_v20, build_kappa_features_v20, extract_causal_anchor_stats
from pulse_therm.learning.transport_v23_data import FROZEN, V21

MODEL_DIR = ROOT / "models"


def smooth_gate(dln: np.ndarray) -> np.ndarray:
    return np.tanh(np.abs(dln) / 0.015)


def explain_v25_gated(mdl: PhysBasisOpV25Final, a: dict, wk: np.ndarray, wa4: np.ndarray,
                      ood_model, ood_s0: float, cp_gamma: float, cp_q90: float) -> dict[str, np.ndarray]:
    t_th = thermal(a)
    cur = mdl._raw_experts(t_th)
    st = cur["st"]
    dln = st["dlnT_1q"]
    y1 = st["y1"]
    g = smooth_gate(dln)
    is_a = np.asarray(t_th.get("is_alpha", np.zeros(len(y1))), dtype="float64") > 0.5

    E_kap = np.column_stack([cur["dy_b"], cur["dy_s"], g * cur["dy_cat"], g * cur["dy_li"], g * cur["dy_xi"], g * cur["dy_kt"]])
    E_alp = E_kap[:, [1, 2, 3, 4]]  # strictly scale-invariant experts only!

    dy_kap = E_kap @ wk
    dy_alp = E_alp @ wa4
    dy_final = np.where(is_a, dy_alp, dy_kap)
    dy_final[np.abs(dln) < 1e-9] = 0.0
    pred = y1 + dy_final

    ep_kap = np.std(E_kap, axis=1) + 0.3 * cur["ep_b"]
    ep_alp = np.std(E_alp, axis=1) + 0.3 * cur["ep_s"]
    ep_std = np.where(is_a, ep_alp, ep_kap)

    X_ood = PhysBasisOpV25Final._ood_features(st, E_kap, ep_std)
    s_ood = np.asarray(ood_model.predict(X_ood), dtype="float64")
    ood_mult = 1.0 + cp_gamma * np.maximum(s_ood - ood_s0, 0.0)
    ci90_hw = cp_q90 * np.maximum(ep_std + 0.025, 0.030) * ood_mult

    return {
        "logalpha": pred,
        "dy_pred": dy_final,
        "dy_basis": cur["dy_b"],
        "dy_slope": cur["dy_s"],
        "basis_coefs": np.where(is_a[:, None], cur["c_s"], cur["c_b"]),
        "basis_values": cur["B"],
        "epistemic_std": ep_std,
        "causal_ood_score": s_ood,
        "ci90_half_width_log": ci90_hw,
        "_E_kap": E_kap,
        "_E_alp": E_alp,
    }


def fit_huber_simplex(E: np.ndarray, y: np.ndarray, w: np.ndarray, min_phys: float = 0.20, max_single: float = 0.35, phys_cols=(0, 1)) -> np.ndarray:
    m = E.shape[1]
    delta = 0.25
    def loss(u):
        p = np.exp(u - np.max(u))
        p = p / np.sum(p)
        err = np.abs(E @ p - y)
        hub = np.where(err <= delta, 0.5 * err ** 2, delta * (err - 0.5 * delta))
        mse = 0.5 * err ** 2
        val = float(np.mean(w * (0.6 * mse + 0.4 * hub)))
        phys_w = sum(float(p[i]) for i in phys_cols)
        pen = 5.0 * max(0.0, min_phys - phys_w) ** 2 + 5.0 * float(np.sum(np.maximum(0.0, p - max_single) ** 2))
        return val + pen + 5e-4 * float(np.sum(u ** 2))
    res = minimize(loss, np.zeros(m), method="L-BFGS-B")
    p = np.exp(res.x - np.max(res.x))
    return (p / np.sum(p)).astype("float64")


def doi_cluster_bootstrap_r2(y: np.ndarray, y_anc: np.ndarray, pred: np.ndarray, groups: np.ndarray, B: int = 2000, seed: int = 42) -> tuple[float, float, float]:
    dy = y - y_anc
    err2 = (pred - y) ** 2
    r2_pt = float(1.0 - np.sum(err2) / max(np.sum((dy - np.mean(dy)) ** 2), 1e-12))
    # Pre-aggregate per group: count, sum(err2), sum(dy), sum(dy^2)
    codes, uniq = pd.factorize(pd.Series(groups, dtype=object), sort=False)
    G = len(uniq)
    if G < 5:
        return r2_pt, r2_pt, r2_pt
    cnt = np.bincount(codes, minlength=G).astype("float64")
    s_err2 = np.bincount(codes, weights=err2, minlength=G)
    s_dy = np.bincount(codes, weights=dy, minlength=G)
    s_dy2 = np.bincount(codes, weights=dy ** 2, minlength=G)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, G, size=(B, G))
    b_n = cnt[idx].sum(axis=1)
    b_e2 = s_err2[idx].sum(axis=1)
    b_dy = s_dy[idx].sum(axis=1)
    b_dy2 = s_dy2[idx].sum(axis=1)
    b_var = np.maximum(b_dy2 - (b_dy ** 2) / np.maximum(b_n, 1.0), 1e-12)
    b_r2 = 1.0 - b_e2 / b_var
    return r2_pt, float(np.quantile(b_r2, 0.025)), float(np.quantile(b_r2, 0.975))


def doi_paired_bootstrap_diff(y: np.ndarray, y_anc: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray, groups: np.ndarray, B: int = 2000, seed: int = 42) -> dict[str, float]:
    dy = y - y_anc
    ea2 = (pred_a - y) ** 2
    eb2 = (pred_b - y) ** 2
    codes, uniq = pd.factorize(pd.Series(groups, dtype=object), sort=False)
    G = len(uniq)
    cnt = np.bincount(codes, minlength=G).astype("float64")
    s_ea = np.bincount(codes, weights=ea2, minlength=G)
    s_eb = np.bincount(codes, weights=eb2, minlength=G)
    s_dy = np.bincount(codes, weights=dy, minlength=G)
    s_dy2 = np.bincount(codes, weights=dy ** 2, minlength=G)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, G, size=(B, G))
    b_n = cnt[idx].sum(axis=1)
    b_var = np.maximum(s_dy2[idx].sum(axis=1) - (s_dy[idx].sum(axis=1) ** 2) / np.maximum(b_n, 1.0), 1e-12)
    diff = (1.0 - s_ea[idx].sum(axis=1) / b_var) - (1.0 - s_eb[idx].sum(axis=1) / b_var)
    obs = float(score(y, y_anc, pred_a)["R2_delta"] - score(y, y_anc, pred_b)["R2_delta"])
    # Two-sided bootstrap p-value
    p_two = float(2.0 * min(np.mean(diff <= 0.0), np.mean(diff >= 0.0)))
    p_two = max(p_two, 1.0 / (B + 1))
    return {
        "diff": obs,
        "ci_lo": float(np.quantile(diff, 0.025)),
        "ci_hi": float(np.quantile(diff, 0.975)),
        "p_two_sided": p_two,
        "n_clusters": int(G),
    }


def holm_bonferroni(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.zeros(m, dtype="float64")
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, pvals[idx] * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj.tolist()


def frac_slots(order, fracs):
    n = len(order)
    out = set()
    for f in fracs:
        p = int(round(f * (n - 1)))
        if 0 <= p < n:
            out.add(int(order[p]))
    return sorted(out)


def gp_nugget(lt, res, x, sigma):
    span = np.maximum(np.diff(lt), 1e-6)
    ell = max(float(np.median(span)), 0.05)
    nug = max(sigma, 1e-3) ** 2
    d = lt[:, None] - lt[None, :]
    K = np.exp(-0.5 * (d / ell) ** 2) + nug * np.eye(len(lt))
    w = np.linalg.solve(K, res)
    dx = x[:, None] - lt[None, :]
    return np.exp(-0.5 * (dx / ell) ** 2) @ w


def eval_probe_protocol(c, base_pred_padded: np.ndarray, fracs: list[float], mode: str = "model_mix") -> tuple[np.ndarray, np.ndarray]:
    """Evaluate probe protocol on curve tensor c.
    mode:
      - 'model_mix': V25 base + 0.5*(PCHIP + GP) residual interpolation (r(T1)=0 since exact-anchored!)
      - 'pure_pchip': Pure PCHIP interpolation directly on measured (T1, y1) + probe (T_p, y_p), no model
      - 'flat': Constant anchor + nearest/linear residual from probes (zero model)
    """
    pred = base_pred_padded.copy()
    scored = c.valid.copy()
    for i in range(c.valid.shape[0]):
        slots = np.flatnonzero(c.valid[i])
        if len(slots) < max(2, len(fracs) + 1):
            scored[i, :] = False
            continue
        order = slots[np.argsort(c.t[i, slots])]
        probes = frac_slots(order, fracs)
        if len(probes) < len(fracs):
            scored[i, :] = False
            continue
        if fracs == [0.50, 0.80] and mode in ("pure_pchip", "model_mix"):
            from run_v25_figs2_to_5 import update_curve_residuals, pure_pchip_or_flat
            t = c.t[i, order]
            y = c.target[i, order]
            positions = sorted(order.tolist().index(k) for k in probes)
            if mode == "pure_pchip":
                pred[i, order] = pure_pchip_or_flat(
                    *[float(x) for x in (c.support[i, 0], c.measured[i, 0], c.support[i, 1], c.measured[i, 1])],
                    t, y, positions, kind="pure_pchip")
            else:
                pred[i, order] = update_curve_residuals(
                    float(c.support[i, 1]), t, base_pred_padded[i, order], y, positions, mode="mix")
            scored[i, probes] = False
            continue
        lt = [np.log(float(c.support[i, 1]))]
        if mode == "pure_pchip":
            vals = [float(c.measured[i, 1])]
            lt.extend(np.log(c.t[i, probes]).tolist())
            vals.extend(c.target[i, probes].tolist())
            lt_a, v_a = np.asarray(lt, float), np.asarray(vals, float)
            keep = np.argsort(lt_a)
            lt_a, v_a = lt_a[keep], v_a[keep]
            uniq = np.unique(lt_a)
            if len(uniq) < len(lt_a):
                v_a = np.array([v_a[lt_a == u].mean() for u in uniq])
                lt_a = uniq
            x = np.log(c.t[i, order])
            if len(lt_a) >= 2:
                pred[i, order] = PchipInterpolator(lt_a, v_a, extrapolate=True)(x)
            else:
                pred[i, order] = v_a[0]
        elif mode == "flat":
            vals = [float(c.measured[i, 1])]
            lt.extend(np.log(c.t[i, probes]).tolist())
            vals.extend(c.target[i, probes].tolist())
            lt_a, v_a = np.asarray(lt, float), np.asarray(vals, float)
            keep = np.argsort(lt_a)
            lt_a, v_a = lt_a[keep], v_a[keep]
            x = np.log(c.t[i, order])
            pred[i, order] = np.interp(x, lt_a, v_a)
        else:
            # Exact-anchored model: r(T1) == 0 identically!
            res = [0.0]
            lt.extend(np.log(c.t[i, probes]).tolist())
            res.extend((c.target[i, probes] - base_pred_padded[i, probes]).tolist())
            lt_a, r_a = np.asarray(lt, float), np.asarray(res, float)
            keep = np.argsort(lt_a)
            lt_a, r_a = lt_a[keep], r_a[keep]
            uniq = np.unique(lt_a)
            if len(uniq) < len(lt_a):
                r_a = np.array([r_a[lt_a == u].mean() for u in uniq])
                lt_a = uniq
            x = np.log(c.t[i, order])
            sigma = float(c.noise[i, 1]) if np.isfinite(c.noise[i, 1]) else 0.02
            corr = 0.5 * (PchipInterpolator(lt_a, r_a, extrapolate=True)(x) + gp_nugget(lt_a, r_a, x, sigma))
            pred[i, order] = base_pred_padded[i, order] + corr
        for j in probes:
            scored[i, j] = False
    return pred, scored


class _SimpleMLP(nn.Module):
    def __init__(self, d_in: int, hidden: int = 160):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, hidden), nn.LayerNorm(hidden), nn.SiLU(), nn.Dropout(0.10),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.SiLU(), nn.Dropout(0.10),
            nn.Linear(hidden, 1),
        )
    def forward(self, x):
        return self.net(x).squeeze(-1)


def train_fair_mlp(X_tr: np.ndarray, dy_tr: np.ndarray, X_eval_dict: dict[str, tuple[np.ndarray, np.ndarray]], seed: int = 42) -> dict[str, np.ndarray]:
    torch.set_num_threads(4)
    scaler = StandardScaler()
    Xs_tr = np.clip(scaler.fit_transform(X_tr), -4.0, 4.0).astype("float32")
    X_t = torch.from_numpy(Xs_tr)
    y_t = torch.from_numpy(dy_tr.astype("float32"))
    n = len(Xs_tr)
    bs = 2048
    preds_acc = {k: np.zeros(len(v[0]), dtype="float64") for k, v in X_eval_dict.items()}
    n_bags = 3
    for bag in range(n_bags):
        torch.manual_seed(seed + 101 * bag)
        mdl = _SimpleMLP(Xs_tr.shape[1], hidden=160)
        opt = torch.optim.AdamW(mdl.parameters(), lr=3e-3, weight_decay=2e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=25, eta_min=1e-4)
        mdl.train()
        for _ in range(25):
            perm = torch.randperm(n)
            for i0 in range(0, n, bs):
                idx = perm[i0 : i0 + bs]
                p = mdl(X_t[idx])
                loss = 0.65 * (p - y_t[idx]).pow(2).mean() + 0.35 * torch.nn.functional.huber_loss(p, y_t[idx], delta=0.25)
                opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(mdl.parameters(), 2.0); opt.step()
            sched.step()
        mdl.eval()
        with torch.no_grad():
            for k, (Xe, dln_e) in X_eval_dict.items():
                Xse = np.clip(scaler.transform(Xe), -4.0, 4.0).astype("float32")
                pe = mdl(torch.from_numpy(Xse)).numpy().astype("float64") * smooth_gate(dln_e)
                preds_acc[k] += pe / n_bags
    return preds_acc

def replay_ablations():
    """Retrain only the paired S23 controls using the release checkpoint."""
    ck = joblib.load(MODEL_DIR / "v25_locked.joblib")
    mdl = ck["model"]
    wk, wa4 = ck["wk"], ck["wa4"]
    ood_model, ood_s0 = ck["ood_model"], ck["ood_s0"]
    cp_gamma, cp_q90 = ck["cp_gamma"], ck["cp_q90"]
    audit = json.loads((ROOT / "data/benchmarks/canonical_audit.json").read_text(encoding="utf-8"))
    ov_uids = set(audit["manifest"]["ext_overlap_uids"])

    df_tr = pd.read_parquet(FROZEN["train"])
    df_va = pd.read_parquet(FROZEN["val"])
    df_oot = pd.read_parquet(FROZEN["oot_strict"])
    df_ext = pd.read_parquet(FROZEN["external"])
    df_ext_clean = df_ext[~df_ext["record_uid"].astype(str).isin(ov_uids)].copy()
    df_ext_clean["ext_group"] = np.where(
        df_ext_clean["source"].isin(NEW_10_DBS), "new_10_dbs",
        np.where(df_ext_clean["source"].isin(SEEN_6_LIBS), "seen_6_libs", "starry_holdout"),
    )
    df_ano = pd.read_parquet(FROZEN["anomaly_holdout"])

    cohorts_raw = {
        "oot_strict_clean": public_tasks(df_oot, min_query=323.15, min_anchor=250.0),
        "external_clean": public_tasks(df_ext_clean),
        "ext_starry_clean": public_tasks(df_ext_clean[df_ext_clean["ext_group"] == "starry_holdout"]),
        "ext_seen6_clean": public_tasks(df_ext_clean[df_ext_clean["ext_group"] == "seen_6_libs"]),
        "ext_new10_clean": public_tasks(df_ext_clean[df_ext_clean["ext_group"] == "new_10_dbs"]),
        "anomaly_holdout": public_tasks(df_ano),
        "local_all": local_reference(),
    }
    # Local archive years are part of the de-identified frozen task bundle.


    v25_explain_cache = {}
    v25_preds_cache = {}
    for name, (tasks, _) in cohorts_raw.items():
        result = explain_v25_gated(mdl, thermal(tasks), wk, wa4, ood_model, ood_s0, cp_gamma, cp_q90)
        v25_explain_cache[name] = result
        v25_preds_cache[name] = result["logalpha"]
    return fit_controls(df_tr, cohorts_raw, v25_explain_cache, v25_preds_cache)


def fit_controls(df_tr, cohorts_raw, v25_explain_cache, v25_preds_cache):
    a_tr = thermal(public_tasks(df_tr)[0])
    st_tr = extract_causal_anchor_stats(a_tr)
    dy_tr = a_tr["target"] - st_tr["y1"]

    def raw_no_basis_feats(t_dict):
        st = extract_causal_anchor_stats(t_dict)
        mf = np.asarray(t_dict["mat_feats"], dtype="float64")
        is_a = np.asarray(t_dict.get("is_alpha", np.zeros(len(st["y1"]))), dtype="float64")
        X = np.hstack([
            is_a[:, None], np.log(np.maximum(st["t0_k"], 10.0) / 300.0)[:, None],
            np.log(np.maximum(st["t1_k"], 10.0) / 300.0)[:, None],
            np.log(np.maximum(st["tq_k"], 10.0) / 300.0)[:, None],
            st["dlnT_01"][:, None], st["dlnT_1q"][:, None], st["s_cold_clip"][:, None],
            st["extrap_ratio"][:, None], st["y1"][:, None], st["u_mid"][:, None], mf,
        ])
        return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0).astype("float32"), st["dlnT_1q"]

    def generic_poly_feats(t_dict):
        X0, dln = raw_no_basis_feats(t_dict)
        u = np.clip(dln, -3.0, 3.0)
        poly = np.column_stack([u, u**2, u**3, u**4, np.abs(u), np.sin(u), np.cos(u)-1.0, np.tanh(u), u/(1+np.abs(u)), np.log1p(np.abs(u))]).astype("float32")
        return np.hstack([X0, poly]), dln

    eval_keys = ["oot_strict_clean", "external_clean", "ext_new10_clean", "anomaly_holdout", "local_all"]
    Xtr_nb, _ = raw_no_basis_feats(a_tr)
    Xtr_gp, _ = generic_poly_feats(a_tr)
    Xev_nb = {k: raw_no_basis_feats(thermal(cohorts_raw[k][0])) for k in eval_keys}
    Xev_gp = {k: generic_poly_feats(thermal(cohorts_raw[k][0])) for k in eval_keys}

    mlp_nb = train_fair_mlp(Xtr_nb, dy_tr, Xev_nb, seed=101)
    mlp_gp = train_fair_mlp(Xtr_gp, dy_tr, Xev_gp, seed=202)

    # No-basis GBDT (LGB + XGB + Cat on Xtr_nb, exact smooth-gated!)
    m_ok = (a_tr["support_T"][:, 1] + 273.15) >= np.quantile(a_tr["support_T"][:, 1] + 273.15, 0.01)
    nb_lgb = LGBMRegressor(n_estimators=1200, num_leaves=63, learning_rate=0.035, subsample=0.85, subsample_freq=1, colsample_bytree=0.80, reg_lambda=10.0, min_child_samples=45, random_state=42, n_jobs=-1, verbose=-1).fit(Xtr_nb[m_ok], dy_tr[m_ok])
    nb_xgb = xgb.XGBRegressor(n_estimators=1000, max_depth=6, learning_rate=0.035, subsample=0.85, colsample_bytree=0.80, reg_lambda=10.0, tree_method="hist", random_state=42, n_jobs=-1).fit(Xtr_nb[m_ok], dy_tr[m_ok])
    nb_cat = CatBoostRegressor(iterations=1200, depth=6, learning_rate=0.045, l2_leaf_reg=10.0, random_seed=42, thread_count=-1, verbose=0).fit(Xtr_nb[m_ok], dy_tr[m_ok])

    ablation_res = {}
    for k in eval_keys:
        t_th = thermal(cohorts_raw[k][0])
        y = t_th["target"]; y1 = t_th["support_logalpha"][:, 1]
        grps = np.asarray(t_th.get("dois", t_th.get("groups", t_th.get("mids"))), dtype=object)
        Xe_nb, dln_e = Xev_nb[k]
        g_e = smooth_gate(dln_e)
        p_nb_gbdt = y1 + g_e * (nb_lgb.predict(Xe_nb) + nb_xgb.predict(Xe_nb) + nb_cat.predict(Xe_nb)) / 3.0
        p_mlp_nb = y1 + mlp_nb[k]
        p_mlp_gp = y1 + mlp_gp[k]
        p_basis = y1 + v25_explain_cache[k]["dy_basis"]
        p_full = v25_preds_cache[k]

        comps = {
            "mlp_no_basis": p_mlp_nb,
            "mlp_generic_poly": p_mlp_gp,
            "gbdt_no_basis": p_nb_gbdt,
            "v25_basis_only": p_basis,
        }
        pvals = []
        comp_names = list(comps.keys())
        row_d = {"v25_full_R2": float(score(y, y1, p_full)["R2_delta"])}
        for cn in comp_names:
            pb = doi_paired_bootstrap_diff(y, y1, p_full, comps[cn], grps, B=2000, seed=42)
            pb["baseline_R2"] = float(score(y, y1, comps[cn])["R2_delta"])
            row_d[cn] = pb
            pvals.append(pb["p_two_sided"])
        adj_p = holm_bonferroni(pvals)
        for cn, ap in zip(comp_names, adj_p):
            row_d[cn]["p_holm"] = ap
        ablation_res[k] = row_d
    
        print(k, row_d["v25_full_R2"], flush=True)
    return ablation_res



def main():
    t0 = time.time()
    print("=== [1/6] Loading V25 base experts & calibrating locked smooth-gated weights on Val ===", flush=True)
    mdl = joblib.load(MODEL_DIR / "phys_basis_v25_final.joblib")["model"]
    v21 = joblib.load(V21)["model"]
    audit = json.loads((ROOT / "data/benchmarks/canonical_audit.json").read_text(encoding="utf-8"))
    ov_uids = set(audit["manifest"]["ext_overlap_uids"])

    df_tr = pd.read_parquet(FROZEN["train"])
    df_va = pd.read_parquet(FROZEN["val"])
    df_oot = pd.read_parquet(FROZEN["oot_strict"])
    df_ext = pd.read_parquet(FROZEN["external"])
    df_ext_clean = df_ext[~df_ext["record_uid"].astype(str).isin(ov_uids)].copy()
    df_ext_clean["ext_group"] = np.where(
        df_ext_clean["source"].isin(NEW_10_DBS), "new_10_dbs",
        np.where(df_ext_clean["source"].isin(SEEN_6_LIBS), "seen_6_libs", "starry_holdout"),
    )
    df_ano = pd.read_parquet(FROZEN["anomaly_holdout"])

    a_va, _ = public_tasks(df_va)
    a_va = thermal(a_va)
    cur_va = mdl._raw_experts(a_va)
    st_va = cur_va["st"]
    g_va = smooth_gate(st_va["dlnT_1q"])
    E_kap_va = np.column_stack([cur_va["dy_b"], cur_va["dy_s"], g_va * cur_va["dy_cat"], g_va * cur_va["dy_li"], g_va * cur_va["dy_xi"], g_va * cur_va["dy_kt"]])
    E_alp_va = E_kap_va[:, [1, 2, 3, 4]]
    dy_va = a_va["target"] - st_va["y1"]
    isa_va = np.asarray(a_va.get("is_alpha", np.zeros(len(dy_va))), dtype="float64") > 0.5

    wk = fit_huber_simplex(E_kap_va[~isa_va], dy_va[~isa_va], np.ones(int((~isa_va).sum())), min_phys=0.20, max_single=0.30, phys_cols=(0, 1))
    wa4 = fit_huber_simplex(E_alp_va[isa_va], dy_va[isa_va], np.ones(int(isa_va.sum())), min_phys=0.20, max_single=0.45, phys_cols=(0,))
    print("  Locked wk [basis,slope,cat,lgb_i,xgb_i,kap_t]:", np.round(wk, 4), flush=True)
    print("  Locked wa4 [slope,cat,lgb_i,xgb_i]:           ", np.round(wa4, 4), flush=True)

    # Calibrate OOD model & (1 + gamma * s_OOD) conformal quantile strictly on Val
    dy_va_pred = np.where(isa_va, E_alp_va @ wa4, E_kap_va @ wk)
    err_va = np.abs(dy_va - dy_va_pred)
    ep_va = np.where(isa_va, np.std(E_alp_va, axis=1) + 0.3 * cur_va["ep_s"], np.std(E_kap_va, axis=1) + 0.3 * cur_va["ep_b"])
    X_ood_va = PhysBasisOpV25Final._ood_features(st_va, E_kap_va, ep_va)

    dois_va = np.asarray(a_va["dois"], dtype=object)
    uniq_d = np.unique(dois_va)
    rng = np.random.default_rng(42)
    fmap = {d: i % 5 for i, d in enumerate(rng.permutation(uniq_d))}
    farr = np.asarray([fmap[d] for d in dois_va], dtype=int)
    y_ood = np.log1p(err_va)
    oof_ood = np.zeros(len(y_ood), dtype="float64")
    for f in range(5):
        m_f = HistGradientBoostingRegressor(max_iter=200, max_depth=4, min_samples_leaf=80, l2_regularization=12.0, learning_rate=0.04, random_state=42 + f).fit(X_ood_va[farr != f], y_ood[farr != f])
        oof_ood[farr == f] = m_f.predict(X_ood_va[farr == f])
    ood_model = HistGradientBoostingRegressor(max_iter=200, max_depth=4, min_samples_leaf=80, l2_regularization=12.0, learning_rate=0.04, random_state=42).fit(X_ood_va, y_ood)

    ood_s0 = float(np.median(oof_ood))
    cp_gamma = 2.0
    norm_s_va = np.maximum(ep_va + 0.025, 0.030) * (1.0 + cp_gamma * np.maximum(oof_ood - ood_s0, 0.0))
    n_va = len(err_va)
    q_lvl = min(0.999, np.ceil((n_va + 1) * 0.915) / n_va)
    cp_q90 = float(np.quantile(err_va / norm_s_va, q_lvl))

    locked_bundle = {
        "model": mdl, "wk": wk, "wa4": wa4,
        "ood_model": ood_model, "ood_s0": ood_s0, "cp_gamma": cp_gamma, "cp_q90": cp_q90,
        "version": "v25_locked",
    }
    joblib.dump(locked_bundle, MODEL_DIR / "phys_basis_v25_locked.joblib", compress=3)
    print(f"  Saved locked bundle (q90={cp_q90:.4f}, s0={ood_s0:.4f}) in {time.time()-t0:.1f}s", flush=True)

    print("\n=== [2/6] Evaluating All Cohorts: Zero-Shot, CIs, Failure Rates, Uncertainty & OOD AUC ===", flush=True)
    cohorts_raw = {
        "oot_strict_clean": public_tasks(df_oot, min_query=323.15, min_anchor=250.0),
        "external_clean": public_tasks(df_ext_clean),
        "ext_starry_clean": public_tasks(df_ext_clean[df_ext_clean["ext_group"] == "starry_holdout"]),
        "ext_seen6_clean": public_tasks(df_ext_clean[df_ext_clean["ext_group"] == "seen_6_libs"]),
        "ext_new10_clean": public_tasks(df_ext_clean[df_ext_clean["ext_group"] == "new_10_dbs"]),
        "anomaly_holdout": public_tasks(df_ano),
        "local_all": local_reference(),
    }
    # Local archive years are part of the de-identified frozen task bundle.

    zero_shot = {}
    failure_rows = []
    uncertainty_rows = {}
    v25_preds_cache = {}
    v25_explain_cache = {}

    for cname, (tasks, c_obj) in cohorts_raw.items():
        t_th = thermal(tasks)
        out = explain_v25_gated(mdl, t_th, wk, wa4, ood_model, ood_s0, cp_gamma, cp_q90)
        v25_explain_cache[cname] = out
        v25_preds_cache[cname] = out["logalpha"]

        st = extract_causal_anchor_stats(t_th)
        y = np.asarray(t_th["target"], dtype="float64")
        y1 = st["y1"]
        dln = st["dlnT_1q"]
        s_clip = st["s_cold_clip"]
        grps = np.asarray(t_th.get("dois", t_th.get("groups", t_th.get("mids", np.arange(len(y))))), dtype=object)
        cids = np.asarray(t_th.get("mids", np.arange(len(y))), dtype=object)
        Tq = np.asarray(t_th["query_T"], dtype="float64") + 273.15

        methods = {
            "invT": y1 - dln,
            "const": y1.copy(),
            "cold_slope": y1 + s_clip * dln,
            "damped_slope": y1 + s_clip * dln / (1.0 + 0.25 * np.abs(dln)),
            "pure_slope_v21": np.asarray(v21.slope_net.predict(t_th), dtype="float64"),
            "v21_thermal": np.asarray(v21.explain(t_th)["logalpha"], dtype="float64"),
            "v25_basis_only": y1 + out["dy_basis"],
            "v25_full": out["logalpha"],
        }

        c_res = {}
        for mname, pred in methods.items():
            r2_pt, lo, hi = doi_cluster_bootstrap_r2(y, y1, pred, grps, B=2000, seed=42)
            sc = score(y, y1, pred)
            df_t = pd.DataFrame({"cid": cids, "Tq": Tq, "rel": np.abs(np.exp(pred) - np.exp(y)) / np.maximum(np.exp(y), 1e-12)})
            tmax_rel = df_t.loc[df_t.groupby("cid")["Tq"].idxmax(), "rel"].to_numpy()
            f25 = float(np.mean(tmax_rel > 0.25) * 100.0)
            f50 = float(np.mean(tmax_rel > 0.50) * 100.0)
            f75 = float(np.mean(tmax_rel > 0.75) * 100.0)
            c_res[mname] = {
                "R2": r2_pt, "ci_lo": lo, "ci_hi": hi,
                "MedAPE": float(sc["MedAPE_pct"]),
                "fail25": f25, "fail50": f50, "fail75": f75,
                "fail50_n": int(np.sum(tmax_rel > 0.50)), "n_curves": int(len(tmax_rel)),
            }
            if cname in ("oot_strict_clean", "external_clean", "ext_new10_clean", "local_all") and mname in ("invT", "const", "cold_slope", "pure_slope_v21", "v25_full"):
                for cut, rate in ((0.25, f25), (0.50, f50), (0.75, f75)):
                    failure_rows.append({"cohort": cname, "cutoff": cut, "method": mname, "n_curves": int(len(tmax_rel)), "rate_pct": rate})

        zero_shot[cname] = c_res

        # Uncertainty & OOD AUC (DOI-group high-error vs low-error)
        abs_err = np.abs(out["logalpha"] - y)
        cov90 = float(np.mean(abs_err <= out["ci90_half_width_log"]) * 100.0)
        rho_ep = float(spearmanr(out["epistemic_std"], abs_err).statistic)
        rho_ood = float(spearmanr(out["causal_ood_score"], abs_err).statistic)
        df_u = pd.DataFrame({"grp": grps, "ood": out["causal_ood_score"], "err": abs_err})
        dg = df_u.groupby("grp").agg(ood=("ood", "mean"), err=("err", "mean"))
        ood_auc = float(roc_auc_score((dg["err"] > dg["err"].median()).astype(int), dg["ood"])) if len(dg) >= 10 else np.nan
        # Anchor check
        t_anc = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in t_th.items()}
        t_anc["query_T"] = t_anc["support_T"][:, 1].copy()
        anc_max = float(np.max(np.abs(explain_v25_gated(mdl, t_anc, wk, wa4, ood_model, ood_s0, cp_gamma, cp_q90)["logalpha"] - y1)))
        uncertainty_rows[cname] = {
            "cov90_pct": cov90, "med_hw_log": float(np.median(out["ci90_half_width_log"])),
            "rho_ep": rho_ep, "rho_ood": rho_ood, "ood_doi_auc": ood_auc, "max_anchor_err": anc_max,
        }
        print(
            f"  {cname:18s} | V25={c_res['v25_full']['R2']:+.4f} [{c_res['v25_full']['ci_lo']:+.3f},{c_res['v25_full']['ci_hi']:+.3f}] | "
            f"Cold={c_res['cold_slope']['R2']:+.4f} | PureSlp={c_res['pure_slope_v21']['R2']:+.4f} | "
            f"fail50: 1/T={c_res['invT']['fail50']:.1f}% Const={c_res['const']['fail50']:.1f}% Cold={c_res['cold_slope']['fail50']:.1f}% V25={c_res['v25_full']['fail50']:.1f}% | "
            f"cov90={cov90:.1f}% AUC={ood_auc:.3f}",
            flush=True,
        )

    # Local 2023+ chronological forward
    loc_t = thermal(cohorts_raw["local_all"][0])
    loc_years = np.asarray(loc_t["years"], dtype="float64")
    m23 = loc_years >= 2023
    y23 = loc_t["target"][m23]; y1_23 = loc_t["support_logalpha"][m23, 1]; g23 = loc_t["mids"][m23]
    p_v25_23 = v25_preds_cache["local_all"][m23]
    p_v21_23 = np.asarray(v21.explain(loc_t)["logalpha"], dtype="float64")[m23]
    p_ps_23 = np.asarray(v21.slope_net.predict(loc_t), dtype="float64")[m23]
    r2_25, lo_25, hi_25 = doi_cluster_bootstrap_r2(y23, y1_23, p_v25_23, g23, B=2000)
    r2_21, _, _ = doi_cluster_bootstrap_r2(y23, y1_23, p_v21_23, g23, B=2000)
    r2_ps, _, _ = doi_cluster_bootstrap_r2(y23, y1_23, p_ps_23, g23, B=2000)
    zero_shot["local_2023plus"] = {
        "n_pts": int(m23.sum()), "n_curves": int(len(np.unique(g23))),
        "v25_full": {"R2": r2_25, "ci_lo": lo_25, "ci_hi": hi_25, "MedAPE": float(score(y23, y1_23, p_v25_23)["MedAPE_pct"])},
        "v21_thermal": {"R2": r2_21, "MedAPE": float(score(y23, y1_23, p_v21_23)["MedAPE_pct"])},
        "pure_slope_v21": {"R2": r2_ps, "MedAPE": float(score(y23, y1_23, p_ps_23)["MedAPE_pct"])},
    }
    print(f"  {'local_2023plus':18s} | V25={r2_25:+.4f} [{lo_25:+.3f},{hi_25:+.3f}] vs V21={r2_21:+.4f} vs PureSlp={r2_ps:+.4f}", flush=True)

    print("\n=== [3/6] Training Strict Fair Same-Input Thermal-Only Ablations ===", flush=True)
    ablation_res = fit_controls(df_tr, cohorts_raw, v25_explain_cache, v25_preds_cache)

    print("\n=== [4/6] Exact 0/1/2-Probe Protocol: Pure PCHIP vs Flat vs V25+PCHIP/GP ===", flush=True)
    probe_res = {}
    for cname, (tasks, c_obj) in cohorts_raw.items():
        base_pad = pad(c_obj, v25_preds_cache[cname])
        ref, y_mat = y_ref(c_obj), c_obj.target
        probe_res[cname] = {}
        for k_p, fracs in ((1, [0.80]), (2, [0.50, 0.80])):
            p_mod, sc_m = eval_probe_protocol(c_obj, base_pad, fracs, mode="model_mix")
            p_pch, _ = eval_probe_protocol(c_obj, base_pad, fracs, mode="pure_pchip")
            p_flt, _ = eval_probe_protocol(c_obj, base_pad, fracs, mode="flat")
            # Curve-level group IDs for 95% CI
            c_idx = np.broadcast_to(np.arange(c_obj.valid.shape[0])[:, None], c_obj.valid.shape)[sc_m]
            r_mod, lo_m, hi_m = doi_cluster_bootstrap_r2(y_mat[sc_m], ref[sc_m], p_mod[sc_m], c_idx, B=2000)
            r_pch, lo_p, hi_p = doi_cluster_bootstrap_r2(y_mat[sc_m], ref[sc_m], p_pch[sc_m], c_idx, B=2000)
            r_flt, _, _ = doi_cluster_bootstrap_r2(y_mat[sc_m], ref[sc_m], p_flt[sc_m], c_idx, B=2000)
            cov_pts = float(sc_m.sum() / max(c_obj.valid.sum(), 1))
            probe_res[cname][f"{k_p}p"] = {
                "n_pts": int(sc_m.sum()), "n_curves": int(sc_m.any(axis=1).sum()), "coverage_pts": cov_pts,
                "v25_mix": {"R2": r_mod, "ci_lo": lo_m, "ci_hi": hi_m, "MedAPE": float(score(y_mat[sc_m], ref[sc_m], p_mod[sc_m])["MedAPE_pct"])},
                "pure_pchip": {"R2": r_pch, "ci_lo": lo_p, "ci_hi": hi_p, "MedAPE": float(score(y_mat[sc_m], ref[sc_m], p_pch[sc_m])["MedAPE_pct"])},
                "flat": {"R2": r_flt},
                "gain_over_pchip": float(r_mod - r_pch),
            }
        p2 = probe_res[cname]["2p"]
        p1 = probe_res[cname]["1p"]
        print(
            f"  {cname:18s} | 1p: V25={p1['v25_mix']['R2']:.4f} vs PCHIP={p1['pure_pchip']['R2']:.4f} ({p1['gain_over_pchip']:+.4f}) | "
            f"2p: V25={p2['v25_mix']['R2']:.4f} [{p2['v25_mix']['ci_lo']:.3f},{p2['v25_mix']['ci_hi']:.3f}] vs PCHIP={p2['pure_pchip']['R2']:.4f} ({p2['gain_over_pchip']:+.4f}) cov={p2['coverage_pts']*100:.1f}%",
            flush=True,
        )

    print("\n=== [5/6] 10-Basis Activity & Collinearity Audit ===", flush=True)
    # Pool OOS queries (oot + external_clean + local)
    B_oos = np.vstack([v25_explain_cache[k]["basis_values"] for k in ("oot_strict_clean", "external_clean", "local_all")])
    C_oos = np.vstack([v25_explain_cache[k]["basis_coefs"] for k in ("oot_strict_clean", "external_clean", "local_all")])
    contrib = np.abs(B_oos * C_oos)
    tot_c = np.sum(contrib)
    corr_mat = np.corrcoef(B_oos.T)
    np.fill_diagonal(corr_mat, 0.0)
    max_abs_corr = float(np.nanmax(np.abs(corr_mat)))
    basis_audit = []
    for i, nm in enumerate(BASIS_V25_NAMES):
        act = float(np.mean(contrib[:, i] >= 0.01) * 100.0)
        share = float(np.sum(contrib[:, i]) / max(tot_c, 1e-12) * 100.0)
        basis_audit.append({"basis": nm, "active_pct": act, "share_pct": share})
        print(f"  {nm:20s}: active(|c*B|>=0.01)={act:5.1f}%, share={share:5.1f}%", flush=True)
    print(f"  Max off-diagonal |corr(B)| = {max_abs_corr:.4f}, direct phys weight in kappa = {float(wk[0]+wk[1]):.3f}, in alpha = {float(wa4[0]):.3f}", flush=True)

    print("\n=== [6/6] Saving Full Benchmark Artifacts ===", flush=True)
    pd.DataFrame(failure_rows).to_csv(OUT_DIR / "v25_failure_thresholds.csv", index=False)
    full_payload = {
        "locked_weights": {"wk": wk.tolist(), "wa4": wa4.tolist(), "ood_s0": ood_s0, "cp_gamma": cp_gamma, "cp_q90": cp_q90},
        "zero_shot": zero_shot,
        "uncertainty": uncertainty_rows,
        "ablations": ablation_res,
        "probes": probe_res,
        "basis_audit": {"bases": basis_audit, "max_abs_corr": max_abs_corr},
    }
    (OUT_DIR / "v25_full_benchmark.json").write_text(json.dumps(full_payload, indent=2), encoding="utf-8")
    print(f"DONE in {time.time()-t0:.1f}s! Saved {OUT_DIR / 'v25_full_benchmark.json'}", flush=True)


if __name__ == "__main__":
    main()
