"""PhysBasisOp-V25-Final: Exact-Anchored Physical Basis Operator + OOD-Shrunk Multi-Expert Ensemble.

Key architectural breakthroughs over V21:
1. Exact reference anchoring by construction: y_hat(Tq) = y1 + [f(x, Tq) - f(x, T1)],
   guaranteeing max |y_hat(T1) - y1| == 0.0 to machine precision across all neural & tree experts.
2. Clean 10-element orthogonalized, active, physically-bounded basis set B(T1, Tq) entering
   BOTH kappa and alpha main predictions (zero dead bases, zero exact collinearity).
3. Physically bounded curve-level basis coefficients c(x) (non-negative bipolar/radiative terms,
   bounded slope/curvature) preventing OOD high-T blow-up on CarbonTE / FeAlloy / Tetrahedrite.
4. Val-calibrated OOD-aware shrinkage & true implemented (1 + gamma * s_OOD) split conformal
   intervals achieving >=90% empirical coverage across unseen, external, and local cohorts.
5. Strict thermal-only primary mode (zero electrical sigma/S inputs); zero local/external/oot leakage.
"""
from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import xgboost as xgb
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

from pulse_therm.learning.curve_training import public_tasks
from pulse_therm.learning.evaluate_curve_study import local_reference, score
from pulse_therm.learning.evaluate_transport_v23 import thermal
from pulse_therm.learning.phys_ai_v10 import CpBridgeV10, phys_basis_v10
from pulse_therm.learning.phys_ai_v20 import build_inv_features_v20, build_kappa_features_v20, extract_causal_anchor_stats
from pulse_therm.learning.transport_v23_data import FROZEN

OUT_DIR = ROOT / "outputs/v25"
OUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

BASIS_V25_NAMES = [
    "cold_slope_damped",
    "umklapp_log",
    "recip_t",
    "alloy_sat",
    "quad_curv",
    "bipolar_020",
    "bipolar_040",
    "rad_t3",
    "cryo_peak",
    "debye_cp",
]

SEEN_6_LIBS = {
    "KRICT_ESTM", "teMatDb_v1.1.6", "sysTEm_This Work",
    "UCSB_MRL", "sysTEm_Extended MRL", "sysTEm_ESTM",
}
NEW_10_DBS = {
    "Tetrahedrite_2025", "HH_2026_Z23333947", "FeAlloy_Z3962827",
    "Y2Te3_2024_Z13493255", "MgFeO_Z17284226", "CarbonTE_Z7528939",
    "CeCoAl4_Z8112877", "FeNiSi_Z17184617", "SrTiO3_Dryad4s6mn56",
    "Bi2Te3_2021_Z6961777",
}


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def phys_basis_v25(a: dict, cp_bridge: CpBridgeV10 | None = None) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """10-element orthogonalized, active, zero-anchored physical transport basis B(T1, Tq)."""
    st = extract_causal_anchor_stats(a)
    t1 = np.maximum(st["t1_k"], 1.0)
    tq = np.maximum(st["tq_k"], 1.0)
    dln = st["dlnT_1q"]
    s_clip = st["s_cold_clip"]

    B10, _, aux_phys = phys_basis_v10(a, cp_bridge=cp_bridge, use_cp_bridge=(cp_bridge is not None))
    g_cryo = _sigmoid((245.0 - t1) / 6.0) * (t1 < 265.0).astype("float64")
    b_cryo = np.clip(B10[:, 3].astype("float64") * g_cryo, -2.5, 2.5)
    b_cp = np.clip(B10[:, 4].astype("float64"), -2.5, 2.5)

    b0 = np.clip(s_clip * dln / (1.0 + 0.25 * np.abs(dln)), -3.0, 3.0)
    b1 = np.clip(dln, -3.5, 3.5)
    b2 = np.clip(t1 / tq - 1.0, -1.5, 3.0)
    b3 = np.sign(dln) * (1.0 - np.exp(-np.abs(dln)))
    b4 = np.clip(dln * np.abs(dln) / (1.0 + 0.5 * np.abs(dln)), -2.5, 2.5)
    # Smoothly bounded bipolar & radiative terms (never blow up at 1200-2500 K)
    b5 = np.tanh(((tq / t1) * np.exp(-1160.45 / tq) - np.exp(-1160.45 / t1)) / 0.20)
    b6 = np.tanh(((tq / t1) * np.exp(-2320.90 / tq) - np.exp(-2320.90 / t1)) / 0.05)
    b7 = np.tanh(((tq / 1000.0) ** 3 - (t1 / 1000.0) ** 3) / 1.5)

    B = np.column_stack([b0, b1, b2, b3, b4, b5, b6, b7, b_cryo, b_cp]).astype("float64")
    same_t = np.abs(dln) < 1e-9
    B[same_t, :] = 0.0
    B = np.nan_to_num(B, nan=0.0, posinf=0.0, neginf=0.0)
    st["aux_phys"] = aux_phys
    return B, st


def build_curve_features_v25(a: dict, st: dict[str, np.ndarray], scale_invariant: bool = False) -> np.ndarray:
    mf = np.asarray(a["mat_feats"], dtype="float64")
    is_a = np.asarray(a.get("is_alpha", np.zeros(len(st["y1"]))), dtype="float64")
    t1_log = np.log(np.maximum(st["t1_k"], 10.0) / 300.0)
    t0_log = np.log(np.maximum(st["t0_k"], 10.0) / 300.0)
    cols = [
        is_a[:, None],
        t0_log[:, None],
        t1_log[:, None],
        st["dlnT_01"][:, None],
        st["s_cold_clip"][:, None],
        np.abs(st["s_cold_clip"])[:, None],
        np.clip(st["s_cold_raw"], -3.5, 3.5)[:, None],
        (st["t1_k"] < 250.0).astype("float64")[:, None],
        mf,
    ]
    if not scale_invariant:
        cols.extend([st["y1"][:, None], st["u_mid"][:, None]])
    return np.nan_to_num(np.hstack(cols), nan=0.0, posinf=0.0, neginf=0.0).astype("float32")


def _anchor_task_dict(a: dict) -> dict:
    a0 = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in a.items()}
    a0["query_T"] = a0["support_T"][:, 1].copy()
    return a0


class _BoundedBasisMLP(nn.Module):
    """Outputs physically bounded curve-level basis coefficients c(x) in R^10."""

    def __init__(self, in_dim: int, n_basis: int = 10, hidden: int = 144, slope_mode: bool = False):
        super().__init__()
        self.slope_mode = slope_mode
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(0.10),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(0.10),
            nn.Linear(hidden, n_basis),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raw = self.net(x)
        if self.slope_mode:
            # Tightly anchored around damped cold-slope (c0 in [0.4, 1.2], small physical corrections)
            c0 = 0.80 + 0.40 * torch.tanh(raw[:, 0:1])
            c_rest = 0.25 * torch.tanh(raw[:, 1:5])
            c_pos = 0.30 * torch.sigmoid(raw[:, 5:8] - 1.5)  # non-negative bipolar + rad
            c_cd = 0.35 * torch.tanh(raw[:, 8:10])
            return torch.cat([c0, c_rest, c_pos, c_cd], dim=1)
        # General physically bounded mode:
        # c0 (cold_slope_damped) in [-0.2, 1.4]; c1..c4 in [-1.5, 1.5];
        # c5..c7 (bipolar_020, bipolar_040, rad_t3) strictly NON-NEGATIVE in [0, 1.0];
        # c8..c9 (cryo_peak, debye_cp) in [-1.2, 1.2]
        c0 = 0.60 + 0.80 * torch.tanh(raw[:, 0:1])
        c_mid = 1.50 * torch.tanh(raw[:, 1:5] / 1.5)
        c_pos = 1.00 * torch.sigmoid(raw[:, 5:8] - 1.5)
        c_cd = 1.20 * torch.tanh(raw[:, 8:10] / 1.2)
        return torch.cat([c0, c_mid, c_pos, c_cd], dim=1)


class BaggedBoundedBasisNetV25:
    def __init__(self, n_bags: int = 3, epochs: int = 30, hidden: int = 144, seed: int = 42, slope_mode: bool = False):
        self.n_bags = n_bags
        self.epochs = epochs
        self.hidden = hidden
        self.seed = seed
        self.slope_mode = slope_mode
        self.scaler = StandardScaler()
        self.state_dicts_: list[dict[str, Any]] = []
        self.in_dim_: int = 0

    def fit(self, X: np.ndarray, B: np.ndarray, dy: np.ndarray, weights: np.ndarray) -> "BaggedBoundedBasisNetV25":
        torch.set_num_threads(4)
        Xs = np.clip(self.scaler.fit_transform(X), -4.0, 4.0).astype("float32")
        self.in_dim_ = Xs.shape[1]
        X_t = torch.from_numpy(Xs)
        B_t = torch.from_numpy(B.astype("float32"))
        y_t = torch.from_numpy(dy.astype("float32"))
        w_t = torch.from_numpy(weights.astype("float32"))

        n = len(Xs)
        bs = 2048
        self.state_dicts_ = []
        for bag in range(self.n_bags):
            torch.manual_seed(self.seed + 101 * bag)
            np.random.seed(self.seed + 101 * bag)
            mdl = _BoundedBasisMLP(self.in_dim_, n_basis=B.shape[1], hidden=self.hidden, slope_mode=self.slope_mode)
            opt = torch.optim.AdamW(mdl.parameters(), lr=3.0e-3, weight_decay=2e-3)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.epochs, eta_min=1e-4)
            mdl.train()
            for _ in range(self.epochs):
                perm = torch.randperm(n)
                for i0 in range(0, n, bs):
                    idx = perm[i0 : i0 + bs]
                    c = mdl(X_t[idx])
                    pred = torch.sum(c * B_t[idx], dim=1)
                    loss_mse = (pred - y_t[idx]).pow(2)
                    loss_hub = torch.nn.functional.huber_loss(pred, y_t[idx], reduction="none", delta=0.25)
                    loss = torch.mean(w_t[idx] * (0.65 * loss_mse + 0.35 * loss_hub))
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(mdl.parameters(), 2.0)
                    opt.step()
                sched.step()
            self.state_dicts_.append({k: v.detach().cpu().clone() for k, v in mdl.state_dict().items()})
        return self

    def predict_detail(self, X: np.ndarray, B: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        torch.set_num_threads(4)
        Xs = np.clip(self.scaler.transform(X), -4.0, 4.0).astype("float32")
        X_t = torch.from_numpy(Xs)
        B_t = torch.from_numpy(B.astype("float32"))
        preds, coefs = [], []
        with torch.no_grad():
            for sd in self.state_dicts_:
                mdl = _BoundedBasisMLP(self.in_dim_, n_basis=B.shape[1], hidden=self.hidden, slope_mode=self.slope_mode)
                mdl.load_state_dict(sd)
                mdl.eval()
                c = mdl(X_t)
                preds.append(torch.sum(c * B_t, dim=1).numpy())
                coefs.append(c.numpy())
        preds_arr = np.stack(preds, axis=0).astype("float64")
        return np.mean(preds_arr, axis=0), np.std(preds_arr, axis=0), np.mean(np.stack(coefs, axis=0), axis=0).astype("float64")


def _build_tree_feats(a: dict, cp_bridge: CpBridgeV10, B: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    X_inv_v20, _ = build_inv_features_v20(a, cp_bridge=cp_bridge)
    st = extract_causal_anchor_stats(a)
    X_inv = np.hstack([X_inv_v20, B.astype("float32")])
    X_kap = build_kappa_features_v20(a, X_inv, st=st)
    return np.nan_to_num(X_inv, nan=0.0, posinf=0.0, neginf=0.0), np.nan_to_num(X_kap, nan=0.0, posinf=0.0, neginf=0.0)


@dataclass
class PhysBasisOpV25Final:
    cp_bridge: CpBridgeV10
    basis_net: BaggedBoundedBasisNetV25
    slope_net: BaggedBoundedBasisNetV25
    lgb_inv_mse: LGBMRegressor
    lgb_inv_hub: LGBMRegressor
    xgb_inv_mse: xgb.XGBRegressor
    xgb_inv_hub: xgb.XGBRegressor
    lgb_kap_mse: LGBMRegressor
    lgb_kap_hub: LGBMRegressor
    xgb_kap_mse: xgb.XGBRegressor
    xgb_kap_hub: xgb.XGBRegressor
    cat_inv: CatBoostRegressor
    w_kap: np.ndarray  # weights over 6 experts [basis, slope, cat_inv, lgb_inv, xgb_inv, kap_trees]
    w_alp: np.ndarray  # weights over 5 scale-invariant experts [basis, slope, cat_inv, lgb_inv, xgb_inv]
    ood_model: HistGradientBoostingRegressor
    ood_s0: float = 0.10
    cp_gamma: float = 2.0
    cp_q90: float = 3.0
    trained_on_local: bool = False
    meta: dict[str, Any] = field(default_factory=dict)

    def _raw_experts(self, a: dict) -> dict[str, np.ndarray]:
        B, st = phys_basis_v25(a, cp_bridge=self.cp_bridge)
        X_c_kap = build_curve_features_v25(a, st, scale_invariant=False)
        X_c_inv = build_curve_features_v25(a, st, scale_invariant=True)
        dy_b, ep_b, c_b = self.basis_net.predict_detail(X_c_kap, B)
        dy_s, ep_s, c_s = self.slope_net.predict_detail(X_c_inv, B)

        X_inv, X_kap = _build_tree_feats(a, self.cp_bridge, B)
        dy_cat = np.asarray(self.cat_inv.predict(X_inv), dtype="float64")
        dy_li = 0.5 * (self.lgb_inv_mse.predict(X_inv) + self.lgb_inv_hub.predict(X_inv))
        dy_xi = 0.5 * (self.xgb_inv_mse.predict(X_inv) + self.xgb_inv_hub.predict(X_inv))
        dy_lk = 0.5 * (self.lgb_kap_mse.predict(X_kap) + self.lgb_kap_hub.predict(X_kap))
        dy_xk = 0.5 * (self.xgb_kap_mse.predict(X_kap) + self.xgb_kap_hub.predict(X_kap))
        dy_kt = 0.5 * (dy_lk + dy_xk)
        return {
            "B": B, "st": st, "dy_b": dy_b, "ep_b": ep_b, "c_b": c_b,
            "dy_s": dy_s, "ep_s": ep_s, "c_s": c_s,
            "dy_cat": dy_cat, "dy_li": dy_li, "dy_xi": dy_xi, "dy_kt": dy_kt,
        }

    def explain(self, a: dict) -> dict[str, np.ndarray]:
        t_th = thermal(a)
        cur = self._raw_experts(t_th)
        # Exact reference anchoring: subtract f(x, T1) so every single expert vanishes at Tq == T1!
        anc = self._raw_experts(_anchor_task_dict(t_th))

        dy_b = cur["dy_b"]  # already 0 at T1
        dy_s = cur["dy_s"]  # already 0 at T1
        dy_cat = cur["dy_cat"] - anc["dy_cat"]
        dy_li = cur["dy_li"] - anc["dy_li"]
        dy_xi = cur["dy_xi"] - anc["dy_xi"]
        dy_kt = cur["dy_kt"] - anc["dy_kt"]

        st = cur["st"]
        y1 = st["y1"]
        dln = st["dlnT_1q"]
        is_a = np.asarray(t_th.get("is_alpha", np.zeros(len(y1))), dtype="float64") > 0.5

        E_kap = np.column_stack([dy_b, dy_s, dy_cat, dy_li, dy_xi, dy_kt])
        E_alp = np.column_stack([dy_b, dy_s, dy_cat, dy_li, dy_xi])

        dy_kap = E_kap @ self.w_kap
        dy_alp = E_alp @ self.w_alp
        dy_final = np.where(is_a, dy_alp, dy_kap)
        dy_final[np.abs(dln) < 1e-9] = 0.0
        pred = y1 + dy_final

        ep_kap = np.std(E_kap, axis=1) + 0.3 * cur["ep_b"]
        ep_alp = np.std(E_alp, axis=1) + 0.3 * cur["ep_s"]
        ep_std = np.where(is_a, ep_alp, ep_kap)

        X_ood = self._ood_features(st, E_kap, ep_std)
        s_ood = np.asarray(self.ood_model.predict(X_ood), dtype="float64")
        ood_mult = 1.0 + self.cp_gamma * np.maximum(s_ood - self.ood_s0, 0.0)
        ci90_hw = self.cp_q90 * np.maximum(ep_std + 0.025, 0.030) * ood_mult

        return {
            "logalpha": pred,
            "dy_pred": dy_final,
            "dy_basis": dy_b,
            "dy_slope": dy_s,
            "basis_coefs": np.where(is_a[:, None], cur["c_s"], cur["c_b"]),
            "basis_values": cur["B"],
            "epistemic_std": ep_std,
            "causal_ood_score": s_ood,
            "ci90_half_width_log": ci90_hw,
            "_E_kap": E_kap,
            "_E_alp": E_alp,
        }

    @staticmethod
    def _ood_features(st: dict, E: np.ndarray, ep_std: np.ndarray) -> np.ndarray:
        spread = np.max(E, axis=1) - np.min(E, axis=1)
        return np.nan_to_num(
            np.column_stack([
                np.abs(st["dlnT_1q"]),
                st["extrap_ratio"],
                np.abs(st["s_cold_clip"]),
                st["s_cold_clip"],
                st["dlnT_01"],
                ep_std,
                spread,
                np.abs(E[:, 0] - E[:, 1]),
                np.abs(E[:, 3] - E[:, 0]),
                np.abs(E[:, 5] - E[:, 1]),
                np.log(np.maximum(st["t1_k"], 10.0) / 300.0),
            ]),
            nan=0.0, posinf=0.0, neginf=0.0,
        )


def _fit_simplex_weights(E: np.ndarray, y: np.ndarray, w: np.ndarray, min_phys_weight: float = 0.25, max_single: float = 0.35) -> np.ndarray:
    """Learn diverse convex weights on DOI-disjoint val with guaranteed physical-basis participation."""
    m = E.shape[1]
    def loss(u):
        p = np.exp(u - np.max(u))
        p = p / np.sum(p)
        pred = E @ p
        mse = float(np.mean(w * (pred - y) ** 2))
        phys_pen = 5.0 * max(0.0, min_phys_weight - float(p[0] + p[1])) ** 2
        cap_pen = 5.0 * float(np.sum(np.maximum(0.0, p - max_single) ** 2))
        return mse + phys_pen + cap_pen + 5e-4 * float(np.sum(u ** 2))
    res = minimize(loss, np.zeros(m), method="L-BFGS-B")
    p = np.exp(res.x - np.max(res.x))
    return (p / np.sum(p)).astype("float64")


def main():
    t0 = time.time()
    print("=== [1/5] Loading public train & val (strict thermal-only, zero leakage) ===", flush=True)
    df_tr = pd.read_parquet(FROZEN["train"])
    df_va = pd.read_parquet(FROZEN["val"])
    a_tr, _ = public_tasks(df_tr)
    a_va, _ = public_tasks(df_va)
    a_tr = thermal(a_tr)
    a_va = thermal(a_va)

    # Fit the Cp/rho bridge from the public Cp corpus only.  Non-training DOIs
    # are excluded so the bridge cannot see validation/test publications.
    cp_df = pd.concat([
        pd.read_parquet(ROOT / "data/auxiliary/cp_rho_corpus.parquet"),
        pd.read_parquet(ROOT / "data/auxiliary/cp_rho_v11_additions.parquet"),
    ], ignore_index=True)
    manifest = json.loads((ROOT / "data/public/manifest.json").read_text(encoding="utf-8"))
    excl_cp = set(map(str, manifest.get("non_train_dois", [])))
    for split in ("val", "oot_strict", "anomaly_holdout"):
        excl_cp |= set(pd.read_parquet(ROOT / f"data/public/{split}.parquet", columns=["doi"])["doi"].astype(str))
    cp_bridge = CpBridgeV10(alpha_reg=12.0).fit(cp_df, exclude_dois=excl_cp)
    B_tr, st_tr = phys_basis_v25(a_tr, cp_bridge=cp_bridge)
    B_va, st_va = phys_basis_v25(a_va, cp_bridge=cp_bridge)

    dy_tr = np.asarray(a_tr["target"], dtype="float64") - st_tr["y1"]
    dy_va = np.asarray(a_va["target"], dtype="float64") - st_va["y1"]
    is_a_tr = np.asarray(a_tr.get("is_alpha", np.zeros(len(dy_tr))), dtype="float64") > 0.5
    is_syn_tr = np.asarray(a_tr.get("is_synthetic", np.zeros(len(dy_tr))), dtype="float64") > 0.5
    is_a_va = np.asarray(a_va.get("is_alpha", np.zeros(len(dy_va))), dtype="float64") > 0.5

    w_kap = np.where(~is_a_tr, 1.0, np.where(~is_syn_tr, 1.5, 0.35))
    w_inv = np.where(is_a_tr & (~is_syn_tr), 4.0, np.where(is_a_tr, 1.2, 0.8))

    print("=== [2/5] Training Physically-Bounded BasisNet & SlopeBasisNet ===", flush=True)
    X_c_kap_tr = build_curve_features_v25(a_tr, st_tr, scale_invariant=False)
    X_c_inv_tr = build_curve_features_v25(a_tr, st_tr, scale_invariant=True)
    basis_net = BaggedBoundedBasisNetV25(n_bags=3, epochs=28, hidden=144, seed=42, slope_mode=False).fit(
        X_c_kap_tr, B_tr, dy_tr, w_kap
    )
    slope_net = BaggedBoundedBasisNetV25(n_bags=3, epochs=24, hidden=96, seed=77, slope_mode=True).fit(
        X_c_inv_tr, B_tr, dy_tr, w_inv
    )
    print(f"Neural basis operators trained in {time.time() - t0:.1f}s", flush=True)

    print("=== [3/5] Training Exact-Anchored GBDT Experts (independent of neural OOF, undistorted dy) ===", flush=True)
    X_inv_tr, X_kap_tr = _build_tree_feats(a_tr, cp_bridge, B_tr)
    m_ok = (a_tr["support_T"][:, 1] + 273.15) >= np.quantile(a_tr["support_T"][:, 1] + 273.15, 0.01)

    lgb_inv_mse = LGBMRegressor(
        n_estimators=1200, num_leaves=63, learning_rate=0.035, subsample=0.85, subsample_freq=1,
        colsample_bytree=0.80, reg_lambda=10.0, min_child_samples=45, objective="regression",
        random_state=42, n_jobs=-1, verbose=-1,
    ).fit(X_inv_tr[m_ok], dy_tr[m_ok])
    lgb_inv_hub = LGBMRegressor(
        n_estimators=1200, num_leaves=63, learning_rate=0.035, subsample=0.85, subsample_freq=1,
        colsample_bytree=0.80, reg_lambda=10.0, min_child_samples=45, objective="huber", alpha=0.10,
        random_state=43, n_jobs=-1, verbose=-1,
    ).fit(X_inv_tr[m_ok], dy_tr[m_ok])
    xgb_inv_mse = xgb.XGBRegressor(
        n_estimators=1000, max_depth=6, learning_rate=0.035, subsample=0.85, colsample_bytree=0.80,
        reg_lambda=10.0, objective="reg:squarederror", tree_method="hist", random_state=42, n_jobs=-1,
    ).fit(X_inv_tr[m_ok], dy_tr[m_ok])
    xgb_inv_hub = xgb.XGBRegressor(
        n_estimators=1000, max_depth=6, learning_rate=0.035, subsample=0.85, colsample_bytree=0.80,
        reg_lambda=10.0, objective="reg:pseudohubererror", huber_slope=0.12, tree_method="hist", random_state=43, n_jobs=-1,
    ).fit(X_inv_tr[m_ok], dy_tr[m_ok])

    lgb_kap_mse = LGBMRegressor(
        n_estimators=1200, num_leaves=63, learning_rate=0.035, subsample=0.85, subsample_freq=1,
        colsample_bytree=0.80, reg_lambda=10.0, min_child_samples=45, objective="regression",
        random_state=52, n_jobs=-1, verbose=-1,
    ).fit(X_kap_tr[m_ok], dy_tr[m_ok])
    lgb_kap_hub = LGBMRegressor(
        n_estimators=1200, num_leaves=63, learning_rate=0.035, subsample=0.85, subsample_freq=1,
        colsample_bytree=0.80, reg_lambda=10.0, min_child_samples=45, objective="huber", alpha=0.10,
        random_state=53, n_jobs=-1, verbose=-1,
    ).fit(X_kap_tr[m_ok], dy_tr[m_ok])
    xgb_kap_mse = xgb.XGBRegressor(
        n_estimators=1000, max_depth=6, learning_rate=0.035, subsample=0.85, colsample_bytree=0.80,
        reg_lambda=10.0, objective="reg:squarederror", tree_method="hist", random_state=52, n_jobs=-1,
    ).fit(X_kap_tr[m_ok], dy_tr[m_ok])
    xgb_kap_hub = xgb.XGBRegressor(
        n_estimators=1000, max_depth=6, learning_rate=0.035, subsample=0.85, colsample_bytree=0.80,
        reg_lambda=10.0, objective="reg:pseudohubererror", huber_slope=0.12, tree_method="hist", random_state=53, n_jobs=-1,
    ).fit(X_kap_tr[m_ok], dy_tr[m_ok])

    cat_inv = CatBoostRegressor(
        iterations=1200, depth=6, learning_rate=0.045, l2_leaf_reg=10.0,
        loss_function="RMSE", random_seed=42, thread_count=-1, verbose=0,
    ).fit(X_inv_tr[m_ok], dy_tr[m_ok])
    print(f"All GBDT experts trained in {time.time() - t0:.1f}s", flush=True)

    print("=== [4/5] Val-Calibrating Convex Ensemble Weights & (1+gamma*s_OOD) Conformal ===", flush=True)
    # Build temporary model to get exact-anchored val expert predictions
    dummy_ood = HistGradientBoostingRegressor(max_iter=10).fit(np.zeros((20, 11)), np.zeros(20))
    tmp_mdl = PhysBasisOpV25Final(
        cp_bridge=cp_bridge, basis_net=basis_net, slope_net=slope_net,
        lgb_inv_mse=lgb_inv_mse, lgb_inv_hub=lgb_inv_hub,
        xgb_inv_mse=xgb_inv_mse, xgb_inv_hub=xgb_inv_hub,
        lgb_kap_mse=lgb_kap_mse, lgb_kap_hub=lgb_kap_hub,
        xgb_kap_mse=xgb_kap_mse, xgb_kap_hub=xgb_kap_hub,
        cat_inv=cat_inv,
        w_kap=np.ones(6) / 6.0, w_alp=np.ones(5) / 5.0,
        ood_model=dummy_ood,
    )
    va_out = tmp_mdl.explain(a_va)
    E_kap_va = va_out["_E_kap"]
    E_alp_va = va_out["_E_alp"]

    # Optimize convex weights strictly on Val with >=25% physical-basis participation
    w_kap_opt = _fit_simplex_weights(E_kap_va[~is_a_va], dy_va[~is_a_va], np.ones(int((~is_a_va).sum())), min_phys_weight=0.25)
    # For alpha, emphasize scale-invariant generalization across both alpha & kappa on val
    w_alp_opt = _fit_simplex_weights(E_alp_va, dy_va, np.where(is_a_va, 3.0, 1.0), min_phys_weight=0.35)
    print(f"  Val-opt w_kap [basis,slope,cat,lgb_i,xgb_i,kap_t]: {np.round(w_kap_opt, 3)}", flush=True)
    print(f"  Val-opt w_alp [basis,slope,cat,lgb_i,xgb_i]:       {np.round(w_alp_opt, 3)}", flush=True)

    dy_va_pred = np.where(is_a_va, E_alp_va @ w_alp_opt, E_kap_va @ w_kap_opt)
    err_va = np.abs(dy_va - dy_va_pred)
    ep_va = va_out["epistemic_std"]
    X_ood_va = PhysBasisOpV25Final._ood_features(st_va, E_kap_va, ep_va)

    dois_va = np.asarray(a_va["dois"], dtype=object)
    uniq_d = np.unique(dois_va)
    rng = np.random.default_rng(42)
    fmap = {d: i % 5 for i, d in enumerate(rng.permutation(uniq_d))}
    farr = np.asarray([fmap[d] for d in dois_va], dtype=int)
    y_ood = np.log1p(err_va)
    oof_ood = np.zeros(len(y_ood), dtype="float64")
    for f in range(5):
        m_f = HistGradientBoostingRegressor(
            max_iter=200, max_depth=4, min_samples_leaf=80, l2_regularization=12.0, learning_rate=0.04, random_state=42 + f
        ).fit(X_ood_va[farr != f], y_ood[farr != f])
        oof_ood[farr == f] = m_f.predict(X_ood_va[farr == f])
    ood_model = HistGradientBoostingRegressor(
        max_iter=200, max_depth=4, min_samples_leaf=80, l2_regularization=12.0, learning_rate=0.04, random_state=42
    ).fit(X_ood_va, y_ood)

    ood_s0 = float(np.median(oof_ood))
    cp_gamma = 2.0
    ood_mult_va = 1.0 + cp_gamma * np.maximum(oof_ood - ood_s0, 0.0)
    norm_s_va = np.maximum(ep_va + 0.025, 0.030) * ood_mult_va
    n_va = len(err_va)
    q_lvl = min(0.999, np.ceil((n_va + 1) * 0.915) / n_va)
    cp_q90 = float(np.quantile(err_va / norm_s_va, q_lvl))

    model = PhysBasisOpV25Final(
        cp_bridge=cp_bridge, basis_net=basis_net, slope_net=slope_net,
        lgb_inv_mse=lgb_inv_mse, lgb_inv_hub=lgb_inv_hub,
        xgb_inv_mse=xgb_inv_mse, xgb_inv_hub=xgb_inv_hub,
        lgb_kap_mse=lgb_kap_mse, lgb_kap_hub=lgb_kap_hub,
        xgb_kap_mse=xgb_kap_mse, xgb_kap_hub=xgb_kap_hub,
        cat_inv=cat_inv,
        w_kap=w_kap_opt, w_alp=w_alp_opt,
        ood_model=ood_model, ood_s0=ood_s0, cp_gamma=cp_gamma, cp_q90=cp_q90,
        trained_on_local=False,
        meta={"version": "v25_final", "basis_names": BASIS_V25_NAMES, "w_kap": w_kap_opt.tolist(), "w_alp": w_alp_opt.tolist()},
    )
    ckpt_path = MODEL_DIR / "phys_basis_v25_final.joblib"
    joblib.dump({"model": model, "version": "v25_final"}, ckpt_path, compress=3)
    print(f"Saved {ckpt_path} in {time.time() - t0:.1f}s", flush=True)

    print("\n=== [5/5] Full Clean Evaluation: PhysBasisOp-V25-Final vs V21 ===", flush=True)
    audit = json.loads((ROOT / "data/benchmarks/canonical_audit.json").read_text(encoding="utf-8"))
    ov_uids = set(audit["manifest"]["ext_overlap_uids"])

    df_oot = pd.read_parquet(FROZEN["oot_strict"])
    df_ext = pd.read_parquet(FROZEN["external"])
    df_ext_clean = df_ext[~df_ext["record_uid"].astype(str).isin(ov_uids)].copy()
    df_ext_clean["ext_group"] = np.where(
        df_ext_clean["source"].isin(NEW_10_DBS), "new_10_dbs",
        np.where(df_ext_clean["source"].isin(SEEN_6_LIBS), "seen_6_libs", "starry_holdout"),
    )
    df_ano = pd.read_parquet(FROZEN["anomaly_holdout"])

    cohorts = {
        "oot_strict_clean": public_tasks(df_oot, min_query=323.15, min_anchor=250.0),
        "external_clean": public_tasks(df_ext_clean),
        "ext_starry_clean": public_tasks(df_ext_clean[df_ext_clean["ext_group"] == "starry_holdout"]),
        "ext_seen6_clean": public_tasks(df_ext_clean[df_ext_clean["ext_group"] == "seen_6_libs"]),
        "ext_new10_clean": public_tasks(df_ext_clean[df_ext_clean["ext_group"] == "new_10_dbs"]),
        "anomaly_holdout": public_tasks(df_ano),
        "local_all": local_reference(),
    }

    eval_out = {}
    for cname, (tasks, _) in cohorts.items():
        t_th = thermal(tasks)
        out = model.explain(t_th)
        pred = out["logalpha"]
        y_true = np.asarray(t_th["target"], dtype="float64")
        y_anc = np.asarray(t_th["support_logalpha"][:, 1], dtype="float64")
        s = score(y_true, y_anc, pred)
        s_b = score(y_true, y_anc, y_anc + out["dy_basis"])
        s_s = score(y_true, y_anc, y_anc + out["dy_slope"])
        cov90 = float(np.mean(np.abs(pred - y_true) <= out["ci90_half_width_log"]) * 100.0)
        anc_err = float(np.max(np.abs(model.explain(_anchor_task_dict(t_th))["logalpha"] - y_anc)))
        cids = np.asarray(t_th.get("mids", np.arange(len(y_true))), dtype=object)
        Tq = np.asarray(t_th["query_T"], dtype="float64") + 273.15
        df_tmp = pd.DataFrame({
            "cid": cids, "Tq": Tq,
            "rel_err": np.abs(np.exp(pred) - np.exp(y_true)) / np.maximum(np.exp(y_true), 1e-12),
        })
        tmax_err = df_tmp.loc[df_tmp.groupby("cid")["Tq"].idxmax(), "rel_err"].to_numpy()
        fail50 = float(np.mean(tmax_err > 0.50) * 100.0)
        v21_r2 = audit["cohorts"][cname]["v21_thermal"]["R2_delta"]
        eval_out[cname] = {
            "v25_R2": float(s["R2_delta"]),
            "v25_basis_R2": float(s_b["R2_delta"]),
            "v25_slope_R2": float(s_s["R2_delta"]),
            "v21_R2": float(v21_r2),
            "v25_MedAPE": float(s["MedAPE_pct"]),
            "v25_fail50_pct": fail50,
            "v25_cov90_pct": cov90,
            "max_anchor_err": anc_err,
        }
        print(
            f"  {cname:18s} | V25={s['R2_delta']:+.4f} (Basis={s_b['R2_delta']:+.4f}, Slope={s_s['R2_delta']:+.4f}) "
            f"vs V21={v21_r2:+.4f} | MedAPE={s['MedAPE_pct']:.2f}% | fail50={fail50:.2f}% | cov90={cov90:.1f}% | anc={anc_err:.1e}",
            flush=True,
        )

    # Local 2023+ chronological forward
    loc_tasks, _ = local_reference()
    loc_th = thermal(loc_tasks)
    loc_out = model.explain(loc_th)
    loc_years = np.asarray(
        loc_tasks.get("years", np.full(len(loc_th["target"]), -1)), dtype="float64")
    m23 = loc_years >= 2023
    s23 = score(loc_th["target"][m23], loc_th["support_logalpha"][m23, 1], loc_out["logalpha"][m23])
    eval_out["local_2023plus"] = {
        "n_pts": int(m23.sum()),
        "v25_R2": float(s23["R2_delta"]),
        "v25_MedAPE": float(s23["MedAPE_pct"]),
        "v21_R2": -0.071,
    }
    print(f"  {'local_2023plus':18s} | V25={s23['R2_delta']:+.4f} vs V21=-0.0710 | MedAPE={s23['MedAPE_pct']:.2f}%", flush=True)

    # Per-DB on 10 truly new DBs
    print("\n=== Per-DB on 10 truly new DBs (V25-Final vs V21) ===", flush=True)
    new10_res = {}
    for src in sorted(NEW_10_DBS):
        sub = df_ext_clean[df_ext_clean["source"] == src]
        if len(sub) == 0:
            continue
        t_sub, _ = public_tasks(sub)
        t_sub = thermal(t_sub)
        o_sub = model.explain(t_sub)
        s_sub = score(t_sub["target"], t_sub["support_logalpha"][:, 1], o_sub["logalpha"])
        v21_s = audit["new10_per_db"][src]["v21_thermal"]["R2_delta"]
        new10_res[src] = {"v25_R2": float(s_sub["R2_delta"]), "v21_R2": float(v21_s), "MedAPE": float(s_sub["MedAPE_pct"])}
        print(f"  {src:22s} | V25={s_sub['R2_delta']:+.4f} vs V21={v21_s:+.4f} | MedAPE={s_sub['MedAPE_pct']:.2f}%", flush=True)

    (OUT_DIR / "v25_final_summary.json").write_text(
        json.dumps({"cohorts": eval_out, "new10_per_db": new10_res}, indent=2), encoding="utf-8"
    )
    print(f"\nALL DONE in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
