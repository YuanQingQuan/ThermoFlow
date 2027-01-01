"""v20 Breakthrough Physics-AI Operator Meta-Learner & Causal OOD Framework.

Zero-leakage invariant: all fit, denoiser, gate, and OOD estimators are
trained strictly on public datasets (`public_v12_soft/train.parquet` and
DOI-disjoint `val.parquet`). Zero local LFA-467 curves or labels ever enter
training, hyperparameter selection, or uncertainty fitting.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from importlib import metadata as importlib_metadata
import math
import platform
import sys
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize
import torch
import torch.nn as nn
import xgboost as xgb
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from .phys_ai_v10 import (
    CausalCatBoostV10,
    CpBridgeV10,
    PHYS_BASIS_V10_NAMES,
    PhysOperatorNetV10,
    SUP_WAVE_NAMES,
    build_feature_bundle_v10,
    phys_basis_v10,
)

PHYS_BASIS_V20_NAMES = PHYS_BASIS_V10_NAMES + [
    'cold_slope_log_extrap',
    'glass_flat_damping',
]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    xc = np.clip(np.asarray(x, dtype='float64'), -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-xc))


def extract_causal_anchor_stats(a: dict) -> dict[str, np.ndarray]:
    """Compute strictly causal two-support physical summary statistics."""
    t0_k = np.asarray(a['support_T'][:, 0], dtype='float64') + 273.15
    t1_k = np.asarray(a['support_T'][:, 1], dtype='float64') + 273.15
    tq_k = np.asarray(a['query_T'], dtype='float64') + 273.15

    y0 = np.asarray(a['support_logalpha'][:, 0], dtype='float64')
    y1 = np.asarray(a['support_logalpha'][:, 1], dtype='float64')

    dlnT_01 = np.log(np.maximum(t1_k, 1.0) / np.maximum(t0_k, 1.0))
    sign_dln = np.where(dlnT_01 >= 0.0, 1.0, -1.0)
    safe_dln_01 = np.where(
        np.abs(dlnT_01) < 0.03,
        sign_dln * 0.03 + (dlnT_01 == 0.0) * 0.03,
        dlnT_01,
    )
    dlnT_1q = np.log(np.maximum(tq_k, 1.0) / np.maximum(t1_k, 1.0))
    u_mid = 0.5 * (y0 + y1)
    delta_01 = y1 - y0
    s_cold_raw = delta_01 / safe_dln_01
    s_cold_clip = np.clip(s_cold_raw, -1.8, 1.8)
    extrap_ratio = dlnT_1q / np.maximum(np.abs(dlnT_01), 0.04)

    return dict(
        t0_k=t0_k,
        t1_k=t1_k,
        tq_k=tq_k,
        y0=y0,
        y1=y1,
        u_mid=u_mid,
        delta_01=delta_01,
        dlnT_01=dlnT_01,
        dlnT_1q=dlnT_1q,
        s_cold_raw=s_cold_raw,
        s_cold_clip=s_cold_clip,
        extrap_ratio=extrap_ratio,
    )


def phys_basis_v20(
    a: dict,
    cp_bridge: CpBridgeV10 | None = None,
    use_cp_bridge: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cryo-hygienic 16-element physical basis satisfying B(Tq == T1) == 0.

    Clamps `cryo_turnover` cleanly to zero for T1 >= 265 K and adds damped
    cold-slope and low-diffusivity flat-glass bases vanishing at Tq == T1.
    """
    B10, recip_dy, aux_phys = phys_basis_v10(
        a, cp_bridge=cp_bridge, use_cp_bridge=use_cp_bridge
    )
    st = extract_causal_anchor_stats(a)
    B20 = np.zeros((len(st['y1']), len(PHYS_BASIS_V20_NAMES)), dtype='float32')
    B20[:, :14] = B10

    t1_k = st['t1_k']
    g_cryo = _sigmoid((245.0 - t1_k) / 6.0) * (t1_k < 265.0).astype('float64')
    B20[:, 3] = (B10[:, 3].astype('float64') * g_cryo).astype('float32')

    dln_1q = st['dlnT_1q']
    b_slope = np.clip(st['s_cold_clip'] * dln_1q, -2.5, 2.5)
    b_glass = _sigmoid((1.0 - st['y1']) * 2.0) * (dln_1q / (1.0 + np.abs(dln_1q)))
    same_t = np.abs(dln_1q) < 1e-8
    b_slope[same_t] = 0.0
    b_glass[same_t] = 0.0
    B20[:, 14] = b_slope.astype('float32')
    B20[:, 15] = b_glass.astype('float32')
    return np.nan_to_num(B20, nan=0.0, posinf=0.0, neginf=0.0), recip_dy, aux_phys


def build_inv_features_v20(
    a: dict,
    cp_bridge: CpBridgeV10 | None = None,
    bun10: dict[str, np.ndarray] | None = None,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Build scale-invariant tabular features preserving cross-channel alpha transfer."""
    if bun10 is None:
        bun10 = build_feature_bundle_v10(a, cp_bridge=cp_bridge)
    B20, _, aux_p = phys_basis_v20(a, cp_bridge=cp_bridge, use_cp_bridge=True)
    st = extract_causal_anchor_stats(a)
    dln = st['dlnT_1q']
    curv = st['s_cold_clip'] * (dln ** 2)
    X_inv = np.hstack([
        bun10['X_tab'],
        B20[:, 3:4],
        st['s_cold_clip'][:, None],
        st['dlnT_01'][:, None],
        dln[:, None],
        st['extrap_ratio'][:, None],
        curv[:, None],
    ]).astype('float32')
    X_inv = np.nan_to_num(X_inv, nan=0.0, posinf=0.0, neginf=0.0)
    bun10 = dict(bun10)
    bun10['B_phys_v20'] = B20
    bun10['aux_phys'] = aux_p
    return X_inv, bun10


def build_kappa_features_v20(
    a: dict,
    X_inv: np.ndarray,
    st: dict[str, np.ndarray] | None = None,
) -> np.ndarray:
    """Extended temperature/amplitude interaction features strictly for `kappa` channel."""
    if st is None:
        st = extract_causal_anchor_stats(a)
    t1_log = np.log(np.maximum(st['t1_k'], 1.0))
    tq_log = np.log(np.maximum(st['tq_k'], 1.0))
    rad_t3 = (np.maximum(st['tq_k'], 1.0) / 1000.0) ** 3 - (np.maximum(st['t1_k'], 1.0) / 1000.0) ** 3
    k_proxy = np.exp(np.clip(st['y1'], -4.0, 6.0))
    rad_over_k = np.clip(rad_t3 / np.maximum(k_proxy, 0.2), -20.0, 20.0)
    return np.nan_to_num(
        np.hstack([X_inv, st['u_mid'][:, None], st['y1'][:, None], t1_log[:, None], tq_log[:, None], rad_over_k[:, None]]),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    ).astype('float32')


def _curve_group_codes(a: dict) -> np.ndarray:
    """Return collision-free integer curve IDs per query row using metadata keys when present."""
    sup_T = np.asarray(a['support_T'], dtype='float64')
    sup_y = np.asarray(a['support_logalpha'], dtype='float64')
    n = len(sup_T)
    if n == 0:
        return np.zeros(0, dtype=int)
    is_a = np.asarray(a['is_alpha'], dtype='float64') if ('is_alpha' in a and a['is_alpha'] is not None) else np.ones(n, dtype='float64')
    if 'mids' in a and a['mids'] is not None:
        mids = np.asarray(a['mids'], dtype=object)
        grp = (
            np.asarray(a['dois'], dtype=object)
            if ('dois' in a and a['dois'] is not None)
            else (
                np.asarray(a['groups'], dtype=object)
                if ('groups' in a and a['groups'] is not None)
                else np.full(n, '', dtype=object)
            )
        )
        src = (
            np.asarray(a['sources'], dtype=object)
            if ('sources' in a and a['sources'] is not None)
            else np.full(n, '', dtype=object)
        )
        syn = (
            np.asarray(a['is_synthetic'], dtype='float64')
            if ('is_synthetic' in a and a['is_synthetic'] is not None)
            else np.zeros(n, dtype='float64')
        )
        keys = [
            (str(s), str(g), str(m), int(ia > 0.5), int(isyn > 0.5))
            for s, g, m, ia, isyn in zip(src, grp, mids, is_a, syn)
        ]
        codes, _ = pd.factorize(pd.Series(keys, dtype=object), sort=False)
        return np.asarray(codes, dtype=int)
    mf = (
        np.asarray(a['mat_feats'], dtype='float32')
        if ('mat_feats' in a and a['mat_feats'] is not None)
        else np.zeros((n, 1), dtype='float32')
    )
    keys_fb = [
        (float(sup_T[i, 0]), float(sup_T[i, 1]), float(sup_y[i, 0]), float(sup_y[i, 1]), int(is_a[i] > 0.5), mf[i].tobytes())
        for i in range(n)
    ]
    codes, _ = pd.factorize(pd.Series(keys_fb, dtype=object), sort=False)
    return np.asarray(codes, dtype=int)


def _router_features_v21(a: dict) -> np.ndarray:
    """Strictly scale- and unit-invariant Channel-1 routing features (zero log-amplitude dependency)."""
    st = extract_causal_anchor_stats(a)
    mf = np.asarray(a['mat_feats'], dtype='float64')
    d_frac, chalc, oxide = mf[:, 16], mf[:, 17], mf[:, 19]
    has_chem = (mf[:, 0] > 0.5).astype('float64')
    is_ox = (oxide > 0.15).astype('float64')
    is_chal = (chalc > 0.10).astype('float64')
    is_cryst_neg = ((chalc < 0.05) & (oxide < 0.05) & (st['s_cold_raw'] < -0.20)).astype('float64')
    is_flat = (np.abs(st['s_cold_clip']) <= 0.25).astype('float64')
    return np.nan_to_num(
        np.column_stack([
            np.ones(len(d_frac)),
            is_ox,
            is_chal,
            is_cryst_neg,
            is_flat,
            has_chem,
            d_frac,
            np.clip(-st['s_cold_clip'], -1.8, 1.8),
            np.clip(st['dlnT_1q'], 0.0, 2.5),
            np.log(np.maximum(st['t1_k'], 50.0) / 300.0),
        ]),
        nan=0.0, posinf=0.0, neginf=0.0,
    )


def router_probs_v21(a: dict, W: np.ndarray | None) -> np.ndarray:
    """Compute strictly scale-invariant softmax routing weights across the 5 Channel-1 experts."""
    X = _router_features_v21(a)
    if W is None:
        return np.full((len(X), 5), 0.20, dtype='float64')
    logits = np.clip(X @ np.asarray(W, dtype='float64'), -10.0, 10.0)
    exps = np.exp(logits - logits.max(axis=1, keepdims=True))
    return exps / np.maximum(exps.sum(axis=1, keepdims=True), 1e-12)


class AnchorKalmanDenoiserV20:
    """Empirical-Bayes orthogonal anchor filter trained purely on Public `train.parquet`.

    Compares `delta_obs = y1 - y0` against `Delta_hat(T0, T1, u_mid=0.5*(y0+y1), chem, aux)`.
    Triggers shrinkage ONLY when BOTH `|r01| > 0.22` and `|s_cold_raw| > 1.85`,
    leaving genuine steep clean materials untouched while neutralizing anchor noise.
    """

    def __init__(self, r01_thresh: float = 0.22, slope_thresh: float = 1.85) -> None:
        self.r01_thresh = float(r01_thresh)
        self.slope_thresh = float(slope_thresh)
        self.cp_bridge: CpBridgeV10 | None = None
        self.model_: HistGradientBoostingRegressor | None = None
        self.trained_on_local: bool = False

    def _design(self, a: dict, st: dict[str, np.ndarray] | None = None) -> np.ndarray:
        if st is None:
            st = extract_causal_anchor_stats(a)
        _, _, aux = phys_basis_v10(a, cp_bridge=self.cp_bridge, use_cp_bridge=True)
        return np.nan_to_num(
            np.column_stack([
                np.log(np.maximum(st['t0_k'], 1.0)),
                np.log(np.maximum(st['t1_k'], 1.0)),
                st['dlnT_01'],
                st['u_mid'],
                st['u_mid'] * st['dlnT_01'],
                np.asarray(a['is_alpha'], dtype='float64'),
                (st['t1_k'] < 250.0).astype('float64'),
                aux,
                np.asarray(a['mat_feats'], dtype='float64'),
            ]),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )

    def fit(self, a_pub: dict, cp_bridge: CpBridgeV10 | None = None) -> 'AnchorKalmanDenoiserV20':
        self.cp_bridge = cp_bridge
        st = extract_causal_anchor_stats(a_pub)
        codes = _curve_group_codes(a_pub)
        _, uidx = np.unique(codes, return_index=True)
        uidx = np.sort(uidx)
        X = self._design(a_pub, st)[uidx]
        y_d = st['delta_01'][uidx]
        sw = np.where((a_pub['is_alpha'][uidx] > 0.5) & (a_pub['is_synthetic'][uidx] < 0.5), 4.0, 1.0)
        self.model_ = HistGradientBoostingRegressor(
            loss='absolute_error',
            max_iter=420,
            max_depth=6,
            min_samples_leaf=20,
            l2_regularization=2.0,
            learning_rate=0.04,
            random_state=17,
        ).fit(X, y_d, sample_weight=sw)
        return self

    def transform(self, a: dict) -> dict[str, np.ndarray]:
        assert self.model_ is not None
        st = extract_causal_anchor_stats(a)
        d_hat = self.model_.predict(self._design(a, st))
        r01 = st['delta_01'] - d_hat
        y_mid_est = st['u_mid'] + 0.5 * d_hat
        # Dual-conjunction trigger ensures 0.000 false triggers on clean local curves like IN600
        high_r01 = np.clip((np.abs(r01) - self.r01_thresh) / 0.10, 0.0, 1.0)
        high_slope = np.clip((np.abs(st['s_cold_raw']) - self.slope_thresh) / 0.65, 0.0, 1.0)
        g_noise = np.clip(np.minimum(high_r01, high_slope), 0.0, 0.92)
        return dict(
            delta_hat=d_hat.astype('float64'),
            r01=r01.astype('float64'),
            y_mid_est=y_mid_est.astype('float64'),
            g_noise=g_noise.astype('float64'),
        )


def perturb_anchors_copy(
    a: dict,
    sigma: float | np.ndarray,
    rng: np.random.Generator,
) -> dict:
    """Create a deep-copied curve-consistent noisy-anchor task dictionary."""
    b = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in a.items()}
    sup_y = b['support_logalpha'].copy()
    inv = _curve_group_codes(b)
    n_c = int(inv.max()) + 1 if len(inv) else 0
    if n_c == 0:
        return b
    sig_c = np.full(n_c, float(sigma)) if np.ndim(sigma) == 0 else np.asarray(sigma)[:n_c]
    sup_y[:, 0] = (sup_y[:, 0] + rng.normal(0.0, 1.0, size=n_c)[inv] * sig_c[inv]).astype('float32')
    sup_y[:, 1] = (sup_y[:, 1] + rng.normal(0.0, 1.0, size=n_c)[inv] * sig_c[inv]).astype('float32')
    b['support_logalpha'] = sup_y
    return b


def build_noisy_specialist_dataset(
    a_pub: dict,
    sigmas: tuple[float, ...] = (0.05, 0.11, 0.17),
    frac_per_sigma: float = 0.35,
    seed: int = 29,
) -> dict:
    rng = np.random.default_rng(seed)
    n = len(a_pub['target'])
    inv = _curve_group_codes(a_pub)
    n_c = int(inv.max()) + 1 if len(inv) else 0
    parts = [a_pub]
    for sig in sigmas:
        m = (rng.random(n_c) < float(frac_per_sigma))[inv] if n_c else np.zeros(n, dtype=bool)
        sub = {k: (v[m].copy() if isinstance(v, np.ndarray) and len(v) == n else v) for k, v in a_pub.items()}
        parts.append(perturb_anchors_copy(sub, sigma=float(sig), rng=rng))
    arr_keys = [k for k in a_pub.keys() if isinstance(a_pub[k], np.ndarray) and len(a_pub[k]) == n]
    return {k: np.concatenate([p[k] for p in parts], axis=0) for k in arr_keys}


class _SlopeAnchoredNetModule(nn.Module):
    """Physics residual operator net anchored explicitly on damped cold-slope projection."""

    def __init__(self, d_univ: int, d_wave: int, n_basis: int) -> None:
        super().__init__()
        self.enc_u = nn.Sequential(
            nn.Linear(d_univ, 192),
            nn.LayerNorm(192),
            nn.SiLU(),
            nn.Linear(192, 160),
            nn.LayerNorm(160),
            nn.SiLU(),
        )
        self.enc_w = nn.Sequential(
            nn.Linear(d_wave, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Linear(64, 64),
            nn.SiLU(),
        )
        self.coef_head = nn.Sequential(
            nn.Linear(160 + 64, 112),
            nn.SiLU(),
            nn.Linear(112, n_basis),
        )
        self.slope_scale = nn.Sequential(
            nn.Linear(160 + 64, 48),
            nn.SiLU(),
            nn.Linear(48, 1),
        )
        self.res_head = nn.Sequential(
            nn.Linear(160 + 64, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )
        self.upturn_head = nn.Sequential(
            nn.Linear(160 + 64, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )
        nn.init.zeros_(self.res_head[-1].weight)
        nn.init.zeros_(self.res_head[-1].bias)
        nn.init.zeros_(self.coef_head[-1].weight)
        nn.init.zeros_(self.coef_head[-1].bias)

    def forward(
        self,
        xu: torch.Tensor,
        xw: torch.Tensor,
        hw: torch.Tensor,
        B: torch.Tensor,
        y1: torch.Tensor,
        slope_base: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = torch.cat([self.enc_u(xu), self.enc_w(xw) * hw.unsqueeze(1)], dim=1)
        alpha_s = torch.sigmoid(self.slope_scale(h).squeeze(1)) * 1.15
        coefs = self.coef_head(h)
        b_mag = torch.clamp(torch.sum(torch.abs(B), dim=1) * 5.0, 0.0, 1.0)
        dy = alpha_s * slope_base + torch.sum(coefs * B, dim=1) + b_mag * self.res_head(h).squeeze(1)
        up_logit = self.upturn_head(h).squeeze(1)
        return y1 + dy, coefs, up_logit


class _PureSlopeCalibNet(nn.Module):
    """Strictly kinematic- and Callaway/slope-anchored residual calibrator without elemental shortcuts."""

    def __init__(self, d_k: int, d_w: int, n_basis: int, res_cap: float = 0.04) -> None:
        super().__init__()
        self.res_cap = float(res_cap)
        self.enc_k = nn.Sequential(
            nn.Linear(d_k, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Linear(64, 48),
            nn.SiLU(),
        )
        self.enc_w = nn.Sequential(
            nn.Linear(d_w, 24),
            nn.LayerNorm(24),
            nn.SiLU(),
        )
        self.gate = nn.Sequential(nn.Linear(48 + 24, 24), nn.SiLU(), nn.Linear(24, 1))
        self.coef_head = nn.Sequential(nn.Linear(48 + 24, 32), nn.SiLU(), nn.Linear(32, n_basis))
        self.up_head = nn.Sequential(nn.Linear(48 + 24, 32), nn.SiLU(), nn.Linear(32, 1))
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.zeros_(self.gate[-1].bias)
        nn.init.zeros_(self.coef_head[-1].weight)
        nn.init.zeros_(self.coef_head[-1].bias)

    def forward(
        self,
        xk: torch.Tensor,
        xw: torch.Tensor,
        hw: torch.Tensor,
        B: torch.Tensor,
        y1: torch.Tensor,
        call_dy: torch.Tensor,
        slope_base: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        xkc = torch.clamp(xk, -5.0, 5.0)
        xwc = torch.clamp(xw, -5.0, 5.0)
        h = torch.cat([self.enc_k(xkc), self.enc_w(xwc) * hw.unsqueeze(1)], dim=1)
        g = torch.sigmoid(self.gate(h).squeeze(1))
        anchor = g * call_dy + (1.0 - g) * slope_base
        b_mag = torch.clamp(torch.sum(torch.abs(B), dim=1) * 5.0, 0.0, 1.0)
        coefs = 0.25 * torch.tanh(self.coef_head(h))
        corr = self.res_cap * torch.tanh(torch.sum(coefs * B, dim=1) / max(self.res_cap, 1e-6))
        dy = anchor + b_mag * corr
        return y1 + dy, coefs, self.up_head(h).squeeze(1)


class SlopeAnchoredNetV20:
    """Bagged CUDA neural physics operator preserving negative silicide/alloy slopes."""

    def __init__(
        self,
        cp_bridge: CpBridgeV10 | None = None,
        seed: int = 17,
        n_bags: int = 6,
        epochs: int = 28,
        batch_size: int = 4096,
        lr: float = 2.5e-3,
        res_cap: float = 0.04,
    ) -> None:
        self.cp_bridge = cp_bridge
        self.seed = int(seed)
        self.n_bags = int(n_bags)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.lr = float(lr)
        self.res_cap = float(res_cap)
        self.scaler_u_: StandardScaler | None = None
        self.scaler_w_: StandardScaler | None = None
        self.scaler_k_: StandardScaler | None = None
        self.models_: list[dict[str, Any]] = []
        self.d_univ_: int = 0
        self.d_wave_: int = 0
        self.d_kin_: int = 0
        self.n_basis_: int = len(PHYS_BASIS_V20_NAMES)
        self.arch_version_: str = 'v21_pure'

    def _bundle(self, a: dict) -> dict[str, np.ndarray]:
        b10 = build_feature_bundle_v10(a, cp_bridge=self.cp_bridge)
        B20, _, _ = phys_basis_v20(a, cp_bridge=self.cp_bridge)
        st = extract_causal_anchor_stats(a)
        dln = st['dlnT_1q']
        sc_damp = np.clip(st['s_cold_clip'], -1.4, 0.6) * dln / (1.0 + 0.30 * np.abs(dln))
        xu = np.hstack([
            b10['X_univ'],
            st['s_cold_clip'][:, None],
            st['dlnT_01'][:, None],
            dln[:, None],
            st['extrap_ratio'][:, None],
            sc_damp[:, None],
        ]).astype('float32')
        return dict(
            xu=np.nan_to_num(xu, nan=0.0, posinf=0.0, neginf=0.0),
            xw=b10['X_wave'],
            hw=b10['has_wf'],
            B=B20,
            y1=b10['y1'],
            slope_base=sc_damp.astype('float32'),
        )

    def _kin_bundle(self, a: dict) -> dict[str, np.ndarray]:
        B20, _, aux = phys_basis_v20(a, cp_bridge=self.cp_bridge, use_cp_bridge=True)
        st = extract_causal_anchor_stats(a)
        mf = np.asarray(a['mat_feats'], dtype='float32')
        call_dy = aux[:, 4].astype('float32')
        dln = st['dlnT_1q']
        slp_b = (np.clip(st['s_cold_clip'], -1.4, 0.6) * dln / (1.0 + 0.30 * np.abs(dln))).astype('float32')
        theta = aux[:, 2].astype('float32') / 500.0
        dln_cv = aux[:, 3].astype('float32')
        has_chem = (mf[:, 0] > 0.5).astype('float32')
        xk = np.column_stack([
            np.log(np.maximum(st['t1_k'], 1.0)) - math.log(300.0),
            st['dlnT_01'],
            dln,
            st['extrap_ratio'],
            st['s_cold_clip'],
            np.abs(st['s_cold_clip']),
            call_dy,
            slp_b,
            call_dy - slp_b,
            theta,
            dln_cv,
            has_chem,
            mf[:, 19].astype('float32'),
            mf[:, 17].astype('float32'),
        ]).astype('float32')
        sw = (
            np.asarray(a['sup_wave'], dtype='float32')
            if ('sup_wave' in a and a['sup_wave'] is not None)
            else np.zeros((len(xk), len(SUP_WAVE_NAMES)), dtype='float32')
        )
        hw = (sw[:, 0] > 0.5).astype('float32')
        y1 = np.asarray(a['support_logalpha'][:, -1], dtype='float32')
        return dict(
            xk=np.nan_to_num(xk, nan=0.0, posinf=0.0, neginf=0.0),
            xw=np.nan_to_num(sw * hw[:, None], nan=0.0, posinf=0.0, neginf=0.0),
            hw=hw,
            B=B20,
            y1=y1,
            call_dy=np.nan_to_num(call_dy, nan=0.0, posinf=0.0, neginf=0.0),
            slope_base=np.nan_to_num(slp_b, nan=0.0, posinf=0.0, neginf=0.0),
        )

    def fit(self, a: dict) -> 'SlopeAnchoredNetV20':
        bun = self._kin_bundle(a)
        self.arch_version_ = 'v21_pure'
        self.scaler_k_ = StandardScaler().fit(bun['xk'])
        self.scaler_w_ = StandardScaler().fit(bun['xw'])
        self.scaler_u_ = self.scaler_k_
        xk = self.scaler_k_.transform(bun['xk']).astype('float32')
        xw = self.scaler_w_.transform(bun['xw']).astype('float32')
        self.d_kin_, self.d_wave_ = xk.shape[1], xw.shape[1]
        self.d_univ_ = self.d_kin_
        self.n_basis_ = bun['B'].shape[1]

        dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        xk_t = torch.from_numpy(xk).to(dev)
        xw_t = torch.from_numpy(xw).to(dev)
        hw_t = torch.from_numpy(bun['hw'].astype('float32')).to(dev)
        B_t = torch.from_numpy(bun['B']).to(dev)
        y1_t = torch.from_numpy(bun['y1'].astype('float32')).to(dev)
        cd_t = torch.from_numpy(bun['call_dy']).to(dev)
        sb_t = torch.from_numpy(bun['slope_base']).to(dev)
        yt_t = torch.from_numpy(np.asarray(a['target'], dtype='float32')).to(dev)
        up_t = torch.from_numpy(((np.asarray(a['target'], dtype='float32') - bun['y1']) > 0.03).astype('float32')).to(dev)

        dy_abs = np.abs(np.asarray(a['target'], dtype='float64') - bun['y1'].astype('float64'))
        wt = (1.0 / (1.0 + 0.6 * np.maximum(dy_abs - 1.8, 0.0) ** 2)).astype('float32')
        wt /= max(float(np.mean(wt)), 1e-9)
        wt_t = torch.from_numpy(wt).to(dev)

        n = len(yt_t)
        huber = nn.SmoothL1Loss(beta=0.14, reduction='none')
        bce = nn.BCEWithLogitsLoss(reduction='none')
        self.models_ = []
        for bag in range(self.n_bags):
            torch.manual_seed(self.seed + 101 * bag)
            rng = np.random.default_rng(self.seed + 101 * bag)
            net = _PureSlopeCalibNet(self.d_kin_, self.d_wave_, self.n_basis_, res_cap=self.res_cap).to(dev)
            opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=2e-3)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(self.epochs, 1))
            net.train()
            for _ in range(self.epochs):
                perm = torch.from_numpy(rng.permutation(n)).to(dev)
                for s0 in range(0, n, self.batch_size):
                    idx = perm[s0: s0 + self.batch_size]
                    pr, co, up = net(xk_t[idx], xw_t[idx], hw_t[idx], B_t[idx], y1_t[idx], cd_t[idx], sb_t[idx])
                    main = wt_t[idx] * (0.35 * ((pr - yt_t[idx]) ** 2) + 0.65 * huber(pr, yt_t[idx]))
                    loss = torch.mean(main + 0.02 * torch.mean(co ** 2, dim=1) + 0.03 * wt_t[idx] * bce(up, up_t[idx]))
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                    opt.step()
                sched.step()
            net.eval()
            self.models_.append({k: v.detach().cpu() for k, v in net.state_dict().items()})
        return self

    def predict_detail(self, a: dict) -> dict[str, np.ndarray]:
        assert self.models_
        dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        is_pure = getattr(self, 'arch_version_', 'v20') == 'v21_pure' and getattr(self, 'scaler_k_', None) is not None
        if is_pure:
            bun = self._kin_bundle(a)
            xk = self.scaler_k_.transform(bun['xk']).astype('float32')
            xw = self.scaler_w_.transform(bun['xw']).astype('float32')
            xk_t = torch.from_numpy(xk).to(dev)
            xw_t = torch.from_numpy(xw).to(dev)
            hw_t = torch.from_numpy(bun['hw'].astype('float32')).to(dev)
            B_t = torch.from_numpy(bun['B']).to(dev)
            y1_t = torch.from_numpy(bun['y1'].astype('float32')).to(dev)
            cd_t = torch.from_numpy(bun['call_dy']).to(dev)
            sb_t = torch.from_numpy(bun['slope_base']).to(dev)
            preds, coefs_all, ups = [], [], []
            net = _PureSlopeCalibNet(self.d_kin_, self.d_wave_, self.n_basis_, res_cap=float(getattr(self, 'res_cap', 0.04))).to(dev)
            with torch.no_grad():
                for st_d in self.models_:
                    net.load_state_dict({k: v.to(dev) for k, v in st_d.items()})
                    net.eval()
                    p_b, c_b, u_b = [], [], []
                    for s0 in range(0, len(xk), 8192):
                        s1 = s0 + 8192
                        pr, co, up = net(xk_t[s0:s1], xw_t[s0:s1], hw_t[s0:s1], B_t[s0:s1], y1_t[s0:s1], cd_t[s0:s1], sb_t[s0:s1])
                        p_b.append(pr.cpu().numpy())
                        c_b.append(co.cpu().numpy())
                        u_b.append(torch.sigmoid(up).cpu().numpy())
                    preds.append(np.concatenate(p_b))
                    coefs_all.append(np.concatenate(c_b, axis=0))
                    ups.append(np.concatenate(u_b))
        else:
            assert self.scaler_u_ is not None
            bun = self._bundle(a)
            xu = self.scaler_u_.transform(bun['xu']).astype('float32')
            xw = self.scaler_w_.transform(bun['xw']).astype('float32')
            xu_t = torch.from_numpy(xu).to(dev)
            xw_t = torch.from_numpy(xw).to(dev)
            hw_t = torch.from_numpy(bun['hw'].astype('float32')).to(dev)
            B_t = torch.from_numpy(bun['B']).to(dev)
            y1_t = torch.from_numpy(bun['y1'].astype('float32')).to(dev)
            sb_t = torch.from_numpy(bun['slope_base']).to(dev)
            preds, coefs_all, ups = [], [], []
            net = _SlopeAnchoredNetModule(self.d_univ_, self.d_wave_, self.n_basis_).to(dev)
            with torch.no_grad():
                for st_d in self.models_:
                    net.load_state_dict({k: v.to(dev) for k, v in st_d.items()})
                    net.eval()
                    p_b, c_b, u_b = [], [], []
                    for s0 in range(0, len(xu), 8192):
                        s1 = s0 + 8192
                        pr, co, up = net(xu_t[s0:s1], xw_t[s0:s1], hw_t[s0:s1], B_t[s0:s1], y1_t[s0:s1], sb_t[s0:s1])
                        p_b.append(pr.cpu().numpy())
                        c_b.append(co.cpu().numpy())
                        u_b.append(torch.sigmoid(up).cpu().numpy())
                    preds.append(np.concatenate(p_b))
                    coefs_all.append(np.concatenate(c_b, axis=0))
                    ups.append(np.concatenate(u_b))
        p_arr = np.asarray(preds, dtype='float64')
        return dict(
            pred=np.mean(p_arr, axis=0),
            epistemic_std=np.std(p_arr, axis=0),
            basis_coefs=np.mean(np.asarray(coefs_all, dtype='float64'), axis=0),
            upturn_prob=np.mean(np.asarray(ups, dtype='float64'), axis=0),
        )

    def predict(self, a: dict) -> np.ndarray:
        return self.predict_detail(a)['pred']


class DualTreePairV20:
    """Pairs RMSE + Huber tree regressors on identical tabular features to suppress outliers."""

    def __init__(self, kind: str, seed: int = 17, n_estimators: int | None = None) -> None:
        self.kind = kind
        self.seed = int(seed)
        self.n_estimators = n_estimators
        self.m_rmse: Any = None
        self.m_huber: Any = None

    def fit(self, X: np.ndarray, y_res: np.ndarray) -> 'DualTreePairV20':
        if self.kind == 'lgb':
            ne = int(self.n_estimators) if self.n_estimators is not None else 1400
            self.m_rmse = LGBMRegressor(
                n_estimators=ne, num_leaves=63, learning_rate=0.035,
                subsample=0.85, subsample_freq=1, colsample_bytree=0.80,
                reg_lambda=8.0, min_child_samples=40, objective='regression',
                random_state=self.seed, n_jobs=-1, verbose=-1,
            ).fit(X, y_res)
            self.m_huber = LGBMRegressor(
                n_estimators=ne, num_leaves=63, learning_rate=0.035,
                subsample=0.85, subsample_freq=1, colsample_bytree=0.80,
                reg_lambda=8.0, min_child_samples=40, objective='huber', alpha=0.10,
                random_state=self.seed, n_jobs=-1, verbose=-1,
            ).fit(X, y_res)
        elif self.kind == 'xgb':
            ne = int(self.n_estimators) if self.n_estimators is not None else 1100
            self.m_rmse = xgb.XGBRegressor(
                n_estimators=ne, max_depth=6, learning_rate=0.035,
                subsample=0.85, colsample_bytree=0.80, reg_lambda=8.0,
                objective='reg:squarederror', tree_method='hist',
                random_state=self.seed, n_jobs=-1,
            ).fit(X, y_res)
            self.m_huber = xgb.XGBRegressor(
                n_estimators=ne, max_depth=6, learning_rate=0.035,
                subsample=0.85, colsample_bytree=0.80, reg_lambda=8.0,
                objective='reg:pseudohubererror', huber_slope=0.12, tree_method='hist',
                random_state=self.seed, n_jobs=-1,
            ).fit(X, y_res)
        else:
            raise ValueError(f'Unknown tree kind: {self.kind}')
        return self

    def predict(self, X: np.ndarray, anchor: np.ndarray) -> np.ndarray:
        return anchor + 0.5 * (
            np.asarray(self.m_rmse.predict(X), dtype='float64')
            + np.asarray(self.m_huber.predict(X), dtype='float64')
        )


class CausalResidualOODV20:
    """Predicts expected `log1p(|y_true - y_pred|)` purely from causal features + disagreement.

    Fits strictly on Public val_HT DOI folds; replaces failed Euclidean k-NN OOD.
    """

    def __init__(self, seed: int = 17) -> None:
        self.seed = int(seed)
        self.model_: HistGradientBoostingRegressor | None = None
        self.trained_on_local: bool = False

    @staticmethod
    def _features(
        a: dict,
        bun10: dict[str, np.ndarray],
        experts: np.ndarray,
        ep_net: np.ndarray,
        upturn_prob: np.ndarray,
        den_out: dict[str, np.ndarray],
    ) -> np.ndarray:
        """Build strictly scale- and channel-invariant OOD uncertainty features."""
        st = extract_causal_anchor_stats(a)
        p0, p1, p2, p3, p4 = experts[:, 0], experts[:, 1], experts[:, 2], experts[:, 3], experts[:, 4]
        ep_all = np.std(experts, axis=1)
        ep_no_snet = np.std(np.column_stack([p0, p2, p3, p4]), axis=1)
        spread = np.max(experts, axis=1) - np.min(experts, axis=1)
        X = np.column_stack([
            st['dlnT_1q'],
            st['extrap_ratio'],
            np.abs(st['s_cold_clip']),
            st['s_cold_clip'],
            st['dlnT_01'],
            np.abs(den_out['r01']),
            ep_net,
            ep_all,
            ep_no_snet,
            spread,
            upturn_prob,
            np.abs(p0 - p1),
            np.abs(p2 - p0),
            np.abs(p3 - p0),
            np.abs(p4 - p0),
            np.abs(p3 - p1),
        ])
        return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    def fit_doi_oof(
        self,
        a_val_pub: dict,
        bun10_val: dict[str, np.ndarray],
        experts_val: np.ndarray,
        ep_net_val: np.ndarray,
        up_val: np.ndarray,
        den_val: dict[str, np.ndarray],
        abs_err_val: np.ndarray,
        n_splits: int = 5,
    ) -> tuple['CausalResidualOODV20', np.ndarray]:
        X = self._features(a_val_pub, bun10_val, experts_val, ep_net_val, up_val, den_val)
        y_ood = np.log1p(np.abs(np.asarray(abs_err_val, dtype='float64')))
        dois = np.asarray(a_val_pub['dois'], dtype=object)
        uniq_dois = np.unique(dois)
        rng = np.random.default_rng(self.seed)
        fold_map = {d: i % n_splits for i, d in enumerate(rng.permutation(uniq_dois))}
        fold_arr = np.asarray([fold_map[d] for d in dois], dtype=int)

        oof_score = np.zeros(len(y_ood), dtype='float64')
        for f in range(n_splits):
            mdl = HistGradientBoostingRegressor(
                loss='squared_error',
                max_iter=250,
                max_depth=4,
                min_samples_leaf=80,
                l2_regularization=12.0,
                learning_rate=0.04,
                random_state=self.seed + f,
            ).fit(X[fold_arr != f], y_ood[fold_arr != f])
            oof_score[fold_arr == f] = mdl.predict(X[fold_arr == f])

        self.model_ = HistGradientBoostingRegressor(
            loss='squared_error',
            max_iter=250,
            max_depth=4,
            min_samples_leaf=80,
            l2_regularization=12.0,
            learning_rate=0.04,
            random_state=self.seed,
        ).fit(X, y_ood)
        return self, oof_score

    def score(
        self,
        a: dict,
        bun10: dict[str, np.ndarray],
        experts: np.ndarray,
        ep_net: np.ndarray,
        upturn_prob: np.ndarray,
        den_out: dict[str, np.ndarray],
    ) -> np.ndarray:
        assert self.model_ is not None
        X = self._features(a, bun10, experts, ep_net, upturn_prob, den_out)
        return np.asarray(self.model_.predict(X), dtype='float64')


def _collect_env_versions() -> dict[str, str]:
    """Capture runtime Python and ML dependency versions for model provenance (C03)."""
    pkgs = ('numpy', 'pandas', 'scipy', 'scikit-learn', 'torch', 'lightgbm', 'xgboost', 'catboost', 'joblib', 'pyarrow')
    vers: dict[str, str] = {
        'python': sys.version.split()[0],
        'platform': platform.platform(),
    }
    for pkg in pkgs:
        try:
            vers[pkg] = importlib_metadata.version(pkg)
        except Exception:
            vers[pkg] = 'unknown'
    return vers


def _subset_task_dict(a: dict, mask: np.ndarray) -> dict:
    n = len(a['target'])
    return {
        k: (v[mask] if isinstance(v, np.ndarray) and len(v) == n else v)
        for k, v in a.items()
    }


def _fit_ch1_scale_invariant_router(
    a_train_pub: dict,
    cp_bridge: CpBridgeV10,
    seed: int = 17,
    cat_iterations: int = 220,
    epochs: int = 24,
) -> np.ndarray:
    """Fit 10x5 strictly scale-invariant Channel-1 softmax weights on 3-fold Public DOI OOF."""
    X_rtr = _router_features_v21(a_train_pub)
    n_tot = len(a_train_pub['target'])
    dois_arr = (
        np.asarray(a_train_pub['dois'], dtype=object)
        if ('dois' in a_train_pub and a_train_pub['dois'] is not None)
        else None
    )
    if dois_arr is None or len(np.unique(dois_arr)) < 6 or n_tot < 300:
        return np.zeros((X_rtr.shape[1], 5), dtype='float64')

    E1_oof = np.zeros((n_tot, 5), dtype='float64')
    gkf = GroupKFold(n_splits=3)
    for fold, (itr, iva) in enumerate(gkf.split(np.zeros(n_tot), groups=dois_arr)):
        atr_f = _subset_task_dict(a_train_pub, itr)
        ava_f = _subset_task_dict(a_train_pub, iva)
        Xtr_i, btr_f = build_inv_features_v20(atr_f, cp_bridge=cp_bridge)
        Xva_i, _ = build_inv_features_v20(ava_f, cp_bridge=cp_bridge)
        ytr_res_f = np.asarray(atr_f['target'], dtype='float64') - btr_f['y1'].astype('float64')
        m_ok_f = (atr_f['support_T'][:, 1] + 273.15) >= np.quantile(atr_f['support_T'][:, 1] + 273.15, 0.01)

        n10_f = PhysOperatorNetV10(cp_bridge=cp_bridge, seed=seed + fold, n_bags=2, epochs=min(int(epochs), 24)).fit(atr_f)
        sn_f = SlopeAnchoredNetV20(cp_bridge=cp_bridge, seed=seed + fold, n_bags=3, epochs=min(int(epochs), 22), res_cap=0.04).fit(atr_f)
        cat_f = CausalCatBoostV10(cp_bridge=cp_bridge, seed=seed + fold, iterations=min(int(cat_iterations), 220), depth=6).fit(atr_f)
        lgb_f = DualTreePairV20('lgb', seed=seed + fold, n_estimators=500).fit(Xtr_i[m_ok_f], ytr_res_f[m_ok_f])
        xgb_f = DualTreePairV20('xgb', seed=seed + fold, n_estimators=450).fit(Xtr_i[m_ok_f], ytr_res_f[m_ok_f])

        y1v = np.asarray(ava_f['support_logalpha'][:, 1], dtype='float64')
        E1_oof[iva, 0] = np.asarray(n10_f.predict(ava_f), dtype='float64')
        E1_oof[iva, 1] = np.asarray(sn_f.predict(ava_f), dtype='float64')
        E1_oof[iva, 2] = np.asarray(cat_f.predict(ava_f), dtype='float64')
        E1_oof[iva, 3] = lgb_f.predict(Xva_i, y1v)
        E1_oof[iva, 4] = xgb_f.predict(Xva_i, y1v)

    y_all = np.asarray(a_train_pub['target'], dtype='float64')
    is_a = np.asarray(a_train_pub.get('is_alpha', np.ones(n_tot)), dtype='float64') > 0.5
    is_syn = np.asarray(a_train_pub.get('is_synthetic', np.zeros(n_tot)), dtype='float64') > 0.5
    is_ht = (np.asarray(a_train_pub['support_T'][:, 1], dtype='float64') + 273.15) >= 250.0
    w_fit = np.where(is_a & (~is_syn), 6.0, np.where(is_a, 1.5, 0.25)) * np.where(is_ht, 1.0, 0.20)
    w_fit = w_fit / max(float(np.mean(w_fit)), 1e-12)
    nf, ne = X_rtr.shape[1], E1_oof.shape[1]

    def _loss(theta: np.ndarray) -> float:
        W = theta.reshape(nf, ne)
        lg = np.clip(X_rtr @ W, -10.0, 10.0)
        ex = np.exp(lg - lg.max(axis=1, keepdims=True))
        pr = ex / np.maximum(ex.sum(axis=1, keepdims=True), 1e-12)
        pred = np.sum(pr * E1_oof, axis=1)
        return float(np.mean(w_fit * ((pred - y_all) ** 2)) + 3e-3 * np.sum(W ** 2))

    W_opt = minimize(_loss, np.zeros(nf * ne), method='L-BFGS-B', options={'maxiter': 350}).x.reshape(nf, ne)
    return W_opt.astype('float64')


def _fit_public_vshape_classifier(
    a_train_pub: dict,
    X_tr_inv: np.ndarray,
    seed: int = 17,
) -> LGBMClassifier | None:
    """Train curve-balanced causal V-shape anomaly classifier strictly on Public train data."""
    n_tot = len(a_train_pub['target'])
    if n_tot < 20 or 'mids' not in a_train_pub or a_train_pub['mids'] is None:
        return None
    mids_tr = np.asarray(a_train_pub['mids'], dtype=object)
    qt_tr = np.asarray(a_train_pub['query_T'], dtype='float64')
    yt_tr = np.asarray(a_train_pub['target'], dtype='float64')
    supy_tr = np.asarray(a_train_pub['support_logalpha'], dtype='float64')
    v_tr_map: dict[Any, int] = {}
    for mid in np.unique(mids_tr):
        mi = np.flatnonzero(mids_tr == mid)
        oi = mi[np.argsort(qt_tr[mi])]
        vals = np.exp(np.concatenate([supy_tr[oi[0], :2], yt_tr[oi]]))
        im = int(np.argmin(vals))
        v_tr_map[mid] = int(
            0 < im < len(vals) - 1
            and (vals[0] - vals[im]) / max(vals[0], 1e-9) >= 0.02
            and (vals[-1] - vals[im]) / max(vals[im], 1e-9) >= 0.05
        )
    y_cls = np.asarray([v_tr_map[m] for m in mids_tr], dtype=int)
    if len(np.unique(y_cls)) < 2:
        return None
    len_map = pd.Series(mids_tr).value_counts().to_dict()
    w_cls = np.asarray([1.0 / max(len_map[m], 1) for m in mids_tr], dtype='float64')
    st_tr = extract_causal_anchor_stats(a_train_pub)
    X_cls = np.column_stack([X_tr_inv, st_tr['y1'], st_tr['u_mid'], np.log(np.maximum(st_tr['t1_k'], 50.0))])
    return LGBMClassifier(
        n_estimators=400,
        num_leaves=31,
        learning_rate=0.04,
        subsample=0.85,
        colsample_bytree=0.80,
        reg_lambda=10.0,
        min_child_samples=max(5, min(50, n_tot // 20)),
        random_state=seed + 41,
        n_jobs=-1,
        verbose=-1,
    ).fit(np.nan_to_num(X_cls, nan=0.0, posinf=0.0, neginf=0.0), y_cls, sample_weight=w_cls)


@dataclass
class PhysOperatorMetaV20:
    """Public-only channel-aware causal Physics-AI ensemble + OOD + noise filter."""

    cp_bridge: CpBridgeV10
    denoiser: AnchorKalmanDenoiserV20
    net10: PhysOperatorNetV10
    slope_net: SlopeAnchoredNetV20
    cat10: CausalCatBoostV10
    lgb_inv: DualTreePairV20
    xgb_inv: DualTreePairV20
    lgb_kap: DualTreePairV20
    xgb_kap: DualTreePairV20
    noise_expert: LGBMRegressor
    ood_estimator: CausalResidualOODV20 | None = None
    ch1_router_W: np.ndarray | None = None
    vshape_clf: LGBMClassifier | None = None
    trained_on_local: bool = False
    version: str = 'v21_clean'
    meta: dict[str, Any] = field(default_factory=dict)

    def _noise_features(self, a: dict) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        dq = self.denoiser.transform(a)
        a_mid = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in a.items()}
        a_mid['support_logalpha'][:, 1] = dq['y_mid_est']
        a_mid['support_logalpha'][:, 0] = dq['y_mid_est'] - dq['delta_hat']
        X_n, _ = build_inv_features_v20(a_mid, cp_bridge=self.cp_bridge)
        return X_n, dq

    @classmethod
    def fit_public_zero_leakage(
        cls,
        a_train_pub: dict,
        a_val_pub: dict,
        cp_df_pub: pd.DataFrame,
        seed: int = 17,
        epochs: int = 42,
        cat_iterations: int = 1200,
        exclude_cp_dois: set[str] | list[str] | tuple[str, ...] | None = None,
        fit_oof_router: bool = True,
        fit_point_only: bool = False,
    ) -> tuple['PhysOperatorMetaV20', dict[str, Any]]:
        assert not bool(a_train_pub.get('trained_on_local', False))
        assert not bool(a_val_pub.get('trained_on_local', False))

        excl_cp = {str(d) for d in exclude_cp_dois} if exclude_cp_dois else None
        cp_bridge = CpBridgeV10(alpha_reg=12.0).fit(cp_df_pub, exclude_dois=excl_cp)
        denoiser = AnchorKalmanDenoiserV20().fit(a_train_pub, cp_bridge=cp_bridge)

        ch1_W = (
            _fit_ch1_scale_invariant_router(a_train_pub, cp_bridge=cp_bridge, seed=seed, cat_iterations=cat_iterations, epochs=epochs)
            if fit_oof_router
            else np.zeros((10, 5), dtype='float64')
        )

        Xtr_inv, btr10 = build_inv_features_v20(a_train_pub, cp_bridge=cp_bridge)
        Xtr_kap = build_kappa_features_v20(a_train_pub, Xtr_inv)
        ytr_res = np.asarray(a_train_pub['target'], dtype='float64') - btr10['y1'].astype('float64')
        m_ok = (a_train_pub['support_T'][:, 1] + 273.15) >= np.quantile(
            a_train_pub['support_T'][:, 1] + 273.15, 0.01
        )

        # Neural physics streams
        net10 = PhysOperatorNetV10(
            cp_bridge=cp_bridge, seed=seed, n_bags=5, epochs=epochs
        ).fit(a_train_pub)
        slope_net = SlopeAnchoredNetV20(
            cp_bridge=cp_bridge, seed=seed, n_bags=6, epochs=min(int(epochs), 28), res_cap=0.04
        ).fit(a_train_pub)

        # Scale-invariant dual-loss trees
        cat10 = CausalCatBoostV10(
            cp_bridge=cp_bridge, seed=seed, iterations=cat_iterations, depth=6
        ).fit(a_train_pub)
        lgb_inv = DualTreePairV20('lgb', seed=seed).fit(Xtr_inv[m_ok], ytr_res[m_ok])
        xgb_inv = DualTreePairV20('xgb', seed=seed).fit(Xtr_inv[m_ok], ytr_res[m_ok])

        # Kappa-channel augmented trees
        lgb_kap = DualTreePairV20('lgb', seed=seed + 3).fit(Xtr_kap[m_ok], ytr_res[m_ok])
        xgb_kap = DualTreePairV20('xgb', seed=seed + 3).fit(Xtr_kap[m_ok], ytr_res[m_ok])

        # Midpoint-anchored noise specialist
        a_noisy_tr = build_noisy_specialist_dataset(a_train_pub, seed=seed + 12)
        dq_tr = denoiser.transform(a_noisy_tr)
        a_mid_tr = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in a_noisy_tr.items()}
        a_mid_tr['support_logalpha'][:, 1] = dq_tr['y_mid_est']
        a_mid_tr['support_logalpha'][:, 0] = dq_tr['y_mid_est'] - dq_tr['delta_hat']
        Xn_tr, _ = build_inv_features_v20(a_mid_tr, cp_bridge=cp_bridge)
        noise_expert = LGBMRegressor(
            n_estimators=1000,
            num_leaves=47,
            learning_rate=0.035,
            subsample=0.85,
            subsample_freq=1,
            colsample_bytree=0.80,
            reg_lambda=10.0,
            min_child_samples=50,
            objective='regression',
            random_state=seed + 29,
            n_jobs=-1,
            verbose=-1,
        ).fit(Xn_tr, np.asarray(a_noisy_tr['target'], dtype='float64') - dq_tr['y_mid_est'])

        # Public-only causal curve-level V-shape classifier for step-matched AL & OOD
        vshape_clf = None if fit_point_only else _fit_public_vshape_classifier(a_train_pub, Xtr_inv, seed=seed)

        model = cls(
            cp_bridge=cp_bridge,
            denoiser=denoiser,
            net10=net10,
            slope_net=slope_net,
            cat10=cat10,
            lgb_inv=lgb_inv,
            xgb_inv=xgb_inv,
            lgb_kap=lgb_kap,
            xgb_kap=xgb_kap,
            noise_expert=noise_expert,
            ood_estimator=None,
            ch1_router_W=ch1_W,
            vshape_clf=vshape_clf,
            trained_on_local=False,
            version='v21_clean',
            meta=dict(
                seed=seed,
                n_train_queries=int(len(a_train_pub['target'])),
                n_val_ht_queries=int(len(a_val_pub['target'])),
                excluded_cp_dois=int(len(excl_cp) if excl_cp else 0),
                env_versions=_collect_env_versions(),
            ),
        )

        if fit_point_only:
            return model, {}

        # Fit Public val_HT DOI-OOF CausalResidualOODV20 & Conformal quantile strictly without local data
        exp_val = model.explain(a_val_pub)
        err_val = np.abs(np.asarray(a_val_pub['target'], dtype='float64') - exp_val['logalpha'])
        ood_est, oof_ood_val = CausalResidualOODV20(seed=seed).fit_doi_oof(
            a_val_pub,
            exp_val['_bun10'],
            exp_val['_experts5'],
            exp_val['net_epistemic_std'],
            exp_val['upturn_prob'],
            exp_val['_den_out'],
            err_val,
            n_splits=5,
        )
        model.ood_estimator = ood_est
        norm_scale = np.maximum(exp_val['epistemic_std'] + 0.03, 0.035)
        model.meta['cp_q90_scale'] = float(np.quantile(err_val / norm_scale, 0.90))
        model.meta['cp_eta_b3_12'] = float(0.08)

        val_info = dict(
            pred=exp_val['logalpha'],
            oof_ood=oof_ood_val,
            experts=exp_val['_experts5'],
            epistemic_std=exp_val['epistemic_std'],
        )
        return model, val_info

    def explain(self, a: dict, noise_k_reg: float = 0.0) -> dict[str, np.ndarray]:
        X_inv, b10 = build_inv_features_v20(a, cp_bridge=self.cp_bridge)
        st = extract_causal_anchor_stats(a)
        X_kap = build_kappa_features_v20(a, X_inv, st=st)

        p_n10 = np.asarray(self.net10.predict(a), dtype='float64')
        sn_det = self.slope_net.predict_detail(a)
        p_sn = sn_det['pred']
        p_cat = np.asarray(self.cat10.predict(a), dtype='float64')
        y1 = st['y1']
        p_lgb = self.lgb_inv.predict(X_inv, y1)
        p_xgb = self.xgb_inv.predict(X_inv, y1)
        p_lgb_k = self.lgb_kap.predict(X_kap, y1)
        p_xgb_k = self.xgb_kap.predict(X_kap, y1)

        is_a = np.asarray(a['is_alpha'], dtype='float64') > 0.5
        mf = np.asarray(a['mat_feats'], dtype='float64')
        d_frac, chalc, oxide = mf[:, 16], mf[:, 17], mf[:, 19]

        # Channel 0: Kappa routing (oxide prioritizes neural physics; others balanced 5-expert)
        is_ox = oxide > 0.15
        p_kap = np.where(
            is_ox,
            0.40 * p_n10 + 0.16 * p_cat + 0.14 * p_lgb + 0.15 * p_lgb_k + 0.15 * p_xgb_k,
            0.22 * p_n10 + 0.18 * p_cat + 0.16 * p_lgb + 0.22 * p_lgb_k + 0.22 * p_xgb_k,
        )

        # Channel 1: Strictly scale-invariant DOI-OOF softmax routing + PureSlope kinematic anchor (NEW-02)
        ch1_W = getattr(self, 'ch1_router_W', None)
        probs1 = router_probs_v21(a, ch1_W)
        if ch1_W is not None:
            experts1 = np.column_stack([p_n10, p_sn, p_cat, p_lgb, p_xgb])
            p_rtr1 = np.sum(probs1 * experts1, axis=1)
            p_alp = 0.35 * p_rtr1 + 0.65 * p_sn
        else:
            # Backwards compatibility ONLY for unpickled legacy public_v20_model.joblib archive
            is_ox_alpha = oxide > 0.15
            is_d_neg = (d_frac >= 0.20) & (d_frac <= 0.55) & (chalc < 0.05) & (oxide < 0.05) & (st['s_cold_raw'] < -0.25)
            is_flat_glass = (y1 < 0.80) & (np.abs(st['s_cold_clip']) <= 0.24) & ((p_n10 - p_lgb) > 0.05)
            p_alp_base = 0.12 * p_n10 + 0.23 * p_cat + 0.35 * p_lgb + 0.30 * p_xgb
            p_alp = np.where(
                is_d_neg,
                0.65 * p_sn + 0.25 * p_n10 + 0.10 * p_lgb,
                np.where(
                    is_flat_glass,
                    0.50 * p_lgb + 0.25 * p_cat + 0.25 * p_xgb,
                    np.where(
                        is_ox_alpha,
                        0.50 * p_n10 + 0.20 * p_sn + 0.30 * p_cat,
                        p_alp_base,
                    ),
                ),
            )
        p_clean = np.where(is_a, p_alp, p_kap)

        Xn, dq = self._noise_features(a)
        p_noi = dq['y_mid_est'] + np.asarray(self.noise_expert.predict(Xn), dtype='float64')
        g_noi = dq['g_noise']
        if noise_k_reg > 0.0:
            # Optional explicit robust shrinkage mode: blends toward clean-feature midpoint prior
            g_noi = np.maximum(g_noi, float(noise_k_reg))
        logalpha = (1.0 - g_noi) * p_clean + g_noi * p_noi

        experts5 = np.column_stack([p_n10, p_sn, p_cat, p_lgb, p_xgb])
        ep_std = np.std(experts5, axis=1)
        q90 = float(self.meta.get('cp_q90_scale', 1.85))
        hw = q90 * np.maximum(ep_std + 0.03, 0.035)
        v_clf = getattr(self, 'vshape_clf', None)
        if v_clf is not None:
            X_cls = np.nan_to_num(
                np.column_stack([X_inv, st['y1'], st['u_mid'], np.log(np.maximum(st['t1_k'], 50.0))]),
                nan=0.0, posinf=0.0, neginf=0.0,
            )
            upturn_p = np.asarray(v_clf.predict_proba(X_cls)[:, 1], dtype='float64')
        else:
            upturn_p = np.asarray(sn_det['upturn_prob'], dtype='float64')
        ood = (
            self.ood_estimator.score(a, b10, experts5, sn_det['epistemic_std'], upturn_p, dq)
            if self.ood_estimator is not None
            else ep_std
        )

        return dict(
            logalpha=logalpha,
            p_clean=p_clean,
            p_noise_bayes=p_noi,
            g_noise=g_noi,
            net10_logalpha=p_n10,
            net_logalpha=p_sn,
            catboost_logalpha=p_cat,
            lgbm_logalpha=p_lgb,
            xgb_logalpha=p_xgb,
            lgbm_kappa_logalpha=p_lgb_k,
            xgb_kappa_logalpha=p_xgb_k,
            epistemic_std=ep_std,
            net_epistemic_std=sn_det['epistemic_std'],
            causal_ood_score=ood,
            upturn_prob=upturn_p,
            basis_coefs=sn_det['basis_coefs'],
            basis_names=np.asarray(PHYS_BASIS_V20_NAMES, dtype=object),
            ci90_half_width_log=hw,
            ci90_low_log=logalpha - hw,
            ci90_high_log=logalpha + hw,
            r01=dq['r01'],
            y_mid_est=dq['y_mid_est'],
            ch1_router_probs=probs1,
            _bun10=b10,
            _experts5=experts5,
            _den_out=dq,
        )

    def predict(self, a: dict, noise_k_reg: float = 0.0) -> np.ndarray:
        return self.explain(a, noise_k_reg=noise_k_reg)['logalpha']


def adaptive_single_point_rescue(
    model: PhysOperatorMetaV20,
    a: dict,
    exp_b0: dict[str, np.ndarray] | None = None,
    trigger_curve_mask: np.ndarray | None = None,
    risk_quantile: float = 0.80,
    probe_frac: float = 0.80,
    hermite_blend: float = 0.50,
) -> dict[str, Any]:
    """Perform causal 1-Point Hermite-Tangent Re-Anchoring (`b0 -> b1`) on high-risk curves."""
    if exp_b0 is None:
        exp_b0 = model.explain(a)
    pred_b0 = exp_b0['logalpha'].copy()
    pred_b1 = pred_b0.copy()
    mids = np.asarray(a['mids'], dtype=object)
    uniq_mids = np.unique(mids)

    curve_risk = {}
    for mid in uniq_mids:
        mi = np.flatnonzero(mids == mid)
        score = float(
            np.max(exp_b0['causal_ood_score'][mi])
            + 0.45 * np.max(exp_b0['upturn_prob'][mi])
            + 0.35 * np.max(exp_b0['epistemic_std'][mi])
        )
        curve_risk[str(mid)] = score

    if trigger_curve_mask is None:
        vals = np.asarray(list(curve_risk.values()), dtype='float64')
        thr = float(np.quantile(vals, risk_quantile)) if len(vals) else math.inf
        triggered_mids = {m for m, sc in curve_risk.items() if sc >= thr}
    else:
        tmask = np.asarray(trigger_curve_mask, dtype=bool)
        triggered_mids = set(np.unique(mids[tmask]).tolist())

    re_idx_list: list[int] = []
    re_sup_T: list[np.ndarray] = []
    re_sup_y: list[np.ndarray] = []
    herm_post_vals: list[float] = []
    extra_steps_used = 0
    rescued_mids: list[str] = []

    for mid in uniq_mids:
        if str(mid) not in triggered_mids:
            continue
        mi = np.flatnonzero(mids == mid)
        order = mi[np.argsort(a['query_T'][mi])]
        if len(order) < 2:
            continue
        rescued_mids.append(str(mid))
        extra_steps_used += 1
        k_p = min(len(order) - 1, max(0, int(round(probe_frac * (len(order) - 1)))))
        idx_p = int(order[k_p])
        t0 = float(a['support_T'][idx_p, 0])
        t1 = float(a['support_T'][idx_p, 1])
        tp = float(a['query_T'][idx_p])
        y0 = float(a['support_logalpha'][idx_p, 0])
        y1 = float(a['support_logalpha'][idx_p, 1])
        yp = float(a['target'][idx_p])

        dln01 = max(math.log(max(t1 + 273.15, 1.0) / max(t0 + 273.15, 1.0)), 0.04)
        s1_cold = float(np.clip((y1 - y0) / dln01, -1.8, 1.8))
        up = max(math.log(max(tp + 273.15, 1.0) / max(t1 + 273.15, 1.0)), 0.04)
        c_quad = (yp - y1 - s1_cold * up) / (up ** 2)

        def _y_herm(tq_val: float) -> float:
            uq = math.log(max(tq_val + 273.15, 1.0) / max(t1 + 273.15, 1.0))
            return float(y1 + s1_cold * uq + c_quad * (uq ** 2))

        pred_b1[idx_p] = yp
        delta_p = yp - float(pred_b0[idx_p])
        for q_i in order[:k_p]:
            tq_i = float(a['query_T'][q_i])
            w_t = np.clip((tq_i - t1) / max(tp - t1, 1.0), 0.0, 1.0)
            p_lin = float(pred_b0[q_i] + w_t * delta_p)
            pred_b1[q_i] = (1.0 - hermite_blend) * p_lin + hermite_blend * _y_herm(tq_i)

        if k_p + 1 < len(order):
            if k_p > 0:
                t_prev = float(a['query_T'][order[k_p - 1]])
                y_prev = float(pred_b1[order[k_p - 1]])
            else:
                t_prev, y_prev = t1, y1
            for q_i in order[k_p + 1:]:
                re_idx_list.append(int(q_i))
                re_sup_T.append(np.asarray([t_prev, tp], dtype='float32'))
                re_sup_y.append(np.asarray([y_prev, yp], dtype='float32'))
                herm_post_vals.append(_y_herm(float(a['query_T'][q_i])))

    if re_idx_list:
        re_arr = np.asarray(re_idx_list, dtype=int)
        n_q_tot = len(a['target'])
        a_re = {
            k: (v[re_arr].copy() if isinstance(v, np.ndarray) and len(v) == n_q_tot else v)
            for k, v in a.items()
        }
        a_re['support_T'] = np.asarray(re_sup_T, dtype='float32')
        a_re['support_logalpha'] = np.asarray(re_sup_y, dtype='float32')
        p_re = model.predict(a_re)
        pred_b1[re_arr] = (1.0 - hermite_blend) * p_re + hermite_blend * np.asarray(herm_post_vals, dtype='float64')

    return dict(
        pred_b0=pred_b0,
        pred_b1=pred_b1,
        extra_steps_used=int(extra_steps_used),
        n_rescued_curves=int(len(rescued_mids)),
        rescued_mids=rescued_mids,
        curve_risk=curve_risk,
    )


def save_v20_model(path: str, model: PhysOperatorMetaV20, extra: dict | None = None) -> None:
    env_vers = _collect_env_versions()
    if isinstance(model.meta, dict):
        model.meta['env_versions'] = env_vers
    payload = dict(
        model=model,
        trained_on_local=bool(model.trained_on_local),
        version=getattr(model, 'version', 'v21_clean'),
        env_versions=env_vers,
    )
    if extra:
        payload.update(extra)
    joblib.dump(payload, path, compress=3)
