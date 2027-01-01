"""PhysOperator-MetaV10: Cross-property thermodynamic bridge, support-pulse fingerprinting,
and calibrated mixture-of-physics-operators regressor for thermal diffusivity extrapolation.

Core architectural pillars tailored specifically to LFA-467 & heterogeneous public archives:
1. Full-spectrum Quantum-Debye + Sommerfeld Cp Bridge (`CpBridgeV10`) trained on
   `cp_rho_corpus.parquet` (NIST-JANAF + Hi-TRACE + NIST Cryo + HillCp + Starrydata2 Cp).
   Eliminates the v9 45 K cutoff so kappa(T) <-> alpha(T) slopes align across 10 K - 3000 K.
2. Strictly causal Support-Point Transient Waveform Invariants (`extract_lfa_support_waveforms`):
   Parker-1961 dimensionless residuals (`early_ballistic_excess`, `half_rise_excess`,
   `late_tail_drop`), Cowan `chi`, `plateau_ratio`, `snr_db`, `alpha_cv`, `log(resp/pulse)`,
   and 1D-Conv normalized curve embedding computed ONLY at `[T0, T1]`. Strictly excludes
   extensive/cohort confounds (`thickness_mm`, `year`, `customer`, `db`, `material_system`).
3. Dual-stream GPU PyTorch `PhysOperatorNetV10` + `CausalCatBoostV10` predicting convex
   operator coefficients over 14 zero-anchored transport mechanisms (`B_phys`) plus an
   epistemic OOD shrinkage gate and an interpretable multi-task High-T Upturn Detector.
4. Group-split normalized Conformal Uncertainty (`q90`) + 1-point Active Re-Anchoring.
"""
from __future__ import annotations

from pathlib import Path
import re

from catboost import CatBoostRegressor
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import Ridge
from sklearn.preprocessing import RobustScaler
import torch
import torch.nn as nn

from .data import DEFAULT_CACHE, DEFAULT_DATA, ROOT
from .material_discoveries import _parker_ideal, assign_material_family
from .phys_ai_study import load_v8_tasks
from .public_multi_corpus import EXT_MAT_NAMES, assign_chemical_family, featurize_formula_v9

DEFAULT_V10_DIR = ROOT / 'data/public_v10'

PHYS_BASIS_V10_NAMES = [
    'umklapp_excess',       # -ln(Tq/T1) -> steeper phonon Umklapp decline
    'alloy_saturation',     # 1 - T1/Tq -> disordered/glassy flattening
    'wf_log_rise',          # +ln(Tq/T1) -> metallic/electronic rise
    'cryo_turnover',        # cryogenic boundary/grain peak (10-200 K)
    'debye_cp_dln',         # Delta ln(Cp) between T1 and Tq
    'debye_cp_alpha_canon', # -is_alpha * Delta ln(Cp) unifying kappa -> alpha
    'bipolar_020ev',        # narrow-gap bipolar activation (~0.20 eV)
    'bipolar_045ev',        # mid-gap bipolar activation (~0.45 eV, clathrates)
    'bipolar_095ev',        # wide-gap bipolar activation (~0.95 eV)
    'radiative_t3',         # photon radiative T^3 coupling
    'callaway_vs_recip',    # damped Callaway power-law deviation from 1/T
    'lin_vs_recip',         # log-linear deviation from 1/T
    'anharmonic_t_sat',     # smooth high-T four-phonon / disorder transition
    'wf_zem_shift',         # ZEM Wiedemann-Franz electronic shift (0 in cold mode)
]

SUP_WAVE_NAMES = [
    'has_waveform',
    'early_ballistic_0', 'early_ballistic_1', 'early_ballistic_diff',
    'half_rise_0', 'half_rise_1',
    'late_tail_drop_0', 'late_tail_drop_1',
    'plateau_ratio_0', 'plateau_ratio_1',
    'snr_norm_0', 'snr_norm_1',
    'chi_cowan_sup', 'log_fit_err_sup',
    'log1p_cv_0', 'log1p_cv_1',
    'log_resp_pulse_0', 'log_resp_pulse_1',
]


def _estimate_debye_theta_v10(mat_feats: np.ndarray) -> np.ndarray:
    """Baseline periodic-table Lindemann estimate of effective Debye temperature Theta_D (K)."""
    m_bar = np.where(mat_feats[:, 0] > 0.5, np.maximum(mat_feats[:, 1], 6.0), 58.0)
    en_bar = np.where(mat_feats[:, 0] > 0.5, mat_feats[:, 3], 1.85)
    is_c_sp2 = mat_feats[:, 7]
    is_cer = mat_feats[:, 8]
    is_be = mat_feats[:, 10]
    cov_r = np.where(mat_feats[:, 12] > 0.1, mat_feats[:, 12], 1.35)
    stiff = (1.35 / np.clip(cov_r, 0.70, 2.20)) ** 0.75 * (1.0 + 0.12 * (en_bar - 1.8))
    mult = np.clip(stiff, 0.75, 1.55) * (1.0 + 0.38 * is_cer + 0.85 * is_c_sp2 + 1.35 * is_be)
    theta = 365.0 * np.sqrt(50.0 / m_bar) * mult
    return np.clip(theta, 110.0, 1850.0).astype('float64')


def _quantum_cp_log(t_k: np.ndarray, theta_d: np.ndarray, mat_feats: np.ndarray, c_anharm: np.ndarray | float = 0.0) -> np.ndarray:
    """Full-spectrum Debye phonon + Sommerfeld electronic + high-T anharmonic heat capacity ln(C_vol)."""
    x3 = (4.0 * np.maximum(t_k, 1.0) / np.maximum(theta_d, 60.0)) ** 3
    cv_ph = x3 / (1.0 + x3)
    f_m = np.clip(mat_feats[:, 9], 0.0, 1.0)
    gamma_el = 1.6e-4 * (0.20 + 0.80 * f_m) + np.clip(c_anharm, 0.0, 4e-4)
    return np.log(np.maximum(cv_ph + gamma_el * np.maximum(t_k, 1.0), 1e-6))


class CpBridgeV10(BaseEstimator):
    """Data-driven thermodynamic Cp(T) slope bridge fitted on `cp_rho_corpus.parquet`."""

    def __init__(self, alpha_reg: float = 12.0):
        self.alpha_reg = float(alpha_reg)
        self.theta_ridge_: Ridge | None = None
        self.anharm_ridge_: Ridge | None = None
        self.scaler_: RobustScaler | None = None
        self.fit_stats_: dict = {}

    @staticmethod
    def _extract_curve_params(tk: np.ndarray, cp_kg: np.ndarray, mf1: np.ndarray) -> tuple[float, float] | None:
        if len(tk) < 4:
            return None
        ord_i = np.argsort(tk)
        tk_s, cp_s = tk[ord_i], cp_kg[ord_i]
        theta0 = float(_estimate_debye_theta_v10(mf1[None, :])[0])
        thetas = np.geomspace(110.0, 1850.0, 18)
        best_err, best_th, best_c = 1e9, theta0, 8e-5
        y_log = np.log(np.maximum(cp_s, 1e-3))
        y_rel = y_log - float(np.median(y_log))
        for th in thetas:
            for ca in (0.0, 8e-5, 1.8e-4):
                pred = _quantum_cp_log(tk_s, np.full_like(tk_s, th), np.repeat(mf1[None, :], len(tk_s), axis=0), ca)
                err = float(np.mean(((pred - float(np.median(pred))) - y_rel) ** 2))
                if err < best_err:
                    best_err, best_th, best_c = err, float(th), float(ca)
        return float(np.log(best_th)), float(best_c)

    def fit(self, cp_df: pd.DataFrame, exclude_dois: set[str] | None = None) -> 'CpBridgeV10':
        df = cp_df
        if exclude_dois:
            df = cp_df[~cp_df['doi'].astype(str).isin(exclude_dois)]
        feats, y_lth, y_ca, base_lth = [], [], [], []
        for r in df.itertuples():
            mf = featurize_formula_v9(str(r.composition), str(r.family))
            res = self._extract_curve_params(np.asarray(r.tk, float), np.asarray(r.cp_j_kgk, float), mf)
            if res is None:
                continue
            lth, ca = res
            th0 = float(_estimate_debye_theta_v10(mf[None, :])[0])
            feats.append(mf[1:len(EXT_MAT_NAMES)])
            base_lth.append(np.log(th0))
            y_lth.append(lth - np.log(th0))
            y_ca.append(ca)
        if len(feats) >= 20:
            X = np.vstack(feats).astype('float64')
            self.scaler_ = RobustScaler().fit(X)
            Xs = np.clip(self.scaler_.transform(X), -12.0, 12.0)
            self.theta_ridge_ = Ridge(alpha=self.alpha_reg).fit(Xs, np.asarray(y_lth, float))
            self.anharm_ridge_ = Ridge(alpha=self.alpha_reg * 2.0).fit(Xs, np.asarray(y_ca, float))
            self.fit_stats_ = {'n_cp_curves': int(len(feats)), 'median_theta_k': float(np.exp(np.median(np.asarray(base_lth) + np.asarray(y_lth))))}
        else:
            self.fit_stats_ = {'n_cp_curves': int(len(feats)), 'fallback': True}
        return self

    def predict_params(self, mat_feats: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mat_feats = np.nan_to_num(np.asarray(mat_feats, dtype='float64'), nan=0.0, posinf=0.0, neginf=0.0)
        theta0 = _estimate_debye_theta_v10(mat_feats)
        if self.theta_ridge_ is None or self.scaler_ is None:
            return theta0, np.zeros(len(theta0), dtype='float64')
        has_chem = mat_feats[:, 0] > 0.5
        X = mat_feats[:, 1:len(EXT_MAT_NAMES)]
        Xs = np.clip(self.scaler_.transform(X), -12.0, 12.0)
        delta_lth = np.where(has_chem, np.clip(self.theta_ridge_.predict(Xs), -0.65, 0.65), 0.0)
        theta = np.clip(theta0 * np.exp(delta_lth), 95.0, 1950.0)
        c_an = np.where(has_chem, np.clip(self.anharm_ridge_.predict(Xs), 0.0, 3.5e-4), 8e-5)
        return theta.astype('float64'), c_an.astype('float64')

    def evaluate_cp_slopes(self, cp_df: pd.DataFrame) -> dict:
        """Measure pairwise log(Cp(T2)/Cp(T1)) prediction accuracy on a Cp dataframe."""
        yt, yp_heur, yp_fit = [], [], []
        for r in cp_df.itertuples():
            tk = np.asarray(r.tk, float)
            cp = np.asarray(r.cp_j_kgk, float)
            if len(tk) < 4:
                continue
            mf = np.repeat(featurize_formula_v9(str(r.composition), str(r.family))[None, :], len(tk), axis=0)
            th0 = _estimate_debye_theta_v10(mf)
            th1, ca1 = self.predict_params(mf)
            ref_i = 0
            d_true = np.log(np.maximum(cp[1:], 1e-4) / max(cp[ref_i], 1e-4))
            c0 = _quantum_cp_log(tk, th0, mf, 0.0)
            c1 = _quantum_cp_log(tk, th1, mf, ca1)
            yt.append(d_true)
            yp_heur.append(c0[1:] - c0[ref_i])
            yp_fit.append(c1[1:] - c1[ref_i])
        if not yt:
            return {'n_pairs': 0}
        yt_a, yh_a, yf_a = np.concatenate(yt), np.concatenate(yp_heur), np.concatenate(yp_fit)
        r2_h = 1.0 - float(np.sum((yt_a - yh_a) ** 2) / max(np.sum((yt_a - yt_a.mean()) ** 2), 1e-12))
        r2_f = 1.0 - float(np.sum((yt_a - yf_a) ** 2) / max(np.sum((yt_a - yt_a.mean()) ** 2), 1e-12))
        rmse_f = float(np.sqrt(np.mean((yt_a - yf_a) ** 2)))
        return {'n_pairs': int(len(yt_a)), 'heuristic_dlnCp_r2': r2_h, 'cpbridge_dlnCp_r2': r2_f, 'cpbridge_dlnCp_rmse': rmse_f}


def phys_basis_v10(a: dict, cp_bridge: CpBridgeV10 | None = None, use_cp_bridge: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute 14 closed-form solid-state bases vanishing identically at `Tq == T1`."""
    sup_t = np.asarray(a['support_T'], dtype='float64')
    sup_y = np.asarray(a['support_logalpha'], dtype='float64')
    q_t = np.asarray(a['query_T'], dtype='float64')
    n = len(q_t)

    mf = np.asarray(a['mat_feats'], dtype='float64') if ('mat_feats' in a and a['mat_feats'] is not None) else np.zeros((n, len(EXT_MAT_NAMES)), dtype='float64')
    if mf.shape[1] < len(EXT_MAT_NAMES):
        mf = np.hstack([mf, np.zeros((n, len(EXT_MAT_NAMES) - mf.shape[1]), dtype='float64')])
    is_alpha = np.asarray(a['is_alpha'], dtype='float64') if 'is_alpha' in a else np.ones(n, dtype='float64')

    t0k = np.maximum(sup_t[:, 0] + 273.15, 2.0)
    t1k = np.maximum(sup_t[:, -1] + 273.15, 2.0)
    tqk = np.maximum(q_t + 273.15, 2.0)

    ratio = np.clip(tqk / t1k, 0.01, 50.0)
    log_r = np.log(ratio)
    tau = ratio - 1.0

    # Full-range Quantum-Debye-Sommerfeld Cp shift (data-driven via CpBridgeV10 or off if ablated)
    if use_cp_bridge:
        if cp_bridge is not None:
            theta, c_an = cp_bridge.predict_params(mf)
        else:
            theta, c_an = _estimate_debye_theta_v10(mf), np.zeros(n, dtype='float64')
        dln_cv = np.clip(_quantum_cp_log(tqk, theta, mf, c_an) - _quantum_cp_log(t1k, theta, mf, c_an), -4.5, 4.5)
        dln_cv_sup = np.clip(_quantum_cp_log(t1k, theta, mf, c_an) - _quantum_cp_log(t0k, theta, mf, c_an), -4.5, 4.5)
        cp_w = 0.55
    else:
        theta = _estimate_debye_theta_v10(mf)
        dln_cv = np.zeros(n, dtype='float64')
        dln_cv_sup = np.zeros(n, dtype='float64')
        cp_w = 0.0

    # Canonicalized 1/T prior + Callaway-Sommerfeld damped slope
    recip_pure = -log_r - is_alpha * cp_w * dln_cv
    dlog_sup = np.where(np.abs(np.log(np.maximum(t1k, 2.0) / np.maximum(t0k, 2.0))) > 1e-3, np.log(np.maximum(t1k, 2.0) / np.maximum(t0k, 2.0)), 1e-3)
    n_eff = np.clip((sup_y[:, -1] - sup_y[:, 0]) / dlog_sup, -3.5, 3.5)
    n_can = np.clip(((sup_y[:, -1] - sup_y[:, 0]) + is_alpha * cp_w * dln_cv_sup) / dlog_sup, -2.5, 2.5)
    t_cross = np.clip(0.25 * theta, 90.0, 160.0)
    eta_cryo = 1.0 / (1.0 + (t1k / t_cross) ** 4)
    c_damp = np.exp(-0.55 * (np.abs(log_r) ** 1.15) * (0.45 + 0.85 * eta_cryo))
    n_inf = np.where(
        n_can > 0.15,
        np.where(t1k < 0.25 * theta, 0.20 * n_can, -0.35 * (1.0 - mf[:, 9]) + 0.10 * mf[:, 9]),
        np.where(n_can < -0.75, -0.75, 0.55 * n_can),
    )
    n_bar = n_can * c_damp + n_inf * (1.0 - c_damp)
    callaway_dy = np.clip(n_bar * log_r - is_alpha * cp_w * dln_cv, -3.5, 3.5)
    recip_dy = eta_cryo * callaway_dy + (1.0 - eta_cryo) * recip_pure

    dt_sup = np.maximum(t1k - t0k, 4.0)
    slope = np.clip((sup_y[:, -1] - sup_y[:, 0]) / dt_sup, -0.025, 0.025)
    lin_dy = np.clip(slope * (tqk - t1k), -2.5, 2.5)

    cryo_turn = np.clip(((tqk / 60.0) ** 1.5) * np.exp(-tqk / 70.0) - ((t1k / 60.0) ** 1.5) * np.exp(-t1k / 70.0), -2.0, 2.0)
    b020 = np.clip(np.exp(-1160.0 / tqk) - np.exp(-1160.0 / t1k), -1.0, 1.0) * (tqk / 500.0)
    b045 = np.clip(np.exp(-2610.0 / tqk) - np.exp(-2610.0 / t1k), -1.0, 1.0) * (tqk / 500.0)
    b095 = np.clip(np.exp(-5510.0 / tqk) - np.exp(-5510.0 / t1k), -1.0, 1.0) * (tqk / 500.0)
    rad_t3 = np.clip((tqk / 800.0) ** 3 - (t1k / 800.0) ** 3, -5.0, 10.0)
    anh_sat = np.clip(np.tanh((tqk - t1k) / 220.0) * (1.0 - np.exp(-np.abs(tqk - t1k) / 180.0)), -1.0, 1.0)

    # ZEM placeholder col (replaced if use_query_elec=True)
    zem_col = np.zeros(n, dtype='float64')

    B = np.column_stack([
        -log_r,
        tau / np.maximum(ratio, 0.05),
        log_r,
        cryo_turn,
        dln_cv,
        -is_alpha * dln_cv,
        b020,
        b045,
        b095,
        rad_t3,
        callaway_dy - recip_dy,
        lin_dy - recip_dy,
        anh_sat,
        zem_col,
    ]).astype(np.float32)

    # Exact zero at Tq == T1 safeguard across every basis column
    same_t = np.abs(q_t - sup_t[:, -1]) < 1e-9
    if np.any(same_t):
        B[same_t] = 0.0
        recip_dy[same_t] = 0.0

    aux_phys = np.column_stack([n_eff, slope, theta, dln_cv, callaway_dy, lin_dy, dln_cv_sup]).astype(np.float32)
    return B, recip_dy.astype(np.float32), aux_phys


def build_feature_bundle_v10(
    a: dict,
    use_materials: bool = True,
    use_waveform: bool = True,
    use_query_elec: bool = False,
    cp_bridge: CpBridgeV10 | None = None,
    use_cp_bridge: bool = True,
    use_phys_basis: bool = True,
) -> dict[str, np.ndarray]:
    """Build strictly causal, confound-free support (`X_univ`, `X_wave`, `X_tab`) and physical bases."""
    B_phys, recip_dy, aux_phys = phys_basis_v10(a, cp_bridge=cp_bridge, use_cp_bridge=use_cp_bridge)
    t0k = np.maximum(np.asarray(a['support_T'][:, 0], dtype='float64') + 273.15, 2.0)
    t1k = np.maximum(np.asarray(a['support_T'][:, -1], dtype='float64') + 273.15, 2.0)
    tqk = np.maximum(np.asarray(a['query_T'], dtype='float64') + 273.15, 2.0)
    y0 = np.asarray(a['support_logalpha'][:, 0], dtype='float64')
    y1 = np.asarray(a['support_logalpha'][:, -1], dtype='float64')
    n = len(tqk)

    is_alpha = np.asarray(a['is_alpha'], dtype='float32')[:, None] if 'is_alpha' in a else np.ones((n, 1), dtype='float32')
    if use_materials and 'mat_feats' in a and a['mat_feats'] is not None:
        mf = np.asarray(a['mat_feats'], dtype='float32')
        if mf.shape[1] < len(EXT_MAT_NAMES):
            mf = np.hstack([mf, np.zeros((n, len(EXT_MAT_NAMES) - mf.shape[1]), dtype='float32')])
        mat_pred = mf[:, 1:len(EXT_MAT_NAMES)]
    else:
        mat_pred = np.zeros((n, len(EXT_MAT_NAMES) - 1), dtype='float32')

    sup_elec = np.asarray(a['sup_elec'], dtype='float32') if ('sup_elec' in a and a['sup_elec'] is not None) else np.zeros((n, 6), dtype='float32')
    q_elec = np.asarray(a['q_elec'], dtype='float32') if (use_query_elec and 'q_elec' in a and a['q_elec'] is not None) else np.zeros((n, 6), dtype='float32')

    if use_waveform and 'sup_wave' in a and a['sup_wave'] is not None:
        sup_wave = np.asarray(a['sup_wave'], dtype='float32')
        has_wf = (sup_wave[:, 0:1] > 0.5).astype('float32')
    else:
        sup_wave = np.zeros((n, len(SUP_WAVE_NAMES)), dtype='float32')
        has_wf = np.zeros((n, 1), dtype='float32')

    dt_s = np.maximum(t1k - t0k, 4.0)
    a0, a1 = np.exp(np.clip(y0, -10.0, 10.0)), np.exp(np.clip(y1, -10.0, 10.0))
    eucken = np.clip((1.0 / np.maximum(a1, 1e-4) - 1.0 / np.maximum(a0, 1e-4)) / dt_s * a1, -0.05, 0.05)

    sup_core = np.column_stack([
        np.log(t0k), np.log(t1k), np.log(t1k / t0k),
        y0, y1, y1 - y0, aux_phys[:, 0], eucken, aux_phys[:, 1], aux_phys[:, 2] / 500.0,
        aux_phys[:, 6],
    ]).astype('float32')

    X_univ = np.hstack([sup_core, is_alpha, mat_pred, sup_elec]).astype('float32')
    X_wave = (sup_wave * has_wf).astype('float32')

    wf_log_shift = np.log1p(np.maximum(q_elec[:, 5], -0.8)).astype('float32') if use_query_elec else np.zeros(n, dtype='float32')
    if use_query_elec:
        B_phys = B_phys.copy()
        B_phys[:, 13] = wf_log_shift
        same_t = np.abs(tqk - t1k) < 1e-6
        B_phys[same_t, 13] = 0.0

    if not use_phys_basis:
        B_phys = np.zeros_like(B_phys)
        recip_dy = np.zeros_like(recip_dy)
        aux_phys[:, 3:6] = 0.0

    query_cols = np.column_stack([
        np.log(tqk), tqk - t1k, 300.0 / tqk - 300.0 / t1k, np.log(tqk / t1k),
        recip_dy, aux_phys[:, 3], aux_phys[:, 4], aux_phys[:, 5], wf_log_shift,
    ]).astype('float32')

    parts = [X_univ, query_cols, B_phys, X_wave]
    if use_query_elec:
        parts.append(q_elec)
    X_tab = np.hstack(parts).astype('float32')

    return dict(
        X_univ=X_univ,
        X_wave=X_wave,
        has_wf=has_wf.squeeze(-1),
        X_tab=X_tab,
        B_phys=B_phys,
        recip_dy=recip_dy,
        y1=y1.astype('float32'),
    )


class _DualStreamOperatorNet(nn.Module):
    """Physics-basis mixture operator with gated causal support-waveform modulation + OOD shrinkage."""

    def __init__(self, univ_dim: int, wave_dim: int, n_bases: int, use_raw_curves: bool = False):
        super().__init__()
        self.use_raw_curves = use_raw_curves
        q_dim = 9
        self.univ_enc = nn.Sequential(
            nn.Linear(univ_dim + q_dim + n_bases, 160),
            nn.LayerNorm(160),
            nn.SiLU(),
            nn.Dropout(0.10),
            nn.Linear(160, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
        )
        self.wave_enc = nn.Sequential(
            nn.Linear(wave_dim + (16 if use_raw_curves else 0), 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Dropout(0.10),
            nn.Linear(64, 128),
        )
        if use_raw_curves:
            self.cnn = nn.Sequential(
                nn.Conv1d(4, 12, 9, padding=4),
                nn.GELU(),
                nn.Conv1d(12, 16, 5, stride=2, padding=2),
                nn.GELU(),
                nn.AdaptiveAvgPool1d(4),
                nn.Flatten(),
                nn.Linear(16 * 4, 16),
                nn.LayerNorm(16),
            )
        else:
            self.cnn = None
        self.head = nn.Sequential(
            nn.Linear(128, 64),
            nn.SiLU(),
            nn.Linear(64, n_bases + 1),
        )
        self.upturn_head = nn.Sequential(
            nn.Linear(128, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        nn.init.zeros_(self.wave_enc[-1].weight)
        nn.init.zeros_(self.wave_enc[-1].bias)

    def forward(
        self,
        x_uqb: torch.Tensor,
        x_w: torch.Tensor,
        has_wf: torch.Tensor,
        b_phys: torch.Tensor,
        recip_dy: torch.Tensor,
        tau_gate: torch.Tensor,
        curves: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        zu = self.univ_enc(torch.tanh(x_uqb.clamp(-8.0, 8.0) / 4.0) * 4.0)
        if self.cnn is not None and curves is not None:
            bsz = curves.shape[0]
            zc = 0.5 * (self.cnn(curves[:, 0]) + self.cnn(curves[:, 1]))
            xw_in = torch.cat([x_w, zc], dim=-1)
        else:
            xw_in = x_w
        zw = self.wave_enc(torch.tanh(xw_in.clamp(-6.0, 6.0) / 3.0) * 3.0) * has_wf.unsqueeze(-1)
        h = zu + 0.5 * torch.tanh(zw)
        out = self.head(h)
        coefs = 1.5 * torch.tanh(out[:, :-1])
        fine = 0.25 * torch.tanh(out[:, -1])
        res = ((coefs * b_phys).sum(dim=-1) + fine) * tau_gate
        pred_dy = recip_dy + torch.clamp(res, -2.2, 2.2)
        up_logit = self.upturn_head(h).squeeze(-1)
        return pred_dy, coefs, up_logit


def _compute_weights_v10(a: dict, alpha_boost: float = 3.0, syn_factor: float = 0.35) -> np.ndarray:
    """Balance group over-representation, extrapolation span, channel (real alpha upweight), & synthetic downweight."""
    groups = a['groups'] if ('groups' in a and a['groups'] is not None) else a['mids']
    dfw = pd.Series(groups)
    cnt_g = dfw.map(dfw.value_counts()).to_numpy(dtype='float64')
    w = 1.0 / np.sqrt(np.maximum(cnt_g, 1.0))

    t1k = np.maximum(np.asarray(a['support_T'][:, -1], dtype='float64') + 273.15, 2.0)
    tqk = np.maximum(np.asarray(a['query_T'], dtype='float64') + 273.15, 2.0)
    log_r = np.log(np.clip(tqk / t1k, 0.01, 50.0))
    w = w / (1.0 + (log_r / 0.90) ** 2)

    is_a = np.asarray(a['is_alpha'], dtype='float64') if 'is_alpha' in a else np.ones(len(w))
    is_syn = np.asarray(a['is_synthetic'], dtype='float64') if 'is_synthetic' in a else np.zeros(len(w))
    ch_w = np.where((is_a > 0.5) & (is_syn < 0.5), alpha_boost, np.where(is_syn > 0.5, syn_factor * alpha_boost * 0.5, 1.0))
    w = w * ch_w
    w = w / np.mean(w)
    return w.astype('float32')


def _epistemic_cryo_gate_v10(a: dict, q01_t1k: float) -> np.ndarray:
    t1k = np.maximum(np.asarray(a['support_T'][:, -1], dtype='float64') + 273.15, 2.0)
    tqk = np.maximum(np.asarray(a['query_T'], dtype='float64') + 273.15, 2.0)
    log_r = np.log(np.clip(tqk / t1k, 0.01, 50.0))
    n = len(t1k)
    mf = np.asarray(a['mat_feats'], dtype='float64') if ('mat_feats' in a and a['mat_feats'] is not None) else np.zeros((n, len(EXT_MAT_NAMES)), dtype='float64')
    if mf.shape[1] < len(EXT_MAT_NAMES):
        mf = np.hstack([mf, np.zeros((n, len(EXT_MAT_NAMES) - mf.shape[1]), dtype='float64')])
    theta = _estimate_debye_theta_v10(mf)
    t_cross = np.clip(0.25 * theta, 90.0, 160.0)
    eta_cryo = 1.0 / (1.0 + (t1k / t_cross) ** 4)
    g_ood = np.exp(-((np.maximum(0.0, float(q01_t1k) - t1k) / 40.0) ** 2))
    g_cryo_span = 1.0 / (1.0 + 0.45 * eta_cryo * (log_r / 1.15) ** 2)
    return (g_ood * g_cryo_span).astype('float64')


class PhysOperatorNetV10(BaseEstimator, RegressorMixin):
    """GPU-accelerated bagged Dual-Stream Physics-Operator Network with multi-task Upturn Head."""

    def __init__(
        self,
        use_materials: bool = True,
        use_waveform: bool = True,
        use_query_elec: bool = False,
        use_raw_curves: bool = False,
        cp_bridge: CpBridgeV10 | None = None,
        use_cp_bridge: bool = True,
        use_phys_basis: bool = True,
        seed: int = 17,
        n_bags: int = 2,
        epochs: int = 40,
        batch_size: int = 4096,
        lr: float = 4e-3,
    ):
        self.use_materials = use_materials
        self.use_waveform = use_waveform
        self.use_query_elec = use_query_elec
        self.use_raw_curves = use_raw_curves
        self.cp_bridge = cp_bridge
        self.use_cp_bridge = use_cp_bridge
        self.use_phys_basis = use_phys_basis
        self.seed = seed
        self.n_bags = n_bags
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr

    def _assemble_uqb(self, b: dict) -> np.ndarray:
        # Take query_cols + B_phys + X_univ (exclude X_wave so Stream A stays purely universal)
        wave_dim = b['X_wave'].shape[1]
        return b['X_tab'][:, :-wave_dim] if not self.use_query_elec else np.hstack([b['X_tab'][:, :-wave_dim - 6], b['X_tab'][:, -6:]])

    def fit(self, a: dict, *_) -> 'PhysOperatorNetV10':
        b = build_feature_bundle_v10(a, self.use_materials, self.use_waveform, self.use_query_elec, self.cp_bridge, self.use_cp_bridge, self.use_phys_basis)
        x_uqb = self._assemble_uqb(b)
        x_w = b['X_wave']
        dy_tgt = np.asarray(a['target'], dtype='float32') - b['y1']
        # Upturn auxiliary binary target: true query exceeds support anchor OR strongly beats 1/T
        up_tgt = ((dy_tgt > 0.02) | ((dy_tgt - b['recip_dy']) > 0.15)).astype('float32')

        t1k_tr = np.maximum(np.asarray(a['support_T'][:, -1], dtype='float64') + 273.15, 2.0)
        self.q01_t1k_ = float(np.quantile(t1k_tr, 0.01))
        tau_gate = (
            np.minimum(1.0, np.abs(np.asarray(a['query_T'], dtype='float64') - np.asarray(a['support_T'][:, -1], dtype='float64')) / 4.0)
            * _epistemic_cryo_gate_v10(a, self.q01_t1k_)
        ).astype('float32')
        weights = _compute_weights_v10(a)

        self.scaler_uqb_ = RobustScaler()
        x_uqb_sc = np.clip(self.scaler_uqb_.fit_transform(x_uqb), -25.0, 25.0).astype('float32')
        self.scaler_w_ = RobustScaler()
        if np.any(b['has_wf'] > 0.5):
            wf_idx = np.flatnonzero(b['has_wf'] > 0.5)
            self.scaler_w_.fit(x_w[wf_idx])
            x_w_sc = np.clip(self.scaler_w_.transform(x_w), -15.0, 15.0).astype('float32') * b['has_wf'][:, None]
        else:
            x_w_sc = x_w.copy()

        dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        xu = torch.tensor(x_uqb_sc, dtype=torch.float32, device=dev)
        xw = torch.tensor(x_w_sc, dtype=torch.float32, device=dev)
        hw = torch.tensor(b['has_wf'], dtype=torch.float32, device=dev)
        bt = torch.tensor(b['B_phys'], dtype=torch.float32, device=dev)
        rt = torch.tensor(b['recip_dy'], dtype=torch.float32, device=dev)
        tg = torch.tensor(tau_gate, dtype=torch.float32, device=dev)
        yt = torch.tensor(dy_tgt, dtype=torch.float32, device=dev)
        ut = torch.tensor(up_tgt, dtype=torch.float32, device=dev)
        wt = torch.tensor(weights, dtype=torch.float32, device=dev)
        has_curves = bool(self.use_raw_curves and 'curves' in a and a['curves'] is not None)
        ct = torch.tensor(a['curves'], dtype=torch.float32, device=dev) if has_curves else None

        self.uqb_dim_ = x_uqb_sc.shape[1] - 9 - b['B_phys'].shape[1]
        self.full_uqb_dim_ = x_uqb_sc.shape[1]
        self.wave_dim_ = x_w_sc.shape[1]
        self.n_bases_ = b['B_phys'].shape[1]
        self.has_curves_ = has_curves
        self.state_dicts_ = []
        n = len(xu)
        bs = min(self.batch_size, n)

        for bag in range(self.n_bags):
            torch.manual_seed(int(self.seed) + 101 * bag)
            net = _DualStreamOperatorNet(self.uqb_dim_, self.wave_dim_, self.n_bases_, use_raw_curves=has_curves).to(dev)
            opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=1.5e-2)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, self.epochs))
            for _ in range(self.epochs):
                net.train()
                perm = torch.randperm(n, device=dev)
                for i0 in range(0, n, bs):
                    idx = perm[i0:i0 + bs]
                    c_b = ct[idx] if ct is not None else None
                    pred, _, uplog = net(xu[idx], xw[idx], hw[idx], bt[idx], rt[idx], tg[idx], c_b)
                    loss_reg = (wt[idx] * nn.functional.smooth_l1_loss(pred, yt[idx], reduction='none', beta=0.07)).mean()
                    loss_up = nn.functional.binary_cross_entropy_with_logits(uplog, ut[idx], reduction='none')
                    loss = loss_reg + 0.08 * (wt[idx] * loss_up).mean()
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                    opt.step()
                sched.step()
            self.state_dicts_.append({k: v.detach().cpu() for k, v in net.state_dict().items()})
        return self

    @torch.no_grad()
    def predict_components(self, a: dict) -> dict[str, np.ndarray]:
        b = build_feature_bundle_v10(a, self.use_materials, self.use_waveform, self.use_query_elec, self.cp_bridge, self.use_cp_bridge, self.use_phys_basis)
        x_uqb = np.clip(self.scaler_uqb_.transform(self._assemble_uqb(b)), -25.0, 25.0).astype('float32')
        if np.any(b['has_wf'] > 0.5) and hasattr(self.scaler_w_, 'center_'):
            x_w = np.clip(self.scaler_w_.transform(b['X_wave']), -15.0, 15.0).astype('float32') * b['has_wf'][:, None]
        else:
            x_w = np.zeros_like(b['X_wave'])

        q01 = getattr(self, 'q01_t1k_', 10.0)
        tau_gate = (
            np.minimum(1.0, np.abs(np.asarray(a['query_T'], dtype='float64') - np.asarray(a['support_T'][:, -1], dtype='float64')) / 4.0)
            * _epistemic_cryo_gate_v10(a, q01)
        ).astype('float32')

        dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        xu = torch.tensor(x_uqb, dtype=torch.float32, device=dev)
        xw = torch.tensor(x_w, dtype=torch.float32, device=dev)
        hw = torch.tensor(b['has_wf'], dtype=torch.float32, device=dev)
        bt = torch.tensor(b['B_phys'], dtype=torch.float32, device=dev)
        rt = torch.tensor(b['recip_dy'], dtype=torch.float32, device=dev)
        tg = torch.tensor(tau_gate, dtype=torch.float32, device=dev)
        ct = torch.tensor(a['curves'], dtype=torch.float32, device=dev) if (self.has_curves_ and 'curves' in a and a['curves'] is not None) else None

        preds, coefs, ups = [], [], []
        for sd in self.state_dicts_:
            net = _DualStreamOperatorNet(self.uqb_dim_, self.wave_dim_, self.n_bases_, use_raw_curves=self.has_curves_).to(dev)
            net.load_state_dict({k: v.to(dev) for k, v in sd.items()})
            net.eval()
            p, c, ul = net(xu, xw, hw, bt, rt, tg, ct)
            preds.append(p.cpu().numpy())
            coefs.append(c.cpu().numpy())
            ups.append(torch.sigmoid(ul).cpu().numpy())

        dy = np.mean(preds, axis=0)
        dy_std = np.std(preds, axis=0) if len(preds) > 1 else np.zeros_like(dy)
        return dict(
            logalpha=(b['y1'] + dy).astype('float64'),
            dy=dy.astype('float64'),
            dy_std=dy_std.astype('float64'),
            basis_coefs=np.mean(coefs, axis=0).astype('float64'),
            upturn_prob=np.mean(ups, axis=0).astype('float64'),
            B_phys=b['B_phys'],
        )

    def predict(self, a: dict) -> np.ndarray:
        return self.predict_components(a)['logalpha']


class CausalCatBoostV10(BaseEstimator, RegressorMixin):
    """Balanced multi-loss CatBoost ensemble over physics-canonical + support-waveform features."""

    def __init__(self, use_materials: bool = True, use_waveform: bool = True, use_query_elec: bool = False, cp_bridge: CpBridgeV10 | None = None, use_cp_bridge: bool = True, use_phys_basis: bool = True, seed: int = 17, iterations: int = 800, depth: int = 6):
        self.use_materials = use_materials
        self.use_waveform = use_waveform
        self.use_query_elec = use_query_elec
        self.cp_bridge = cp_bridge
        self.use_cp_bridge = use_cp_bridge
        self.use_phys_basis = use_phys_basis
        self.seed = seed
        self.iterations = iterations
        self.depth = depth

    def fit(self, a: dict, *_) -> 'CausalCatBoostV10':
        b = build_feature_bundle_v10(a, self.use_materials, self.use_waveform, self.use_query_elec, self.cp_bridge, self.use_cp_bridge, self.use_phys_basis)
        resid = (np.asarray(a['target'], dtype='float64') - b['y1']) - b['recip_dy']
        t1k_tr = np.maximum(np.asarray(a['support_T'][:, -1], dtype='float64') + 273.15, 2.0)
        self.q01_t1k_ = float(np.quantile(t1k_tr, 0.01))
        weights = _compute_weights_v10(a).astype('float64')

        self.models_ = []
        for loss_fn in ['RMSE', 'Huber:delta=0.10']:
            m = CatBoostRegressor(
                iterations=self.iterations,
                learning_rate=0.04,
                depth=self.depth,
                l2_leaf_reg=6.5,
                loss_function=loss_fn,
                random_seed=int(self.seed),
                thread_count=-1,
                verbose=0,
            )
            m.fit(b['X_tab'], resid, sample_weight=weights)
            self.models_.append(m)
        return self

    def predict_std(self, a: dict) -> tuple[np.ndarray, np.ndarray]:
        b = build_feature_bundle_v10(a, self.use_materials, self.use_waveform, self.use_query_elec, self.cp_bridge, self.use_cp_bridge, self.use_phys_basis)
        q01 = getattr(self, 'q01_t1k_', 10.0)
        tau_gate = (
            np.minimum(1.0, np.abs(np.asarray(a['query_T'], dtype='float64') - np.asarray(a['support_T'][:, -1], dtype='float64')) / 4.0)
            * _epistemic_cryo_gate_v10(a, q01)
        )
        preds = [m.predict(b['X_tab']) * tau_gate for m in self.models_]
        res = np.mean(preds, axis=0)
        res_std = np.std(preds, axis=0)
        return (b['y1'] + b['recip_dy'] + np.clip(res, -2.5, 2.5)).astype('float64'), res_std.astype('float64')

    def predict(self, a: dict) -> np.ndarray:
        return self.predict_std(a)[0]


class PhysOperatorMetaV10(BaseEstimator, RegressorMixin):
    """Convex PhysOperatorNetV10 + CausalCatBoostV10 with OOD shrinkage & conformal intervals."""

    def __init__(
        self,
        weight_cat: float = 0.25,
        use_materials: bool = True,
        use_waveform: bool = True,
        use_query_elec: bool = False,
        use_raw_curves: bool = False,
        cp_bridge: CpBridgeV10 | None = None,
        use_cp_bridge: bool = True,
        use_phys_basis: bool = True,
        seed: int = 17,
        epochs: int = 40,
        iterations: int = 800,
    ):
        self.weight_cat = float(weight_cat)
        self.use_materials = use_materials
        self.use_waveform = use_waveform
        self.use_query_elec = use_query_elec
        self.use_raw_curves = use_raw_curves
        self.cp_bridge = cp_bridge
        self.use_cp_bridge = use_cp_bridge
        self.use_phys_basis = use_phys_basis
        self.seed = seed
        self.epochs = epochs
        self.iterations = iterations

    def fit(self, a: dict, *_) -> 'PhysOperatorMetaV10':
        self.cat_ = CausalCatBoostV10(self.use_materials, self.use_waveform, self.use_query_elec, self.cp_bridge, self.use_cp_bridge, self.use_phys_basis, self.seed, self.iterations).fit(a)
        self.net_ = PhysOperatorNetV10(self.use_materials, self.use_waveform, self.use_query_elec, self.use_raw_curves, self.cp_bridge, self.use_cp_bridge, self.use_phys_basis, self.seed, epochs=self.epochs).fit(a)
        self.conf_scale_q90_ = 2.5
        self.conf_sigma0_ = 0.04
        return self

    def calibrate_conformal(self, a_cal: dict, alpha: float = 0.10) -> dict:
        """Fit normalized split-conformal quantile strictly on an isolated group-split calibration set."""
        exp = self.explain(a_cal)
        err = np.abs(np.asarray(a_cal['target'], dtype='float64') - exp['logalpha'])
        sigma = np.maximum(self.conf_sigma0_ + exp['epistemic_std'], 1e-4)
        scores = np.sort(err / sigma)
        n = len(scores)
        if n == 0:
            return dict(n_cal=0, q90_scale=self.conf_scale_q90_)
        k = min(max(int(np.ceil((n + 1) * (1.0 - alpha))), 1), n)
        self.conf_scale_q90_ = float(scores[k - 1])
        return dict(
            n_cal=int(n),
            n_cal_groups=int(len(np.unique(a_cal['groups']))) if 'groups' in a_cal else int(len(np.unique(a_cal['mids']))),
            q90_scale=self.conf_scale_q90_,
            mean_half_width_log=float(np.mean(self.conf_scale_q90_ * sigma)),
        )

    def explain(self, a: dict) -> dict:
        p_cat, s_cat = self.cat_.predict_std(a)
        nc = self.net_.predict_components(a)
        p_net = nc['logalpha']
        w = self.weight_cat
        pred = w * p_cat + (1.0 - w) * p_net
        epi_std = np.sqrt(np.abs(p_cat - p_net) ** 2 + s_cat ** 2 + nc['dy_std'] ** 2)
        half_w = self.conf_scale_q90_ * (self.conf_sigma0_ + epi_std)
        return dict(
            logalpha=pred.astype('float64'),
            catboost_logalpha=p_cat,
            net_logalpha=p_net,
            epistemic_std=epi_std,
            ci90_half_width_log=half_w,
            ci90_low_log=pred - half_w,
            ci90_high_log=pred + half_w,
            basis_coefs=nc['basis_coefs'],
            basis_names=PHYS_BASIS_V10_NAMES,
            upturn_prob=nc['upturn_prob'],
        )

    def predict(self, a: dict) -> np.ndarray:
        return self.explain(a)['logalpha']


def extract_lfa_support_waveforms(frame: pd.DataFrame, a_v8: dict, data_dir: Path = DEFAULT_DATA) -> np.ndarray:
    """Extract strictly support-indexed non-dimensional Parker/Cowan/QC waveform invariants `(N_queries, 18)`.

    NEVER reads query-temperature shots, thickness_mm, year, customer, or database path.
    """
    q = pd.read_parquet(data_dir / 'clean_shots_v2.parquet')
    r = pd.read_parquet(data_dir / 'lfa467_raw_curves.parquet', columns=['shot_id', 'resp_t_ms', 'resp_v_mV'])
    ts = pd.read_csv(data_dir / 'thermal_series.csv', usecols=['mment_id_x', 'chi_median', 'err_median']).drop_duplicates('mment_id_x')
    chi_map = dict(zip(ts['mment_id_x'], ts['chi_median']))
    err_map = dict(zip(ts['mment_id_x'], ts['err_median']))

    # Compute per-shot non-dimensional Parker residuals cleanly
    mids_valid = set(frame['mment_id'].unique())
    keep = (
        q['usable'].fillna(False)
        & q['resp_unit'].eq('ms')
        & q['mment_id'].isin(mids_valid)
        & q['t_half_ms_adj'].gt(0.2)
        & ~q['ex_pulse_trunc'].fillna(True)
    )
    qk = q.loc[keep].merge(r, on='shot_id', how='inner')
    shot_feats: list[dict] = []
    for row in qk.itertuples():
        rt = np.asarray(row.resp_t_ms, dtype='float64')
        rv = np.asarray(row.resp_v_mV, dtype='float64')
        th = float(row.t_half_ms_adj)
        if len(rt) < 60 or th <= 0:
            continue
        pre = rt < 0.0
        if pre.sum() < 10:
            continue
        v0 = float(np.median(rv[pre]))
        v_inf = float(np.percentile(rv[rt > 0.5 * rt[-1]], 92)) - v0
        if v_inf <= 0.05:
            continue
        vn = (rv - v0) / v_inf
        tau = rt / th
        em = (tau >= 0.08) & (tau <= 0.35)
        sm = (tau >= 0.50) & (tau <= 1.50)
        tm = tau >= 3.0
        early = float(np.mean(vn[em] - _parker_ideal(tau[em]))) if em.sum() >= 3 else 0.0
        half = float(np.mean(vn[sm] - _parker_ideal(tau[sm]))) if sm.sum() >= 5 else 0.0
        tail = float(np.max(vn[tau >= 1.5]) - np.mean(vn[tm])) if tm.sum() >= 10 else 0.0
        shot_feats.append(dict(
            mment_id=row.mment_id,
            tempstep_id=row.tempstep_id,
            early=early,
            half=half,
            tail=tail,
            plat=float(row.plateau_ratio) if np.isfinite(row.plateau_ratio) else 0.85,
            snr=float(row.snr_db) if np.isfinite(row.snr_db) else 50.0,
            err=float(row.error_raw / max(float(row.alpha_raw), 1e-9)) if (np.isfinite(row.error_raw) and np.isfinite(row.alpha_raw) and float(row.alpha_raw) > 0.0) else 0.005,
        ))
    sf_df = pd.DataFrame(shot_feats)
    step_wave = sf_df.groupby(['mment_id', 'tempstep_id']).median().to_dict('index') if len(sf_df) else {}

    # Also build support lookup per `(mment_id, rounded T_C)` strictly from cells.csv support_T!
    step_by_mid: dict[str, list[tuple[float, dict, float, float]]] = {}
    for row in frame.itertuples():
        sw = step_wave.get((row.mment_id, row.tempstep_id), {})
        # aux index 1=log_resp_span, 2=log_pulse_span, 4=log1p(cv)
        step_by_mid.setdefault(row.mment_id, []).append((float(row.T_C), sw, float(row.alpha_cv), float(row.T_C)))

    aux_sup = a_v8['aux']  # (N_queries, 2, 5): log_thickness, log_resp_span, log_pulse_span, log_nom_pulse, log1p_cv
    mids = a_v8['mids']
    sup_t = a_v8['support_T']
    n = len(mids)
    out = np.zeros((n, len(SUP_WAVE_NAMES)), dtype='float32')
    for i in range(n):
        mid = mids[i]
        cands = step_by_mid.get(mid, [])
        def _pick(tc_target: float) -> dict:
            if not cands:
                return {}
            best = min(cands, key=lambda x: abs(x[0] - tc_target))
            return best[1] if abs(best[0] - tc_target) < 2.0 else {}

        s0 = _pick(float(sup_t[i, 0]))
        s1 = _pick(float(sup_t[i, 1]))
        eb0, eb1 = float(s0.get('early', 0.0)), float(s1.get('early', 0.0))
        hr0, hr1 = float(s0.get('half', 0.0)), float(s1.get('half', 0.0))
        td0, td1 = float(s0.get('tail', 0.0)), float(s1.get('tail', 0.0))
        pl0, pl1 = float(s0.get('plat', 0.85)), float(s1.get('plat', 0.85))
        sn0, sn1 = (float(s0.get('snr', 50.0)) - 50.0) / 20.0, (float(s1.get('snr', 50.0)) - 50.0) / 20.0
        chi_v = float(chi_map.get(mid, 0.6))
        if not np.isfinite(chi_v):
            chi_v = 0.6
        err_sup = float(np.log1p(100.0 * 0.5 * (float(s0.get('err', err_map.get(mid, 0.005))) + float(s1.get('err', err_map.get(mid, 0.005))))))
        cv0, cv1 = float(aux_sup[i, 0, 4]), float(aux_sup[i, 1, 4])
        # Strictly dimensionless ratio log(resp_span / pulse_span) (NO raw thickness_mm!)
        rp0 = float(aux_sup[i, 0, 1] - aux_sup[i, 0, 2])
        rp1 = float(aux_sup[i, 1, 1] - aux_sup[i, 1, 2])
        out[i] = np.asarray([
            1.0, eb0, eb1, eb1 - eb0, hr0, hr1, td0, td1, pl0, pl1,
            sn0, sn1, chi_v, err_sup, cv0, cv1, rp0, rp1,
        ], dtype='float32')
    return out


def local_lfa_to_v10_tasks(prepared: Path = DEFAULT_CACHE, data_dir: Path = DEFAULT_DATA) -> tuple[pd.DataFrame, dict]:
    """Load local LFA-467 tasks aligned cleanly with causal support waveforms & clean 23-dim chemistry."""
    frame, _, _, _, _, a_v8 = load_v8_tasks(prepared, data_dir)
    meas = pd.read_csv(data_dir / 'measurements.csv', usecols=['mment_id', 'material', 'customer', 'date', 'db'])
    yr_s = pd.to_datetime(meas['date'], dayfirst=True, errors='coerce').dt.year
    yr_db = pd.to_numeric(meas['db'].astype(str).str.extract(r'(20\d{2})', expand=False), errors='coerce')
    meas['year'] = yr_s.fillna(yr_db).fillna(-1).astype(int)
    mat_map = dict(zip(meas.mment_id, meas.material.fillna('')))
    cust_map = dict(zip(meas.mment_id, meas.customer.fillna('Unknown_Cust')))
    year_map = dict(zip(meas.mment_id, meas['year']))

    q_frame = frame.iloc[a_v8['query_idx']].copy().reset_index(drop=True)
    q_frame['mat_family'] = assign_material_family(q_frame)

    mid_chem: dict[str, np.ndarray] = {}
    mid_fam: dict[str, str] = {}
    for row in q_frame.drop_duplicates('mment_id').itertuples():
        mid = row.mment_id
        mat_s = str(mat_map.get(mid, '')).strip()
        if mat_s.lower() == 'pyroceram' and not bool(getattr(row, 'is_reference', False)):
            mat_s = ''
        raw_label = f'{mat_s} {row.sample_name}'.strip()
        mid_chem[mid] = featurize_formula_v9(raw_label, row.system)
        lf = str(row.mat_family)
        if lf == 'Other_Anonymous':
            cf = assign_chemical_family(raw_label)
            if cf != 'Unknown':
                lf = cf
        mid_fam[mid] = lf

    mids = a_v8['mids']
    mat_v10 = np.vstack([mid_chem[m] for m in mids]).astype('float32')
    mat_v10[:, :11] = np.asarray(a_v8['mat_feats'], dtype='float32')[:, :11]
    sup_wave = extract_lfa_support_waveforms(frame, a_v8, data_dir)
    n = len(mids)

    a_v10 = dict(
        support_T=a_v8['support_T'],
        support_logalpha=a_v8['support_logalpha'],
        query_T=a_v8['query_T'],
        target=a_v8['target'],
        mat_feats=mat_v10,
        sup_wave=sup_wave,
        curves=a_v8['curves'],
        is_alpha=np.ones(n, dtype='float32'),
        is_synthetic=np.zeros(n, dtype='float32'),
        sup_elec=np.zeros((n, 6), dtype='float32'),
        q_elec=np.zeros((n, 6), dtype='float32'),
        mids=mids,
        groups=a_v8['groups'],
        families=np.asarray([mid_fam[m] for m in mids], dtype=object),
        customers=np.asarray([str(cust_map.get(m, 'Unknown_Cust')) for m in mids], dtype=object),
        years=np.asarray([int(year_map.get(m, -1)) for m in mids], dtype=int),
        is_reference=q_frame['is_reference'].to_numpy(dtype=bool),
    )
    return q_frame, a_v10
