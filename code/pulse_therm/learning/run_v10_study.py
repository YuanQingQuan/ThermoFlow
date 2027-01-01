"""End-to-end Publication Benchmark & Discovery Suite for PhysOperator-MetaV10.

Runs strictly leak-free, provenance-audited evaluations across:
- Exp 0: CpBridgeV10 5-fold DOI-isolated GroupKFold on `cp_rho_corpus.parquet` (830 curves)
- Exp 1: Public 5-fold Zero-DOI Nested GroupKFold across full baseline ladder
         (`recip_T`, `two_pt_power`, `linear_T`, `no_phys_CatBoost`, `no_phys_MLP`, `v8`, `v9`, `v10`)
         + Real-Alpha, Beyond-500C, Ultra-800C, Cryo, & 6-Shape-Class breakdowns
- Exp 2: True Out-of-Regime Extrapolation (`Beyond-500C` trained <=500C; `Cryo <250 K` trained >=250K)
- Exp 3: 14-Family True Zero-DOI Public LOFO (`shared DOI` strictly removed from train)
- Exp 4: Paired ZEM (`kappa + sigma + S`) Coupled vs Cold Ablation
- Exp 5: Cross-Instrument External Benchmark & Counter-Intuitive Discovery
         - External KIT LFA-457 Quartz (-120..800C, alpha-beta phase transition, zero KIT DOI in train)
         - Local LFA-467 Strict Zero-Shot (547 non-ref curves + 71 refs)
         - Isolated 20%-Group Calibrated HierarchicalMetaV10 (5 seeds -> 80% unseen groups) + Local 5-Fold Group-CV
         - Local 5-Family LOFO + Leave-One-Year-Out + Leave-One-Customer-Out
         - Full Ablation Matrix (`phys_basis`, `chem`, `waveform`, `public_pretrain`, `Cp_bridge`, `raw_curves`, `waveform_permuted`)
         - Negative Controls (`label_permutation`, `family_shuffle`, `random_anchor`, `random_T_order`)
         - 90% Group-Split Conformal Coverage & 1-Point Active Re-Anchoring Closed Loop (`b0 -> b1`)
         - Counter-Intuitive `30 highT_upturn` 3-Subgroup Audit + Causal PR/ROC + Basis Attribution + Parker Signatures

Outputs CSVs, `summary.json`, and 4 publication-grade figures to `reports/response_learning/v10/`.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from sklearn.linear_model import Ridge
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import RobustScaler
import torch

from .data import DEFAULT_CACHE, DEFAULT_DATA, ROOT
from .phys_ai_model import build_v8_model
from .phys_ai_v9 import CausalCatBoostV9, PhysHybridV9, PhysNeuralV9
from .phys_ai_v10 import (
    PHYS_BASIS_V10_NAMES,
    SUP_WAVE_NAMES,
    CpBridgeV10,
    CausalCatBoostV10,
    PhysOperatorMetaV10,
    PhysOperatorNetV10,
    _epistemic_cryo_gate_v10,
    build_feature_bundle_v10,
    local_lfa_to_v10_tasks,
)
from .public_multi_corpus import assign_chemical_family, corpus_to_tasks, featurize_formula_v9

V10_DATA_DIR = ROOT / 'data/public_v10'
OUT_DIR = ROOT / 'reports/response_learning/v10'

plt.rcParams.update({
    'font.size': 9.5,
    'axes.titlesize': 10.5,
    'axes.labelsize': 9.5,
    'legend.fontsize': 8.0,
    'figure.dpi': 180,
    'axes.spines.top': False,
    'axes.spines.right': False,
})


# ---------------------------------------------------------------------------
# Core Scoring, Bootstrap CIs & Helpers
# ---------------------------------------------------------------------------
def _r2(y: np.ndarray, p: np.ndarray) -> float:
    ss = float(np.sum((y - y.mean()) ** 2))
    return float(1.0 - np.sum((y - p) ** 2) / ss) if ss > 1e-12 else 0.0


def _score(a: dict, pred: np.ndarray, n_boot: int = 300, seed: int = 17) -> dict:
    yt = np.asarray(a['target'], dtype='float64')
    y1 = np.asarray(a['support_logalpha'][:, -1], dtype='float64')
    p = np.asarray(pred, dtype='float64')
    if len(yt) < 3:
        return dict(n_queries=int(len(yt)), n_groups=0, change_R2=np.nan, log_R2=np.nan, raw_R2=np.nan, log_RMSE=np.nan)
    dy_t, dy_p = yt - y1, p - y1
    chg_r2 = _r2(dy_t, dy_p)
    log_r2 = _r2(yt, p)
    raw_t, raw_p = np.exp(np.clip(yt, -10.0, 14.0)), np.exp(np.clip(p, -10.0, 14.0))
    raw_r2 = _r2(raw_t, raw_p)
    log_rmse = float(np.sqrt(np.mean((yt - p) ** 2)))
    rel_err = np.abs(raw_p - raw_t) / np.maximum(raw_t, 1e-9)
    mape = float(100.0 * np.mean(np.minimum(rel_err, 5.0)))
    medape = float(100.0 * np.median(rel_err))

    grp = np.asarray(a['groups'] if ('groups' in a and a['groups'] is not None) else a['mids'], dtype=object)
    df_g = pd.DataFrame({'g': grp, 'sq': (yt - p) ** 2, 'dy_t': dy_t, 'dy_p': dy_p})
    grp_rmse = float(np.sqrt(df_g.groupby('g')['sq'].mean()).mean())

    # Group cluster bootstrap 95% CI on change_R2
    uniq_g, g_inv = np.unique(grp, return_inverse=True)
    n_g = len(uniq_g)
    ci_lo, ci_hi = chg_r2, chg_r2
    if n_g >= 8 and n_boot > 0:
        rng = np.random.default_rng(seed)
        g_idx_lists = [np.flatnonzero(g_inv == gi) for gi in range(n_g)]
        boots = np.empty(n_boot, dtype='float64')
        for b in range(n_boot):
            pick = rng.integers(0, n_g, size=n_g)
            bi = np.concatenate([g_idx_lists[k] for k in pick])
            boots[b] = _r2(dy_t[bi], dy_p[bi])
        ci_lo, ci_hi = float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))

    worst_fam, worst_fam_r2 = 'None', chg_r2
    if 'families' in a and a['families'] is not None:
        fams = np.asarray(a['families'], dtype=object)
        best_low = 1e9
        for fm in np.unique(fams):
            m = fams == fm
            if int(m.sum()) >= 20 and len(np.unique(grp[m])) >= 3:
                fr2 = _r2(dy_t[m], dy_p[m])
                if fr2 < best_low:
                    best_low = fr2
                    worst_fam, worst_fam_r2 = str(fm), float(fr2)

    return dict(
        n_queries=int(len(yt)),
        n_groups=int(n_g),
        change_R2=float(chg_r2),
        change_R2_ci_lo=float(ci_lo),
        change_R2_ci_hi=float(ci_hi),
        log_R2=float(log_r2),
        raw_R2=float(raw_r2),
        log_RMSE=log_rmse,
        group_macro_log_RMSE=grp_rmse,
        MAPE_pct=mape,
        MedAPE_pct=medape,
        worst_family=worst_fam,
        worst_family_change_R2=float(worst_fam_r2),
    )


def _baseline_preds(a: dict) -> dict[str, np.ndarray]:
    t0k = np.maximum(np.asarray(a['support_T'][:, 0], dtype='float64') + 273.15, 2.0)
    t1k = np.maximum(np.asarray(a['support_T'][:, -1], dtype='float64') + 273.15, 2.0)
    tqk = np.maximum(np.asarray(a['query_T'], dtype='float64') + 273.15, 2.0)
    y0 = np.asarray(a['support_logalpha'][:, 0], dtype='float64')
    y1 = np.asarray(a['support_logalpha'][:, -1], dtype='float64')
    log_r = np.log(np.clip(tqk / t1k, 0.01, 50.0))
    dlog_sup = np.where(np.abs(np.log(t1k / t0k)) > 1e-3, np.log(t1k / t0k), 1e-3)
    n_s = np.clip((y1 - y0) / dlog_sup, -3.5, 3.5)
    dt_sup = np.where(np.abs(t1k - t0k) > 4.0, t1k - t0k, 4.0)
    slp = np.clip((y1 - y0) / dt_sup, -0.025, 0.025)
    return {
        'recip_T': y1 - log_r,
        'two_pt_power': y1 + np.clip(n_s * log_r, -3.5, 3.5),
        'linear_T': y1 + np.clip(slp * (tqk - t1k), -3.5, 3.5),
    }


def _subset(a: dict, mask: np.ndarray) -> dict:
    n = len(a['target'])
    return {k: (v[mask] if isinstance(v, np.ndarray) and len(v) == n else v) for k, v in a.items()}


def _non_synthetic(a: dict) -> dict:
    if 'is_synthetic' not in a or a['is_synthetic'] is None:
        return a
    return _subset(a, np.asarray(a['is_synthetic'], dtype='float64') < 0.5)


def _concat_tasks(*parts: dict) -> dict:
    keys = [k for k in parts[0].keys() if isinstance(parts[0][k], np.ndarray) and len(parts[0][k]) == len(parts[0]['target'])]
    out = {}
    for k in keys:
        arrs = [p[k] for p in parts if k in p and p[k] is not None]
        if len(arrs) == len(parts):
            out[k] = np.concatenate(arrs, axis=0)
    return out


def corpus_to_v10_tasks(
    corpus_df: pd.DataFrame,
    anchor_mode: str = 'lowest2',
    min_tq_k: float | None = None,
    max_t1_k: float | None = None,
    max_tq_k: float | None = None,
) -> tuple[dict, pd.DataFrame]:
    """Build v10 tasks from `corpus_v10.parquet` preserving `synthetic`, `doi`, `source`, `shape_class`."""
    c_reset = corpus_df.reset_index(drop=True)
    a, meta = corpus_to_tasks(c_reset, anchor_mode=anchor_mode, min_tq_k=min_tq_k, max_t1_k=max_t1_k)
    cidx = meta['curve_idx'].to_numpy(dtype=int)
    a['is_synthetic'] = c_reset.iloc[cidx]['synthetic'].to_numpy(dtype='float32')
    a['sources'] = c_reset.iloc[cidx]['source'].to_numpy(dtype=object)
    a['dois'] = c_reset.iloc[cidx]['doi'].to_numpy(dtype=object)
    a['shape_class'] = c_reset.iloc[cidx]['shape_class'].to_numpy(dtype=object)
    a['sup_wave'] = np.zeros((len(a['target']), len(SUP_WAVE_NAMES)), dtype='float32')
    if max_tq_k is not None:
        m = (a['query_T'] + 273.15) <= float(max_tq_k)
        a = _subset(a, m)
        meta = meta.iloc[m].reset_index(drop=True)
    return a, meta


def build_cryo_downward_tasks(
    corpus_df: pd.DataFrame,
    min_sup_k: float = 250.0,
    max_tq_k: float | None = None,
    min_tq_k: float | None = None,
) -> dict:
    """Build downward RT->Cryo tasks: highest 2 supports >= min_sup_k predicting lower Tq."""
    sup_t, sup_y, qt, tgt = [], [], [], []
    mfs, grps, fams, is_al, is_syn, srcs, dois = [], [], [], [], [], [], []
    s_elec, q_elec = [], []
    for r in corpus_df.itertuples():
        tk = np.asarray(r.tk, dtype='float64')
        y = np.asarray(r.y, dtype='float64')
        ok_hi = tk >= float(min_sup_k)
        if int(ok_hi.sum()) < 2:
            continue
        hi_idx = np.flatnonzero(ok_hi)
        # Support order: [highest_T, 2nd_highest_T] so T1 is the anchor closest to Cryo
        i0, i1 = int(hi_idx[-1]), int(hi_idx[-2])
        if tk[i0] - tk[i1] < 10.0:
            if len(hi_idx) >= 3:
                i1 = int(hi_idx[-3])
            else:
                continue
        mf = featurize_formula_v9(str(r.composition), str(r.family))
        is_a = 1.0 if r.channel == 'alpha' else 0.0
        syn = 1.0 if bool(r.synthetic) else 0.0
        sig = np.asarray(r.sigma, dtype='float64') if hasattr(r, 'sigma') else np.full_like(tk, np.nan)
        seeb = np.asarray(r.seebeck, dtype='float64') if hasattr(r, 'seebeck') else np.full_like(tk, np.nan)

        def _el_f(idx: int) -> np.ndarray:
            t_v = tk[idx]
            sv, sb = sig[idx], seeb[idx]
            if not (np.isfinite(sv) and sv > 0 and np.isfinite(sb)):
                return np.zeros(6, dtype='float32')
            ke_v = 2.44e-8 * sv * t_v
            return np.asarray([1.0, np.log(max(sv, 1.0)), sb / 100.0, np.log1p(ke_v), sb ** 2 * sv * 1e-6, ke_v], dtype='float32')

        el0, el1 = _el_f(i0), _el_f(i1)
        sup_el = np.array([el0[0] * el1[0], el0[1], el1[1], el1[1] - el0[1], el0[2], el1[2]], dtype='float32')

        t0_c, t1_c = tk[i0] - 273.15, tk[i1] - 273.15
        y0_l, y1_l = np.log(max(y[i0], 1e-6)), np.log(max(y[i1], 1e-6))

        for qi in range(len(tk)):
            if qi in (i0, i1) or tk[qi] >= tk[i1] - 5.0:
                continue
            if max_tq_k is not None and tk[qi] >= float(max_tq_k):
                continue
            if min_tq_k is not None and tk[qi] < float(min_tq_k):
                continue
            q_el = np.zeros(6, dtype='float32')
            qe = _el_f(qi)
            if el1[0] > 0.5 and qe[0] > 0.5:
                q_el = np.asarray([1.0, qe[1] - el1[1], qe[2] - el1[2], qe[3] - el1[3], qe[4], (qe[5] - el1[5]) / max(y[i1], 0.1)], dtype='float32')
            sup_t.append([t0_c, t1_c])
            sup_y.append([y0_l, y1_l])
            qt.append(tk[qi] - 273.15)
            tgt.append(np.log(max(y[qi], 1e-6)))
            mfs.append(mf)
            grps.append(str(r.doi))
            fams.append(str(r.family))
            is_al.append(is_a)
            is_syn.append(syn)
            srcs.append(str(r.source))
            dois.append(str(r.doi))
            s_elec.append(sup_el)
            q_elec.append(q_el)

    n = len(tgt)
    return dict(
        support_T=np.asarray(sup_t, dtype='float32'),
        support_logalpha=np.asarray(sup_y, dtype='float32'),
        query_T=np.asarray(qt, dtype='float32'),
        target=np.asarray(tgt, dtype='float32'),
        mat_feats=np.asarray(mfs, dtype='float32'),
        sup_wave=np.zeros((n, len(SUP_WAVE_NAMES)), dtype='float32'),
        is_alpha=np.asarray(is_al, dtype='float32'),
        is_synthetic=np.asarray(is_syn, dtype='float32'),
        sup_elec=np.asarray(s_elec, dtype='float32'),
        q_elec=np.asarray(q_elec, dtype='float32'),
        mids=np.asarray(dois, dtype=object),
        groups=np.asarray(grps, dtype=object),
        dois=np.asarray(dois, dtype=object),
        families=np.asarray(fams, dtype=object),
        sources=np.asarray(srcs, dtype=object),
    )


class HierarchicalMetaV10:
    """Frozen Public PhysOperatorMetaV10 + Isolated 20%-Group Calibrated Residual Adapter & Conformal."""

    def __init__(self, base_model: PhysOperatorMetaV10, use_waveform: bool = True, ridge_alpha: float = 20.0):
        self.base_model = base_model
        self.use_waveform = use_waveform
        self.ridge_alpha = float(ridge_alpha)

    def _adapter_X(self, a: dict, base_exp: dict) -> tuple[np.ndarray, np.ndarray]:
        b = build_feature_bundle_v10(
            a,
            use_materials=self.base_model.use_materials,
            use_waveform=self.use_waveform,
            use_query_elec=self.base_model.use_query_elec,
            cp_bridge=self.base_model.cp_bridge,
            use_cp_bridge=self.base_model.use_cp_bridge,
            use_phys_basis=self.base_model.use_phys_basis,
        )
        t1k = np.maximum(np.asarray(a['support_T'][:, -1], dtype='float64') + 273.15, 2.0)
        tqk = np.maximum(np.asarray(a['query_T'], dtype='float64') + 273.15, 2.0)
        tau_gate = (
            np.minimum(1.0, np.abs(np.asarray(a['query_T'], dtype='float64') - np.asarray(a['support_T'][:, -1], dtype='float64')) / 4.0)
            * _epistemic_cryo_gate_v10(a, getattr(self.base_model.cat_, 'q01_t1k_', 10.0))
        )
        # Compact 7-dim physical domain-shift adapter prevents overfitting on ~90-query 20% batch
        X = np.hstack([
            b['B_phys'][:, [0, 1, 2, 7, 9]],
            np.log(np.clip(tqk / t1k, 0.01, 50.0))[:, None],
            b['recip_dy'][:, None],
        ]).astype('float64')
        return X, tau_gate

    def calibrate_domain(self, a_cal: dict, alpha: float = 0.10) -> dict:
        base_exp = self.base_model.explain(a_cal)
        X, tau_gate = self._adapter_X(a_cal, base_exp)
        resid = np.asarray(a_cal['target'], dtype='float64') - base_exp['logalpha']
        y_norm = resid / np.where(tau_gate > 0.05, tau_gate, 1.0)
        grps = np.asarray(a_cal['groups'], dtype=object)
        n_g = len(np.unique(grps))

        # Select ridge penalty strictly by internal GroupKFold inside the isolated 20% batch
        best_a, best_mse = 150.0, 1e9
        if n_g >= 5:
            gkf = GroupKFold(n_splits=min(5, n_g))
            for cand_a in (25.0, 80.0, 200.0, 500.0):
                errs = []
                for tr, va in gkf.split(X, resid, groups=grps):
                    sc_i = RobustScaler().fit(X[tr])
                    ad_i = Ridge(alpha=cand_a).fit(np.clip(sc_i.transform(X[tr]), -8.0, 8.0), y_norm[tr])
                    dp = np.clip(ad_i.predict(np.clip(sc_i.transform(X[va]), -8.0, 8.0)) * tau_gate[va], -1.0, 1.0)
                    errs.append(float(np.mean((resid[va] - dp) ** 2)))
                if np.mean(errs) < best_mse:
                    best_mse, best_a = float(np.mean(errs)), cand_a
        self.ridge_alpha = best_a
        self.scaler_ = RobustScaler().fit(X)
        Xs = np.clip(self.scaler_.transform(X), -8.0, 8.0)
        self.adapter_ = Ridge(alpha=self.ridge_alpha).fit(Xs, y_norm)

        # Nested group OOF conformal calibration inside the isolated 20% batch (non-circular!)
        oof_pred = base_exp['logalpha'].copy()
        if n_g >= 5:
            gkf = GroupKFold(n_splits=min(5, n_g))
            for tr, va in gkf.split(X, resid, groups=grps):
                sc_i = RobustScaler().fit(X[tr])
                ad_i = Ridge(alpha=self.ridge_alpha).fit(np.clip(sc_i.transform(X[tr]), -8.0, 8.0), y_norm[tr])
                delta_va = np.clip(ad_i.predict(np.clip(sc_i.transform(X[va]), -8.0, 8.0)) * tau_gate[va], -1.0, 1.0)
                oof_pred[va] = base_exp['logalpha'][va] + delta_va

        err = np.abs(np.asarray(a_cal['target'], dtype='float64') - oof_pred)
        sigma = np.maximum(0.03 + base_exp['epistemic_std'], 1e-4)
        scores = np.sort(err / sigma)
        k = min(max(int(np.ceil((len(scores) + 1) * (1.0 - alpha))), 1), len(scores))
        self.q90_scale_ = float(scores[k - 1])
        return {'n_cal_queries': int(len(scores)), 'n_cal_groups': int(n_g), 'q90_scale': self.q90_scale_, 'selected_alpha': self.ridge_alpha}

    def explain(self, a: dict) -> dict:
        exp = self.base_model.explain(a)
        X, tau_gate = self._adapter_X(a, exp)
        Xs = np.clip(self.scaler_.transform(X), -10.0, 10.0)
        delta = np.clip(self.adapter_.predict(Xs) * tau_gate, -1.2, 1.2)
        pred = exp['logalpha'] + delta
        sigma = np.maximum(0.03 + exp['epistemic_std'], 1e-4)
        hw = self.q90_scale_ * sigma
        out = dict(exp)
        out['logalpha'] = pred
        out['zero_shot_logalpha'] = exp['logalpha']
        out['ci90_half_width_log'] = hw
        out['ci90_low_log'] = pred - hw
        out['ci90_high_log'] = pred + hw
        return out

    def predict(self, a: dict) -> np.ndarray:
        return self.explain(a)['logalpha']


# ---------------------------------------------------------------------------
# Experiments 0 - 5
# ---------------------------------------------------------------------------
def run_exp0_cpbridge(cp_df: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    print('\n=== [Exp 0] CpBridgeV10 5-Fold DOI-Isolated CV (cp_rho_corpus) ===', flush=True)
    gkf = GroupKFold(n_splits=5)
    rows = []
    for f, (tr, te) in enumerate(gkf.split(cp_df, groups=cp_df['doi'])):
        cb = CpBridgeV10().fit(cp_df.iloc[tr])
        st = cb.evaluate_cp_slopes(cp_df.iloc[te])
        st['fold'] = f
        rows.append(st)
    df_r = pd.DataFrame(rows)
    res = dict(
        n_curves=int(len(cp_df)),
        n_pairs=int(df_r['n_pairs'].sum()),
        mean_cpbridge_dlnCp_r2=float(df_r['cpbridge_dlnCp_r2'].mean()),
        mean_heuristic_dlnCp_r2=float(df_r['heuristic_dlnCp_r2'].mean()),
        mean_cpbridge_rmse=float(df_r['cpbridge_dlnCp_rmse'].mean()),
    )
    print('  CpBridge summary:', res, flush=True)
    return res, df_r


def _fit_eval_v8(a_tr: dict, a_te: dict, seed: int = 17, epochs: int = 120, max_n: int = 6000) -> np.ndarray:
    """Evaluate O(N^2) v8 PhysHybridAI on a stratified <=6k subset (full v8 CatBoost evaluated separately)."""
    n_tr = len(a_tr['target'])
    if n_tr > max_n:
        rng = np.random.default_rng(seed)
        idx = rng.choice(n_tr, size=max_n, replace=False)
        a_tr8 = _subset(a_tr, idx)
    else:
        a_tr8 = dict(a_tr)
    a_te8 = dict(a_te)
    a_tr8['mat_feats'] = np.asarray(a_tr8['mat_feats'], dtype='float32')[:, :11]
    a_te8['mat_feats'] = np.asarray(a_te8['mat_feats'], dtype='float32')[:, :11]
    m = build_v8_model('v8_hybrid_5545_mat', seed=seed, epochs=epochs).fit(a_tr8)
    return m.predict(a_te8)


def _fit_eval_v8_catboost_full(a_tr: dict, a_te: dict, seed: int = 17) -> np.ndarray:
    a_tr8 = dict(a_tr)
    a_te8 = dict(a_te)
    a_tr8['mat_feats'] = np.asarray(a_tr8['mat_feats'], dtype='float32')[:, :11]
    a_te8['mat_feats'] = np.asarray(a_te8['mat_feats'], dtype='float32')[:, :11]
    m = build_v8_model('v8_catboost_mat', seed=seed).fit(a_tr8)
    return m.predict(a_te8)


def run_exp1_public_5fold(a_pub: dict, cp_df: pd.DataFrame, seed: int = 17) -> tuple[pd.DataFrame, dict]:
    print('\n=== [Exp 1] Public 5-Fold Zero-DOI Nested GroupKFold (Full Baseline Ladder) ===', flush=True)
    gkf = GroupKFold(n_splits=5)
    grps = a_pub['dois']
    oof_preds: dict[str, np.ndarray] = {}
    models = ['recip_T', 'two_pt_power', 'linear_T', 'no_phys_CatBoost', 'no_phys_MLP', 'v8_PhysHybrid_6k', 'v8_CatBoost_Full', 'v9_PhysHybrid', 'v10_PhysOperatorMeta']
    n = len(a_pub['target'])
    for k in models:
        oof_preds[k] = np.full(n, np.nan, dtype='float64')

    t_s = time.perf_counter()
    for f, (tr, te) in enumerate(gkf.split(a_pub['target'], groups=grps)):
        a_tr = _subset(a_pub, tr)
        # Strictly exclude synthetic=True rows from test fold evaluations
        te_mask = np.zeros(n, dtype=bool)
        te_mask[te] = True
        te_real_mask = te_mask & (a_pub['is_synthetic'] < 0.5)
        a_te = _subset(a_pub, te_real_mask)

        # Fit CpBridge strictly excluding test fold DOIs
        te_dois = set(np.unique(a_te['dois']).tolist())
        cb_f = CpBridgeV10().fit(cp_df, exclude_dois=te_dois)

        bp = _baseline_preds(a_te)
        for bk, bv in bp.items():
            oof_preds[bk][te_real_mask] = bv

        m_np_cat = CausalCatBoostV10(use_phys_basis=False, cp_bridge=cb_f, seed=seed + f, iterations=500).fit(a_tr)
        oof_preds['no_phys_CatBoost'][te_real_mask] = m_np_cat.predict(a_te)

        m_np_mlp = PhysOperatorNetV10(use_phys_basis=False, cp_bridge=cb_f, seed=seed + f, epochs=24, n_bags=1).fit(a_tr)
        oof_preds['no_phys_MLP'][te_real_mask] = m_np_mlp.predict(a_te)

        oof_preds['v8_PhysHybrid_6k'][te_real_mask] = _fit_eval_v8(a_tr, a_te, seed=seed + f, epochs=120)
        oof_preds['v8_CatBoost_Full'][te_real_mask] = _fit_eval_v8_catboost_full(a_tr, a_te, seed=seed + f)

        m_v9 = PhysHybridV9(seed=seed + f, epochs=22, iterations=450).fit(a_tr)
        oof_preds['v9_PhysHybrid'][te_real_mask] = m_v9.predict(a_te)

        m_v10 = PhysOperatorMetaV10(cp_bridge=cb_f, seed=seed + f, epochs=22, iterations=450).fit(a_tr)
        oof_preds['v10_PhysOperatorMeta'][te_real_mask] = m_v10.predict(a_te)
        print(f'  Fold {f}: real test q={te_real_mask.sum()}, v10 change_R2={_score(a_te, oof_preds["v10_PhysOperatorMeta"][te_real_mask], n_boot=0)["change_R2"]:.4f} ({time.perf_counter()-t_s:.1f}s)', flush=True)

    eval_mask = np.isfinite(oof_preds['v10_PhysOperatorMeta'])
    a_eval = _subset(a_pub, eval_mask)

    summary_rows = []
    for k in models:
        sc = _score(a_eval, oof_preds[k][eval_mask], seed=seed)
        sc['model'] = k
        sc['regime'] = 'All_Public_NonSyn'
        summary_rows.append(sc)

    # Key subset breakdowns inside unseen-DOI real OOF
    tk_q = a_eval['query_T'] + 273.15
    sub_defs = {
        'Real_Alpha_All': a_eval['is_alpha'] > 0.5,
        'Real_Alpha_NonSD2': (a_eval['is_alpha'] > 0.5) & (a_eval['sources'] != 'Starrydata2'),
        'Beyond_500C': tk_q > 773.15,
        'Ultra_800C': tk_q > 1073.15,
        'Cryo_lt250K': tk_q < 250.0,
    }
    for sh in np.unique(a_eval['shape_class']):
        sub_defs[f'Shape_{sh}'] = a_eval['shape_class'] == sh

    break_rows = []
    for sname, m in sub_defs.items():
        if int(m.sum()) < 20:
            continue
        sub_a = _subset(a_eval, m)
        for k in ['recip_T', 'two_pt_power', 'v9_PhysHybrid', 'v10_PhysOperatorMeta']:
            sc = _score(sub_a, oof_preds[k][eval_mask][m], n_boot=150, seed=seed)
            sc['model'] = k
            sc['regime'] = sname
            break_rows.append(sc)

    df_all = pd.DataFrame(summary_rows + break_rows)
    return df_all, dict(n_oof_real_queries=int(eval_mask.sum()), n_oof_real_dois=int(len(np.unique(a_eval['dois']))))


def run_exp2_out_of_regime(corpus_df: pd.DataFrame, cp_df: pd.DataFrame, seed: int = 17) -> pd.DataFrame:
    print('\n=== [Exp 2] True Out-of-Regime Thermal Extrapolation (Zero Target-Regime Leakage) ===', flush=True)
    rows = []

    # 2a. Strict Beyond-500C: Train ONLY on Tq <= 500 C (<=773.15 K), Test ONLY on unseen DOI non-syn 500-1500 C
    all_dois = corpus_df['doi'].unique()
    rng = np.random.default_rng(seed)
    rng.shuffle(all_dois)
    split_cut = int(0.80 * len(all_dois))
    tr_dois, te_dois = set(all_dois[:split_cut]), set(all_dois[split_cut:])

    df_tr_500 = corpus_df[corpus_df['doi'].isin(tr_dois)].copy()
    df_te_500 = corpus_df[corpus_df['doi'].isin(te_dois) & (~corpus_df['synthetic'])].copy()
    a_tr_500, _ = corpus_to_v10_tasks(df_tr_500, anchor_mode='lowest2', max_tq_k=773.15)
    a_te_500, _ = corpus_to_v10_tasks(df_te_500, anchor_mode='lowest2', min_tq_k=773.15, max_t1_k=773.15, max_tq_k=1773.15)
    # Include external real HiTRACE / KIT Beyond-500C if present in te_dois or hold KIT/HiTRACE real alpha in te
    cb_500 = CpBridgeV10().fit(cp_df, exclude_dois=te_dois)

    bp5 = _baseline_preds(a_te_500)
    m_np5 = CausalCatBoostV10(use_phys_basis=False, cp_bridge=cb_500, seed=seed, iterations=500).fit(a_tr_500)
    m9 = PhysHybridV9(seed=seed, epochs=28, iterations=600).fit(a_tr_500)
    m10 = PhysOperatorMetaV10(cp_bridge=cb_500, seed=seed, epochs=28, iterations=600).fit(a_tr_500)
    preds_500 = {**bp5, 'no_phys_CatBoost': m_np5.predict(a_te_500), 'v9_PhysHybrid': m9.predict(a_te_500), 'v10_PhysOperatorMeta': m10.predict(a_te_500)}
    for k, pv in preds_500.items():
        sc = _score(a_te_500, pv, seed=seed)
        sc['model'] = k
        sc['regime'] = 'Strict_Beyond500C_Train_le500C'
        rows.append(sc)
    print(f'  Beyond-500C (tr={len(a_tr_500["target"])}, te={len(a_te_500["target"])}): v10 chgR2={rows[-1]["change_R2"]:.4f} vs v9={rows[-2]["change_R2"]:.4f}', flush=True)

    # 2b. Strict Cryogenic (<250 K): Train downward ONLY >=250 K, Test unseen DOI non-syn Tq < 250 K
    a_tr_cry = build_cryo_downward_tasks(df_tr_500, min_sup_k=250.0, min_tq_k=250.0)
    a_te_cry = build_cryo_downward_tasks(df_te_500, min_sup_k=250.0, max_tq_k=250.0, min_tq_k=10.0)
    bpc = _baseline_preds(a_te_cry)
    m_npc = CausalCatBoostV10(use_phys_basis=False, cp_bridge=cb_500, seed=seed, iterations=500).fit(a_tr_cry)
    # Note: PhysHybridV9's v8 local_specialist rejects downward cryo, so evaluate v9's core CausalCatBoostV9
    c9c = CausalCatBoostV9(seed=seed, iterations=600).fit(a_tr_cry)
    m10c = PhysOperatorMetaV10(cp_bridge=cb_500, seed=seed, epochs=28, iterations=600).fit(a_tr_cry)
    preds_cry = {**bpc, 'no_phys_CatBoost': m_npc.predict(a_te_cry), 'v9_CoreCatBoost': c9c.predict(a_te_cry), 'v10_PhysOperatorMeta': m10c.predict(a_te_cry)}
    for k, pv in preds_cry.items():
        sc = _score(a_te_cry, pv, seed=seed)
        sc['model'] = k
        sc['regime'] = 'Strict_Cryo_lt250K_Train_ge250K'
        rows.append(sc)
    print(f'  True Cryo <250K (tr={len(a_tr_cry["target"])}, te={len(a_te_cry["target"])}): v10 chgR2={rows[-1]["change_R2"]:.4f} vs recip_T={rows[-5]["change_R2"]:.4f}', flush=True)
    return pd.DataFrame(rows)


def _fit_eval_v9_core(a_tr: dict, a_te: dict, seed: int = 17, epochs: int = 22, iterations: int = 450) -> np.ndarray:
    """Evaluate v9's dual CausalCatBoostV9 + PhysNeuralV9 without triggering O(N^2) v8 specialist OOM."""
    c9 = CausalCatBoostV9(seed=seed, iterations=iterations).fit(a_tr)
    n9 = PhysNeuralV9(seed=seed, epochs=epochs).fit(a_tr)
    p = 0.65 * c9.predict(a_te) + 0.35 * n9.predict(a_te)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return p


def run_exp3_zero_doi_lofo(a_pub: dict, cp_df: pd.DataFrame, seed: int = 17) -> pd.DataFrame:
    print('\n=== [Exp 3] 14-Family True Zero-DOI Public LOFO ===', flush=True)
    target_fams = [
        'Bi2Te3_Chalcogenide', 'PbTe_Chalcogenide', 'Skutterudite', 'HalfHeusler',
        'GeTe_Chalcogenide', 'SnSe_Chalcogenide', 'Cu_Chalcogenide', 'Mg_Zintl_Silicide',
        'Clathrate_GaGe', 'Oxide_Compound', 'Metal_Alloy', 'Nitride_Carbide_Boride',
        'SiGe_Alloy', 'Carbon_Graphite',
    ]
    fams_arr = np.asarray(a_pub['families'], dtype=object)
    dois_arr = np.asarray(a_pub['dois'], dtype=object)
    rows = []
    for idx, fam in enumerate(target_fams):
        te_mask = (fams_arr == fam) & (a_pub['is_synthetic'] < 0.5)
        if int(te_mask.sum()) < 30:
            continue
        te_dois = set(np.unique(dois_arr[te_mask]).tolist())
        # Strict Zero-DOI isolation: exclude target family AND any shared DOIs from training!
        tr_mask = (fams_arr != fam) & (~np.isin(dois_arr, list(te_dois)))
        a_tr = _subset(a_pub, tr_mask)
        a_te = _subset(a_pub, te_mask)
        cb_f = CpBridgeV10().fit(cp_df, exclude_dois=te_dois)
        bp = _baseline_preds(a_te)
        p9 = _fit_eval_v9_core(a_tr, a_te, seed=seed + idx, epochs=18, iterations=350)
        m10 = PhysOperatorMetaV10(cp_bridge=cb_f, seed=seed + idx, epochs=18, iterations=350).fit(a_tr)
        preds = {'recip_T': bp['recip_T'], 'v9_PhysHybrid': p9, 'v10_PhysOperatorMeta': m10.predict(a_te)}
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        for mk, pv in preds.items():
            sc = _score(a_te, pv, n_boot=150, seed=seed)
            sc['model'] = mk
            sc['family'] = fam
            sc['excluded_shared_dois'] = int(len(te_dois))
            rows.append(sc)
        print(f'  LOFO {fam:24s} (q={te_mask.sum():5d}, dois={len(te_dois):4d}): recip={rows[-3]["change_R2"]:.4f} v9={rows[-2]["change_R2"]:.4f} v10={rows[-1]["change_R2"]:.4f}', flush=True)
    return pd.DataFrame(rows)


def run_exp4_zem_ablation(a_pub: dict, cp_df: pd.DataFrame, seed: int = 17) -> pd.DataFrame:
    print('\n=== [Exp 4] Paired ZEM (kappa + sigma + S) vs Cold Extrapolation ===', flush=True)
    has_q_elec = a_pub['q_elec'][:, 0] > 0.5
    real_zem = has_q_elec & (a_pub['is_synthetic'] < 0.5)
    a_zem_real = _subset(a_pub, real_zem)
    all_dois = np.unique(a_pub['dois'])
    zem_dois = np.unique(a_zem_real['dois'])
    rng = np.random.default_rng(seed)
    rng.shuffle(zem_dois)
    te_dois = set(zem_dois[:int(0.25 * len(zem_dois))].tolist())
    tr_mask = ~np.isin(a_pub['dois'], list(te_dois))
    te_mask = real_zem & np.isin(a_pub['dois'], list(te_dois))

    a_tr = _subset(a_pub, tr_mask)
    a_te = _subset(a_pub, te_mask)
    cb_z = CpBridgeV10().fit(cp_df, exclude_dois=te_dois)

    m_cold = PhysOperatorMetaV10(use_query_elec=False, cp_bridge=cb_z, seed=seed, epochs=24, iterations=500).fit(a_tr)
    m_zem = PhysOperatorMetaV10(use_query_elec=True, cp_bridge=cb_z, seed=seed, epochs=24, iterations=500).fit(a_tr)
    bp = _baseline_preds(a_te)
    rows = []
    for k, pv in [('recip_T', bp['recip_T']), ('v10_Cold', m_cold.predict(a_te)), ('v10_ZEM_Coupled', m_zem.predict(a_te))]:
        sc = _score(a_te, pv, seed=seed)
        sc['model'] = k
        sc['regime'] = 'Paired_ZEM_Unseen_DOI'
        rows.append(sc)
    print('  ZEM ablation:', {r['model']: round(r['change_R2'], 4) for r in rows}, flush=True)
    return pd.DataFrame(rows)


def run_exp5_cross_instrument_and_discovery(
    corpus_df: pd.DataFrame,
    a_pub: dict,
    cp_df: pd.DataFrame,
    seed: int = 17,
) -> dict:
    print('\n=== [Exp 5] Cross-Instrument (KIT LFA-457 + Local LFA-467) & Discovery ===', flush=True)

    # 5a. External KIT LFA-457 Quartz (exclude KIT DOI from pretraining strictly)
    kit_doi = '10.35097/1215'
    a_pub_no_kit = _subset(a_pub, a_pub['dois'] != kit_doi)
    a_kit = _subset(a_pub, (a_pub['dois'] == kit_doi) & (a_pub['is_synthetic'] < 0.5))
    cb_no_kit = CpBridgeV10().fit(cp_df, exclude_dois={kit_doi})
    m10_no_kit = PhysOperatorMetaV10(cp_bridge=cb_no_kit, seed=seed, epochs=26, iterations=600).fit(a_pub_no_kit)
    p9_kit = _fit_eval_v9_core(a_pub_no_kit, a_kit, seed=seed, epochs=26, iterations=600)
    bp_kit = _baseline_preds(a_kit)
    kit_rows = []
    for k, pv in [('recip_T', bp_kit['recip_T']), ('two_pt_power', bp_kit['two_pt_power']), ('v9_ZeroShot', p9_kit), ('v10_ZeroShot', m10_no_kit.predict(a_kit))]:
        sc = _score(a_kit, pv, n_boot=200, seed=seed)
        sc['model'] = k
        sc['regime'] = 'External_KIT_LFA457_Quartz'
        kit_rows.append(sc)
    print('  KIT LFA-457 Quartz:', {r['model']: round(r['change_R2'], 4) for r in kit_rows}, flush=True)

    # 5b. Load Local LFA-467 & Fit Public-Only Frozen Model (ZERO local data in pretraining!)
    q_frame, a_loc_all = local_lfa_to_v10_tasks(DEFAULT_CACHE, DEFAULT_DATA)
    non_ref = ~a_loc_all['is_reference']
    a_loc = _subset(a_loc_all, non_ref)
    a_ref = _subset(a_loc_all, a_loc_all['is_reference'])
    qf_loc = q_frame.loc[non_ref].reset_index(drop=True)

    cb_full = CpBridgeV10().fit(cp_df)
    m10_pub = PhysOperatorMetaV10(cp_bridge=cb_full, seed=seed, epochs=30, iterations=700).fit(a_pub)
    p9_loc = _fit_eval_v9_core(a_pub, a_loc, seed=seed, epochs=28, iterations=600)

    # Strict Zero-Shot Local Evaluation (547 non-ref curves + 71 ref curves)
    bp_loc = _baseline_preds(a_loc)
    exp_zs = m10_pub.explain(a_loc)
    zs_rows = []
    for k, pv in [('recip_T', bp_loc['recip_T']), ('two_pt_power', bp_loc['two_pt_power']), ('linear_T', bp_loc['linear_T']), ('v9_ZeroShot', p9_loc), ('v10_ZeroShot', exp_zs['logalpha'])]:
        sc = _score(a_loc, pv, seed=seed)
        sc['model'] = k
        sc['regime'] = 'Local_LFA467_ZeroShot_NonRef'
        zs_rows.append(sc)
    sc_ref = _score(a_ref, m10_pub.predict(a_ref), seed=seed)
    sc_ref['model'] = 'v10_ZeroShot_PyroceramRef'
    sc_ref['regime'] = 'Local_LFA467_ZeroShot_Ref'
    zs_rows.append(sc_ref)
    print('  Local LFA-467 Zero-Shot:', {r['model']: round(r['change_R2'], 4) for r in zs_rows[:5]}, flush=True)

    # 5c. Isolated 20%-Group Calibrated HierarchicalMetaV10 (5 seeds -> 80% unseen groups) + Conformal 90%
    uniq_loc_g = np.unique(a_loc['groups'])
    cal_rows = []
    conf_records = []
    for s_i in range(5):
        rng_s = np.random.default_rng(seed + 100 * s_i)
        perm_g = rng_s.permutation(uniq_loc_g)
        n_cal_g = max(12, int(round(0.20 * len(perm_g))))
        cal_g = set(perm_g[:n_cal_g].tolist())
        m_cal = np.isin(a_loc['groups'], list(cal_g))
        a_cal = _subset(a_loc, m_cal)
        a_unseen = _subset(a_loc, ~m_cal)

        hm = HierarchicalMetaV10(m10_pub, use_waveform=True, ridge_alpha=20.0)
        cinfo = hm.calibrate_domain(a_cal, alpha=0.10)
        exp_u = hm.explain(a_unseen)
        sc_u = _score(a_unseen, exp_u['logalpha'], n_boot=200, seed=seed + s_i)
        sc_u['model'] = 'v10_Hierarchical_20pctCal'
        sc_u['seed_split'] = s_i
        sc_u['regime'] = 'Local_LFA467_80pctUnseen'

        cov90 = float(np.mean((a_unseen['target'] >= exp_u['ci90_low_log']) & (a_unseen['target'] <= exp_u['ci90_high_log'])))
        # Also evaluate zero-shot on exact same 80% unseen groups for apples-to-apples pairing
        sc_zs80 = _score(a_unseen, exp_u['zero_shot_logalpha'], n_boot=0)
        sc_zs80['model'] = 'v10_ZeroShot_on_same80pct'
        sc_zs80['seed_split'] = s_i
        sc_zs80['regime'] = 'Local_LFA467_80pctUnseen'
        cal_rows.extend([sc_zs80, sc_u])
        conf_records.append({
            'split_seed': s_i,
            'n_cal_groups': cinfo['n_cal_groups'],
            'q90_scale': cinfo['q90_scale'],
            'unseen_coverage_90': cov90,
            'mean_ci90_half_width_log': float(np.mean(exp_u['ci90_half_width_log'])),
            'median_rel_half_width_pct': float(100.0 * np.median(np.expm1(exp_u['ci90_half_width_log']))),
        })
    print(f'  20%-Cal Hierarchical 5-seed mean chgR2: {np.mean([r["change_R2"] for r in cal_rows if r["model"]=="v10_Hierarchical_20pctCal"]):.4f} | mean 90% cov: {np.mean([c["unseen_coverage_90"] for c in conf_records]):.3f}', flush=True)

    # 5d. Local 5-Fold Group CV (Joint Public + 4/5 Local -> 1/5 Unseen Local) & Ablations + Negative Controls
    gkf_loc = GroupKFold(n_splits=5)
    ablation_configs = [
        ('Full_v10_Joint', dict(use_materials=True, use_waveform=True, use_cp_bridge=True, use_phys_basis=True, use_raw_curves=False, pub_pre=True)),
        ('Abl_No_Waveform', dict(use_materials=True, use_waveform=False, use_cp_bridge=True, use_phys_basis=True, use_raw_curves=False, pub_pre=True)),
        ('Abl_No_Chem', dict(use_materials=False, use_waveform=True, use_cp_bridge=True, use_phys_basis=True, use_raw_curves=False, pub_pre=True)),
        ('Abl_No_CpBridge', dict(use_materials=True, use_waveform=True, use_cp_bridge=False, use_phys_basis=True, use_raw_curves=False, pub_pre=True)),
        ('Abl_No_PhysBasis', dict(use_materials=True, use_waveform=True, use_cp_bridge=True, use_phys_basis=False, use_raw_curves=False, pub_pre=True)),
        ('Abl_LocalOnly_NoPub', dict(use_materials=True, use_waveform=True, use_cp_bridge=True, use_phys_basis=True, use_raw_curves=False, pub_pre=False)),
        ('Abl_LocalOnly_RawCNN', dict(use_materials=True, use_waveform=True, use_cp_bridge=True, use_phys_basis=True, use_raw_curves=True, pub_pre=False)),
    ]

    # Sample stratified 35k public subset for joint ablation speed while keeping ALL real alpha + balanced kappa
    rng_j = np.random.default_rng(seed)
    real_a_idx = np.flatnonzero((a_pub['is_alpha'] > 0.5) & (a_pub['is_synthetic'] < 0.5))
    oth_idx = np.flatnonzero(~((a_pub['is_alpha'] > 0.5) & (a_pub['is_synthetic'] < 0.5)))
    keep_pub = np.concatenate([real_a_idx, rng_j.choice(oth_idx, size=min(40000, len(oth_idx)), replace=False)])
    a_pub_joint = _subset(a_pub, keep_pub)
    # Prefix local groups/mids so they never collide with public IDs
    a_loc_pref = dict(a_loc)
    a_loc_pref['groups'] = np.asarray([f'locg_{g}' for g in a_loc['groups']], dtype=object)
    a_loc_pref['mids'] = np.asarray([f'loc_{m}' for m in a_loc['mids']], dtype=object)
    a_loc_pref['dois'] = a_loc_pref['mids']
    a_loc_pref['sources'] = np.full(len(a_loc['target']), 'Local_LFA467', dtype=object)
    a_loc_pref['shape_class'] = np.full(len(a_loc['target']), 'local', dtype=object)

    ablation_rows = []
    oof_full_v10 = np.full(len(a_loc['target']), np.nan, dtype='float64')
    oof_no_wf = np.full(len(a_loc['target']), np.nan, dtype='float64')
    for cfg_name, kw in ablation_configs:
        oof = np.full(len(a_loc['target']), np.nan, dtype='float64')
        for f, (tr, va) in enumerate(gkf_loc.split(a_loc['target'], groups=a_loc['groups'])):
            a_tr_l = _subset(a_loc_pref, tr)
            a_va_l = _subset(a_loc, va)
            a_fit = _concat_tasks(a_pub_joint, a_tr_l) if kw['pub_pre'] else a_tr_l
            m = PhysOperatorMetaV10(
                use_materials=kw['use_materials'],
                use_waveform=kw['use_waveform'],
                use_raw_curves=kw['use_raw_curves'],
                cp_bridge=cb_full,
                use_cp_bridge=kw['use_cp_bridge'],
                use_phys_basis=kw['use_phys_basis'],
                seed=seed + f,
                epochs=26 if kw['pub_pre'] else 32,
                iterations=500 if kw['pub_pre'] else 350,
            ).fit(a_fit)
            oof[va] = m.predict(a_va_l)
        if cfg_name == 'Full_v10_Joint':
            oof_full_v10 = oof.copy()
        elif cfg_name == 'Abl_No_Waveform':
            oof_no_wf = oof.copy()
        sc = _score(a_loc, oof, seed=seed)
        sc['model'] = cfg_name
        sc['category'] = 'Ablation_5Fold_LocalCV'
        ablation_rows.append(sc)
        print(f'  {cfg_name:22s}: chgR2={sc["change_R2"]:.4f} [{sc["change_R2_ci_lo"]:.4f}, {sc["change_R2_ci_hi"]:.4f}] | RMSE={sc["log_RMSE"]:.4f}', flush=True)

    # Waveform-Permuted & Negative Controls on identical 5-Fold Local CV
    rng_n = np.random.default_rng(seed + 99)
    # 1) Waveform-Permuted test on trained Full_v10_Joint? Let's do a direct 5-fold permutation check
    oof_wf_perm = np.full(len(a_loc['target']), np.nan, dtype='float64')
    oof_lbl_perm = np.full(len(a_loc['target']), np.nan, dtype='float64')
    oof_fam_shuf = np.full(len(a_loc['target']), np.nan, dtype='float64')
    oof_rand_anc = np.full(len(a_loc['target']), np.nan, dtype='float64')
    oof_rand_ord = np.full(len(a_loc['target']), np.nan, dtype='float64')

    for f, (tr, va) in enumerate(gkf_loc.split(a_loc['target'], groups=a_loc['groups'])):
        a_tr_l = _subset(a_loc_pref, tr)
        a_va_l = _subset(a_loc, va)
        m_ref = PhysOperatorMetaV10(cp_bridge=cb_full, seed=seed + f, epochs=24, iterations=400).fit(_concat_tasks(a_pub_joint, a_tr_l))

        # Waveform-Permuted at test time
        a_va_wp = dict(a_va_l)
        a_va_wp['sup_wave'] = a_va_l['sup_wave'][rng_n.permutation(len(a_va_l['target']))]
        oof_wf_perm[va] = m_ref.predict(a_va_wp)

        # Family/Chemistry-Shuffled on test
        a_va_fs = dict(a_va_l)
        a_va_fs['mat_feats'] = a_va_l['mat_feats'][rng_n.permutation(len(a_va_l['target']))]
        oof_fam_shuf[va] = m_ref.predict(a_va_fs)

        # Label-Permuted training (change target shuffled across local training curves, testing on real)
        a_tr_lp = dict(a_tr_l)
        dy_perm = (a_tr_l['target'] - a_tr_l['support_logalpha'][:, -1])[rng_n.permutation(len(a_tr_l['target']))]
        a_tr_lp['target'] = a_tr_l['support_logalpha'][:, -1] + dy_perm
        m_lp = PhysOperatorMetaV10(cp_bridge=cb_full, seed=seed + f, epochs=22, iterations=300).fit(a_tr_lp)
        oof_lbl_perm[va] = m_lp.predict(a_va_l)

        # Random-Anchor on test: replace y1 with shuffled y1 across test set -> evaluate original target
        a_va_ra = dict(a_va_l)
        a_va_ra['support_logalpha'] = a_va_l['support_logalpha'][rng_n.permutation(len(a_va_l['target']))]
        oof_rand_anc[va] = m_ref.predict(a_va_ra)

        # Random-T-Order: swap T0 <-> T1
        a_va_ro = dict(a_va_l)
        a_va_ro['support_T'] = a_va_l['support_T'][:, ::-1].copy()
        a_va_ro['support_logalpha'] = a_va_l['support_logalpha'][:, ::-1].copy()
        oof_rand_ord[va] = m_ref.predict(a_va_ro)

    for nm, pr in [
        ('Ctrl_WaveformPermuted', oof_wf_perm),
        ('Ctrl_ChemFamilyShuffled', oof_fam_shuf),
        ('Ctrl_LabelPermutation_Local', oof_lbl_perm),
        ('Ctrl_RandomAnchor', oof_rand_anc),
        ('Ctrl_RandomTOrder', oof_rand_ord),
    ]:
        sc = _score(a_loc, pr, seed=seed)
        sc['model'] = nm
        sc['category'] = 'Negative_Control'
        ablation_rows.append(sc)
        print(f'  {nm:26s}: chgR2={sc["change_R2"]:.4f} | RMSE={sc["log_RMSE"]:.4f}', flush=True)

    # 5e. Local LOFO (5 target families) + Leave-One-Year-Out + Leave-One-Customer-Out
    loc_lofo_rows = []
    for fam in ['Clathrate_GaGe', 'Be_Series', 'Graphite_CNT', 'MoSi2_Composite', 'Ni_Superalloy']:
        m_te = a_loc['families'] == fam
        if int(m_te.sum()) < 10:
            continue
        a_tr_l = _subset(a_loc_pref, ~m_te)
        a_te_l = _subset(a_loc, m_te)
        m_lf = PhysOperatorMetaV10(cp_bridge=cb_full, seed=seed, epochs=26, iterations=500).fit(_concat_tasks(a_pub_joint, a_tr_l))
        bp_lf = _baseline_preds(a_te_l)
        for mk, pv in [('recip_T', bp_lf['recip_T']), ('v10_ZeroShot', m10_pub.predict(a_te_l)), ('v10_Joint_LOFO', m_lf.predict(a_te_l))]:
            sc = _score(a_te_l, pv, n_boot=150, seed=seed)
            sc['model'] = mk
            sc['family'] = fam
            sc['axis'] = 'Local_Family_LOFO'
            loc_lofo_rows.append(sc)

    for yr in sorted(np.unique(a_loc['years'])):
        m_y = a_loc['years'] == yr
        if int(m_y.sum()) < 40 or yr < 2010:
            continue
        m_yr = PhysOperatorMetaV10(cp_bridge=cb_full, seed=seed, epochs=24, iterations=450).fit(_concat_tasks(a_pub_joint, _subset(a_loc_pref, ~m_y)))
        sc = _score(_subset(a_loc, m_y), m_yr.predict(_subset(a_loc, m_y)), n_boot=150, seed=seed)
        sc['model'] = 'v10_Joint_LOYO'
        sc['family'] = f'Year_{yr}'
        sc['axis'] = 'Leave_One_Year_Out'
        loc_lofo_rows.append(sc)

    top_custs = pd.Series(a_loc['customers']).value_counts().head(5).index.tolist()
    for cu in top_custs:
        if cu == 'Unknown_Cust':
            continue
        m_c = a_loc['customers'] == cu
        if int(m_c.sum()) < 25:
            continue
        m_cu = PhysOperatorMetaV10(cp_bridge=cb_full, seed=seed, epochs=24, iterations=450).fit(_concat_tasks(a_pub_joint, _subset(a_loc_pref, ~m_c)))
        sc = _score(_subset(a_loc, m_c), m_cu.predict(_subset(a_loc, m_c)), n_boot=150, seed=seed)
        sc['model'] = 'v10_Joint_LOCO'
        sc['family'] = str(cu)
        sc['axis'] = 'Leave_One_Customer_Out'
        loc_lofo_rows.append(sc)

    # 5f. 1-Point Active Re-Anchoring Closed Loop (b0 -> b1) using conformal uncertainty ranking
    # On local curves with >=3 query points (n_T >= 5), use 1st split-20 calibrated Hierarchical model on unseen 80%
    perm_g0 = np.random.default_rng(seed).permutation(uniq_loc_g)
    cal_g0 = set(perm_g0[:max(12, int(round(0.20 * len(perm_g0))))].tolist())
    m_cal0 = np.isin(a_loc['groups'], list(cal_g0))
    hm0 = HierarchicalMetaV10(m10_pub, use_waveform=True, ridge_alpha=20.0)
    hm0.calibrate_domain(_subset(a_loc, m_cal0), alpha=0.10)
    a_u0 = _subset(a_loc, ~m_cal0)
    exp_u0 = hm0.explain(a_u0)

    # Simulate b0 (2-anchor [T0, T1] -> all remaining Tq) vs b1 (1-point active re-anchor at mid-high T)
    mid_q_groups: dict[str, list[int]] = {}
    for qi, m_id in enumerate(a_u0['mids']):
        mid_q_groups.setdefault(str(m_id), []).append(qi)

    # Select curves having >=2 queries above T1
    b0_t, b0_p, b1_t, b1_p, b0_y1, u_scores, act_mids = [], [], [], [], [], [], []
    act_rows_idx_sup, act_rows_q = [], []
    # Precompute re-anchored support dicts in batch
    ra_sup_t, ra_sup_y, ra_qt, ra_tgt, ra_mf, ra_wv, ra_mids = [], [], [], [], [], [], []
    eval_b0_pred, eval_b0_tgt, eval_b0_y1, eval_curve_unc, eval_curve_id = [], [], [], [], []
    for m_id, q_idxs in mid_q_groups.items():
        if len(q_idxs) < 2:
            continue
        q_idxs = sorted(q_idxs, key=lambda idx: float(a_u0['query_T'][idx]))
        # Uncertainty of this curve = max predicted CI90 half-width across its future queries
        c_unc = float(np.max(exp_u0['ci90_half_width_log'][q_idxs]))
        # Active 1-point query: pick first/middle high-T point where half-width is largest among first half of queries
        pick_pos = min(len(q_idxs) - 2, max(0, int(np.argmax(exp_u0['ci90_half_width_log'][q_idxs[:-1]]))))
        new_anc_idx = q_idxs[pick_pos]
        t_new = float(a_u0['query_T'][new_anc_idx])
        y_new = float(a_u0['target'][new_anc_idx])
        t_old1 = float(a_u0['support_T'][new_anc_idx, 1])
        y_old1 = float(a_u0['support_logalpha'][new_anc_idx, 1])
        rem_idxs = [k for k in q_idxs if k > new_anc_idx]
        if not rem_idxs:
            continue
        for rk in rem_idxs:
            ra_sup_t.append([t_old1, t_new])
            ra_sup_y.append([y_old1, y_new])
            ra_qt.append(float(a_u0['query_T'][rk]))
            ra_tgt.append(float(a_u0['target'][rk]))
            ra_mf.append(a_u0['mat_feats'][rk])
            ra_wv.append(a_u0['sup_wave'][rk])
            ra_mids.append(m_id)
            eval_b0_pred.append(float(exp_u0['logalpha'][rk]))
            eval_b0_tgt.append(float(a_u0['target'][rk]))
            eval_b0_y1.append(float(a_u0['support_logalpha'][rk, 1]))
            eval_curve_unc.append(c_unc)
            eval_curve_id.append(m_id)

    n_ra = len(ra_tgt)
    a_ra = dict(
        support_T=np.asarray(ra_sup_t, dtype='float32'),
        support_logalpha=np.asarray(ra_sup_y, dtype='float32'),
        query_T=np.asarray(ra_qt, dtype='float32'),
        target=np.asarray(ra_tgt, dtype='float32'),
        mat_feats=np.asarray(ra_mf, dtype='float32'),
        sup_wave=np.asarray(ra_wv, dtype='float32'),
        is_alpha=np.ones(n_ra, dtype='float32'),
        is_synthetic=np.zeros(n_ra, dtype='float32'),
        sup_elec=np.zeros((n_ra, 6), dtype='float32'),
        q_elec=np.zeros((n_ra, 6), dtype='float32'),
        mids=np.asarray(ra_mids, dtype=object),
        groups=np.asarray(ra_mids, dtype=object),
    )
    b1_pred = hm0.predict(a_ra)
    b0_pred_arr = np.asarray(eval_b0_pred, dtype='float64')
    ra_tgt_arr = np.asarray(eval_b0_tgt, dtype='float64')
    ra_y1_arr = np.asarray(eval_b0_y1, dtype='float64')
    c_unc_arr = np.asarray(eval_curve_unc, dtype='float64')
    c_id_arr = np.asarray(eval_curve_id, dtype=object)

    active_loop_rows = []
    for frac_label, q_thr in [('Active_Top25pct_Uncertain', np.quantile(c_unc_arr, 0.75)), ('Active_Top50pct_Uncertain', np.quantile(c_unc_arr, 0.50)), ('Active_100pct_ReAnchor', -1.0)]:
        trig = c_unc_arr >= q_thr
        hybrid_p = np.where(trig, b1_pred, b0_pred_arr)
        active_loop_rows.append(dict(
            policy=frac_label,
            triggered_query_frac=float(np.mean(trig)),
            b0_change_R2=_r2(ra_tgt_arr - ra_y1_arr, b0_pred_arr - ra_y1_arr),
            b1_change_R2=_r2(ra_tgt_arr - ra_y1_arr, hybrid_p - ra_y1_arr),
            b0_log_RMSE=float(np.sqrt(np.mean((ra_tgt_arr - b0_pred_arr) ** 2))),
            b1_log_RMSE=float(np.sqrt(np.mean((ra_tgt_arr - hybrid_p) ** 2))),
            rmse_reduction_pct=float(100.0 * (1.0 - np.sqrt(np.mean((ra_tgt_arr - hybrid_p) ** 2)) / np.sqrt(np.mean((ra_tgt_arr - b0_pred_arr) ** 2)))),
        ))
    print('  Active Re-Anchoring b0->b1:', active_loop_rows[-1], flush=True)

    # 5g. Counter-Intuitive 30 highT_upturn 3-Subgroup Audit + Causal PR/ROC + Basis Attribution + Parker Waveform Contrast
    audit_df = pd.read_csv(DEFAULT_DATA / 'material_behavior_audit.csv')
    up30_ids = set(audit_df.loc[audit_df['highT_upturn'].astype(bool), 'series_id'].astype(str).tolist())

    # Build curve-level summary over all 547 non-ref local measurements from a_loc + cells.csv
    cells_df = pd.read_csv(DEFAULT_CACHE / 'cells.csv')
    curve_stats = []
    for m_id in np.unique(a_loc['mids']):
        mi = np.flatnonzero(a_loc['mids'] == m_id)
        if not len(mi):
            continue
        ts_c = cells_df[cells_df['mment_id'] == m_id].sort_values('T_C')
        n_T = int(len(ts_c))
        fam = str(a_loc['families'][mi[0]])
        t1 = float(a_loc['support_T'][mi[0], 1])
        y1 = float(a_loc['support_logalpha'][mi[0], 1])
        # Causal support-only model outputs (using OOF full v10 + zero-shot explain)
        pred_dy_max = float(np.max(oof_full_v10[mi] - y1))
        pred_dy_end = float(oof_full_v10[mi[-1]] - y1)
        pred_up_prob = float(np.max(exp_zs['upturn_prob'][mi]))
        true_dy_end = float(a_loc['target'][mi[-1]] - y1)
        # Basis decomposition averaged across queries of this curve
        b_coefs_mean = np.mean(exp_zs['basis_coefs'][mi], axis=0)
        b_contribs = np.mean(exp_zs['basis_coefs'][mi] * build_feature_bundle_v10(_subset(a_loc, mi), cp_bridge=cb_full)['B_phys'], axis=0)

        is_in_30 = str(m_id) in up30_ids
        if not is_in_30:
            subgrp = 'Normal_Umklapp_or_Other'
        elif n_T <= 2:
            subgrp = 'SubgroupA_Short_nT2'
        elif fam in ('Ni_Superalloy', 'Metal_Alloy') or any(k in str(qf_loc.loc[mi[0], 'sample_name']).lower() for k in ('cuni', 'in600', '合金')):
            subgrp = 'SubgroupB_Metallic_Alloy_Rise'
        else:
            subgrp = 'SubgroupC_True_NonMonotonic_Upturn'

        row_d = dict(
            mment_id=str(m_id),
            sample_name=str(qf_loc.loc[mi[0], 'sample_name']),
            family=fam,
            n_T_total=n_T,
            in_audit_30=is_in_30,
            subgroup_3class=subgrp,
            true_dy_end=true_dy_end,
            causal_pred_dy_end=pred_dy_end,
            causal_pred_dy_max=pred_dy_max,
            causal_upturn_prob=pred_up_prob,
            causal_score=pred_dy_max + 0.35 * pred_up_prob,
        )
        for bi, bname in enumerate(PHYS_BASIS_V10_NAMES):
            row_d[f'contrib_{bname}'] = float(b_contribs[bi])
        for wi, wname in enumerate(SUP_WAVE_NAMES):
            row_d[f'wave_{wname}'] = float(a_loc['sup_wave'][mi[0], wi])
        curve_stats.append(row_d)

    # Also add any of the 30 that had n_T=2 (no queries in a_loc!) directly from cells_df
    present_ids = {r['mment_id'] for r in curve_stats}
    for m_id in sorted(up30_ids - present_ids):
        ts_c = cells_df[cells_df['mment_id'] == m_id].sort_values('T_C')
        curve_stats.append(dict(
            mment_id=str(m_id),
            sample_name=str(ts_c['sample_name'].iloc[0]) if len(ts_c) else '',
            family='Short_nT2',
            n_T_total=int(len(ts_c)),
            in_audit_30=True,
            subgroup_3class='SubgroupA_Short_nT2',
            true_dy_end=np.nan, causal_pred_dy_end=np.nan, causal_pred_dy_max=np.nan,
            causal_upturn_prob=np.nan, causal_score=np.nan,
        ))
    df_up = pd.DataFrame(curve_stats)
    df_eval_up = df_up[np.isfinite(df_up['causal_score'])].copy()
    y_up_all30 = df_eval_up['in_audit_30'].to_numpy(dtype=int)
    y_up_nonmono = (df_eval_up['subgroup_3class'] == 'SubgroupC_True_NonMonotonic_Upturn').to_numpy(dtype=int)
    scores_up = df_eval_up['causal_score'].to_numpy(dtype=float)

    def _prec_at_k(y_t: np.ndarray, sc: np.ndarray, k: int = 10) -> float:
        top = np.argsort(sc)[::-1][:k]
        return float(np.mean(y_t[top]))

    upturn_metrics = dict(
        n_audit_30_total=int(len(up30_ids)),
        subgroup_counts={str(k): int(v) for k, v in df_up[df_up['in_audit_30']]['subgroup_3class'].value_counts().items()},
        n_queryable_curves=int(len(df_eval_up)),
        all_upturn_AUROC=float(roc_auc_score(y_up_all30, scores_up)),
        all_upturn_AP=float(average_precision_score(y_up_all30, scores_up)),
        all_upturn_PrecisionAt10=_prec_at_k(y_up_all30, scores_up, 10),
        true_nonmono_AUROC=float(roc_auc_score(y_up_nonmono, scores_up)),
        true_nonmono_AP=float(average_precision_score(y_up_nonmono, scores_up)),
        true_nonmono_PrecisionAt10=_prec_at_k(y_up_nonmono, scores_up, 10),
    )

    # Parker-1961 Support Waveform statistical test: SubgroupB+C vs Normal Umklapp
    wf_m = df_eval_up[df_eval_up['wave_has_waveform'] > 0.5].copy()
    grp_u = wf_m[wf_m['in_audit_30']]
    grp_n = wf_m[~wf_m['in_audit_30']]
    wf_tests = []
    for col in ['wave_early_ballistic_0', 'wave_early_ballistic_1', 'wave_half_rise_0', 'wave_late_tail_drop_1', 'wave_plateau_ratio_1', 'wave_chi_cowan_sup']:
        v1 = grp_u[col].dropna().to_numpy(float)
        v0 = grp_n[col].dropna().to_numpy(float)
        if len(v1) >= 5 and len(v0) >= 10:
            _, pval = mannwhitneyu(v1, v0, alternative='two-sided')
            wf_tests.append(dict(feature=col, upturn_median=float(np.median(v1)), normal_median=float(np.median(v0)), p_value=float(pval)))
    upturn_metrics['parker_waveform_contrasts'] = wf_tests
    print('  30 highT_upturn Audit:', upturn_metrics['subgroup_counts'], '| AUROC(true nonmono)=', round(upturn_metrics['true_nonmono_AUROC'], 4), 'P@10=', upturn_metrics['true_nonmono_PrecisionAt10'], flush=True)

    return dict(
        kit_df=pd.DataFrame(kit_rows),
        local_zs_df=pd.DataFrame(zs_rows),
        cal_20pct_df=pd.DataFrame(cal_rows),
        conf_df=pd.DataFrame(conf_records),
        ablation_df=pd.DataFrame(ablation_rows),
        loc_lofo_df=pd.DataFrame(loc_lofo_rows),
        active_df=pd.DataFrame(active_loop_rows),
        upturn_df=df_up,
        upturn_metrics=upturn_metrics,
        a_loc=a_loc,
        oof_full_v10=oof_full_v10,
        oof_no_wf=oof_no_wf,
    )


# ---------------------------------------------------------------------------
# Publication Figures
# ---------------------------------------------------------------------------
def generate_figures(out_dir: Path, corpus_df: pd.DataFrame, df_e1: pd.DataFrame, df_e2: pd.DataFrame, df_e3: pd.DataFrame, exp5: dict) -> None:
    print('\n=== Generating Publication-Grade Figures ===', flush=True)

    # Fig 1: Public Corpus Diversity + 5-Fold Zero-DOI Baseline Ladder + 14-Family Zero-DOI LOFO
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))
    fam_c = corpus_df['family'].value_counts().head(12)[::-1]
    axes[0].barh(fam_c.index, fam_c.values, color='#2b5c8f', alpha=0.88)
    axes[0].set_title(f'Public v10 Corpus ({len(corpus_df):,} curves, 17 families)')
    axes[0].set_xlabel('Curves')

    sub_all = df_e1[df_e1['regime'] == 'All_Public_NonSyn'].copy()
    sub_all = sub_all.sort_values('change_R2')
    cols_b = ['#888888' if 'v10' not in m else '#c0392b' for m in sub_all['model']]
    axes[1].barh(sub_all['model'], sub_all['change_R2'], color=cols_b, alpha=0.90)
    axes[1].axvline(0.90, ls='--', color='#2c3e50', lw=1.0, label='0.90 Target')
    axes[1].set_xlim(min(-0.05, float(sub_all['change_R2'].min()) - 0.05), 1.0)
    axes[1].set_title('5-Fold Zero-DOI Public Baseline Ladder')
    axes[1].set_xlabel('Extrapolation change R²')
    axes[1].legend(loc='lower right')

    lofo_p = df_e3.pivot(index='family', columns='model', values='change_R2').sort_values('v10_PhysOperatorMeta')
    y_i = np.arange(len(lofo_p))
    axes[2].barh(y_i - 0.18, lofo_p['v9_PhysHybrid'], height=0.35, color='#7f8c8d', label='v9')
    axes[2].barh(y_i + 0.18, lofo_p['v10_PhysOperatorMeta'], height=0.35, color='#c0392b', label='v10')
    axes[2].set_yticks(y_i)
    axes[2].set_yticklabels(lofo_p.index)
    axes[2].axvline(0.90, ls='--', color='#2c3e50', lw=1.0)
    axes[2].set_xlim(0.0, 1.0)
    axes[2].set_title('14-Family Zero-DOI Public LOFO')
    axes[2].set_xlabel('change R²')
    axes[2].legend(loc='lower right')
    fig.tight_layout()
    fig.savefig(out_dir / 'fig1_corpus_and_public_benchmark.png', dpi=200)
    plt.close(fig)

    # Fig 2: True Out-of-Regime & Cross-Instrument Progression
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))
    reg_df = pd.concat([
        df_e2[['regime', 'model', 'change_R2']],
        exp5['kit_df'][['regime', 'model', 'change_R2']],
    ], ignore_index=True)
    reg_piv = reg_df.pivot(index='regime', columns='model', values='change_R2')
    keep_cols = [c for c in ['recip_T', 'v9_PhysHybrid', 'v9_ZeroShot', 'v10_PhysOperatorMeta', 'v10_ZeroShot'] if c in reg_piv.columns]
    # Merge v9/v10 columns cleanly for grouped bars
    r_names = reg_df['regime'].unique().tolist()
    x_r = np.arange(len(r_names))
    recip_v = [float(reg_df[(reg_df['regime'] == r) & (reg_df['model'] == 'recip_T')]['change_R2'].iloc[0]) for r in r_names]
    v9_v = [float(reg_df[(reg_df['regime'] == r) & (reg_df['model'].isin(['v9_PhysHybrid', 'v9_CoreCatBoost', 'v9_ZeroShot']))]['change_R2'].iloc[0]) for r in r_names]
    v10_v = [float(reg_df[(reg_df['regime'] == r) & (reg_df['model'].isin(['v10_PhysOperatorMeta', 'v10_ZeroShot']))]['change_R2'].iloc[0]) for r in r_names]
    w = 0.25
    axes[0].bar(x_r - w, recip_v, w, label='recip_T', color='#95a5a6')
    axes[0].bar(x_r, v9_v, w, label='v9', color='#34495e')
    axes[0].bar(x_r + w, v10_v, w, label='v10', color='#c0392b')
    axes[0].set_xticks(x_r)
    axes[0].set_xticklabels([r.replace('Strict_', '').replace('External_', '') for r in r_names], rotation=18, ha='right')
    axes[0].axhline(0.90, ls='--', color='#2c3e50', lw=1.0)
    axes[0].set_ylabel('change R²')
    axes[0].set_title('True Out-of-Regime & KIT LFA-457 Quartz')
    axes[0].legend()

    # Local Transfer Progression: Zero-Shot -> 20%-Group Calibrated -> Local 5-Fold Joint -> 1-pt Active
    zs_v10 = float(exp5['local_zs_df'].loc[exp5['local_zs_df']['model'] == 'v10_ZeroShot', 'change_R2'].iloc[0])
    cal20_v10 = float(exp5['cal_20pct_df'].loc[exp5['cal_20pct_df']['model'] == 'v10_Hierarchical_20pctCal', 'change_R2'].mean())
    cv5_v10 = float(exp5['ablation_df'].loc[exp5['ablation_df']['model'] == 'Full_v10_Joint', 'change_R2'].iloc[0])
    act_top50 = float(exp5['active_df'].loc[exp5['active_df']['policy'] == 'Active_Top50pct_Uncertain', 'b1_change_R2'].iloc[0])
    act_100 = float(exp5['active_df'].loc[exp5['active_df']['policy'] == 'Active_100pct_ReAnchor', 'b1_change_R2'].iloc[0])
    stages = ['Zero-Shot\n(Public Only)', '20%-Group\nCalibrated', '5-Fold Group\nCV (Joint)', '20%-Cal +\nTop-50% Active', '20%-Cal +\n1-pt Re-Anchor']
    vals_s = [zs_v10, cal20_v10, cv5_v10, act_top50, act_100]
    axes[1].bar(stages, vals_s, color=['#7f8c8d', '#2980b9', '#16a085', '#e67e22', '#c0392b'], alpha=0.90)
    axes[1].axhline(0.90, ls='--', color='#2c3e50', lw=1.0)
    axes[1].set_ylim(0.0, 1.05)
    axes[1].set_ylabel('Local LFA-467 Non-Ref change R²')
    axes[1].set_title('Local LFA-467 Dual-Domain Transfer & Active Closed-Loop')
    for xi, vi in enumerate(vals_s):
        axes[1].text(xi, vi + 0.02, f'{vi:.3f}', ha='center', fontsize=8.5, fontweight='bold')
    fig.tight_layout()
    fig.savefig(out_dir / 'fig2_regime_and_cross_instrument.png', dpi=200)
    plt.close(fig)

    # Fig 3: Ablation & Negative Control Forest Plot + Conformal & Active Loop
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.8))
    ab_df = exp5['ablation_df'].sort_values('change_R2')
    y_a = np.arange(len(ab_df))
    c_ab = ['#c0392b' if 'Full' in m else ('#95a5a6' if 'Ctrl_' in m else '#2980b9') for m in ab_df['model']]
    axes[0].barh(y_a, ab_df['change_R2'], color=c_ab, alpha=0.88)
    axes[0].errorbar(
        ab_df['change_R2'], y_a,
        xerr=[np.maximum(0.0, ab_df['change_R2'] - ab_df['change_R2_ci_lo']), np.maximum(0.0, ab_df['change_R2_ci_hi'] - ab_df['change_R2'])],
        fmt='none', ecolor='#2c3e50', elinewidth=1.0, capsize=2.5,
    )
    axes[0].set_yticks(y_a)
    axes[0].set_yticklabels(ab_df['model'])
    axes[0].axvline(0.0, color='#333333', lw=0.8)
    axes[0].axvline(0.90, ls='--', color='#2c3e50', lw=0.9)
    axes[0].set_xlim(-0.35, 0.96)
    for row_i, r_ab in enumerate(ab_df.itertuples()):
        if r_ab.change_R2 < -0.35:
            axes[0].text(-0.32, row_i, f'<- {r_ab.change_R2:.2f}', va='center', ha='left', fontsize=8.0, color='#7f8c8d', fontweight='bold')
        else:
            axes[0].text(max(r_ab.change_R2_ci_hi, r_ab.change_R2) + 0.02, row_i, f'{r_ab.change_R2:.3f}', va='center', ha='left', fontsize=7.5)
    axes[0].set_title('Local LFA-467 Ablations & Negative Controls (95% Group CI)')
    axes[0].set_xlabel('change R²')

    adf = exp5['active_df']
    cov_mean = float(exp5['conf_df']['unseen_coverage_90'].mean())
    x_p = np.arange(len(adf))
    axes[1].bar(x_p - 0.16, adf['b0_log_RMSE'], 0.32, label='b0 (2-anchor only)', color='#7f8c8d')
    axes[1].bar(x_p + 0.16, adf['b1_log_RMSE'], 0.32, label='b1 (1-pt active re-anchor)', color='#c0392b')
    axes[1].set_xticks(x_p)
    axes[1].set_xticklabels([p.replace('Active_', '').replace('_', '\n') for p in adf['policy']])
    axes[1].set_ylabel('Extrap log RMSE')
    axes[1].set_title(f'90% Conformal Cov={cov_mean*100:.1f}% -> Active Re-Anchoring RMSE Drop')
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(out_dir / 'fig3_local_ablations_conformal_active.png', dpi=200)
    plt.close(fig)

    # Fig 4: 30 highT_upturn Discovery & Physics Attribution + Parker Contrast
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))
    df_up = exp5['upturn_df']
    cnts = pd.Series(exp5['upturn_metrics']['subgroup_counts'])
    axes[0].bar(cnts.index.str.replace('Subgroup', '').str.replace('_', '\n'), cnts.values, color=['#95a5a6', '#2980b9', '#c0392b'])
    axes[0].set_title('30 Local highT_upturn 3-Class Audit')
    axes[0].set_ylabel('Curves')

    # Physics basis attribution heatmap across Clathrate vs Metallic vs Normal Umklapp
    ev_u = df_up[np.isfinite(df_up['causal_score'])].copy()
    sub_b = ['contrib_umklapp_excess', 'contrib_alloy_saturation', 'contrib_wf_log_rise', 'contrib_bipolar_045ev', 'contrib_radiative_t3', 'contrib_anharmonic_t_sat']
    grp_cols = []
    grp_names = []
    for lbl, m in [
        ('Clathrate_GaGe', ev_u['family'] == 'Clathrate_GaGe'),
        ('SubgroupC_NonMono', ev_u['subgroup_3class'] == 'SubgroupC_True_NonMonotonic_Upturn'),
        ('SubgroupB_Metallic', ev_u['subgroup_3class'] == 'SubgroupB_Metallic_Alloy_Rise'),
        ('Normal_Umklapp', ~ev_u['in_audit_30']),
    ]:
        if int(m.sum()) >= 3:
            grp_names.append(f'{lbl} (n={int(m.sum())})')
            grp_cols.append(ev_u.loc[m, sub_b].mean().to_numpy(float))
    mat = np.vstack(grp_cols)
    im = axes[1].imshow(mat, cmap='RdBu_r', aspect='auto', vmin=-0.12, vmax=0.12)
    axes[1].set_yticks(np.arange(len(grp_names)))
    axes[1].set_yticklabels(grp_names)
    axes[1].set_xticks(np.arange(len(sub_b)))
    axes[1].set_xticklabels([c.replace('contrib_', '') for c in sub_b], rotation=28, ha='right')
    axes[1].set_title('Causal Basis Attribution (Delta ln alpha)')
    fig.colorbar(im, ax=axes[1], fraction=0.045)

    # Parker waveform contrast bar plot
    wft = pd.DataFrame(exp5['upturn_metrics']['parker_waveform_contrasts'])
    if len(wft):
        yw = np.arange(len(wft))
        axes[2].barh(yw - 0.16, wft['normal_median'], 0.32, color='#7f8c8d', label='Normal Umklapp')
        axes[2].barh(yw + 0.16, wft['upturn_median'], 0.32, color='#c0392b', label='highT_upturn (n=27)')
        axes[2].set_yticks(yw)
        axes[2].set_yticklabels([f"{f.replace('wave_', '')}\n(p={p:.1e})" for f, p in zip(wft['feature'], wft['p_value'])])
        axes[2].set_title('Parker-1961 Support Waveform Contrast')
        axes[2].legend()
    fig.tight_layout()
    fig.savefig(out_dir / 'fig4_highT_upturn_discovery.png', dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--v10-dir', type=Path, default=V10_DATA_DIR)
    parser.add_argument('--out-dir', type=Path, default=OUT_DIR)
    parser.add_argument('--seed', type=int, default=17)
    parser.add_argument('--reuse-exp012', action='store_true')
    parser.add_argument('--reuse-exp01234', action='store_true')
    args = parser.parse_args()

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    corpus_df = pd.read_parquet(args.v10_dir / 'corpus_v10.parquet')
    cp_df = pd.read_parquet(args.v10_dir / 'cp_rho_corpus.parquet')
    print(f'Loaded v10 corpus: {len(corpus_df)} curves | Cp corpus: {len(cp_df)} curves', flush=True)

    a_pub, _ = corpus_to_v10_tasks(corpus_df, anchor_mode='lowest2')
    print(f'Constructed public tasks: {len(a_pub["target"])} queries (real non-syn={int((a_pub["is_synthetic"] < 0.5).sum())})', flush=True)

    reuse_012 = args.reuse_exp012 or args.reuse_exp01234
    if reuse_012 and (args.out_dir / 'exp1_public_5fold.csv').exists() and (args.out_dir / 'exp2_out_of_regime.csv').exists():
        exp0_df = pd.read_csv(args.out_dir / 'exp0_cpbridge.csv')
        exp0_res = dict(
            n_curves=int(len(cp_df)), n_pairs=int(exp0_df['n_pairs'].sum()),
            mean_cpbridge_dlnCp_r2=float(exp0_df['cpbridge_dlnCp_r2'].mean()),
            mean_heuristic_dlnCp_r2=float(exp0_df['heuristic_dlnCp_r2'].mean()),
            mean_cpbridge_rmse=float(exp0_df['cpbridge_dlnCp_rmse'].mean()),
        )
        df_e1 = pd.read_csv(args.out_dir / 'exp1_public_5fold.csv')
        real_mask_all = a_pub['is_synthetic'] < 0.5
        e1_meta = dict(n_oof_real_queries=int(real_mask_all.sum()), n_oof_real_dois=int(len(np.unique(a_pub['dois'][real_mask_all]))))
        df_e2 = pd.read_csv(args.out_dir / 'exp2_out_of_regime.csv')
        print('[Reused Exp 0, 1, 2 CSVs from', args.out_dir, ']', flush=True)
    else:
        exp0_res, exp0_df = run_exp0_cpbridge(cp_df)
        exp0_df.to_csv(args.out_dir / 'exp0_cpbridge.csv', index=False)

        df_e1, e1_meta = run_exp1_public_5fold(a_pub, cp_df, seed=args.seed)
        df_e1.to_csv(args.out_dir / 'exp1_public_5fold.csv', index=False)

        df_e2 = run_exp2_out_of_regime(corpus_df, cp_df, seed=args.seed)
        df_e2.to_csv(args.out_dir / 'exp2_out_of_regime.csv', index=False)

    if args.reuse_exp01234 and (args.out_dir / 'lofo.csv').exists() and (args.out_dir / 'exp4_zem_ablation.csv').exists():
        df_e3 = pd.read_csv(args.out_dir / 'lofo.csv')
        df_e4 = pd.read_csv(args.out_dir / 'exp4_zem_ablation.csv')
        print('[Reused Exp 3, 4 CSVs from', args.out_dir, ']', flush=True)
    else:
        df_e3 = run_exp3_zero_doi_lofo(a_pub, cp_df, seed=args.seed)
        df_e3.to_csv(args.out_dir / 'lofo.csv', index=False)

        df_e4 = run_exp4_zem_ablation(a_pub, cp_df, seed=args.seed)
        df_e4.to_csv(args.out_dir / 'exp4_zem_ablation.csv', index=False)

    exp5 = run_exp5_cross_instrument_and_discovery(corpus_df, a_pub, cp_df, seed=args.seed)
    exp5['kit_df'].to_csv(args.out_dir / 'exp5_kit_lfa457.csv', index=False)
    exp5['local_zs_df'].to_csv(args.out_dir / 'exp5_local_zeroshot.csv', index=False)
    exp5['cal_20pct_df'].to_csv(args.out_dir / 'calibration.csv', index=False)
    exp5['conf_df'].to_csv(args.out_dir / 'conformal_90.csv', index=False)
    exp5['ablation_df'].to_csv(args.out_dir / 'ablations.csv', index=False)
    exp5['loc_lofo_df'].to_csv(args.out_dir / 'local_lofo_stress.csv', index=False)
    exp5['active_df'].to_csv(args.out_dir / 'active_reanchoring.csv', index=False)
    exp5['upturn_df'].to_csv(args.out_dir / 'upturn_audit.csv', index=False)

    generate_figures(args.out_dir, corpus_df, df_e1, df_e2, df_e3, exp5)

    summary = dict(
        schema=1,
        elapsed_sec=float(time.perf_counter() - t0),
        exp0_cpbridge=exp0_res,
        exp1_meta=e1_meta,
        exp1_all_public=df_e1[df_e1['regime'] == 'All_Public_NonSyn'].to_dict('records'),
        exp1_regimes=df_e1[df_e1['regime'] != 'All_Public_NonSyn'].to_dict('records'),
        exp2_out_of_regime=df_e2.to_dict('records'),
        exp3_lofo_mean=df_e3.groupby('model')[['change_R2', 'log_R2', 'log_RMSE']].mean().reset_index().to_dict('records'),
        exp3_lofo_worst=df_e3.loc[df_e3.groupby('model')['change_R2'].idxmin(), ['model', 'family', 'change_R2']].to_dict('records'),
        exp4_zem=df_e4.to_dict('records'),
        exp5_kit_lfa457=exp5['kit_df'].to_dict('records'),
        exp5_local_zeroshot=exp5['local_zs_df'].to_dict('records'),
        exp5_local_20pct_calibrated_mean=exp5['cal_20pct_df'].groupby('model')[['change_R2', 'log_R2', 'log_RMSE', 'worst_family_change_R2']].mean().reset_index().to_dict('records'),
        exp5_conformal_mean=exp5['conf_df'].mean(numeric_only=True).to_dict(),
        exp5_ablations_and_controls=exp5['ablation_df'].to_dict('records'),
        exp5_local_lofo_stress=exp5['loc_lofo_df'].to_dict('records'),
        exp5_active_reanchoring=exp5['active_df'].to_dict('records'),
        exp5_upturn_discovery=exp5['upturn_metrics'],
    )
    (args.out_dir / 'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'\n=== COMPLETE in {summary["elapsed_sec"]:.1f}s -> {args.out_dir / "summary.json"} ===', flush=True)


if __name__ == '__main__':
    main()
