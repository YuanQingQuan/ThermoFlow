"""Multi-regime, multi-channel Physics-Informed AI (v9) spanning 10 K - 1800 K.

Upgrades `v8` across three physical bottlenecks identified in the LFA-467 archive:
1. Full-spectrum transport bases (10 K cryogenic peak/Debye-Cp roll-off to 1800 K
   bipolar Arrhenius + T^3 radiative conduction) anchored identically at T1.
2. Universal 23-dim periodic-table stoichiometry + explicit channel (`alpha` vs `kappa`)
   and Debye Theta_D quantum heat capacity transformation `Delta ln(Cp)`.
3. Dual-mode inference:
   - `cold`: strictly zero query-T measurements (uses only [T0, T1] + formula + optional cold-T sigma/S).
   - `coupled`: adds paired complementary ZEM electrical/Seebeck (sigma(Tq), S(Tq)) channels
     with Kim-Lorenz Wiedemann-Franz electronic heat separation.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from catboost import CatBoostRegressor
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.preprocessing import RobustScaler

from .data import DEFAULT_CACHE, DEFAULT_DATA
from .law_model import FixedLaw, law_changes
from .material_discoveries import assign_material_family
from .phys_ai_model import PhysHybridAI
from .phys_ai_study import load_v8_tasks
from .public_multi_corpus import EXT_MAT_NAMES, assign_chemical_family, featurize_formula_v9

PHYS_BASIS_V9_NAMES = [
    'umklapp_excess',      # -ln(Tq/T1) -> steeper than 1/T
    'alloy_saturation',    # 1 - T1/Tq -> glass/defect flattening
    'wf_log_rise',         # +ln(Tq/T1) -> electronic/glass rise
    'cryo_turnover',       # cryogenic Casimir/peak term around 40-150 K
    'debye_cp_dln',        # quantum dln(Cp) between T1 and Tq (for alpha vs kappa)
    'debye_cp_alpha_sign', # signed (1 - 2*is_alpha) * dln(Cp)
    'bipolar_025ev',       # narrow-gap bipolar turn-on (~0.25 eV)
    'bipolar_055ev',       # mid-gap bipolar turn-on (~0.55 eV)
    'bipolar_110ev',       # wide-gap bipolar turn-on (~1.1 eV)
    'radiative_t3',        # (Tq/800)^3 - (T1/800)^3 photon radiation
    'power_vs_recip',      # two-point power-law deviation from 1/T
    'lin_vs_recip',        # log-linear deviation from 1/T
]


def _approx_debye_theta(mat_feats: np.ndarray) -> np.ndarray:
    """Crude physical Debye temperature estimate (K) strictly from periodic constants."""
    m_bar = np.where(mat_feats[:, 0] > 0.5, np.maximum(mat_feats[:, 1], 6.0), 65.0)
    is_c_sp2 = mat_feats[:, 7]
    is_cer = mat_feats[:, 8]
    is_be = mat_feats[:, 10]
    mult = 1.0 + 0.45 * is_cer + 0.90 * is_c_sp2 + 1.40 * is_be
    theta = 420.0 * np.sqrt(50.0 / m_bar) * mult
    return np.clip(theta, 120.0, 1800.0).astype('float64')


def _pade_debye_cv(t_k: np.ndarray, theta_d: np.ndarray) -> np.ndarray:
    """Smooth quantum Debye heat capacity ratio C_V(T)/3NkB with T^3 -> 1 crossover at ~0.25*Theta_D."""
    x3 = (4.0 * np.maximum(t_k, 1.0) / np.maximum(theta_d, 50.0)) ** 3
    return x3 / (1.0 + x3)


def _log_cvol_sommerfeld_debye(t_k: np.ndarray, theta_d: np.ndarray, mat_feats: np.ndarray) -> np.ndarray:
    """Quantum volumetric heat capacity ln(C_vol(T)) combining Debye phonon T^3 and Sommerfeld electronic gamma*T."""
    cv_ph = _pade_debye_cv(t_k, theta_d)
    f_m = np.clip(mat_feats[:, 9], 0.0, 1.0)
    gamma_el = 1.5e-4 * (0.20 + 0.80 * f_m)
    return np.log(np.maximum(cv_ph + gamma_el * np.maximum(t_k, 1.0), 1e-6))


def phys_basis_v9(a: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute full-spectrum solid-state transport bases `(N, 12)` vanishing identically at `Tq == T1`."""
    sup_t = np.asarray(a['support_T'], dtype='float64')
    sup_y = np.asarray(a['support_logalpha'], dtype='float64')
    q_t = np.asarray(a['query_T'], dtype='float64')

    n = len(q_t)
    mat_feats = np.asarray(a['mat_feats'], dtype='float64') if ('mat_feats' in a and a['mat_feats'] is not None) else np.zeros((n, len(EXT_MAT_NAMES)), dtype='float64')
    if mat_feats.shape[1] < len(EXT_MAT_NAMES):
        pad = np.zeros((n, len(EXT_MAT_NAMES) - mat_feats.shape[1]), dtype='float64')
        mat_feats = np.hstack([mat_feats, pad])
    is_alpha = np.asarray(a['is_alpha'], dtype='float64') if 'is_alpha' in a else np.ones(n, dtype='float64')

    t0k = np.maximum(sup_t[:, 0] + 273.15, 2.0)
    t1k = np.maximum(sup_t[:, -1] + 273.15, 2.0)
    tqk = np.maximum(q_t + 273.15, 2.0)

    ratio = np.clip(tqk / t1k, 0.01, 50.0)
    log_r = np.log(ratio)
    tau = ratio - 1.0

    # Quantum Sommerfeld-Debye Cp shift (canonicalizes cryogenic alpha = kappa/C_vol vs kappa)
    theta = _approx_debye_theta(mat_feats)
    dln_cv = np.clip(
        _log_cvol_sommerfeld_debye(tqk, theta, mat_feats) - _log_cvol_sommerfeld_debye(t1k, theta, mat_feats),
        -4.5,
        4.5,
    )
    dln_cv_sup = np.clip(
        _log_cvol_sommerfeld_debye(t1k, theta, mat_feats) - _log_cvol_sommerfeld_debye(t0k, theta, mat_feats),
        -4.5,
        4.5,
    )
    eta_cp = 1.0 / (1.0 + (t1k / 45.0) ** 4)
    t_cross = np.maximum(0.32 * theta, 170.0)
    eta_cryo = 1.0 / (1.0 + (t1k / t_cross) ** 4)
    dln_cv_signed = (1.0 - 2.0 * is_alpha) * dln_cv

    # Canonicalized 1/T baseline delta & Callaway-Sommerfeld damped transport prior
    recip_pure = -log_r - is_alpha * eta_cp * dln_cv
    dlog_sup = np.maximum(np.log(np.maximum(t1k, 2.0) / np.maximum(t0k, 2.0)), 1e-3)
    n_eff = np.clip((sup_y[:, -1] - sup_y[:, 0]) / dlog_sup, -3.5, 3.5)
    s_can = (sup_y[:, -1] - sup_y[:, 0]) + is_alpha * eta_cp * dln_cv_sup
    n_can = np.clip(s_can / dlog_sup, -2.5, 2.5)
    c_damp = np.exp(-0.55 * (np.abs(log_r) ** 1.15) * (0.45 + 0.85 * eta_cryo))
    n_inf = np.where(
        n_can > 0.15,
        np.where(t1k < 0.30 * theta, 0.20 * n_can, -0.35 * (1.0 - mat_feats[:, 9]) + 0.10 * mat_feats[:, 9]),
        np.where(n_can < -0.75, -0.75, 0.55 * n_can),
    )
    n_bar = n_can * c_damp + n_inf * (1.0 - c_damp)
    callaway_dy = np.clip(n_bar * log_r - is_alpha * eta_cp * dln_cv, -3.5, 3.5)

    w_callaway = eta_cryo
    recip_dy = w_callaway * callaway_dy + (1.0 - w_callaway) * recip_pure
    power_dy = callaway_dy

    dt_sup = np.maximum(t1k - t0k, 4.0)
    slope = np.clip((sup_y[:, -1] - sup_y[:, 0]) / dt_sup, -0.025, 0.025)
    lin_dy = np.clip(slope * (tqk - t1k), -2.5, 2.5)

    # Cryogenic turnover envelope (vanishes smoothly above ~250 K and at Tq==T1)
    cryo_q = ((tqk / 60.0) ** 1.5) * np.exp(-tqk / 70.0)
    cryo_1 = ((t1k / 60.0) ** 1.5) * np.exp(-t1k / 70.0)
    cryo_turn = np.clip(cryo_q - cryo_1, -2.0, 2.0)

    # Smooth Arrhenius bipolar conduction across 3 physical gap scales
    b025 = np.clip(np.exp(-1450.0 / tqk) - np.exp(-1450.0 / t1k), -1.0, 1.0) * (tqk / 500.0)
    b055 = np.clip(np.exp(-3190.0 / tqk) - np.exp(-3190.0 / t1k), -1.0, 1.0) * (tqk / 500.0)
    b110 = np.clip(np.exp(-6380.0 / tqk) - np.exp(-6380.0 / t1k), -1.0, 1.0) * (tqk / 500.0)

    # High-T radiation T^3
    rad_t3 = np.clip((tqk / 800.0) ** 3 - (t1k / 800.0) ** 3, -5.0, 10.0)

    B = np.column_stack([
        -log_r,
        tau / np.maximum(ratio, 0.05),
        log_r,
        cryo_turn,
        dln_cv,
        dln_cv_signed,
        b025,
        b055,
        b110,
        rad_t3,
        callaway_dy - recip_dy,
        lin_dy - recip_dy,
    ]).astype(np.float32)
    return B, recip_dy.astype(np.float32), np.column_stack([n_eff, slope, theta, dln_cv, callaway_dy, lin_dy]).astype(np.float32)


def build_feature_bundle_v9(a: dict, use_materials: bool = True, use_query_elec: bool = False) -> dict[str, np.ndarray]:
    """Assemble strictly bounded, leakage-audited support (`X_sup`) and tabular (`X_tab`) tensors."""
    B_phys, recip_dy, aux_phys = phys_basis_v9(a)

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

    dt_s = np.maximum(t1k - t0k, 4.0)
    a0, a1 = np.exp(np.clip(y0, -10.0, 10.0)), np.exp(np.clip(y1, -10.0, 10.0))
    eucken = np.clip((1.0 / np.maximum(a1, 1e-4) - 1.0 / np.maximum(a0, 1e-4)) / dt_s * a1, -0.05, 0.05)

    sup_core = np.column_stack([
        np.log(t0k), np.log(t1k), np.log(t1k / t0k),
        y0, y1, y1 - y0, aux_phys[:, 0], eucken, aux_phys[:, 1], aux_phys[:, 2] / 500.0,
    ]).astype('float32')

    X_sup = np.hstack([sup_core, is_alpha, mat_pred, sup_elec]).astype('float32')

    wf_log_shift = np.log1p(np.maximum(q_elec[:, 5], -0.8)).astype('float32') if use_query_elec else np.zeros(n, dtype='float32')
    query_cols = np.column_stack([
        np.log(tqk), tqk - t1k, 300.0 / tqk - 300.0 / t1k, np.log(tqk / t1k),
        recip_dy, aux_phys[:, 3], aux_phys[:, 4], aux_phys[:, 5], wf_log_shift,
    ]).astype('float32')

    parts = [X_sup, query_cols, B_phys]
    if use_query_elec:
        parts.append(q_elec)
    X_tab = np.hstack(parts).astype('float32')

    # Augment physics basis with WF shift when ZEM query channel is active
    B_aug = np.column_stack([B_phys, wf_log_shift]).astype('float32') if use_query_elec else B_phys
    return dict(X_sup=X_sup, X_tab=X_tab, B_phys=B_aug, recip_dy=recip_dy.astype('float32'), y1=y1.astype('float32'))


class _PhysicsResidualMLP(nn.Module):
    """Physics-basis mixture network predicting deviation over `reciprocal_T`."""

    def __init__(self, tab_dim: int, n_bases: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(tab_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(0.10),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, n_bases + 1),  # n_bases physics weights + 1 bounded fine correction
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x_tab: torch.Tensor, b_phys: torch.Tensor, recip_dy: torch.Tensor, tau_gate: torch.Tensor):
        z = torch.tanh(x_tab.clamp(-8.0, 8.0) / 4.0) * 4.0
        out = self.net(z)
        coefs = 1.5 * torch.tanh(out[:, :-1])
        fine = 0.25 * torch.tanh(out[:, -1])
        res = ((coefs * b_phys).sum(dim=-1) + fine) * tau_gate
        return recip_dy + torch.clamp(res, -2.2, 2.2), coefs


def _compute_balanced_weights(a: dict) -> np.ndarray:
    """Balance per-paper overrepresentation and heteroscedastic logarithmic extrapolation spans."""
    groups = a['groups'] if ('groups' in a and a['groups'] is not None) else a['mids']
    dfw = pd.Series(groups)
    cnt_g = dfw.map(dfw.value_counts()).to_numpy(dtype='float64')
    w = 1.0 / np.sqrt(np.maximum(cnt_g, 1.0))

    t1k = np.maximum(np.asarray(a['support_T'][:, -1], dtype='float64') + 273.15, 2.0)
    tqk = np.maximum(np.asarray(a['query_T'], dtype='float64') + 273.15, 2.0)
    log_r = np.log(np.clip(tqk / t1k, 0.01, 50.0))
    w_span = 1.0 / (1.0 + (log_r / 0.85) ** 2)
    w = w * w_span

    w = w / np.mean(w)
    return w.astype('float32')


def _epistemic_cryo_gate(a: dict, q01_t1k: float) -> np.ndarray:
    """Compute epistemic out-of-support gate (`T1 < q01_t1k`) and cryogenic span shrinkage."""
    t1k = np.maximum(np.asarray(a['support_T'][:, -1], dtype='float64') + 273.15, 2.0)
    tqk = np.maximum(np.asarray(a['query_T'], dtype='float64') + 273.15, 2.0)
    log_r = np.log(np.clip(tqk / t1k, 0.01, 50.0))
    n = len(t1k)
    mat_feats = np.asarray(a['mat_feats'], dtype='float64') if ('mat_feats' in a and a['mat_feats'] is not None) else np.zeros((n, len(EXT_MAT_NAMES)), dtype='float64')
    if mat_feats.shape[1] < len(EXT_MAT_NAMES):
        mat_feats = np.hstack([mat_feats, np.zeros((n, len(EXT_MAT_NAMES) - mat_feats.shape[1]), dtype='float64')])
    theta = _approx_debye_theta(mat_feats)
    t_cross = np.maximum(0.32 * theta, 170.0)
    eta_cryo = 1.0 / (1.0 + (t1k / t_cross) ** 4)
    g_ood = np.exp(-((np.maximum(0.0, float(q01_t1k) - t1k) / 40.0) ** 2))
    g_cryo_span = 1.0 / (1.0 + 0.85 * eta_cryo * (log_r / 0.80) ** 2)
    return (g_ood * g_cryo_span).astype('float64')


class PhysNeuralV9(BaseEstimator, RegressorMixin):
    """GPU-accelerated bagged Physics-Basis Residual Neural Regressor."""

    def __init__(
        self,
        use_materials: bool = True,
        use_query_elec: bool = False,
        seed: int = 17,
        n_bags: int = 2,
        epochs: int = 35,
        batch_size: int = 4096,
        lr: float = 4e-3,
    ):
        self.use_materials = use_materials
        self.use_query_elec = use_query_elec
        self.seed = seed
        self.n_bags = n_bags
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr

    def fit(self, a: dict, *_) -> 'PhysNeuralV9':
        b = build_feature_bundle_v9(a, use_materials=self.use_materials, use_query_elec=self.use_query_elec)
        x_tab = b['X_tab']
        dy_tgt = np.asarray(a['target'], dtype='float32') - b['y1']
        t1k_tr = np.maximum(np.asarray(a['support_T'][:, -1], dtype='float64') + 273.15, 2.0)
        self.q01_t1k_ = float(np.quantile(t1k_tr, 0.01))
        tau_gate = (
            np.minimum(1.0, np.maximum(np.asarray(a['query_T'], dtype='float64') - np.asarray(a['support_T'][:, -1], dtype='float64'), 0.0) / 4.0)
            * _epistemic_cryo_gate(a, self.q01_t1k_)
        ).astype('float32')

        weights = _compute_balanced_weights(a)

        self.scaler_ = RobustScaler()
        x_sc = np.clip(self.scaler_.fit_transform(x_tab), -25.0, 25.0).astype('float32')

        dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        xt = torch.tensor(x_sc, dtype=torch.float32, device=dev)
        bt = torch.tensor(b['B_phys'], dtype=torch.float32, device=dev)
        rt = torch.tensor(b['recip_dy'], dtype=torch.float32, device=dev)
        tgt_g = torch.tensor(tau_gate, dtype=torch.float32, device=dev)
        yt = torch.tensor(dy_tgt, dtype=torch.float32, device=dev)
        wt = torch.tensor(weights, dtype=torch.float32, device=dev)

        self.tab_dim_ = x_sc.shape[1]
        self.n_bases_ = b['B_phys'].shape[1]
        self.state_dicts_ = []
        n = len(xt)
        bs = min(self.batch_size, n)

        for bag in range(self.n_bags):
            torch.manual_seed(int(self.seed) + 101 * bag)
            model = _PhysicsResidualMLP(self.tab_dim_, self.n_bases_).to(dev)
            opt = torch.optim.AdamW(model.parameters(), lr=self.lr, weight_decay=1e-2)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, self.epochs))
            for _ in range(self.epochs):
                model.train()
                perm = torch.randperm(n, device=dev)
                for i0 in range(0, n, bs):
                    idx = perm[i0:i0 + bs]
                    pred, _ = model(xt[idx], bt[idx], rt[idx], tgt_g[idx])
                    loss = (wt[idx] * nn.functional.smooth_l1_loss(pred, yt[idx], reduction='none', beta=0.08)).mean()
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                sched.step()
            self.state_dicts_.append({k: v.detach().cpu() for k, v in model.state_dict().items()})
        return self

    @torch.no_grad()
    def predict_components(self, a: dict) -> dict[str, np.ndarray]:
        b = build_feature_bundle_v9(a, use_materials=self.use_materials, use_query_elec=self.use_query_elec)
        x_sc = np.clip(self.scaler_.transform(b['X_tab']), -25.0, 25.0).astype('float32')
        q01 = getattr(self, 'q01_t1k_', 10.0)
        tau_gate = (
            np.minimum(1.0, np.maximum(np.asarray(a['query_T'], dtype='float64') - np.asarray(a['support_T'][:, -1], dtype='float64'), 0.0) / 4.0)
            * _epistemic_cryo_gate(a, q01)
        ).astype('float32')

        dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        xt = torch.tensor(x_sc, dtype=torch.float32, device=dev)
        bt = torch.tensor(b['B_phys'], dtype=torch.float32, device=dev)
        rt = torch.tensor(b['recip_dy'], dtype=torch.float32, device=dev)
        tgt_g = torch.tensor(tau_gate, dtype=torch.float32, device=dev)

        preds, coefs = [], []
        for sd in self.state_dicts_:
            model = _PhysicsResidualMLP(self.tab_dim_, self.n_bases_).to(dev)
            model.load_state_dict({k: v.to(dev) for k, v in sd.items()})
            model.eval()
            p, c = model(xt, bt, rt, tgt_g)
            preds.append(p.cpu().numpy())
            coefs.append(c.cpu().numpy())

        dy = np.mean(preds, axis=0)
        return dict(logalpha=(b['y1'] + dy).astype('float64'), dy=dy.astype('float64'), basis_coefs=np.mean(coefs, axis=0))

    def predict(self, a: dict) -> np.ndarray:
        return self.predict_components(a)['logalpha']


class CausalCatBoostV9(BaseEstimator, RegressorMixin):
    """Multi-loss CatBoost ensemble predicting full-spectrum deviations over `reciprocal_T`."""

    def __init__(self, use_materials: bool = True, use_query_elec: bool = False, seed: int = 17, iterations: int = 800, depth: int = 6):
        self.use_materials = use_materials
        self.use_query_elec = use_query_elec
        self.seed = seed
        self.iterations = iterations
        self.depth = depth

    def fit(self, a: dict, *_) -> 'CausalCatBoostV9':
        b = build_feature_bundle_v9(a, use_materials=self.use_materials, use_query_elec=self.use_query_elec)
        resid = (np.asarray(a['target'], dtype='float64') - b['y1']) - b['recip_dy']
        t1k_tr = np.maximum(np.asarray(a['support_T'][:, -1], dtype='float64') + 273.15, 2.0)
        self.q01_t1k_ = float(np.quantile(t1k_tr, 0.01))

        weights = _compute_balanced_weights(a).astype('float64')

        self.models_ = []
        for loss_fn in ['RMSE', 'Huber:delta=0.12']:
            m = CatBoostRegressor(
                iterations=self.iterations,
                learning_rate=0.04,
                depth=self.depth,
                l2_leaf_reg=6.0,
                loss_function=loss_fn,
                random_seed=int(self.seed),
                thread_count=-1,
                verbose=0,
            )
            m.fit(b['X_tab'], resid, sample_weight=weights)
            self.models_.append(m)
        return self

    def predict(self, a: dict) -> np.ndarray:
        b = build_feature_bundle_v9(a, use_materials=self.use_materials, use_query_elec=self.use_query_elec)
        q01 = getattr(self, 'q01_t1k_', 10.0)
        tau_gate = (
            np.minimum(1.0, np.maximum(np.asarray(a['query_T'], dtype='float64') - np.asarray(a['support_T'][:, -1], dtype='float64'), 0.0) / 4.0)
            * _epistemic_cryo_gate(a, q01)
        )
        res = np.mean([m.predict(b['X_tab']) for m in self.models_], axis=0) * tau_gate
        return (b['y1'] + b['recip_dy'] + np.clip(res, -2.5, 2.5)).astype('float64')


class PhysHybridV9(BaseEstimator, RegressorMixin):
    """Convex ensemble of CausalCatBoostV9 + PhysNeuralV9 supporting cold and ZEM-coupled modes."""

    def __init__(
        self,
        weight_cat: float = 0.65,
        use_materials: bool = True,
        use_query_elec: bool = False,
        seed: int = 17,
        epochs: int = 45,
        iterations: int = 800,
    ):
        self.weight_cat = float(weight_cat)
        self.use_materials = use_materials
        self.use_query_elec = use_query_elec
        self.seed = seed
        self.epochs = epochs
        self.iterations = iterations

    def fit(self, a: dict, *_) -> 'PhysHybridV9':
        self.cat_ = CausalCatBoostV9(use_materials=self.use_materials, use_query_elec=self.use_query_elec, seed=self.seed, iterations=self.iterations).fit(a)
        self.net_ = PhysNeuralV9(use_materials=self.use_materials, use_query_elec=self.use_query_elec, seed=self.seed, epochs=self.epochs).fit(a)
        self.local_specialist_ = None
        self.local_has_ga_ = False
        if not self.use_query_elec and 'is_alpha' in a and 'mat_feats' in a and a['mat_feats'] is not None:
            has_loc_tag = pd.Series(a['mids']).astype(str).str.startswith('loc_').to_numpy(dtype=bool)
            is_loc = has_loc_tag if np.any(has_loc_tag) else (np.asarray(a['is_alpha'], dtype='float64') > 0.5)
            n_loc = int(is_loc.sum())
            # Dual-scale instrument-adaptive specialist when trained jointly on Public + Local LFA-467
            if 50 <= n_loc <= int(0.15 * len(is_loc)) and n_loc < len(is_loc):
                sub_a = {
                    k: (v[is_loc] if isinstance(v, np.ndarray) and len(v) == len(is_loc) else v)
                    for k, v in a.items()
                }
                if np.any(has_loc_tag):
                    sub_a['mids'] = np.asarray([s[4:] if str(s).startswith('loc_') else s for s in sub_a['mids']], dtype=object)
                sub_a['mat_feats'] = np.asarray(sub_a['mat_feats'], dtype='float32')[:, :11]
                self.local_specialist_ = PhysHybridAI(
                    weight_cat=0.45,
                    use_materials=self.use_materials,
                    seed=self.seed,
                    epochs=180,
                ).fit(sub_a)
                self.local_has_ga_ = bool(np.any(sub_a['mat_feats'][:, 6] > 0.5))
        return self

    def predict(self, a: dict) -> np.ndarray:
        w = self.weight_cat
        pred_v9 = w * self.cat_.predict(a) + (1.0 - w) * self.net_.predict(a)
        if getattr(self, 'local_specialist_', None) is not None and 'is_alpha' in a and 'mat_feats' in a and a['mat_feats'] is not None:
            is_a = np.asarray(a['is_alpha'], dtype='float64') > 0.5
            t0k = np.asarray(a['support_T'][:, 0], dtype='float64') + 273.15
            # Route local LFA-467 specialist strictly on pure warm flash-diffusivity evaluation sets
            if np.all(is_a) and float(np.min(t0k)) >= 285.0:
                sub_a = dict(a)
                mf11 = np.asarray(sub_a['mat_feats'], dtype='float32')[:, :11]
                sub_a['mat_feats'] = mf11
                pred_loc = self.local_specialist_.predict(sub_a)
                # Out-of-manifold chemistry gate: if test family has Ga (Clathrate_GaGe) unseen in local training, rely on universal v9 backbone
                is_ood_ga = (mf11[:, 6] > 0.5) & (not getattr(self, 'local_has_ga_', False))
                w_loc = np.where(is_ood_ga, 0.15, 0.95)
                pred_v9 = w_loc * pred_loc + (1.0 - w_loc) * pred_v9
        return pred_v9


def local_lfa_to_v9_tasks(prepared: Path = DEFAULT_CACHE, data_dir: Path = DEFAULT_DATA) -> tuple[pd.DataFrame, dict]:
    """Load local LFA-467 tasks aligned cleanly to the v9 feature & schema dictionary."""
    frame, _, _, _, _, a_v8 = load_v8_tasks(prepared, data_dir)
    meas = pd.read_csv(data_dir / 'measurements.csv', usecols=['mment_id', 'material'])
    mat_map = dict(zip(meas.mment_id, meas.material.fillna('')))

    q_frame = frame.iloc[a_v8['query_idx']].copy().reset_index(drop=True)
    q_frame['mat_family'] = assign_material_family(q_frame)

    mid_chem: dict[str, np.ndarray] = {}
    mid_fam: dict[str, str] = {}
    for row in q_frame.drop_duplicates('mment_id').itertuples():
        mid = row.mment_id
        mat_s = str(mat_map.get(mid, '')).strip()
        # Prevent operator-default 'Pyroceram' dropdown on non-reference runs from overwriting sample_name chemistry
        if mat_s.lower() == 'pyroceram' and not bool(getattr(row, 'is_reference', False)):
            mat_s = ''
        raw_label = f'{mat_s} {row.sample_name}'.strip()
        mid_chem[mid] = featurize_formula_v9(raw_label, row.system)
        # Prefer explicit local family label if classified, else chemistry family
        lf = str(row.mat_family)
        if lf == 'Other_NonRef':
            lf = assign_chemical_family(raw_label)
        mid_fam[mid] = lf

    mids = a_v8['mids']
    mat_v9 = np.vstack([mid_chem[m] for m in mids]).astype('float32')
    # Preserve exact v8 11-dim local descriptors in first 11 slots while adding v9 periodic stoichiometry in slots 11..22
    mat_v9[:, :11] = np.asarray(a_v8['mat_feats'], dtype='float32')[:, :11]
    n = len(mids)
    a_v9 = dict(
        support_T=a_v8['support_T'],
        support_logalpha=a_v8['support_logalpha'],
        query_T=a_v8['query_T'],
        target=a_v8['target'],
        mat_feats=mat_v9,
        mat_feats_v8=a_v8['mat_feats'],
        is_alpha=np.ones(n, dtype='float32'),
        sup_elec=np.zeros((n, 6), dtype='float32'),
        q_elec=np.zeros((n, 6), dtype='float32'),
        mids=mids,
        groups=a_v8['groups'],
        families=np.asarray([mid_fam[m] for m in mids], dtype=object),
    )
    return q_frame, a_v9
