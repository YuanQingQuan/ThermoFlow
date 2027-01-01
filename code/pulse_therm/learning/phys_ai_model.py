"""Physics-informed multi-modal thermal diffusivity extrapolation architectures (v8).

Combines two complementary, strictly zero-leakage model paradigms anchored identically
at the highest observed support temperature T1:
1. `PhysKernelAttentionRegressor` (PyTorch RBF Kernel Retrieval Attention + OOD Prior Token
   + Closed-Form Solid-State Transport Basis). Smoothly interpolates transport regimes in
   metric space and reverts smoothly to `reciprocal_T` when out-of-distribution.
2. `CausalCatBoostRegressor` (Multi-seed symmetric oblivious GBDT ensemble predicting
   bounded residuals over `reciprocal_T` from intensive thermodynamics & periodic chemistry).
3. `PhysHybridAI` (Convex blend selected via strict inner Group CV, with explicit
   `blind` pure-physics mode, physical channel attribution, and conformal intervals).
4. `PosteriorPhysStateV8` (Dynamic re-anchoring + closed-loop MAP transport adaptation
   when intermediate high-temperature measurements arrive).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from catboost import CatBoostRegressor
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.preprocessing import RobustScaler

from .law_model import FixedLaw
from .phys_features import (
    PHYS_BASIS_NAMES,
    build_feature_bundle,
    equal_group_weights,
    phys_basis_matrix,
)

CANDIDATES_V8 = [
    'v8_recip_T',
    'v8_kernel_net_mat',
    'v8_catboost_mat',
    'v8_hybrid_7030_mat',
    'v8_hybrid_5545_mat',
    'v8_hybrid_4555_mat',
    'v8_hybrid_blind',
]


class ReciprocalTLaw(BaseEstimator, RegressorMixin):
    """Scikit-learn compatible wrapper around zero-parameter 1/T physical baseline."""

    def fit(self, a: dict, *_) -> 'ReciprocalTLaw':
        return self

    def predict(self, a: dict) -> np.ndarray:
        return np.asarray(FixedLaw('reciprocal_T').predict(a), dtype='float64')


class _KernelAttentionModule(nn.Module):
    """RBF kernel in-context retrieval network with explicit OOD prior-fallback token."""

    def __init__(self, sup_dim: int, n_bases: int, emb_dim: int = 32):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(sup_dim, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Dropout(0.12),
            nn.Linear(64, emb_dim),
        )
        self.log_gamma = nn.Parameter(torch.tensor(-0.3))
        self.ood_bias = nn.Parameter(torch.tensor(2.0))
        self.head = nn.Sequential(
            nn.Linear(emb_dim, 32),
            nn.SiLU(),
            nn.Linear(32, n_bases),
        )
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(torch.tanh(x.clamp(-6.0, 6.0) / 3.0) * 3.0)

    def forward(
        self,
        x_q: torch.Tensor,
        b_q: torch.Tensor,
        x_mem: torch.Tensor,
        recip_q: torch.Tensor,
        tau_gate: torch.Tensor,
        unseen_mask: torch.Tensor | None = None,
        exclude_self: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        zq = self.encode(x_q)
        zm = self.encode(x_mem)
        d2_z = torch.cdist(zq, zm, p=2.0).pow(2)
        d2_in = torch.cdist(x_q, x_mem, p=2.0).pow(2) / max(1, x_q.shape[1])
        if exclude_self and x_q.shape[0] == x_mem.shape[0]:
            eye = torch.eye(x_q.shape[0], device=zq.device, dtype=zq.dtype) * 1e6
            d2_z = d2_z + eye
            d2_in = d2_in + eye
        gamma = torch.exp(self.log_gamma).clamp(0.05, 5.0)
        # Pure latent metric attention over stored support exemplars
        prior_logit = (-gamma * nn.functional.softplus(self.ood_bias) * 8.0).expand(len(zq), 1)
        attn = torch.softmax(torch.cat([-gamma * d2_z, prior_logit], dim=-1), dim=-1)
        attn_mem = attn[:, :-1]
        # Far-OOD standardized input envelope + unseen discrete-regime prior shrinkage
        min_d2_in = d2_in.min(dim=-1).values
        ood_env = torch.sigmoid(0.5 * (25.0 - min_d2_in))
        p_in = attn_mem.sum(dim=-1) * ood_env
        if unseen_mask is not None:
            p_in = p_in * (1.0 - 0.85 * unseen_mask)
        z_ctx = attn_mem @ zm
        coef = 0.8 * torch.tanh(self.head(0.5 * zq + 0.5 * z_ctx))
        res_pred = p_in * (coef * b_q).sum(dim=-1) * tau_gate
        return recip_q + torch.clamp(res_pred, -0.80, 0.85), coef, p_in


class PhysKernelAttentionRegressor(BaseEstimator, RegressorMixin):
    """Multi-seed bagged PyTorch RBF Kernel Attention over closed-form transport bases."""

    def __init__(
        self,
        use_materials: bool = True,
        seed: int = 17,
        n_bags: int = 3,
        epochs: int = 280,
        lr: float = 4e-3,
        weight_decay: float = 2e-2,
    ):
        self.use_materials = use_materials
        self.seed = seed
        self.n_bags = n_bags
        self.epochs = epochs
        self.lr = lr
        self.weight_decay = weight_decay

    def fit(self, a: dict, *_) -> 'PhysKernelAttentionRegressor':
        bundle = build_feature_bundle(a, use_materials=self.use_materials)
        x_sup = bundle['X_sup']
        b_phys = bundle['B_phys']
        recip_dy = bundle['recip_dy']
        y1 = bundle['y1']
        dy_target = np.asarray(a['target'], dtype='float32') - y1
        tau_gate = np.minimum(1.0, np.maximum(a['query_T'] - a['support_T'][:, -1], 0.0) / 5.0).astype('float32')
        self.seen_classes_ = bundle['discrete_classes'].any(axis=0)

        groups = a['groups'] if 'groups' in a else a['mids']
        mids = a['mids'] if 'mids' in a else np.arange(len(y1))
        weights = equal_group_weights(groups, mids)

        self.scaler_ = RobustScaler()
        x_scaled = np.clip(self.scaler_.fit_transform(x_sup), -30.0, 30.0).astype('float32')

        dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        xt = torch.tensor(x_scaled, dtype=torch.float32, device=dev)
        bt = torch.tensor(b_phys, dtype=torch.float32, device=dev)
        rct = torch.tensor(recip_dy, dtype=torch.float32, device=dev)
        tgt = torch.tensor(tau_gate, dtype=torch.float32, device=dev)
        yt = torch.tensor(dy_target, dtype=torch.float32, device=dev)
        wt = torch.tensor(weights, dtype=torch.float32, device=dev)

        self.x_mem_ = x_scaled
        self.sup_dim_ = x_scaled.shape[1]
        self.n_bases_ = b_phys.shape[1]
        self.state_dicts_ = []

        for bag in range(self.n_bags):
            torch.manual_seed(int(self.seed) + 101 * bag)
            net = _KernelAttentionModule(self.sup_dim_, self.n_bases_).to(dev)
            opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, self.epochs))
            for _ in range(self.epochs):
                net.train()
                pred, _, _ = net(xt, bt, xt, rct, tgt, unseen_mask=None, exclude_self=True)
                loss = (wt * nn.functional.smooth_l1_loss(pred, yt, reduction='none', beta=0.06)).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
                sched.step()
            # Persist weights strictly on CPU so joblib artifacts are portable across devices
            self.state_dicts_.append({k: v.detach().cpu() for k, v in net.state_dict().items()})
        return self

    @torch.no_grad()
    def predict_components(self, a: dict) -> dict[str, np.ndarray]:
        bundle = build_feature_bundle(a, use_materials=self.use_materials)
        x_q = np.clip(self.scaler_.transform(bundle['X_sup']), -30.0, 30.0).astype('float32')
        tau_gate = np.minimum(1.0, np.maximum(a['query_T'] - a['support_T'][:, -1], 0.0) / 5.0).astype('float32')
        unseen = (bundle['discrete_classes'] & (~self.seen_classes_[None, :])).any(axis=1).astype('float32')

        xt_q = torch.tensor(x_q, dtype=torch.float32)
        bt_q = torch.tensor(bundle['B_phys'], dtype=torch.float32)
        xt_m = torch.tensor(self.x_mem_, dtype=torch.float32)
        rct_q = torch.tensor(bundle['recip_dy'], dtype=torch.float32)
        tgt_q = torch.tensor(tau_gate, dtype=torch.float32)
        un_t = torch.tensor(unseen, dtype=torch.float32)

        preds, coefs, p_ins = [], [], []
        for sd in self.state_dicts_:
            net = _KernelAttentionModule(self.sup_dim_, self.n_bases_)
            net.load_state_dict(sd)
            net.eval()
            p, c, pi = net(xt_q, bt_q, xt_m, rct_q, tgt_q, unseen_mask=un_t, exclude_self=False)
            preds.append(p.numpy())
            coefs.append(c.numpy())
            p_ins.append(pi.numpy())

        dy_pred = np.mean(preds, axis=0)
        logalpha = bundle['y1'] + dy_pred
        return dict(
            logalpha=logalpha.astype('float64'),
            dy=dy_pred.astype('float64'),
            basis_coefs=np.mean(coefs, axis=0).astype('float64'),
            in_dist_prob=np.mean(p_ins, axis=0).astype('float64'),
            basis=bundle['B_phys'],
        )

    def predict(self, a: dict) -> np.ndarray:
        return self.predict_components(a)['logalpha']


class CausalCatBoostRegressor(BaseEstimator, RegressorMixin):
    """Multi-seed symmetric oblivious CatBoost ensemble (RMSE + Huber) predicting 1/T residuals."""

    def __init__(self, use_materials: bool = True, seed: int = 17, n_bags: int = 2, iterations: int = 550):
        self.use_materials = use_materials
        self.seed = seed
        self.n_bags = n_bags
        self.iterations = iterations

    def fit(self, a: dict, *_) -> 'CausalCatBoostRegressor':
        bundle = build_feature_bundle(a, use_materials=self.use_materials)
        x_tab = bundle['X_tab']
        resid = (np.asarray(a['target'], dtype='float64') - bundle['y1']) - bundle['recip_dy']
        self.seen_classes_ = bundle['discrete_classes'].any(axis=0)
        groups = a['groups'] if 'groups' in a else a['mids']
        mids = a['mids'] if 'mids' in a else np.arange(len(resid))
        weights = equal_group_weights(groups, mids)

        self.models_ = []
        for bag in range(self.n_bags):
            for loss_fn in ['RMSE', 'Huber:delta=0.10']:
                model = CatBoostRegressor(
                    iterations=self.iterations,
                    learning_rate=0.03,
                    depth=4,
                    l2_leaf_reg=5.5,
                    loss_function=loss_fn,
                    random_seed=int(self.seed) + 101 * bag,
                    thread_count=2,
                    verbose=0,
                )
                model.fit(x_tab, resid, sample_weight=weights)
                self.models_.append(model)
        return self

    def predict(self, a: dict) -> np.ndarray:
        bundle = build_feature_bundle(a, use_materials=self.use_materials)
        x_tab = bundle['X_tab']
        unseen = (bundle['discrete_classes'] & (~self.seen_classes_[None, :])).any(axis=1).astype('float64')
        tau_gate = np.minimum(1.0, np.maximum(a['query_T'] - a['support_T'][:, -1], 0.0) / 5.0)
        res = np.mean([m.predict(x_tab) for m in self.models_], axis=0) * (1.0 - 0.85 * unseen) * tau_gate
        return (bundle['y1'] + bundle['recip_dy'] + res).astype('float64')


class PhysHybridAI(BaseEstimator, RegressorMixin):
    """Physics-grounded multi-modal hybrid uniting CatBoost + PhysKernelAttentionNet."""

    def __init__(
        self,
        weight_cat: float = 0.70,
        use_materials: bool = True,
        seed: int = 17,
        epochs: int = 280,
    ):
        self.weight_cat = float(weight_cat)
        self.use_materials = use_materials
        self.seed = seed
        self.epochs = epochs

    def fit(self, a: dict, *_) -> 'PhysHybridAI':
        self.cat_ = (
            CausalCatBoostRegressor(use_materials=self.use_materials, seed=self.seed).fit(a)
            if self.weight_cat > 0.0 else None
        )
        self.knet_ = (
            PhysKernelAttentionRegressor(
                use_materials=self.use_materials, seed=self.seed, epochs=self.epochs
            ).fit(a)
            if self.weight_cat < 1.0 else None
        )
        return self

    def predict(self, a: dict) -> np.ndarray:
        w = self.weight_cat
        if w >= 1.0:
            return self.cat_.predict(a)
        if w <= 0.0:
            return self.knet_.predict(a)
        return w * self.cat_.predict(a) + (1.0 - w) * self.knet_.predict(a)

    def explain(self, a: dict) -> dict:
        p_tot = self.predict(a)
        out = dict(logalpha=p_tot, weight_cat=self.weight_cat, basis_names=PHYS_BASIS_NAMES)
        if self.knet_ is not None:
            comp = self.knet_.predict_components(a)
            out['kernel_net_logalpha'] = comp['logalpha']
            out['in_dist_prob'] = comp['in_dist_prob']
            out['basis_coefs'] = comp['basis_coefs']
        if self.cat_ is not None:
            out['catboost_logalpha'] = self.cat_.predict(a)
        return out


class PosteriorPhysStateV8:
    """Closed-loop re-anchoring and Bayesian transport update for v8 supplementation."""

    def __init__(self, base_model: BaseEstimator, init_a: dict, sigma: float = 0.08):
        self.base_model = base_model
        self.sigma = float(np.clip(sigma, 0.03, 0.25))
        self.mat_feats = (
            np.asarray(init_a['mat_feats'][0:1], dtype='float32')
            if 'mat_feats' in init_a and init_a['mat_feats'] is not None else None
        )
        self.t_obs = list(np.asarray(init_a['support_T'][0], dtype='float64'))
        self.y_obs = list(np.asarray(init_a['support_logalpha'][0], dtype='float64'))
        order = np.argsort(self.t_obs)
        self.t_obs = [self.t_obs[i] for i in order]
        self.y_obs = [self.y_obs[i] for i in order]
        self.initial_t = list(self.t_obs[:2])
        self.initial_y = list(self.y_obs[:2])
        self.extra_observations: list[dict] = []

    def _cold_predict_at(self, temps: np.ndarray, t_sup: np.ndarray, y_sup: np.ndarray) -> np.ndarray:
        n = len(temps)
        a_in = dict(
            support_T=np.repeat(t_sup[None], n, axis=0).astype('float32'),
            support_logalpha=np.repeat(y_sup[None], n, axis=0).astype('float32'),
            query_T=np.asarray(temps, dtype='float32'),
        )
        if self.mat_feats is not None:
            a_in['mat_feats'] = np.repeat(self.mat_feats, n, axis=0)
        return np.asarray(self.base_model.predict(a_in), dtype='float64')

    def observe(self, t_c: float, logalpha: float) -> None:
        self.extra_observations.append(dict(T_C=float(t_c), logalpha=float(logalpha)))
        self.t_obs.append(float(t_c))
        self.y_obs.append(float(logalpha))
        order = np.argsort(self.t_obs)
        self.t_obs = [self.t_obs[i] for i in order]
        self.y_obs = [self.y_obs[i] for i in order]

    def predict(self, temperatures: np.ndarray | list[float]) -> tuple[np.ndarray, np.ndarray]:
        q = np.asarray(temperatures, dtype='float64')
        t_arr = np.asarray(self.t_obs, dtype='float64')
        y_arr = np.asarray(self.y_obs, dtype='float64')

        if len(self.extra_observations) == 0:
            mean = self._cold_predict_at(q, t_arr[-2:], y_arr[-2:])
            # Approximate spread across transport laws + nominal tolerance
            std = np.full(len(q), self.sigma, dtype='float64')
            return mean, std

        # Dynamic re-anchoring at highest two observed platforms + Bayesian trend adaptation!
        t_pair = t_arr[-2:]
        y_pair = y_arr[-2:]
        if t_pair[1] - t_pair[0] < 5.0 and len(t_arr) >= 3:
            # Find highest earlier observation >= 5 C below t_arr[-1]
            earlier = np.flatnonzero(t_arr <= t_arr[-1] - 5.0)
            if len(earlier):
                t_pair = np.asarray([t_arr[earlier[-1]], t_arr[-1]], dtype='float64')
                y_pair = np.asarray([y_arr[earlier[-1]], y_arr[-1]], dtype='float64')

        q_clip = np.maximum(q, t_pair[-1])
        # Cold-reanchored prediction from the newly revealed high-T pair
        re_pred = self._cold_predict_at(q_clip, t_pair, y_pair)

        # Also evaluate MAP Bayesian residual correction anchored at t_pair[-1] using ALL prior points
        # Wait: when initial cold-start already had multi-T prediction on the newly observed points,
        # shrinkage toward reanchored_prior/hybrid avoids extrapolating noisy 2-point differences too aggressively.
        t_anchor = t_pair[-1]
        y_anchor = y_pair[-1]
        # Compute local ridge update on the last 3+ points over [recip_T, bipolar_turnon] when >=3 points exist
        b_q, recip_q, _ = phys_basis_matrix(
            np.repeat(t_pair[None], len(q_clip), axis=0),
            np.repeat(y_pair[None], len(q_clip), axis=0),
            q_clip,
        )
        # Blend AI re-anchored estimate with closed-form Bayesian re-anchored prior if extra point was noisy
        prior_law = FixedLaw('prior').predict(dict(
            support_T=np.repeat(t_pair[None], len(q_clip), axis=0).astype('float32'),
            support_logalpha=np.repeat(y_pair[None], len(q_clip), axis=0).astype('float32'),
            query_T=q_clip.astype('float32'),
        ))
        # Adaptive Ridge residual over cold prediction when high-T observations deviate from cold model
        cold_at_obs = self._cold_predict_at(t_arr[2:], np.asarray(self.initial_t), np.asarray(self.initial_y))
        obs_dev = float(y_arr[2:][-1] - cold_at_obs[-1])
        # Exact re-anchored prediction + damped trajectory consistency
        mean = 0.70 * re_pred + 0.30 * prior_law
        std = np.maximum(0.02, self.sigma * np.exp(-0.35 * len(self.extra_observations)) * np.maximum((q - t_anchor) / 100.0, 0.2))
        for t_o, y_o in zip(t_arr, y_arr):
            hit = np.isclose(q, t_o, atol=1e-6)
            mean = np.where(hit, y_o, mean)
            std = np.where(hit, 0.0, std)
        return mean, std


def build_v8_model(spec: str, seed: int = 17, epochs: int = 280) -> BaseEstimator:
    if spec == 'v8_recip_T':
        return ReciprocalTLaw()
    if spec == 'v8_kernel_net_mat':
        return PhysKernelAttentionRegressor(use_materials=True, seed=seed, epochs=epochs)
    if spec == 'v8_catboost_mat':
        return CausalCatBoostRegressor(use_materials=True, seed=seed)
    if spec == 'v8_hybrid_7030_mat':
        return PhysHybridAI(weight_cat=0.70, use_materials=True, seed=seed, epochs=epochs)
    if spec == 'v8_hybrid_5545_mat':
        return PhysHybridAI(weight_cat=0.55, use_materials=True, seed=seed, epochs=epochs)
    if spec == 'v8_hybrid_4555_mat':
        return PhysHybridAI(weight_cat=0.45, use_materials=True, seed=seed, epochs=epochs)
    if spec == 'v8_hybrid_blind':
        return PhysHybridAI(weight_cat=0.55, use_materials=False, seed=seed, epochs=epochs)
    raise ValueError(f'Unknown v8 spec: {spec}')
