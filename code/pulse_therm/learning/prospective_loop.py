"""Tamper-evident pre-registered prospective closed-loop LFA characterization (v8).

Implements:
1. `CurvatureAwarePosteriorV8`: assimilates intermediate observations (T*, alpha*) without
   falling into the U-shaped local-minimum aliasing trap that breaks 2-point re-anchoring.
2. `select_next_temperature`: active temperature selection (`ai_disagreement`, `farthest`,
   `uniform_midpoint`, `early_capped`) evaluated strictly from low-T anchors before querying high T.
3. Canonical SHA-256 CLI (`propose -> assimilate -> score`) ensuring zero post-hoc editing of
   blind predictions on new physical LFA batches.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr

from .phys_features import parse_material_chemistry
from .predict_v8 import load_deployment, validate_v8_support
from .train import json_write


def canonical_payload_sha256(payload: dict, exclude_keys: tuple[str, ...] = ('lock_sha256',)) -> str:
    """Compute deterministic SHA-256 over canonical JSON representation."""
    clean = {k: v for k, v in payload.items() if k not in exclude_keys}
    raw = json.dumps(clean, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode('utf-8')
    return hashlib.sha256(raw).hexdigest()


def verify_lock_integrity(lock_data: dict, sha_key: str = 'lock_sha256') -> None:
    """Raise ValueError if a pre-registered lock file has been altered."""
    recorded = lock_data.get(sha_key)
    if not recorded:
        raise ValueError(f'Missing integrity checksum field {sha_key!r}')
    actual = canonical_payload_sha256(lock_data, exclude_keys=(sha_key,))
    if actual != recorded:
        raise ValueError(f'Pre-registered lock checksum mismatch: expected {recorded}, got {actual}')


class CurvatureAwarePosteriorV8:
    """Curvature-preserving Bayesian/residual trajectory assimilator for sparse LFA scans."""

    def __init__(
        self,
        base_model,
        support_T: np.ndarray,
        support_logalpha: np.ndarray,
        mat_feats: np.ndarray | None = None,
        sigma: float = 0.08,
        radius_log: float = 0.467878,
    ):
        self.base_model = base_model
        t_arr = np.asarray(support_T, dtype='float64')
        y_arr = np.asarray(support_logalpha, dtype='float64')
        if t_arr.shape != (2,) or y_arr.shape != (2,):
            raise ValueError('CurvatureAwarePosteriorV8 requires two initial support points')
        order = np.argsort(t_arr)
        self.initial_t = t_arr[order].copy()
        self.initial_y = y_arr[order].copy()
        self.t_obs = list(self.initial_t)
        self.y_obs = list(self.initial_y)
        self.mat_feats = (
            np.asarray(mat_feats, dtype='float32').reshape(1, -1)
            if mat_feats is not None else None
        )
        self.sigma = float(np.clip(sigma, 0.03, 0.25))
        self.radius_log = float(max(radius_log, 0.05))
        self.extra_observations: list[dict] = []

    def _predict_pair(self, temps: np.ndarray, t_pair: np.ndarray, y_pair: np.ndarray) -> np.ndarray:
        n = len(temps)
        a_in = dict(
            support_T=np.repeat(np.asarray(t_pair, dtype='float32')[None], n, axis=0),
            support_logalpha=np.repeat(np.asarray(y_pair, dtype='float32')[None], n, axis=0),
            query_T=np.asarray(temps, dtype='float32'),
        )
        if self.mat_feats is not None:
            a_in['mat_feats'] = np.repeat(self.mat_feats, n, axis=0)
        return np.asarray(self.base_model.predict(a_in), dtype='float64')

    def epistemic_disagreement(self, temps: np.ndarray) -> np.ndarray:
        """Compute dual-modal epistemic disagreement |CatBoost - KernelNet| from cold supports."""
        n = len(temps)
        a_in = dict(
            support_T=np.repeat(self.initial_t.astype('float32')[None], n, axis=0),
            support_logalpha=np.repeat(self.initial_y.astype('float32')[None], n, axis=0),
            query_T=np.asarray(temps, dtype='float32'),
        )
        if self.mat_feats is not None:
            a_in['mat_feats'] = np.repeat(self.mat_feats, n, axis=0)
        if hasattr(self.base_model, 'explain'):
            exp = self.base_model.explain(a_in)
            if 'catboost_logalpha' in exp and 'kernel_net_logalpha' in exp:
                return np.abs(
                    np.asarray(exp['catboost_logalpha'], dtype='float64')
                    - np.asarray(exp['kernel_net_logalpha'], dtype='float64')
                )
        return np.zeros(n, dtype='float64')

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
        cold_q = self._predict_pair(q, self.initial_t, self.initial_y)

        if not self.extra_observations:
            std = np.sqrt(self.sigma ** 2 + self.epistemic_disagreement(q) ** 2)
            return cold_q, std

        t_extra = np.asarray([e['T_C'] for e in self.extra_observations], dtype='float64')
        y_extra = np.asarray([e['logalpha'] for e in self.extra_observations], dtype='float64')
        ord_e = np.argsort(t_extra)
        t_extra, y_extra = t_extra[ord_e], y_extra[ord_e]
        cold_extra = self._predict_pair(t_extra, self.initial_t, self.initial_y)

        preds = np.empty_like(q, dtype='float64')
        above = q > t_arr[-1]
        below = ~above

        if below.any():
            # Interior alignment along piecewise residual from initial anchor T1 to highest observed T*
            r_nodes = np.concatenate([[0.0], y_extra - cold_extra])
            t_nodes = np.concatenate([[self.initial_t[-1]], t_extra])
            preds[below] = cold_q[below] + np.interp(q[below], t_nodes, r_nodes)

        if above.any():
            # Anchor farthest baseline T0 with highest revealed T* to preserve global concavity
            t_pair = np.asarray([self.initial_t[0], t_arr[-1]], dtype='float64')
            y_pair = np.asarray([self.initial_y[0], y_arr[-1]], dtype='float64')
            if t_pair[1] - t_pair[0] < 5.0:
                t_pair, y_pair = t_arr[-2:], y_arr[-2:]
            re_ab = self._predict_pair(q[above], t_pair, y_pair)
            r_top = float(y_extra[-1] - cold_extra[-1])
            preds[above] = 0.65 * re_ab + 0.35 * (cold_q[above] + r_top)

        std = np.maximum(
            0.02,
            self.sigma * np.exp(-0.40 * len(self.extra_observations)) * np.maximum(
                np.abs(q - t_arr[-1]) / 100.0, 0.20
            ),
        )
        for t_o, y_o in zip(t_arr, y_arr):
            hit = np.isclose(q, t_o, atol=1e-6)
            preds = np.where(hit, y_o, preds)
            std = np.where(hit, 0.0, std)
        return preds, std


def select_next_temperature(
    model,
    support_T: np.ndarray,
    support_logalpha: np.ndarray,
    candidate_grid: np.ndarray | list[float],
    mat_feats: np.ndarray | None = None,
    strategy: str = 'ai_disagreement',
) -> tuple[float, dict[str, float]]:
    """Recommend next disambiguating measurement temperature T* from cold anchors."""
    cands = sorted({float(t) for t in candidate_grid if float(t) > float(np.max(support_T)) + 5.0})
    if not cands:
        raise ValueError('No eligible candidate temperatures strictly above support_T[-1] + 5 C')
    c_arr = np.asarray(cands, dtype='float64')
    state = CurvatureAwarePosteriorV8(model, support_T, support_logalpha, mat_feats=mat_feats)
    dis = state.epistemic_disagreement(c_arr)
    scores = {f'{tc:g}': float(d) for tc, d in zip(c_arr, dis)}

    if strategy == 'ai_disagreement':
        idx = int(np.argmax(dis)) if float(np.max(dis)) > 1e-12 else len(c_arr) - 1
        pick = float(c_arr[idx])
    elif strategy == 'farthest':
        obs = list(map(float, support_T))
        pick = max(cands, key=lambda t: min(abs(t - x) for x in obs))
    elif strategy == 'uniform_midpoint':
        pts = sorted(list(map(float, support_T)) + [float(c_arr.max())])
        gaps = [(pts[i + 1] - pts[i], 0.5 * (pts[i] + pts[i + 1])) for i in range(len(pts) - 1)]
        mid_t = max(gaps)[1]
        pick = min(cands, key=lambda t: abs(t - mid_t))
    elif strategy == 'early_capped':
        early = [t for t in cands if t <= 360.0]
        pick = max(early) if early else float(c_arr[int(0.7 * (len(c_arr) - 1))])
    else:
        raise ValueError(f'Unknown temperature acquisition strategy: {strategy}')
    return pick, scores


def _format_ci_table(temps: np.ndarray, logalpha_pred: np.ndarray, radius_log: float) -> list[dict]:
    rows = []
    for tc, lp in zip(temps, logalpha_pred):
        rows.append(dict(
            T_C=float(tc),
            predicted_logalpha=float(lp),
            predicted_alpha_mm2s=float(np.exp(lp)),
            conformal_90_alpha_low=float(np.exp(lp - radius_log)),
            conformal_90_alpha_high=float(np.exp(lp + radius_log)),
        ))
    return rows


def cmd_propose(args) -> dict:
    meta, model = load_deployment(args.run)
    if args.support_json:
        sup = json.loads(Path(args.support_json).read_text(encoding='utf-8'))
        t_sup, a_sup = validate_v8_support(sup['T_C'], sup['alpha'])
        sample_name = sup.get('sample_name', args.sample_name or '')
        material = sup.get('material', args.material or '')
        system = sup.get('system', args.system or '')
        grid = sup.get('candidate_grid', args.grid)
    else:
        t_sup, a_sup = validate_v8_support(args.support_T, args.support_alpha)
        sample_name = args.sample_name or ''
        material = args.material or ''
        system = args.system or ''
        grid = args.grid

    y_sup = np.log(a_sup.astype('float64'))
    mat_vec = parse_material_chemistry(sample_name=sample_name, material=material, system=system)
    grid_arr = np.asarray(sorted({float(t) for t in grid}), dtype='float64')
    t_star, acq_scores = select_next_temperature(
        model, t_sup, y_sup, grid_arr, mat_feats=mat_vec, strategy=args.strategy
    )

    state = CurvatureAwarePosteriorV8(model, t_sup, y_sup, mat_feats=mat_vec)
    cold_mean, cold_std = state.predict(grid_arr)
    radius_log = float(meta.get('calibration', {}).get('radius_log', 0.467878))

    payload = dict(
        schema=1,
        stage='propose_b0',
        created_utc=datetime.now(timezone.utc).isoformat(),
        model_run=str(args.run),
        model_sha256=meta.get('model_sha256', ''),
        specimen=dict(sample_name=sample_name, material=material, system=system),
        support_T_C=[float(x) for x in t_sup],
        support_alpha_mm2s=[float(x) for x in a_sup],
        strategy=args.strategy,
        recommended_T_star_C=float(t_star),
        acquisition_disagreement_log=acq_scores,
        conformal_radius_log=radius_log,
        cold_predictions=_format_ci_table(grid_arr, cold_mean, radius_log),
        cold_epistemic_std_log=[float(s) for s in cold_std],
    )
    payload['lock_sha256'] = canonical_payload_sha256(payload)
    json_write(args.out, payload)
    return payload


def cmd_assimilate(args) -> dict:
    lock = json.loads(Path(args.lock).read_text(encoding='utf-8'))
    verify_lock_integrity(lock)
    meta, model = load_deployment(args.run)

    t_sup = np.asarray(lock['support_T_C'], dtype='float64')
    y_sup = np.log(np.asarray(lock['support_alpha_mm2s'], dtype='float64'))
    spec = lock['specimen']
    mat_vec = parse_material_chemistry(spec.get('sample_name', ''), spec.get('material', ''), spec.get('system', ''))
    state = CurvatureAwarePosteriorV8(model, t_sup, y_sup, mat_feats=mat_vec)

    if len(args.obs_T) != len(args.obs_alpha):
        raise ValueError('--obs-T and --obs-alpha must have identical lengths')
    observed_extra = []
    for tc, al in zip(args.obs_T, args.obs_alpha):
        if al <= 0 or tc <= -273.15:
            raise ValueError('Observed alpha must be > 0 and T_C > -273.15')
        state.observe(float(tc), float(np.log(al)))
        observed_extra.append(dict(T_C=float(tc), alpha_mm2s=float(al)))

    grid_arr = np.asarray([row['T_C'] for row in lock['cold_predictions']], dtype='float64')
    post_mean, post_std = state.predict(grid_arr)
    cal = meta.get('calibration', {})
    if len(observed_extra) == 1 and 'radius_post_b1_log' in cal:
        radius_post = float(cal['radius_post_b1_log'])
    elif len(observed_extra) >= 2 and 'radius_post_b2_log' in cal:
        radius_post = float(cal['radius_post_b2_log'])
    else:
        radius_post = float(lock['conformal_radius_log']) * (0.65 if len(observed_extra) == 1 else 0.50)

    post_payload = dict(
        schema=1,
        stage='assimilated_b1',
        created_utc=datetime.now(timezone.utc).isoformat(),
        cold_lock_sha256=lock['lock_sha256'],
        specimen=spec,
        support_T_C=lock['support_T_C'],
        support_alpha_mm2s=lock['support_alpha_mm2s'],
        extra_observations=observed_extra,
        conformal_radius_log=radius_post,
        posterior_predictions=_format_ci_table(grid_arr, post_mean, radius_post),
        posterior_std_log=[float(s) for s in post_std],
    )
    post_payload['lock_sha256'] = canonical_payload_sha256(post_payload)
    json_write(args.out, post_payload)
    return post_payload


def _score_against_truth(pred_rows: list[dict], truth_map: dict[float, float], anchor_y: float, exclude_t: set[float]) -> dict:
    ys, ps, ts, covs = [], [], [], []
    for row in pred_rows:
        tc = float(row['T_C'])
        if any(abs(tc - ex) < 1e-4 for ex in exclude_t):
            continue
        match = [v for k, v in truth_map.items() if abs(k - tc) < 2.5]
        if not match:
            continue
        a_true = match[0]
        y_true = float(np.log(a_true))
        y_pred = float(row['predicted_logalpha'])
        ys.append(y_true)
        ps.append(y_pred)
        ts.append(tc)
        covs.append(float(row['conformal_90_alpha_low']) <= a_true <= float(row['conformal_90_alpha_high']))
    if not ys:
        raise ValueError('No overlapping non-support truth temperatures found to score')
    y_a, p_a = np.asarray(ys), np.asarray(ps)
    a_t, a_p = np.exp(y_a), np.exp(p_a)
    dy, dp = y_a - anchor_y, p_a - anchor_y
    r2_raw = float(1.0 - np.sum((a_t - a_p) ** 2) / max(np.sum((a_t - a_t.mean()) ** 2), 1e-14)) if len(y_a) > 1 else None
    r2_chg = float(1.0 - np.sum((dy - dp) ** 2) / max(np.sum((dy - dy.mean()) ** 2), 1e-14)) if len(dy) > 1 and np.var(dy) > 1e-12 else None
    cr = float(pearsonr(dy, dp)[0]) if len(dy) > 1 and np.std(dy) > 1e-12 and np.std(dp) > 1e-12 else None
    return dict(
        n_scored=len(ys),
        R2=r2_raw,
        change_r=cr,
        change_R2=r2_chg,
        log_RMSE=float(np.sqrt(np.mean((p_a - y_a) ** 2))),
        MAPE_percent=float(np.mean(np.abs(a_p - a_t) / a_t) * 100.0),
        conformal_coverage=float(np.mean(covs)),
    )


def cmd_score(args) -> dict:
    cold_lock = json.loads(Path(args.lock).read_text(encoding='utf-8'))
    verify_lock_integrity(cold_lock)
    truth_data = json.loads(Path(args.truth_json).read_text(encoding='utf-8'))
    truth_map = {float(k): float(v) for k, v in zip(truth_data['T_C'], truth_data['alpha'])}
    anc_y = float(np.log(cold_lock['support_alpha_mm2s'][-1]))
    sup_set = set(map(float, cold_lock['support_T_C']))

    report = dict(
        cold_lock_verified=True,
        cold_lock_sha256=cold_lock['lock_sha256'],
        specimen=cold_lock['specimen'],
        cold_b0=_score_against_truth(cold_lock['cold_predictions'], truth_map, anc_y, sup_set),
    )
    if args.post_lock:
        post_lock = json.loads(Path(args.post_lock).read_text(encoding='utf-8'))
        verify_lock_integrity(post_lock)
        if post_lock.get('cold_lock_sha256') != cold_lock['lock_sha256']:
            raise ValueError('post_lock does not match cold_lock SHA-256 chain')
        extra_t = {float(e['T_C']) for e in post_lock['extra_observations']}
        report['post_lock_verified'] = True
        report['assimilated'] = _score_against_truth(
            post_lock['posterior_predictions'], truth_map, anc_y, sup_set | extra_t
        )
        total_measured = len(sup_set) + len(extra_t)
        total_scan = len(truth_map)
        report['scan_steps_saved_fraction'] = float(max(0.0, (total_scan - total_measured) / max(total_scan, 1)))
    if args.out:
        json_write(args.out, report)
    return report


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='cmd', required=True)

    sp_p = sub.add_parser('propose', help='Propose T* and emit SHA-256 locked cold predictions')
    sp_p.add_argument('--run', type=Path, default=Path('reports/response_learning/nested_v8'))
    sp_p.add_argument('--support-json', type=Path)
    sp_p.add_argument('--support-T', type=float, nargs=2, default=[25.0, 50.0])
    sp_p.add_argument('--support-alpha', type=float, nargs=2)
    sp_p.add_argument('--grid', type=float, nargs='+', default=[100.0, 150.0, 200.0, 250.0, 300.0, 350.0, 400.0, 450.0, 500.0])
    sp_p.add_argument('--sample-name', default='')
    sp_p.add_argument('--material', default='')
    sp_p.add_argument('--system', default='')
    sp_p.add_argument('--strategy', default='ai_disagreement', choices=['ai_disagreement', 'farthest', 'uniform_midpoint', 'early_capped'])
    sp_p.add_argument('--out', type=Path, required=True)

    sp_a = sub.add_parser('assimilate', help='Verify cold lock and assimilate newly measured (T*, alpha*)')
    sp_a.add_argument('--run', type=Path, default=Path('reports/response_learning/nested_v8'))
    sp_a.add_argument('--lock', type=Path, required=True)
    sp_a.add_argument('--obs-T', type=float, nargs='+', required=True)
    sp_a.add_argument('--obs-alpha', type=float, nargs='+', required=True)
    sp_a.add_argument('--out', type=Path, required=True)

    sp_s = sub.add_parser('score', help='Verify hash chain and score locked predictions against measured high-T truth')
    sp_s.add_argument('--lock', type=Path, required=True)
    sp_s.add_argument('--post-lock', type=Path)
    sp_s.add_argument('--truth-json', type=Path, required=True)
    sp_s.add_argument('--out', type=Path)
    return p


if __name__ == '__main__':
    parsed = build_parser().parse_args()
    if parsed.cmd == 'propose':
        res = cmd_propose(parsed)
    elif parsed.cmd == 'assimilate':
        res = cmd_assimilate(parsed)
    else:
        res = cmd_score(parsed)
    print(json.dumps(res, ensure_ascii=False, indent=2))
