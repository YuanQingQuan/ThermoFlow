"""Inference CLI for the v8 Physics-Grounded Material-Aware Hybrid AI.

Loads a verified deployment bundle (`deployment.json` + `deployment.joblib`), validates
SHA-256 integrity, enforces zero-leakage support contracts, provides closed-loop Bayesian
re-anchoring via optional `--observations-json`, and outputs calibrated 90% conformal intervals
alongside interpretable transport-mechanism attributions (`basis_coefs`) and OOD confidence.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np

from .data import DEFAULT_CACHE, DEFAULT_DATA, file_sha, load_prepared
from .phys_ai_model import PosteriorPhysStateV8
from .phys_features import (
    MAT_FEATURE_NAMES,
    PHYS_BASIS_NAMES,
    cell_material_matrix,
    parse_material_chemistry,
)


def validate_v8_support(temperatures, alpha) -> tuple[np.ndarray, np.ndarray]:
    """Validate two support temperature platforms in physical units."""
    t = np.asarray(temperatures, dtype='float32')
    a = np.asarray(alpha, dtype='float32')
    if t.ndim != 1 or len(t) != 2 or a.shape != (2,):
        raise ValueError('v8 requires exactly two support platforms: T_C [2] and alpha [2]')
    if not (np.isfinite(t).all() and np.isfinite(a).all()):
        raise ValueError('Support T_C and alpha must be finite')
    if np.any(a <= 0) or np.any(t <= -273.15):
        raise ValueError('alpha must be positive and T_C must exceed absolute zero (-273.15 C)')
    order = np.argsort(t)
    t, a = t[order], a[order]
    if t[1] - t[0] < 5.0:
        raise ValueError('Support temperature separation must be at least 5 C')
    return t, a


def load_deployment(run_dir: Path) -> tuple[dict, object]:
    """Load and SHA-256-verify a v8 deployment checkpoint."""
    meta_path = run_dir / 'deployment.json'
    model_path = run_dir / 'deployment.joblib'
    if not meta_path.exists() or not model_path.exists():
        raise FileNotFoundError(f'Missing deployment.json or deployment.joblib in {run_dir}')
    meta = json.loads(meta_path.read_text(encoding='utf-8'))
    actual_sha = file_sha(model_path)
    expected_sha = meta.get('model_sha256')
    if expected_sha and actual_sha != expected_sha:
        raise ValueError(
            f'Checksum mismatch for {model_path}: expected {expected_sha}, got {actual_sha}'
        )
    model = joblib.load(model_path)
    return meta, model


def predict_v8(args) -> dict:
    run_dir = Path(args.run)
    meta, model = load_deployment(run_dir)

    if args.support_npz:
        with np.load(args.support_npz, allow_pickle=False) as d:
            t_sup, a_sup = validate_v8_support(d['T_C'], d['alpha'])
        mat_vec = parse_material_chemistry(
            sample_name=args.sample_name or '',
            material=args.material or '',
            system=args.system or '',
        )
        source_info = dict(mode='support_npz', path=str(args.support_npz))
    elif args.mment:
        manifest_path = Path(args.prepared) / 'manifest.json'
        if meta.get('prepared_manifest_sha256') and file_sha(manifest_path) != meta['prepared_manifest_sha256']:
            raise ValueError('Prepared archive manifest SHA-256 differs from deployment training archive')
        frame, _, _, _ = load_prepared(args.prepared)
        g = frame[frame.mment_id.eq(args.mment)].sort_values('T_C')
        if g.empty:
            raise ValueError(f'Unknown measurement ID: {args.mment}')
        picked = []
        for row in g.itertuples():
            if not picked or row.T_C - picked[-1].T_C >= 5.0:
                picked.append(row)
            if len(picked) == 2:
                break
        if len(picked) < 2:
            raise ValueError(f'Measurement {args.mment} has fewer than two eligible support platforms (>= 5 C apart)')
        t_sup, a_sup = validate_v8_support(
            [r.T_C for r in picked],
            [r.alpha for r in picked],
        )
        if any(x is not None for x in [args.sample_name, args.material, args.system]):
            mat_vec = parse_material_chemistry(
                sample_name=args.sample_name or '',
                material=args.material or '',
                system=args.system or '',
            )
        else:
            mat_cell = cell_material_matrix(frame, Path(args.data))
            mat_vec = mat_cell[int(picked[-1].cell)]
        source_info = dict(mode='archive_mment', mment_id=args.mment)
    else:
        raise ValueError('Supply either --mment or --support-npz')

    qt = np.asarray(args.temperatures, dtype='float32')
    if qt.ndim != 1 or len(qt) == 0 or not np.isfinite(qt).all():
        raise ValueError('--temperatures must be a non-empty list of finite numbers')
    if np.any(qt < t_sup[-1] - 1e-6):
        raise ValueError(
            f'v8 inference predicts at/above the highest support T ({float(t_sup[-1]):.1f} C); got min {float(qt.min()):.1f} C'
        )

    n = len(qt)
    a_in = dict(
        support_T=np.repeat(t_sup[None], n, axis=0).astype('float32'),
        support_logalpha=np.repeat(np.log(a_sup)[None], n, axis=0).astype('float32'),
        query_T=qt.astype('float32'),
        mat_feats=np.repeat(mat_vec[None], n, axis=0).astype('float32'),
    )

    cal = meta.get('calibration', {})
    radius = cal.get('radius_log')
    if radius is not None:
        q_lo, q_hi = -float(radius), float(radius)
    else:
        q_lo = float(cal.get('q_lo', -0.15))
        q_hi = float(cal.get('q_hi', 0.15))

    observations = []
    if args.observations_json:
        raw_obs = json.loads(Path(args.observations_json).read_text(encoding='utf-8'))
        for item in raw_obs:
            t_val = float(item['T_C'])
            if 'logalpha' in item:
                la_val = float(item['logalpha'])
            elif 'alpha' in item:
                a_val = float(item['alpha'])
                if a_val <= 0:
                    raise ValueError('Observed alpha must be positive')
                la_val = float(np.log(a_val))
            else:
                raise ValueError('Each observation must contain T_C and either alpha or logalpha')
            observations.append(dict(T_C=t_val, logalpha=la_val))

    caveats = []
    bounds = meta.get('support_bounds', {})
    if bounds:
        st_lo, st_hi = bounds.get('T_C', [-1e9, 1e9])
        qt_lo, qt_hi = bounds.get('query_T_C', [-1e9, 1e9])
        if float(t_sup.min()) < st_lo or float(t_sup.max()) > st_hi:
            caveats.append('Support temperatures fall outside archive training bounds.')
        if float(qt.min()) < qt_lo or float(qt.max()) > qt_hi:
            caveats.append('Query temperatures fall outside archive training bounds.')

    if observations:
        sigma_est = max(0.03, 0.5 * (abs(q_hi) + abs(q_lo)))
        state = PosteriorPhysStateV8(model, a_in, sigma=sigma_est)
        for obs in observations:
            state.observe(obs['T_C'], obs['logalpha'])
        pred_mean, pred_std = state.predict(qt)
        rows = []
        for i in range(n):
            lo = float(pred_mean[i] - 1.645 * pred_std[i])
            hi = float(pred_mean[i] + 1.645 * pred_std[i])
            rows.append(dict(
                T_C=float(qt[i]),
                predicted_logalpha=float(pred_mean[i]),
                predicted_alpha=float(np.exp(pred_mean[i])),
                posterior_std_log=float(pred_std[i]),
                alpha_interval_90=[float(np.exp(lo)), float(np.exp(hi))],
            ))
    else:
        if hasattr(model, 'explain'):
            exp = model.explain(a_in)
            pred_la = exp['logalpha']
            in_dist = exp.get('in_dist_prob')
            coefs = exp.get('basis_coefs')
        else:
            pred_la = model.predict(a_in)
            exp, in_dist, coefs = {}, None, None

        if in_dist is not None and float(np.min(in_dist)) < 0.25:
            caveats.append('Low kernel-attention in-distribution score (<0.25); prediction blends toward physical prior.')

        rows = []
        for i in range(n):
            lo = float(pred_la[i] + q_lo)
            hi = float(pred_la[i] + q_hi)
            entry = dict(
                T_C=float(qt[i]),
                predicted_logalpha=float(pred_la[i]),
                predicted_alpha=float(np.exp(pred_la[i])),
                alpha_interval_90=[float(np.exp(lo)), float(np.exp(hi))],
            )
            if in_dist is not None:
                entry['in_dist_prob'] = float(in_dist[i])
            if coefs is not None:
                ranked = sorted(
                    zip(PHYS_BASIS_NAMES, coefs[i].tolist()),
                    key=lambda kv: abs(kv[1]),
                    reverse=True,
                )[:3]
                entry['top_transport_modes'] = [dict(mode=k, weight=float(v)) for k, v in ranked]
            rows.append(entry)

    out = dict(
        schema=1,
        protocol=meta.get('protocol', 'v8_phys_ai'),
        selected_model=meta.get('selected'),
        model_sha256=meta.get('model_sha256'),
        source=source_info,
        support=dict(T_C=[float(x) for x in t_sup], alpha=[float(x) for x in a_sup]),
        material_parsed={name: float(val) for name, val in zip(MAT_FEATURE_NAMES, mat_vec)},
        blind_physics_mode=bool(mat_vec[0] < 0.5),
        n_extra_observations=len(observations),
        predictions=rows,
        caveats=caveats,
    )
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, required=True, help='v8 run directory with deployment.json & deployment.joblib')
    p.add_argument('--mment', type=str, default=None, help='Measurement ID from prepared archive')
    p.add_argument('--support-npz', type=Path, default=None, help='NPZ file containing T_C [2] and alpha [2]')
    p.add_argument('--temperatures', type=float, nargs='+', required=True, help='Target query temperatures (C)')
    p.add_argument('--prepared', type=Path, default=DEFAULT_CACHE)
    p.add_argument('--data', type=Path, default=DEFAULT_DATA)
    p.add_argument('--sample-name', type=str, default=None)
    p.add_argument('--material', type=str, default=None)
    p.add_argument('--system', type=str, default=None)
    p.add_argument('--observations-json', type=Path, default=None)
    p.add_argument('--out', type=Path, default=None)
    args = p.parse_args()
    result = predict_v8(args)
    text = json.dumps(result, ensure_ascii=False, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + '\n', encoding='utf-8')
    print(text)


if __name__ == '__main__':
    main()
