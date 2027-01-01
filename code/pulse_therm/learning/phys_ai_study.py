"""v8 nested-CV, chronological temporal, and closed-loop supplementation study runner."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr
from sklearn.model_selection import GroupKFold

from .data import DEFAULT_CACHE, DEFAULT_DATA, ROOT, file_sha, load_prepared, make_tasks, task_arrays
from .law_model import FixedLaw
from .nested import group_loss, material_mask, subset
from .phys_ai_model import (
    CANDIDATES_V8,
    CausalCatBoostRegressor,
    PhysHybridAI,
    PhysKernelAttentionRegressor,
    PosteriorPhysStateV8,
    build_v8_model,
)
from .phys_features import cell_material_matrix
from .train import conformal_group_radius, json_write, metrics


def v8_metrics(a_sub: dict, pred: np.ndarray) -> dict:
    """Compute v3-compatible metrics plus de-anchored `change_r` and `group_macro_log_RMSE`."""
    y = np.asarray(a_sub['target'], dtype=float)
    anc = np.asarray(a_sub['support_logalpha'][:, -1], dtype=float)
    res = metrics(y, pred, a_sub['mids'], anc)
    res['group_macro_log_RMSE'] = group_loss(a_sub, pred)
    dy = y - anc
    dp = np.asarray(pred, dtype=float) - anc
    res['change_r'] = (
        float(pearsonr(dy, dp)[0])
        if len(dy) > 1 and np.std(dy) > 1e-12 and np.std(dp) > 1e-12 else 0.0
    )
    return res


def load_v8_tasks(prepared: Path = DEFAULT_CACHE, data_dir: Path = DEFAULT_DATA):
    """Load prepared archive cells and attach static specimen periodic-table chemistry."""
    frame, curves, aux, manifest = load_prepared(prepared)
    mat_cell = cell_material_matrix(frame, data_dir)
    f_all = frame.copy()
    f_all['split'] = 'archive'
    tasks = make_tasks(f_all, 'archive', anchors=2)
    a = task_arrays(frame, curves, aux, tasks)
    query = frame.iloc[a['query_idx']]
    a['mids'] = query.mment_id.to_numpy()
    a['groups'] = query.split_group.to_numpy()
    a['mat_feats'] = mat_cell[a['query_idx']]
    return frame, curves, aux, manifest, tasks, a


def _predict_all_candidates(train: dict, target: dict, seed: int, epochs: int) -> tuple[dict[str, np.ndarray], dict]:
    """Fit shared base models once per fold and evaluate all candidates without redundant fits."""
    cat_mat = CausalCatBoostRegressor(use_materials=True, seed=seed).fit(train)
    net_mat = PhysKernelAttentionRegressor(use_materials=True, seed=seed, epochs=epochs).fit(train)
    cat_blind = CausalCatBoostRegressor(use_materials=False, seed=seed).fit(train)
    net_blind = PhysKernelAttentionRegressor(use_materials=False, seed=seed, epochs=epochs).fit(train)

    p_recip = FixedLaw('reciprocal_T').predict(target)
    p_cat_m = cat_mat.predict(target)
    p_net_m = net_mat.predict(target)
    p_cat_b = cat_blind.predict(target)
    p_net_b = net_blind.predict(target)

    preds = {
        'v8_recip_T': p_recip,
        'v8_kernel_net_mat': p_net_m,
        'v8_catboost_mat': p_cat_m,
        'v8_hybrid_7030_mat': 0.70 * p_cat_m + 0.30 * p_net_m,
        'v8_hybrid_5545_mat': 0.55 * p_cat_m + 0.45 * p_net_m,
        'v8_hybrid_4555_mat': 0.45 * p_cat_m + 0.55 * p_net_m,
        'v8_hybrid_blind': 0.55 * p_cat_b + 0.45 * p_net_b,
    }
    models = {
        'v8_recip_T': lambda: FixedLaw('reciprocal_T'),
        'v8_kernel_net_mat': lambda: net_mat,
        'v8_catboost_mat': lambda: cat_mat,
        'v8_hybrid_7030_mat': lambda: _assemble_hybrid(cat_mat, net_mat, 0.70, True, seed, epochs),
        'v8_hybrid_5545_mat': lambda: _assemble_hybrid(cat_mat, net_mat, 0.55, True, seed, epochs),
        'v8_hybrid_4555_mat': lambda: _assemble_hybrid(cat_mat, net_mat, 0.45, True, seed, epochs),
        'v8_hybrid_blind': lambda: _assemble_hybrid(cat_blind, net_blind, 0.55, False, seed, epochs),
    }
    return preds, models


def _assemble_hybrid(cat_m, net_m, w_cat: float, use_mat: bool, seed: int, epochs: int) -> PhysHybridAI:
    h = PhysHybridAI(weight_cat=w_cat, use_materials=use_mat, seed=seed, epochs=epochs)
    h.cat_ = cat_m
    h.knet_ = net_m
    return h


def fit_inner_v8(a: dict, frame: pd.DataFrame, seed: int, folds: int, epochs: int, eligible: list[str]):
    """Strict inner group-CV candidate selection over CANDIDATES_V8 (zero outer label exposure)."""
    cv = GroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    inner_preds = {spec: np.full(len(a['target']), np.nan) for spec in CANDIDATES_V8}
    proof = []
    for k, (itr, iva) in enumerate(cv.split(a['target'], groups=a['groups'])):
        tr, va = subset(a, itr), subset(a, iva)
        assert set(tr['groups']).isdisjoint(set(va['groups']))
        fold_preds, _ = _predict_all_candidates(tr, va, seed + k, epochs)
        for spec, p in fold_preds.items():
            inner_preds[spec][iva] = p
        proof.append(dict(
            fold=k,
            train_groups=sorted(set(tr['groups'])),
            val_groups=sorted(set(va['groups'])),
        ))
    mask = material_mask(frame, a)
    score_a = subset(a, np.flatnonzero(mask))
    scores = {spec: group_loss(score_a, p[mask]) for spec, p in inner_preds.items()}
    selected = min(eligible, key=scores.get)
    return selected, scores, proof, inner_preds


def run_nested(args):
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f'Use a new run directory: {out}')
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    start = time.time()

    frame, _, _, manifest, tasks, a = load_v8_tasks(args.prepared, args.data)
    query = frame.iloc[a['query_idx']]
    eligible = [c for c in CANDIDATES_V8 if c not in {'v8_recip_T', 'v8_hybrid_blind'}]
    code_files = ['phys_features.py', 'phys_ai_model.py', 'phys_ai_study.py', 'data.py', 'nested.py']

    protocol = dict(
        schema=1,
        protocol='v8_phys_ai',
        seeds=args.seeds,
        outer_folds=args.outer_folds,
        inner_folds=args.inner_folds,
        epochs=args.epochs,
        candidates=CANDIDATES_V8,
        eligible_AI_models=eligible,
        criterion='inner group_macro_log_RMSE (non-reference)',
        no_query_curves=True,
        prepared_manifest_sha256=file_sha(Path(args.prepared) / 'manifest.json'),
        code_sha256={n: file_sha(Path(__file__).parent / n) for n in code_files},
        caveats=[
            'Archive nested robustness study; not external prospective testing.',
            'Chemistry features parsed from specimen labels are validated alongside blind_physics ablation.',
        ],
    )
    json_write(out / 'protocol.json', protocol)

    predictions, fold_stats = [], []
    for seed in args.seeds:
        outer = GroupKFold(n_splits=args.outer_folds, shuffle=True, random_state=seed)
        for fold, (itr, ite) in enumerate(outer.split(a['target'], groups=a['groups'])):
            train, test = subset(a, itr), subset(a, ite)
            assert set(train['groups']).isdisjoint(set(test['groups']))
            selected, scores, proof, inner_oof = fit_inner_v8(train, frame, seed, args.inner_folds, args.epochs, eligible)

            directory = out / f'seed{seed}_fold{fold}'
            directory.mkdir()
            json_write(directory / 'selection.json', dict(
                selected=selected, inner_scores=scores, eligible=eligible,
                outer_train_groups=sorted(set(train['groups'])),
                outer_test_groups=sorted(set(test['groups'])),
                inner_folds=proof,
            ))

            preds_test, fitted_builders = _predict_all_candidates(train, test, seed, args.epochs)
            preds_train, _ = _predict_all_candidates(train, train, seed, args.epochs)

            chosen_model = fitted_builders[selected]()
            joblib.dump(chosen_model, directory / 'selected.joblib')

            # Negative control: shuffled target change inside train
            shuffled = {k: v.copy() for k, v in train.items()}
            changes = shuffled['target'] - shuffled['support_logalpha'][:, -1]
            np.random.default_rng(seed + fold + 10000).shuffle(changes)
            shuffled['target'] = shuffled['support_logalpha'][:, -1] + changes
            perm_model = build_v8_model(selected, seed, args.epochs).fit(shuffled)
            perm_pred = perm_model.predict(test)

            results = query.iloc[ite].copy().reset_index(drop=True)
            results['seed'], results['outer_fold'], results['selected_model'] = seed, fold, selected
            results['anchor_logalpha'] = test['support_logalpha'][:, -1]
            results['target_logalpha'] = test['target']
            results['selected_logalpha'] = preds_test[selected]
            results['constant_anchor_logalpha'] = test['support_logalpha'][:, -1]
            results['permuted_change_logalpha'] = perm_pred
            for spec in CANDIDATES_V8:
                results[f'{spec}_logalpha'] = preds_test[spec]
            results.to_csv(directory / 'outer_predictions.csv', index=False, encoding='utf-8-sig')

            tr_nonref = material_mask(frame, train)
            te_nonref = material_mask(frame, test)
            fold_models = {}
            for spec in CANDIDATES_V8:
                fold_models[spec] = dict(
                    train=v8_metrics(subset(train, np.flatnonzero(tr_nonref)), preds_train[spec][tr_nonref]),
                    outer=v8_metrics(subset(test, np.flatnonzero(te_nonref)), preds_test[spec][te_nonref]),
                )
            json_write(directory / 'metrics.json', dict(seed=seed, fold=fold, selected=selected, models=fold_models))
            predictions.append(results)
            fold_stats.append(dict(seed=seed, fold=fold, selected=selected, outer=fold_models[selected]['outer']))
            print(json.dumps(dict(
                seed=seed, fold=fold, selected=selected,
                chgR=round(fold_models[selected]['outer']['change_r'], 4),
                chgR2=round(fold_models[selected]['outer']['change_R2'], 4),
                grpRMSE=round(fold_models[selected]['outer']['group_macro_log_RMSE'], 5),
                elapsed_s=round(time.time() - start, 1),
            )), flush=True)

    combined = pd.concat(predictions, ignore_index=True)
    combined.to_csv(out / 'all_outer_predictions.csv', index=False, encoding='utf-8-sig')

    reports = {}
    for seed, g in combined.groupby('seed'):
        nr = ~g.is_reference.to_numpy(dtype=bool)
        gg = g.loc[nr]
        aa = dict(
            target=gg.target_logalpha.to_numpy(),
            mids=gg.mment_id.to_numpy(),
            groups=gg.split_group.to_numpy(),
            support_logalpha=gg.anchor_logalpha.to_numpy()[:, None],
        )
        reports[str(seed)] = {
            name: v8_metrics(aa, gg[f'{name}_logalpha'].to_numpy())
            for name in ['selected', *CANDIDATES_V8, 'constant_anchor', 'permuted_change']
        }

    mean_cols = [
        'target_logalpha', 'anchor_logalpha', 'selected_logalpha',
        'v8_hybrid_5545_mat_logalpha', 'v8_hybrid_4555_mat_logalpha',
        'v8_hybrid_blind_logalpha', 'v8_recip_T_logalpha',
    ]
    averaged = combined.groupby(['cell', 'mment_id', 'split_group', 'is_reference'])[mean_cols].mean().reset_index()
    g_nr = averaged[~averaged.is_reference].reset_index(drop=True)
    aa_nr = dict(
        target=g_nr.target_logalpha.to_numpy(),
        mids=g_nr.mment_id.to_numpy(),
        groups=g_nr.split_group.to_numpy(),
        support_logalpha=g_nr.anchor_logalpha.to_numpy()[:, None],
    )

    # Group cluster bootstrap 95% CIs on pooled non-reference predictions
    rng = np.random.default_rng(9127)
    unique_grps = g_nr.split_group.unique()
    boot_r2, boot_cr, boot_rmse = [], [], []
    for _ in range(1000):
        sampled = rng.choice(unique_grps, len(unique_grps), replace=True)
        ix = np.concatenate([np.flatnonzero(g_nr.split_group.to_numpy() == grp) for grp in sampled])
        m_boot = v8_metrics(subset(aa_nr, ix), g_nr.selected_logalpha.to_numpy()[ix])
        if m_boot['R2'] is not None:
            boot_r2.append(m_boot['R2'])
        boot_cr.append(m_boot['change_r'])
        boot_rmse.append(m_boot['group_macro_log_RMSE'])

    # Final deployment fit + conformal calibration strictly from inner-CV OOF residuals
    selected_full, scores_full, proof_full, inner_oof_full = fit_inner_v8(
        a, frame, 17, args.inner_folds, args.epochs, eligible
    )
    nonref_idx = np.flatnonzero(material_mask(frame, a))
    cal_res = conformal_group_radius(
        subset(a, nonref_idx),
        inner_oof_full[selected_full][nonref_idx],
        a['groups'][nonref_idx],
        coverage=0.90,
    )
    deployed = build_v8_model(selected_full, 17, args.epochs).fit(a)
    joblib.dump(deployed, out / 'deployment.joblib')
    json_write(out / 'deployment.json', dict(
        schema=1,
        protocol='v8_phys_ai',
        selected=selected_full,
        inner_scores=scores_full,
        eligible=eligible,
        calibration=cal_res,
        prepared_manifest_sha256=protocol['prepared_manifest_sha256'],
        model_sha256=file_sha(out / 'deployment.joblib'),
        support_bounds=dict(
            T_C=[float(a['support_T'].min()), float(a['support_T'].max())],
            logalpha=[float(a['support_logalpha'].min()), float(a['support_logalpha'].max())],
            query_T_C=[float(a['query_T'].min()), float(a['query_T'].max())],
        ),
        note='Refit on full prepared archive after nested evaluation; archive scores are NOT independent tests.',
    ))

    summary = dict(
        per_seed=reports,
        repeat_mean_non_reference=dict(
            selected=v8_metrics(aa_nr, g_nr.selected_logalpha.to_numpy()),
            hybrid_5545=v8_metrics(aa_nr, g_nr.v8_hybrid_5545_mat_logalpha.to_numpy()),
            hybrid_4555=v8_metrics(aa_nr, g_nr.v8_hybrid_4555_mat_logalpha.to_numpy()),
            blind_physics=v8_metrics(aa_nr, g_nr.v8_hybrid_blind_logalpha.to_numpy()),
            recip_T=v8_metrics(aa_nr, g_nr.v8_recip_T_logalpha.to_numpy()),
        ),
        R2_group_bootstrap95=np.quantile(boot_r2, [0.025, 0.975]).tolist(),
        change_r_group_bootstrap95=np.quantile(boot_cr, [0.025, 0.975]).tolist(),
        grp_log_RMSE_bootstrap95=np.quantile(boot_rmse, [0.025, 0.975]).tolist(),
        n_independent_group_proxies=len(unique_grps),
        folds=fold_stats,
        elapsed_seconds=time.time() - start,
    )
    json_write(out / 'summary.json', summary)
    print(json.dumps(summary['repeat_mean_non_reference'], indent=2))
    return summary


def run_temporal(args):
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f'Use a new run directory: {out}')
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)

    frame, _, _, _, _, a = load_v8_tasks(args.prepared, args.data)
    m = pd.read_csv(Path(args.data) / 'measurements.csv', usecols=['mment_id', 'date'])
    dates = pd.to_datetime(m.date, format='mixed', dayfirst=True, errors='coerce')
    frame['measurement_date'] = frame.mment_id.map(dict(zip(m.mment_id, dates)))
    cutoff = pd.Timestamp(args.cutoff)
    maxdates = frame.groupby('split_group').measurement_date.max()
    train_groups = set(maxdates[maxdates < cutoff].index)
    test_groups = set(maxdates[maxdates >= cutoff].index)
    assert train_groups.isdisjoint(test_groups)

    query = frame.iloc[a['query_idx']]
    itr = np.flatnonzero(query.split_group.isin(train_groups))
    ite = np.flatnonzero(query.split_group.isin(test_groups) & query.measurement_date.ge(cutoff))
    train, test = subset(a, itr), subset(a, ite)
    eligible = [c for c in CANDIDATES_V8 if c not in {'v8_recip_T', 'v8_hybrid_blind'}]

    selected, scores, proof, _ = fit_inner_v8(train, frame, 17, 3, args.epochs, eligible)
    preds_te, builders = _predict_all_candidates(train, test, 17, args.epochs)
    preds_tr, _ = _predict_all_candidates(train, train, 17, args.epochs)

    joblib.dump(builders[selected](), out / 'selected.joblib')
    nonref = material_mask(frame, test)
    tr_nonref = material_mask(frame, train)

    report = {}
    for spec in CANDIDATES_V8:
        report[spec] = dict(
            non_reference=v8_metrics(subset(test, np.flatnonzero(nonref)), preds_te[spec][nonref]),
            all=v8_metrics(test, preds_te[spec]),
            train_non_reference=v8_metrics(subset(train, np.flatnonzero(tr_nonref)), preds_tr[spec][tr_nonref]),
        )
    res_df = query.iloc[ite].copy().reset_index(drop=True)
    res_df['target_logalpha'] = test['target']
    res_df['anchor_logalpha'] = test['support_logalpha'][:, -1]
    res_df['selected_logalpha'] = preds_te[selected]
    for spec in CANDIDATES_V8:
        res_df[f'{spec}_logalpha'] = preds_te[spec]
    res_df.to_csv(out / 'future_predictions.csv', index=False, encoding='utf-8-sig')

    final = dict(
        cutoff=str(cutoff.date()),
        selected=selected,
        inner_scores=scores,
        models=report,
        future_queries=int(nonref.sum()),
        future_groups=len(np.unique(test['groups'][nonref])),
    )
    json_write(out / 'metrics.json', final)
    print(json.dumps(dict(selected=selected, nonref_metrics=report[selected]['non_reference'], recip=report['v8_recip_T']['non_reference']), indent=2))
    return final


def run_posterior(args):
    """Compare v8 closed-loop re-anchored supplementation against static & v7-style baselines."""
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f'Use a new run directory: {out}')
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)

    frame, _, _, _, _, a = load_v8_tasks(args.prepared, args.data)
    rows = []
    for seed in [17, 31, 53]:
        cv = GroupKFold(n_splits=5, shuffle=True, random_state=seed)
        for fold, (itr, ite) in enumerate(cv.split(a['target'], groups=a['groups'])):
            tr, te = subset(a, itr), subset(a, ite)
            model = PhysHybridAI(weight_cat=0.55, use_materials=True, seed=seed, epochs=args.epochs).fit(tr)
            # Group-level median residual scale
            tr_nr = material_mask(frame, tr)
            tr_rmse = float(np.sqrt(np.mean((model.predict(subset(tr, np.flatnonzero(tr_nr))) - tr['target'][tr_nr]) ** 2)))

            mids = np.unique(te['mids'])
            for mid in mids:
                ids = np.flatnonzero(te['mids'] == mid)
                ids = ids[np.argsort(te['query_T'][ids])]
                if len(ids) < 3:
                    continue
                target_id = ids[-1]
                target_T = float(te['query_T'][target_id])
                cand_ids = ids[:-1]
                t_cands = [float(te['query_T'][i]) for i in cand_ids]
                y_cands = {float(te['query_T'][i]): float(te['target'][i]) for i in cand_ids}

                init_sub = subset(te, np.asarray([target_id]))
                for policy in ['farthest', 'uniform_midpoint']:
                    state = PosteriorPhysStateV8(model, init_sub, sigma=tr_rmse)
                    # Budget 0
                    p0, s0 = state.predict([target_T])
                    rows.append(dict(
                        seed=seed, fold=fold, mment_id=mid, split_group=te['groups'][target_id],
                        is_reference=bool(frame.iloc[int(te['query_idx'][target_id])].is_reference),
                        target_logalpha=float(te['target'][target_id]),
                        anchor_logalpha=float(te['support_logalpha'][target_id, -1]),
                        policy=policy, method='v8_posterior', budget=0, predicted_logalpha=float(p0[0]),
                    ))
                    remaining = list(t_cands)
                    observed_t, observed_y = list(te['support_T'][target_id]), list(te['support_logalpha'][target_id])
                    for budget in [1, 2]:
                        if policy == 'farthest':
                            pick = max(remaining, key=lambda t: min(abs(t - x) for x in observed_t))
                        else:
                            # Point nearest midpoint of largest unobserved temperature interval
                            pts = sorted(observed_t + [target_T])
                            gaps = [(pts[i + 1] - pts[i], 0.5 * (pts[i] + pts[i + 1])) for i in range(len(pts) - 1)]
                            mid_t = max(gaps)[1]
                            pick = min(remaining, key=lambda t: abs(t - mid_t))
                        remaining.remove(pick)
                        val = y_cands[pick]
                        observed_t.append(pick)
                        observed_y.append(val)
                        state.observe(pick, val)
                        pm, _ = state.predict([target_T])
                        rows.append(dict(
                            seed=seed, fold=fold, mment_id=mid, split_group=te['groups'][target_id],
                            is_reference=bool(frame.iloc[int(te['query_idx'][target_id])].is_reference),
                            target_logalpha=float(te['target'][target_id]),
                            anchor_logalpha=float(te['support_logalpha'][target_id, -1]),
                            policy=policy, method='v8_posterior', budget=budget, predicted_logalpha=float(pm[0]),
                        ))
                        # Reanchored 0-parameter prior baseline for exact comparison
                        order = np.argsort(observed_t)[-2:]
                        prior_in = dict(
                            support_T=np.asarray(observed_t)[order][None].astype('float32'),
                            support_logalpha=np.asarray(observed_y)[order][None].astype('float32'),
                            query_T=np.asarray([target_T], dtype='float32'),
                        )
                        rows.append(dict(
                            seed=seed, fold=fold, mment_id=mid, split_group=te['groups'][target_id],
                            is_reference=bool(frame.iloc[int(te['query_idx'][target_id])].is_reference),
                            target_logalpha=float(te['target'][target_id]),
                            anchor_logalpha=float(te['support_logalpha'][target_id, -1]),
                            policy=policy, method='reanchored_prior', budget=budget,
                            predicted_logalpha=float(FixedLaw('prior').predict(prior_in)[0]),
                        ))

    df = pd.DataFrame(rows)
    df.to_csv(out / 'supplementation.csv', index=False, encoding='utf-8-sig')
    nr = df[~df.is_reference]
    summary = {}
    for (method, policy, budget), g in nr.groupby(['method', 'policy', 'budget']):
        aa = dict(
            target=g.target_logalpha.to_numpy(),
            mids=g.mment_id.to_numpy(),
            groups=g.split_group.to_numpy(),
            support_logalpha=g.anchor_logalpha.to_numpy()[:, None],
        )
        m_res = v8_metrics(aa, g.predicted_logalpha.to_numpy())
        summary[f'{method}|{policy}|b{budget}'] = {k: m_res[k] for k in ['R2', 'Pearson_r', 'change_r', 'change_R2', 'group_macro_log_RMSE']}
    json_write(out / 'summary.json', summary)
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', choices=['nested', 'temporal', 'posterior'], required=True)
    p.add_argument('--prepared', type=Path, default=DEFAULT_CACHE)
    p.add_argument('--data', type=Path, default=DEFAULT_DATA)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--seeds', type=int, nargs='+', default=[17, 31, 53])
    p.add_argument('--outer-folds', type=int, default=5)
    p.add_argument('--inner-folds', type=int, default=3)
    p.add_argument('--epochs', type=int, default=260)
    p.add_argument('--cutoff', default='2023-01-01')
    args = p.parse_args()
    if args.mode == 'nested':
        run_nested(args)
    elif args.mode == 'temporal':
        run_temporal(args)
    else:
        run_posterior(args)
