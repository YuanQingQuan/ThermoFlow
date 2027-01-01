"""Repeated nested acquisition-group CV; model selection never sees outer labels.

This is a robustness study on an already explored archive, not a new independent
prospective experiment. Original train/val/test run remains untouched.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupKFold

from .data import DEFAULT_CACHE,ROOT,load_prepared,make_tasks,task_arrays,file_sha
from .law_model import build_model,candidate_specs,LAW_NAMES
from .train import metrics,json_write


def subset(a, ids):
    return {key:value[ids] for key,value in a.items()}


def group_loss(a, pred):
    # Equal query weight inside measurement; equal measurement weight inside group.
    per = pd.DataFrame(dict(group=a['groups'],mid=a['mids'],
                            se=(pred-a['target'])**2)).groupby(['group','mid']).se.mean()
    return float(np.sqrt(per.groupby(level=0).mean().mean()))


def scalar_metrics(a,pred):
    result = metrics(a['target'],pred,a['mids'],a['support_logalpha'][:,-1])
    result['group_macro_log_RMSE'] = group_loss(a,pred)
    return result


def material_mask(frame, a):
    return ~frame.iloc[a['query_idx']].is_reference.to_numpy(dtype=bool)


def fit_inner(a, frame, curves, candidates, seed, folds, epochs,criterion='group_log',eligible=None):
    cv = GroupKFold(n_splits=folds,shuffle=True,random_state=seed)
    inner_predictions = {spec:np.full(len(a['target']),np.nan) for spec in candidates}
    proof = []
    for k,(itr,iva) in enumerate(cv.split(a['target'],groups=a['groups'])):
        train, val = subset(a,itr),subset(a,iva)
        train_groups,val_groups = set(train['groups']),set(val['groups'])
        assert train_groups.isdisjoint(val_groups)
        # Includes single-temperature/anonymous training cells, but no held-out group.
        cells = frame.split_group.isin(train_groups).to_numpy()
        for spec in candidates:
            model = build_model(spec,seed,epochs).fit(train,curves[cells])
            inner_predictions[spec][iva] = model.predict(val)
        proof.append(dict(fold=k,train_groups=sorted(train_groups),val_groups=sorted(val_groups)))
    if not all(np.isfinite(p).all() for p in inner_predictions.values()):
        raise ValueError('Incomplete/nonfinite inner predictions')
    mask = material_mask(frame,a)
    score_a = subset(a,np.flatnonzero(mask))
    scores = {spec:group_loss(score_a,p[mask]) for spec,p in inner_predictions.items()}
    if criterion=='balanced':
        # Protect both local relative accuracy and the explicitly requested raw-
        # scale prediction metric. Both terms are computed on inner OOF only.
        variance=max(float(np.var(np.exp(score_a['target']))),1e-8)
        for spec,p in inner_predictions.items():
            nrmse=float(np.sqrt(np.mean((np.exp(p[mask])-np.exp(score_a['target']))**2)/variance))
            scores[spec] += .25*nrmse
    selected = min(eligible or candidates,key=scores.get)
    return selected,scores,proof,inner_predictions


def run(args):
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError('Use a new run directory')
    out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    frame,curves,aux,manifest = load_prepared(args.prepared)
    all_frame = frame.copy()
    all_frame['split']='archive'
    tasks = make_tasks(all_frame,'archive',anchors=2)
    a = task_arrays(frame,curves,aux,tasks)
    query = frame.iloc[a['query_idx']]
    a['mids'] = query.mment_id.to_numpy()
    a['groups'] = query.split_group.to_numpy()
    candidates = candidate_specs(args.protocol)
    eligible=([name for name in candidates if name.startswith('residual_')]
              if args.protocol=='v3' else candidates)
    # The protocol and source code hashes are written before fitting/evaluation.
    protocol = dict(schema=1,protocol=args.protocol,criterion=args.criterion,seeds=args.seeds,outer_folds=args.outer_folds,
        inner_folds=args.inner_folds,candidates=candidates,eligible_AI_models=eligible,gate_epochs=args.gate_epochs,
        task='unchanged: two lowest observed temperature groups -> higher T',
        primary='non-reference raw-alpha out-of-fold R2 > .9; also report Pearson r',
        selection=('inner acquisition-group/measurement-equal log RMSE' if args.criterion=='group_log'
                   else 'inner group macro log RMSE + .25 * raw-alpha normalized RMSE'),
        no_query_curves=True,prior_archive_exposure=True,
        prepared_manifest_sha256=file_sha(Path(args.prepared)/'manifest.json'),
        code_sha256={name:file_sha(Path(__file__).parent/name) for name in ['law_model.py','nested.py','data.py','train.py']},
        overfit_checks=['full OOF and per-fold results','training-versus-outer gap',
                        'constant-anchor baseline','change R2','cluster bootstrap',
                        'y-change permutation control','waveform ablation'],
        prohibition='Do not change candidates/seeds based on outer-fold performance; report failed gates.')
    json_write(out/'protocol.json',protocol)
    json_write(out/'tasks.json',tasks)
    predictions,fold_stats = [],[]
    start = time.time()
    for seed in args.seeds:
        outer = GroupKFold(n_splits=args.outer_folds,shuffle=True,random_state=seed)
        for fold,(itr,ite) in enumerate(outer.split(a['target'],groups=a['groups'])):
            train,test = subset(a,itr),subset(a,ite)
            tr_groups,te_groups = set(train['groups']),set(test['groups'])
            assert tr_groups.isdisjoint(te_groups)
            selected,scores,proof,inner = fit_inner(train,frame,curves,candidates,
                                                   seed,args.inner_folds,args.gate_epochs,args.criterion,eligible)
            directory = out/f'seed{seed}_fold{fold}'
            directory.mkdir()
            json_write(directory/'selection.json',dict(selected=selected,inner_scores=scores,eligible=eligible,
                    outer_train_groups=sorted(tr_groups),outer_test_groups=sorted(te_groups),inner_folds=proof))
            train_cells = frame.split_group.isin(tr_groups).to_numpy()
            fold_result = dict(seed=seed,fold=fold,selected=selected,models={})
            results = query.iloc[ite].copy().reset_index(drop=True)
            results['seed'],results['outer_fold'],results['selected_model'] = seed,fold,selected
            results['anchor_logalpha'] = test['support_logalpha'][:,-1]
            results['target_logalpha'] = test['target']
            test_nonref = material_mask(frame,test)
            train_nonref = material_mask(frame,train)
            for spec in candidates:
                model = build_model(spec,seed,args.gate_epochs).fit(train,curves[train_cells])
                pred = model.predict(test)
                results[f'{spec}_logalpha']=pred
                if spec==selected:
                    results['selected_logalpha']=pred
                    joblib.dump(model,directory/'selected.joblib')
                    if hasattr(model,'gates'):
                        for j,name in enumerate(LAW_NAMES):
                            results[f'gate_{name}']=model.gates(test)[:,j]
                training_pred = model.predict(train)
                fold_result['models'][spec] = dict(
                    train=scalar_metrics(subset(train,np.flatnonzero(train_nonref)),training_pred[train_nonref]),
                    outer=scalar_metrics(subset(test,np.flatnonzero(test_nonref)),pred[test_nonref]))
            # Fixed negative control: selected training recipe with shuffled changes.
            shuffled = {k:v.copy() for k,v in train.items()}
            changes = shuffled['target']-shuffled['support_logalpha'][:,-1]
            np.random.default_rng(seed+fold+10000).shuffle(changes)
            shuffled['target']=shuffled['support_logalpha'][:,-1]+changes
            permuted = build_model(selected,seed,args.gate_epochs).fit(shuffled,curves[train_cells])
            results['permuted_change_logalpha']=permuted.predict(test)
            results.to_csv(directory/'outer_predictions.csv',index=False,encoding='utf-8-sig')
            json_write(directory/'metrics.json',fold_result)
            predictions.append(results)
            fold_stats.append(fold_result)
            selected_metric = fold_result['models'][selected]
            print(json.dumps(dict(seed=seed,fold=fold,selected=selected,
                    outer=selected_metric['outer'],train_R2=selected_metric['train']['R2'],
                    elapsed_seconds=round(time.time()-start)),ensure_ascii=True),flush=True)
    combined = pd.concat(predictions,ignore_index=True)
    combined.to_csv(out/'all_outer_predictions.csv',index=False,encoding='utf-8-sig')
    reports = {}
    for seed,g in combined.groupby('seed'):
        masks = dict(non_reference=~g.is_reference.to_numpy(dtype=bool),all=np.ones(len(g),dtype=bool),
            named_non_reference=(~g.is_reference.to_numpy(dtype=bool)&g.material_status.eq('可判定').to_numpy()))
        reports[str(seed)]={}
        for scope,mask in masks.items():
            gg=g.loc[mask]
            aa=dict(target=gg.target_logalpha.to_numpy(),mids=gg.mment_id.to_numpy(),
                    groups=gg.split_group.to_numpy(),support_logalpha=gg.anchor_logalpha.to_numpy()[:,None])
            reports[str(seed)][scope]={name:scalar_metrics(aa,gg[f'{name}_logalpha'].to_numpy())
                        for name in ['selected',*candidates,'permuted_change']}
    # Average predictions per target across repetitions, not duplicated observations.
    mean_columns=['target_logalpha','anchor_logalpha','selected_logalpha','constant_anchor_logalpha']
    averaged=combined.groupby(['cell','mment_id','split_group','is_reference'])[mean_columns].mean().reset_index()
    g=averaged[~averaged.is_reference].reset_index(drop=True)
    aa=dict(target=g.target_logalpha.to_numpy(),mids=g.mment_id.to_numpy(),groups=g.split_group.to_numpy(),
            support_logalpha=g.anchor_logalpha.to_numpy()[:,None])
    # Bootstrap groups, preserving the within-group dependence and actual task.
    rng=np.random.default_rng(9127)
    unique=g.split_group.unique()
    boot=[]
    for _ in range(1000):
        sampled=rng.choice(unique,len(unique),replace=True)
        ix=np.concatenate([np.flatnonzero(g.split_group.to_numpy()==group) for group in sampled])
        rr=scalar_metrics(subset(aa,ix),g.selected_logalpha.to_numpy()[ix])['R2']
        if rr is not None: boot.append(rr)
    summary=dict(per_seed=reports,repeat_mean_non_reference=scalar_metrics(aa,g.selected_logalpha.to_numpy()),
                 R2_group_bootstrap95=np.quantile(boot,[.025,.975]).tolist(),
                 n_independent_group_proxies=len(unique),folds=fold_stats,
                 protocol_sha256=file_sha(out/'protocol.json'),
                 caveat='Nested robustness study after previous archive exposure; no fresh prospective test.')
    per_seed_R2=[reports[str(seed)]['non_reference']['selected']['R2'] for seed in args.seeds]
    summary['every_repeat_R2_above_09']=all(r is not None and r>.9 for r in per_seed_R2)
    summary['elapsed_seconds']=time.time()-start
    json_write(out/'summary.json',summary)
    print(json.dumps({k:v for k,v in summary.items() if k not in ['per_seed','folds']},ensure_ascii=True),flush=True)
    # Deployment recipe selected by inner-CV on the complete archive, not by outer scores.
    selected,scores,proof,_=fit_inner(a,frame,curves,candidates,17,args.inner_folds,args.gate_epochs,args.criterion,eligible)
    deployed=build_model(selected,17,args.gate_epochs).fit(a,curves)
    joblib.dump(deployed,out/'deployment.joblib')
    json_write(out/'deployment.json',dict(selected=selected,inner_scores=scores,eligible=eligible,
        prepared_manifest_sha256=protocol['prepared_manifest_sha256'],
        note='Refit on archive after nested assessment; predictions on archive are NOT independent tests.'))
    return summary


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prepared',type=Path,default=DEFAULT_CACHE)
    p.add_argument('--out',type=Path,default=ROOT/'reports/response_learning/nested_v1')
    p.add_argument('--seeds',type=int,nargs='+',default=[17,31,53])
    p.add_argument('--outer-folds',type=int,default=5)
    p.add_argument('--inner-folds',type=int,default=3)
    p.add_argument('--gate-epochs',type=int,default=220)
    p.add_argument('--protocol',choices=['v1','v2','v3','v4'],default='v1')
    p.add_argument('--criterion',choices=['group_log','balanced'],default='group_log')
    run(p.parse_args())
