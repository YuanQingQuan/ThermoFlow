"""Train, select on tuning groups, calibrate on separate groups, evaluate once.

python -m pulse_therm.learning.train --epochs 180 --ssl-epochs 40
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from .data import DEFAULT_CACHE, ROOT, load_prepared, make_tasks, task_arrays, file_sha
from .model import AnchoredResponseNet, CurveAutoencoder

KEYS = ['curves', 'aux', 'support_T', 'support_logalpha', 'query_T']


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def metrics(y, pred, mids, anchor):
    y, pred, anchor = map(lambda x:np.asarray(x, dtype=float), (y, pred, anchor))
    error = pred-y
    actual, prediction = np.exp(y), np.exp(pred)

    def r2(a, b):
        denom = np.sum((a-a.mean())**2)
        return float(1-np.sum((a-b)**2)/denom) if len(a)>1 and denom>1e-14 else None

    r = (float(np.corrcoef(actual, prediction)[0, 1])
         if len(y)>1 and np.std(actual)>1e-12 and np.std(prediction)>1e-12 else None)
    per = pd.DataFrame({'mid':mids, 'se':error**2,
                        're':np.abs(prediction-actual)/actual}).groupby('mid').mean()
    return dict(n=len(y), n_measurements=len(per), R2=r2(actual, prediction),
                Pearson_r=r, log_R2=r2(y, pred),
                MAPE_percent=float(np.mean(np.abs(prediction-actual)/actual)*100),
                macro_MAPE_percent=float(per.re.mean()*100),
                macro_log_RMSE=float(np.sqrt(per.se.mean())),
                change_R2=r2(y-anchor, pred-anchor),
                log_change_RMSE=float(np.sqrt(np.mean(error**2))))


def flat_features(a):
    """Baselines receive only support observations, never query observations."""
    t, y = a['support_T'], a['support_logalpha']
    qt = a['query_T']
    dt = (qt-t[:, -1])/100.
    slope = (y[:, -1]-y[:, 0])/np.maximum((t[:, -1]-t[:, 0])/100., .05)
    return np.column_stack([y, t/500., a['aux'].reshape(len(t), -1), qt/500., dt,
                            300./(qt+273.15)-300./(t[:, -1]+273.15), slope])


def tensor_inputs(a, device):
    return [torch.as_tensor(a[key], dtype=torch.float32, device=device) for key in KEYS]


@torch.no_grad()
def neural_predict(model, a, device):
    model.eval()
    return model(*tensor_inputs(a, device)).cpu().numpy()


def fit_neural(train, val, train_curves, seed, device, epochs, ssl_epochs,
               use_curves=True, pretrain=True):
    seed_all(seed)
    model = AnchoredResponseNet(curves=use_curves).to(device)
    ssl_history = []
    if pretrain and use_curves and ssl_epochs:
        auto = CurveAutoencoder(model.encoder, train_curves.shape[-1]).to(device)
        optimizer = torch.optim.AdamW(auto.parameters(), lr=1e-3, weight_decay=1e-4)
        loader = DataLoader(TensorDataset(torch.tensor(train_curves)), batch_size=64, shuffle=True)
        for epoch in range(ssl_epochs):
            auto.train()
            total = 0.
            for (x,) in loader:
                x = x.to(device)
                visible = (torch.rand_like(x[:, :1]) > .15).float()
                corrupted = x*visible + .015*torch.randn_like(x)
                loss = (auto(corrupted)-x).square().mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                total += loss.item()*len(x)
            ssl_history.append(total/len(train_curves))
    arrays = tensor_inputs(train, 'cpu')
    y = torch.tensor(train['target'], dtype=torch.float32)
    # Equal measurement weight, so series with more temperatures do not dominate.
    counts = pd.Series(train['mids']).value_counts()
    weight = torch.tensor([1./counts[mid] for mid in train['mids']], dtype=torch.float32)
    weight /= weight.mean()
    loader = DataLoader(TensorDataset(*arrays, y, weight), batch_size=64, shuffle=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=7e-4, weight_decay=2e-3)
    best_loss, best, best_epoch, stale = float('inf'), None, -1, 0
    history = []
    for epoch in range(epochs):
        model.train()
        train_loss = 0.
        for batch in loader:
            values = [x.to(device) for x in batch]
            pred = model(*values[:5])
            loss = ((pred-values[5]).square()*values[6]).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.)
            optimizer.step()
            train_loss += loss.item()*len(pred)
        vp = neural_predict(model, val, device)
        vm = metrics(val['target'], vp, val['mids'], val['support_logalpha'][:, -1])
        score = vm['macro_log_RMSE']
        history.append(dict(epoch=epoch, train_loss=train_loss/len(y), val_macro_log_RMSE=score))
        if score < best_loss-1e-5:
            best_loss, best_epoch, stale = score, epoch, 0
            best = copy.deepcopy({k:v.cpu() for k,v in model.state_dict().items()})
        else:
            stale += 1
        if stale >= 30:
            break
    model.load_state_dict(best)
    model.to(device)
    return model, dict(seed=seed, best_epoch=best_epoch, best_tune_loss=best_loss,
                       ssl_loss=ssl_history, history=history)


def conformal_group_radius(cal, prediction, groups, coverage=.9):
    scores = pd.DataFrame({'group':groups, 'r':np.abs(cal['target']-prediction)}).groupby('group').r.max()
    n = len(scores)
    rank = math.ceil((n+1)*coverage)
    radius = float(np.sort(scores.to_numpy())[rank-1]) if rank <= n else None
    return dict(coverage_target=coverage, calibration_groups=n, radius_log=radius,
                status='finite' if radius is not None else 'too_few_groups_for_finite_interval',
                assumption='exchangeable acquisition groups; historical archive may violate this')


def json_write(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def train_run(args):
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError('Choose a new empty output directory; test results must remain auditable')
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = torch.device('cuda' if torch.cuda.is_available() and args.device != 'cpu' else 'cpu')
    frame, curves, aux, manifest = load_prepared(args.prepared)
    tasksets = {part:make_tasks(frame, part, args.anchors) for part in ['train','val','test']}
    if any(not v for v in tasksets.values()):
        raise ValueError('No eligible tasks in at least one split; do not hunt seeds on test results')
    full = {part:task_arrays(frame, curves, aux, ts) for part,ts in tasksets.items()}
    for part, a in full.items():
        a['mids'] = frame.iloc[a['query_idx']].mment_id.to_numpy()
    # Split validation groups into model selection and untouched calibration groups.
    val_groups = sorted(frame.iloc[full['val']['query_idx']].split_group.unique())
    if len(val_groups) < 2:
        raise ValueError('Need at least two validation acquisition groups')
    rng = np.random.default_rng(manifest['seed']+200)
    rng.shuffle(val_groups)
    cal_groups = set(val_groups[:max(1,len(val_groups)//2)])
    val_is_cal = frame.iloc[full['val']['query_idx']].split_group.isin(cal_groups).to_numpy()

    def sub(a, mask):
        return {k:v[mask] for k,v in a.items()}

    tr, va, cal = full['train'], sub(full['val'], ~val_is_cal), sub(full['val'], val_is_cal)
    if not len(va['target']) or not len(cal['target']):
        raise ValueError('Empty tuning/calibration partition')
    train_cell = frame.split.eq('train').to_numpy()
    aux_mean, aux_std = aux[train_cell].mean(0), aux[train_cell].std(0).clip(.05)
    for a in [*full.values(), va, cal]:
        a['aux'] = (a['aux']-aux_mean)/aux_std
    # tr shares the already normalized training array in full; do not scale twice.
    for part, ts in tasksets.items():
        for task in ts:
            task['support'] = [int(x) for x in task['support']]
            task['query'] = int(task['query'])
    json_write(out/'tasks.json', tasksets)
    config = dict(schema=1, prepared_manifest_sha256=file_sha(Path(args.prepared)/'manifest.json'),
                  prepared=str(Path(args.prepared).resolve()), seeds=args.seeds,
                  split_seed=manifest['seed'], device=str(device), anchors=args.anchors,
                  curve_length=manifest['curve_length'],
                  epochs=args.epochs, ssl_epochs=args.ssl_epochs,
                  aux_mean=aux_mean.tolist(), aux_std=aux_std.tolist(),
                  task='lowest-temperature support -> strictly higher-temperature query',
                  tune_groups=sorted(set(val_groups)-cal_groups), calibration_groups=sorted(cal_groups),
                  feature_inputs='support waveforms, support alpha, support acquisition metadata, query temperature',
                  unknown_materials_included=True, no_query_curve_input=True,
                  versions={'torch':str(torch.__version__), 'numpy':np.__version__, 'pandas':pd.__version__})
    json_write(out/'config.json', config)
    print(json.dumps(dict(device=str(device), tasks={k:len(v) for k,v in tasksets.items()},
                          tune=len(va['target']), calibration=len(cal['target'])), ensure_ascii=True), flush=True)

    # Fit all candidates without touching test predictions or labels for selection.
    models, tune_predictions, histories = {}, {}, {}
    for variant, use_curves, pretrain in [('atrn',True,True), ('no_curves',False,False),
                                         ('no_ssl',True,False)]:
        ensemble = []
        history = []
        for seed in args.seeds:
            model, h = fit_neural(tr, va, curves[train_cell], seed, device,
                                   args.epochs, args.ssl_epochs, use_curves, pretrain)
            ensemble.append(model)
            history.append(h)
            print(f'{variant} seed={seed} best_epoch={h["best_epoch"]} tune_log_RMSE={h["best_tune_loss"]:.5f}', flush=True)
        models[variant] = ensemble
        histories[variant] = history
        tune_predictions[variant] = np.mean([neural_predict(m, va, device) for m in ensemble], axis=0)
        torch.save(dict(schema=1, variant=variant, use_curves=use_curves,
                        states=[{k:v.cpu() for k,v in m.state_dict().items()} for m in ensemble],
                        config=config), out/f'{variant}.pt')
    xtr, xva = flat_features(tr), flat_features(va)
    residual = tr['target']-tr['support_logalpha'][:, -1]
    for name, choices in [('ridge',[make_pipeline(StandardScaler(),Ridge(alpha=x)) for x in [1.,10.,100.]]),
                          ('extra_trees',[ExtraTreesRegressor(n_estimators=300,min_samples_leaf=x,
                                    max_features=.8, random_state=17,n_jobs=4) for x in [3,8]])]:
        best = None
        score = float('inf')
        for model in choices:
            model.fit(xtr, residual)
            pred = va['support_logalpha'][:, -1]+model.predict(xva)
            loss = metrics(va['target'],pred,va['mids'],va['support_logalpha'][:, -1])['macro_log_RMSE']
            if loss < score:
                score, best = loss, model
        models[name] = best
        tune_predictions[name] = va['support_logalpha'][:, -1]+best.predict(xva)
        joblib.dump(best, out/f'{name}.joblib')

    def analytic(a, name):
        y, t = a['support_logalpha'], a['support_T']
        dt = a['query_T']-t[:, -1]
        if name == 'constant_anchor':
            return y[:, -1].copy()
        return y[:, -1]+dt*(y[:, -1]-y[:, 0])/np.maximum(t[:, -1]-t[:, 0],5.)

    for name in ['constant_anchor','log_linear']:
        tune_predictions[name] = analytic(va, name)
    tune_metrics = {name:metrics(va['target'],p,va['mids'],va['support_logalpha'][:, -1])
                    for name,p in tune_predictions.items()}
    selected = min(tune_metrics, key=lambda k:tune_metrics[k]['macro_log_RMSE'])
    # Selection is frozen here, before any test prediction/metric.
    json_write(out/'selection.json', dict(selected=selected, criterion='tune macro log RMSE', metrics=tune_metrics))

    def predict(name, a):
        if name in ['constant_anchor','log_linear']:
            return analytic(a, name)
        if isinstance(models[name],list):
            return np.mean([neural_predict(m,a,device) for m in models[name]], axis=0)
        return a['support_logalpha'][:, -1]+models[name].predict(flat_features(a))

    calibrated = {name:conformal_group_radius(cal, predict(name,cal),
                    frame.iloc[cal['query_idx']].split_group.to_numpy()) for name in tune_metrics}
    json_write(out/'calibration.json', calibrated)
    test = full['test']
    test_frame = frame.iloc[test['query_idx']].reset_index(drop=True)
    predictions = test_frame.copy()
    predictions['support_cells'] = [';'.join(map(str,t['support'])) for t in tasksets['test']]
    predictions['anchor_alpha'] = np.exp(test['support_logalpha'][:, -1])
    test_metrics, by_family = {}, {}
    for name in tune_metrics:
        p = predict(name,test)
        predictions[f'{name}_alpha'] = np.exp(p)
        radius = calibrated[name]['radius_log']
        if radius is not None:
            predictions[f'{name}_lower90'] = np.exp(p-radius)
            predictions[f'{name}_upper90'] = np.exp(p+radius)
        slices = {'all':np.ones(len(test_frame),dtype=bool),
                  'non_reference':~test_frame.is_reference.to_numpy(dtype=bool),
                  'named_non_reference':(~test_frame.is_reference.to_numpy(dtype=bool)
                         & test_frame.material_status.eq('可判定').to_numpy())}
        test_metrics[name] = {}
        for label, mask in slices.items():
            if mask.any():
                test_metrics[name][label] = metrics(test['target'][mask],p[mask],
                            test['mids'][mask],test['support_logalpha'][mask,-1])
        by_family[name] = {}
        for family, indices in test_frame.groupby('system').groups.items():
            ix = np.asarray(indices)
            by_family[name][family] = metrics(test['target'][ix],p[ix],test['mids'][ix],
                                              test['support_logalpha'][ix,-1])
    predictions.to_csv(out/'test_predictions.csv', index=False, encoding='utf-8-sig')
    json_write(out/'training_history.json', histories)
    result = dict(selected_on_tune=selected, test=test_metrics, by_family=by_family,
                  calibration=calibrated, target_R2=.9,
                  target_met_non_reference=bool(test_metrics[selected].get('non_reference',{}).get('R2',-999) is not None
                       and test_metrics[selected].get('non_reference',{}).get('R2',-999)>.9),
                  caveats=['Instrument-derived labels, not independent absolute truth.',
                    'Split binds folders and explicit identities; unknown repeat identities may remain.',
                    'Global R2 can be high from measured anchors; inspect change_R2 and ablations.',
                    'No new composition, interface mechanism or synthesis has been experimentally established.'])
    # Cluster bootstrap for selected model; resample entire acquisition groups.
    selected_pred = np.log(predictions[f'{selected}_alpha'].to_numpy())
    groups = test_frame.split_group.to_numpy()
    unique = np.unique(groups)
    bootstrap_rng = np.random.default_rng(1701)
    scores = []
    nonref = ~test_frame.is_reference.to_numpy(dtype=bool)
    for _ in range(1000):
        sampled = bootstrap_rng.choice(unique, size=len(unique), replace=True)
        ix = np.concatenate([np.flatnonzero((groups==g)&nonref) for g in sampled])
        if len(ix) > 1:
            v = metrics(test['target'][ix],selected_pred[ix],test['mids'][ix],
                        test['support_logalpha'][ix,-1])['R2']
            if v is not None:
                scores.append(v)
    result['selected_non_reference_R2_cluster_bootstrap95'] = (
        np.quantile(scores,[.025,.975]).tolist() if scores else None)
    json_write(out/'metrics.json', result)
    lines = ['# 本地 LFA 温度响应模型：实际运行结果', '',
             f'验证集选中的方法：`{selected}`。主任务：两个最低温度平台 → 更高温度。', '',
             '所有方法使用相同数据划分。主表口径为非参比测量；材料实体身份尚未全部恢复。', '']
    for name, values in test_metrics.items():
        v = values.get('non_reference',values['all'])
        lines.append(f'- {name}: R²={v["R2"]}, Pearson r={v["Pearson_r"]}, '
                     f'MAPE={v["MAPE_percent"]:.2f}%, 变化量R²={v["change_R2"]}; '
                     f'{v["n_measurements"]}条测量序列/{v["n"]}个预测目标。')
    lines += ['', '高总R²不等于学会了温度变化规律；必须比较常数锚点、变化量R²、无曲线消融。',
              '本次没有新增实体实验，也没有验证材料微观机制或顶刊创新结论。',
              '区间使用独立校准组；组数不足时不输出有限90%区间，历史组也未必满足交换性。']
    (out/'RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(dict(selected=selected,test=test_metrics[selected],
                          target_met=result['target_met_non_reference']),ensure_ascii=True),flush=True)
    return result


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prepared',type=Path,default=DEFAULT_CACHE)
    p.add_argument('--out',type=Path,default=ROOT/'reports/response_learning/run_seed17')
    p.add_argument('--epochs',type=int,default=180)
    p.add_argument('--ssl-epochs',type=int,default=40)
    p.add_argument('--seeds',type=int,nargs='+',default=[17,31,53])
    p.add_argument('--anchors',type=int,choices=[2],default=2)
    p.add_argument('--device',choices=['auto','cpu'],default='auto')
    return p


if __name__ == '__main__':
    args = parser().parse_args()
    if args.epochs < 1 or args.ssl_epochs < 0:
        raise ValueError('epochs must be positive; ssl-epochs nonnegative')
    train_run(args)
