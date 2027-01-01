"""Train and freeze V23 ablations on DOI-disjoint development data."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from .curve_model import CurveBasis, curve_coefficients
from .curve_training import calibrate, development_split, evaluate, fit_neural, public_tasks, validation_score
from .evaluate_curve_study import bootstrap, score
from .fit_curve_study import put_joblib, put_json, sha
from .public_multi_corpus import norm_doi
from .transport_v23 import TemperatureBasis, TransportV23, context
from .transport_v23_data import FROZEN, OUT, build, frozen_hashes


def packed_predict(model, curves, indices=None, electric=None):
    if not isinstance(model, TransportV23):
        return evaluate(model, curves, indices)
    probes = {}
    if indices is not None:
        row = np.arange(len(curves.x))
        probes = dict(extra_t=curves.t[row, indices, None], extra_log=curves.target[row, indices, None],
                      extra_sd=curves.noise.mean(axis=1, keepdims=True))
    return model.log_predict(curves.x, curves.support, curves.measured, curves.noise, curves.t,
                             electric=electric, **probes)


def calibrated(model, data):
    if not isinstance(model, TransportV23):
        return calibrate(model, data)
    y, sd = packed_predict(model, data)
    resid = np.abs(y - data.target) / sd
    valid = data.valid & ~data.synthetic[:, None]
    point = np.sort(resid[valid])
    worst = np.max(np.where(data.valid, resid, 0), axis=1)
    doi = np.sort(pd.Series(worst[~data.synthetic]).groupby(data.group[~data.synthetic]).max().to_numpy())
    def q90(z):
        return float(z[min(len(z), int(np.ceil(0.9 * (len(z) + 1)))) - 1])
    model.interval = q90(point), q90(doi)
    return dict(point=model.interval[0], simultaneous=model.interval[1], points=len(point), doi_groups=len(doi))


def fit(model_basis, train, dev, seeds, epochs, device, *, mask_chem=True, rank=0,
        train_elec=None, use_cold_value=True):
    torch.manual_seed(seeds)
    rng = np.random.default_rng(seeds)
    k = model_basis.rank
    inputs = context(train.x, train.support, train.measured, train.noise, train_elec, use_cold_value)
    center = inputs.mean(axis=0)
    scale = np.maximum(inputs.std(axis=0), 0.01)
    dev_x = context(dev.x, dev.support, dev.measured, dev.noise,
                    np.zeros((len(dev.x), 6)) if train_elec is not None else None, use_cold_value)

    def tensor(a):
        return torch.tensor(a, device=device, dtype=torch.float32)

    network = nn.Sequential(nn.Linear(inputs.shape[-1], 64), nn.GELU(), nn.Linear(64, 64), nn.GELU(),
                            nn.Linear(64, (2 + rank) * k)).to(device)
    opt = torch.optim.AdamW(network.parameters(), lr=0.002, weight_decay=0.005)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.00025)
    def matrix(curves):
        return tensor(model_basis(curves.t, curves.support[:, 1, None]))
    x, bx, y, valid = (tensor(np.clip((inputs-center)/scale, -10, 10)), matrix(train),
                       tensor(train.delta), tensor(train.valid))
    xd, bd = tensor(np.clip((dev_x-center)/scale, -10, 10)), matrix(dev)
    weight = tensor(np.where(train.x[:, 3] == 1, 6.0, 1.0))
    base_var = tensor(train.noise.mean(axis=1)**2)
    chem_zero = tensor(np.clip(-center[4:27] / scale[4:27], -10, 10))
    elec_zero = tensor(np.clip(-center[-6:] / scale[-6:], -10, 10))
    best = float("inf")
    weights = None
    history = []

    def stats(raw, basis, var):
        avg = (basis * raw[:, None, :k]).sum(dim=-1)
        spread = 0.008 + 0.18 * F.softplus(raw[:, k:2*k].clamp(-8, 5))
        variance = (basis.square() * spread[:, None].square()).sum(dim=-1)
        if rank:
            low = 0.15 * torch.tanh(raw[:, 2*k:].reshape(-1, k, rank))
            variance = variance + (basis @ low).square().sum(dim=-1)
        return avg, (variance + var[:, None]).clamp_min(0.000025).sqrt()

    for epoch in range(1, epochs+1):
        network.train()
        permutation = rng.permutation(len(x))
        for start in range(0, len(x), 256):
            i = permutation[start:start + 256]
            a = x[i].clone()
            if mask_chem:
                a[rng.random(len(i)) < 0.20, 4:27] = chem_zero
            if train_elec is not None:
                a[rng.random(len(i)) < 0.50, -6:] = elec_zero
            avg, sd = stats(network(a), bx[i], base_var[i])
            error = avg - y[i]
            point = F.smooth_l1_loss(avg, y[i], reduction="none", beta=0.18)
            scaled = F.smooth_l1_loss(error / sd, torch.zeros_like(error), beta=1.5, reduction="none")
            losses = ((point + 0.035 * (scaled + sd.log())) * valid[i]).sum(dim=1) / valid[i].sum(dim=1)
            objective = (losses * weight[i]).sum() / weight[i].sum()
            opt.zero_grad(set_to_none=True)
            objective.backward()
            nn.utils.clip_grad_norm_(network.parameters(), 1.0)
            opt.step()
        schedule.step()
        network.eval()
        with torch.inference_mode():
            avg = (bd * network(xd)[:, None, :k]).sum(dim=-1).cpu().numpy()
        yhat = avg + dev.measured[:, 1, None]
        val = float(validation_score(dev, yhat))
        history.append(val)
        if val < best:
            best, best_epoch = val, epoch
            weights = {name: arr.detach().cpu().numpy().copy() for name, arr in network.state_dict().items()}
    if weights is None:
        raise RuntimeError("V23 development objective never reached a finite value")
    return TransportV23(model_basis, center, scale, weights, rank, train_elec is not None,
                        use_cold_value=use_cold_value), dict(
        best_epoch=best_epoch, dev_objective=best, history=history, train_curves=len(train.x),
        dev_curves=len(dev.x), measured_alpha=int((train.x[:, 3] == 1).sum()),
    )


def compare(data, cand, ref, mask):
    group = np.broadcast_to(data.group[:, None], mask.shape)
    anchor = np.broadcast_to(data.measured[:, 1, None], mask.shape)
    return bootstrap(group[mask], data.target[mask], anchor[mask], cand[mask], ref[mask])


def tree_ablation(model, train, dev, seed):
    from catboost import CatBoostRegressor
    x = context(train.x, train.support, train.measured, train.noise)
    x = np.clip((x - model.center) / model.scale, -10, 10)
    phi = model.basis(train.t, train.support[:, 1, None])
    coefficients = curve_coefficients(phi, train.delta, train.valid, 0.025)
    tree = CatBoostRegressor(loss_function="MultiRMSE", iterations=300, depth=6, learning_rate=0.08,
                             random_seed=seed, thread_count=5, allow_writing_files=False, verbose=False)
    tree.fit(x, coefficients, sample_weight=np.where(train.x[:, 3] == 1, 6.0, 1.0))
    base, _ = packed_predict(model, dev)
    baseline = validation_score(dev, base)
    choices = {}
    for weight in (0.2, 0.35, 0.50):
        trial = replace(model, tree=tree, tree_weight=weight)
        mean, _ = packed_predict(trial, dev)
        choices[weight] = float(validation_score(dev, mean))
    best = min(choices, key=choices.get)
    trial = replace(model, tree=tree, tree_weight=best)
    mean, _ = packed_predict(trial, dev)
    change = compare(dev, mean, base, dev.valid)
    alpha_mask = dev.valid & (dev.x[:, 3, None] == 1)
    warm_tail = dev.tail
    def delta(mask):
        anchor = np.broadcast_to(dev.measured[:, 1, None], mask.shape)[mask]
        y = dev.target[mask]
        return score(y, anchor, mean[mask])["R2_delta"] - score(y, anchor, base[mask])["R2_delta"]
    alpha_delta = delta(alpha_mask)
    tail_delta = delta(warm_tail)
    keep = bool(change["R2_delta_difference"] >= 0.008 and change["R2_delta_95"][0] > 0
                and alpha_delta >= -0.01 and tail_delta >= -0.01 and choices[best] < baseline)
    return trial, dict(chosen_weight=best, objective=choices[best], alpha_delta=alpha_delta,
                       tail_delta=tail_delta, paired=change, passes_dev_gate=keep)


def train(out=OUT, epochs=40, seed=17, device="cpu"):
    out.mkdir(parents=True, exist_ok=True)
    if not (out / "data_manifest.json").is_file():
        build(out)
    manifest = json.loads((out / "data_manifest.json").read_text("utf8"))
    if manifest["frozen_sha256"] != frozen_hashes():
        raise ValueError("input split changed after freeze")
    additions = out / "train_additions.parquet"
    if manifest["additional_sha256"] != sha(additions):
        raise ValueError("incremental training set does not match the admission ledger")
    source = pd.read_parquet(FROZEN["train"])
    old = source.loc[~source.synthetic].copy()
    old["doi"] = old.doi.map(norm_doi)
    ext = pd.read_parquet(additions)
    _, cap = public_tasks(old.reset_index(drop=True))
    _, dev = development_split(cap, seed)
    dev_dois = set(dev.group)
    full_frames = {
        "old": old.loc[~old.doi.isin(dev_dois)].reset_index(drop=True),
        "expanded": pd.concat([old, ext], ignore_index=True).loc[lambda d: ~d.doi.isin(dev_dois)].reset_index(drop=True),
    }
    frame_val = pd.read_parquet(FROZEN["val"])
    _, calibration = public_tasks(frame_val.loc[~frame_val.synthetic].reset_index(drop=True))
    datasets, tasks = {}, {}
    for name, frame in full_frames.items():
        tasks[name], datasets[name] = public_tasks(frame)
        if set(datasets[name].group) & (dev_dois | set(calibration.group)):
            raise ValueError("training, development, and calibration DOI overlap")

    models, results = {}, {}
    pure = {}
    def log(name, model, result):
        models[name] = model
        results[name] = result
        print(name, {k: v for k, v in result.items() if k != "history"}, flush=True)

    for set_name, fit_set in datasets.items():
        a = fit_set.support[:, 1]
        legacy_basis = CurveBasis.fit(fit_set.t, a, fit_set.delta, fit_set.valid, rank=6)
        control, info = fit_neural(legacy_basis, fit_set, dev, "direct", seed, epochs, device)
        log("V22_" + set_name, control, dict(dev_objective=float(min(info["history"])),
                                             best_epoch=info["best_epoch"], train_curves=len(fit_set.x), history=info["history"]))
        for absolute in (False, True):
            basis = TemperatureBasis.fit(fit_set.t, a, fit_set.valid, absolute)
            candidate, fit_info = fit(basis, fit_set, dev, seed, epochs, device, mask_chem=False)
            name = ("V23_abs_" if absolute else "V23_rel_") + set_name
            log(name, candidate, fit_info)
            pure[name] = set_name
        if set_name == "old":
            mdl, trace = fit(models["V23_rel_old"].basis, fit_set, dev, seed, epochs, device, mask_chem=True)
            log("V23_rel_mask_old", mdl, trace)
            pure["V23_rel_mask_old"] = "old"

    best = min(pure, key=lambda k: results[k]["dev_objective"])
    set_name = pure[best]
    fit_set = datasets[set_name]
    decoder = models[best].basis
    mask = best.endswith("mask_old")
    for alternate in ("mask", "cov"):
        if alternate == "mask" and mask:
            continue
        rank = 2 if alternate == "cov" else 0
        new_mask = alternate == "mask" or mask
        mdl, trace = fit(decoder, fit_set, dev, seed, epochs, device, mask_chem=new_mask, rank=rank)
        name = best + "_" + alternate
        log(name, mdl, trace)
        pure[name] = set_name
    best = min(pure, key=lambda k: results[k]["dev_objective"])
    fit_set = datasets[pure[best]]
    base = models[best]
    tree, tree_info = tree_ablation(base, fit_set, dev, seed)
    log("V23_same_basis_tree", tree, tree_info)
    if tree_info["passes_dev_gate"]:
        selected = "V23_same_basis_tree"
    else:
        selected = best

    cold = tasks[pure[best]]["sup_elec"][fit_set.rows[:, 0]].astype(float)
    cold[cold[:, 0] <= 0.5] = 0
    cold_model, cold_info = fit(base.basis, fit_set, dev, seed, epochs, device, mask_chem=(mask or best.endswith("_mask")),
                                rank=base.rank, train_elec=cold)
    cold_info["curves_with_reported_support_electrical"] = int((cold[:, 0] > 0.5).sum())
    log("V23_cold_protocol", cold_model, cold_info)

    final = models[selected]
    intervals = calibrated(final, calibration)
    calibrated(cold_model, calibration)
    meta = dict(selected=selected, single_neural_best=best, dataset=pure[best], seed=seed, epochs=epochs,
                developer_doi_groups=len(dev_dois), developer_curves=len(dev.x), calibration=intervals,
                dataset_sha256=manifest["additional_sha256"], frozen_sha256=manifest["frozen_sha256"], trials=results,
                tree_kept=tree_info["passes_dev_gate"])
    put_joblib(out / "candidate.joblib", dict(model=final, metadata=meta))
    put_joblib(out / "ablation_models.joblib", models)
    put_json(out / "training.json", meta)
    print("Frozen", selected, sha(out / "candidate.joblib"), flush=True)


def slope_control(out, epochs, seed, device):
    source = pd.read_parquet(FROZEN["train"])
    source = source.loc[~source.synthetic].reset_index(drop=True)
    source["doi"] = source.doi.map(norm_doi)
    _, curves = public_tasks(source)
    training, dev = development_split(curves, seed)
    basis = TemperatureBasis.fit(training.t, training.support[:, 1], training.valid, False)
    model, info = fit(basis, training, dev, seed, epochs, device, mask_chem=False, use_cold_value=False)
    put_joblib(out / "slope_control.joblib", model)
    put_json(out / "slope_control.json", info)
    print("V23 relative without cold value", {k: v for k, v in info.items() if k != "history"}, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--slope-control", action="store_true")
    args = ap.parse_args()
    if args.epochs < 1:
        ap.error("--epochs must be positive")
    torch.set_num_threads(5)
    runner = slope_control if args.slope_control else train
    runner(args.out, args.epochs, args.seed, args.device)

