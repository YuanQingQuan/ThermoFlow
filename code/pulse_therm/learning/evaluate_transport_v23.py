"""Benchmark V23's frozen candidates at the same input and measurement budgets as V21."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from .evaluate_curve_study import bootstrap, local_reference, pad, pair_report, score
from .fit_curve_study import put_json, sha
from .fit_transport_v23 import packed_predict
from .phys_ai_v20 import adaptive_single_point_rescue
from .transport_v23 import choose_variance_probes
from .transport_v23_data import FROZEN, OUT, V21, frozen_hashes
from .curve_training import public_tasks


def thermal(tasks):
    return dict(tasks, sup_elec=np.zeros_like(tasks["sup_elec"]), q_elec=np.zeros_like(tasks["q_elec"]))


def y_ref(curves):
    return np.broadcast_to(curves.measured[:, 1, None], curves.valid.shape)


def curve_equal_score(target, anchor, prediction, mask):
    """Each selected curve contributes unit total weight before normalization."""
    counts = mask.sum(axis=1, keepdims=True)
    weight = np.broadcast_to(1 / np.maximum(counts, 1), mask.shape)[mask]
    weight /= weight.sum()
    true = target[mask]
    fitted = prediction[mask]
    delta = true - anchor[mask]
    spread = np.sum(weight * (delta - np.sum(weight * delta)) ** 2)
    raw_true, raw_fit = np.exp(true), np.exp(fitted)
    a = raw_true - np.sum(weight * raw_true)
    b = raw_fit - np.sum(weight * raw_fit)
    den = np.sqrt(np.sum(weight * a * a) * np.sum(weight * b * b))
    ape = 100 * np.abs(np.expm1(fitted - true))
    indices = np.argsort(ape)
    median = ape[indices[np.searchsorted(np.cumsum(weight[indices]), 0.5)]]
    return dict(R2_delta=float(1 - np.sum(weight * (fitted - true) ** 2) / spread) if spread else None,
                R=float(np.sum(weight * a * b) / den) if den else None, MedAPE_pct=float(median))


def group_metrics(c, variants, masks):
    ref = variants["V21"]
    candidate = variants["V23"]
    groups = np.broadcast_to(c.group[:, None], c.valid.shape)
    anchor = y_ref(c)
    output = {}
    for label, m in masks.items():
        if not m.any():
            continue
        target, y1 = c.target[m], anchor[m]
        output[label] = {
            "curves": int(m.any(axis=1).sum()), "groups": len(set(groups[m])),
            "models": {name: score(target, y1, yhat[m]) for name, yhat in variants.items()},
            "V23_minus_V21": bootstrap(groups[m], target, y1, candidate[m], ref[m]),
            "curve_equal": {name: curve_equal_score(c.target, anchor, variants[name], m)
                            for name in ("V21", "V23")},
        }
    return output


CONTRASTS = {
    "cold_value_same_basis_old": ("V23_rel_old", "V23_rel_old_without_cold_value"),
    "absolute_vs_relative_old": ("V23_abs_old", "V23_rel_old"),
    "absolute_vs_relative_expanded": ("V23_abs_expanded", "V23_rel_expanded"),
    "expanded_vs_old_v22": ("V22_expanded", "V22_old"),
    "expanded_vs_old_v23_absolute": ("V23_abs_expanded", "V23_abs_old"),
    "expanded_vs_old_v23_relative": ("V23_rel_expanded", "V23_rel_old"),
    "chemistry_mask_expanded_absolute": ("V23_abs_expanded_mask", "V23_abs_expanded"),
    "rank2_covariance_expanded_absolute": ("V23_abs_expanded_cov", "V23_abs_expanded"),
}


def factor_contrasts(curves, variants):
    valid = curves.valid
    groups = np.broadcast_to(curves.group[:, None], valid.shape)[valid]
    true, anchor = curves.target[valid], y_ref(curves)[valid]
    return {name: bootstrap(groups, true, anchor, variants[model][valid], variants[ref][valid])
            for name, (model, ref) in CONTRASTS.items() if model in variants and ref in variants}


def two_points(tasks, c, v21, selected, trials, known_formula):
    own, sd = packed_predict(selected, c)
    cold = tasks["sup_elec"][c.rows[:, 0]].astype(float)
    no_electric = thermal(tasks)
    ex = v21.explain(no_electric)
    variants = {
        "V21": pad(c, ex["logalpha"]),
        "V21_no_gate": pad(c, ex["p_clean"]),
        "V21_PureSlope": pad(c, ex["net_logalpha"]),
        "V21_N_Cat": pad(c, 0.5 * (ex["net10_logalpha"] + ex["catboost_logalpha"])),
        "V23": own,
    }
    for name, model in trials.items():
        if name != "V23_cold_protocol":
            variants[name], _ = packed_predict(model, c)
    is_alpha = c.x[:, 3, None] > 0.5
    masks = {
        "all": c.valid, "tail": c.tail,
        "upturn": c.valid & (c.shape[:, None] == "nonmonotonic_upturn"),
        "rising": c.valid & (c.shape[:, None] == "rising_metallic"),
        "cryogenic_anchor": c.valid & (c.support[:, 1, None] < 60.0),
        "GaGe": c.valid & (c.family[:, None] == "Clathrate_GaGe"),
        "MoSi2": c.valid & (c.family[:, None] == "MoSi2_Composite"),
        "anonymous": c.valid & ((c.x[:, 4, None] <= 0.5) | (c.family[:, None] == "Other_Anonymous")),
        "direct_alpha": c.valid & is_alpha & ~c.synthetic[:, None],
        "conductivity": c.valid & ~is_alpha,
        "new_formula": c.valid & ((c.formula != "") & ~np.isin(c.formula, list(known_formula)))[:, None],
    }
    interval = {}
    err = np.abs(own - c.target) / sd
    for label in ("all", "upturn", "direct_alpha", "cryogenic_anchor"):
        m = masks[label]
        if m.any():
            interval[label] = dict(point=float(np.mean(err[m] <= selected.interval[0])),
                                   whole_curve=float(np.mean(np.max(np.where(m, err, 0), axis=1)[m.any(axis=1)]
                                                             <= selected.interval[1])),
                                   median_point_log_width=float(np.median(2 * selected.interval[0] * sd[m])))
    both = cold[:, 0, None] > 0.5
    cold_results = {
        "curves_with_stored_cold_electrical": int(both.sum()),
        "queries_with_stored_cold_electrical": int((c.valid & both).sum()),
    }
    if (c.valid & both).any():
        m = c.valid & both
        y, a = c.target[m], y_ref(c)[m]
        scores = {
            "V21_thermal": variants["V21"], "V21_with_cold": pad(c, v21.predict(tasks)),
            "V23_thermal_frozen": variants["V23"],
            "V23_cold_weights_masked": packed_predict(trials["V23_cold_protocol"], c)[0],
            "V23_cold_weights_with_cold": packed_predict(trials["V23_cold_protocol"], c, electric=cold)[0],
        }
        cold_results["matched"] = {name: score(y, a, pred[m]) for name, pred in scores.items()}
    return dict(thermal=group_metrics(c, variants, masks), coverage=interval, cold=cold_results,
                factor_contrasts=factor_contrasts(c, variants),
                same_formula=pair_report(c, {name: variants[name] for name in ("V21", "V23")}))


def classify_rebounds(curves):
    shape = curves.shape.copy()
    for i, n in enumerate(curves.valid.sum(axis=1)):
        if shape[i] not in ("", "oot", "unknown"):
            continue
        y = np.r_[curves.measured[i], curves.target[i, :n]]
        j = int(np.argmin(y))
        if 0 < j < len(y) - 1 and y[0] - y[j] >= 0.02 and y[-1] - y[j] >= 0.05:
            shape[i] = "nonmonotonic_upturn"
    return shape


def three_points(tasks, full, v21, model):
    take = np.flatnonzero(full.valid.sum(axis=1) >= 2)
    if not len(take):
        return {}
    c = full.take(take)
    n = c.valid.sum(axis=1)
    rows = np.arange(c.valid.shape[1])[None, :]
    fixed = np.rint(0.8 * (n - 1)).astype(int)
    last = n - 1
    center = 0.5 * (c.support[:, 1] + c.t[np.arange(len(n)), last])
    middle = np.argmin(np.where(c.valid, abs(c.t - center[:, None]), np.inf), axis=1)
    variance = choose_variance_probes(model, c.x, c.support, c.measured, c.noise, c.t, c.valid, c.tail)
    options = {"variance": variance, "fixed_80": fixed, "midpoint": middle, "highest": last}
    common = c.valid.copy()
    for index in options.values():
        common &= rows != index[:, None]

    legacy = thermal(tasks)
    legacy["mids"] = legacy["mids"].astype(str)
    original = adaptive_single_point_rescue(v21, legacy, trigger_curve_mask=np.ones(len(legacy["mids"]), dtype=bool),
                                           probe_frac=0.80)
    if original["n_rescued_curves"] != len(c.x):
        raise AssertionError("different V21/V23 probe budget")
    baseline = pad(c, original["pred_b0"])
    incumbent = pad(c, original["pred_b1"])
    own, _ = packed_predict(model, c)
    ref = y_ref(c)

    def app(pred, mask):
        return score(c.target[mask], ref[mask], pred[mask])

    result = {}
    for name, option in options.items():
        got, _ = packed_predict(model, c, option)
        pending = c.valid & (rows != option[:, None])
        above = c.valid & (rows > option[:, None])
        result[name] = dict(probes=len(option), terminal=int(np.sum(option == last)),
                            common_queries=app(got, common), unmeasured=app(got, pending),
                            above=app(got, above), own_two_on_unmeasured=app(own, pending))
        if name == "fixed_80":
            group = np.broadcast_to(c.group[:, None], c.valid.shape)
            result[name].update(
                V21_two=app(baseline, pending), V21_three=app(incumbent, pending), V21_above=app(incumbent, above),
                V23_minus_V21=bootstrap(group[pending], c.target[pending], ref[pending], got[pending], incumbent[pending]),
            )
    rng = np.random.default_rng(17)
    random_trials = []
    for _ in range(30):
        option = (rng.random(len(n)) * n).astype(int)
        got, _ = packed_predict(model, c, option)
        pending = c.valid & (rows != option[:, None])
        random_trials.append(app(got, pending)["R2_delta"])
    result["random_30"] = dict(mean_R2_delta=float(np.mean(random_trials)), fixed_seeds=30)
    return result


def audit_gate(cohorts, replays):
    main = ("unseen", "external", "local")
    overall = {label: cohorts[label]["thermal"]["all"]["V23_minus_V21"] for label in main}
    weak = {label: cohorts[cohort]["thermal"][key]["V23_minus_V21"]
            for label, cohort, key in (("tail", "unseen", "tail"), ("rebound", "unseen", "upturn"),
                                        ("local_alpha", "local", "direct_alpha"))}
    three = {label: replays[label]["fixed_80"]["V23_minus_V21"] for label in main}
    overall_pass = all(v["R2_delta_difference"] >= -0.01 for v in overall.values())
    weak_pass = (sum(v["R2_delta_difference"] > 0 for v in weak.values()) >= 2
                 and any(v["R2_delta_95"][0] > 0 for v in weak.values()))
    equal_probe = all(v["R2_delta_difference"] >= -0.01 for v in three.values())
    return dict(passed_retrospective=bool(overall_pass and weak_pass and equal_probe),
                overall=overall, weak=weak, equal_probe=three, overall_pass=overall_pass,
                weak_pass=weak_pass, equal_probe_pass=equal_probe, default="V21",
                release_requires_new_confirmation=True)


def run(out=OUT):
    hashes = frozen_hashes()
    bundle = joblib.load(out / "candidate.joblib")
    if bundle["metadata"]["frozen_sha256"] != hashes:
        raise ValueError("evaluation splits changed since training")
    model = bundle["model"]
    trials = joblib.load(out / "ablation_models.joblib")
    control_path = out / "slope_control.joblib"
    if control_path.is_file():
        trials["V23_rel_old_without_cold_value"] = joblib.load(control_path)
    v21 = joblib.load(V21)["model"]
    t_old = pd.read_parquet(FROZEN["train"])
    ext_train = pd.read_parquet(out / "train_additions.parquet")
    known_formula = set(pd.concat([t_old.formula_canon, ext_train.formula_canon]).dropna())
    ext = pd.read_parquet(FROZEN["external"])
    fresh = pd.read_parquet(FROZEN["fresh"])
    alpha_val = pd.read_parquet(FROZEN["val"]).loc[lambda f: f.channel.eq("alpha") & ~f.synthetic]
    frames = {
        "unseen": public_tasks(pd.read_parquet(FROZEN["oot_strict"]), min_query=323.15, min_anchor=250.0),
        "external": public_tasks(ext), "local": local_reference(),
        "fresh": public_tasks(fresh, min_query=323.15, min_anchor=250.0),
        "public_alpha_calibration": public_tasks(alpha_val.reset_index(drop=True)),
        "anomaly_reserve": public_tasks(pd.read_parquet(FROZEN["anomaly_holdout"])),
    }
    cohorts, probes = {}, {}
    for label, (tasks, c) in frames.items():
        c.shape = classify_rebounds(c)
        cohorts[label] = two_points(tasks, c, v21, model, trials, known_formula)
        print(label, {k: v["R2_delta"] for k, v in cohorts[label]["thermal"]["all"]["models"].items()
                      if k in ("V21", "V23", "V21_no_gate")}, flush=True)
        if label in ("unseen", "external", "local", "fresh"):
            probes[label] = three_points(tasks, c, v21, model)
    gate = audit_gate(cohorts, probes)
    hashes_after = frozen_hashes()
    assert hashes == hashes_after
    put_json(out / "evaluation.json", dict(metadata=bundle["metadata"], acceptance=gate, cohorts=cohorts,
             replays=probes, candidate_sha256=sha(out / "candidate.joblib"), reference_sha256=sha(V21),
             frozen_sha256=hashes_after,
             known_snapshot_note="The historical evaluation sets informed earlier failure hypotheses."))
    print(json.dumps(gate, ensure_ascii=True), flush=True)


def add_contrasts(out):
    path = out / "evaluation.json"
    result = json.loads(path.read_text(encoding="utf8"))
    if result["frozen_sha256"] != frozen_hashes() or result["candidate_sha256"] != sha(out / "candidate.joblib"):
        raise ValueError("comparison sources differ from the frozen evaluation")
    trials = joblib.load(out / "ablation_models.joblib")
    trials["V23_rel_old_without_cold_value"] = joblib.load(out / "slope_control.joblib")
    keys = set(model for models in CONTRASTS.values() for model in models if model in trials)
    cohorts = {
        "unseen": public_tasks(pd.read_parquet(FROZEN["oot_strict"]), min_query=323.15, min_anchor=250.0)[1],
        "external": public_tasks(pd.read_parquet(FROZEN["external"]))[1],
        "local": local_reference()[1],
        "fresh": public_tasks(pd.read_parquet(FROZEN["fresh"]), min_query=323.15, min_anchor=250.0)[1],
    }
    for name, curves in cohorts.items():
        preds = {key: packed_predict(trials[key], curves)[0] for key in keys}
        result["cohorts"][name]["factor_contrasts"] = factor_contrasts(curves, preds)
    put_json(path, result)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--contrasts-only", action="store_true")
    torch.set_num_threads(5)
    args = ap.parse_args()
    (add_contrasts if args.contrasts_only else run)(args.out)

