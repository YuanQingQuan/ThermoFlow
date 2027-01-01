"""Evaluate frozen V21 and anchored V22 candidates on identical thermal measurements."""

import argparse
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd

from .curve_model import probe_scores
from .curve_training import Curves, evaluate, pack_tasks, public_tasks, sample_pairs
from .fit_curve_study import DEFAULT_OUT, PUBLIC, ROOT, put_json, sha
from .phys_ai_v10 import local_lfa_to_v10_tasks
from .phys_ai_v20 import adaptive_single_point_rescue

REPORT = ROOT / "data/local"
CLATHRATES = "Clathrate_GaGe"
UPTURN = "nonmonotonic_upturn"


def score(y, y1, pred):
    if not len(y):
        return None
    err = np.asarray(pred, dtype=float) - y
    d = y - y1
    var = np.sum((d - d.mean()) ** 2)
    raw, fit = np.exp(y), np.exp(pred)
    pearson = np.corrcoef(raw, fit)[0, 1] if len(y) > 1 and np.std(raw) > 0 and np.std(fit) > 0 else None
    return dict(n=int(len(y)), R=float(pearson) if pearson is not None else None,
                R2_delta=float(1 - np.sum(err ** 2) / var) if var > 0 else None,
                MedAPE_pct=float(100 * np.median(np.abs(np.expm1(err)))),
                LogMAE=float(np.mean(np.abs(err))))


def bootstrap(groups, target, anchor, candidate, reference):
    """Paired publication or archive bootstrap of the R2_delta difference."""
    d = target - anchor
    new_error, old_error = candidate - target, reference - target
    summary = pd.DataFrame(dict(group=groups, d=d, d2=d ** 2, gain=old_error ** 2 - new_error ** 2))
    by_group = summary.groupby("group", sort=False)
    if len(by_group) < 2:
        return None
    aggregated = np.column_stack((by_group.size().to_numpy(), by_group[["d", "d2", "gain"]].sum().to_numpy()))
    rng = np.random.default_rng(17)
    sampled = rng.integers(len(aggregated), size=(2000, len(aggregated)))
    n, sd, sd2, sse = aggregated[sampled].sum(axis=1).T
    denominator = sd2 - sd ** 2 / n
    if not np.any(denominator > 0):
        return None
    relative = sse[denominator > 0] / denominator[denominator > 0]
    return dict(groups=len(aggregated), R2_delta_difference=float(sse_score(d, old_error, new_error)),
                R2_delta_95=np.quantile(relative, [0.025, 0.975]).tolist())


def sse_score(d, old, new):
    return (np.sum(old ** 2) - np.sum(new ** 2)) / np.sum((d - d.mean()) ** 2)


def pad(curves, vector):
    return np.where(curves.valid, vector[curves.rows], curves.measured[:, 1, None])


def baseline_predictions(v21, tasks):
    ex = v21.explain(tasks)
    # Compute a constant per-curve correction from one repeated anchor query.
    channel = tasks["is_alpha"]
    mids = tasks["mids"]
    keys = np.array([f"{a}|{m}" for a, m in zip(channel, mids)])
    _, first, back = np.unique(keys, return_index=True, return_inverse=True)
    anchored = {k: v[first].copy() for k, v in tasks.items()}
    anchored["query_T"] = anchored["support_T"][:, 1].copy()
    offset = v21.predict(anchored) - anchored["support_logalpha"][:, 1]
    y0, y1 = tasks["support_logalpha"].astype(float).T
    t0, t1 = tasks["support_T"].astype(float).T + 273.15
    tq = tasks["query_T"].astype(float) + 273.15
    tspan = np.maximum(np.log(t1 / t0), 1e-8)
    slope = np.clip((y1 - y0) / tspan, -1.8, 1.8)
    return {
        "V21": ex["logalpha"], "V21_PureSlope": ex["net_logalpha"],
        "V21_CatBoost": ex["catboost_logalpha"],
        "V21_reanchored": ex["logalpha"] - offset[back], "V21_no_noise_gate": ex["p_clean"],
        "cold_slope": y1 + slope * np.log(tq / t1),
        "Callaway": y1 - np.log(tq / t1),
    }


def external_reference(path):
    if not path.is_file():
        # Migrate the existing paper cohort once. All subsequent evaluations
        # consume the frozen Parquet instead of invoking its legacy loader.
        sys.path.insert(0, str(ROOT / "scripts"))
        from _export_fig6_topjournal import _load_ext3p_disjoint
        schema = pd.read_parquet(PUBLIC / "train.parquet").columns.tolist()
        _load_ext3p_disjoint(schema).to_parquet(path, index=False)
    return pd.read_parquet(path)


def local_reference():
    """Load the de-identified, frozen LFA-467 evaluation bundle.

    The bundle contains the exact task arrays used by the paper (642 points,
    160 curves) with specimen/archive identifiers replaced by random pseudonyms;
the old-to-new mapping is withheld.
    Raw instrument files and customer fields are not part of this release.
    """
    bundle = np.load(REPORT / "lfa467_eval_tasks.npz", allow_pickle=False)
    tasks = {key: bundle[key] for key in bundle.files if not key.startswith("c_")}
    curves = Curves(**{key[2:]: bundle[key] for key in bundle.files if key.startswith("c_")})
    return tasks, curves


def pair_report(curves, predictions):
    pairs, t, true = sample_pairs(curves)
    if not len(pairs):
        return None
    report = {}
    for name, pred in predictions.items():
        left, right = pairs.T
        def estimate(i, temperature):
            return np.interp(temperature, curves.t[i, curves.valid[i]],
                             pred[i, curves.valid[i]] - curves.measured[i, 1])
        predicted = np.array([estimate(j, temp) - estimate(i, temp) for i, j, temp in zip(left, right, t)])
        report[name] = dict(n=len(t), median_abs_log=float(np.median(abs(predicted - true))))
    return report


def cohort_eval(name, tasks, curves, candidate, ablations, old, training_formula):
    shape = curves.valid.shape
    baseline = baseline_predictions(old, tasks)
    predictions = {key: pad(curves, value) for key, value in baseline.items()}
    pred, sd = evaluate(candidate, curves)
    predictions["V22"] = pred
    for key, model in ablations.items():
        predictions[key], _ = evaluate(model, curves)
    ref = predictions["V21"]
    anchor = np.broadcast_to(curves.measured[:, 1, None], shape)
    archive = np.broadcast_to(curves.group[:, None], shape)
    mask_groups = {
        "all": curves.valid, "tail": curves.tail,
        "upturn": curves.valid & (curves.shape[:, None] == UPTURN),
        "GaGe": curves.valid & (curves.family[:, None] == CLATHRATES),
        "MoSi2": curves.valid & (curves.family[:, None] == "MoSi2_Composite"),
    }
    is_alpha = curves.x[:, 3, None] > 0.5
    mask_groups["direct_alpha"] = curves.valid & is_alpha & ~curves.synthetic[:, None]
    mask_groups["converted_alpha"] = curves.valid & is_alpha & curves.synthetic[:, None]
    mask_groups["conductivity"] = curves.valid & ~is_alpha
    novel = (curves.formula != "") & ~np.isin(curves.formula, list(training_formula))
    mask_groups["new_formula"] = curves.valid & novel[:, None]

    scores = {}
    for label, m in mask_groups.items():
        if m.any():
            scores[label] = {
                "curves": int(m.any(axis=1).sum()), "groups": int(len(set(archive[m]))),
                "models": {key: score(curves.target[m], anchor[m], v[m]) for key, v in predictions.items()},
                "V22_minus_V21": bootstrap(archive[m], curves.target[m], anchor[m], pred[m], ref[m]),
            }
    point, curve = candidate.interval
    z = np.abs(pred - curves.target) / sd
    coverage = {}
    for label in ("all", "tail", "upturn", "direct_alpha", "converted_alpha"):
        m = mask_groups[label]
        if m.any():
            coverage[label] = dict(point=float(np.mean(z[m] <= point)),
                                   simultaneous=float(np.mean(np.max(np.where(m, z, 0), axis=1)[m.any(axis=1)] <= curve)),
                                   point_median_log_width=float(np.median(2 * point * sd[m])),
                                   curve_median_log_width=float(np.median(2 * curve * sd[m])))
    print(name, scores["all"]["models"]["V22"], flush=True)
    return dict(scores=scores, coverage=coverage, pairs=pair_report(curves, predictions)), pred


def basis_diagnostic(model, all_curves):
    """Warm-data ceiling and last-point check, excluded from candidate acceptance."""
    mask = all_curves.valid.sum(axis=1) >= model.basis.rank + 2
    if not mask.any():
        return None
    curves = all_curves.take(np.flatnonzero(mask))
    anchor = curves.measured[:, 1]
    design = model.basis(curves.t, curves.support[:, 1, None])
    projection, last, observed = [], [], []
    for idx, count in enumerate(curves.valid.sum(axis=1)):
        phi = design[idx, :count]
        delta = curves.delta[idx, :count]
        coef = np.linalg.lstsq(phi, delta, rcond=1e-5)[0]
        feasible = np.linalg.lstsq(phi[:-1], delta[:-1], rcond=0.02)[0]
        projection.extend(phi @ coef + anchor[idx])
        last.append(phi[-1] @ feasible + anchor[idx])
        observed.append(curves.target[idx, count - 1])
    a = np.broadcast_to(anchor[:, None], curves.valid.shape)
    return dict(curves=len(anchor),
                projection_using_all_warm_labels=score(curves.target[curves.valid], a[curves.valid], projection),
                last_point_after_fitting_other_warm_labels=score(np.array(observed), anchor, last))


def probe_replay(model, old, tasks, all_curves):
    eligible = all_curves.valid.sum(axis=1) >= 2
    if not eligible.any():
        return {}
    curves = all_curves.take(np.flatnonzero(eligible))
    base, _ = evaluate(model, curves)
    _, variance = model.coefficient_prior(curves.x)
    counts = curves.valid.sum(axis=1)
    variance_probes, midpoint = [], []
    for i, count in enumerate(counts):
        t = curves.t[i, :count]
        anchor = curves.support[i, 1]
        hs = model.basis(curves.support[i, :1], anchor)
        grid = model.basis(t, anchor)
        tail = grid[curves.tail[i, :count]]
        mult = model.noise_multiplier[int(curves.x[i, 3])]
        ranking = probe_scores(hs, grid, tail, variance[i], curves.noise[i, :1] * mult,
                               curves.noise[i, 1] * mult, curves.noise[i].mean() * mult)
        variance_probes.append(np.argmax(ranking))
        midpoint.append(np.argmin(np.abs(t - 0.5 * (anchor + t[-1]))))
    choices = dict(variance=np.array(variance_probes), fixed_80pct=np.rint(0.80 * (counts - 1)).astype(int),
                   midpoint=np.array(midpoint), highest=counts - 1)
    positions = np.arange(curves.valid.shape[1])
    anchor = np.broadcast_to(curves.measured[:, 1, None], curves.valid.shape)
    out = {}
    common = curves.valid.copy()
    for probes in choices.values():
        common &= positions != probes[:, None]

    def compare(mask, pred):
        y = curves.target[mask]
        a = anchor[mask]
        return dict(two=score(y, a, base[mask]), three=score(y, a, pred[mask]))

    def policy(probes):
        pred, _ = evaluate(model, curves, probes)
        idx = positions != probes[:, None]
        return dict(
            acquired=len(probes), terminal=int(np.sum(probes == counts - 1)),
            after_probe=compare(curves.valid & (positions > probes[:, None]), pred),
            unmeasured=compare(curves.valid & idx, pred),
            common_unmeasured=compare(common & idx, pred),
            unmeasured_tail=compare(curves.tail & idx, pred),
        )
    for key, probes in choices.items():
        out[key] = policy(probes)
    # The legacy explicit trigger accepts string specimen identifiers.
    legacy_tasks = dict(tasks, mids=tasks["mids"].astype(str))
    old_pred = adaptive_single_point_rescue(
        old, legacy_tasks, trigger_curve_mask=np.ones(len(tasks["target"]), dtype=bool), probe_frac=0.80,
    )
    if old_pred["n_rescued_curves"] != len(counts):
        raise RuntimeError("V21 and V22 did not use the same one-probe budget")
    same_probe = choices["fixed_80pct"]
    for name, mask in (
        ("unmeasured", curves.valid & (positions != same_probe[:, None])),
        ("after_probe", curves.valid & (positions > same_probe[:, None])),
    ):
        results = out["fixed_80pct"][name]
        for label in ("pred_b0", "pred_b1"):
            incumbent = pad(curves, old_pred[label])
            results[f"V21_{label}"] = score(curves.target[mask], anchor[mask], incumbent[mask])
    rng = np.random.default_rng(17)
    random = [policy((rng.random(len(counts)) * counts).astype(int)) for _ in range(30)]
    metrics = [p["unmeasured"]["three"] for p in random]
    out["random_30"] = dict(
        runs=len(random), trials=random,
        mean_R2_delta=float(np.mean([m["R2_delta"] for m in metrics])),
        mean_MedAPE_pct=float(np.mean([m["MedAPE_pct"] for m in metrics])),
    )
    return out


def acceptance(results, criteria):
    primary = ("unseen_publications", "external_reference", "local_LFA")
    overall = {n: results[n]["scores"]["all"]["V22_minus_V21"]["R2_delta_difference"] for n in primary}
    weak = {
        "unseen_tail": results["unseen_publications"]["scores"]["tail"]["V22_minus_V21"],
        "unseen_upturn": results["unseen_publications"]["scores"]["upturn"]["V22_minus_V21"],
        "local_alpha": results["local_LFA"]["scores"]["all"]["V22_minus_V21"],
    }
    has_positive = sum(v["R2_delta_difference"] > 0 for v in weak.values())
    has_ci = any(v["R2_delta_95"][0] > 0 for v in weak.values())
    passed = min(overall.values()) >= criteria["main_delta_floor"] and has_positive >= criteria["weak_required"] and has_ci
    return dict(passed=passed, main_deltas=overall, weak_deltas=weak, weak_positive=has_positive,
                weak_supported_by_ci=has_ci, default="V22" if passed else "V21")


def run(out: Path, fresh: Path | None):
    frozen = joblib.load(out / "candidate.joblib")
    model = frozen["model"]
    ablations = joblib.load(out / "ablation_models.joblib")
    v21path = REPORT / "v21_clean/public_v21_model.joblib"
    old = joblib.load(v21path)["model"]
    tr = pd.read_parquet(PUBLIC / "train.parquet")
    training_formula = set(tr.formula_canon.dropna().astype(str))
    ext = external_reference(out / "external_reference.parquet")
    o = pd.read_parquet(PUBLIC / "oot_strict.parquet")
    v = pd.read_parquet(PUBLIC / "val.parquet")
    h = pd.read_parquet(PUBLIC / "anomaly_holdout.parquet")
    public_frames = [tr, v, h, o, ext]
    frames = {
        "unseen_publications": public_tasks(o, min_query=323.15, min_anchor=250.0),
        "external_reference": public_tasks(ext),
        "local_LFA": local_reference(),
        "public_alpha_validation": public_tasks(v[v.channel.eq("alpha")].reset_index(drop=True)),
        "public_anomaly_reserve": public_tasks(h),
    }
    if fresh is not None and fresh.is_file():
        f = pd.read_parquet(fresh)
        for frame in public_frames:
            for key in ("doi", "curve_fp", "record_uid"):
                if set(frame[key].dropna()) & set(f[key].dropna()):
                    raise ValueError(f"fresh holdout has overlap on {key}")
        frames["fresh_public_snapshot"] = public_tasks(f, min_query=323.15, min_anchor=250.0)
    results, replay = {}, {}
    for key, (tasks, c) in frames.items():
        results[key], _ = cohort_eval(key, tasks, c, model, ablations, old, training_formula)
        if key in ("unseen_publications", "external_reference", "local_LFA", "fresh_public_snapshot"):
            results[key]["basis_diagnostic"] = basis_diagnostic(model, c)
            replay[key] = probe_replay(model, old, tasks, c)
    result = dict(candidate_sha256=sha(out / "candidate.joblib"), reference_sha256=sha(v21path),
                  external_sha256=sha(out / "external_reference.parquet"),
                  fresh_sha256=sha(fresh) if fresh and fresh.is_file() else None,
                  metadata=frozen["metadata"], cohorts=results, replay=replay,
                  acceptance=acceptance(results, frozen["metadata"]["criteria"]))
    put_json(out / "evaluation.json", result)
    print(result["acceptance"], flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--fresh", type=Path)
    args = ap.parse_args()
    run(args.out, args.fresh)

