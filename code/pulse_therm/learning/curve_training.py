"""Public-only fitting for the anchored thermal curve model."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupShuffleSplit
from torch import nn
from torch.nn import functional as F

from .curve_model import CurveBasis, CurveModel, curve_coefficients, features
from .run_v10_study import corpus_to_v10_tasks


@dataclass
class Curves:
    rows: np.ndarray
    valid: np.ndarray
    t: np.ndarray
    target: np.ndarray
    support: np.ndarray
    measured: np.ndarray
    noise: np.ndarray
    x: np.ndarray
    group: np.ndarray
    family: np.ndarray
    shape: np.ndarray
    formula: np.ndarray
    specimen: np.ndarray
    synthetic: np.ndarray
    parent: np.ndarray

    def take(self, indices: np.ndarray) -> "Curves":
        return Curves(**{name: value[indices] for name, value in vars(self).items()})

    @property
    def delta(self) -> np.ndarray:
        return self.target - self.measured[:, 1, None]

    @property
    def tail(self) -> np.ndarray:
        n = self.valid.sum(axis=1, keepdims=True)
        return self.valid & (np.arange(self.valid.shape[1]) >= n - np.ceil(0.2 * n))

def _specimen_id(record: str) -> str:
    fields = record.split(":")
    return ":".join(fields[1:3]) if len(fields) >= 4 and fields[0] in ("SD2", "SD2U") else ""


def pack_tasks(tasks: dict, codes: np.ndarray, original: pd.DataFrame | None = None,
               local_cells: pd.DataFrame | None = None) -> Curves:
    """Pack legacy tasks without changing their query rows or property units."""
    _, first, inverse = np.unique(codes, return_index=True, return_inverse=True)
    sort = np.lexsort((tasks["query_T"], inverse))
    counts = np.bincount(inverse)
    start = np.r_[0, counts.cumsum()[:-1]]
    within = np.arange(len(sort)) - np.repeat(start, counts)
    width = int(max(counts))
    valid = np.arange(width) < counts[:, None]
    rows = np.zeros(valid.shape, dtype=int)
    rows[inverse[sort], within] = sort
    support = tasks["support_T"][first].astype(float) + 273.15
    measured = tasks["support_logalpha"][first].astype(float)
    t = np.where(valid, tasks["query_T"][rows].astype(float) + 273.15, support[:, 1, None])
    target = np.where(valid, tasks["target"][rows], measured[:, 1, None])
    group = tasks.get("dois", tasks["groups"])[first].astype(str)
    family = tasks["families"][first].astype(str)
    shape = np.full(len(first), "", dtype=object)
    formula = shape.copy()
    specimen = shape.copy()
    synthetic = np.zeros(len(first), dtype=bool)
    parent = np.array([str(i) for i in first], dtype=object)
    noise = np.full((len(first), 2), 0.05)
    if original is not None:
        records = original.iloc[codes[first]]
        shape = records["shape_class"].astype(str).to_numpy()
        formula = records["formula_canon"].fillna("").astype(str).to_numpy()
        identifiers = records["record_uid"].astype(str)
        specimen = identifiers.map(_specimen_id).to_numpy()
        synthetic = records["synthetic"].to_numpy(dtype=bool)
        parent = (records["doi"].astype(str) + "|" + identifiers.str.removesuffix(":alpha_syn")).to_numpy()
        nominal = pd.to_numeric(records["uncertainty_rel"], errors="coerce").to_numpy(dtype=float)
        noise[:] = np.where(np.isfinite(nominal), np.clip(nominal, 0.005, 0.30), 0.05)[:, None]
    if local_cells is not None:
        by_mid = {str(mid): frame for mid, frame in local_cells.groupby("mment_id")}
        for i, mid in enumerate(codes[first]):
            frame = by_mid[str(mid)]
            for j in range(2):
                nearest = frame.iloc[np.argmin(np.abs(frame["T_C"].to_numpy() + 273.15 - support[i, j]))]
                if nearest.n_shots >= 2 and np.isfinite(nearest.alpha_cv):
                    noise[i, j] = np.clip(nearest.alpha_cv / np.sqrt(nearest.n_shots), 0.005, 0.30)
        for i, n in enumerate(counts):
            observed = np.r_[measured[i], target[i, :n]]
            low = np.argmin(observed)
            if 0 < low < len(observed) - 1 and min(observed[0], observed[-1]) - observed[low] >= 0.05:
                shape[i] = "nonmonotonic_upturn"
    x = features(support[:, 0], support[:, 1], measured[:, 1], tasks["is_alpha"][first], tasks["mat_feats"][first])
    return Curves(rows, valid, t, target, support, measured, noise, x, group, family, shape,
                  formula, specimen, synthetic, parent)


def public_tasks(frame: pd.DataFrame, min_query: float | None = None, min_anchor: float | None = None):
    tasks, meta = corpus_to_v10_tasks(frame, min_tq_k=min_query)
    if min_anchor is not None:
        keep = tasks["support_T"][:, 1].astype(float) + 273.15 >= min_anchor
        tasks = {name: v[keep] for name, v in tasks.items()}
        meta = meta.loc[keep]
    return tasks, pack_tasks(tasks, meta["curve_idx"].to_numpy(dtype=int), original=frame)


def development_split(curves: Curves, seed: int):
    """Keep source publications, including all transformed copies, together."""
    # Select by metadata balance only. The target values never enter split selection.
    strat = curves.x[:, 3].astype(int) + curves.synthetic.astype(int)
    overall = np.bincount(strat, minlength=3) / len(strat)
    splitter = GroupShuffleSplit(n_splits=16, test_size=0.18, random_state=seed)
    train, holdout = min(
        splitter.split(strat, groups=curves.group),
        key=lambda split: np.abs(np.bincount(strat[split[1]], minlength=3) /
                                 len(split[1]) - overall).sum(),
    )
    return curves.take(train), curves.take(holdout)


def sample_pairs(curves: Curves):
    """Use one known-distinct same-formula comparison per DOI/formula."""
    frame = pd.DataFrame(dict(group=curves.group, formula=curves.formula, specimen=curves.specimen))
    select = (frame.formula != "") & (frame.specimen != "") & (curves.x[:, 3] == 0) & ~curves.synthetic
    pairs, temperatures, differences = [], [], []
    ends = np.max(np.where(curves.valid, curves.t, -np.inf), axis=1)
    first = curves.t[:, 0]
    for _, items in frame[select].groupby(["group", "formula"]):
        rows = items.index.to_numpy()
        order = rows[np.argsort(curves.measured[rows, 1])]
        best = None
        for i in order:
            choices = order[(curves.specimen[order] != curves.specimen[i]) &
                            (curves.measured[order, 1] - curves.measured[i, 1] >= 0.15) &
                            (abs(curves.support[order, 1] - curves.support[i, 1]) <= 20) &
                            (np.minimum(ends[i], ends[order]) >= np.maximum(first[i], first[order]))]
            if len(choices):
                j = choices[-1]
                separation = curves.measured[j, 1] - curves.measured[i, 1]
                if best is None or separation > best[0]:
                    best = separation, i, j
        if best is not None:
            _, i, j = best
            t = min(ends[i], ends[j])
            pair = [i, j]
            d = [np.interp(t, curves.t[k, curves.valid[k]], curves.delta[k, curves.valid[k]]) for k in pair]
            pairs.append(pair)
            temperatures.append(t)
            differences.append(d[1] - d[0])
    return np.asarray(pairs, dtype=int).reshape(-1, 2), np.array(temperatures), np.array(differences)


def evaluate(model: CurveModel, curves: Curves, probes: np.ndarray | None = None):
    ot, oy, sd = curves.support[:, :1], curves.measured[:, :1], curves.noise[:, :1]
    anchor_sd = curves.noise[:, 1]
    uncertainty = np.broadcast_to(curves.noise.mean(axis=1, keepdims=True), curves.t.shape)
    if probes is not None:
        idx = np.arange(len(ot))
        ot = np.column_stack((ot, curves.t[idx, probes]))
        oy = np.column_stack((oy, curves.target[idx, probes]))
        sd = np.column_stack((sd, uncertainty[idx, probes]))
    return model.predict_batch(curves.x, curves.support[:, 1], curves.measured[:, 1],
                               ot, oy, sd, anchor_sd, curves.t, uncertainty)


def normalizer(data: Curves):
    return data.x.mean(axis=0), np.maximum(data.x.std(axis=0), 0.01)


def parent_weights(data: Curves):
    _, back, count = np.unique(data.parent, return_inverse=True, return_counts=True)
    return 1.0 / count[back]


def fixed_prior(basis: CurveBasis, data: Curves, kind: str, seed: int) -> CurveModel:
    center, scale = normalizer(data)
    x = np.clip((data.x - center) / scale, -8.0, 8.0)
    temps = np.column_stack((data.support[:, 0], data.t))
    observed = np.column_stack((data.measured[:, 0] - data.measured[:, 1], data.delta))
    valid = np.column_stack((np.ones(len(x), dtype=bool), data.valid))
    coefficients = curve_coefficients(basis(temps, data.support[:, 1, None]), observed, valid, 0.025)
    sample_weight = parent_weights(data)
    if kind == "tree":
        from catboost import CatBoostRegressor
        tree = CatBoostRegressor(loss_function="MultiRMSE", iterations=460, depth=6,
                                 learning_rate=0.07, random_seed=seed, thread_count=6,
                                 allow_writing_files=False, verbose=False)
        tree.fit(x, coefficients, sample_weight=sample_weight)
        mean = tree.predict(x)
        weights = {"predictor": tree}
    else:
        x = np.column_stack((np.ones(len(x)), x))
        lhs = x.T @ (x * sample_weight[:, None]) + 20.0 * np.eye(x.shape[1])
        coef = np.linalg.solve(lhs, x.T @ (coefficients * sample_weight[:, None]))
        mean = x @ coef
        weights = {"coef": coef}
    weights["variance"] = np.maximum(np.average((coefficients - mean) ** 2, axis=0, weights=sample_weight), 0.0025)
    return CurveModel(basis, center, scale, kind, weights, np.ones(2))


class PriorNetwork(nn.Module):
    def __init__(self, inputs: int, rank: int) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(inputs, 64), nn.GELU(), nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 2 * rank))
        self.noise = nn.Parameter(torch.zeros(2))

    def prior(self, x):
        mean, s = self.net(x).chunk(2, dim=-1)
        return mean, (0.005 + 0.25 * F.softplus(s.clamp(-8, 5))).square()

    def predict_stats(self, x, phi, cold, observed, noise, channel):
        mean, var = self.prior(x)
        ph = var * cold
        multiplier = torch.exp(self.noise.clamp(-1.8, 0.9))[channel]
        obs_variance = (ph * cold).sum(dim=1) + noise.square().sum(dim=1) * multiplier.square()
        gain = (phi * ph[:, None, :]).sum(dim=-1)
        prior_mean = (phi * mean[:, None, :]).sum(dim=-1)
        cold_residual = observed - (cold * mean).sum(dim=-1)
        pred = prior_mean + gain * (cold_residual / obs_variance)[:, None]
        latent = ((phi.square() * var[:, None, :]).sum(dim=-1) - gain.square() / obs_variance[:, None]).clamp_min(0.0)
        future = (noise.mean(dim=1) * multiplier).square()
        return pred, (latent + future[:, None]).clamp_min(0.000025).sqrt()


def validation_score(curves: Curves, mean: np.ndarray):
    """Aggregate shape and error by property; give sparse direct alpha a voice."""
    scores = []
    for alpha in (0, 1):
        rows = (curves.x[:, 3] == alpha) & ~curves.synthetic
        valid = curves.valid[rows]
        err = (mean[rows] - curves.target[rows])[valid]
        delta = curves.delta[rows][valid]
        mse = np.mean(err ** 2) / max(np.var(delta), 1e-9)
        scores.append(mse + 0.5 * np.median(np.abs(np.expm1(err))))
    return 0.75 * scores[0] + 0.25 * scores[1]


def fit_neural(
    basis: CurveBasis, training: Curves, validation: Curves | None, loss: str, seed: int,
    epochs: int, device: str,
) -> tuple[CurveModel, dict]:
    """Fit one shared coefficient prior, with independent loss ablations."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    center, scale = normalizer(training)
    model = PriorNetwork(training.x.shape[1], basis.rank).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.005)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.00025)

    def tensor(value, dtype=torch.float32):
        return torch.as_tensor(value, dtype=dtype, device=device)

    def arrays(data):
        anchor = data.support[:, 1]
        return (
            tensor(np.clip((data.x - center) / scale, -8.0, 8.0)),
            tensor(basis(data.t, anchor[:, None])),
            tensor(basis(data.support[:, 0], anchor)),
            tensor(data.measured[:, 0] - data.measured[:, 1]),
            tensor(data.noise),
            tensor(data.x[:, 3], torch.long),
        )

    data = arrays(training)
    last = arrays(validation) if validation is not None else None
    target = tensor(training.delta)
    valid = tensor(training.valid)
    tail = tensor(training.tail)
    weights = tensor(parent_weights(training))
    if loss == "direct":
        weights *= torch.where((data[-1] == 1) & ~tensor(training.synthetic, torch.bool), 6.0, 1.0)
    turning = tensor(np.isin(training.shape, ["nonmonotonic_upturn", "peak_cryo", "step_jump"]))
    pair_rows, pair_t, pair_d = sample_pairs(training) if loss == "pair" else (np.empty((0, 2), dtype=int), None, None)
    if len(pair_rows):
        pair_phi = tensor(basis(pair_t[:, None], training.support[pair_rows, 1]))
        pair_delta = tensor(pair_d)
    best_score = float("inf")
    best_weights = None
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        batches = np.array_split(rng.permutation(len(training.x)), max(1, int(np.ceil(len(training.x) / 256))))
        for idx in batches:
            idx = tensor(idx, torch.long)
            pred, sd = model.predict_stats(*(x[idx] for x in data))
            error = pred - target[idx]
            robust = F.smooth_l1_loss(pred, target[idx], reduction="none", beta=0.18)
            standardized = F.smooth_l1_loss(error / sd, torch.zeros_like(error), reduction="none", beta=1.5)
            point = robust + 0.035 * (standardized + torch.log(sd))
            query_weight = valid[idx] + (1.5 * tail[idx] if loss == "tail" else 0.0)
            per_curve = (point * query_weight).sum(dim=1) / query_weight.sum(dim=1)
            if loss == "turn":
                # Directly supervise warm-up sign reversal using the changes between observed steps.
                slope_error = pred.diff(dim=1) - target[idx].diff(dim=1)
                slope_loss = F.smooth_l1_loss(slope_error, torch.zeros_like(slope_error), reduction="none", beta=0.06)
                n = valid[idx, 1:].sum(dim=1).clamp_min(1)
                per_curve += 0.8 * turning[idx] * (slope_loss * valid[idx, 1:]).sum(dim=1) / n
                per_curve = per_curve * (1.0 + 0.35 * turning[idx])
            objective = (per_curve * weights[idx]).sum() / weights[idx].sum()
            if len(pair_rows):
                selected = rng.integers(0, len(pair_rows), size=min(96, len(pair_rows)))
                i, j = tensor(pair_rows[selected], torch.long).T
                g = pair_phi[selected]
                p0, _ = model.predict_stats(data[0][i], g[:, :1], *(x[i] for x in data[2:]))
                p1, _ = model.predict_stats(data[0][j], g[:, 1:], *(x[j] for x in data[2:]))
                objective += 0.45 * F.smooth_l1_loss(p1[:, 0] - p0[:, 0], pair_delta[selected], beta=0.10)
            opt.zero_grad(set_to_none=True)
            objective.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        scheduler.step()
        if last is not None:
            model.eval()
            with torch.inference_mode():
                result, _ = model.predict_stats(*last)
            pred = result.cpu().numpy() + validation.measured[:, 1, None]
            score = validation_score(validation, pred)
            history.append(score)
            if score < best_score:
                best_score = score
                best_weights = {k: v.detach().cpu().numpy().copy() for k, v in model.state_dict().items()}
                best_epoch = epoch
    if best_weights is None:
        best_weights = {k: v.detach().cpu().numpy().copy() for k, v in model.state_dict().items()}
        best_epoch = epochs
    noise = np.exp(np.clip(best_weights.pop("noise"), -1.8, 0.9))
    return CurveModel(basis, center, scale, "neural", best_weights, noise), {
        "best_epoch": best_epoch, "history": history, "train_pairs": len(pair_rows)
    }


def calibrate(model: CurveModel, calibration: Curves) -> dict:
    mean, sd = evaluate(model, calibration)
    scores = np.abs(mean - calibration.target) / sd
    # Exclude transformed profiles and retain one observation per DOI as the
    # independence unit for the simultaneous band.
    direct = ~calibration.synthetic
    point_scores = scores[calibration.valid & direct[:, None]]
    worst = np.max(np.where(calibration.valid, scores, 0.0), axis=1)
    doi_scores = pd.Series(worst[direct]).groupby(calibration.group[direct]).max().to_numpy()

    def quantile(values):
        cutoff = min(len(values), int(np.ceil(0.90 * (len(values) + 1))))
        return float(np.partition(values, cutoff - 1)[cutoff - 1])

    model.interval = (quantile(point_scores), quantile(doi_scores))
    return dict(point_multiplier=model.interval[0], simultaneous_multiplier=model.interval[1],
                calibration_query_count=len(point_scores), calibration_groups=len(doi_scores))

