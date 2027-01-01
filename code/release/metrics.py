"""Metrics and clustered bootstrap used by every table in this release.

R2_delta is defined exactly as in the manuscript:
    1 - SSE / sum_i (d_i - mean(d))^2,  d_i = y_i - y1_i
where y1 is the hot-anchor log value.  The denominator is therefore the
variance of the *measured change*, not the variance of the raw log value.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def r2_delta(y: np.ndarray, y1: np.ndarray, pred: np.ndarray) -> float:
    y = np.asarray(y, dtype=np.float64)
    y1 = np.asarray(y1, dtype=np.float64)
    pred = np.asarray(pred, dtype=np.float64)
    d = y - y1
    den = float(np.sum((d - d.mean()) ** 2))
    if den <= 0.0:
        return float("nan")
    return float(1.0 - np.sum((pred - y) ** 2) / den)


def ape_pct(y: np.ndarray, pred: np.ndarray) -> np.ndarray:
    return 100.0 * np.abs(np.expm1(np.asarray(pred, float) - np.asarray(y, float)))


def score(y: np.ndarray, y1: np.ndarray, pred: np.ndarray) -> dict:
    y = np.asarray(y, float)
    y1 = np.asarray(y1, float)
    pred = np.asarray(pred, float)
    if len(y) == 0:
        return dict(n=0, R2_delta=float("nan"), MedAPE_pct=float("nan"),
                    P95_APE_pct=float("nan"), RMSE_log=float("nan"))
    ape = ape_pct(y, pred)
    return dict(
        n=int(len(y)),
        R2_delta=r2_delta(y, y1, pred),
        MedAPE_pct=float(np.median(ape)),
        P95_APE_pct=float(np.quantile(ape, 0.95)),
        RMSE_log=float(np.sqrt(np.mean((pred - y) ** 2))),
    )


def _agg(groups: np.ndarray, y: np.ndarray, y1: np.ndarray, preds: dict[str, np.ndarray]):
    """Pre-aggregate per group so bootstrap resamples whole publications."""
    frame = pd.DataFrame({"group": groups, "y": y, "y1": y1})
    for name, p in preds.items():
        frame[name] = p
    rows = []
    for _, g in frame.groupby("group", sort=False):
        yy = g["y"].to_numpy()
        aa = g["y1"].to_numpy()
        d = yy - aa
        row = dict(n=len(g), sd=float(d.sum()), sd2=float((d * d).sum()))
        for name in preds:
            row["sse_" + name] = float(np.sum((g[name].to_numpy() - yy) ** 2))
        rows.append(row)
    return pd.DataFrame(rows)


def clustered_r2_ci(groups: np.ndarray, y: np.ndarray, y1: np.ndarray,
                    pred: np.ndarray, reps: int = 2000, seed: int = 17) -> dict:
    """Percentile CI of pooled R2_delta, resampling publication/archive clusters."""
    groups = np.asarray(groups, dtype=str)
    keep = np.isfinite(y) & np.isfinite(y1) & np.isfinite(pred)
    y, y1, pred, groups = y[keep], y1[keep], pred[keep], groups[keep]
    g = _agg(groups, y, y1, {"p": pred})
    a = g[["n", "sd", "sd2", "sse_p"]].to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(len(a), size=(reps, len(a)))
    s = a[idx].sum(axis=1)
    den = s[:, 2] - s[:, 1] ** 2 / s[:, 0]
    ok = den > 0
    r2 = 1.0 - s[ok, 3] / den[ok]
    return dict(
        R2_delta=r2_delta(y, y1, pred),
        lo=float(np.quantile(r2, 0.025)),
        hi=float(np.quantile(r2, 0.975)),
        groups=int(len(g)),
        n=int(len(y)),
    )


def paired_clustered_delta(groups: np.ndarray, y: np.ndarray, y1: np.ndarray,
                           new: np.ndarray, old: np.ndarray,
                           reps: int = 2000, seed: int = 17) -> dict:
    """Cluster bootstrap for R2(new) - R2(old) on identical points."""
    groups = np.asarray(groups, dtype=str)
    keep = (np.isfinite(y) & np.isfinite(y1) & np.isfinite(new) & np.isfinite(old))
    y, y1, new, old, groups = y[keep], y1[keep], new[keep], old[keep], groups[keep]
    g = _agg(groups, y, y1, {"new": new, "old": old})
    a = g[["n", "sd", "sd2", "sse_new", "sse_old"]].to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(len(a), size=(reps, len(a)))
    s = a[idx].sum(axis=1)
    den = s[:, 2] - s[:, 1] ** 2 / s[:, 0]
    ok = den > 0
    rn = 1.0 - s[ok, 3] / den[ok]
    ro = 1.0 - s[ok, 4] / den[ok]
    return dict(
        delta=float(r2_delta(y, y1, new) - r2_delta(y, y1, old)),
        lo=float(np.quantile(rn - ro, 0.025)),
        hi=float(np.quantile(rn - ro, 0.975)),
        groups=int(len(g)),
        n=int(len(y)),
    )
