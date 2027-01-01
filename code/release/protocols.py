"""Probe protocols, implemented once and reused by every table.

The manuscript's original evaluation mixed several interpolation rules:
  * one-point columns used a zero-residual PCHIP with clamped tails;
  * two-point columns used the mean of PCHIP and a noise-regularised GP,
    anchored at the *true* hot-anchor residual r(T1), not r(T1)=0.

This module exposes both, plus the pure variants, under explicit names.  No
table in the release is allowed to call a column "PCHIP" if it used the mix.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator

from .config import FRACS_ONE, FRACS_TWO


@dataclass
class CurveTable:
    n_curves: int
    valid: np.ndarray
    t: np.ndarray
    truth: np.ndarray
    base: np.ndarray
    pred2: np.ndarray
    anchor: np.ndarray
    t1: np.ndarray
    r1: np.ndarray
    noise1: np.ndarray
    group: np.ndarray
    source: np.ndarray
    family: np.ndarray


def from_points(frame: pd.DataFrame) -> CurveTable:
    frame = frame.sort_values(["curve", "slot"]).reset_index(drop=True)
    n_curves = int(frame["curve"].max()) + 1
    n_slots = int(frame["slot"].max()) + 1
    shape = (n_curves, n_slots)

    def grid(col, dtype=float, fill=np.nan):
        out = np.full(shape, fill, dtype=dtype)
        out[frame["curve"].to_numpy(int), frame["slot"].to_numpy(int)] = frame[col].to_numpy()
        return out

    t = grid("T")
    valid = np.isfinite(t)
    truth = grid("truth")
    base = grid("base")
    pred2 = grid("pred2")
    anchor = grid("anchor")
    r1 = grid("r1", fill=np.nan)[:, 0] if "r1" in frame else np.full(n_curves, np.nan)
    noise1 = grid("noise1", fill=np.nan)[:, 0] if "noise1" in frame else np.full(n_curves, 0.02)
    first = frame.groupby("curve", sort=True).first().reindex(range(n_curves))
    t1 = first["T1"].to_numpy(float)
    group = first["group"].fillna("unknown").astype(str).to_numpy() if "group" in first else np.array([f"c{i}" for i in range(n_curves)])
    source = first["source"].fillna("unknown").astype(str).to_numpy() if "source" in first else np.full(n_curves, "unknown")
    family = first["family"].fillna("unknown").astype(str).to_numpy() if "family" in first else np.full(n_curves, "unknown")
    return CurveTable(n_curves, valid, t, truth, base, pred2, anchor, t1, r1,
                      noise1, group, source, family)


def frac_slots(n_steps: int, fracs) -> list[int]:
    out = set()
    for f in fracs:
        p = int(round(float(f) * (n_steps - 1)))
        if 0 <= p < n_steps:
            out.add(p)
    return sorted(out)


def gp_nugget(lt: np.ndarray, res: np.ndarray, x: np.ndarray, sigma: float) -> np.ndarray:
    span = np.maximum(np.diff(lt), 1e-6)
    ell = max(float(np.median(span)), 0.05)
    nug = max(float(sigma), 1e-3) ** 2
    d = lt[:, None] - lt[None, :]
    K = np.exp(-0.5 * (d / ell) ** 2) + nug * np.eye(len(lt))
    w = np.linalg.solve(K, res)
    dx = x[:, None] - lt[None, :]
    return np.exp(-0.5 * (dx / ell) ** 2) @ w


def _probe_correction(table: CurveTable, i: int, probes: list[int], design: str):
    order = np.argsort(table.t[i, table.valid[i]])
    slots = np.flatnonzero(table.valid[i])[order]
    t = table.t[i, slots]
    base = table.base[i, slots]
    truth = table.truth[i, slots]
    lt = [np.log(float(table.t1[i]))]
    if design in ("mix_r1", "pchip_r1", "pchip_clamp_r1"):
        r0 = float(table.r1[i])
        if not np.isfinite(r0):
            r0 = 0.0
    else:
        r0 = 0.0
    res = [r0]
    for p in probes:
        lt.append(float(np.log(t[p])))
        res.append(float(truth[p] - base[p]))
    lt, res = np.asarray(lt, float), np.asarray(res, float)
    keep = np.argsort(lt)
    lt, res = lt[keep], res[keep]
    if len(lt) > 1 and not np.all(np.diff(lt) > 0):
        uniq = np.unique(lt)
        res = np.array([res[lt == u].mean() for u in uniq])
        lt = uniq
    x = np.log(t)
    if design.startswith("linear"):
        corr = np.interp(x, lt, res)
    elif design.startswith("pchip_clamp"):
        corr = PchipInterpolator(lt, res, extrapolate=False)(x)
        corr[x < lt[0]] = res[0]
        corr[x > lt[-1]] = res[-1]
    else:
        pchip = PchipInterpolator(lt, res, extrapolate=True)(x)
        if design.startswith("mix"):
            sigma = float(table.noise1[i])
            if not np.isfinite(sigma):
                sigma = 0.02
            corr = 0.5 * (pchip + gp_nugget(lt, res, x, sigma))
        else:
            corr = pchip
    return slots, corr


def apply_protocol(table: CurveTable, design: str, k: int):
    """Return (prediction matrix, scored mask, probe-slot set per curve)."""
    if k == 0:
        if design == "constant":
            pred = np.broadcast_to(table.anchor[:, :1], table.valid.shape).copy()
        elif design == "reciprocal":
            ratio = np.log(np.maximum(table.t, 1e-9) / np.maximum(table.t1[:, None], 1e-9))
            pred = table.anchor[:, :1] - ratio
        else:
            pred = table.base.copy()
        return pred, table.valid.copy(), np.zeros(table.n_curves, dtype=int)

    fracs = FRACS_ONE if k == 1 else FRACS_TWO
    pred = table.base.copy()
    scored = table.valid.copy()
    probe_counts = np.zeros(table.n_curves, dtype=int)
    for i in range(table.n_curves):
        slots_all = np.flatnonzero(table.valid[i])
        if len(slots_all) < 2:
            scored[i, :] = False
            continue
        order = np.argsort(table.t[i, slots_all])
        ordered_slots = slots_all[order]
        probes = frac_slots(len(ordered_slots), fracs)
        if not probes:
            scored[i, :] = False
            continue
        slots, corr = _probe_correction(table, i, probes, design)
        pred[i, slots] = table.base[i, slots] + corr
        for p in probes:
            scored[i, slots[p]] = False
        probe_counts[i] = len(set(probes))
    return pred, scored, probe_counts


def scored_values(table: CurveTable, pred: np.ndarray, mask: np.ndarray) -> dict:
    return dict(
        y=table.truth[mask],
        y1=table.anchor[mask],
        pred=pred[mask],
        group=np.broadcast_to(table.group[:, None], table.valid.shape)[mask],
        source=np.broadcast_to(table.source[:, None], table.valid.shape)[mask],
    )
