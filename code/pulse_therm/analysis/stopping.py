"""数据划分与停止策略基线：先证明“少测几发”到底有多少空间。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from pulse_therm import config as C

TAU_LIST = (0.002, 0.003, 0.005)   # 目标相对精度
N_MAX = 8


def clean_shots() -> pd.DataFrame:
    qc = pd.read_parquet(C.SHOT_QC_PARQUET)
    meta = pd.read_parquet(C.SHOT_META_PARQUET)[["shot_id", "ts", "position"]]
    q = qc.merge(meta, on="shot_id", how="left")
    rel_err = q["error_raw"] / np.maximum(q["alpha_raw"], 1e-9)
    q = q[
        (q["resp_unit"] == "ms")
        & (q["alpha_raw"] > 0.05) & (q["alpha_raw"] < 2000)
        & q["error_raw"].notna() & (q["error_raw"] >= 0)
        & (rel_err < 0.05)
        & (~q["saturated"].fillna(False))
        & (~q["flag_pulse_trunc"].fillna(False))
        & (~q["flag_trigger_spike"].fillna(False))
        & (~q["cloaked"].fillna(False) if "cloaked" in q.columns else True)
    ].copy()
    q["gkey"] = q["mment_id"].astype(str) + "|" + q["tempstep_id"].astype(str)
    q = q.sort_values(["gkey", "ts"])
    q["order"] = q.groupby("gkey").cumcount()
    return q


def group_table(q: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for k, g in q.groupby("gkey"):
        a = g["alpha_raw"].to_numpy()
        if len(a) < 3:
            continue
        rows.append({
            "gkey": k,
            "mment_id": g["mment_id"].iloc[0],
            "year": g["year"].iloc[0],
            "sample": g["sample_name"].iloc[0],
            "customer": g["customer"].iloc[0],
            "T": float(g["T_C"].median()),
            "n": len(a),
            "alpha_full": float(np.median(a)),
            "sd": float(np.std(a, ddof=1)) if len(a) > 1 else 0.0,
            "chi": float(g["pulse_ms_nominal"].median() / max(g["t_half_stored"].median(), 1e-9)),
            "snr": float(g["snr_db"].median()),
            "thickness": float(g["thickness_mm"].median()),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 划分
def specimen_cluster(g: pd.DataFrame) -> pd.Series:
    return (g["sample"].astype(str).str.strip() + "|" + g["customer"].astype(str)
            + "|" + g["thickness"].round(2).astype(str))


def split_groups(g: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """测试集 = 参比材料 或 2025 之后；其余按实体簇整体划分，避免同一样品泄漏。"""
    g = g.copy()
    g["cluster"] = specimen_cluster(g)
    ref = (
        g["sample"].astype(str).str.contains("pyroceram|proceram|参比|标样|canbi|9606|poco|in600|inconel|stainless", case=False)
        | (g["material"].astype(str).str.contains("pyroceram|proceram|9606|poco|in600|inconel|stainless", case=False) if "material" in g.columns else False)
    )
    late = g["year"] >= 2025
    g["split"] = "train"
    g.loc[ref | late, "split"] = "test"
    rest = g[g.split == "train"]
    clusters = np.array(sorted(rest["cluster"].unique()))
    rng = np.random.default_rng(seed)
    rng.shuffle(clusters)
    val = set(clusters[: max(1, int(0.25 * len(clusters)))])
    g.loc[g["cluster"].isin(val) & (g.split == "train"), "split"] = "val"
    return g


# ---------------------------------------------------------------- 停止策略
def prefix_error(g: pd.DataFrame, q: pd.DataFrame, k: int) -> pd.Series:
    """用前 k 发估计 vs 全部发的中位数。"""
    out = {}
    for gk, gg in q.groupby("gkey"):
        gg = gg.sort_values("order")
        if len(gg) < max(k, 3):
            continue
        full = float(np.median(gg["alpha_raw"]))
        if full <= 0:
            continue
        est = float(np.median(gg["alpha_raw"].to_numpy()[:k]))
        out[gk] = abs(est / full - 1)
    return pd.Series(out, name=f"err{k}")


def cv_rule(alphas: np.ndarray, tau: float) -> int:
    """传统统计停止：当标准误 < tau/2 时停止（至少 2 发）。"""
    n = 1
    for i in range(2, len(alphas) + 1):
        n = i
        x = alphas[:i]
        med = np.median(x)
        if med <= 0:
            break
        se = np.std(x, ddof=1) / np.sqrt(i) / med
        if se < tau / 2:
            break
    return n


def evaluate(g: pd.DataFrame, q: pd.DataFrame, tau: float) -> pd.DataFrame:
    rows = []
    errs = {k: pd.Series(dtype=float) for k in range(1, N_MAX + 1)}
    for gk, gg in q.groupby("gkey"):
        gg = gg.sort_values("order")
        a = gg["alpha_raw"].to_numpy()
        if len(a) < 5:
            continue
        full = float(np.median(a))
        if full <= 0:
            continue
        # 固定发数
        for k in range(1, N_MAX + 1):
            if k <= len(a):
                errs[k].loc[gk] = abs(np.median(a[:k]) / full - 1)
        # CV 停止
        n_cv = cv_rule(a, tau)
        rows.append({"gkey": gk, "n_cv": n_cv,
                     "err_cv": abs(np.median(a[:n_cv]) / full - 1)})
    R = pd.DataFrame(rows)
    out = []
    for k in range(1, N_MAX + 1):
        e = errs[k].dropna()
        if e.empty:
            continue
        out.append({"strategy": f"fixed_{k}", "tau": tau, "mean_n": float(k),
                    "false_accept": float((e > tau).mean()),
                    "n_groups": int(e.size)})
    if not R.empty:
        out.append({"strategy": "cv_rule", "tau": tau, "mean_n": float(R.n_cv.mean()),
                    "false_accept": float((R.err_cv > tau).mean()),
                    "n_groups": int(R.shape[0])})
    return pd.DataFrame(out)


def main():
    q = clean_shots()
    g = group_table(q)
    sp = split_groups(g)
    sp.to_csv(C.DATASET / "group_split.csv", index=False, encoding="utf-8-sig")

    res = []
    for tau in TAU_LIST:
        res.append(evaluate(g, q, tau))
    R = pd.concat(res, ignore_index=True)
    R.to_csv(C.DATASET / "stopping_baselines.csv", index=False, encoding="utf-8-sig")

    print("测量组（有效≥3发）:", len(g), " 其中≥5发:", int((g.n >= 5).sum()))
    print("划分:", sp.split.value_counts().to_dict())
    print()
    for tau in TAU_LIST:
        print(f"== 目标精度 {tau*100:.1f}% ==")
        print(R[R.tau == tau][["strategy", "mean_n", "false_accept"]].to_string(index=False))
        print()
    return g, q, R


if __name__ == "__main__":
    main()
