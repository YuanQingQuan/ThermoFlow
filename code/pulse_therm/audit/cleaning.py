"""数据清洗审计 v2：把此前遗漏的污染源逐条量化，给出可复现的清洗级联。

输出：
  dataset/clean_shots_v2.parquet   每条 shot 的处置与不确定度分解
  reports/data_cleaning_audit.md   清洗级联与影响评估
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from pulse_therm import config as C

INPLANE_PAT = r"plane|in-plane|inplane|面内"


def _decimals(d: float) -> int:
    """厚度的有效录入位数（按 0.1/0.01/0.001 是否整除判断）。"""
    if not np.isfinite(d):
        return 0
    for k, tol in ((1, 1e-6), (2, 1e-6), (3, 1e-4)):
        if np.isclose(d * 10 ** k, round(d * 10 ** k), atol=tol):
            return k
    return 4


def unified_shot_qc_mask(
    d: pd.DataFrame,
    max_rel_err: float = 0.05,
    min_snr_db: float | None = 35.0,
    exclude_pulse_trunc: bool = True,
    exclude_trigger_spike: bool = True,
    exclude_baseline_step: bool = True,
    exclude_multipulse: bool = True,
    exclude_no_plateau: bool = True,
    exclude_cloaked: bool = True,
    exclude_window_mix: bool = True,
    exclude_multilayer: bool = True,
    exclude_inplane: bool = True,
) -> pd.Series:
    """Single canonical shot-level physical QC mask with dimensionless relative fit error."""
    alpha = pd.to_numeric(d["alpha_raw"], errors="coerce")
    err = pd.to_numeric(d["error_raw"], errors="coerce")
    rel_err = err / np.maximum(alpha, 1e-9)
    mask = (
        (d["resp_unit"] == "ms")
        & (~d["flag_invalid"].fillna(True))
        & (~d["flag_window_short"].fillna(False))
        & (~d["saturated"].fillna(False))
        & (~d["t_half_stored"].isna())
        & alpha.notna() & (alpha > 0.05) & (alpha < 2000.0)
        & err.notna() & (err >= 0.0) & (rel_err <= float(max_rel_err))
    )
    if exclude_multilayer and "ex_multilayer" in d.columns:
        mask = mask & (~d["ex_multilayer"].fillna(False))
    elif exclude_multilayer and "n_layers" in d.columns:
        mask = mask & (d["n_layers"].fillna(1).astype(int) <= 1)
    if exclude_inplane and "ex_inplane" in d.columns:
        mask = mask & (~d["ex_inplane"].fillna(False))
    if exclude_window_mix and "ex_window_mix" in d.columns:
        mask = mask & (~d["ex_window_mix"].fillna(False))
    if exclude_pulse_trunc:
        for col in ("ex_pulse_trunc", "flag_pulse_trunc"):
            if col in d.columns:
                mask = mask & (~d[col].fillna(False).astype(bool))
    if exclude_trigger_spike and "flag_trigger_spike" in d.columns:
        mask = mask & (~d["flag_trigger_spike"].fillna(False))
    if exclude_baseline_step and "flag_baseline_step" in d.columns:
        mask = mask & (~d["flag_baseline_step"].fillna(False))
    if exclude_multipulse and "multipulse" in d.columns:
        mask = mask & (~d["multipulse"].fillna(False))
    if exclude_no_plateau and "no_plateau" in d.columns:
        mask = mask & (~d["no_plateau"].fillna(False))
    if exclude_cloaked:
        for col in ("cloaked", "cloaked_m", "ex_cloaked"):
            if col in d.columns:
                mask = mask & (~d[col].fillna(False).astype(bool))
    if min_snr_db is not None and "snr_db" in d.columns:
        snr = pd.to_numeric(d["snr_db"], errors="coerce")
        mask = mask & snr.notna() & (snr >= float(min_snr_db))
    return mask


def build() -> pd.DataFrame:
    qc = pd.read_parquet(C.SHOT_QC_PARQUET)
    meta_cols = ["shot_id", "ts", "n_layers", "acq_ms", "thickness_mm", "sample_name", "cloaked"]
    meta = pd.read_parquet(C.SHOT_META_PARQUET)[meta_cols]
    d = qc.merge(meta, on="shot_id", how="left", suffixes=("", "_m"))
    d["thickness"] = d["thickness_mm_m"].fillna(d["thickness_mm"])
    if "cloaked_m" in d.columns:
        d["cloaked"] = d["cloaked"].fillna(d["cloaked_m"]).fillna(False).astype(bool)
    elif "cloaked" in d.columns:
        d["cloaked"] = d["cloaked"].fillna(False).astype(bool)
    else:
        d["cloaked"] = False

    # --- 逐条判定 ---
    d["ex_unit"] = d["resp_unit"] != "ms"
    d["ex_curve"] = d["flag_invalid"].fillna(True)
    d["ex_pulse_trunc"] = d["flag_pulse_trunc"].fillna(False)
    d["ex_window"] = d["flag_window_short"].fillna(False)
    d["ex_sat"] = d["saturated"].fillna(False)
    d["ex_pre_rise"] = d["t_half_stored"].isna()
    d["ex_multilayer"] = d["n_layers"].fillna(1).astype(int) > 1
    d["ex_inplane"] = d["sample_name_m"].astype(str).str.contains(INPLANE_PAT, case=False)
    d["ex_cloaked"] = d["cloaked"].fillna(False).astype(bool)
    d["ex_trigger_spike"] = d["flag_trigger_spike"].fillna(False).astype(bool)
    d["ex_baseline_step"] = d["flag_baseline_step"].fillna(False).astype(bool)
    d["ex_multipulse"] = d["multipulse"].fillna(False).astype(bool)
    d["ex_no_plateau"] = d["no_plateau"].fillna(False).astype(bool)
    d["ex_low_snr"] = (~np.isfinite(d["snr_db"])) | (d["snr_db"] < 35.0)

    d["rel_err"] = d["error_raw"] / np.maximum(d["alpha_raw"], 1e-9)
    d["stat_bad"] = (
        d["alpha_raw"].isna()
        | (d["alpha_raw"] <= 0.05)
        | (d["alpha_raw"] >= 2000)
        | d["error_raw"].isna()
        | (d["error_raw"] < 0)
        | (d["rel_err"] > 0.05)
    )

    # 几何不确定度：α ∝ d²，厚度取整到 0.1 mm 时隐含 2×δd/d
    dec = d["thickness"].map(_decimals)
    delta = dec.map(lambda k: 0.5 * 10 ** (-k) if k else np.nan)
    d["thickness_decimals"] = dec
    d["alpha_unc_thickness"] = 2 * delta / d["thickness"]

    # 组内采集窗一致性
    d["gkey"] = d["mment_id"].astype(str) + "|" + d["tempstep_id"].astype(str)
    n_acq = d.groupby("gkey")["acq_ms"].transform("nunique")
    d["ex_window_mix"] = n_acq > 1

    d["usable_relaxed"] = ~(d["ex_unit"] | d["ex_curve"] | d["ex_window"] | d["ex_sat"]
                            | d["ex_pre_rise"] | d["ex_multilayer"] | d["ex_inplane"]
                            | d["stat_bad"] | d["ex_window_mix"])
    d["usable"] = unified_shot_qc_mask(d)
    return d


def cascade(d: pd.DataFrame) -> pd.DataFrame:
    steps = [
        ("全部 shot", pd.Series(True, index=d.index)),
        ("− 单位未定/未知", ~d["ex_unit"]),
        ("− 曲线无效(无法求 t½)", ~d["ex_curve"]),
        ("− 窗口不足", ~d["ex_window"]),
        ("− 饱和", ~d["ex_sat"]),
        ("− 触发前已过半数", ~d["ex_pre_rise"]),
        ("− 多层样品", ~d["ex_multilayer"]),
        ("− 面内测量", ~d["ex_inplane"]),
        ("− α/相对误差>5%越界", ~d["stat_bad"]),
        ("− 组内采集窗混杂", ~d["ex_window_mix"]),
        ("− 脉冲截断/触发尖峰/异常屏蔽", ~(d["ex_pulse_trunc"] | d["ex_trigger_spike"] | d["ex_cloaked"])),
        ("− 基线台阶/多脉冲/无平台", ~(d["ex_baseline_step"] | d["ex_multipulse"] | d["ex_no_plateau"])),
        ("− 低信噪比(SNR<35 dB)", ~d["ex_low_snr"]),
    ]
    mask = pd.Series(True, index=d.index)
    rows = []
    for name, cond in steps:
        mask = mask & cond
        rows.append({"步骤": name, "剩余 shot": int(mask.sum()),
                     "占比": round(100 * mask.mean(), 1)})
    return pd.DataFrame(rows)


def main():
    d = build()
    cas = cascade(d)
    d.to_parquet(C.DATASET / "clean_shots_v2.parquet", index=False)

    # 影响：用 v2 重算停止策略
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from pulse_therm.analysis.stopping import cv_rule

    s = d[d["usable"]].copy()
    N, FA = [], []
    for _, g in s.groupby("gkey"):
        a = g.sort_values("ts")["alpha_raw"].to_numpy()
        if len(a) < 5:
            continue
        full = np.median(a)
        n = cv_rule(a, 0.003)
        N.append(n)
        FA.append(abs(np.median(a[:n]) / full - 1) > 0.003)
    print(cas.to_string(index=False))
    print()
    print("v2 干净 shot:", int(d.usable.sum()), " 组数(≥5发):", len(N),
          " 平均发数: %.2f" % np.mean(N), " 错误接受: %.3f" % np.mean(FA))
    print("厚度隐含 α 不确定度中位 %.4f，>2%% 的 shot 占 %.0f%%" % (
        d.alpha_unc_thickness.median(), 100 * (d.alpha_unc_thickness > 0.02).mean()))
    return d, cas


if __name__ == "__main__":
    main()
