"""Canonical zero-leakage audit & exact baseline benchmark for V25 upgrade.

1. Single canonical DOI normalizer + unified SHA-256 curve fingerprint across all splits.
2. Identifies exact overlaps (DOI + fingerprint) between train/val and external/oot_strict.
3. Splits 16 third-party repositories into:
   - 6 held-out subsets of training libraries
   - 10 truly new non-training databases
4. Evaluates exact analytical baselines (1/T, Constant, Clipped Cold-Slope ±1.8,
   Damped Cold-Slope) and frozen V21 (strict thermal-only) across all cohorts + local 2023+.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
import unicodedata
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

from pulse_therm.learning.curve_training import public_tasks
from pulse_therm.learning.evaluate_curve_study import local_reference, pad, score
from pulse_therm.learning.evaluate_transport_v23 import thermal, y_ref
from pulse_therm.learning.phys_ai_v20 import extract_causal_anchor_stats
from pulse_therm.learning.transport_v23_data import FROZEN, V21

OUT_DIR = ROOT / "outputs/v25"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEEN_6_LIBS = {
    "KRICT_ESTM",
    "teMatDb_v1.1.6",
    "sysTEm_This Work",
    "UCSB_MRL",
    "sysTEm_Extended MRL",
    "sysTEm_ESTM",
}

NEW_10_DBS = {
    "Tetrahedrite_2025",
    "HH_2026_Z23333947",
    "FeAlloy_Z3962827",
    "Y2Te3_2024_Z13493255",
    "MgFeO_Z17284226",
    "CarbonTE_Z7528939",
    "CeCoAl4_Z8112877",
    "FeNiSi_Z17184617",
    "SrTiO3_Dryad4s6mn56",
    "Bi2Te3_2021_Z6961777",
}

# Known ref-tag -> canonical DOI mappings surfaced by audit
REF_DOI_MAP = {
    "ref:tet_balaz": "10.1016/j.jeurceramsoc.2020.01.023",
}


def canon_doi(raw) -> str:
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return ""
    s = unicodedata.normalize("NFKC", str(raw)).strip().lower()
    if not s or s in {"nan", "none", ""}:
        return ""
    for pref, mapped in REF_DOI_MAP.items():
        if s.startswith(pref):
            return mapped
    s = re.sub(r"^https?://(dx\.)?doi\.org/", "", s)
    s = re.sub(r"^doi:\s*", "", s)
    s = re.sub(r"[?#].*$", "", s)
    s = re.sub(r"/abstract/?$", "", s)
    s = re.sub(r"\.ch\d+$", "", s)
    s = s.rstrip(".,;/) ")
    return s


def unified_fingerprint(row) -> str:
    ch = str(row.get("channel", "kappa")).strip().lower()
    T = np.asarray(row["tk"], dtype="float64")
    y = np.asarray(row["y"], dtype="float64")
    order = np.argsort(T)
    T = np.round(T[order], 2)
    y = np.round(np.log(np.maximum(y[order], 1e-12)), 4)
    payload = ch + "|" + ",".join(f"{t:.2f}:{v:.4f}" for t, v in zip(T, y))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def analytical_preds(tasks: dict) -> dict[str, np.ndarray]:
    st = extract_causal_anchor_stats(tasks)
    y1 = st["y1"]
    dln = st["dlnT_1q"]
    s_clip = st["s_cold_clip"]
    return {
        "invT": y1 - dln,  # fixed beta=1: kappa ~ 1/T
        "const": y1.copy(),  # constant anchor
        "cold_slope": y1 + s_clip * dln,  # unified clipped cold-slope (±1.8)
        "damped_slope": y1 + s_clip * dln / (1.0 + 0.25 * np.abs(dln)),
    }


def eval_predictions(y_true, y_anchor, preds_dict, curve_ids, Tq):
    out = {}
    for name, pred in preds_dict.items():
        s = score(y_true, y_anchor, pred)
        # Severe failure rate (>50% relative error at T_max per curve)
        df_tmp = pd.DataFrame({
            "cid": curve_ids,
            "Tq": Tq,
            "rel_err": np.abs(np.exp(pred) - np.exp(y_true)) / np.maximum(np.exp(y_true), 1e-12),
        })
        idx_max = df_tmp.groupby("cid")["Tq"].idxmax()
        tmax_err = df_tmp.loc[idx_max, "rel_err"].to_numpy()
        out[name] = {
            "R2_delta": float(s["R2_delta"]),
            "MedAPE_pct": float(s["MedAPE_pct"]),
            "RMSE": float(np.sqrt(np.mean((pred - y_true) ** 2))),
            "n_curves": int(len(tmax_err)),
            "fail_25_pct": float(np.mean(tmax_err > 0.25) * 100.0),
            "fail_50_pct": float(np.mean(tmax_err > 0.50) * 100.0),
            "fail_75_pct": float(np.mean(tmax_err > 0.75) * 100.0),
            "fail_50_count": int(np.sum(tmax_err > 0.50)),
        }
    return out


def main():
    print("Loading frozen parquets...")
    df_tr = pd.read_parquet(FROZEN["train"])
    df_va = pd.read_parquet(FROZEN["val"])
    df_oot = pd.read_parquet(FROZEN["oot_strict"])
    df_ext = pd.read_parquet(FROZEN["external"])
    df_ano = pd.read_parquet(FROZEN["anomaly_holdout"])

    for d in (df_tr, df_va, df_oot, df_ext, df_ano):
        d["doi_canon"] = d["doi"].map(canon_doi)
        d["fp_v25"] = [unified_fingerprint(r) for _, r in d.iterrows()]

    tr_dois = set(df_tr["doi_canon"]) - {""}
    va_dois = set(df_va["doi_canon"]) - {""}
    trva_dois = tr_dois | va_dois
    trva_fps = set(df_tr["fp_v25"]) | set(df_va["fp_v25"])

    # Audit overlaps in oot_strict and external
    oot_doi_ov = df_oot["doi_canon"].isin(trva_dois)
    oot_fp_ov = df_oot["fp_v25"].isin(trva_fps)
    ext_doi_ov = df_ext["doi_canon"].isin(trva_dois)
    ext_fp_ov = df_ext["fp_v25"].isin(trva_fps)
    ext_ref_only = df_ext["doi_canon"].str.startswith("ref:") | (df_ext["doi_canon"] == "")

    print(f"OOT overlaps: doi={int(oot_doi_ov.sum())}, fp={int(oot_fp_ov.sum())}")
    print(
        f"EXT overlaps: doi={int(ext_doi_ov.sum())}, fp={int(ext_fp_ov.sum())}, "
        f"union={int((ext_doi_ov | ext_fp_ov).sum())}, ref_or_empty={int(ext_ref_only.sum())}"
    )

    # Show external sources and overlap counts
    df_ext["overlap_trva"] = ext_doi_ov | ext_fp_ov
    df_ext["ext_group"] = np.where(
        df_ext["source"].isin(NEW_10_DBS),
        "new_10_dbs",
        np.where(df_ext["source"].isin(SEEN_6_LIBS), "seen_6_libs", "starry_holdout"),
    )
    print("\nExternal group counts (total / overlap / clean):")
    for grp, g in df_ext.groupby("ext_group"):
        print(f"  {grp:16s}: total={len(g):4d}, overlap={int(g['overlap_trva'].sum()):3d}, clean={int((~g['overlap_trva']).sum()):4d}")

    df_ext_clean = df_ext[~df_ext["overlap_trva"]].copy()
    df_oot_clean = df_oot[~(oot_doi_ov | oot_fp_ov)].copy()

    # Save clean record_uids for V25 training & evaluation
    clean_manifest = {
        "oot_overlap_count": int((oot_doi_ov | oot_fp_ov).sum()),
        "ext_overlap_count": int((ext_doi_ov | ext_fp_ov).sum()),
        "ext_doi_overlap_count": int(ext_doi_ov.sum()),
        "ext_fp_overlap_count": int(ext_fp_ov.sum()),
        "ext_ref_only_count": int(ext_ref_only.sum()),
        "ext_overlap_uids": df_ext.loc[df_ext["overlap_trva"], "record_uid"].astype(str).tolist(),
        "ext_group_counts": df_ext.groupby("ext_group").size().to_dict(),
        "ext_clean_group_counts": df_ext_clean.groupby("ext_group").size().to_dict(),
    }

    # Evaluate V21 & analytical baselines on every clean cohort
    print("\nLoading frozen V21 model for baseline comparison...")
    v21 = joblib.load(V21)["model"]

    cohorts = {
        "oot_strict_clean": public_tasks(df_oot_clean, min_query=323.15, min_anchor=250.0),
        "external_clean": public_tasks(df_ext_clean),
        "ext_starry_clean": public_tasks(df_ext_clean[df_ext_clean["ext_group"] == "starry_holdout"]),
        "ext_seen6_clean": public_tasks(df_ext_clean[df_ext_clean["ext_group"] == "seen_6_libs"]),
        "ext_new10_clean": public_tasks(df_ext_clean[df_ext_clean["ext_group"] == "new_10_dbs"]),
        "anomaly_holdout": public_tasks(df_ano),
        "local_all": local_reference(),
    }

    results = {}
    for cname, (tasks, c) in cohorts.items():
        t_th = thermal(tasks)
        preds = analytical_preds(t_th)
        preds["v21_thermal"] = np.asarray(v21.explain(t_th)["logalpha"], dtype="float64")
        y_true = np.asarray(t_th["target"], dtype="float64")
        y_anc = np.asarray(t_th["support_logalpha"][:, 1], dtype="float64")
        cids = np.asarray(t_th.get("mids", np.arange(len(y_true))), dtype=object)
        Tq = np.asarray(t_th["query_T"], dtype="float64") + 273.15
        res = eval_predictions(y_true, y_anc, preds, cids, Tq)
        results[cname] = res
        print(
            f"\n[{cname}] n_pts={len(y_true)}, n_curves={res['v21_thermal']['n_curves']}\n"
            f"  1/T={res['invT']['R2_delta']:+.4f} (fail50={res['invT']['fail_50_pct']:.2f}%) | "
            f"Const={res['const']['R2_delta']:+.4f} (fail50={res['const']['fail_50_pct']:.2f}%) | "
            f"ColdSlope={res['cold_slope']['R2_delta']:+.4f} (fail50={res['cold_slope']['fail_50_pct']:.2f}%) | "
            f"DampedSlope={res['damped_slope']['R2_delta']:+.4f} | "
            f"V21={res['v21_thermal']['R2_delta']:+.4f} (fail50={res['v21_thermal']['fail_50_pct']:.2f}%)"
        )

    # Also inspect per-database on NEW_10_DBS
    print("\n=== Per-database breakdown on 10 truly new DBs (clean) ===")
    new10_per_db = {}
    for src in sorted(NEW_10_DBS):
        sub = df_ext_clean[df_ext_clean["source"] == src]
        if len(sub) == 0:
            continue
        tasks, _ = public_tasks(sub)
        if len(tasks["target"]) == 0:
            continue
        t_th = thermal(tasks)
        preds = analytical_preds(t_th)
        preds["v21_thermal"] = np.asarray(v21.explain(t_th)["logalpha"], dtype="float64")
        y_true = np.asarray(t_th["target"], dtype="float64")
        y_anc = np.asarray(t_th["support_logalpha"][:, 1], dtype="float64")
        cids = np.asarray(t_th.get("mids", np.arange(len(y_true))), dtype=object)
        Tq = np.asarray(t_th["query_T"], dtype="float64") + 273.15
        res = eval_predictions(y_true, y_anc, preds, cids, Tq)
        new10_per_db[src] = res
        print(
            f"  {src:22s} curves={res['v21_thermal']['n_curves']:3d} pts={len(y_true):4d} | "
            f"1/T={res['invT']['R2_delta']:+.3f} Const={res['const']['R2_delta']:+.3f} "
            f"Cold={res['cold_slope']['R2_delta']:+.3f} Damp={res['damped_slope']['R2_delta']:+.3f} "
            f"V21={res['v21_thermal']['R2_delta']:+.3f}"
        )

    payload = {
        "manifest": clean_manifest,
        "cohorts": results,
        "new10_per_db": new10_per_db,
    }
    (OUT_DIR / "canonical_audit.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved {OUT_DIR / 'canonical_audit.json'}")


if __name__ == "__main__":
    main()
