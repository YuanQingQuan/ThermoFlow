"""Regenerate every numeric table used by the V25 manuscript.

Inputs:
  data/benchmarks/v25_full_benchmark.json   (frozen, DOI-clustered results)
  data/probes_v25/v25_points_*.parquet      (point-level predictions)

The tables are written twice: machine-readable CSV and a Markdown rendering
for direct comparison with the manuscript.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import config
from .metrics import score

sys.path.insert(0, str(config.ROOT / "code" / "v25"))

BENCH = config.DATA / "benchmarks" / "v25_full_benchmark.json"
CANON = config.DATA / "benchmarks" / "canonical_audit.json"


def _load():
    return json.loads(BENCH.read_text(encoding="utf-8"))


def _fmt(v, nd=4):
    if v is None:
        return "—"
    try:
        v = float(v)
    except Exception:
        return str(v)
    if not np.isfinite(v):
        return "—"
    return f"{v:+.{nd}f}" if abs(v) < 10 else f"{v:.{nd}f}"


def table1(bench: dict, canon: dict) -> pd.DataFrame:
    z, pr = bench["zero_shot"], bench["probes"]
    rows = []

    def add(label, zkey, pkey, n_curves, local=False):
        zz = z[zkey]
        row = dict(
            cohort=label,
            n_curves=n_curves,
            zero_shot_cold_slope=zz["cold_slope"]["R2"],
            zero_shot_pure_slope=zz["pure_slope_v21"]["R2"],
            zero_shot_v25=zz["v25_full"]["R2"],
            zero_shot_v25_lo=zz["v25_full"]["ci_lo"],
            zero_shot_v25_hi=zz["v25_full"]["ci_hi"],
            zero_shot_fail50_pct=zz["v25_full"]["fail50"],
            zero_shot_MedAPE=zz["v25_full"]["MedAPE"],
            two_probe_pure_pchip=pr[pkey]["2p"]["pure_pchip"]["R2"],
            two_probe_v25_mix=pr[pkey]["2p"]["v25_mix"]["R2"],
            two_probe_v25_lo=pr[pkey]["2p"]["v25_mix"]["ci_lo"] if "ci_lo" in pr[pkey]["2p"]["v25_mix"] else np.nan,
            two_probe_v25_hi=pr[pkey]["2p"]["v25_mix"]["ci_hi"] if "ci_hi" in pr[pkey]["2p"]["v25_mix"] else np.nan,
            two_probe_MedAPE=pr[pkey]["2p"]["v25_mix"]["MedAPE"],
            gain=pr[pkey]["2p"]["gain_over_pchip"],
            coverage_pts=pr[pkey]["2p"]["coverage_pts"],
            n_points_2p=pr[pkey]["2p"]["n_pts"],
            n_curves_2p=pr[pkey]["2p"]["n_curves"],
        )
        rows.append(row)

    add("Unseen publications", "oot_strict_clean", "oot_strict_clean", 2153)
    add("External pooled clean", "external_clean", "external_clean", 1506)
    add("  Starrydata2 holdout", "ext_starry_clean", "ext_starry_clean", 1054)
    add("  6 held-out training libraries", "ext_seen6_clean", "ext_seen6_clean", 210)
    add("  10 newly curated databases", "ext_new10_clean", "ext_new10_clean", 242)
    add("Non-Umklapp holdout", "anomaly_holdout", "anomaly_holdout", 78)
    add("In-house LFA-467", "local_all", "local_all", 160)

    l23 = z["local_2023plus"]
    rows.append(dict(
        cohort="  LFA-467 chronological 2023+",
        n_curves=64,
        zero_shot_cold_slope=np.nan,
        zero_shot_pure_slope=l23["pure_slope_v21"]["R2"],
        zero_shot_v25=l23["v25_full"]["R2"],
        zero_shot_v25_lo=np.nan,
        zero_shot_v25_hi=np.nan,
        zero_shot_fail50_pct=np.nan,
        zero_shot_MedAPE=l23["v25_full"]["MedAPE"],
        two_probe_pure_pchip=np.nan,
        two_probe_v25_mix=np.nan,
        two_probe_v25_lo=np.nan,
        two_probe_v25_hi=np.nan,
        two_probe_MedAPE=np.nan,
        gain=np.nan,
        coverage_pts=np.nan,
        n_points_2p=np.nan,
        n_curves_2p=np.nan,
    ))
    return pd.DataFrame(rows)


def third_party(bench: dict, canon: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    from run_v25_fig6_fig7c import run_fig6a_third_party  # noqa: E402

    ext = pd.read_parquet(config.PROBES_V25 / "v25_points_external_clean.parquet")
    per_db = json.loads((config.DATA / "benchmarks/v25_fig6_fig7c_results.json").read_text(encoding="utf8"))["fig6a_third_party_16"]
    rows = []
    for src, rec in per_db.items():
        rows.append(dict(source=src, **rec))
    df = pd.DataFrame(rows).sort_values("n_curves", ascending=False).reset_index(drop=True)

    # Merge the independent provenance audit when it has been generated.
    prov_path = config.AUDIT / "third_party_provenance.csv"
    if prov_path.exists():
        prov = pd.read_csv(prov_path)
        df = df.merge(prov[["source", "n_near_duplicates", "shared_doi_with_other_source"]],
                      on="source", how="left")
    else:
        df["n_near_duplicates"] = 0
        df["shared_doi_with_other_source"] = False
    df["n_near_duplicates"] = df["n_near_duplicates"].fillna(0).astype(int)
    df["shared_doi_with_other_source"] = df["shared_doi_with_other_source"].fillna(False).astype(bool)

    # Provenance metadata from the frozen canonical audit.
    df["declared_group"] = np.where(df.source.isin(
        {"KRICT_ESTM", "teMatDb_v1.1.6", "sysTEm_This Work", "UCSB_MRL",
         "sysTEm_Extended MRL", "sysTEm_ESTM"}), "seen_6_libs",
        np.where(df.source.str.startswith("Starrydata2"), "starry_holdout", "new_10_dbs"))
    pooled = []
    for tier in ["seen_6_libs", "new_10_dbs"]:
        d = df[df.declared_group == tier]
        key = "ext_seen6_clean" if tier.startswith("seen") else "ext_new10_clean"
        strict = bench["probes"][key]["2p"]
        pooled.append(dict(
            tier=tier,
            sources=len(d),
            n_curves=int(d.n_curves.sum()),
            r2_0p=float(np.average(d.r2_0p, weights=d.n_curves)),
            r2_1p=float(np.average(d.r2_1p, weights=d.n_curves)),
            r2_2p=strict["v25_mix"]["R2"],
            pchip_2p=strict["pure_pchip"]["R2"],
            source="0p/1p curve-weighted source means, 2p pooled query scores",
        ))
    # Starrydata2 holdout is a separate, much larger cohort; take its frozen
    # DOI-clustered values from the benchmark rather than averaging per-source.
    z = bench["zero_shot"]["ext_starry_clean"]
    p = bench["probes"]["ext_starry_clean"]["2p"]
    pooled.append(dict(
        tier="starry_holdout", sources=1, n_curves=1054,
        r2_0p=z["v25_full"]["R2"], r2_1p=np.nan, r2_2p=p["v25_mix"]["R2"],
        pchip_2p=p["pure_pchip"]["R2"],
        source="benchmark DOI-clustered",
    ))
    pooled_df = pd.DataFrame(pooled)
    return df, pooled_df


def uncertainty(bench: dict) -> pd.DataFrame:
    rows = []
    for cohort, rec in bench["uncertainty"].items():
        rows.append(dict(cohort=cohort, **rec))
    return pd.DataFrame(rows)


def ablations(bench: dict) -> pd.DataFrame:
    rows = []
    for cohort, rec in bench["ablations"].items():
        full = rec["v25_full_R2"]
        for name in ["mlp_no_basis", "mlp_generic_poly", "gbdt_no_basis", "v25_basis_only"]:
            r = rec[name]
            rows.append(dict(
                cohort=cohort, model=name, baseline_R2=r["baseline_R2"],
                full_R2=full, diff=r["diff"], ci_lo=r["ci_lo"], ci_hi=r["ci_hi"],
                p_two_sided=r["p_two_sided"], p_holm=r["p_holm"], n_clusters=r["n_clusters"],
            ))
    return pd.DataFrame(rows)


def basis_audit(bench: dict) -> pd.DataFrame:
    df = pd.DataFrame(bench["basis_audit"]["bases"])
    df["max_abs_corr_all_bases"] = bench["basis_audit"]["max_abs_corr"]
    return df


def failure_table(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def negative_results(bench: dict, per_source: pd.DataFrame) -> pd.DataFrame:
    rows = []
    # External no-basis GBDT beats V25.
    a = bench["ablations"]["external_clean"]["gbdt_no_basis"]
    rows.append(dict(kind="ablation", cohort="external_clean",
                     comparison="no-basis GBDT - V25", value=a["diff"],
                     note=f"Holm p={a['p_holm']:.3f}"))
    # New-database performance is weak in absolute terms.
    z = bench["zero_shot"]["ext_new10_clean"]["v25_full"]
    rows.append(dict(kind="absolute", cohort="ext_new10_clean", comparison="V25 R2",
                     value=z["R2"], note=f"95% CI [{z['ci_lo']:.3f}, {z['ci_hi']:.3f}]"))
    l23 = bench["zero_shot"]["local_2023plus"]["v25_full"]
    rows.append(dict(kind="absolute", cohort="local_2023plus", comparison="V25 R2",
                     value=l23["R2"], note=f"95% CI [{l23['ci_lo']:.3f}, {l23['ci_hi']:.3f}]"))
    # Per-database failures in the 10 newly curated databases.  Use the same
    # frozen point-prediction aggregation as third_party_per_source.csv so the
    # two tables cannot disagree.
    for _, rec in per_source[per_source.declared_group == "new_10_dbs"].iterrows():
        rows.append(dict(kind="per_database", cohort=rec.source, comparison="V25 R2",
                         value=rec.r2_0p,
                         note=f"MedAPE={rec.medape_0p:.2f}%"))
    return pd.DataFrame(rows)


def write_markdown(t1: pd.DataFrame, tp: pd.DataFrame, pooled: pd.DataFrame,
                   unc: pd.DataFrame, abl: pd.DataFrame, basis: pd.DataFrame,
                   neg: pd.DataFrame):
    lines = []
    lines.append("# V25 numerical tables (generated)\n")
    lines.append("All values are regenerated from `data/benchmarks/v25_full_benchmark.json` "
                 "and the frozen point predictions in `data/probes_v25/`.\n")
    lines.append("## Table 1. Strict thermal-only evaluation\n")
    lines.append("| Cohort | n curves | Cold slope | PureSlope | V25 (95% CI) | 2p pure PCHIP | 2p V25+PCHIP/GP (95% CI) | Gain | Cov. |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for _, r in t1.iterrows():
        ci = "—" if not np.isfinite(r.zero_shot_v25_lo) else f"[{r.zero_shot_v25_lo:+.3f}, {r.zero_shot_v25_hi:+.3f}]"
        ci2 = "—" if not np.isfinite(r.two_probe_v25_lo) else f"[{r.two_probe_v25_lo:+.3f}, {r.two_probe_v25_hi:+.3f}]"
        cov = "—" if not np.isfinite(r.coverage_pts) else f"{100*r.coverage_pts:.1f}%"
        lines.append(f"| {r.cohort} | {r.n_curves:,} | {_fmt(r.zero_shot_cold_slope)} | "
                     f"{_fmt(r.zero_shot_pure_slope)} | {_fmt(r.zero_shot_v25)} {ci} | "
                     f"{_fmt(r.two_probe_pure_pchip)} | {_fmt(r.two_probe_v25_mix)} {ci2} | "
                     f"{_fmt(r.gain)} | {cov} |")
    lines.append("\n## Third-party libraries\n")
    lines.append("| Source | Group | Curves | 0p | 1p | 2p | Pure PCHIP 2p | Near-dup. | Shared DOI |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for _, r in tp.iterrows():
        lines.append(f"| {r.source} | {r.declared_group} | {r.n_curves} | {_fmt(r.r2_0p)} | "
                     f"{_fmt(r.r2_1p)} | {_fmt(r.r2_2p)} | {_fmt(r.pchip_2p)} | "
                     f"{r.n_near_duplicates} | {'yes' if r.shared_doi_with_other_source else 'no'} |")
    lines.append("\n## 90% interval calibration\n")
    lines.append("| Cohort | Coverage | Median half-width | rho(epistemic) | rho(OOD) | OOD DOI AUC | Anchor error |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for _, r in unc.iterrows():
        lines.append(f"| {r.cohort} | {r.cov90_pct:.2f}% | {r.med_hw_log:.3f} | "
                     f"{r.rho_ep:.3f} | {r.rho_ood:.3f} | {r.ood_doi_auc:.3f} | {r.max_anchor_err:.1e} |")
    lines.append("\n## Ablations (DOI-clustered paired bootstrap, Holm-corrected)\n")
    lines.append("| Cohort | Model | Baseline R2 | V25 R2 | Diff | 95% CI | p (raw) | p (Holm) |")
    lines.append("|---|---|---:|---:|---:|---|---:|---:|")
    for _, r in abl.iterrows():
        lines.append(f"| {r.cohort} | {r.model} | {r.baseline_R2:+.4f} | {r.full_R2:+.4f} | "
                     f"{r['diff']:+.4f} | [{r.ci_lo:+.4f}, {r.ci_hi:+.4f}] | {r.p_two_sided:.3f} | {r.p_holm:.3f} |")
    lines.append("\n## Basis activity\n")
    lines.append("| Basis | Active % | Share % |")
    lines.append("|---|---:|---:|")
    for _, r in basis.iterrows():
        lines.append(f"| {r.basis} | {r.active_pct:.2f} | {r.share_pct:.2f} |")
    lines.append(f"\nMaximum absolute pairwise correlation across the 10 basis channels: "
                 f"**{basis.max_abs_corr_all_bases.iloc[0]:.3f}**. The manuscript explicitly "
                 "reports that `recip_t` and `alloy_sat` share the same high-temperature "
                 "functional form, so the effective high-T rank is 9, not 10.\n")
    lines.append("## Negative and boundary results (do not omit from the paper)\n")
    lines.append("| Kind | Cohort | Comparison | Value | Note |")
    lines.append("|---|---|---|---:|---|")
    for _, r in neg.iterrows():
        lines.append(f"| {r.kind} | {r.cohort} | {r.comparison} | {r.value:+.4f} | {r.note} |")
    lines.append("\n## Fig. 1 corpus statistics\n")
    lines.append("* `fig1_stats.csv` (curve/point/source counts, 250-375 K overlap window, >15 W/mK upturn audit)\n")
    lines.append("\n## Supplementary tables (S2-S23)\n")
    lines.append("Rendered by `release.paper_tables.py` from the frozen benchmark, "
                 "archive, BTE, and blind JSONs.  See `docs/PAPER_RELEASE_MAP.md` "
                 "for the exact/frozen/archival status of each table.\n")
    for p in sorted(config.TABLES.glob("table_s*.csv")):
        lines.append(f"* `{p.name}`")
    (config.TABLES / "TABLES.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    config.TABLES.mkdir(parents=True, exist_ok=True)
    bench = _load()
    canon = json.loads(CANON.read_text(encoding="utf-8"))

    t1 = table1(bench, canon)
    tp, pooled = third_party(bench, canon)
    unc = uncertainty(bench)
    abl = ablations(bench)
    basis = basis_audit(bench)
    fail = failure_table(config.DATA / "benchmarks" / "v25_failure_thresholds.csv")
    neg = negative_results(bench, tp)

    t1.to_csv(config.TABLES / "table1_v25.csv", index=False)
    neg.to_csv(config.TABLES / "negative_results.csv", index=False)
    tp.to_csv(config.TABLES / "third_party_per_source.csv", index=False)
    pooled.to_csv(config.TABLES / "third_party_pooled.csv", index=False)
    unc.to_csv(config.TABLES / "uncertainty_calibration.csv", index=False)
    abl.to_csv(config.TABLES / "ablations.csv", index=False)
    basis.to_csv(config.TABLES / "basis_activity.csv", index=False)
    fail.to_csv(config.TABLES / "failure_thresholds.csv", index=False)
    write_markdown(t1, tp, pooled, unc, abl, basis, neg)

    # Consistency check against the frozen point tables.
    checks = []
    for cohort, fname, zkey in [
        ("unseen", "v25_points_oot_strict_clean.parquet", "oot_strict_clean"),
        ("external", "v25_points_external_clean.parquet", "external_clean"),
        ("local", "v25_points_local_all.parquet", "local_all"),
    ]:
        d = pd.read_parquet(config.PROBES_V25 / fname)
        s = score(d.truth.to_numpy(), d.anchor.to_numpy(), d.pred.to_numpy())
        checks.append(dict(cohort=cohort, from_points=s["R2_delta"],
                           from_benchmark=bench["zero_shot"][zkey]["v25_full"]["R2"],
                           abs_diff=abs(s["R2_delta"] - bench["zero_shot"][zkey]["v25_full"]["R2"])))
    pd.DataFrame(checks).to_csv(config.TABLES / "consistency_checks.csv", index=False)
    print(pd.DataFrame(checks).to_string(index=False))
    print("wrote tables to", config.TABLES)


if __name__ == "__main__":
    main()
