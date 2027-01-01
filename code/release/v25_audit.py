"""Independent split/provenance audit for the V25 paper.

Checks:
  * normalized DOI overlap between train/val and every evaluation cohort;
  * unified SHA-256 curve-fingerprint overlap;
  * near-duplicate curves (16-point log-shape match) in external vs train;
  * pairwise normalized-DOI overlap among the 16 third-party sources;
  * per-source provenance tier and clean-count reconciliation.
"""

from __future__ import annotations

import itertools
import json
import sys

import numpy as np
import pandas as pd

from . import config

sys.path.insert(0, str(config.ROOT / "code" / "v25"))

from v25_canonical_audit import canon_doi, unified_fingerprint  # noqa: E402

SEEN = {"KRICT_ESTM", "teMatDb_v1.1.6", "sysTEm_This Work", "UCSB_MRL",
        "sysTEm_Extended MRL", "sysTEm_ESTM"}
NEW = {"Tetrahedrite_2025", "HH_2026_Z23333947", "FeAlloy_Z3962827",
       "Y2Te3_2024_Z13493255", "MgFeO_Z17284226", "CarbonTE_Z7528939",
       "CeCoAl4_Z8112877", "FeNiSi_Z17184617", "SrTiO3_Dryad4s6mn56",
       "Bi2Te3_2021_Z6961777"}


def near_match(t, y, rt, ry, tol_log=0.012, tol_ptp=0.014):
    lo, hi = max(t[0], rt[0]), min(t[-1], rt[-1])
    if hi - lo < 0.8 * max(t[-1] - t[0], rt[-1] - rt[0]):
        return False
    points = np.linspace(lo, hi, 16)
    d = np.interp(points, t, y) - np.interp(points, rt, ry)
    return bool(np.max(np.abs(d)) <= tol_log and np.ptp(d) <= tol_ptp)


def main():
    config.AUDIT.mkdir(parents=True, exist_ok=True)
    frames = {
        "train": pd.read_parquet(config.PUBLIC / "train.parquet"),
        "val": pd.read_parquet(config.PUBLIC / "val.parquet"),
        "unseen": pd.read_parquet(config.PUBLIC / "oot_strict.parquet"),
        "external": pd.read_parquet(config.PUBLIC / "external.parquet"),
        "anomaly_holdout": pd.read_parquet(config.PUBLIC / "anomaly_holdout.parquet"),
    }
    for name, d in frames.items():
        d["doi_canon"] = d["doi"].map(canon_doi)
        d["fp_v25"] = [unified_fingerprint(r) for _, r in d.iterrows()]

    tr = frames["train"]
    va = frames["val"]
    trva_dois = (set(tr.doi_canon) | set(va.doi_canon)) - {""}
    trva_fps = set(tr.fp_v25) | set(va.fp_v25)

    overlap_rows = []
    for name in ["unseen", "external", "anomaly_holdout"]:
        d = frames[name]
        doi_ov = d.doi_canon.isin(trva_dois)
        fp_ov = d.fp_v25.isin(trva_fps)
        overlap_rows.append(dict(
            cohort=name, n_curves=len(d),
            doi_overlap=int(doi_ov.sum()),
            fingerprint_overlap=int(fp_ov.sum()),
            union_overlap=int((doi_ov | fp_ov).sum()),
            ref_or_empty_doi=int((d.doi_canon.str.startswith("ref:") | (d.doi_canon == "")).sum()),
        ))
    overlap = pd.DataFrame(overlap_rows)
    overlap.to_csv(config.AUDIT / "cohort_overlap.csv", index=False)
    print(overlap.to_string(index=False))

    # Reconcile with the frozen canonical audit.
    can = json.loads((config.DATA / "benchmarks" / "canonical_audit.json").read_text(encoding="utf-8"))
    frozen = can["manifest"]
    print("\nFrozen canonical manifest:")
    for k in ["oot_overlap_count", "ext_overlap_count", "ext_doi_overlap_count",
              "ext_fp_overlap_count", "ext_ref_only_count"]:
        print(f"  {k}: {frozen[k]}")

    # Pairwise DOI overlap among third-party sources.
    ext = frames["external"]
    sets = {k: set(v) - {""} for k, v in ext.groupby("source").doi_canon}
    pair_rows = []
    for a, b in itertools.combinations(sorted(sets), 2):
        n = len(sets[a] & sets[b])
        if n:
            pair_rows.append(dict(source_a=a, source_b=b, shared_normalized_dois=n))
    pd.DataFrame(pair_rows).to_csv(config.AUDIT / "source_doi_overlap.csv", index=False)
    print(f"\nSource pairs sharing normalized DOIs: {len(pair_rows)}")

    # Near-duplicate external curves against the training corpus.
    trg = {k: v for k, v in tr.groupby(["channel", "formula_canon"])}
    near = []
    for r in ext.itertuples():
        g = trg.get((r.channel, r.formula_canon))
        if g is None:
            continue
        t = np.asarray(r.tk, float)
        y = np.log(np.asarray(r.y, float))
        ok = np.isfinite(t) & np.isfinite(y)
        t, y = t[ok], y[ok]
        if len(t) < 4:
            continue
        for q in g.itertuples():
            rt = np.asarray(q.tk, float)
            ry = np.log(np.asarray(q.y, float))
            ok = np.isfinite(rt) & np.isfinite(ry)
            rt, ry = rt[ok], ry[ok]
            if len(rt) < 4:
                continue
            if near_match(t, y, rt, ry):
                near.append(dict(source=r.source, external_doi=r.doi,
                                 train_doi=q.doi, formula=r.formula_canon,
                                 channel=r.channel))
                break
    near_df = pd.DataFrame(near, columns=["source", "external_doi", "train_doi", "formula", "channel"])
    near_df.to_csv(config.AUDIT / "near_duplicates_external_vs_train.csv", index=False)
    print(f"Near-duplicate external curves: {len(near_df)}")
    if len(near_df):
        print(near_df.groupby("source").size().to_string())

    # Sensitivity of the external score to the near-duplicate list.
    pts = pd.read_parquet(config.PROBES_V25 / "v25_points_external_clean.parquet")
    nd_dois = set(near_df.external_doi.astype(str)) if len(near_df) else set()
    grp = pts.group.astype(str)
    mask = ~grp.isin(nd_dois)
    new10 = pts.source.isin([
        "Tetrahedrite_2025", "HH_2026_Z23333947", "FeAlloy_Z3962827",
        "Y2Te3_2024_Z13493255", "MgFeO_Z17284226", "CarbonTE_Z7528939",
        "CeCoAl4_Z8112877", "FeNiSi_Z17184617", "SrTiO3_Dryad4s6mn56",
        "Bi2Te3_2021_Z6961777"])

    def r2(d):
        y = d.truth.to_numpy(); a = d.anchor.to_numpy(); p = d.pred.to_numpy()
        dd = y - a
        return float(1 - np.sum((p - y) ** 2) / np.sum((dd - dd.mean()) ** 2))

    sens = pd.DataFrame([
        dict(cohort="external_clean", subset="all", n_curves=int(pts.curve.nunique()), R2=r2(pts)),
        dict(cohort="external_clean", subset="excluding near-duplicates",
             n_curves=int(pts[mask].curve.nunique()), R2=r2(pts[mask])),
        dict(cohort="ext_new10_clean", subset="all", n_curves=int(pts[new10].curve.nunique()), R2=r2(pts[new10])),
        dict(cohort="ext_new10_clean", subset="excluding near-duplicates",
             n_curves=int(pts[new10 & mask].curve.nunique()), R2=r2(pts[new10 & mask])),
    ])
    sens.to_csv(config.AUDIT / "near_duplicate_sensitivity.csv", index=False)
    print("\nNear-duplicate sensitivity:")
    print(sens.to_string(index=False))

    # Provenance table.
    prov = ext.groupby("source").agg(
        n_curves=("record_uid", "size"),
        n_dois=("doi_canon", "nunique"),
    ).reset_index()
    nd_counts = near_df.groupby("source").size().to_dict() if len(near_df) else {}
    prov["n_near_duplicates"] = prov.source.map(nd_counts).fillna(0).astype(int)
    prov["tier"] = np.where(prov.source.isin(SEEN), "seen_6_libs",
                            np.where(prov.source.isin(NEW), "new_10_dbs", "other"))
    involved = set()
    for p in pair_rows:
        involved.update([p["source_a"], p["source_b"]])
    prov["shared_doi_with_other_source"] = prov.source.isin(involved)
    prov.to_csv(config.AUDIT / "third_party_provenance.csv", index=False)
    print("\nProvenance tiers:")
    print(prov.groupby("tier").agg(sources=("source", "size"), curves=("n_curves", "sum")).to_string())


if __name__ == "__main__":
    main()
