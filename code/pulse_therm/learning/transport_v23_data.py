"""Build V23's expansion without modifying the V21 or external splits."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .fit_curve_study import PUBLIC, ROOT, put_json, sha
from .public_multi_corpus import curve_fingerprint, norm_doi

OUT = ROOT / "outputs/legacy/v23_thermal"
V22 = ROOT / "outputs/legacy/v22_curve_direct"
V21 = ROOT / "models/v21_public.joblib"
FROZEN = {
    **{name: PUBLIC / f"{name}.parquet" for name in ("train", "val", "anomaly_holdout", "oot_strict")},
    "external": PUBLIC / "external.parquet",
    "fresh": PUBLIC / "fresh.parquet",
}


def sample_keys(values):
    return values.str.extract(r"^(?:SD2|SD2U):(\d+:\d+):", expand=False)


def valid_trace(t, p):
    t, p = np.asarray(t), np.asarray(p)
    return (len(t) >= 4 and t.shape == p.shape and np.all(np.isfinite(t) & (t >= 2))
            and np.all(np.isfinite(p) & (p > 0)) and np.all(np.diff(t) > 0) and t[-1] - t[0] >= 40)


def near_match(t, y, ref_t, ref_y):
    low, high = max(t[0], ref_t[0]), min(t[-1], ref_t[-1])
    if high - low < 0.8 * max(t[-1] - t[0], ref_t[-1] - ref_t[0]):
        return False
    points = np.linspace(low, high, 16)
    difference = np.interp(points, t, y) - np.interp(points, ref_t, ref_y)
    return np.max(np.abs(difference)) <= 0.012 and np.ptp(difference) <= 0.014


def signature(row):
    return curve_fingerprint(str(row.channel), row.tk, row.y)


def frozen_hashes():
    return {name: sha(path) for name, path in FROZEN.items()}


def build(out: Path = OUT):
    out.mkdir(parents=True, exist_ok=True)
    source_hashes = frozen_hashes()
    frames = {name: pd.read_parquet(path) for name, path in FROZEN.items()}
    old = frames.pop("train")
    hold = pd.concat(frames.values(), ignore_index=True)
    direct = old.loc[~old.synthetic].copy()
    metadata = json.loads((PUBLIC / "manifest.json").read_text(encoding="utf-8"))
    forbidden_dois = set(hold.doi.map(norm_doi)) | {norm_doi(d) for d in metadata["non_train_dois"]}
    candidate_source = pd.concat([
        pd.read_parquet(ROOT / "data/public_v10/corpus_v10.parquet"),
        pd.read_parquet(ROOT / "data/public_v11/corpus_v11_additions.parquet"),
    ], ignore_index=True).drop_duplicates("record_uid")
    # The reviewed historical split emitted every training DOI represented in
    # the eligible direct-capped pool. Retain only observed historical train IDs.
    historic_train = set(old.doi.map(norm_doi))
    candidate = candidate_source.loc[
        (~candidate_source.synthetic) & candidate_source.doi.map(norm_doi).isin(historic_train)
        & ~candidate_source.record_uid.isin(old.record_uid)
        & candidate_source.family.isin(old.family)
    ].copy().sort_values(["doi", "record_uid"])
    reason = pd.Series("eligible", index=candidate.index, dtype=object)
    barriers = (
        ("reserved_doi", candidate.doi.map(norm_doi).isin(forbidden_dois)),
        ("missing_doi", ~candidate.id_type.eq("doi") | ~candidate.doi.map(norm_doi).str.startswith("10.")),
        ("record_overlap", candidate.record_uid.isin(set(hold.record_uid))),
        ("specimen_overlap", sample_keys(candidate.record_uid).isin(set(sample_keys(hold.record_uid).dropna()))),
        ("fingerprint_overlap", candidate.curve_fp.isin(set(hold.curve_fp.dropna()) | set(old.curve_fp.dropna()))),
    )
    for label, bad in barriers:
        reason.loc[bad & reason.eq("eligible")] = label
    checked = pd.concat([direct, hold.loc[~hold.synthetic]], ignore_index=True)
    occupied = set()
    by_formula = {}
    for row in checked.itertuples():
        if valid_trace(row.tk, row.y):
            occupied.add(signature(row))
            if row.formula_canon not in ("", "unknown"):
                key = (row.channel, row.formula_canon)
                by_formula.setdefault(key, []).append((row.tk, np.log(row.y)))
    for row in candidate.loc[reason.eq("eligible")].itertuples():
        if not valid_trace(row.tk, row.y):
            reason.at[row.Index] = "trace_quality"
            continue
        fp = signature(row)
        key = (row.channel, row.formula_canon)
        t, y = np.asarray(row.tk), np.log(row.y)
        if fp in occupied:
            reason.at[row.Index] = "numeric_duplicate"
            continue
        if any(near_match(t, y, ref_t, ref_y) for ref_t, ref_y in by_formula.get(key, ())):
            reason.at[row.Index] = "near_duplicate"
            continue
        occupied.add(fp)
        if row.formula_canon not in ("", "unknown"):
            by_formula.setdefault(key, []).append((t, y))
    additional = candidate.loc[reason.eq("eligible")].copy()

    # Use exactly the same unit hygiene as the capped V21 preprocessing.
    from importlib.util import spec_from_file_location, module_from_spec
    spec = spec_from_file_location("v21_data_builder", ROOT / "data/public_v12/build_public_v21_clean.py")
    builder = module_from_spec(spec)
    spec.loader.exec_module(builder)
    additional, cleaning = builder._clean_elec_outliers(additional)
    additional["doi"] = additional.doi.map(norm_doi)
    report = candidate[["record_uid", "doi", "channel", "family", "curve_fp"]].assign(decision=reason)
    assert not set(additional.doi) & forbidden_dois
    assert not set(additional.record_uid) & (set(old.record_uid) | set(hold.record_uid))
    assert frozen_hashes() == source_hashes
    additional_path = out / "train_additions.parquet"
    additional.to_parquet(additional_path, index=False)
    report.to_csv(out / "data_admission.csv", index=False)
    manifest = dict(old_curves=len(direct), old_direct_alpha=int(direct.channel.eq("alpha").sum()),
                    additional_curves=len(additional), additional_alpha=int(additional.channel.eq("alpha").sum()),
                    candidate_curves=len(candidate), reasons=reason.value_counts().to_dict(),
                    family_counts=additional.family.value_counts().to_dict(), frozen_sha256=source_hashes,
                    additional_sha256=sha(additional_path), cleaning=cleaning,
                    near_duplicate=dict(domain_overlap=0.8, max_abs_log_difference=0.012, max_log_span=0.014))
    put_json(out / "data_manifest.json", manifest)
    print(json.dumps(manifest, ensure_ascii=True), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=OUT)
    build(ap.parse_args().out)

