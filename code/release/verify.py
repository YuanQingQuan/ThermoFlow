"""End-to-end verification of the release artifacts.

Runs without retraining:
  1. loads the locked V25 checkpoint;
  2. recomputes the local cohort from the de-identified task bundle;
  3. checks exact reference anchoring;
  4. checks that point-level R2 matches the frozen benchmark;
  5. verifies SHA-256 hashes in MANIFEST.sha256.
"""

from __future__ import annotations

import hashlib
import json
import sys

import joblib
import numpy as np
import pandas as pd

from . import config
from .metrics import score

sys.path.insert(0, str(config.ROOT / "code" / "v25"))

import train_v25_final  # noqa: F401,E402  (registers the pickle classes)
from v25_finalize_and_benchmark import explain_v25_gated  # noqa: E402


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    report = {}
    ck = joblib.load(config.MODEL_V25)
    model = ck["model"]
    report["model_version"] = ck.get("version")
    report["basis_names"] = list(model.meta["basis_names"])
    report["n_bases"] = len(model.meta["basis_names"])
    report["model_sha256"] = sha256(config.MODEL_V25)

    from pulse_therm.learning.curve_training import public_tasks
    from pulse_therm.learning.evaluate_curve_study import local_reference
    from pulse_therm.learning.evaluate_transport_v23 import thermal

    tasks, _ = local_reference()
    th = thermal(tasks)
    out = explain_v25_gated(model, th, ck["wk"], ck["wa4"], ck["ood_model"],
                            ck["ood_s0"], ck["cp_gamma"], ck["cp_q90"])
    d = pd.read_parquet(config.PROBES_V25 / "v25_points_local_all.parquet")
    report["local_pred_max_abs_diff"] = float(np.max(np.abs(out["logalpha"] - d.pred.to_numpy())))
    report["local_R2"] = score(th["target"], th["support_logalpha"][:, 1], out["logalpha"])["R2_delta"]

    anchor_tasks = dict(th)
    anchor_tasks["query_T"] = np.asarray(th["support_T"])[:, 1]
    anchor_out = explain_v25_gated(model, anchor_tasks, ck["wk"], ck["wa4"], ck["ood_model"],
                                   ck["ood_s0"], ck["cp_gamma"], ck["cp_q90"])
    anchor_err = np.abs(anchor_out["logalpha"] - np.asarray(th["support_logalpha"])[:, 1])
    report["anchor_max_abs_error"] = float(anchor_err.max())
    report["anchor_exact"] = bool(anchor_err.max() == 0.0)

    bench = json.loads((config.DATA / "benchmarks" / "v25_full_benchmark.json").read_text(encoding="utf-8"))
    report["benchmark_local_R2"] = bench["zero_shot"]["local_all"]["v25_full"]["R2"]
    report["local_R2_matches_benchmark"] = bool(
        abs(report["local_R2"] - report["benchmark_local_R2"]) < 1e-9)

    # Public cohorts: recompute the point-level V25 prediction from raw data.
    def public_check(label, raw, points_name, opts):
        tasks_p, _ = public_tasks(raw, **opts)
        out_p = explain_v25_gated(model, thermal(tasks_p), ck["wk"], ck["wa4"],
                                  ck["ood_model"], ck["ood_s0"], ck["cp_gamma"], ck["cp_q90"])
        d_p = pd.read_parquet(config.PROBES_V25 / points_name)
        return float(np.max(np.abs(out_p["logalpha"] - d_p.pred.to_numpy())))

    unseen_raw = pd.read_parquet(config.PUBLIC / "oot_strict.parquet")
    report["unseen_pred_max_abs_diff"] = public_check(
        "unseen", unseen_raw, "v25_points_oot_strict_clean.parquet",
        dict(min_query=config.UNSEEN_MIN_QUERY_K, min_anchor=config.UNSEEN_MIN_ANCHOR_K))

    canon = json.loads((config.DATA / "benchmarks" / "canonical_audit.json").read_text(encoding="utf-8"))
    ext_raw = pd.read_parquet(config.PUBLIC / "external.parquet")
    ext_raw = ext_raw[~ext_raw.record_uid.astype(str).isin(
        set(canon["manifest"]["ext_overlap_uids"]))].reset_index(drop=True)
    report["external_pred_max_abs_diff"] = public_check(
        "external", ext_raw, "v25_points_external_clean.parquet", {})
    report["public_inference_exact"] = bool(
        report["unseen_pred_max_abs_diff"] == 0.0 and report["external_pred_max_abs_diff"] == 0.0)

    # Manuscript figures.  When the manuscript is shipped, the eight scripted
    # PDFs must render identically to the submitted copies and the three
    # artwork PDFs must be present.  Packages without the manuscript only check
    # that the generated figure files exist.
    from .figures_manuscript import ARTWORK, GENERATED, MANUSCRIPT_FIGS, compare

    figure_failures = []
    manuscript_dir = config.ROOT / "manuscript"
    if manuscript_dir.exists():
        for name in (*GENERATED.values(), "Fig5.pdf"):
            generated = MANUSCRIPT_FIGS / name
            submitted = manuscript_dir / name
            if not generated.exists():
                figure_failures.append(f"missing figure: {name}")
                continue
            try:
                compare(generated, submitted)
            except AssertionError:
                figure_failures.append(f"figure mismatch: {name}")
        for name in ARTWORK:
            if not (manuscript_dir / name).exists():
                figure_failures.append(f"missing artwork: {name}")
        report["figures_checked"] = len(GENERATED) + 4
        report["figure_check"] = "pixel-identical to manuscript PDFs"
    else:
        for name in (*GENERATED.values(), "Fig5.pdf"):
            if not (MANUSCRIPT_FIGS / name).exists():
                figure_failures.append(f"missing generated figure: {name}")
        report["figures_checked"] = 0
        report["figure_check"] = "skipped: manuscript/ not included"
    report["figure_failures"] = figure_failures

    # Manifest verification.  The shipped file is the baseline; run_all never
    # rewrites it, so a stale or silently edited release cannot self-certify.
    from .make_manifest import iter_release_files

    manifest = config.ROOT / "MANIFEST.sha256"
    failures = []
    listed = {}
    if manifest.exists():
        for line in manifest.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            digest, rel = line.split(maxsplit=1)
            listed[rel.strip()] = digest
        for rel, digest in listed.items():
            p = config.ROOT / rel
            if not p.exists():
                failures.append(f"missing: {rel}")
            elif sha256(p) != digest:
                failures.append(f"hash mismatch: {rel}")
        actual = {p.relative_to(config.ROOT).as_posix() for p in iter_release_files()}
        for rel in sorted(actual - set(listed)):
            failures.append(f"unlisted: {rel}")
        for rel in sorted(set(listed) - actual):
            failures.append(f"stale entry: {rel}")
    report["manifest_checked"] = manifest.exists()
    report["manifest_failures"] = failures

    (config.OUTPUTS / "verification.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if report["manifest_checked"] and failures:
        raise SystemExit("Manifest verification failed")
    if figure_failures:
        raise SystemExit("Figure verification failed")
    if not report["anchor_exact"]:
        raise SystemExit("Exact anchoring check failed")
    if not report["local_R2_matches_benchmark"]:
        raise SystemExit("Local benchmark mismatch")
    if not report["public_inference_exact"]:
        raise SystemExit("Public point-level inference mismatch")


if __name__ == "__main__":
    main()
