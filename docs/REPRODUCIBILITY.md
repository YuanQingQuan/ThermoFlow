# Reproducibility guide

The manuscript PDF/source is **not** included in this package.  Commands that
audit paper text (`release.check_paper`, `release.archive_cells`,
`release.experiment_index`) require the manuscript sources; `run_all` skips
them automatically when `manuscript/` is absent.

## 1. Three layers, stated honestly

| Layer | What is reproduced | Status |
|---|---|---|
| L0 frozen artifacts | Tables, figures, audits, local inference, hash checks | **Verified exactly** |
| L1 point recomputation | V25 point tables from the locked model + public data + local bundle | **Verified exactly for unseen, external, and local** |
| L2 retraining | V25 architecture and hyperparameters from scratch | **Provided, not bitwise guaranteed** |

Do not describe L2 as “exactly reproducible”.  Gradient-boosted trees and CUDA
kernels are not bitwise deterministic across machines.  The authoritative model
is `models/v25_locked.joblib`; its SHA-256 is
`65178714524860f6e135ad1a199f1a3c95472200da99a9c2c5ab39f815d015ce`.

## 2. Environment

Tested with:

```
Python 3.13.0
numpy 2.4.6
pandas 2.3.3
scipy 1.17.1
scikit-learn 1.10.0
torch 2.13.0 (CUDA 12.6 wheel used for verification; CPU wheel gives identical predictions)
lightgbm 4.7.0
xgboost 3.4.0
catboost 1.2.10
joblib 1.5.3
pyarrow 25.0.0
matplotlib 3.11.0
pymupdf 1.28.0
```

`requirements-lock.txt` pins these versions.  The checkpoint was pickled with
scikit-learn 1.9.1; loading under 1.10.0 emits `InconsistentVersionWarning` but
reproduces the shipped V25 predictions exactly (max absolute difference `0.0`
for the local, unseen, and external cohorts).  If a journal policy requires the
exact pickle environment, install scikit-learn 1.9.1 and re-run
`release.verify`; the numerical check, not the warning, is the gate.

## 3. One-command run

```bash
python -m pip install -r requirements-lock.txt
cd code
python -m release.run_all
```

This runs, in order:

1. `code/v25/exp1_two_band_bte.py` — deterministic two-band BTE simulation (Table S20 / Fig. S5a).
2. `code/v25/exp2_blind_validation.py` — prospective blind cohort statistics (Table S21 / Fig. S5b).
3. `code/v25/strict_probes.py` — paired strict two-probe evaluation.
4. `release.v25_audit` — DOI/fingerprint/near-duplicate/provenance audit.
5. `code/v25/paired_s6.py` — paired thermal/electrical residual sensitivity (Table S6).
6. `release.replay_corpus`, `release.replay_doi`, `release.replay_transport` — S2/S3/S11/S14 replays.
7. `code/v25/replay_dimension.py` — S4/S12 held-out PCA replay.
8. `code/v25/exp_nature_energy/run_ne_thermoelectric_suite.py` — S31 / Fig. 4 thermoelectric screening (skip with `--skip-ne`).
9. `code/v25/exp_peerreview_response/*` — six reviewer-response experiments, figures, and stress tests (Tables S24-S28, Figs. S2-S3).
10. `release.paper_tables` and `release.v25_tables` — all CSV tables and `TABLES.md`.
11. `release.figures_manuscript` — the eight scripted figures; pixel-compared with `manuscript/` when present, otherwise checked for presence; `draw_fig7_data.py` for the Fig. S5 data panels.
12. `release.check_paper`, `release.archive_cells`, `release.experiment_index` — paper-to-artifact checks; skipped by `run_all` when the manuscript is absent.
13. `release.verify` — model, anchor, benchmark, figure, and hash checks.

`run_all` never rewrites `MANIFEST.sha256`; the shipped file is the checksum
baseline.  A maintainer who deliberately edits a frozen input regenerates it
with `python -m release.make_manifest` (or `run_all --refresh-manifest`).

Expected terminal summary from `verify`:

```json
{
  "model_version": "v25_locked",
  "n_bases": 10,
  "local_pred_max_abs_diff": 0.0,
  "local_R2": 0.6176994371475938,
  "anchor_max_abs_error": 0.0,
  "anchor_exact": true,
  "benchmark_local_R2": 0.6176994371475938,
  "local_R2_matches_benchmark": true,
  "unseen_pred_max_abs_diff": 0.0,
  "external_pred_max_abs_diff": 0.0,
  "public_inference_exact": true,
  "figures_checked": 11,
  "figure_failures": [],
  "manifest_checked": true,
  "manifest_failures": []
}
```

## 4. What each table is

| File | Content | Source |
|---|---|---|
| `outputs/tables/table1_v25.csv` | Table S29, six-cohort benchmark | `data/benchmarks/v25_full_benchmark.json` |
| `outputs/tables/table2_acquisition.csv` | Table S30, active acquisition | `data/benchmarks/v25_fig6_fig7c_results.json` |
| `outputs/tables/table_s*.csv` | Supplementary Tables S2-S6, S10-S14, S18, S20-S23 | frozen archive/benchmark/BTE/blind JSONs |
| `outputs/peerreview_response/exp*.csv` | Tables S24-S28 | `code/v25/exp_peerreview_response/` |
| `outputs/nature_energy/ne_thermoelectric_results.json` | Table S31 / Fig. 4 | `code/v25/exp_nature_energy/` |
| `outputs/tables/third_party_per_source.csv` | 16 sources, 0/1/2 probes, near-dup/shared-DOI flags | `data/probes_v25/v25_points_external_clean.parquet` |
| `outputs/tables/third_party_pooled.csv` | Seen-6 / new-10 / Starry2 pooled | per-source + benchmark |
| `outputs/tables/uncertainty_calibration.csv` | Coverage, widths, OOD AUC | benchmark `uncertainty` |
| `outputs/tables/ablations.csv` | MLP/GBDT/basis-only with Holm p | benchmark `ablations` |
| `outputs/tables/basis_activity.csv` | Active/share per basis | benchmark `basis_audit` |
| `outputs/tables/failure_thresholds.csv` | >25/50/75% at Tmax | benchmark CSV |
| `outputs/tables/negative_results.csv` | Boundaries and reversals | benchmark + per-source point tables |
| `outputs/tables/consistency_checks.csv` | Points vs benchmark R2 | recomputed |

S2, S3, S4, S11, S12, and S14 are replayed by `run_all` and written to
`outputs/replay/` before the CSVs are rendered.  S6 is a fresh paired analysis
(`outputs/tables/table_s6_paired.csv`).  S24-S28 and S31 are regenerated by the
peer-review and thermoelectric scripts.  Only S8 Part B, S9, and S15 remain
archival 16-basis results; they must not be quoted as ThermoFlow numbers.

## 5. Figures

`release.figures_manuscript` is the figure entry point.  It runs
`redraw_v25_figures_enhanced.py` for the base panel set and then the scripts in
`code/v25/figure_pipeline/`:

* `build_expanded.py` — Figures 2, 3 and 6 (base figs 4, 6 and 2);
* `NE_expanded.py` — Figure 4 from `outputs/nature_energy/`;
* `S1.py` — Fig. S1;
* `SI.py` — Figs. S2 and S3;
* base Fig. 5 — Fig. S4.

Inputs are `data/probes_v25/*.parquet`, `outputs/v25/*.json`,
`assets/figure_data/*`, and `outputs/peerreview_response/*.csv`.  The eight
scripted pages are rendered at 60 dpi and compared bytewise with the submitted
PDFs when `manuscript/` is present; otherwise only their presence is checked.

The three submitted artwork PDFs (`Fig1_ThermoFlow.pdf`, `Fig4_Atlas.pdf`,
`Fig7_Theory_Blind.pdf`) are **not** distributed.  Their quantitative panels
are backed by the regenerated base figures, but the vector composition was made
outside the analysis code and is not scripted.  The map labels them
accordingly.

## 6. Training (optional, not part of the guarantee)

```bash
cd code/v25
python train_v25_final.py
```

This writes `models/phys_basis_v25_final.joblib`; it does **not** overwrite
`models/v25_locked.joblib`.  It requires the public train/val parquets, the
Cp/rho corpora.  All are included; the Cp bridge is refitted from the Cp/rho
corpus with non-training DOIs excluded.
Expect a multi-hour run on CPU; GPU is used by the neural basis nets if
available.

After retraining, compare the new point predictions and metrics with the frozen
ones using the same metric functions.  The full benchmark-regeneration scripts
(`v25_canonical_audit.py`, `v25_finalize_and_benchmark.py`) are archival: they
contain branches for the earlier baseline model, which is intentionally not
shipped in this V25-only release.  The paper's scored benchmark is frozen in
`data/benchmarks/v25_full_benchmark.json`; `run_all` never calls those scripts.

## 7. Determinism notes

* Seeds are fixed in `train_v25_final.py`.
* CatBoost/LightGBM/XGBoost use `n_jobs=-1`/`thread_count=-1`; thread
  scheduling can change the last bits.
* `torch` uses CUDA if available; cuDNN is not forced deterministic.
* The frozen point tables and benchmark are the reproducible layer.  A fresh
  training run should be compared with tolerances (e.g., R2 within 0.01), not
  bitwise.

## 8. Hash verification

`MANIFEST.sha256` is the shipped checksum baseline and covers every frozen
input (code, data, models, assets, docs, manuscript, license).  `run_all` does
not rewrite it, so `verify` cannot self-certify a modified release.  To verify
manually:

```bash
cd code
python -m release.verify
```

A hash mismatch is a release error, not a warning.
