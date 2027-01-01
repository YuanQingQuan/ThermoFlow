**Revision notice.** STRICT.md supersedes earlier fixed two-probe descriptions, values and reproduction claims below.

# Methods–code alignment

This document maps each quantitative method claim in the manuscript to the
function that implements it, and flags places where two different protocols
produce different numbers under the same label.

## 1. Model and exact anchoring

| Manuscript claim | Code |
|---|---|
| 10 zero-anchored analytical bases | `train_v25_final.py:79` `phys_basis_v25`; names in `BASIS_V25_NAMES` |
| Every basis vanishes at `T1` | each `b_k` is built from `ΔlnT = ln(Tq/T1)` or from differences of `Tq`- and `T1`-only terms; `B[|dln|<1e-9]=0` |
| Tree experts multiplied by smooth gate `tanh(|ΔlnT|/0.015)` | `v25_finalize_and_benchmark.py:65` `smooth_gate`, applied at lines 76–85 |
| Exact anchor `max|\hat y(T1)-y1|=0.0` | `train_v25_final.py:317` `dy_final[|dln|<1e-9]=0`; verified `0.0` in `outputs/verification.json` |
| Basis and slope weights | locked `wk` = [0.3001, 0.0750, 0.1456, 0.1674, 0.1539, 0.1582]; `wa4` = [0.1979, 0.1381, 0.4501, 0.2139] |
| “10 active bases, zero dead bases” | all ten have `active_pct` 14.87–97.85% and `share_pct` 1.37–34.14% |
| “9 linearly independent high-T modes” | `recip_t` and `alloy_sat` both reduce to `1 - T1/Tq`; `max_abs_corr = 1.000` |

The manuscript now reports `37.5%` (basis + slope) for κ and `33.6%`
(basis + slope) for α; the basis-only α weight is `19.8%`.  The locked weights
give `wk[0] + wk[1] = 0.3001 + 0.0750 = 37.5%` and
`wa4[0] + wa4[1] = 0.1979 + 0.1381 = 33.6%`, so the two channels use the same
two-component definition.

**Basis definitions.**  Supplementary Note S1 and Table S1 now define the 10
bases implemented in `train_v25_final.py:79` (`phys_basis_v25`).  The old
16-basis table described the exploratory prototype and is no longer presented
as the V25 model; the only remaining 16-basis numbers are in tables explicitly
labelled archival (S8 Part B, S9, S15) and the Fig. 6g exploratory SVD
comparison.

## 2. Zero-shot baselines

Implemented in `v25_canonical_audit.py` `analytical_preds`:

| Baseline | Formula |
|---|---|
| `invT` | `y1 - ln(Tq/T1)` (fixed β = 1) |
| `const` | `y1` |
| `cold_slope` | `y1 + s_clip * ln(Tq/T1)`, `s_clip` clipped to ±1.8 |
| `damped_slope` | `y1 + s_clip * ln(Tq/T1) / (1 + 0.25|ln(Tq/T1)|)` |
| `pure_slope_v21` | frozen earlier slope head (baseline column; model not shipped) |

All use the same scored points as V25.  `invT` and `const` use one anchor;
`cold_slope`, `damped_slope`, `pure_slope`, and V25 use two.

## 3. Fixed two-probe evaluation

See STRICT.md for the shared implementation, inputs and scoring rules.

## 4. Third-party libraries

Code: `run_v25_fig6_fig7c.py:91` `run_fig6a_third_party`.

* `seen_6_libs` and `new_10_dbs` are declared in `train_v25_final.py`
  (`SEEN_6_LIBS`, `NEW_10_DBS`) and in `v25_canonical_audit.py`.
* Per-source 0p/1p/2p values in `outputs/tables/third_party_per_source.csv` use
  the Fig. 3 / S7 probe construction, so they are not identical to Table S29's
  pooled seen-6/new-10 rows.
* `seen_6_libs` is a database-level label.  It is not a DOI-overlap label.
  All third-party DOIs are disjoint from train+val, but the database family
  `teMatDb`/`sysTEm` contributed training curves.  The release therefore never
  calls the 16 sources “independent”.

## 5. Uncertainty

Code: `v25_finalize_and_benchmark.py` `explain_v25_gated`.

* Epistemic spread: standard deviation across experts plus 0.3× neural bag
  spread.
* OOD score: `HistGradientBoostingRegressor` fitted on validation residuals.
* Interval: `q90 * max(ep_std + 0.025, 0.030) * (1 + 2.0*max(s_OOD - s0, 0))`.
* `q90` is the 91.5% conformal quantile on validation, not 90%.
* Observed coverage is cohort-dependent: 90.07% unseen, 91.15% external,
  91.74% local, **86.31% non-Umklapp**.  The manuscript's “90% intervals”
  claim is true for unseen/external/local and false for the 78-curve
  non-Umklapp holdout.

## 6. Active acquisition

Code: `run_v25_fig6_fig7c.py` (`run_fig6def_active_acquisition`).

* Budgets B = 0.5 and 1.0 probes per curve.
* Random allocation uses 5 seeds.
* Phase-law allocation uses cold conductivity and slope.
* AI-UQ uses the model's interval half-width.
* UQ×risk multiplies half-width by `(1 + 0.5*upturn_prob)`.
* The `triage_replay.csv` values are generated under this code, not under the
  Table S29 protocol.

## 7. Local chronological test

Code: `train_v25_final.py` and `v25_finalize_and_benchmark.py`.

* Years come from the de-identified task bundle (`tasks["years"]`), not from
  `dataset/measurements.csv`.
* The 2023+ slice is 64 curves / 304 points.
* V25 `R2 = 0.1034` (95% CI `[-0.127, 0.347]`); PureSlope `-0.2550`.
* This is a forward-in-time test, not a random split; it must stay in the
  paper as a boundary result.

## 8. Training

Code: `train_v25_final.py` `main`.

* Seeds: 42 (basis net), 77 (slope net), 42/43/52/53 (GBDT experts).
* 3 bags, 28/24 epochs, hidden 144/96.
* Nine tree regressors: one CatBoost (1,200 iterations, depth 6, lr 0.045,
  L2 10.0), four LightGBM (1,200 trees, 63 leaves, lr 0.035, λ 10.0, RMSE and
  Huber α 0.10), four XGBoost (1,000 trees, depth 6, lr 0.035, λ 10.0, squared
  error and pseudo-Huber 0.12).
* Validation-only convex weight fitting with a ≥25% physical-basis constraint
  for κ and ≥35% for α.
* The locked checkpoint is `models/v25_locked.joblib`; `train_v25_final.py`
  writes `models/phys_basis_v25_final.joblib` and does not overwrite the locked
  file.
* Bitwise retraining is not claimed: CatBoost/LightGBM/XGBoost and CUDA kernels
  are hardware- and thread-dependent.  The release's reproducibility guarantee
  is the frozen checkpoint, not a fresh fit.
