# Data dictionary

Column-level description of the frozen arrays shipped with the release.  All
temperatures are in kelvin; thermal conductivity is in W m⁻¹ K⁻¹; electrical
conductivity is in S m⁻¹; the Seebeck coefficient is in V K⁻¹; heat capacity is
in J kg⁻¹ K⁻¹ (mass-specific) or J mol⁻¹ K⁻¹ (molar, where marked).

## 1. `data/public/{train,val,oot_strict,external,anomaly_holdout}.parquet`

One row per temperature point.  Curves are grouped by `record_uid`.

| Column | Type | Meaning |
|---|---|---|
| `cohort` | string | Split label (`train`, `val`, `oot_strict`, `external`, `anomaly_holdout`). |
| `record_uid` | string | Stable curve identifier (source prefix + source record id). |
| `source` | string | Database or paper family. |
| `doi` | string | Normalized DOI when available; `ref:` tags otherwise. |
| `id_type` | string | `doi`, `ref`, or other identifier type. |
| `composition` | string | Composition string as deposited. |
| `formula_canon` | string | Canonicalized formula used for grouping. |
| `family` | string | Material family used in stratified analyses. |
| `channel` | string | `kappa` (thermal conductivity) or `alpha` (thermal diffusivity). |
| `data_kind` | string | Measured or converted channel. |
| `measurement_method` | string | Reported measurement method. |
| `specimen_form` | string | Reported specimen form. |
| `uncertainty_rel` | float | Reported relative uncertainty, when available. |
| `shape_class` | string | Frozen morphology label (`monotonic_decrease`, `v_upturn`, …). |
| `synthetic` | bool | `True` only for augmentation rows; evaluation rows are `False`. |
| `tk` | float[] | Temperature grid (K). |
| `y` | float[] | Property values on `tk` (κ or α, in the channel's unit). |
| `sigma` | float[] | Electrical conductivity on `tk`, when paired. |
| `seebeck` | float[] | Seebeck coefficient on `tk`, when paired. |
| `kl` | float[] | Lattice conductivity after Kim–Lorenz subtraction, when available. |
| `ke` | float[] | Electronic conductivity after Kim–Lorenz subtraction, when available. |
| `curve_fp` | string | SHA-256 fingerprint of the curve shape. |
| `t_min_k`, `t_max_k` | float | Temperature range. |
| `n_pts` | int | Number of points. |
| `has_elec` | bool | Whether paired electrical data are present. |

## 2. `data/probes_v25/v25_points_*.parquet`

One row per scored query.  `slot` indexes the query within a curve.

| Column | Meaning |
|---|---|
| `curve`, `slot` | Curve index and query index. |
| `T0`, `y0` | Cold reference temperature and log-property value. |
| `T1`, `y1` | Hot reference (anchor) temperature and log-property value. |
| `T`, `truth` | Query temperature and observed log-property value. |
| `anchor` | Exact reference value at `T1` (`y1`). |
| `pred` | Locked V25 zero-shot prediction (log scale). |
| `dy_pred` | Predicted change relative to `y1`. |
| `cold_slope` | Cold-slope baseline prediction (log scale). |
| `ep_std` | Epistemic standard deviation (log scale). |
| `ood` | Causal OOD score. |
| `ci90_hw` | 90% conformal half-width (log scale). |
| `family`, `group`, `source`, `shape`, `mid` | Metadata used for stratified scoring. |
| `c_<basis>`, `b_<basis>` | Coefficient and basis-function value for the 10 V25 bases. |

## 3. `data/local/lfa467_eval_tasks.npz`

De-identified evaluation bundle.  No customer, operator, laboratory, or raw
instrument-trace fields are present; specimen and archive identifiers are
random pseudonyms (`cur_XXXX`, `grp_XX`); no hash of the originals is shipped.

| Key | Shape | Meaning |
|---|---|---|
| `support_T` | 642 × 2 | `(T0, T1)` reference temperatures. |
| `support_logalpha` | 642 × 2 | Log diffusivity at the two references. |
| `query_T`, `target` | 642 | Query temperature and log diffusivity. |
| `mat_feats` | 642 × 23 | Nominal composition descriptors. |
| `sup_wave` | 642 × 18 | Normalized support-waveform invariants (not raw traces). |
| `curves` | 642 × 2 × 4 × 128 | Packed de-identified support waveforms. |
| `is_alpha`, `is_synthetic` | 642 | Channel and augmentation flags. |
| `sup_elec`, `q_elec` | 642 × 6 | Paired electrical descriptors at support/query points. |
| `mids`, `groups` | 642 | Random specimen/archive pseudonyms (`cur_XXXX`, `grp_XX`). |
| `families`, `years`, `is_reference` | 642 | Family, acquisition year, and reference-curve flag. |
| `c_*` | 160 × … | Per-curve packed fields: rows, validity, temperature, target, support, measured, noise, features, group, family, shape, formula, specimen, synthetic, parent. |

## 4. `data/corpus/corpus_curves.parquet`

One row per κ(T) curve used for the Fig. 5 (atlas) and Fig. 6 (minima) corpus statistics.

| Column | Meaning |
|---|---|
| `cohort`, `split` | Corpus partition labels. |
| `row_id`, `uid`, `fingerprint` | Row, curve, and shape identifiers. |
| `doi`, `source`, `family`, `formula` | Provenance and material metadata. |
| `t`, `k`, `s`, `sg` | Temperature, κ, Seebeck, and σ arrays. |
| `shape` | Frozen morphology label. |
| `kap` | Near-ambient κ used for the high-conductivity split. |
| `T1`, `Tmax`, `Tmin`, `Tsp` | Reference, maximum, minimum, and Seebeck-peak temperatures. |
| `has_e` | True when at least 80% of points have finite Seebeck and finite positive σ. |
| `ke80` | `(ke[-1]-ke[j])/(k[-1]-k[j]) >= 0.8`, `j=argmin(k)`; NaN when not evaluable. |
| `kl_up` | `kl[-1]/max(kl[j],1e-9)-1 > 0.05`, `j=argmin(k)`; NaN when not evaluable. |
| `n` | Number of points. |

Here `ke = L(|S|) σ T` and `kl = k - ke`, with
`L(|S|) = [1.5 + exp(-|S|/116)] × 10^-8 W Ω K^-2`, `S` in µV/K, `σ` in S/m,
and `T` in K.  These are the flags used by the S3/Fig. 6a sensitivity bounds:
recompute with `L = 1.50×10^-8` and `L = 2.44×10^-8` to obtain 74.6% and
61.7%; the Kim–Lorenz value is 70.7% (1,703/2,409).

## 5. `data/blind/`

`starrydata_20261201_selected.csv.gz` contains the 287 κ samples selected from
the 2026-12-01 Starrydata2 release, together with their paired Seebeck rows
(532 rows total).  Columns follow the Starrydata2 export: `SID`, `DOI`,
`composition`, `sample_id`, `figure_id`, `figure_name`, `prop_x`, `prop_y`,
`unit_x`, `unit_y`, `x`, `y`, `created_at`, `updated_at`, `project_names`,
`comments`; `x` and `y` are JSON-like arrays.

`data/blind/zenodo/{13493255,18756191,6961777}/` contains the three Zenodo
deposits used for the blind test (data files and the original `kT_*` / `S_*`
text exports).

## 6. `data/auxiliary/cp_rho_corpus.parquet` and `cp_rho_v11_additions.parquet`

Real heat-capacity / density curves used to audit the Debye–Sommerfeld bridge.

| Column | Meaning |
|---|---|
| `record_uid`, `source`, `doi` | Provenance. |
| `composition`, `formula_canon`, `family` | Material metadata. |
| `measurement_method` | Reported Cp method. |
| `rho_kg_m3` | Density (kg m⁻³). |
| `uncertainty_rel` | Reported relative uncertainty. |
| `tk` | Temperature grid (K). |
| `cp_j_kgk`, `cp_j_molk` | Mass-specific and molar heat capacity. |
| `t_min_k`, `t_max_k`, `n_pts` | Range and point count. |

Audit inclusion rule (implemented in
`code/v25/exp_peerreview_response/exp_pr4_noise_cp_doa_cost.py`): finite
temperature and Cp, `T ≥ 250 K`, `Cp > 10 J kg⁻¹ K⁻¹`, and at least four
points.  Of the 856 deposited rows, 588 curves satisfy this rule and contribute
11,969 temperature points.

## 7. `data/theory/bipolar_gap_curves.csv`

One row per curve in the bipolar-gap analysis (3,063 curves).  Columns:
`n`, `Tmax`, `k_T1`, `T1`, `upturn`, `T_min`, `rise`, `has_e`, `ke_frac_hi`,
`S_peak_interior`, `S_peak`, `T_Speak`, `Eg_GS`, `S_sign`, `cohort`, `source`,
`family`, `formula`, `doi`, `ai_upt`, `shape_class`, `rise_elec_frac`,
`klat_upturn`.

## 8. Benchmark JSON files (`data/benchmarks/`)

| File | Top-level content |
|---|---|
| `v25_full_benchmark.json` | Zero-shot metrics per cohort, uncertainty, ablations, basis audit, failure thresholds. |
| `v25_figs2_to_5_results.json` | Panel statistics for robustness, third-party, minima and complexity figures (SVD, probe sweeps, morphology, UQ, LOFO inputs). |
| `v25_fig6_fig7c_results.json` | Panel statistics for third-party transfer, active acquisition, and information bounds. |
| `v25_supp_results.json` | Tables S5, S10, S13, S17. |
| `exp1_two_band_bte.json` | Two-band BTE Monte Carlo summary (Table S20). |
| `exp2_blind_validation.json` | Prospective blind summary (Table S21). |
| `canonical_audit.json` | Canonical DOI/fingerprint overlap manifest. |
| `cluster_replay.json` | DOI-clustered replay of S3/S11. |

## 9. Peer-review and thermoelectric outputs (`outputs/`)

| File | Content |
|---|---|
| `peerreview_response/exp1_v25_ablations_and_pod.csv` | S24 Part A: eight models x unseen/external/new-10/LFA R², CI, MedAPE. |
| `peerreview_response/exp1_v25_vs_gbdt_stratified.csv` | S24 Part B: per-slice query counts, both R² values, delta, MedAPE. |
| `peerreview_response/exp2_active_dopt_comparison.csv` | S25 Part A: four cohorts x five policies, R², P05/P95, RMSE change. |
| `peerreview_response/exp2_lfa_walltime_pareto.csv` | S25 Part B: carousel `m = 1/4/6`, policy, budget, R², wall time, time saved. |
| `peerreview_response/exp3_conformal_sharpness_temporal.csv` | S26: coverage, median relative half-width, Winkler score by cohort and method. |
| `peerreview_response/exp4a_anchor_noise_propagation.csv` | S27 Part A: 0--5% anchor noise, V25 vs cold slope. |
| `peerreview_response/exp4a_anchor_noise_by_dT01.csv` | S27 Part A: 3% noise stratified by cold-step span. |
| `peerreview_response/exp4b_cp_bridge_audit.csv` | S27 Part B: Debye--Sommerfeld vs constant Cp. |
| `peerreview_response/exp5a_domain_of_applicability_4d.csv` | S28 Part A: 13 DOA bins along three pre-computable axes. |
| `peerreview_response/exp5b_compute_cost_audit.json` | S28 Part B: checkpoint size, parameter counts, latency, stress summary. |
| `nature_energy/ne_thermoelectric_results.json` | S31: per-cohort method metrics, unseen-formula split, per-family errors, `Tmin/Topt`, eta-error propagation, and the budget Pareto.  Method keys are `1_over_T`, `ConstAnchor`, `ColdSlope`, `ThermoFlow_0p/1p/2p`, `PCHIP_1p/2p`. |

`exp5b_compute_cost_audit.json` records three timing layers:
`canonical_*` (the isolated S17 core-predictor run), `this_run_*` (this run's
core predictor), and `e2e_*` (this run's full feature-construction + model +
conformal-UQ path).  S28 quotes the `e2e_*` values; absolute wall times are
host-load-dependent and the `e2e_*` and `canonical_*` numbers are not directly
comparable.

