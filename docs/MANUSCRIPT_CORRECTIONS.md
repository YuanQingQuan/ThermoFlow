**Revision notice.** STRICT.md supersedes earlier fixed two-probe descriptions, values and reproduction claims below.

# Manuscript corrections (Sci Adv version, 31 Dec 2026)

The ThermoFlow numbers in Table S29 and Figs. 1–6 reproduce exactly from this
release.  The items below are claims that did **not** match the frozen
artifacts, or that needed an explicit protocol qualifier.  They have been
applied to the published 23-page article and 47-page Supplementary Materials
(Tables S1–S31); the manuscript is not distributed with this package.  Items
1–28 refer to the earlier 26 Dec draft and its 33-page layout; items 29–38
record the 31 Dec reconciliation.

## P0 — must fix before submission

### 1. “16 independent third-party repositories/databases”

Locations: main text line 258 (twice); abstract line 81 already has the correct
6/10 split.

Current:

> $16$ independent non-Starrydata2 third-party repositories ...
> $16$ independent third-party databases ($462$)

Problem: six of the sixteen are held-out subsets of databases that contributed
training curves (`teMatDb`, `sysTEm` family).  Seven source pairs also share
normalized DOIs.  “Independent” is false.

Replace with:

> $16$ non-Starrydata2 third-party repositories, partitioned by provenance into
> $6$ held-out subsets of training libraries ($210$ clean curves) and $10$ newly
> curated non-training databases ($242$ clean curves)

and change `462` to `463` raw curves, or state the one-curve exclusion that
produces 462.

### 2. κ/α fusion-weight sentence mixes two definitions

Locations: main text lines 69, 123, 282; supplementary lines 96 and 741.

Current:

> ... assigning $37.5\%$ direct predictive weight to the physical basis and
> slope operators in $\kappa$ ... and $19.8\%$ in $\alpha$.

Problem: the locked weights are

```
w_kappa = [0.3001, 0.0750, 0.1456, 0.1674, 0.1539, 0.1582]
w_alpha = [0.1979, 0.1381, 0.4501, 0.2139]
```

`37.5% = 0.3001 + 0.0750` (basis + slope).  `19.8% = 0.1979` (basis only).
For the same basis+slope definition, α is `0.1979 + 0.1381 = 33.6%`.

Replace with either:

> ... $37.5\%$ for the basis and slope operators in $\kappa$ and $33.6\%$ in
> $\alpha$

or:

> ... $37.5\%$ (basis + slope) in $\kappa$ and $19.8\%$ (basis head alone;
> $33.6\%$ including the slope head) in $\alpha$.

Do not leave the current mixed comparison.

### 3. “Consistent positive gain over pure PCHIP on every cohort”

Location: main text line 135.

Problem: true for the Table 1 protocol, false for the Fig. 3 protocol.  Under
the Fig. 3 construction, V25 is worse than pure PCHIP on unseen
(`0.9755 vs 0.9786`) and non-Umklapp (`0.9648 vs 0.9683`).

Fix: choose one protocol for both Table 1 and Fig. 3.  If both are kept, add:

> The gain is protocol-dependent: under the Table 1 probe construction V25
> exceeds pure PCHIP on every cohort; under the Fig. 3 construction it does not
> on unseen and non-Umklapp curves (see Methods).

### 4. External no-basis GBDT beats V25

Location: main text line 125 (ablations paragraph).

Current text reports local and new-10 ablations but omits the external one.
Frozen values:

* external V25: `0.6733`
* external no-basis GBDT: `0.6973`
* difference `−0.0240`, Holm `p = 0.036`

Add a sentence:

> On the external cohort the no-basis GBDT is higher than V25
> ($0.6973$ vs $0.6733$, Holm $p = 0.036$), so the bounded basis is not a
> uniform win under cross-database shift.

### 5. Table 1 local 2023+ cold-slope value is unsupported

Location: Table 1, last row (`LFA-467 chronological 2023+`, cold-slope
`+0.1720`).

The frozen V25 benchmark contains only `v25_full` (`0.1034`), `v21_thermal`
(`−0.0712`), and `pure_slope_v21` (`−0.2550`) for this slice.  No artifact in
this release produces `+0.1720`.  Either supply the missing cold-slope
computation and add it to the benchmark, or replace `+0.1720` with `—`.

## P1 — should fix

### 6. Coverage sentence needs the cohort set

Locations: abstract line 69; Results.

Current: “OOD-modulated conformal intervals maintain $90.1$–$91.7\%$ coverage.”

Frozen coverage: unseen 90.07%, external 91.15%, local 91.74%, but non-Umklapp
86.31%.  Add “on unseen, external, and local cohorts” or report the non-Umklapp
value separately.

### 7. Active-acquisition range hides the new-10 diversity result

Location: abstract line 69.

Current: “cut active-measurement RMSE by $26$–$51\%$ versus random
($11$–$23\%$ versus diversity baselines) at half budget.”

Frozen values: vs random 26.1 / 50.5 / 35.7 / 33.4%; vs diversity 11.2 / 23.2 /
16.1 / **4.2%** (new-10).  The `11–23%` range excludes the new-10 4.2%.
Either add “on unseen, external, and third-party cohorts” or extend the range
to `4–23%`.

### 8. “Same budget beats uniform” has an unseen reversal

Location: Fig. 6 text / Results.

At B = 1.0, adaptive minus uniform $R^2_\Delta$ is `−0.0150` on unseen,
`+0.0167` external, `+0.0101` third-party, `+0.0273` new-10.  The claim holds
externally, not on unseen.  Qualify it.

### 9. Fig. 3 caption vs Table 1 LFA numbers

Locations: Fig. 3 caption line 132; Table 1.

Fig. 3: LFA two-probe `0.9014` (271 points, 79 curves), inclusive `0.9417`.
Table 1: `0.8949` (271 points, 42.2% coverage), `0.9509` (57.6% coverage).
These come from two different probe implementations.  Add a footnote to
Fig. 3: “Fig. 3 uses the per-curve mixed-budget construction; Table 1 uses the
fixed 50/80% construction.  The two are not directly comparable.”

## P2 — clarity

### 10. Near-duplicate sensitivity

The manuscript says removing 25 unseen / 17 external near-duplicates shifts
zero-shot by ≤0.001.  The release's external audit finds 17 near-duplicates and
a shift of `+0.0013`; the new-10 shift is `+0.0599` (0.1313 → 0.1912).
Report the new-10 sensitivity, not only the external one.

### 11. “Zero dead bases” vs rank 9

The manuscript already notes that `recip_t` and `alloy_sat` share
`1 − T1/Tq` and that the effective high-T rank is 9.  Keep that sentence; do
not also describe the basis as “10 independent channels”.

### 12. Local data availability

The Data Availability statement should say that the raw LFA-467 archive is
restricted (customer/operator fields) and that the de-identified evaluation
bundle plus hashes are released.  Do not promise the raw 108.6 MB archive
without a data-management plan.

## What already matches and needs no change

* Table 1 V25 values: 0.7034, 0.6733, 0.6810, 0.6762, 0.1313, 0.8282, 0.6177.
* Two-probe Table 1 values: 0.9763, 0.9784, 0.9812, 0.9634, 0.8269, 0.9647,
  0.8949.
* Fig. 3 values: 0.9778, 0.9829, 0.9755, 0.9794, 0.9648, 0.9014.
* Exact anchoring `max|\hat y(T1) − y1| = 0.0`.
* Failure rates: 4.4% unseen / 10.0% external at >50% error.
* DOI audit: 0 unseen overlaps; 11 external overlaps (10 DOI + 2 fingerprint,
  1 double-counted); 30 ref/empty DOIs.
* 6/10 split: 210 / 242 clean curves.
* V25 vs the earlier prototype deltas are frozen in
  `data/benchmarks/v25_full_benchmark.json`.

## Update — 28 Dec 2026 (paper ↔ release one-to-one pass)

The following additional mismatches were found by diffing the corrected
manuscript against the frozen release artifacts and have been applied to
`manuscript_corrected/`.

### Numerical corrections

1. **LFA-467 2023+ MedAPE.**  The paper reported `2.85%`, which is the MedAPE of
   the earlier prototype.  The V25 benchmark value is `3.6154%`; Table 1 and
   the Results now say `3.62%`.
2. **Third-party corpus count.**  The 17,130-curve analysis corpus contains
   `462` third-party curves, not `463`; the external replay contains `463` raw
   records, of which 11 overlap training and 452 remain clean.  Methods now
   states both numbers explicitly.
3. **LFA leave-one-archive-out.**  Methods said `20` archives; Fig. 6h and the
   frozen JSON use `30` multi-curve archives.  Fixed to 30.
4. **Single-point placement sensitivity.**  Discussion said “over 55%”; the
   frozen sweep gives `69.7%`.  Fixed to “nearly 70%”.
5. **CPU latency.**  Discussion said `0.6–0.7 ms/curve`; the frozen latency is
   `0.559 ms/curve` batched.  Fixed to `0.56 ms/curve`.
6. **Unmodulated-interval under-coverage.**  The paper said `86.8–88.5%`; the
   frozen multi-level audit gives `46.6–68.5%` at the 90% level.  Fixed.
7. **Inclusive LFA two-probe value.**  The paper reported `0.9509` from the
   earlier prototype; the V25 inclusive mixed protocol is `0.9417`.  Fixed in
   Table 1 and the Results.
8. **MSE-collapse range.**  The paper mixed `86–95%` and `87–96%`; the exact
   frozen range is `86.6–95.6%`.  Unified.
9. **Near-duplicate sensitivity.**  The release finds 17 external near
   duplicates (not 25 unseen + 17 external) and reports `+0.0013` external and
   `+0.0599` new-10.  The sentence now reports these values.
10. **Table 2 new-10 tail.**  P95 APE is `49.0% → 31.1%` (pure UQ), not
    `28.9%`; the B=1.0 RMSE change is `−7.9%`, not `−6.6%`.  Third-party
    `>15%` error is `13.7%` (pure UQ), not `13.6%`.  Fixed.
11. **Fig. 1f caption.**  “46.84% versus non-Umklapp 53.16%” was a wording
    error; the complement is the non-monotonic/rising share.  Fixed.
12. **LFA composition split.**  The raw archive’s 125/35 `has_chem` split is not
    present in the de-identified bundle, where all 160 curves are
    composition-blind.  The Methods now says this explicitly.

### Structural corrections

13. **Supplementary Note S1 / Table S1.**  Replaced the 16-basis exploratory
    definitions with the 10 bases implemented in `phys_basis_v25`: damped
    cold-slope, power-law log-slope, reciprocal 1/T, Callaway saturation,
    anharmonic curvature, 0.20 eV and 0.40 eV bipolar, radiative T³,
    cryogenic turnover, and Debye C_p.  The rank-9 caveat is retained.
14. **Supplementary Note S2.**  Corrected the hyperparameters to the code:
    basis_net 3 bags × 144 hidden × 28 epochs; slope_net 3 bags × 96 hidden ×
    24 epochs; nine tree regressors (not five); LightGBM 1,200 trees and
    XGBoost 1,000 trees with λ = 10.0.
15. **Wrong table citation.**  The V25 ablation sentence cited Table S15;
    it now cites Table S23, the V25 ablation table.
16. **Archival labels.**  Tables S6, S8 Part B, S9, and S15 now state that
    their 16-basis numbers are the archival exploratory prototype, not
    `PhysBasisOp-V25`.
17. **V21 removal.**  The main text and Table 1 no longer quote V21 numbers;
    the LFA comparison is against the frozen V25, clipped cold-slope,
    no-basis GBDT, MLP baselines, and `PureSlope`.
18. **S8 feature inventory.**  The V25 tree encoder has 97 scale-invariant and
    102 κ-extended features (the V21 encoder had 87/92); S8 Part A now reports
    the V25 dimensions and appends the 10 basis columns explicitly.
19. **Fig. 1h binomial p.**  The quoted `p = 2.68 × 10^-45` is not reproduced by
    a binomial or Fisher test on the frozen corpus.  The exact two-sided
    binomial test of `69/1,004` against the corpus upturn rate `4,041/17,130`
    gives `p = 4.32 × 10^-45`; the paper now quotes that value and names the
    test.  The effect size (`6.87%`, `3.43×`) is unchanged.
20. **Fig. 6h V21 bar.**  The submitted figure retained a V21 2023+ bar while
    the text no longer discusses V21.  The bar has been removed from the
    corrected Fig. 6; all V25 bars and the 30-archive jackknife range are
    unchanged.  This is the only non-metadata difference from the submitted
    figure.

## Update — 31 Dec 2026 (release-engineering and replay pass)

21. **Config portability.** `code/pulse_therm/config.py` no longer hardcodes the
    author's `D:` path and no longer creates directories at import time.  All
    paths resolve from the release root, so the package runs from any checkout
    and on Linux/macOS.
22. **Manifest integrity.** `MANIFEST.sha256` is now a shipped baseline.
    `run_all` does not rewrite it, `verify` checks both hashes and coverage
    (unlisted/stale files), and `make_manifest --check` provides a standalone
    audit.  The previous "write then verify" loop could not detect edits.
23. **Replayed supplementary numbers.** S2, S3, S4, S11, S12, and S14 are now
    regenerated from the corpus by `run_all`; the manuscript values match the
    replayed CSVs.  S6 was replaced by a paired V25 thermal/electrical
    sensitivity (increments `+0.0007` unseen, `+0.0028` external).  The old
    archival `+0.031 / +0.052` claim is gone.
24. **S4/S12 corrected.** The S4 16-basis row is now `53.07 / 80.90 / 94.05` on
    the archived 3,670-curve public split; the ten-basis rows use the locked
    model on 3,819 curves.  S12 is the held-out 10,804-train / 1,943-unseen
    replay (`d=2` prefix MedAPE `3.81%`; V-shape P95 `7.92% → 3.22%`).
25. **CPU latency.** S17's canonical core predictor is `0.6688 ms/curve`
    (`1.44 s` for 2,153 curves / 20,352 points) and `53.1 ms` single-curve
    median.  The Discussion now quotes S28's end-to-end feature+UQ path:
    `1.076 ms/curve` batched and `47.58 ms` single (`44,136x`).  The earlier
    `0.56` and `0.67 ms/curve` entries above are superseded; the S17 and S28
    timings are separate runs and are not directly comparable.
26. **Peer-review response suite.** Six scripts in
    `code/v25/exp_peerreview_response/` are wired into `run_all`.  Exp1 now
    reproduces `new10 = 0.1313` (not the stale `0.1071`), and its internal
    tree-stream row is labelled `V25 tree stream (internal, gated)` so it is not
    confused with the separately retrained no-basis GBDT of Table S23.  Exp2
    states that its fast linear/Hermite probe update is a ranking/wall-time
    surrogate, not the canonical `0.5(PCHIP+GP)` protocol of Table 2.  Exp5b
    uses the same three-run mean and 20,352-point cohort as Table S17.
27. **Clean public tree.** Unreachable v8–v24 scripts, `__pycache__`,
    `catboost_info`, build logs, and external manuscript paths were removed
    from the release.  The removed files are archived outside the release
    (`release_legacy_code_20261231/`) for provenance, not shipped.
28. **Table 2 new-10 rounding.** The B=1.0 difference is `+0.0273`
    (0.8160 − 0.7888 = 0.0272 before rounding; the release computes it from
    unrounded scores).  The manuscript and Table 2 now use `+0.0273`
    consistently, and `release.check_paper` checks every Table 2 row.


## 31 Dec 2026 reconciliation (23-page version)

29. **Manuscript set replaced.**  The release now ships the 23-page main text
    and 47-page Supplementary Materials (Tables S1–S31), not the earlier
    33-page draft.  `manuscript_corrected/` was removed; `manuscript/` is the
    single reference tree.  `check_paper` parses all 31 tables.
30. **S24 rebuilt on clean cohorts.**  The earlier table mixed raw task bundles
    (anchors included, external unfiltered) with the clean benchmark, printing
    `0.7036 / 0.6727 / 0.1071`.  It now uses the same scored queries as S29:
    `0.7034 / 0.6733 / 0.1313`, with `N = 2,036 / 1,571 / 14,118 / 1,048 /
    1,863 / 642`.  The row is renamed “ThermoFlow tree stream (gated, no basis
    inputs)” and the caption says it is not the retrained no-basis GBDT of S23.
31. **S27 rebuilt on clean cohorts.**  At 0% anchor noise the table printed
    `0.7036`; it now prints `0.7034` and the matching cold-slope/MedAPE/dT01
    values from `exp4a_*.csv` (`11,351` points below 40 K, `0.4474`, `11.20%`).
32. **S7 new-10 subtotal.**  The subtotal MedAPE `7.65%` was a per-source value
    from `sysTEm_This Work`; the pooled pointwise value is `9.27%`.  The main
    text now says `9.27%` in both places.
33. **Severe-failure range.**  `4.5–8.7-fold` overstated the weakest cohort:
    33.06% → 8.68% is `3.81×`.  The abstract, results and discussion now say
    `3.8–8.7-fold`.
34. **S24-consistent main-text roundings.**  `0.156 → 0.155`, `0.374 → 0.376`,
    `+0.020 → +0.019`; all match the regenerated `exp1_*.csv`.
35. **S30 rounding.**  The new-10 B=1.0 difference is `+0.0273`
    (0.8160 − 0.7888 unrounded `0.027258`), not `+0.0272`.
36. **S14 fully replayed.**  All eight power-law rows (including the two
    Θ_D rows) are regenerated by `release.replay_transport.py`; the earlier
    “six fixed rows + archival Debye rows” note no longer applies.
37. **Figure pipeline imported.**  `code/v25/figure_pipeline/` now contains the
    scripts that actually produced the submitted figures
    (`build_expanded.py`, `expand_panels.py`, `NE_expanded.py`, `S1.py`,
    `SI.py`).  `release.figures_manuscript` runs them and pixel-compares eight
    PDFs with `manuscript/`.  `Fig1_ThermoFlow.pdf`, `Fig4_Atlas.pdf` and
    `Fig7_Theory_Blind.pdf` are submitted artwork; the map labels them.
38. **Thermoelectric suite wired in.**  `run_ne_thermoelectric_suite.py` and
    `plot_ne_thermoelectric_fig.py` had a hardcoded `d:\...` root; both are now
    release-relative, the suite runs in `run_all` (`--skip-ne` to skip), and
    the draft figure is named `..._draft.pdf` so it cannot be confused with the
    manuscript Figure 4.
