**Revision notice.** STRICT.md supersedes earlier fixed two-probe descriptions, values and reproduction claims below.

# Known limitations and boundary results

These are not optional caveats.  Each one is reproduced by the release and
should appear in the paper, the response to reviewers, or both.

## 1. V25's advantage is narrow

On the large public cohorts V25 is essentially at the ensemble/interpolation
ceiling: unseen `0.7034`, external `0.6733`, seen-6 `0.6762`, new-10 `0.1313`.
The clear gains are non-Umklapp `0.8282` and local `0.6177` (local 2023+
`0.1034`).  The paper's Table S29 comparisons are against analytical baselines
(`1/T`, constant, cold slope, PureSlope), not against every trained model.

## 2. A no-basis GBDT beats V25 on the external cohort

External clean:

* V25: `0.6733`
* no-basis GBDT: `0.6973`
* difference: `−0.0240`, Holm-corrected `p = 0.036`

This is a genuine architecture boundary: under cross-database shift, the
bounded basis can hurt relative to a flexible tree ensemble.  The manuscript
reports the reversal in the ablation paragraph and in Table S23, and still
highlights the local cohort, where the basis wins.

## 3. The 10 new databases are hard

* Pooled zero-shot: `0.1313` (95% CI `[−0.712, 0.410]`).
* Two-probe mix: `0.8247` (95% CI `[0.684, 0.926]`).
* CarbonTE: `−8.47` (MedAPE 54.3%).
* Tetrahedrite: `−1.71` (MedAPE 6.3%).
* MgFeO: `0.124`, FeAlloy `0.314`, HH_2026 `0.158`.

The two-probe gain is large and real.  The zero-shot claim for new databases
must be phrased as “weak but positive on average, with two clear failures”,
not as broad generalization.

## 4. Strict two-probe results

PCHIP leads on unseen publications and non-Umklapp curves. V25 leads on external and local curves. See STRICT.md.

## 5. Near-duplicate sensitivity

The canonical clean removes exact DOI/fingerprint overlaps but not near
duplicates.  A 16-point log-shape audit finds 17 near-duplicate external curves
(7 Tetrahedrite, 1 UCSB_MRL, 9 Starrydata2).  Removing them changes:

* external: `0.6733 → 0.6746` (+0.0013),
* new-10: `0.1313 → 0.1912` (+0.0599).

The new-10 change is material.  Report both numbers or remove the 17 curves
from the primary evaluation.

## 6. Third-party “independence” is tiered, not binary

The 16 sources are not independent:

* 6 are held-out subsets of databases that contributed training curves
  (`teMatDb`, `sysTEm` family): 210 clean curves.
* 10 are new databases: 242 clean curves.
* Seven source pairs share normalized DOIs (KRICT ↔ sysTEm_ESTM: 6;
  HH_2026 ↔ Starrydata2: 10; etc.).
* 30 external records have `ref:` or empty DOIs; only one reference tag is
  mapped to a canonical DOI.

Always report the 6/10 split.  Never pool all 16 and call the result
“independent third-party validation”.

## 7. Basis rank is 9, not 10

`recip_t` and `alloy_sat` are both proportional to `1 − T1/Tq` at high
temperature.  The pairwise correlation is `1.000`, and their active/share
percentages are identical.  The manuscript already states this; the release
keeps the same caveat.

## 8. Conformal coverage is cohort-dependent

| Cohort | 90% interval coverage |
|---|---:|
| Unseen | 90.07% |
| External | 91.15% |
| Starrydata2 | 91.46% |
| Seen-6 | 91.22% |
| New-10 | 88.78% |
| Non-Umklapp | **86.31%** |
| Local | 91.74% |

The abstract's “90.1–91.7%” refers to unseen/external/local.  It is false for
the 78-curve non-Umklapp holdout.  State the cohort set.

## 9. Active acquisition has a failure at B = 1.0

At half budget, UQ×risk cuts RMSE by 26–51% vs random on unseen/external/
third-party/new-10.  At full budget:

| Cohort | Adaptive − uniform $R^2_\Delta$ |
|---|---:|
| Unseen | **−0.0150** |
| External | +0.0167 |
| Third-party | +0.0101 |
| New-10 | +0.0273 |

The “same budget beats uniform” claim holds externally, not on unseen.  Report
the unseen reversal.

## 10. Local temporal drift and privacy

* 2023+ chronological: V25 `0.1034` (95% CI `[−0.127, 0.347]`).
  The CI crosses zero; this is a drift bound, not a success.
* Raw LFA-467 traces and customer/operator fields are not released.  The
  de-identified bundle supports evaluation but not instrument-level
  re-processing.
* Archive groups are hashed; leave-one-archive-out splits cannot be re-derived
  from the bundle alone.

## 11. Training is not bitwise reproducible

The locked checkpoint is authoritative.  A fresh training run uses fixed seeds
but thread/GPU nondeterminism; compare with tolerances, not hashes.  The release
does not claim bitwise retraining.

## 12. Small per-source sample sizes

Several per-source R² values are computed on 2–11 curves (Bi2Te3 2, SrTiO3 3,
CarbonTE 4, CeCoAl4 4, FeNiSi 4, MgFeO 5, Y2Te3 8, sysTEm_ESTM 8,
sysTEm_Extended MRL 8).  These are descriptive, not stable estimates.
