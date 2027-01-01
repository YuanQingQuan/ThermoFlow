# Data provenance

## 1. Frozen file hashes

| File | Bytes | SHA-256 |
|---|---:|---|
| `data/public/train.parquet` | 6,614,068 | `5040bf687fc4ffa2bb71de5728d85ecf748aebcc6a6493dc30ca8632347f6e3e` |
| `data/public/val.parquet` | 1,322,872 | `ef3816dda6c5745b6fa8ac43c467ac373184e84cf9c82c0132b40e2d042cef01` |
| `data/public/oot_strict.parquet` | 1,264,842 | `1bd3c452781b3586a70c973bc3e3c40d9392061b5f8de32f8884705a858dcc78` |
| `data/public/external.parquet` | 781,262 | `561f6037787eb51f6210c216b6a6db3b7842191a4140125745f526ff1f591d05` |
| `data/public/anomaly_holdout.parquet` | 37,444 | `e1136ab7383810d6152ada77b6bf52a497ff30627aac0c603af5c090b6e58675` |
| `data/local/lfa467_eval_tasks.npz` | 664,879 | `8c3505075d27aa95cb32483f393e641bcc1470a1be329b7b49474238ee91c088` |
| `models/v25_locked.joblib` | 19,204,731 | `65178714524860f6e135ad1a199f1a3c95472200da99a9c2c5ab39f815d015ce` |
| `data/benchmarks/v25_full_benchmark.json` | 38,249 | `b9a29b7e5bfaf282519fe49ca77d473cc507bf451a23743257b72330fb98c73b` |

`MANIFEST.sha256` extends this list to every frozen source, data, model, asset,
and documentation file in the release.

## 2. Public corpus

The manuscript's working corpus is

* **17,130** experimental κ(T) curves,
* **5,195** normalized DOIs,
* **186,758** temperature points,
* temperature range 250–1,200 K, κ ≤ 5,000 W m⁻¹ K⁻¹,
* at least four points per curve, κ-only channel for the figure corpus.

The machine-learning partitions are

| Partition | Curves | DOIs | Points |
|---|---:|---:|---:|
| Train | 13,202 | 3,693 | 186,108 |
| Validation | 2,567 | 676 | 36,889 |
| Unseen (OOT strict) | 2,490 → 2,153 after query/anchor filter | 496 | 20,352 scored points |
| External (all) | 1,517 | 616 | 17,136 |
| External (clean) | 1,506 | 608 | 17,029 |
| Non-Umklapp holdout | 78 | 9 | 650 |
| Local LFA-467 | 160 | 43 archives | 642 |

The external clean cohort removes 11 curves whose normalized DOI or unified
SHA-256 fingerprint appears in train+val (10 DOI overlaps + 2 fingerprint
overlaps, one curve counted twice).  Unseen has **zero** DOI and fingerprint
overlaps with train+val.

The thermoelectric screening cohort (S31, Fig. 4) is a subset of the same
partitions with paired measured κ(T), S(T), and σ(T): **1,755** curves
(1,054 unseen + 701 external clean), after excluding 15 records with
non-physical units and requiring `zT_max ≤ 4.0`.  No new data source is
introduced; `run_ne_thermoelectric_suite.py` reads the parquets in
`data/public/` and the frozen point tables in `data/probes_v25/`.

## 3. Third-party libraries

The 16 non-Starrydata2 sources split into:

| Tier | Sources | Raw curves | Clean curves |
|---|---:|---:|---:|
| `seen_6_libs` (database also present in training) | 6 | 212 | 210 |
| `new_10_dbs` (new databases) | 10 | 251 | 242 |
| `starry_holdout` | 1 | 1,054 | 1,054 |
| **Total** | **17** | **1,517** | **1,506** |

`seen_6_libs` means the *database family* is present in the training corpus
(`teMatDb`, 166 training curves; `sysTEm`, 536 training curves, including its
ESTM/This Work/Extended MRL subsets).  It does **not** mean DOI overlap; all
third-party DOIs are disjoint from train+val after normalization.  Do not call
these six "independent".

`new_10_dbs` is the only tier that can be called new-database zero-shot:
Tetrahedrite_2025, HH_2026_Z23333947, FeAlloy_Z3962827, Y2Te3_2024_Z13493255,
MgFeO_Z17284226, CarbonTE_Z7528939, CeCoAl4_Z8112877, FeNiSi_Z17184617,
SrTiO3_Dryad4s6mn56, Bi2Te3_2021_Z6961777.

### Shared DOIs among third-party sources

Seven source pairs share normalized DOIs, including KRICT_ESTM ↔ sysTEm_ESTM
(6 DOIs), HH_2026 ↔ Starrydata2_Unseen (10 DOIs), and teMatDb ↔ sysTEm_This Work
(1 DOI).  The per-source table reports a `shared_doi_with_other_source` flag.
This is why "16 independent libraries" is not a defensible phrase.

### Dataset identifiers and terms

This release does **not** relicense any third-party data.  Each source remains
under the terms of its deposit or publication; users must cite the original
work.  The table lists the identifier encoded in the source name and the
canonical record where one is known.  “Deposit terms” means the license shown
on that record (commonly CC BY 4.0 for Zenodo deposits, but the record is
authoritative and must be checked before redistribution).

| Source | Tier | Identifier | Terms |
|---|---|---|---|
| `Starrydata2_Unseen` | `starry_holdout` | Starrydata2 (Katsura et al.) | Starrydata2 terms of use |
| `Tetrahedrite_2025` | `new_10_dbs` | `10.5281/zenodo.17692053` | Deposit terms |
| `HH_2026_Z23333947` | `new_10_dbs` | `10.5281/zenodo.23333947` | Deposit terms |
| `FeAlloy_Z3962827` | `new_10_dbs` | `10.5281/zenodo.3962827` | Deposit terms |
| `Y2Te3_2024_Z13493255` | `new_10_dbs` | `10.5281/zenodo.13493255` | Deposit terms |
| `MgFeO_Z17284226` | `new_10_dbs` | `10.5281/zenodo.17284226` | Deposit terms |
| `CarbonTE_Z7528939` | `new_10_dbs` | `10.5281/zenodo.7528939` | Deposit terms |
| `CeCoAl4_Z8112877` | `new_10_dbs` | `10.5281/zenodo.8112877` | Deposit terms |
| `FeNiSi_Z17184617` | `new_10_dbs` | `10.5281/zenodo.17184617` | Deposit terms |
| `SrTiO3_Dryad4s6mn56` | `new_10_dbs` | `10.5061/dryad.4s6mn56` | Dryad terms |
| `Bi2Te3_2021_Z6961777` | `new_10_dbs` | `10.5281/zenodo.6961777` | Deposit terms |
| `teMatDb_v1.1.6` | `seen_6_libs` | `10.5281/zenodo.15518036` | Deposit terms |
| `sysTEm_This Work` | `seen_6_libs` | `10.1007/s40192-026-00446-5` | Publication terms |
| `sysTEm_ESTM` | `seen_6_libs` | `10.1007/s40192-026-00446-5` | Publication terms |
| `sysTEm_Extended MRL` | `seen_6_libs` | `10.1007/s40192-026-00446-5` | Publication terms |
| `KRICT_ESTM` | `seen_6_libs` | ESTM-derived; provenance unresolved | Source terms; not independent |
| `UCSB_MRL` | `seen_6_libs` | MRL-derived; provenance unresolved | Source terms; not independent |

The last two rows share normalized DOIs with other sources and are retained
only as descriptive subsets; they are never counted as independent validation.

### Near duplicates

A 16-point log-shape match (max |Δlog κ| ≤ 0.012, ptp ≤ 0.014) against the
training corpus finds **17** external curves: 7 Tetrahedrite, 1 UCSB_MRL, and 9
Starrydata2_Unseen.  The frozen evaluation does not remove them (the canonical
clean only removes exact DOI/fingerprint overlaps).  Sensitivity:

| Cohort | All | Excluding near-duplicates |
|---|---:|---:|
| External clean | 0.6733 | 0.6746 |
| New-10 clean | 0.1313 | 0.1912 |

The new-10 sensitivity is material; report it.

## 4. Local LFA-467 data

The raw archive is **not** included.  `dataset/measurements.csv` contains
customer, operator, and laboratory fields, and `lfa467_raw_curves.parquet` is
108.6 MB of instrument traces.  Neither is needed to reproduce the paper's
local metrics.

`data/local/lfa467_eval_tasks.npz` contains the exact task arrays used by the
frozen model:

* `support_T`, `support_logalpha`, `query_T`, `target`,
* `mat_feats` (23 columns), `sup_wave` (18 columns), `curves` (128-point
  support waveforms),
* `is_alpha`, `is_synthetic`, `sup_elec`, `q_elec`,
* `years` (needed only for the 2023+ chronological slice),
* `families`, `is_reference`,
* random pseudonyms `mids` and `groups` (`cur_XXXX`, `grp_XX`),
* the packed `Curves` fields (`valid`, `t`, `target`, `support`, `measured`,
  `noise`, `x`, `group`, `family`, `shape`, `formula`, `specimen`, `synthetic`,
  `parent`).

Customer, operator, and lab fields are absent.  Specimen and archive labels
are random pseudonyms; no hash of `mment_id` or `db` is shipped, so the bundle
cannot be joined back to the instrument archive by hashing.  The old→new
mapping is held by the authors and is not released.  This is pseudonymization,
not a guarantee against an adversary who already holds the raw archive: the
numeric curves can in principle be matched by value.  The raw archive itself
is not released.

The 128-point `curves` arrays are **de-identified, normalized support
waveforms**, not raw instrument transients.  They preserve the shape needed for
the Fig. S2f illustration but do not contain the original Cape–Lehmann fit
residuals, pulse-energy records, or detector calibration.  Instrument-level
re-processing from raw traces is therefore out of scope for this bundle.

The Cp/rho audit uses `data/auxiliary/cp_rho_corpus.parquet` (830 rows) plus
`cp_rho_v11_additions.parquet` (26 rows); 588 curves satisfy the inclusion rule
(finite `T ≥ 250 K`, `Cp > 10 J kg⁻¹ K⁻¹`, at least four points) and contribute
11,969 points.  The exact rule and column definitions are in
`docs/DATA_DICTIONARY.md`.

## 5. Split and leakage invariants

* Train/val/oot/holdout are DOI-disjoint; the manifest records zero pairwise
  DOI overlaps.
* `fit_public_zero_leakage` asserts `trained_on_local == False`.
* The local bundle is used only for evaluation, never for fitting, model
  selection, or conformal calibration.
* The external cohort is not used for training or model selection.  It was used
  in the V25 paper's evaluation only.
* The 6 seen-library subsets are reported separately because their *database*
  contributed training curves, even though their DOIs are disjoint.

## 6. Source citations

The public data derive from Starrydata2 and the third-party databases cited in
the manuscript, including:

* Katsura et al., Starrydata2 (thermoelectric property database).
* Tang et al., sysTEm.
* Ryu et al., teMatDb.
* Na et al., ESTM.
* Gaultois et al., MRL.
* Quiterio et al., Tetrahedrite_2025.
* The Zenodo/Dryad deposits named in the per-source table.

Each source retains its original license.  Users must cite the original
database papers when reusing these files.  The de-identified LFA-467 bundle is
provided for peer review and reproduction of the published study; it is not a
general-purpose LFA benchmark.

## 7. Data dictionary

Column-level definitions for every shipped parquet, npz, and benchmark JSON are
in `docs/DATA_DICTIONARY.md`.
