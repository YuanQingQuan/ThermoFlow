# Data are on Zenodo

This GitHub repository contains code, docs, and the locked checkpoint.  The
data are **not** duplicated here, and the manuscript is not included.

Download the Zenodo record:

```
DOI: 10.5281/zenodo.25869937   (https://doi.org/10.5281/zenodo.25869937)
```

Then extract the archive so the repository root contains:

```
data/public/          train / val / oot_strict / external / anomaly_holdout
data/probes_v25/      frozen V25 point predictions
data/local/           pseudonymized LFA-467 evaluation bundle
data/blind/           prospective blind cohort
data/benchmarks/      frozen benchmark, BTE, and blind JSON/CSV
data/corpus/          17,130-curve figure corpus
data/auxiliary/       Cp/rho corpora
data/archive/         frozen archival artifacts
assets/figure_data/   arrays needed to redraw the figures
outputs/              tables, figures, replay evidence, verification
```

Then run:

```bash
cd code
python -m release.verify
```

`release.check_paper` requires the manuscript sources, which are not included.

## Privacy note

The local LFA-467 bundle contains no customer, operator, laboratory, sample, or
archive-path fields.  Curve and archive identifiers are random pseudonyms
(`cur_XXXX`, `grp_XX`); no hash of the original identifiers is shipped and the
old→new mapping is withheld.  The raw instrument archive is not released.

The public cohorts are published literature data (Starrydata2 and the cited
third-party databases); their source licenses remain in force.
