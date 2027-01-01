# ThermoFlow — code repository

Code, documentation, and the locked checkpoint for

> **Physics-informed operator learning accelerates high-temperature thermal
> characterization and uncovers transport regularities**
> ThermoFlow Authors, *Science Advances* (2026).

This repository is the **code half** of a two-part release:

| Where | What |
|---|---|
| **GitHub (this repository)** | Code, docs, locked checkpoint, requirements. |
| **Zenodo** | De-identified data, frozen point predictions, figure assets, generated outputs, and a self-contained archive with a DOI. |

The manuscript itself is **not** included in either package; cite the published
article.  The Zenodo DOI will be inserted here before publication:
`10.5281/zenodo.TBD` (placeholder — check `data/README.md`).

## What is here

```
code/
  pulse_therm/         frozen learning library
  v25/                 training, audit, benchmark, figure, thermoelectric scripts
  v25/figure_pipeline/ scripts that produced the submitted figures
  release/             reproduction layer: tables, audit, verify, run_all
docs/                  item-by-item paper↔artifact map and data documentation
models/
  v25_locked.joblib    authoritative checkpoint (19 MB)
data/README.md         how to obtain the data from Zenodo
requirements-lock.txt  pinned Python 3.13 environment
```

## Quick start (code only)

```bash
python -m pip install -r requirements-lock.txt
cd code
python -m release.make_manifest --check   # checks the code tree against MANIFEST.sha256
```

Full verification needs the data archive (below):

```bash
# after extracting data/, assets/, and outputs/ into the repository root
cd code
python -m release.verify       # model, anchoring, point-level predictions, figures, hashes
python -m release.run_all      # end-to-end reproduction (does not retrain; skips paper checks)
```

`release.check_paper` is a paper↔artifact auditor.  It requires the manuscript
sources, which are not part of this repository, so it is not runnable here.

## Data (Zenodo)

The GitHub repository deliberately does **not** redistribute the third-party
datasets. Download the Zenodo record and extract `data/`, `assets/`, and
`outputs/` into this directory. The expected layout and checksums are in
`docs/DATA_PROVENANCE.md` and `data/README.md`.

The local LFA-467 evaluation bundle is **pseudonymized**: customer, operator,
lab, sample, and archive-path fields are removed; curve and archive labels are
random pseudonyms (`cur_*`, `grp_*`) and the mapping is withheld. The raw
instrument archive is not released.  No personal data from the LFA archive are
included; the manuscript is not distributed here.

## Scope of the guarantee

* Exact: the locked checkpoint, frozen point predictions, tables, and the eight
  scripted figures.
* Replayed: S2/S3/S4/S6/S11/S12/S14 and the peer-review/thermoelectric tables.
* Provided, not bitwise: retraining (`code/v25/train_v25_final.py`).
* The manuscript PDF/source and submitted artwork are not distributed; the
  generated data panels remain in `outputs/figures/manuscript/`.

See `docs/PAPER_RELEASE_MAP.md` for the full map.

## License

Code: MIT for the authors' own code.  Data: the original source licenses apply;
see `docs/DATA_PROVENANCE.md` in the Zenodo archive.  The de-identified local
bundle is provided for peer review and reproduction of the published study only.

## Citation

Please cite the published article and the original data sources listed in the Zenodo
record.  A machine-readable citation will be added with the DOI.
