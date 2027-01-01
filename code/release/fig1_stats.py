"""Recompute the corpus-level numbers quoted in the Fig. 1 caption.

These are deterministic functions of ``data/corpus/corpus_curves.parquet``:
curve/point/source counts, the 250-375 K overlap window, and the >15 W/mK
upturn audit with an exact two-sided binomial test against the corpus rate.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import beta, binomtest

from . import config


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    lo = 0.0 if k == 0 else beta.ppf(alpha / 2, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(1 - alpha / 2, k + 1, n - k)
    return float(lo), float(hi)


def main():
    d = pd.read_parquet(config.DATA / "corpus/corpus_curves.parquet")
    n_curves = len(d)
    n_points = int(sum(len(np.asarray(x)) for x in d.t))
    n_sources = int(d.source.nunique())
    overlap = int(((d.T1 <= 375) & (d.Tmax > 430)).sum())
    hi = d[d.kap > 15]
    n_hi = len(hi)
    k_hi = int((hi["shape"] == "upturn").sum())
    p_hi = k_hi / n_hi
    p_all = float((d["shape"] == "upturn").mean())
    lo, up = clopper_pearson(k_hi, n_hi)
    p_binom = float(binomtest(k_hi, n_hi, p_all, alternative="two-sided").pvalue)
    rows = [
        ("curves", n_curves),
        ("temperature_points", n_points),
        ("sources", n_sources),
        ("overlap_records_250_375K", overlap),
        ("high_kappa_curves_gt15", n_hi),
        ("high_kappa_upturns", k_hi),
        ("high_kappa_upturn_pct", 100 * p_hi),
        ("high_kappa_upturn_ci_lo_pct", 100 * lo),
        ("high_kappa_upturn_ci_hi_pct", 100 * up),
        ("corpus_upturn_pct", 100 * p_all),
        ("suppression_ratio", p_all / p_hi),
        ("binomial_p_vs_corpus_rate", p_binom),
    ]
    out = pd.DataFrame(rows, columns=["quantity", "value"])
    path = config.TABLES / "fig1_stats.csv"
    out.to_csv(path, index=False)
    print(out.to_string(index=False))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
