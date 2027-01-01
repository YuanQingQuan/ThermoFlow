"""
Experiment 2: Completely Independent Prospective Blind Validation of Both Empirical Regularities.
Sources (strictly 0% DOI overlap with the frozen 17,130-curve corpus):
  - Cohort B1: Prospective temporal release 20261201_starrydata2 (10.6084/m9.figshare.35162644.v1),
               filtered strictly to DOIs absent from corpus_curves.parquet.
  - Cohort B2: Three independent non-Starrydata2 Zenodo experimental datasets:
               (a) 10.5281/zenodo.13493255 (Y2Te3 / Y2.11Te3Biy, 2024)
               (b) 10.5281/zenodo.18756191 (GeTe & C-doped GeTe, 2026)
               (c) 10.3390/nano11082053 / zenodo.6961777 (Bi2Te3 Hydro/Polyol)
               The SrTiO3 deposit referenced in an earlier draft is not part of
               this release and does not enter any reported statistic.
"""
import json
import pathlib
import re
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, spearmanr, binomtest, beta as beta_dist

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "data" / "benchmarks"
CORPUS_PATH = ROOT / "data" / "corpus" / "corpus_curves.parquet"
SD_PATH = ROOT / "data" / "blind" / "starrydata_20261201_selected.csv.gz"
ZEN_BASE = ROOT / "data" / "blind" / "zenodo"


def norm_doi(s) -> str:
    if not isinstance(s, str):
        return ""
    s = s.strip().lower()
    s = re.sub(r"^https?://(dx\.)?doi\.org/", "", s)
    return s.strip()


def clopper_pearson(k: int, n: int, alpha: float = 0.05):
    if n == 0:
        return [None, None]
    lo = 0.0 if k == 0 else float(beta_dist.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(beta_dist.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return [round(lo, 4), round(hi, 4)]


def classify_kappa_curve(T: np.ndarray, K: np.ndarray):
    """Frozen morphology classifier matching main corpus protocol (T >= 250 K, >= 4 pts)."""
    order = np.argsort(T)
    T = T[order]
    K = K[order]
    # Deduplicate same T by mean
    uniq_T, inv = np.unique(T, return_inverse=True)
    if len(uniq_T) < len(T):
        K_m = np.zeros_like(uniq_T, dtype=float)
        for i in range(len(uniq_T)):
            K_m[i] = float(np.mean(K[inv == i]))
        T, K = uniq_T, K_m

    mask = (T >= 250.0) & (K > 0.0) & (K <= 5000.0) & np.isfinite(T) & np.isfinite(K)
    T, K = T[mask], K[mask]
    if len(T) < 4 or (T[-1] - T[0]) < 30.0:
        return None

    # Power-law fit: ln K = a - beta * ln T
    lnT = np.log(T)
    lnK = np.log(K)
    slope, intercept = np.polyfit(lnT, lnK, 1)
    beta_pl = float(-slope)
    pred = intercept + slope * lnT
    ss_res = float(np.sum((lnK - pred) ** 2))
    ss_tot = float(np.sum((lnK - np.mean(lnK)) ** 2))
    r2_pl = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0
    strict_1_over_T = bool((0.8 <= beta_pl <= 1.2) and (r2_pl >= 0.95))

    # Noise-tolerant morphology classification (relative change threshold 2%)
    i_min = int(np.argmin(K))
    i_max = int(np.argmax(K))
    drop_before_min = (K[0] - K[i_min]) / max(K[0], 1e-12)
    rise_after_min = (K[-1] - K[i_min]) / max(K[i_min], 1e-12)
    rise_before_max = (K[i_max] - K[0]) / max(K[0], 1e-12)
    drop_after_max = (K[i_max] - K[-1]) / max(K[i_max], 1e-12)

    if i_min > 0 and i_min < len(K) - 1 and drop_before_min > 0.02 and rise_after_min > 0.02:
        shape = "v_upturn"
    elif i_max > 0 and i_max < len(K) - 1 and rise_before_max > 0.02 and drop_after_max > 0.02:
        shape = "nonmono_peak"
    elif (K[-1] - K[0]) / max(K[0], 1e-12) < -0.02 and rise_after_min <= 0.02:
        shape = "mono_dec"
    elif (K[-1] - K[0]) / max(K[0], 1e-12) > 0.02 and drop_after_max <= 0.02:
        shape = "mono_inc"
    else:
        shape = "flat_or_other"

    return {
        "n_pts": int(len(T)),
        "T_min_grid": float(T[0]),
        "T_max_grid": float(T[-1]),
        "kappa_T1": float(K[0]),
        "T_kmin": float(T[i_min]),
        "shape": shape,
        "beta_pl": beta_pl,
        "r2_pl": r2_pl,
        "strict_1_over_T": strict_1_over_T,
        "is_upturn": shape == "v_upturn",
    }


def parse_array_str(s):
    if not isinstance(s, str):
        return np.array([])
    s = s.strip().strip("[]")
    if not s:
        return np.array([])
    try:
        return np.fromstring(s, sep=",")
    except Exception:
        return np.array([])


def extract_seebeck_peak(T: np.ndarray, S: np.ndarray):
    order = np.argsort(T)
    T, S = T[order], np.abs(S[order])
    mask = (T >= 250.0) & np.isfinite(T) & np.isfinite(S)
    T, S = T[mask], S[mask]
    if len(T) < 4:
        return None
    i_pk = int(np.argmax(S))
    if 0 < i_pk < len(T) - 1:
        # Interior peak with at least 1% drop on both sides or strict interior max
        return float(T[i_pk])
    return None


def parse_zenodo_independent(existing_dois: set):
    """Parse the 3 independent non-Starrydata2 Zenodo datasets that contribute curves."""
    records = []

    # (a) 10.5281/zenodo.13493255 (Y2Te3 & Y2.11Te3Biy, 2024)
    doi_a = "10.5281/zenodo.13493255"
    if doi_a not in existing_dois:
        df = pd.read_excel(ZEN_BASE / "13493255" / "Data file.xlsx", sheet_name="Figure 2-Thermal and Electrical")
        # Inspect blocks: Figure 2a (cols 2..9), Figure 2b Seebeck? Let's locate headers dynamically
        # Scan rows for 'Thermal conductivity' and 'Seebeck'
        # For Figure 2a: row 2 has Temp(K), x=0.07, Temp(K), x=0.9, Temp(K), x=0.11, Temp(K), x=0.14
        # Let's extract all Temp(K) paired columns in Figure 2a (rows 3..15) and Figure 2d (cols 12..)
        for block_name, col_pairs in [
            ("Y2+xTe3", [(2, 3, "x=0.07"), (4, 5, "x=0.9"), (6, 7, "x=0.11"), (8, 9, "x=0.14")]),
        ]:
            for tc, kc, lbl in col_pairs:
                t_vals, k_vals = [], []
                for r in range(3, 18):
                    tv = pd.to_numeric(df.iloc[r, tc], errors="coerce")
                    kv = pd.to_numeric(df.iloc[r, kc], errors="coerce")
                    if np.isfinite(tv) and np.isfinite(kv) and tv >= 250:
                        t_vals.append(float(tv))
                        k_vals.append(float(kv))
                res = classify_kappa_curve(np.array(t_vals), np.array(k_vals))
                if res:
                    res.update({"source": "Zenodo_13493255_Y2Te3", "doi": doi_a, "sample": f"{block_name}_{lbl}", "T_Speak": None})
                    records.append(res)

    # (b) 10.5281/zenodo.18756191 (GeTe & C-doped GeTe, 2026)
    doi_b = "10.5281/zenodo.18756191"
    if doi_b not in existing_dois:
        pairs_b = [
            ("GeTeC19", "kT_GTC19.txt", "S(T)_P8GeTeC20_HT.txt"),
            ("GeTeR400", "kT_GTR400.txt", "S_HT_GeTeR400.txt"),
            ("GeTeR450", "kT_GTR450.txt", "S_HT_GeTeR450.txt"),
        ]
        for lbl, kf, sf in pairs_b:
            kp = ZEN_BASE / "18756191" / kf
            sp = ZEN_BASE / "18756191" / sf
            tk, kk = [], []
            for line in kp.read_text(errors="ignore").splitlines()[1:]:
                parts = line.split()
                if len(parts) >= 3:
                    try:
                        tv = float(parts[0])
                        kv = float(parts[2]) if len(parts) >= 4 else float(parts[1])
                        if tv >= 250 and kv > 0:
                            tk.append(tv)
                            kk.append(kv)
                    except Exception:
                        pass
            ts, ss = [], []
            if sp.exists():
                for line in sp.read_text(errors="ignore").splitlines()[1:]:
                    parts = line.split()
                    if len(parts) >= 2:
                        try:
                            tv = float(parts[0])
                            sv = float(parts[2]) if len(parts) >= 4 else float(parts[1])
                            if tv >= 250:
                                ts.append(tv)
                                ss.append(sv)
                        except Exception:
                            pass
            res = classify_kappa_curve(np.array(tk), np.array(kk))
            if res:
                res.update({
                    "source": "Zenodo_18756191_GeTe",
                    "doi": doi_b,
                    "sample": lbl,
                    "T_Speak": extract_seebeck_peak(np.array(ts), np.array(ss)) if len(ts) >= 4 else None,
                })
                records.append(res)

    # (c) 10.3390/nano11082053 (Bi2Te3 Hydro & Polyol)
    doi_c = "10.3390/nano11082053"
    if doi_c not in existing_dois:
        dfk = pd.read_excel(ZEN_BASE / "6961777" / "Figure8_ThermalTransport  Hydro-Polyol.xlsx", sheet_name="Figure8")
        dfs = pd.read_excel(ZEN_BASE / "6961777" / "Figure7_Transport  Hydro-Polyol.xlsx", sheet_name="FIgure7")
        for lbl, kc_t, kc_k, sc_t, sc_s in [("Bi2Te3_Hydro", 0, 1, 0, 2), ("Bi2Te3_Polyol", 3, 4, 4, 6)]:
            tk = pd.to_numeric(dfk.iloc[1:, kc_t], errors="coerce").dropna().to_numpy(dtype=float)
            kk = pd.to_numeric(dfk.iloc[1:, kc_k], errors="coerce").dropna().to_numpy(dtype=float)
            ts = pd.to_numeric(dfs.iloc[1:, sc_t], errors="coerce").dropna().to_numpy(dtype=float)
            ss = pd.to_numeric(dfs.iloc[1:, sc_s], errors="coerce").dropna().to_numpy(dtype=float)
            n = min(len(tk), len(kk))
            res = classify_kappa_curve(tk[:n], kk[:n])
            if res:
                ns = min(len(ts), len(ss))
                res.update({
                    "source": "Zenodo_6961777_Bi2Te3",
                    "doi": doi_c,
                    "sample": lbl,
                    "T_Speak": extract_seebeck_peak(ts[:ns], ss[:ns]),
                })
                records.append(res)

    return records


def main():
    print("Loading frozen 17,130-curve corpus DOIs...")
    dfc = pd.read_parquet(CORPUS_PATH, columns=["doi", "source"])
    existing_dois = set(norm_doi(d) for d in dfc["doi"].dropna().unique()) - {""}
    print(f"Existing corpus unique normalized DOIs: {len(existing_dois)}")

    # Parse 20261201_starrydata2 strictly for DOIs NOT in existing_dois
    print("Scanning 20261201_starrydata2 for strictly unseen post-freeze DOIs...")
    usecols = ["DOI", "sample_id", "composition", "prop_x", "prop_y", "x", "y"]
    kappa_curves = {}
    seebeck_curves = {}
    new_dois = set()

    for chunk in pd.read_csv(SD_PATH, usecols=usecols, chunksize=50000, low_memory=False):
        chunk["ndoi"] = chunk["DOI"].map(norm_doi)
        sub = chunk[(chunk["ndoi"] != "") & (~chunk["ndoi"].isin(existing_dois))]
        if len(sub) == 0:
            continue
        sub = sub[sub["prop_x"].str.lower() == "temperature"]
        for _, row in sub.iterrows():
            py = str(row["prop_y"]).strip().lower()
            if py not in ("thermal conductivity", "total thermal conductivity", "seebeck coefficient"):
                continue
            sid = int(row["sample_id"])
            ndoi = row["ndoi"]
            new_dois.add(ndoi)
            T = parse_array_str(row["x"])
            Y = parse_array_str(row["y"])
            if len(T) < 4 or len(T) != len(Y):
                continue
            # Filter to T >= 250 K BEFORE selecting longest curve per sample_id
            m250 = (T >= 250.0) & np.isfinite(T) & np.isfinite(Y)
            if py in ("thermal conductivity", "total thermal conductivity"):
                m250 = m250 & (Y > 0.0) & (Y <= 5000.0)
            T2, Y2 = T[m250], Y[m250]
            if len(T2) < 4:
                continue
            if py in ("thermal conductivity", "total thermal conductivity"):
                if sid not in kappa_curves or len(T2) > len(kappa_curves[sid][0]):
                    kappa_curves[sid] = (T2, Y2, ndoi, str(row["composition"]))
            else:
                if sid not in seebeck_curves or len(T2) > len(seebeck_curves[sid][0]):
                    seebeck_curves[sid] = (T2, Y2)

    print(f"Prospective 20261201_starrydata2 unseen DOIs: {len(new_dois)}, kappa samples: {len(kappa_curves)}, Seebeck samples: {len(seebeck_curves)}")

    b1_records = []
    for sid, (T, K, ndoi, comp) in kappa_curves.items():
        res = classify_kappa_curve(T, K)
        if not res:
            continue
        t_spk = None
        if sid in seebeck_curves:
            Ts, Ss = seebeck_curves[sid]
            t_spk = extract_seebeck_peak(Ts, Ss)
        res.update({"source": "Prospective_Starrydata2_20261201", "doi": ndoi, "sample": f"{sid}_{comp}", "T_Speak": t_spk})
        b1_records.append(res)

    b2_records = parse_zenodo_independent(existing_dois)
    all_records = b1_records + b2_records
    df_all = pd.DataFrame(all_records)
    df_all.to_csv(OUT_DIR / "blind_curves.csv", index=False)
    print(f"Total strictly blind screened curves: {len(df_all)} (B1={len(b1_records)}, B2={len(b2_records)}), unique DOIs={df_all['doi'].nunique()}")

    # Verify ZERO overlap with existing_dois
    overlap = set(df_all["doi"].unique()) & existing_dois
    assert len(overlap) == 0, f"DOI overlap detected: {overlap}"

    # Regularity 0: Breakdown of 1/T
    n_tot = len(df_all)
    n_mono = int((df_all["shape"] == "mono_dec").sum())
    n_strict_1t = int(df_all["strict_1_over_T"].sum())
    med_beta_mono = float(df_all.loc[df_all["shape"] == "mono_dec", "beta_pl"].median()) if n_mono > 0 else np.nan

    # Regularity 1: High-kappa (>15 W/mK) upturn suppression
    hi = df_all[df_all["kappa_T1"] > 15.0]
    lo = df_all[df_all["kappa_T1"] <= 15.0]
    n_hi, k_hi = len(hi), int(hi["is_upturn"].sum())
    n_lo, k_lo = len(lo), int(lo["is_upturn"].sum())
    _, p_reg1 = fisher_exact([[k_hi, n_hi - k_hi], [k_lo, n_lo - k_lo]], alternative="less") if (n_hi > 0 and n_lo > 0) else (None, None)

    # Regularity 2: Thermal-first bipolar synchronization (upturn curves with interior T_Speak)
    paired = df_all[df_all["is_upturn"] & df_all["T_Speak"].notna()].copy()
    paired["ratio"] = paired["T_kmin"] / paired["T_Speak"]
    n_pair = len(paired)
    if n_pair >= 3:
        rho_r2, p_rho_r2 = spearmanr(paired["T_kmin"], paired["T_Speak"])
        med_ratio = float(paired["ratio"].median())
        iqr_ratio = [float(paired["ratio"].quantile(0.25)), float(paired["ratio"].quantile(0.75))]
        n_le = int((paired["T_kmin"] <= paired["T_Speak"]).sum())
        n_lt = int((paired["T_kmin"] < paired["T_Speak"]).sum())
        n_gt = int((paired["T_kmin"] > paired["T_Speak"]).sum())
        n_nontie = n_lt + n_gt
        p_binom_le = float(binomtest(n_le, n_pair, 0.5, alternative="greater").pvalue)
        p_binom_strict = float(binomtest(n_lt, n_nontie, 0.5, alternative="greater").pvalue) if n_nontie > 0 else None
    else:
        rho_r2 = p_rho_r2 = med_ratio = p_binom_le = p_binom_strict = None
        iqr_ratio = [None, None]
        n_le = n_lt = n_gt = n_nontie = 0

    summary = {
        "n_total_blind": n_tot,
        "n_b1_prospective_starrydata": len(b1_records),
        "n_b2_independent_zenodo": len(b2_records),
        "n_unique_blind_dois": int(df_all["doi"].nunique()),
        "doi_overlap_with_corpus": 0,
        "mono_dec_n": n_mono,
        "mono_dec_pct": round(100.0 * n_mono / max(n_tot, 1), 2),
        "non_umklapp_pct": round(100.0 * (n_tot - n_mono) / max(n_tot, 1), 2),
        "strict_1_over_T_n": n_strict_1t,
        "strict_1_over_T_pct": round(100.0 * n_strict_1t / max(n_tot, 1), 2),
        "median_beta_mono": round(med_beta_mono, 3),
        "reg1_low_k_n": n_lo,
        "reg1_low_k_upturn_n": k_lo,
        "reg1_low_k_upturn_pct": round(100.0 * k_lo / max(n_lo, 1), 2),
        "reg1_high_k_n": n_hi,
        "reg1_high_k_upturn_n": k_hi,
        "reg1_high_k_upturn_pct": round(100.0 * k_hi / max(n_hi, 1), 2) if n_hi > 0 else None,
        "reg1_high_k_ci95": clopper_pearson(k_hi, n_hi),
        "reg1_fisher_p_less": float(p_reg1) if p_reg1 is not None else None,
        "reg2_paired_n": n_pair,
        "reg2_paired_dois": int(paired["doi"].nunique()) if n_pair > 0 else 0,
        "reg2_spearman_rho": round(float(rho_r2), 4) if rho_r2 is not None else None,
        "reg2_spearman_p": float(p_rho_r2) if p_rho_r2 is not None else None,
        "reg2_median_ratio": round(med_ratio, 4) if med_ratio is not None else None,
        "reg2_iqr_ratio": [round(x, 4) if x is not None else None for x in iqr_ratio],
        "reg2_frac_le_1_n": n_le,
        "reg2_frac_le_1_pct": round(100.0 * n_le / max(n_pair, 1), 2) if n_pair > 0 else None,
        "reg2_binom_p_le": p_binom_le,
        "reg2_strict_nontie_n": n_nontie,
        "reg2_strict_lt_n": n_lt,
        "reg2_strict_lt_pct": round(100.0 * n_lt / max(n_nontie, 1), 2) if n_nontie > 0 else None,
        "reg2_binom_p_strict": p_binom_strict,
        "b2_details": b2_records,
        "paired_scatter": paired[["T_kmin", "T_Speak", "kappa_T1", "source"]].to_dict(orient="records"),
        "kappa_upturn_bins": [
            {
                "bin": lbl,
                "n": int(len(sub)),
                "k": int(sub["is_upturn"].sum()),
                "pct": round(100.0 * float(sub["is_upturn"].mean()), 2) if len(sub) > 0 else None,
                "ci95": clopper_pearson(int(sub["is_upturn"].sum()), len(sub)),
            }
            for lbl, sub in [
                ("<1", df_all[df_all["kappa_T1"] < 1.0]),
                ("1-3", df_all[(df_all["kappa_T1"] >= 1.0) & (df_all["kappa_T1"] < 3.0)]),
                ("3-8", df_all[(df_all["kappa_T1"] >= 3.0) & (df_all["kappa_T1"] < 8.0)]),
                ("8-15", df_all[(df_all["kappa_T1"] >= 8.0) & (df_all["kappa_T1"] <= 15.0)]),
                (">15", df_all[df_all["kappa_T1"] > 15.0]),
            ]
        ],
    }

    out_path = OUT_DIR / "exp2_blind_validation.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Saved:", out_path)
    for k, v in summary.items():
        if k not in ("b2_details", "paired_scatter"):
            print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
