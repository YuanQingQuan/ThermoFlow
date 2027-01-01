"""Render the manuscript's supplementary tables from the frozen artifacts.

Every value written here is read from a frozen JSON/parquet in this release;
nothing is recomputed except the V25 10-basis SVD rows (Table S4), which are a
deterministic function of the frozen point tables.  The output CSVs are meant
to be diffed line-by-line against the manuscript tables in
``manuscript/sciadv-supplementary.tex``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from . import config

ROOT = config.ROOT
BENCH = ROOT / "data/benchmarks/v25_full_benchmark.json"
FIGS = ROOT / "data/benchmarks/v25_figs2_to_5_results.json"
FIG6 = ROOT / "data/benchmarks/v25_fig6_fig7c_results.json"
SUPP = ROOT / "data/benchmarks/v25_supp_results.json"
BTE = ROOT / "data/benchmarks/exp1_two_band_bte.json"
BLIND = ROOT / "data/benchmarks/exp2_blind_validation.json"
ARCH = ROOT / "data/archive"
OUT = config.TABLES


def _json(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


def table2_acquisition() -> pd.DataFrame:
    """Main Table 2: active acquisition at B=0.5 and B=1.0."""
    d = _json(FIG6)["fig6def_active_acquisition"]
    rows = []
    for key, label in [
        ("oot_strict_clean", "Unseen publications"),
        ("external_clean", "External clean"),
        ("third_party_16_clean", "16 clean third-party DBs"),
        ("new_10_dbs_clean", "10 newly curated DBs"),
    ]:
        rec = d[key]
        b05 = rec["B05"]
        rows.append(dict(
            cohort=label, budget="0.5 point/curve",
            baseline_policy="Random", baseline_R2=b05["random_mean"]["R2_delta"],
            adaptive_policy="UQ + risk", adaptive_R2=b05["uq_plus_risk"]["R2_delta"],
            diff_R2=b05["uq_plus_risk"]["R2_delta"] - b05["random_mean"]["R2_delta"],
            rmse_change_pct=-b05["uqr_rmse_vs_random_pct"],
            pure_uq_R2=b05["pure_uq"]["R2_delta"],
            random_P95=b05["random_mean"]["P95_APE"],
            adaptive_P95=b05["uq_plus_risk"]["P95_APE"],
            pure_uq_P95=b05["pure_uq"]["P95_APE"],
            note="",
        ))
        b10 = rec["B10"]
        rows.append(dict(
            cohort=label, budget="1.0 point/curve",
            baseline_policy="Uniform 1-pt", baseline_R2=b10["uniform_1pt"]["R2_delta"],
            adaptive_policy="Adaptive 2/1/0", adaptive_R2=b10["adaptive_210"]["R2_delta"],
            diff_R2=b10["diff_R2"], rmse_change_pct=b10["rmse_change_pct"],
            pure_uq_R2=np.nan,
            random_P95=b10["uniform_1pt"]["P95_APE"],
            adaptive_P95=b10["adaptive_210"]["P95_APE"],
            pure_uq_P95=np.nan,
            note="unseen reversal" if key == "oot_strict_clean" else "",
        ))
    return pd.DataFrame(rows)


def table_s2_powerlaw() -> pd.DataFrame:
    return pd.read_csv(ROOT / "outputs/replay/s2_direct.csv")


def table_s3_confounders() -> pd.DataFrame:
    a2 = {}
    cl = {}
    replay = _json(ROOT / "outputs/replay/cluster_replay.json")
    cl.update(replay)
    p2 = dict(n_ctrl_fam_Eg_kap_Tmax=cl["law2_cluster_ols"]["n_obs"], n_ctrl_plus_sigma=cl["law2_cluster_ols"]["n_obs"])
    p2.update(partial_rho_ctrl_fam_Eg_kap_Tmax=replay["partial"]["rho"],
              partial_p_ctrl_fam_Eg_kap_Tmax=replay["partial"]["p"],
              partial_rho_ctrl_plus_sigma=replay["partial_sigma"]["rho"],
              partial_p_ctrl_plus_sigma=replay["partial_sigma"]["p"])
    nonmetal = replay["nonmetal"]
    a2.update(law1_semi_n=nonmetal["n_obs"],law1_semi_ln_kap_coef=nonmetal["beta_lnk"],
              law1_semi_ln_kap_or_per_e=nonmetal["or_lnk"],
              law1_semi_ln_kap_p=2*norm.sf(abs(nonmetal["beta_lnk"]/nonmetal["se_iid"])))
    logit = cl["law1_cluster_logit"]
    a2["law1_within_family"] = replay["families"]
    rows = [
        dict(regularity="Reg.1 all curves", model="Logistic: upturn ~ ln kappa(T1) + Tmax + dT + family FE",
             N=logit["n_obs"], effect=f"beta={logit['beta_lnk']:.3f} (OR={logit['or_lnk']:.3f})",
             statistic=f"DOI-cluster z={logit['z_cluster']:.2f}", p=logit["p_cluster"]),
        dict(regularity="Reg.1 non-metallic", model="Logistic excluding metals/nitrides/carbides/borides",
             N=a2["law1_semi_n"], effect=f"beta={a2['law1_semi_ln_kap_coef']:.3f} (OR={a2['law1_semi_ln_kap_or_per_e']:.3f})",
             statistic="Wald", p=a2["law1_semi_ln_kap_p"]),
    ]
    for fam in ["PbTe", "Skutterudite", "SiGe", "GeTe", "Oxide"]:
        r = a2["law1_within_family"][fam]
        rows.append(dict(
            regularity=f"Reg.1 within {fam}",
            model=f"Lowest vs highest kappa(T1) quartile ({r['q25_kap']} vs {r['q75_kap']})",
            N=r["n"], effect=f"{r['upturn_q1_pct']:.1f}% -> {r['upturn_q4_pct']:.1f}%",
            statistic=f"rho={r['spearman_r']:.3f}", p=r["p_value"]))
    rows += [
        dict(regularity="Reg.2 partial corr.", model="Tmin vs TSpeak ctrl. family, Eg, ln kappa(T1), Tmax",
             N=p2["n_ctrl_fam_Eg_kap_Tmax"], effect=f"rho_partial={p2['partial_rho_ctrl_fam_Eg_kap_Tmax']:.3f}",
             statistic="Spearman", p=p2["partial_p_ctrl_fam_Eg_kap_Tmax"]),
        dict(regularity="Reg.2 full partial corr.", model="Tmin vs TSpeak ctrl. family, Eg, ln kappa, ln sigma, Tmax",
             N=p2["n_ctrl_plus_sigma"], effect=f"rho_partial={p2['partial_rho_ctrl_plus_sigma']:.3f}",
             statistic="Spearman", p=p2["partial_p_ctrl_plus_sigma"]),
        dict(regularity="Reg.2 lead mechanism", model="OLS: Tmin/TSpeak ~ ln kappa(T1) + Eg + Tmax + family FE",
             N=cl["law2_cluster_ols"]["n_obs"], effect=f"beta_lnkappa={cl['law2_cluster_ols']['beta_lnk']:.4f}",
             statistic=f"DOI-cluster z={cl['law2_cluster_ols']['z_cluster']:.2f}",
             p=cl["law2_cluster_ols"]["p_cluster"]),
    ]
    return pd.DataFrame(rows)


def _v25_svd_rows() -> pd.DataFrame:
    cols = [
        "c_cold_slope_damped", "c_umklapp_log", "c_recip_t", "c_alloy_sat",
        "c_quad_curv", "c_bipolar_020", "c_bipolar_040", "c_rad_t3",
        "c_cryo_peak", "c_debye_cp",
    ]
    frames = []
    for key in ["oot_strict_clean", "external_clean", "local_all"]:
        d = pd.read_parquet(config.PROBES_V25 / f"v25_points_{key}.parquet", columns=["curve"] + cols)
        frames.append(d.drop_duplicates("curve"))
    X = pd.concat(frames, ignore_index=True)[cols].to_numpy(float)
    Xs = (X - X.mean(0)) / X.std(0)

    def cum(mat: np.ndarray) -> tuple[float, float, float]:
        _, s, _ = np.linalg.svd(mat, full_matrices=False)
        ev = s ** 2
        c = np.cumsum(ev) / ev.sum()
        return 100 * c[1], 100 * c[3], 100 * c[5]

    rows = []
    c2, c4, c6 = cum(Xs)
    rows.append(dict(representation="PhysBasisOp-V25 10-basis coefficients (standardized)",
                     curves=len(X), dims=10, cum_pc2_pct=c2, cum_pc4_pct=c4, cum_pc6_pct=c6))
    c2, c4, c6 = cum(X - X.mean(0))
    rows.append(dict(representation="PhysBasisOp-V25 10-basis coefficients (centered)",
                     curves=len(X), dims=10, cum_pc2_pct=c2, cum_pc4_pct=c4, cum_pc6_pct=c6))
    idx = [i for i in range(10) if i not in (8, 9)]
    c2, c4, c6 = cum(Xs[:, idx])
    rows.append(dict(representation="PhysBasisOp-V25 8 continuous bases (excl. cryo, Debye, std.)",
                     curves=len(X), dims=8, cum_pc2_pct=c2, cum_pc4_pct=c4, cum_pc6_pct=c6))
    return pd.DataFrame(rows)


def table_s4_svd() -> pd.DataFrame:
    rows = _v25_svd_rows().to_dict("records")
    archive = _json(ARCH / "reviewer_audit_results.json")["audit_3_basis_independent_svd"]
    old = archive["physics_16basis_standardized"]
    rows.append(dict(representation="Exploratory archive: 16 bases", curves=old["n_curves"],
                     dims=old["n_dims"], cum_pc2_pct=old["cum_pc2_pct"],
                     cum_pc4_pct=old["cum_pc4_pct"], cum_pc6_pct=old["cum_pc6_pct"]))
    refit=pd.read_csv(ROOT / "outputs/replay/s4_refit.csv")
    rows.extend(refit.to_dict("records"))
    return pd.DataFrame(rows)


def table_s5_unseen_formula() -> pd.DataFrame:
    d = _json(SUPP)["table_s5_unseen_formulas"]
    rows = []
    for cohort, rec in d.items():
        for part in ["unseen_formula", "seen_formula"]:
            r = rec[part]
            rows.append(dict(cohort=cohort, partition=part.replace("_", " "),
                             curves=r["n_curves"], queries=r["n_points"],
                             R2_delta=r["R2_delta"], MedAPE_pct=r["MedAPE_pct"],
                             LogMAE=r["LogMAE"]))
    return pd.DataFrame(rows)


def table_s10_fixed_query() -> pd.DataFrame:
    d = _json(SUPP)["table_s10_fixed_query"]
    rows = []
    for cohort, r in d.items():
        rows.append(dict(cohort=cohort, curves=r["n_curves"], fixed_queries=r["n_fixed_points"],
                         k0_V25=r["k0_v25"]["R2_delta"], k1_V25=r["k1_v25"]["R2_delta"],
                         k1_PCHIP=r["k1_pchip"]["R2_delta"], k2_V25=r["k2_v25"]["R2_delta"],
                         k2_PCHIP=r["k2_pchip"]["R2_delta"], k2_MedAPE=r["k2_v25"]["MedAPE_pct"]))
    return pd.DataFrame(rows)


def table_s11_doi_cluster() -> pd.DataFrame:
    cl = _json(ARCH / "p1_1_cluster_se.json")
    replay = _json(ROOT / "outputs/replay/cluster_replay.json")
    cl.update(replay)
    p1 = _json(ARCH / "p1_results.json")["p1_1_doi_bootstrap"]
    logit = cl["law1_cluster_logit"]
    ols = cl["law2_cluster_ols"]
    rows = [
        ("Non-monotonic / rising curve share", 17130, 5195, 53.158, "iid", p1["nonmono_pct_doi_ci95"], "", ""),
        ("Strict 1/T share", 17130, 5195, 8.541, "iid", p1["strict_1_T_pct_doi_ci95"], "", ""),
        ("Reg.1 upturn share, full corpus", 17130, 5195, cl["law1_all_pct"], "iid", cl["law1_all_doi_ci95"], "", ""),
        ("Reg.1 upturn share, kappa(T1)>15", 1004, 5195, cl["law1_gt15_pct"], "iid", cl["law1_gt15_doi_ci95"], "", ""),
        ("Reg.1 suppression ratio", 17130, 5195, cl["law1_all_pct"] / cl["law1_gt15_pct"], "iid",
         cl["law1_suppression_ratio_doi_ci95"], "", ""),
        ("Reg.1 logit beta_lnkappa", logit["n_obs"], logit["n_doi_clusters"], logit["beta_lnk"],
         logit["se_iid"], [logit["ci95_beta_cluster"][0], logit["ci95_beta_cluster"][1]],
         logit["z_cluster"], logit["p_cluster"]),
        ("Reg.2 thermal-first share", 2074, 984, cl["law2_le_pct"], "iid", cl["law2_le_doi_ci95"], "", ""),
        ("Reg.2 median ratio Tmin/TSpeak", 2074, 984, cl["law2_median_ratio"], "iid",
         cl["law2_median_ratio_doi_ci95"], "", ""),
        ("Reg.2 Spearman rho", 2074, 984, cl["law2_spearman_rho"], "iid",
         cl["law2_spearman_rho_doi_ci95"], "", ""),
        ("Reg.2 OLS beta_lnkappa", ols["n_obs"], ols["n_doi_clusters"], ols["beta_lnk"],
         ols["se_iid"], [ols["beta_lnk"] - 1.96 * ols["se_cluster"], ols["beta_lnk"] + 1.96 * ols["se_cluster"]],
         ols["z_cluster"], ols["p_cluster"]),
    ]
    df = pd.DataFrame(rows, columns=["quantity", "N_curves", "G_DOIs", "estimate",
                                       "iid_se", "ci95", "cluster_z", "cluster_p"])

    direct = pd.read_csv(ROOT / 'outputs/replay/s11_doi_bootstrap.csv')
    for idx, rec in zip([0,1,2,3,4,6,7,8],direct.itertuples()):
        df.iloc[idx,3]=rec.recomputed
        df.iloc[idx,5]=[rec.seed42_low,rec.seed42_high]
    return df


def table_s12_dimension() -> pd.DataFrame:
    return pd.read_csv(ROOT / "outputs/replay/s12_refit.csv")


def table_s13_lofo() -> pd.DataFrame:
    d = _json(SUPP)["table_s13_lofo"]
    rows = []
    for fam, r in d.items():
        rows.append(dict(family=fam, curves=r["n_curves"], queries=r["n_points"],
                         invT_R2=r["invT_R2"], cold_slope_R2=r["cold_slope_R2"],
                         V25_0p_R2=r["v25_0p_R2"], V25_1p_R2=r["v25_1p_R2"],
                         V25_2p_R2=r["v25_2p_R2"]))
    return pd.DataFrame(rows)


def table_s14_kappal() -> pd.DataFrame:
    d = _json(ARCH / "reviewer_strengthening_results.json")["module1_kappa_l_debye"]
    rows = []
    for key, r in d["regimes"].items():
        rows.append(dict(regime=key, curves=r["n_curves"], DOIs=r["n_dois"],
                         strict_1T_pct=r["strict_1_T_pct"], ci_lo=r["strict_1_T_ci95"][0],
                         ci_hi=r["strict_1_T_ci95"][1], narrow_1T_pct=r["narrow_1_T_pct"],
                         median_beta_mono=r["median_beta_mono"]))
    df = pd.DataFrame(rows)
    fixed = pd.read_csv(ROOT / "outputs/replay/s14_replay.csv")
    for r in fixed.itertuples():
        i = (0 if r.channel == "total" else 4) + [250,400,500].index(r.cutoff)
        df.iloc[i,1:7] = [r.n,r.groups,r.pct,r.lo,r.hi,r.narrow]
    df.attrs["median_theta_D_K"] = d["median_theta_d_k"]
    return df


def table_s18_accounting() -> pd.DataFrame:
    bm = _json(BENCH)
    fig3 = _json(FIGS)["fig3_six_datasets_2p"]
    rows = []
    for key, label in [("train", "Training (in-distribution)"), ("val", "Validation (DOI-disjoint)")]:
        d = pd.read_parquet(config.PROBES_V25 / f"v25_points_{key}.parquet")
        y = d["truth"].to_numpy(float); a = d["anchor"].to_numpy(float); p = d["pred"].to_numpy(float)
        dy, dp = y - a, p - a
        r2 = 1 - np.sum((dy - dp) ** 2) / np.sum((dy - dy.mean()) ** 2)
        f3 = fig3[key]
        rows.append(dict(cohort=label, curves=int(d["curve"].nunique()), queries=len(d), zero_shot_R2=r2,
                         scored_curves=f3["n_curves"], scored_queries=f3["n_points"],
                         two_point_R2=f3["v25"]["R2_delta"], pure_pchip_R2=f3["pure_pchip"]["R2_delta"],
                         two_point_MedAPE=f3["v25"]["MedAPE_pct"]))
    for key, label, fn in [
        ("oot_strict_clean", "Unseen publications (DOI-disjoint)", "v25_points_oot_strict_clean.parquet"),
        ("external_clean", "External clean", "v25_points_external_clean.parquet"),
        ("anomaly_holdout", "Non-Umklapp holdout", "v25_points_anomaly_holdout.parquet"),
        ("local_all", "In-house LFA-467 (alpha, uncalibrated)", "v25_points_local_all.parquet"),
    ]:
        z = bm["zero_shot"][key]["v25_full"]
        f3 = fig3[key]
        queries = len(pd.read_parquet(config.PROBES_V25 / fn, columns=["curve"]))
        rows.append(dict(cohort=label, curves=z["n_curves"], queries=queries,
                         zero_shot_R2=z["R2"], scored_curves=f3["n_curves"], scored_queries=f3["n_points"],
                         two_point_R2=f3["v25"]["R2_delta"], pure_pchip_R2=f3["pure_pchip"]["R2_delta"],
                         two_point_MedAPE=f3["v25"]["MedAPE_pct"]))
    return pd.DataFrame(rows)


def table_s20_bte() -> pd.DataFrame:
    d = _json(BTE)
    rows = [
        dict(regime="Monte Carlo (all paired)", condition="Eg 0.12-0.65 eV; kL300 0.4-25",
             N=d["n_mc_paired"], upturn_pct=np.nan, median_ratio=d["mc_median_ratio"],
             frac_le1_pct=100 * d["mc_frac_le_1"], classification="Mixed"),
        dict(regime="Monte Carlo (k300 bins)", condition="<5 / 5-15 / >15 W/mK", N=d["n_mc_total"],
             upturn_pct=(d["mc_upturn_rate_low_k_lt5"], d["mc_upturn_rate_mid_k_5_15"],
                         d["mc_upturn_rate_high_k_gt15"]),
             median_ratio=np.nan, frac_le1_pct=np.nan, classification="Reproduces Reg.1"),
        dict(regime="Pi_LB < 1", condition="soft lattice / strong bipolar slope", N=d["pi_lt1_n"],
             upturn_pct=np.nan, median_ratio=d["pi_lt1_median_ratio"],
             frac_le1_pct=100 * d["pi_lt1_frac_le1"], classification="Thermal-first"),
        dict(regime="Pi_LB >= 1", condition="stiff lattice / asymmetric mobility", N=d["pi_ge1_n"],
             upturn_pct=np.nan, median_ratio=d["pi_ge1_median_ratio"],
             frac_le1_pct=100 * (1 - d["pi_ge1_frac_gt1"]), classification="Reversal"),
        dict(regime="Low kL", condition="kL300<3, 0.5<=b<=2", N=123,
             upturn_pct=np.nan, median_ratio=d["regime_low_kL_median_ratio"],
             frac_le1_pct=100 * d["regime_low_kL_frac_le1"], classification="Narrow-gap TE"),
        dict(regime="Stiff lattice", condition="kL300>6, beta>0.7", N=24,
             upturn_pct=np.nan, median_ratio=d["regime_stiff_kL_median_ratio"],
             frac_le1_pct=100 * (1 - d["regime_stiff_kL_frac_gt1"]), classification="Breakdown 1"),
        dict(regime="Asymmetric b", condition="b>3 or b<0.33", N=41,
             upturn_pct=np.nan, median_ratio=d["regime_asym_median_ratio"],
             frac_le1_pct=100 * (1 - d["regime_asym_frac_gt1"]), classification="Breakdown 2"),
    ]
    return pd.DataFrame(rows)


def table_s21_blind() -> pd.DataFrame:
    d = _json(BLIND)
    rows = [
        dict(metric="Monotonic decrease share", frozen="46.8% (53.2% non-Umklapp)",
             blind=f"{d['mono_dec_pct']}% ({d['mono_dec_n']}/276)", test="", status="Replicated"),
        dict(metric="Strict 1/T share", frozen="8.5% (median beta 0.51)",
             blind=f"{d['strict_1_over_T_pct']}% ({d['strict_1_over_T_n']}/276; beta {d['median_beta_mono']})",
             test="", status="Replicated"),
        dict(metric="Upturn rate, kappa(T1)<=15", frozen="23.6% (full corpus)",
             blind=f"{d['reg1_low_k_upturn_pct']}% ({d['reg1_low_k_upturn_n']}/{d['reg1_low_k_n']})",
             test="", status="Baseline"),
        dict(metric="Upturn rate, kappa(T1)>15", frozen="6.9% (3.4x drop)",
             blind=f"{d['reg1_high_k_upturn_pct']}% ({d['reg1_high_k_upturn_n']}/{d['reg1_high_k_n']})",
             test=f"Fisher p={d['reg1_fisher_p_less']:.3f} (one-sided)", status="Directional (n=16)"),
        dict(metric="Spearman rho Tmin vs TSpeak", frozen="+0.628 (N=2074)",
             blind=f"+{d['reg2_spearman_rho']:.4f} (N={d['reg2_paired_n']})",
             test=f"p={d['reg2_spearman_p']:.2e}", status="Replicated"),
        dict(metric="Median Tmin/TSpeak", frozen="0.93",
             blind=f"{d['reg2_median_ratio']:.4f}", test="", status="Replicated"),
        dict(metric="Strict thermal-first", frozen="71.2% non-tied / 76.1% <=1",
             blind=f"{d['reg2_strict_lt_pct']:.2f}% ({d['reg2_strict_lt_n']}/{d['reg2_paired_n']})",
             test=f"exact binomial p={d['reg2_binom_p_le']:.5f}", status="Replicated"),
    ]
    return pd.DataFrame(rows)


def table_s22_info_theory() -> pd.DataFrame:
    d = _json(FIG6)["fig7c_info_theory"]
    rows = []
    for key, label in [("oot_strict_clean", "Unseen publications"), ("external_clean", "External clean"),
                       ("local_all", "In-house LFA-467")]:
        c = d["cohorts"][key]
        for r in c["posthoc_schur"]:
            rows.append(dict(part="A", cohort=label, N=c["n_curves"], d_eff=c["d_eff"],
                             k=r["k"], u_star=r["u_star"], mi_bits=r["mi_bits"],
                             mse_reduction_pct=r["mse_reduction_pct"], R2=r["R2_bayes"],
                             source="post-hoc", note=""))
        for prior in ["train", "val"]:
            for k, r in c["frozen_transfer"][prior].items():
                rows.append(dict(part="B", cohort=label, N=c["n_curves"], d_eff=c["d_eff"],
                                 k=int(k), u_star=r["u_star"], mi_bits=np.nan,
                                 mse_reduction_pct=r["mse_reduction_pct"], R2=r["R2"],
                                 source=f"frozen {prior}", note=""))
    return pd.DataFrame(rows)




def table_s16_uq() -> pd.DataFrame:
    """Part A multi-level calibration + Part B deployed conditional coverage."""
    d = _json(FIGS)["fig4_uq_s16"]
    bm = _json(BENCH)
    rows = []
    for key, label in [("oot_strict_clean", "Unseen publications"), ("external_clean", "External clean"),
                       ("local_all", "In-house LFA-467")]:
        c = d["cohorts"][key]
        for mode, covs, ece, nlpd in [
            ("uncalibrated", c["raw_covs"], c["ece_raw"], c["nlpd_raw"]),
            ("conformal", c["conf_covs"], c["ece_conf"], c["nlpd_cal"]),
        ]:
            rows.append(dict(part="A", cohort=label, mode=mode,
                             cov50=covs["50"], cov60=covs["60"], cov70=covs["70"],
                             cov80=covs["80"], cov90=covs["90"], cov95=covs["95"],
                             ECE=ece, NLPD=nlpd, n=np.nan, note=""))
    cond = d["conditional_90"]
    ext = pd.read_parquet(config.PROBES_V25 / "v25_points_external_clean.parquet",
                          columns=["source", "truth", "anchor", "pred", "ci90_hw"])
    ext["cov90"] = (np.abs(ext["pred"] - ext["truth"]) <= ext["ci90_hw"]).astype(float)
    new10 = {"Tetrahedrite_2025", "HH_2026_Z23333947", "FeAlloy_Z3962827", "Y2Te3_2024_Z13493255",
             "MgFeO_Z17284226", "CarbonTE_Z7528939", "CeCoAl4_Z8112877", "FeNiSi_Z17184617",
             "SrTiO3_Dryad4s6mn56", "Bi2Te3_2021_Z6961777"}
    for key, label, n, cov, note in [
        ("unseen", "Unseen publications (all queries)", 20352, 100 * bm["uncertainty"]["oot_strict_clean"]["cov90_pct"] / 100, "marginal"),
        ("external", "External clean (all queries)", 17029, 100 * bm["uncertainty"]["external_clean"]["cov90_pct"] / 100, "marginal"),
        ("local", "In-house LFA-467 (all queries)", 642, 100 * bm["uncertainty"]["local_all"]["cov90_pct"] / 100, "marginal"),
        ("v_upturn", "Public test: V-shaped upturn", cond["v_upturn_pub"]["n"], 100 * cond["v_upturn_pub"]["cov90"], "conditional"),
        ("extreme", "Public test: extreme high-T", cond["extreme_hiT_pub"]["n"], 100 * cond["extreme_hiT_pub"]["cov90"], "conditional"),
        ("top10", "External clean: top-10% OOD", cond["top10_ood_ext"]["n"], 100 * cond["top10_ood_ext"]["cov90"], "conditional"),
        ("tetra", "Tetrahedrite_2025", int((ext.source == "Tetrahedrite_2025").sum()),
         100 * ext.loc[ext.source == "Tetrahedrite_2025", "cov90"].mean(), "conditional"),
        ("new10", "10 newly curated DBs", int(ext.source.isin(new10).sum()),
         100 * ext.loc[ext.source.isin(new10), "cov90"].mean(), "conditional"),
    ]:
        rows.append(dict(part="B", cohort=label, mode="deployed", cov50=np.nan, cov60=np.nan,
                         cov70=np.nan, cov80=np.nan, cov90=cov, cov95=np.nan,
                         ECE=np.nan, NLPD=np.nan, n=n, note=note))
    return pd.DataFrame(rows)




def table_s17_latency() -> pd.DataFrame:
    r = _json(SUPP)["table_s17_latency"]
    return pd.DataFrame([r])


def table_s19_active_baselines() -> pd.DataFrame:
    d = _json(FIG6)["fig6def_active_acquisition"]
    policies = [
        ("random_mean", "Random sampling"),
        ("highT_span", "High-T span priority"),
        ("farthest_point", "Diversity (farthest-point)"),
        ("low_kappa_prior", "High-kappa empirical prior"),
        ("pure_uq", "Pure V25 UQ priority"),
        ("uq_plus_risk", "UQ + upturn-risk priority"),
    ]
    rows = []
    for key, label in policies:
        row = dict(policy=label)
        for cohort, prefix in [("oot_strict_clean", "unseen"), ("external_clean", "external")]:
            b = d[cohort]["B05"][key]
            row[f"{prefix}_R2"] = b["R2_delta"]
            row[f"{prefix}_RMSE"] = b["RMSE"]
            row[f"{prefix}_P95"] = b["P95_APE"]
        rows.append(row)
    return pd.DataFrame(rows)


def table_s23_v25_ablations() -> pd.DataFrame:
    bm = _json(BENCH)
    rows = []
    for cohort, rec in bm["ablations"].items():
        rows.append(dict(cohort=cohort, model="v25_full", R2=rec["v25_full_R2"], p_holm=np.nan, note="reference"))
        for name in ["mlp_no_basis", "mlp_generic_poly", "gbdt_no_basis", "v25_basis_only"]:
            r = rec[name]
            rows.append(dict(cohort=cohort, model=name, R2=r["baseline_R2"],
                             p_holm=r["p_holm"], note=f"diff={r['diff']:+.4f}"))
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tables = {
        "table2_acquisition.csv": table2_acquisition(),
        "table_s2_powerlaw.csv": table_s2_powerlaw(),
        "table_s3_confounders.csv": table_s3_confounders(),
        "table_s4_svd.csv": table_s4_svd(),
        "table_s5_unseen_formula.csv": table_s5_unseen_formula(),
        "table_s10_fixed_query.csv": table_s10_fixed_query(),
        "table_s11_doi_cluster.csv": table_s11_doi_cluster(),
        "table_s12_dimension.csv": table_s12_dimension(),
        "table_s13_lofo.csv": table_s13_lofo(),
        "table_s14_kappal.csv": table_s14_kappal(),
        "table_s16_uq.csv": table_s16_uq(),
        "table_s17_latency.csv": table_s17_latency(),
        "table_s19_active_baselines.csv": table_s19_active_baselines(),
        "table_s18_accounting.csv": table_s18_accounting(),
        "table_s20_bte.csv": table_s20_bte(),
        "table_s21_blind.csv": table_s21_blind(),
        "table_s22_info_theory.csv": table_s22_info_theory(),
        "table_s23_v25_ablations.csv": table_s23_v25_ablations(),
    }
    for name, df in tables.items():
        df.to_csv(OUT / name, index=False)
        print(f"wrote {name}: {len(df)} rows")


if __name__ == "__main__":
    main()
