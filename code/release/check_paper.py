"""Assert that every number printed in the manuscript is backed by the release.

``manuscript/`` is the reference.  Every supplementary table with a CSV or JSON
backing is parsed and compared cell by cell; the main text is checked for the
headline values and for the absence of superseded ones.  The first mismatch
raises, so ``run_all`` stops instead of shipping a paper that has drifted from
its artifacts.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
MAIN_PATH = ROOT / "manuscript/sciadv-manuscript.tex"
SI_PATH = ROOT / "manuscript/sciadv-supplementary.tex"
if not MAIN_PATH.exists() or not SI_PATH.exists():
    raise SystemExit(
        "manuscript/ is not included in this package; "
        "release.check_paper requires the manuscript sources and cannot run here.")
MAIN = MAIN_PATH.read_text(encoding="utf8")
SI = SI_PATH.read_text(encoding="utf8")
TABLES = ROOT / "outputs/tables"
PP = ROOT / "outputs/peerreview_response"


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def table_lines(k: int) -> list[str]:
    blocks = re.findall(r"\\begin\{table\}.*?\\end\{table\}", SI, re.S)
    assert len(blocks) == 31, f"expected 31 supplementary tables, found {len(blocks)}"
    return blocks[k - 1].splitlines()


def data_rows(k: int) -> list[str]:
    return [x for x in table_lines(k) if " & " in x][1:]


def norm(text: str) -> str:
    for token in ("\\textbf{", "\\mathbf{", "\\textit{", "{", "}"):
        text = text.replace(token, "")
    return (text.replace("\\_", "_").replace("\\%", "%").replace("$", "")
            .replace(",", "").lower())


def row_with(rows: list[str], needle: str) -> str:
    hits = [x for x in rows if norm(needle) in norm(x)]
    assert len(hits) == 1, f"expected one row containing {needle!r}, got {len(hits)}"
    return hits[0]


def check(cell: str, value, digits: int, label: str = "") -> None:
    text = cell.replace(",", "")
    if isinstance(value, (float, np.floating)) and np.isnan(value):
        assert "N/A" in text or "---" in text, f"{label}: expected N/A, got {cell!r}"
        return
    expected = f"{value:.{digits}f}"
    assert expected in text, f"{label}: {expected} not in {cell!r}"


def has_count(cell: str, n: int) -> bool:
    return str(int(n)) in cell.replace(",", "")


def signed(cell: str, value: float, digits: int, label: str = "") -> None:
    expected = f"{value:+.{digits}f}"
    assert expected in cell.replace(",", ""), f"{label}: {expected} not in {cell!r}"


def sci(p: float) -> str:
    mantissa, exponent = f"{p:.2e}".split("e")
    return f"{mantissa} \\times 10^{{{int(exponent)}}}"


# --------------------------------------------------------------------------- #
# S29 and S30 - the two former main tables
# --------------------------------------------------------------------------- #
t1 = pd.read_csv(TABLES / "table1_v25.csv")
cohort_labels = ["Unseen publications", "External pooled clean", "Starrydata2 holdout",
                 "held-out training libraries", "newly curated databases",
                 "Non-Umklapp holdout", "In-house LFA-467"]
for r, label in zip(t1.iloc[:7].itertuples(), cohort_labels, strict=True):
    line = row_with(data_rows(29), label)
    cells = line.split(" & ")
    check(cells[3], r.zero_shot_v25, 4, "S29 zero-shot")
    check(cells[3], r.zero_shot_v25_lo, 3, "S29 zero-shot CI")
    check(cells[3], r.zero_shot_v25_hi, 3, "S29 zero-shot CI")
    check(cells[4], r.two_probe_pure_pchip, 4, "S29 PCHIP")
    check(cells[5], r.two_probe_v25_mix, 4, "S29 two-probe")
    check(cells[5], r.two_probe_v25_lo, 3, "S29 two-probe CI")
    check(cells[5], r.two_probe_v25_hi, 3, "S29 two-probe CI")
    signed(cells[6].split("/")[0].strip(), r.gain, 4, "S29 gain")
    check(cells[6], 100 * r.coverage_pts, 1, "S29 coverage")

t2 = pd.read_csv(TABLES / "table2_acquisition.csv")
for r in t2.itertuples():
    budget = f"{r.budget.split()[0]} pt/curve"
    rows = [x for x in data_rows(30) if budget in norm(x) and norm(r.cohort.split(" (")[0]) in norm(x)]
    assert len(rows) == 1, (r.cohort, r.budget, len(rows))
    cells = rows[0].split(" & ")
    assert f"{r.baseline_R2:.4f}" in cells[2], (r.cohort, r.budget, cells[2])
    assert f"{r.adaptive_R2:.4f}" in cells[3], (r.cohort, r.budget, cells[3])
    signed(cells[3], r.diff_R2, 4, "S30 diff")
    signed(cells[4], r.rmse_change_pct, 1, "S30 RMSE")
    if not pd.isna(r.pure_uq_R2):
        assert f"{r.pure_uq_R2:.4f}" in cells[5], (r.cohort, r.budget, cells[5])
print("S29 seven cohort rows and S30 eight acquisition rows checked")

# S6 paired electrical sensitivity
s6 = pd.read_csv(TABLES / "table_s6_paired.csv")
for label, key in [("Frozen operator on eligible subset", "pred"),
                   ("Operator plus thermal correction", "thermal"),
                   ("Operator plus thermal and electrical correction", "electrical"),
                   ("Paired electrical increment", "gain")]:
    row = row_with(data_rows(6), label)
    for value, cell in zip(s6[key], row.split(" & ")[1:], strict=True):
        assert f"{value:+.4f}" in cell, (label, value, cell)

# S7 per-source table
tp = pd.read_csv(TABLES / "third_party_per_source.csv")
for r in tp.itertuples():
    line = row_with(data_rows(7), r.source)
    cells = line.split(" & ")
    check(cells[3], r.r2_0p, 3, f"S7 {r.source} k=0")
    check(cells[4], r.medape_0p, 2, f"S7 {r.source} MedAPE")
    check(cells[5], r.r2_1p, 3, f"S7 {r.source} k=1")
    check(cells[6], r.r2_2p, 3, f"S7 {r.source} k=2")
    check(cells[7], r.pchip_2p, 3, f"S7 {r.source} PCHIP")
    check(cells[8], r.medape_2p, 2, f"S7 {r.source} k=2 MedAPE")
for needle, values in [("Subtotal: 6 Held-out", ("210", "0.676", "0.962", "0.959")),
                       ("Subtotal: 10 Newly", ("242", "0.131", "9.27", "0.825", "0.809"))]:
    line = row_with(data_rows(7), needle)
    for value in values:
        assert value in line, (needle, value, line)
print("S6 four rows, S7 sixteen source rows and two subtotals checked")

# S5/S10/S13/S18 column-wise layouts
for k, csv, skip in [(5, "table_s5_unseen_formula.csv", 2), (10, "table_s10_fixed_query.csv", 2),
                     (18, "table_s18_accounting.csv", 6), (13, "table_s13_lofo.csv", 1)]:
    rows = pd.read_csv(TABLES / csv).values
    places = {5: [0, 0, 4, 2, 4], 10: [0, 4, 4, 4, 4, 4, 2],
              18: [4, 4, 2], 13: [0, 0, 3, 3, 4, 4, 4]}[k]
    for i, row in enumerate(rows):
        cells = data_rows(k)[i].split(" & ")
        for value, digits, cell in zip(row[skip:], places, cells[-len(places):], strict=True):
            check(cell, value, digits, f"S{k} row {i}")

for i, r in zip([0, 1, 2, 3, 4, 6, 9, 10],
                pd.read_csv(ROOT / "outputs/replay/s11_doi_bootstrap.csv").itertuples()):
    for v in (r.seed42_low, r.seed42_high):
        assert f"{v:.{2 if i < 9 else 3}f}" in data_rows(11)[i], (i, v)

# S2 power-law shares and S3 confounder regressions
s2 = pd.read_csv(TABLES / "table_s2_powerlaw.csv").set_index("metric")
s2_text = " ".join(table_lines(2))
for metric in ["Total curated curves", "Monotonically decreasing", "Non-monotonic or rising",
               "Strict 1/T", "Narrow 1/T", "Shallow", "Strict within monotone", "Steep"]:
    assert f"{int(s2.loc[metric, 'count']):,}" in s2_text, metric
    assert f"{s2.loc[metric, 'share_pct']:.2f}" in s2_text, metric
for metric, digits in [("Median beta", 3), ("Median fit R2", 4)]:
    assert f"{float(s2.loc[metric, 'count']):.{digits}f}" in s2_text, metric

s3 = pd.read_csv(TABLES / "table_s3_confounders.csv")
for i, row in s3.iterrows():
    line = data_rows(3)[i]
    assert f"{int(row.N):,}" in line, (i, row.N)
    for v in re.findall(r"-?\d+\.?\d*", f"{row.effect} {row.statistic}"):
        assert v in line, (i, v)
    assert sci(row.p) in line, (i, row.p)

# S23 ablations
ab = pd.read_csv(TABLES / "table_s23_v25_ablations.csv")
for i, (_, group) in enumerate(ab.groupby("cohort", sort=False)):
    cells = data_rows(23)[i].split(" & ")
    for j, row in enumerate(group.itertuples(), 1):
        check(cells[j].replace("+", ""), row.R2, 4, "S23 R2")
        if j in (2, 3, 4):
            check(cells[j], row.p_holm, 3, "S23 Holm")

for i, row in enumerate(pd.read_csv(TABLES / "table_s4_svd.csv").values):
    cells = data_rows(4)[i].split(" & ")
    for value, digits, cell in zip(row[1:], [0, 0, 2, 2, 2], cells[-5:], strict=True):
        check(cell, value, digits, "S4")
for i, row in enumerate(pd.read_csv(TABLES / "table_s12_dimension.csv").values):
    cells = data_rows(12)[i].split(" & ")
    for value, digits, cell in zip(row[1:], [2, 4, 2, 4, 4, 2, 2], cells[-7:], strict=True):
        check(cell, value, digits, "S12")

# S14: all eight power-law rows are replayed from the corpus
s14 = pd.read_csv(TABLES / "table_s14_kappal.csv")
assert len(s14) == 8, len(s14)
for i, r in s14.iterrows():
    line = data_rows(14)[i].replace(",", "")
    for value, digits in zip((r.curves, r.DOIs, r.strict_1T_pct, r.ci_lo, r.ci_hi,
                              r.narrow_1T_pct, r.median_beta_mono), [0, 0, 2, 2, 2, 2, 3]):
        assert f"{value:.{digits}f}" in line, (i, value)

# S17: core-predictor latency (the end-to-end numbers are in S28 Part B)
for r in pd.read_csv(TABLES / "table_s17_latency.csv").itertuples():
    for field, digits in [("batch_ms_per_curve", 2), ("batch_ms_per_point", 3),
                          ("batch_total_s", 2), ("single_curve_median_ms", 1),
                          ("single_curve_mean_ms", 1)]:
        line = next(x for x in SI.splitlines()
                    if "CPU inference latency" in x and
                    ("Single curve" if field.startswith("single") else "Batched") in x)
        assert f"{getattr(r, field):.{digits}f}" in line, (field, getattr(r, field))
print("S2-S5, S10-S14, S17, S18, S23 checked")


# --------------------------------------------------------------------------- #
# S24 and S25
# --------------------------------------------------------------------------- #
ab1 = pd.read_csv(PP / "exp1_v25_ablations_and_pod.csv").set_index("method")
labels = {
    "POD(4) + Ridge": "POD(4) + Ridge",
    "POD(4) + GBDT": "POD(4) + GBDT",
    "Param-matched MLP": "Parameter-matched MLP",
    "Basis-only (unconstrained": "Basis-only (unconstrained",
    "Basis-only (bounded": "Basis-only (bounded",
    "V25 tree stream": "ThermoFlow tree stream",
    "V25 w/o smooth gate": "ThermoFlow w/o smooth gate",
    "Full PhysBasisOp-V25": "Full ThermoFlow (exact",
}
for csv_name, tex_label in labels.items():
    src = next(i for i in ab1.index if csv_name in i)
    cells = row_with(data_rows(24), tex_label).split(" & ")
    r = ab1.loc[src]
    for value, cell, digits in [(r.unseen_r2, cells[1], 4), (r.external_r2, cells[2], 4),
                                (r.new10_r2, cells[3], 4), (r.local_r2, cells[4], 4),
                                (r.local_medape, cells[5], 2)]:
        check(cell, value, digits, f"S24 {tex_label}")

strat = pd.read_csv(PP / "exp1_v25_vs_gbdt_stratified.csv").set_index(["cohort", "bin"])
s24b = {
    ("unseen", "Top-10% OOD Tail"): "Top-10% OOD tail",
    ("unseen", ">=2.5x"): "Extreme extrapolation",
    ("external", "Starrydata2_Holdout"): "Starrydata2 holdout",
    ("external", "6_Seen_Libraries"): "6 Held-out",
    ("external", "10_New_Databases"): "10 Newly curated",
}
for (cohort, bin_), label in s24b.items():
    r = strat.loc[(cohort, bin_)]
    cells = row_with(data_rows(24), label).split(" & ")
    assert has_count(cells[2], r.n_pts), (label, r.n_pts)
    check(cells[3], r.v25_r2, 4, f"S24b {label}")
    check(cells[4], r.nobasis_gbdt_r2, 4, f"S24b {label}")
    signed(cells[5], r.delta_v25_minus_gbdt, 4, f"S24b {label}")
    assert f"{r.v25_medape:.2f}" in cells[6] and f"{r.gbdt_medape:.2f}" in cells[6], (label, cells[6])
full = ab1.loc[next(i for i in ab1.index if "Full PhysBasisOp" in i)]
lfa = row_with(data_rows(24), "In-house LFA-467").split(" & ")
check(lfa[3], full.local_r2, 4, "S24b LFA")
check(lfa[4], ab1.loc[next(i for i in ab1.index if "tree stream" in i), "local_r2"], 4, "S24b LFA tree")
print("S24 eight ablation rows and six stratified rows checked")

act = pd.read_csv(PP / "exp2_active_dopt_comparison.csv")
for cohort, tex in [("Unseen_Pubs", "Unseen publications"), ("External_Clean", "External clean"),
                    ("ThirdParty_16", "16 Third-party"), ("New_10_DBs", "10 Newly")]:
    sub = act[(act.cohort == cohort) & (act.budget == 0.5)].set_index("policy")
    hits = [x for x in data_rows(25) if norm(tex) in norm(x) and "[" in x.split(" & ")[1]]
    assert len(hits) == 1, (tex, len(hits))
    cells = hits[0].split(" & ")
    rand = sub.loc["Random (50 seeds)"]
    lo, hi = rand.r2_p05_p95.strip("[]").split(", ")
    for value in (rand.r2, float(lo), float(hi)):
        assert f"{value:.4f}" in cells[1], (tex, value, cells[1])
    check(cells[2], sub.loc["High-kappa_Prior", "r2"], 4, f"S25 {tex} prior")
    check(cells[3], sub.loc["High-T_Span", "r2"], 4, f"S25 {tex} span")
    check(cells[4], sub.loc["D-Optimal_Design", "r2"], 4, f"S25 {tex} D-opt")
    check(cells[5], sub.loc["V25_Calibrated_UQ", "r2"], 4, f"S25 {tex} UQ")
    signed(cells[6], sub.loc["V25_Calibrated_UQ", "rmse_vs_random_pct"], 2, f"S25 {tex} RMSE")

wt = pd.read_csv(PP / "exp2_lfa_walltime_pareto.csv")
wt = wt[wt.carousel_m == 4]
for (cohort, policy, budget), (cohort_bit, policy_bit) in {
    ("External_Clean", "V25_UQ_Batched", 0.0): ("External clean", "Zero-shot"),
    ("External_Clean", "V25_UQ_Batched", 0.5): ("External clean", "0/1"),
    ("External_Clean", "V25_UQ_Batched", 1.0): ("External clean", "Uniform"),
    ("External_Clean", "V25_UQ_2/1/0_Batched", 1.0): ("External clean", "2/1/0"),
    ("New_10_DBs", "V25_UQ_Batched", 0.5): ("10 New DBs", "0/1"),
    ("New_10_DBs", "V25_UQ_Batched", 1.0): ("10 New DBs", "Uniform"),
    ("New_10_DBs", "V25_UQ_2/1/0_Batched", 1.0): ("10 New DBs", "2/1/0"),
}.items():
    r = wt[(wt.cohort == cohort) & (wt.policy == policy) &
           (wt.budget_pts_per_curve == budget)].iloc[0]
    candidates = [x for x in data_rows(25)
                  if norm(cohort_bit) in norm(x) and policy_bit in x]
    line = next(x for x in candidates if f"{r.wall_time_hours:.1f}" in x)
    check(line.split(" & ")[3], r.r2, 4, f"S25b {cohort} {policy}")
    assert f"{r.wall_time_hours:.1f}" in line, (cohort, policy, r.wall_time_hours)
print("S25 four benchmark rows and seven wall-time rows checked")


# --------------------------------------------------------------------------- #
# S26-S28
# --------------------------------------------------------------------------- #
conf = pd.read_csv(PP / "exp3_conformal_sharpness_temporal.csv")
conf90 = conf[conf.method == "OOD_Modulated_Conformal_90"].set_index("cohort")
conf50 = conf[conf.method == "OOD_Modulated_Conformal_50"].set_index("cohort")
for cohort, tex, n in [("Unseen_Pubs", "Unseen publications", 20352),
                       ("External_Clean", "External clean", 17029),
                       ("External_10_New_DBs", "10 Newly curated", 1863),
                       ("LFA467_All", "In-house LFA-467", 642),
                       ("LFA467_Temporal_2023+", "temporal", 304),
                       ("Prospective_Blind_2026 (276c)", "Prospective blind", 2182)]:
    cells = row_with(data_rows(26), tex).split(" & ")
    assert has_count(cells[1], n), (tex, n)
    check(cells[2], conf50.loc[cohort, "empirical_cov_pct"], 2, f"S26 {tex} cov50")
    check(cells[2], conf50.loc[cohort, "med_rel_hw_pct"], 2, f"S26 {tex} hw50")
    check(cells[3], conf90.loc[cohort, "empirical_cov_pct"], 2, f"S26 {tex} cov90")
    check(cells[3], conf90.loc[cohort, "med_rel_hw_pct"], 2, f"S26 {tex} hw90")
    check(cells[4], conf90.loc[cohort, "winkler_score"], 4, f"S26 {tex} Winkler")
print("S26 six cohort rows checked")

noise = pd.read_csv(PP / "exp4a_anchor_noise_propagation.csv")
for cohort, level, tex in [("unseen", 0.0, "Unseen publications (all) & 0"),
                           ("unseen", 3.0, "Unseen publications (all) & 3"),
                           ("unseen", 5.0, "Unseen publications (all) & 5"),
                           ("external", 3.0, "External clean (all)"),
                           ("local", 3.0, "In-house LFA-467 (all)")]:
    r = noise[(noise.cohort == cohort) & (noise.anchor_noise_pct == level)].iloc[0]
    cells = row_with(data_rows(27), tex).split(" & ")
    check(cells[2], r.v25_r2_mean, 4, f"S27 {cohort} {level}")
    check(cells[2], r.v25_medape, 2, f"S27 {cohort} {level} MedAPE")
    check(cells[3], r.cold_slope_r2_mean, 4, f"S27 {cohort} {level} cold")
    check(cells[3], r.cold_slope_medape, 2, f"S27 {cohort} {level} cold MedAPE")
    signed(cells[4], r.r2_gain_v25_vs_cs, 4, f"S27 {cohort} {level} gain")

span = pd.read_csv(PP / "exp4a_anchor_noise_by_dT01.csv")
span = span[(span.cohort == "unseen") & (span.noise_pct == 3.0)].set_index("dT01_bin")
for bin_, tex, gain in [("<40 K", "< 40", 1.7679), ("40-70 K", "[40, 70)", 0.6242),
                        ("70-100 K", "[70, 100)", 0.8525)]:
    r = span.loc[bin_]
    cells = row_with(data_rows(27), tex).split(" & ")
    assert has_count(cells[0], r.n_pts), (bin_, r.n_pts)
    check(cells[2], r.v25_r2, 4, f"S27 {bin_}")
    check(cells[2], r.v25_medape, 2, f"S27 {bin_} MedAPE")
    check(cells[3], r.cold_slope_r2, 4, f"S27 {bin_} cold")
    check(cells[3], r.cold_slope_medape, 2, f"S27 {bin_} cold MedAPE")
    signed(cells[4], gain, 4, f"S27 {bin_} gain")

cp = pd.read_csv(PP / "exp4b_cp_bridge_audit.csv")
cp_rows = {"All_Real_Cp (588 curves)": "All real", "Tq/T1 1.0-1.5x": "[1.0, 1.5]",
           "Tq/T1 1.5-2.0x": "(1.5, 2.0)", "Tq/T1 >=2.0x": "ge 2.0"}
for _, r in cp.iterrows():
    cells = row_with(data_rows(27), cp_rows[r.slice]).split(" & ")
    assert has_count(cells[1], r.n_pts), (r.slice, r.n_pts)
    check(cells[2], r.cp_bridge_medape_pct, 2, f"S27 {r.slice} bridge")
    check(cells[3], r.const_cp_medape_pct, 2, f"S27 {r.slice} const")
    check(cells[4], r.cp_bridge_p90_ape_pct, 2, f"S27 {r.slice} bridge P90")
    check(cells[5], r.const_cp_p90_ape_pct, 2, f"S27 {r.slice} const P90")
print("S27 eight noise/spacing rows and four Cp rows checked")

doa = pd.read_csv(PP / "exp5a_domain_of_applicability_4d.csv")
for i, r in doa.iterrows():
    cells = data_rows(28)[i].split(" & ")
    assert has_count(cells[2], r.n_pts), (i, r.n_pts)
    check(cells[3], r.r2_delta, 4, "S28 R2")
    check(cells[4], r.medape_pct, 2, "S28 MedAPE")
    check(cells[5], r.p90_ape_pct, 2, "S28 P90")
    check(cells[6], r.severe50_pct, 2, "S28 severe")
    check(cells[7], r.cov90_pct, 2, "S28 coverage")

cost = json.loads((PP / "exp5b_compute_cost_audit.json").read_text(encoding="utf-8"))
for needle in (f"{cost['checkpoint_mb']:.2f}", f"{cost['total_neural_params']:,}",
               f"{cost['neural_basis_params']:,}", f"{cost['neural_slope_params']:,}",
               f"{cost['e2e_batched_total_sec']:.3f}", f"{cost['e2e_batched_ms_per_curve']:.3f}",
               f"{cost['e2e_single_curve_median_ms']:.2f}", f"{cost['e2e_speedup_vs_single_lfa_step']:,}",
               "10/10"):
    assert needle in SI, needle
print("S28 thirteen DOA bins and the compute audit checked")


# --------------------------------------------------------------------------- #
# S31 thermoelectric screening
# --------------------------------------------------------------------------- #
ne = json.loads((ROOT / "outputs/nature_energy/ne_thermoelectric_results.json").read_text(encoding="utf-8"))
methods = {"1/T scaling": "1_over_T", "Cold-Slope": "ColdSlope", "ThermoFlow (k=0)": "ThermoFlow_0p",
           "ThermoFlow (k=1)": "ThermoFlow_1p", "ThermoFlow (k=2)": "ThermoFlow_2p"}
for cohort, tex in [("unseen_publications", "Unseen pubs"), ("external_clean", "External clean")]:
    for label, key in methods.items():
        r = ne[cohort]["methods"][key]
        cells = row_with(data_rows(31), f"{tex} ({ne[cohort]['n_curves']}) & {label}").split(" & ")
        check(cells[2], r["zt_pts_R2"], 3, f"S31 {tex} {label} R2")
        check(cells[3], r["zt_max_MAE"], 4, f"S31 {tex} {label} MAE")
        check(cells[4], r["Topt_MAE_K"], 1, f"S31 {tex} {label} Topt")
        check(cells[5], r["Topt_zT_retained_mean_pct"], 2, f"S31 {tex} {label} retained")
        check(cells[6], 100 * r["top10_recall"], 1, f"S31 {tex} {label} recall")
        check(cells[7], r["rank_spearman_ztmax"], 4, f"S31 {tex} {label} rho")
        check(cells[8], r["eta_ioffe_MAE_pp"], 3, f"S31 {tex} {label} eta_max")
        check(cells[8], r["eta_seg_MAE_pp"], 3, f"S31 {tex} {label} eta_seg")

for cohort, tag in [("unseen_publications", "Unseen formulas, OOT"), ("external_clean", "Unseen formulas, Ext")]:
    uf = ne[cohort]["unseen_formulas"]
    for label, key in [("ThermoFlow (k=0)", "ThermoFlow_0p"), ("ThermoFlow (k=1)", "ThermoFlow_1p")]:
        cells = row_with(data_rows(31), f"{tag} ({ne[cohort]['n_unseen_formula']}) & {label}").split(" & ")
        check(cells[2], uf[key]["zt_pts_R2"], 3, f"S31 {tag} {label} R2")
        check(cells[3], uf[key]["zt_max_MAE"], 4, f"S31 {tag} {label} MAE")
        check(cells[6], 100 * uf[key]["top10_recall"], 1, f"S31 {tag} {label} recall")

pr5 = json.loads((PP / "exp_pr5_chatgpt_audit.json").read_text(encoding="utf-8"))
for cohort, tex in [("unseen_publications", "Unseen pubs"), ("external_clean", "External clean")]:
    for label, key in methods.items():
        r_a = pr5["exp_a_1d_coupled_te"]["cohorts"][cohort]["methods"][key]
        cells = row_with(data_rows(31), f"{tex} ({ne[cohort]['n_curves']}) & {label}").split(" & ")
        check(cells[8], r_a["eta1d_MAE_pp"], 3, f"S31 {tex} {label} eta_1D")

bp = ne["external_clean"]["budget_pareto"]
for budget, key, tex, has_random in [(0.0, "PF_x_UQ_VOI", "B = 0.0", True),
                                     (0.2, "PF_x_UQ_VOI", "B = 0.2", True),
                                     (0.5, "PF_x_UQ_VOI", "B = 0.5", True),
                                     (1.0, "VOI_210_B1", "B = 1.0", False),
                                     (2.0, "PF_x_UQ_VOI", "B = 2.0", True)]:
    rec = bp[key] if isinstance(bp[key], dict) else next(
        r for r in bp[key] if abs(r["avg_budget"] - budget) < 0.05)
    rand = next(r for r in bp["Random"] if abs(r["avg_budget"] - budget) < 0.05)
    uq = next(r for r in bp["ThermoFlow_UQ"] if abs(r["avg_budget"] - budget) < 0.05)
    cells = row_with(data_rows(31), tex).split(" & ")
    check(cells[1], rec["time_saved_vs_6step_pct"], 1, f"S31b {tex} saved")
    if has_random:
        check(cells[2], 100 * rand["top10_recall"], 1, f"S31b {tex} random")
    check(cells[3], 100 * uq["top10_recall"], 1, f"S31b {tex} UQ recall")
    check(cells[4], 100 * rec["top10_recall"], 1, f"S31b {tex} PF recall")
    check(cells[5], rec["zt_max_MAE"], 4, f"S31b {tex} zt MAE")
    check(cells[6], rec["eta_ioffe_MAE_pp"], 3, f"S31b {tex} eta MAE")
print("S31 ten method rows, the unseen-formula row, and five budget rows checked")


# --------------------------------------------------------------------------- #
# main-text headline values and retired values
# --------------------------------------------------------------------------- #
for needle in ("0.673", "0.618", "0.979", "0.901", "17,130", "1,755",
               r"26\text{--}51\%", r"68.5\%", r"0.91\text{--}0.96",
               r"0.08\text{--}0.33", r"91.4\%", r"86.9\%",
               r"3.4", r"76\%", "276", r"3.8\text{--}8.7", r"9.27\%"):
    assert needle in MAIN, needle
for retired in (r"$4.5\text{--}8.7$", r"7.65\%", r"0.156$ externally",
                r"0.374$ external", r"+0.020$", "0.1071", "gated no-basis"):
    assert retired not in MAIN, f"retired value still in main text: {retired}"
for retired in ("0.1071", "0.1070", "0.7036", "0.6727", "0.0874", "0.0198", "gated no-basis", "2,955", "Kim--Lorenz ($73.7\\%$)"):
    assert retired not in SI, f"retired value still in SI: {retired}"
for needle in ("2,409", r"70.7\%", r"74.6\%", r"61.7\%"):
    assert needle in SI, f"missing unified S3 Lorenz value in SI: {needle}"
assert "PhysBasisOp" not in MAIN and "PhysBasisOp" not in SI
assert "\\begin{table}" not in MAIN, "main text should cite S29/S30, not carry tables"
print("main-text headline and retired values checked")

# cross-table invariants: S24's full row must equal S29's zero-shot row
full = ab1.loc[next(i for i in ab1.index if "Full PhysBasisOp" in i)]
assert abs(full.unseen_r2 - t1.loc[0, "zero_shot_v25"]) < 1e-4
assert abs(full.external_r2 - t1.loc[1, "zero_shot_v25"]) < 1e-4
assert abs(full.new10_r2 - t1.loc[4, "zero_shot_v25"]) < 1e-4
assert abs(full.local_r2 - t1.loc[6, "zero_shot_v25"]) < 1e-4
print("S24 full-model row equals S29 zero-shot row within 1e-4")
print("PASSED: S2-S7, S10-S14, S17-S18, S23-S31 and main-text headlines")
