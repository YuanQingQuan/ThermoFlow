"""Recompute paired strict probes from locked query predictions."""
import json
from pathlib import Path
import pandas as pd
from run_v25_figs2_to_5 import eval_probes_on_df, SEEN_6_LIBS, NEW_10_DBS

root = Path(__file__).resolve().parents[2]
folder = root / "data/benchmarks"
bench = folder / "v25_full_benchmark.json"
results = json.loads(bench.read_text(encoding="utf8"))
from run_v25_fig6_fig7c import eval_curve_probe_preds
from v25_finalize_and_benchmark import frac_slots
import numpy as np
fig = folder / "v25_fig6_fig7c_results.json"
panels = json.loads(fig.read_text(encoding="utf8"))

def strict(frame):
    n = frame.groupby("curve").curve.transform("size")
    sizes = [k for k in n.unique() if k >= 3 and len(frac_slots(np.arange(k), [0.5, 0.8])) == 2]
    eligible = frame[n.isin(sizes)]
    if eligible.empty:
        return None
    return eval_curve_probe_preds(eligible, {int(k): 2 for k in eligible.curve.unique()}, mode="mix")

score_path = folder / "v25_figs2_to_5_results.json"
scores = json.loads(score_path.read_text(encoding="utf8"))
for key in list(results["probes"]) + ["train", "val"]:
    source = "external_clean" if key.startswith("ext_") else key
    df = pd.read_parquet(root / f"data/probes_v25/v25_points_{source}.parquet")
    if key.startswith("ext_"):
        subsets = {"ext_seen6_clean": df.source.isin(SEEN_6_LIBS),
                   "ext_new10_clean": df.source.isin(NEW_10_DBS),
                   "ext_starry_clean": df.source.eq("Starrydata2_Unseen")}
        df = df[subsets[key]]
    r = eval_probes_on_df(df, [0.5, 0.8], mode="mix")
    print(key, r["n_curves"], r["v25"]["R2_delta"], r["pure_pchip"]["R2_delta"], flush=True)
    if key in scores["fig3_six_datasets_2p"]:
        entry = scores["fig3_six_datasets_2p"][key]
        assert entry["n_points"] == r["n_points"]
        entry.update(r)
    if key in ("train", "val"):
        continue
    assert r["n_points"] == results["probes"][key]["2p"]["n_pts"]
    def metrics(name):
        m = r[name]
        return dict(R2=m["R2_delta"], MedAPE=m["MedAPE_pct"], ci_lo=m["ci_lo"], ci_hi=m["ci_hi"])
    results["probes"][key]["2p"] = dict(v25_mix=metrics("v25"), pure_pchip=metrics("pure_pchip"),
        gain_over_pchip=r["v25"]["R2_delta"]-r["pure_pchip"]["R2_delta"],
        coverage_pts=r["coverage"], n_pts=r["n_points"], n_curves=r["n_curves"])

    if key == "external_clean":
        for name, item in panels["fig6a_third_party_16"].items():
            sub = df[df.source == name]
            assert sub.curve.nunique() == item["n_curves"]
            v = strict(sub)
            if v is None:
                item.update(r2_2p=None, pchip_2p=None, medape_2p=None)
                continue
            paired = eval_probes_on_df(sub, [0.5, 0.8], mode="mix")
            assert abs(v["R2_delta"] - paired["v25"]["R2_delta"]) < 1e-8
            item.update(r2_2p=v["R2_delta"], pchip_2p=paired["pure_pchip"]["R2_delta"], medape_2p=v["MedAPE"])
    if key == "local_all":
        local = panels["fig6gh_lfa_transfer"]
        local["two_probe"] = strict(df)
        assert abs(local["two_probe"]["R2_delta"] - r["v25"]["R2_delta"]) < 1e-8
        counts = df.groupby("group").curve.nunique()
        jk = [strict(df[df.group != a])["R2_delta"] for a in counts[counts >= 2].index]
        local["jackknife_2p"] = dict(min=min(jk), max=max(jk), mean=sum(jk)/len(jk), n_multi=len(jk))
        print(local["jackknife_2p"])
score_path.write_text(json.dumps(scores, indent=2), encoding="utf8")
fig.write_text(json.dumps(panels, indent=2), encoding="utf8")
bench.write_text(json.dumps(results, indent=2), encoding="utf8")
