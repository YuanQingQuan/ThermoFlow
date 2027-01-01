"""Independent mask and score checks plus a paired curve bootstrap."""
from pathlib import Path
import numpy as np
import pandas as pd
from run_v25_figs2_to_5 import update_curve_residuals, pure_pchip_or_flat

root = Path(__file__).resolve().parents[2]
out = root / "outputs/tables"
account = pd.read_csv(out / "table_s18_accounting.csv")
fixed = pd.read_csv(out / "table_s10_fixed_query.csv")
main = pd.read_csv(out / "table1_v25.csv")
rows = []
files = sorted((root / "data/probes_v25").glob("v25_points_*.parquet"))
by_size = {len(pd.read_parquet(path, columns=["curve"])): path for path in files}
assert len(by_size) == len(files) == len(account)
for i, item in account.iterrows():
    df = pd.read_parquet(by_size[item.queries])
    assert df.curve.nunique() == item.curves
    groups = []
    for cid, g in df.groupby("curve", sort=False):
        g = g.sort_values("T")
        n = len(g)
        slots = sorted({round(f*(n-1)) for f in (0.5,0.8)})
        if n < 3 or len(slots) != 2:
            continue
        T, y, base = g["T"].values, g.truth.values, g.pred.values
        h = g.iloc[0]
        mix = update_curve_residuals(h.T1,T,base,y,slots,mode="mix")
        ref = pure_pchip_or_flat(h.T0,h.y0,h.T1,h.y1,T,y,slots,kind="pure_pchip")
        mask = np.ones(n,dtype=bool)
        mask[slots] = False
        delta = y[mask]-g.anchor.values[mask]
        groups.append([mask.sum(),delta.sum(),delta@delta,((y-mix)[mask]**2).sum(),((y-ref)[mask]**2).sum()])
    x = np.array(groups)
    def scores(stats):
        count,total,square,model,reference = stats.T
        den = square-total**2/count
        return 1-model/den,1-reference/den
    v,p = scores(x.sum(axis=0))
    np.testing.assert_allclose([v,p,len(x),x[:,0].sum()],[item.two_point_R2,item.pure_pchip_R2,item.scored_curves,item.scored_queries],atol=1e-10,rtol=0)
    if i>=2:
        r=main.iloc[[0,1,5,6][i-2]]
        np.testing.assert_allclose([v,p],[r.two_probe_v25_mix,r.two_probe_pure_pchip],atol=1e-10,rtol=0)
    if i in [2,3,5]:
        r=fixed.iloc[[2,3,5].index(i)]
        np.testing.assert_allclose([v,p],[r.k2_V25,r.k2_PCHIP],atol=1e-10,rtol=0)
    rng=np.random.default_rng(42)
    diff=[]
    for _ in range(40):
        a,b=scores(x[rng.integers(len(x),size=(50,len(x)))].sum(axis=1))
        diff.extend(a-b)
    lo,hi=np.quantile(diff,[.025,.975])
    print(item.cohort,round(v-p,5),round(lo,5),round(hi,5),flush=True)
    rows.append(dict(cohort=item.cohort,curves=len(x),queries=int(x[:,0].sum()),V25=v,PCHIP=p,difference=v-p,lo=lo,hi=hi))
pd.DataFrame(rows).to_csv(out/"paired_strict.csv",index=False)
