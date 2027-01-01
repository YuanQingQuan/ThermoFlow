from pathlib import Path
import numpy as np
import pandas as pd
root=Path(__file__).resolve().parents[2]
out=root/'outputs/replay'
df=pd.read_parquet(root/'assets/figure_data/corpus_curves.parquet')
rows=[]
for uid,doi,t,k,s,sg,has in zip(df.uid,df.doi,df.t,df.k,df.s,df.sg,df.has_e):
    for channel in ['total','lattice']:
        if channel=='lattice':
            if not has:
                continue
            k=k-(1.5+np.exp(-np.abs(s)/116))*1e-8*sg*t
        for cutoff in (250,400,500):
            floor = 0.01 if channel=="lattice" else 0.0
            keep=(t>=cutoff)&np.isfinite(k)&(k>floor)
            if keep.sum()<4 or np.ptp(k[keep])==0:
                continue
            x=np.log(t[keep])
            y=np.log(k[keep])
            x-=x.mean()
            y-=y.mean()
            beta=-(x@y)/(x@x)
            r2=(x@y)**2/(x@x)/(y@y)
            rows.append((uid,doi,channel,cutoff,beta,r2))
data=pd.DataFrame(rows,columns=['uid','doi','channel','cutoff','beta','R2'])
data.to_csv(out/'s14_fits.csv',index=False)
audit=[]
for (channel,cutoff),g in data.groupby(['channel','cutoff']):
    n=len(g)
    f=g.assign(strict=g.beta.between(.8,1.2)&(g.R2>=.95),narrow=g.beta.between(.9,1.1)&(g.R2>=.95))
    a=f.groupby('doi').strict.agg(['sum','size']).values
    rng=np.random.default_rng(42)
    draws=np.concatenate([a[rng.integers(len(a),size=(50,len(a)))].sum(axis=1) for _ in range(40)])
    lo,hi=np.quantile(100*draws[:,0]/draws[:,1],[.025,.975])
    audit.append(dict(channel=channel,cutoff=cutoff,n=n,groups=len(a),pct=f.strict.mean()*100,narrow=f.narrow.mean()*100,lo=lo,hi=hi))
print(pd.DataFrame(audit).to_string(index=False))
checks=pd.DataFrame(audit)
checks.to_csv(out/"s14_replay.csv",index=False)
np.testing.assert_array_equal(checks.n,[11954,9857,7977,17126,13993,11535])
np.testing.assert_array_equal(checks.groups,[3803,3039,2446,5193,4091,3354])
