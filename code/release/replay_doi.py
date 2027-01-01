"""Independent DOI bootstrap for the S11 curve statistics."""
from pathlib import Path
import pandas as pd
import numpy as np
from scipy.stats import spearmanr
root=Path(__file__).resolve().parents[2]
out=root/'outputs/replay'
data=pd.read_csv(out/'s2_curve_fits.csv')
corpus=pd.read_parquet(root/'assets/figure_data/corpus_curves.parquet')
assert np.array_equal(data.uid,corpus.uid)
hi=corpus.kap>15
up=corpus['shape']=='upturn'
data['high']=hi
data['up']=up
data['high_up']=hi&up
data['other']=corpus['shape']!='monotone_down'
data['n']=1
a=data.groupby('doi')[['other','strict','up','high_up','high','n']].sum().values
rng=np.random.default_rng(42)
def ratios(v):
    o,s,u,h,k,n=v.T
    return np.stack([100*o/n,100*s/n,100*u/n,100*h/k,(u/n)/(h/k)],axis=-1)
resamples=np.concatenate([a[rng.integers(len(a),size=(25,len(a)))].sum(axis=1) for _ in range(80)])
g=corpus.dropna(subset=['Tmin','Tsp'])
blocks=[f[['Tmin','Tsp']].values for _,f in g.groupby('doi')]
def measure(x):
    t,s=x.T
    return [100*(t<=s).mean(),np.median(t/s),spearmanr(t,s).statistic]
pair=np.array([measure(np.vstack([blocks[i] for i in rng.integers(len(blocks),size=len(blocks))])) for _ in range(2000)])
p=np.r_[ratios(a.sum(axis=0)),measure(g[['Tmin','Tsp']].values)]
low,high=np.quantile(np.column_stack([ratios(resamples),pair]),[.025,.975],axis=0)
table=pd.DataFrame(dict(statistic=["other","strict","up","high_up","ratio","early","median","spearman"]))
np.testing.assert_allclose(p,[53.158,8.541,23.590,6.873,3.433,76.085,.930,.628],atol=.00051,rtol=0)
table=table.assign(recomputed=p,seed42_low=low,seed42_high=high)
table.to_csv(out/'s11_doi_bootstrap.csv',index=False)
print(table[['recomputed','seed42_low','seed42_high']].to_string())
