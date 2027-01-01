from pathlib import Path
import json
import pandas as pd
import numpy as np
root=Path(__file__).resolve().parents[2]
out=root/'outputs/replay'
bench=root/'data/benchmarks'
checks=[]
def check(item, name, source, value, target, tolerance=1e-8):
    ok=abs(value-target)<=tolerance
    checks.append(dict(item=item,metric=name,input=source,replayed=value,reference=target,diff=value-target,passed=ok))
def leaves(item, a, b, source, field=''):
    if isinstance(a,dict):
        for k,v in a.items():
            leaves(item,v,b[k],source,field+'/'+k)
    elif isinstance(a,list):
        assert len(a)==len(b)
        for i,v in enumerate(a):
            leaves(item,v,b[i],source,field+'/'+str(i))
    elif isinstance(a,(float,int)) and np.isfinite(a):
        check(item,field,source,a,b)
    else:
        assert a==b or (isinstance(a,float) and np.isnan(a) and np.isnan(b))
for path in sorted(out.glob('v25_fig*.json')):
    val=json.loads(path.read_text(encoding='utf8'))
    ref=json.loads((bench/path.name).read_text(encoding='utf8'))
    for key,record in val.items():
        if key.startswith(('fig6a_','fig6gh_')):
            continue
        leaves(key,record,ref[key],path.name)
p=bench/'v25_supp_results.json'
a=json.loads((root/'outputs/v25'/p.name).read_text(encoding='utf8'))
b=json.loads(p.read_text(encoding='utf8'))
for key in a:
    if key.startswith("table_s17"):
        assert a[key]["n_curves_batch"]==b[key]["n_curves_batch"]
        assert a[key]["n_points_batch"]==b[key]["n_points_batch"]
        assert min(a[key].values())>0
        continue
    leaves(key,a[key],b[key],p.name)
raw=pd.read_parquet(root/'assets/figure_data/corpus_curves.parquet')
fits=pd.read_csv(out/'s2_curve_fits.csv')
assert np.array_equal(raw.uid,fits.uid)
for i,r in enumerate(pd.read_csv(out/'s2_direct.csv').itertuples()):
    if i<8:
        row=pd.read_csv(root/'outputs/tables/table_s2_powerlaw.csv').iloc[i]
        check('S2',r[1], 's2_curve_fits.csv',float(r[2]),float(row.iloc[1]))
for a,r in zip(pd.read_csv(out/'s14_replay.csv').itertuples(),[4,5,6,0,1,2]):
    line=pd.read_csv(root/'outputs/tables/table_s14_kappal.csv').iloc[r]
    assert line.iloc[0].startswith(a.channel)
    for k,j in [('n',1),('groups',2),('pct',3),('lo',4),('hi',5),('narrow',6)]:
        check('S14',f'{a.channel}/{a.cutoff}/{k}','s14_fits.csv',getattr(a,k),line.iloc[j])
cl=json.loads((out/'cluster_replay.json').read_text())
for idx,name in [(5,'law1_cluster_logit'),(9,'law2_cluster_ols')]:
    row=pd.read_csv(root/'outputs/tables/table_s11_doi_cluster.csv').iloc[idx]
    for k,j in [('beta_lnk',3),('se_iid',4),('z_cluster',6),('p_cluster',7)]:
        check('S11',name+'/'+k,'cluster_replay.json',cl[name][k],float(row.iloc[j]))
ablation=json.loads((out/"s23_refit.json").read_text(encoding="utf8"))
original=json.loads((bench/"v25_full_benchmark.json").read_text(encoding="utf8"))["ablations"]
leaves("S23",ablation,original,"s23_refit.json")
df=pd.DataFrame(checks)
df[df.item=="S23"].to_csv(out/"s23_comparison.csv",index=False)
df.to_csv(out/'numeric_replay.csv',index=False)
print(df.groupby('item').passed.agg(['sum','size']))
print(df.loc[~df.passed].head(5).to_string(index=False))
assert df.passed.all()
