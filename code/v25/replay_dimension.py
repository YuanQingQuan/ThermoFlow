"""Held-out curve compression with explicit split, temperature grid, and prefix mask."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.interpolate import BSpline
from numpy.polynomial.legendre import legvander
from run_v25_figs2_to_5 import load_clean_cohorts
from pulse_therm.learning.run_v10_study import corpus_to_v10_tasks

base=Path(__file__).resolve().parents[2]
dest=base/'outputs/replay'
dest.mkdir(exist_ok=True,parents=True)
grid=np.linspace(0,1,20)
cohorts=load_clean_cohorts()
def curves(key):
    data=cohorts[key]
    kwargs={'min_tq_k':323.15} if key=='oot_strict_clean' else {}
    tasks,meta=corpus_to_v10_tasks(data,**kwargs)
    if kwargs:
        meta=meta.loc[tasks['support_T'][:,1].astype(float)+273.15>=250]
    idx=np.unique(meta.curve_idx)
    frame=pd.read_parquet(base/f'data/probes_v25/v25_points_{key}.parquet')
    assert len(idx)==frame.curve.nunique()
    rows=[]
    for cid,g in frame.groupby('curve',sort=True):
        raw=data.iloc[idx[cid]]
        if raw.channel!='kappa' or len(g)<4:
            continue
        h=g.iloc[0]
        t=np.r_[h.T0,h.T1,g['T']]
        y=np.r_[h.y0,h.y1,g.truth]-h.y0
        assert np.all(np.diff(t)>0)
        u=np.log(t/t[0])/np.log(t[-1]/t[0])
        rows.append((key,raw.record_uid,raw.doi,h["shape"],*np.interp(grid,u,y)))
    return pd.DataFrame(rows,columns=['split','uid','doi','shape']+[f'grid{i}' for i in range(20)])
train,unseen,ext=map(curves,['train','oot_strict_clean','external_clean'])
assert set(train.doi.dropna()).isdisjoint(set(unseen.doi.dropna()))
pd.concat([train,unseen,ext]).to_csv(dest/'s4_s12_grid.csv',index=False)
x=train.iloc[:,4:].values
y=unseen.iloc[:,4:].values
assert len(x)==10804 and len(y)==1943 and len(ext)==1242
mask=unseen['shape'].eq('v_upturn').values
avg=x.mean(axis=0)
_,sing,vt=np.linalg.svd(x-avg,full_matrices=False)
def perf(z,hat):
    r=hat-z
    return (1-(r*r).sum()/np.square(z-z.mean()).sum(), np.percentile(abs(np.expm1(r))*100,95),np.sqrt(np.mean(r**2)))
modes=[]
for k in [1,2,3,4,6,8]:
    v=vt[:k].T
    rec=avg+(y-avg)@v@v.T
    weights=np.linalg.lstsq(v[:10],(y-avg)[:,:10].T,rcond=None)[0]
    pred=avg+weights.T@v.T
    full,p95,_=perf(y,rec)
    vv,v95,rmse=perf(y[mask],rec[mask])
    err=100*np.median(abs(np.expm1((pred-y)[:,10:])))
    modes.append([k,100*np.sum(sing[:k]**2)/np.sum(sing**2),full,p95,vv,rmse,v95,err])
cols=['dim','train_cum_var_pct','all_rec_R2','all_rec_P95','vshape_rec_R2','vshape_rec_RMSE','vshape_P95','prefix_extrap_MedAPE']
tab=pd.DataFrame(modes,columns=cols)
tab.to_csv(dest/'s12_refit.csv',index=False)
np.savez(dest/'s12_components.npz',grid=grid,mean=avg,basis=vt,singular_values=sing)
print(len(x),len(y),mask.sum(),len(ext),unseen['shape'].value_counts().to_dict())
print(tab.round(5).to_string(index=False))
stack=np.vstack([y,ext.iloc[:,4:].values])
leg=legvander(2*grid-1,8)
knots=np.r_[np.zeros(4),[.25,.5,.75],np.ones(4)]
spl=BSpline.design_matrix(grid,knots,3).toarray()
rows=[]
for kind,z in [('grid',stack),('scaled',stack/np.where(stack.std(0)>0,stack.std(0),1)),('legendre',stack@np.linalg.pinv(leg).T),('cubic',stack@np.linalg.pinv(spl).T)]:
    eig=np.linalg.svd(z-z.mean(0),compute_uv=False)**2
    rows.append([kind,len(z),z.shape[1],*list((100*eig.cumsum()/eig.sum())[[1,3,5]])])
t=pd.DataFrame(rows,columns=['representation','curves','dims','cum_pc2_pct','cum_pc4_pct','cum_pc6_pct'])
t.to_csv(dest/'s4_refit.csv',index=False)
print(t.round(3).to_string(index=False))
