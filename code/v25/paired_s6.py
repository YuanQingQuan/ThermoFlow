"""S6: fixed thermal and electrical corrections to the identical frozen operator."""
from pathlib import Path
import numpy as np
import pandas as pd
from run_v25_figs2_to_5 import load_clean_cohorts
from pulse_therm.learning.run_v10_study import corpus_to_v10_tasks

root=Path(__file__).resolve().parents[2]
out=root/'outputs/replay'
out.mkdir(exist_ok=True,parents=True)

def make_set(raw,key):
    kwargs=dict(min_tq_k=323.15) if key=='oot_strict_clean' else {}
    tasks,meta=corpus_to_v10_tasks(raw,**kwargs)
    if kwargs:
        meta=meta.loc[tasks['support_T'][:,1].astype(float)+273.15>=250]
    records=raw.iloc[np.unique(meta.curve_idx)].reset_index(drop=True)
    pts=pd.read_parquet(root/f'data/probes_v25/v25_points_{key}.parquet')
    assert len(records)==pts.curve.nunique()
    ok=[]
    for cid,g in pts.groupby('curve',sort=True):
        row=records.iloc[cid]
        if row.channel!='kappa':
            continue
        first=g.iloc[0]
        t=np.asarray(row.tk,dtype=float)
        def index(temperatures):
            pos=np.searchsorted(t,np.array(temperatures)-.001)
            assert (pos < len(t)).all(), (cid, t, temperatures)
            np.testing.assert_allclose(t[pos],temperatures,atol=.001,rtol=0)
            return pos
        supports=index([first.T0, first.T1])
        np.testing.assert_allclose([first.y0,first.y1],np.log(row.y[supports]),atol=1e-5)
        np.testing.assert_allclose(g.truth,np.log(row.y[index(g["T"].values)]),atol=1e-5)
        sig=row.sigma[supports[0]]
        seeb=row.seebeck[supports[0]]
        if np.isfinite(sig) and sig>0 and np.isfinite(seeb):
            ok.append((cid,row.record_uid,t[supports[0]],sig,seeb))
    anchors=pd.DataFrame(ok,columns=['curve','uid','T_support','conductivity','seebeck'])
    return pts.merge(anchors,on='curve',validate='many_to_one'),len(records)

def features(df):
    return np.column_stack([np.log(df.T0),df.y0,(df.y1-df.y0)/np.log(df.T1/df.T0),
                            np.log(df['T']/df.T1),np.log(df.conductivity),df.seebeck])
def r2(g,name):
    y=g.truth-g.anchor
    return 1-((g.truth-g[name])**2).sum()/((y-y.mean())**2).sum()

def main():
    cohorts=load_clean_cohorts()
    train,_=make_set(cohorts['train'],'train')
    x=features(train)
    center=x.mean(0)
    scale=x.std(0)
    delta=train.truth.values-train.pred.values
    weights={}
    for name,k in [('thermal',4),('electrical',6)]:
        design=np.column_stack([np.ones(len(x)),((x-center)/scale)[:,:k]])*x[:,3,None]
        weights[name]=np.linalg.solve(design.T@design+np.eye(k+1), design.T@delta)
    np.savez(out/'s6_corrections.npz',center=center,scale=scale,**weights)
    rows=[]
    for name in ['val','oot_strict_clean','external_clean']:
        frame,N=make_set(cohorts[name],name)
        xx=features(frame)
        for variant,w in weights.items():
            design=np.column_stack([np.ones(len(xx)),((xx-center)/scale)[:,:len(w)-1]])*xx[:,3,None]
            frame[variant]=frame.pred+design@w
        scores={k:r2(frame,k) for k in ['pred','thermal','electrical']}
        rows.append(dict(split=name,train_curves=train.curve.nunique(),eligible=frame.curve.nunique(),
                         total=N,queries=len(frame),**scores,gain=scores['electrical']-scores['thermal']))
        frame[['uid','curve','slot','T0','T1','T','conductivity','seebeck','truth','anchor','pred','thermal','electrical']].to_parquet(out/f's6_{name}.parquet',index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    pd.DataFrame(rows).to_csv(root/'outputs/tables/table_s6_paired.csv',index=False)
if __name__=='__main__':
    main()
