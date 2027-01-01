"""Independent replay from the temperature and conductivity vectors, with fitted curve records."""
from pathlib import Path
import numpy as np
import json
import pandas as pd
from scipy.special import expit
from scipy.stats import spearmanr,norm
root=Path(__file__).resolve().parents[2]
out=root/'outputs/replay'
out.mkdir(exist_ok=True,parents=True)
stats={}
d=pd.read_parquet(root/'assets/figure_data/corpus_curves.parquet')
def fit(t,k):
    x=np.log(t)
    y=np.log(k)
    x-=x.mean()
    y-=y.mean()
    return -(x@y)/(x@x), (x@y)**2/(x@x)/(y@y) if y@y else 0.
b,r=np.array([fit(t,k) for t,k in zip(d.t,d.k)]).T
m=d['shape']=='monotone_down'
strict=(b>=.8)&(b<=1.2)&(r>=.95)
narrow=(b>=.9)&(b<=1.1)&(r>=.95)
d['beta']=b
d['fit_r2']=r
d['strict']=strict
d['narrow']=narrow
d[['uid','doi','family','shape','beta','fit_r2','strict','narrow']].to_csv(out/'s2_curve_fits.csv',index=False)
print('S2',len(d),m.sum(),strict.sum(),narrow.sum(),(b[m]<.8).sum(),strict[m].sum(),(b[m]>1.2).sum(),np.quantile(b[m],[.25,.5,.75]),np.quantile(r[m],[.25,.5,.75]))
print('S11',d.doi.nunique(),100*strict.mean(),100*(~m).mean())
d['up']=(d['shape']=='upturn').astype(float)
d['lnk']=np.log(d.kap)
d['span']=d.Tmax-d.t.map(min)
def logistic(frame):
    X=pd.get_dummies(frame[['lnk','Tmax','span','family']],drop_first=True,dtype=float).values
    X=np.column_stack([np.ones(len(X)),X])
    y=frame.up.values
    u=np.zeros(X.shape[1])
    for step in range(60):
        prob=expit(X@u)
        h=X.T@((prob*(1-prob))[:,None]*X)
        delta=np.linalg.solve(h,X.T@(y-prob))
        u+=delta
        if abs(delta).max()<1e-9:
            break
    inv=np.linalg.inv(h)
    g=pd.DataFrame((y-prob)[:,None]*X).groupby(frame.doi.to_numpy()).sum().values
    n,p=X.shape
    v=inv@g.T@g@inv*(len(g)/(len(g)-1))*(n-1)/(n-p)
    print('S3',len(frame),u[1],u[1]/np.sqrt(v[1,1]),2*norm.sf(abs(u[1])/np.sqrt(inv[1,1])))
    se=float(np.sqrt(v[1,1]))
    z=u[1]/se
    return dict(n_obs=n,n_doi_clusters=len(g),beta_lnk=u[1],or_lnk=np.exp(u[1]),se_iid=np.sqrt(inv[1,1]),se_cluster=se,z_cluster=z,p_cluster=2*norm.sf(abs(z)),ci95_beta_cluster=[u[1]-1.96*se,u[1]+1.96*se])
stats["law1_cluster_logit"]=logistic(d)
stats["nonmetal"]=logistic(d[~d.family.isin(['Metal_Alloy','Nitride_Carbide_Boride','SiGe_Alloy'])])
stats['families']={}
for family in ['PbTe','Skutterudite','SiGe','GeTe','Oxide']:
    g=d[d.family.str.startswith(family)]
    low,high=g.kap.quantile([.25,.75])
    rho,prob=spearmanr(g.kap,g.up)
    stats["families"][family] = dict(n=len(g),q25_kap=round(low,2),q75_kap=round(high,2),
        upturn_q1_pct=100*g[g.kap<=low].up.mean(),upturn_q4_pct=100*g[g.kap>=high].up.mean(),
        spearman_r=rho,p_value=prob)
    print(family,len(g),low,high,g[g.kap<=low].up.mean(),g[g.kap>=high].up.mean(),spearmanr(g.kap,g.up))
g=d.dropna(subset=['Tmin','Tsp'])
print('S11',len(g),g.doi.nunique(),(g.Tmin<=g.Tsp).mean(),(g.Tmin/g.Tsp).median(),spearmanr(g.Tmin,g.Tsp))
regimes=[]
for threshold in [250,400,500]:
    a=[]
    for doi,t,k in zip(d.doi,d.t,d.k):
        sel=t>=threshold
        if sel.sum()>=4 and np.ptp(k[sel])>0:
            a.append((doi,*fit(t[sel],k[sel])))
    f=pd.DataFrame(a,columns=['doi','beta','r2'])
    bb,rr=f.beta.values,f.r2.values
    regimes.append(dict(cutoff_K=threshold,curves=len(f),dois=f.doi.nunique(),strict_pct=100*((bb>=.8)&(bb<=1.2)&(rr>=.95)).mean(),narrow_pct=100*((bb>=.9)&(bb<=1.1)&(rr>=.95)).mean()))
    print('S14',threshold,len(a),100*((bb>=.8)&(bb<=1.2)&(rr>=.95)).mean(),100*((bb>=.9)&(bb<=1.1)&(rr>=.95)).mean())
g=g.copy()
g['Eg']=[2*abs(s[np.argmin(abs(t-temp))])*temp*1e-6 for s,t,temp in zip(g.s,g.t,g.Tsp)]
g['lnsigma']=[np.log(a[np.isfinite(a)&(a>0)][0]) for a in g.sg]
for extra in [[],['lnsigma']]:
    a=g.dropna(subset=extra)
    x=pd.get_dummies(a[['lnk','Tmax','Eg','family']+extra],drop_first=True,dtype=float).values
    x=np.column_stack([np.ones(len(x)),x])
    y=(a.Tmin/a.Tsp).values
    inv=np.linalg.inv(x.T@x)
    coef=inv@x.T@y
    n,p=x.shape
    u=pd.DataFrame((y-x@coef)[:,None]*x).groupby(a.doi.to_numpy()).sum().values
    cov=inv@u.T@u@inv*len(u)/(len(u)-1)*(n-1)/(n-p)
    z=a[['Tmin','Tsp']].values
    resid=z-x@np.linalg.lstsq(x,z,rcond=None)[0]
    print('S3 lead',len(a),coef[1],coef[1]/np.sqrt(cov[1,1]),spearmanr(*resid.T))

    rho,pval=spearmanr(*resid.T)
    if not extra:
        se=np.sqrt(cov[1,1])
        z=coef[1]/se
        stats['law2_cluster_ols']=dict(n_obs=n,n_doi_clusters=len(u),beta_lnk=coef[1],se_iid=np.sqrt(inv[1,1]*np.sum((y-x@coef)**2)/(n-p)),se_cluster=se,z_cluster=z,p_cluster=2*norm.sf(abs(z)))
    stats['partial_sigma' if extra else 'partial']=dict(rho=rho,p=pval)
g[['uid','doi','family','Tmin','Tsp','Tmax','lnk','Eg','lnsigma']].to_csv(out/'s3_controls.csv',index=False)
(out/'cluster_replay.json').write_text(json.dumps(stats,indent=2),encoding='utf8')

pd.DataFrame(regimes).to_csv(out/'s14_total.csv',index=False)
assert [len(d),m.sum(),strict.sum(),narrow.sum(),(b[m]<.8).sum(),strict[m].sum(),(b[m]>1.2).sum()]==[17130,8024,1463,744,5833,1339,617]
assert [len(g),g.doi.nunique(),d.doi.nunique()]==[2074,984,5195]
assert np.isfinite(g.lnsigma).all()

pd.DataFrame([
    ("Total curated curves",len(d),100),
    ("Monotonically decreasing",m.sum(),100*m.mean()),
    ("Non-monotonic or rising",len(d)-m.sum(),100*(~m).mean()),
    ("Strict 1/T",strict.sum(),strict.mean()*100),
    ("Narrow 1/T",narrow.sum(),narrow.mean()*100),
    ("Shallow",sum(b[m]<.8),100*(b[m]<.8).mean()),
    ("Strict within monotone",strict[m].sum(),100*strict[m].mean()),
    ("Steep",sum(b[m]>1.2),100*(b[m]>1.2).mean()),
    ("Median beta",np.median(b[m]),None),
    ("Beta IQR",str(np.quantile(b[m],[.25,.75])),None),
    ("Median fit R2",np.median(r[m]),None),
    ("R2 IQR",str(np.quantile(r[m],[.25,.75])),None)
],columns=["metric","count","share_pct"]).to_csv(out/'s2_direct.csv',index=False)
