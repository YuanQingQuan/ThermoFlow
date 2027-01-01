from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize, TwoSlopeNorm
from matplotlib.lines import Line2D
import pandas as pd

out=Path(__file__).resolve().parents[3]/'outputs'/'figures'/'_staging'
out.mkdir(parents=True,exist_ok=True)
blue,sky,ice,red,coral,gold,pale,ink='#4573b4','#acd2e5','#d2edf2','#d7312d','#f2724d','#fee395','#fef9b7','#172f49'
palette=[blue,sky,ice,pale,gold,coral,red]
scale=LinearSegmentedColormap.from_list('card',palette)
groups=['oot_strict_clean','external_clean','local_all']
names=['Unseen','External','LFA-467']

def reset(ax,letter,title):
    ax.clear()
    ax.set_title(title,loc='left',fontsize=11,pad=11,color=ink)
    ax.text(-.065,1.04,letter,transform=ax.transAxes,fontsize=14,va='bottom',ha='right',color=ink)
    ax.spines[['top','right']].set_visible(False)
    ax.set_axisbelow(True)
    ax.tick_params(length=2.7)
    return ax

def cells(ax,values,rows,cols,norm,fmt='.1f',reverse=False,size=8):
    mat=np.asarray(values)
    cmap=scale.reversed() if reverse else scale
    ax.grid(False)
    ax.pcolormesh(np.arange(len(cols)+1)-.5,np.arange(len(rows)+1)-.5,mat,cmap=cmap,norm=norm,edgecolors='white',lw=1.25)
    ax.set_ylim(len(rows)-.5,-.5)
    ax.set_xticks(range(len(cols)),cols,fontsize=7.8)
    ax.set_yticks(range(len(rows)),rows,fontsize=7.6)
    ax.tick_params(length=0,pad=4)
    ax.spines[:].set_visible(False)
    for (j,k),v in np.ndenumerate(mat):
        color='white' if np.dot(cmap(norm(v))[:3],[.299,.587,.114])<.56 else ink
        ax.text(k,j,format(v,fmt) if np.isfinite(v) else '–',ha='center',va='center',color=color,fontsize=size)

def robustness(a,base):
    data=base.J25
    ax=reset(a[0],'a','One probe by curve shape')
    rows=[]
    labels=[]
    for key,shape in zip(['monotonic_decrease','v_upturn','monotonic_increase','non_monotonic_peak'],['Fall','Upturn','Rise','Peak']):
        for k,n in zip(groups,['Uns.','Ext.','LFA']):
            r=data['fig4a_morphology_1p'][k].get(key)
            if r and r['n_points']:
                rows.append([r[t+'_R2'] for t in ['flat','pchip','v25']])
                labels.append(shape+' · '+n)
    cells(ax,rows,labels,['Constant','PCHIP','Model'],Normalize(.65,1),'.3f',True)
    ax.set_xlabel('One-probe response score  '+base.R2)
    ax=a[1]
    x,y=ax.lines[0].get_data()
    z=ax.lines[1].get_ydata()
    ins=ax.inset_axes([.44,.49,.51,.27])
    ins.bar(x,np.array(y)-z,width=3.5,color=blue)
    ins.set_xticks([5,50,95])
    ins.set_title('Gain over constant',fontsize=7.4,pad=1)
    ins.tick_params(labelsize=6.5,length=2)
    ins.spines[['right','top']].set_visible(False)
    ax=reset(a[2],'c','Probe noise and measurement count')
    vals=[]
    for k in groups:
        for noise in ['3pct','5pct']:
            row=data['fig4c_noise_robustness'][noise][k]
            vals.append([row[f'k{n}_{method}'] for n in [1,2] for method in ['flat','pchip','v25']])
    cells(ax,vals,[f'{n} {s}%' for n in names for s in [3,5]],['Flat\n1','PCHIP\n1','TF\n1','Flat\n2','PCHIP\n2','TF\n2'],Normalize(.80,.98),'.3f',True,7.2)
    ax.axvline(2.5,c='white',lw=3)
    ax.set_xlabel('Method and probe count  ('+base.R2+')')
    ax=a[3]
    for line in ax.lines:
        x,y=line.get_data()
        if len(x)>5:
            ax.fill_between(x,x,y,color=line.get_color(),alpha=.075)
    ax=a[4]
    x,y=ax.lines[0].get_data()
    rates=np.diff(np.r_[0,x*y/100])
    bins=np.array_split(rates,10)
    ax=reset(ax,'e','Upturns by predicted risk')
    pct=np.array([100*np.mean(z) for z in bins])
    ax.bar(range(1,11),pct,color=scale(np.linspace(.98,.02,10)),width=.82)
    ax.axhline(y[-1],c=ink,lw=.9,ls='--')
    ax.text(9.9,y[-1]+11,f'Overall {y[-1]:.1f}%',ha='right',fontsize=7.5)
    ax.plot(np.arange(1,11),y[np.cumsum([len(z) for z in bins])-1],color=ink,marker='o',ms=3.6,lw=1.4,label='Cumulative')
    ax.set_xticks(range(1,11))
    ax.set(xlabel='Risk decile (highest first)',ylabel='Observed upturn (%)',ylim=(0,100))
    ax.legend(loc='upper right',fontsize=7.5)
    ax.text(.96,.8,f'Top 400   {y[399]:.1f}%',ha='right',transform=ax.transAxes,fontsize=8)
    ax=a[5]
    ext=base.v25_pts(groups[1])
    errors=np.abs(ext.truth-ext.pred)
    summary=errors.groupby(pd.qcut(ext.ep_std,15,duplicates='drop'),observed=True).quantile([.25,.75]).unstack()
    med=ext.ep_std.groupby(pd.qcut(ext.ep_std,15,duplicates='drop'),observed=True).median()
    ax.fill_between(med.values,summary[.25].values,summary[.75].values,color=coral,alpha=.33)
    ax.text(.46,.93,'Median and IQR',transform=ax.transAxes,fontsize=8)
    ax=reset(a[6],'g','Calibration by interval width')
    vals=[]
    for k in groups:
        g=base.v25_pts(k).sort_values('ci90_hw')
        vals.append([100*part.mean() for part in np.array_split((abs(g.truth-g.pred)<=g.ci90_hw).values,10)])
    cells(ax,np.array(vals).T,range(1,11),names,TwoSlopeNorm(90,72,101),'.1f',True)
    ax.set_ylabel('Interval width decile')
    ax.set_xlabel('Coverage (%) at nominal 90%')
    ax=reset(a[7],'h','Selective prediction')
    ax.axhline(0,color=ink,lw=.8)
    x=np.array([50,60,70,80,90,100])
    for k,col,name,marker in zip(groups,[blue,'#f79015',red],names,['o','s','D']):
        sel=data['fig4_uq_s16']['selective'][k]
        delta=np.array([sel[str(v)]-sel['100'] for v in x])
        ax.plot(x,delta,color=col,marker=marker,lw=1.65,ms=4,mec='white',mew=.5,label=name)
        ax.fill_between(x,0,delta,color=col,alpha=.12)
    ax.legend(loc='upper right',fontsize=7.2)
    ax.set(xlabel='Retained queries (%)',ylabel='Change from full-data '+base.R2,ylim=(-.1,.085))
    ax=reset(a[8],'i','Distribution shift across cohorts')
    for j,(k,n,col) in enumerate(zip(groups,names,[blue,coral,red])):
        scores=base.v25_pts(k).ood.clip(lower=.001).values
        bins=np.linspace(-3,max(1.5,np.log10(scores.max())),55)
        hist,edges=np.histogram(np.log10(scores),bins)
        x=10**((edges[1:]+edges[:-1])/2)
        ax.fill_between(x,j,j+.75*hist/hist.max(),color=col,alpha=.5)
        lo,mid,hi=np.percentile(scores,[25,50,75])
        ax.plot([lo,hi],[j,j],lw=3,color=col)
        ax.scatter(mid,j,s=30,c=ink,zorder=3)
        ax.text(.97,j+.54,f'{mid:.3f}',transform=ax.get_yaxis_transform(),ha='right',fontsize=8)
    ax.set_xscale('log')
    ax.set_yticks(range(3),names)
    ax.set_xlabel('OOD score with median and IQR')


def transfer(a,base):
    report=base.J67
    ax=a[0]
    ax.set_title('Transfer across 16 databases',loc='left')
    for ax in a[1:3]:
        x,truth=ax.lines[0].get_data()
        ax.lines[0].set_label('Measured')
        ax.collections[-1].set_label('90% PI')
        ax.get_legend().remove()
        ax.legend(loc='upper center',ncol=3,fontsize=6.3,columnspacing=.55,handlelength=1.35)
        ins=ax.inset_axes([0,0,1,.185])
        for j,line in enumerate(ax.lines[1:4]):
            err=100*(line.get_ydata()/truth-1)
            ins.plot(x,err,color=line.get_color(),lw=1.1,marker='.',ms=3)
        ins.axhline(0,c=ink,lw=.5)
        ins.tick_params(labelsize=6.4,length=1)
        ins.set_xticks([])
        ins.set_facecolor('#f5f8fb')
        ins.spines[['right','top']].set_visible(False)
        lo,hi=ax.get_ylim()
        ax.set_ylim(lo-.38*(hi-lo),hi+.24*(hi-lo))
        ax.set_yticks([v for v in ax.get_yticks() if lo<=v<=hi])
        ins.set_xlim(ax.get_xlim())
        ins.set_yticks([0,max(1,round(ins.get_ylim()[1]*.7))])
        ins.set_ylabel('%',fontsize=7,labelpad=0)
    ax=reset(a[3],'d','Half-budget policy comparison')
    ks=groups[:2]+['third_party_16_clean','new_10_dbs_clean']
    cohorts=['Unseen','External','16 DBs','10 new']
    metrics=[report['fig6def_active_acquisition'][k]['B05'] for k in ks]
    policies=['highT_span','farthest_point','low_kappa_prior','pure_uq','uq_plus_risk']
    vals=[[100*(1-m[key]['RMSE']/m['random_mean']['RMSE']) for m in metrics] for key in policies]
    cells(ax,vals,['High T','Diversity','κ prior','UQ','UQ + risk'],cohorts,Normalize(min(0,np.min(vals)),np.max(vals)),'.1f',True)
    ax.set_xlabel('RMSE reduction vs random (%)')
    ax=a[4]
    ax.texts[-2].set_text('UQ')
    ax.texts[-2].set_color('#007D78')
    for j,m in enumerate(metrics):
        ax.scatter(m['uq_plus_risk']['P95_APE'],j+.18,color=coral,s=21,marker='D')
    ax.text(.32,.94,'UQ + risk',transform=ax.transAxes,color=coral,fontsize=7)
    ax=a[5]
    table=pd.read_csv(base.ROOT/'outputs/tables/table2_acquisition.csv')
    t=table[table.budget.str.startswith('1.0')]
    for j,r in enumerate(t.itertuples()):
        ax.text(.99,j+.37,f'{r.rmse_change_pct:+.1f}%',transform=ax.get_yaxis_transform(),ha='right',fontsize=7.4)
    ax.text(.99,-.34,'RMSE',transform=ax.get_yaxis_transform(),ha='right',fontsize=7.5)
    ax=a[6]
    lfa=report['fig6gh_lfa_transfer']
    records=[lfa[k] for k in ['zero_shot','loao_residual_cal','one_probe','two_probe']]
    for j,row in enumerate(records):
        v=row.get('MedAPE_pct',row.get('MedAPE'))
        ax.text(j,.28,f'{v:.2f}%',ha='center',color='white' if j!=2 else ink)
    ax.text(.5,.71,'In bars: MedAPE',ha='center',transform=ax.transAxes,fontsize=7.4)
    ax=reset(a[7],'h','LFA-467 drift and stability')
    z=base.JMAIN['zero_shot']['local_2023plus']
    jk=lfa['jackknife_2p']
    vals=[z['pure_slope_v21']['R2'],z['v25_full']['R2'],records[0]['R2_delta'],records[2]['R2_delta'],jk['mean']]
    ax=reset(a[7],'h','Archive drift and stability')
    ax.set_yticks([0,1,2,3,4],['Slope · 2023+','TF · 2023+','All · 0 probes','All · 1 probe','JK · 2 probes'],fontsize=7.4)
    ax.set_ylim(4.5,-.6)
    ax.set_xlim(-.4,1.17)
    ax.axvline(0,c=ink,lw=.7)
    ax.axhspan(-.52,1.48,color=gold,alpha=.26)
    for j,v in enumerate(vals):
        col=[coral,red,blue,blue,blue][j]
        ax.plot([0,v],[j,j],lw=3,color=col)
        ax.scatter(v,j,c=col,s=33,zorder=3)
        ax.text(v+.045 if j else v+.02,j-.2,f'{v:.3f}',fontsize=7.7,color=ink)
    ax.set_xlabel(base.R2)
    ax.text(.28,.025,f"JK  {jk['min']:.3f}–{jk['max']:.3f}",transform=ax.transAxes,fontsize=7)
    ax=a[8]
    vals=np.concatenate([l.get_ydata() for l in ax.lines])
    ax.set_ylim(top=max(450,vals.max()*2))
    side=ax.inset_axes([.81,0,.19,1])
    side.hist(vals,bins=np.geomspace(vals.min(),vals.max(),21),orientation='horizontal',color=sky,edgecolor='white')
    side.set_yscale('log')
    side.set_ylim(ax.get_ylim())
    side.axis('off')
    lo,hi=ax.get_xlim()
    ax.set_xlim(lo,hi+.24*(hi-lo))
    ax.set_xticks([300,400,500,600,700])

def physics(a,base):
    g=base.D
    g=g[(g['shape']=='upturn')&g.has_e&g.Tsp.notna()].copy()
    g['ratio']=g.Tmin/g.Tsp
    ax=a[1]
    ax.collections[0].set_cmap(scale)
    ins=ax.inset_axes([.6,.055,.37,.22])
    delta=g.Tmin-g.Tsp
    vals,bins=np.histogram(delta,24)
    ins.bar(bins[:-1],vals,np.diff(bins),align='edge',color=np.where(bins[:-1]<0,blue,red))
    ins.set_title('Lag (K)',fontsize=7.4,pad=1)
    ins.tick_params(labelsize=6,length=2)
    ins.spines[['right','top']].set_visible(False)
    ax=a[3]
    fs=g.groupby('family').ratio.agg(['median','size']).query('size>=15').sort_values('median')
    for j,key in enumerate(fs.index):
        lo,hi=g.loc[g.family==key,'ratio'].quantile([.25,.75])
        ax.plot([lo,hi],[j,j],color=ink,lw=1.2)
    for idx,(fam,target) in enumerate([('Bi2Te3_Chalcogenide',.88),('SnSe_Chalcogenide',1.06)]):
        ax=a[4+idx]
        frame=g[g.family==fam]
        row=frame.loc[(frame.ratio-target).abs().idxmin()]
        ax.text(.58,.935,f'{row.Tmin-row.Tsp:+.0f} K',transform=ax.transAxes,ha='right',color=red)
        ax.fill_between(row.t,row.k,min(row.k),color=sky,alpha=.25)
        ax.text(.60,.035,f'{len(frame)} family curves',ha='right',transform=ax.transAxes,fontsize=7.4)
        ax.scatter(row.Tmin,min(row.k),marker='o',s=73,facecolor='none',edgecolor=blue,zorder=4)
        twin=next(t for t in a if t!=ax and t.get_shared_x_axes().joined(ax,t))
        twin.scatter(row.Tsp,max(abs(np.asarray(row.s))),marker='s',s=64,facecolor='none',edgecolor=red,zorder=5)
    ax=a[6]
    ax.axvspan(.5,4.5,color=gold,alpha=.18,zorder=0)
    ax.axvspan(4.5,6.5,color=sky,alpha=.2,zorder=0)
    projection=next(v for v in a if v.name=='3d')
    xyz=np.array(projection.collections[0]._offsets3d)
    spec=projection.get_subplotspec()
    fig=projection.figure
    projection.remove()
    ax=reset(fig.add_subplot(spec),'h','Morphology in coefficient space')
    pts=pd.concat([base.v25_pts(k).assign(dataset=k) for k in groups])
    shapes=pts.sort_values('T').groupby(['dataset','curve'],sort=False).apply(lambda r:base.clean_shape(np.exp(np.r_[r.anchor.iloc[0],r.truth.to_numpy()])),include_groups=False)
    order=pts.groupby(['dataset','curve'],sort=False).size().index
    shape=shapes.loc[order].values
    assert len(shape)==xyz.shape[1]
    for j,(key,name) in enumerate(zip(base.SHAPES,base.SHLABEL)):
        for k,cl in enumerate([blue,coral,red]):
            p=xyz[k,shape==key]
            y=j+(k-1)*.235
            lo,med,hi=np.percentile(p,[25,50,75])
            counts,edges=np.histogram(p,bins=np.linspace(-3.6,3.6,35))
            smooth=np.convolve(counts,[.2,.6,.2],'same')
            height=.117*smooth/smooth.max()
            ax.fill_between((edges[:-1]+edges[1:])/2,y-height,y+height,color=cl,alpha=.45)
            ax.plot([lo,hi],[y,y],lw=1.35,c=cl)
            ax.scatter(med,y,s=20,color=cl,edgecolor='white',lw=.5,zorder=3)
    ax.axvline(0,c=ink,lw=.7,ls=':')
    ax.set_yticks(range(5),base.SHLABEL,fontsize=7)
    for j,key in enumerate(base.SHAPES):
        ax.text(.96,j-.02,f'{sum(shape==key):,}',ha='right',va='center',fontsize=7.4,transform=ax.get_yaxis_transform())
    ax.set_xlim(-3.65,4.45)
    ax.set_ylim(4.55,-1.08)
    ax.legend(handles=[Line2D([],[],color=col,lw=3,label=f'PC {j+1}') for j,col in enumerate([blue,coral,red])],ncol=3,loc='upper center',fontsize=7.3)
    ax.set_xlabel('Component score, median and IQR')


def upgrade(fig,num,base):
    {2:physics,4:robustness,6:transfer}[num](fig.axes,base)
    fig.subplots_adjust(left=.088,right=.94,top=.945,bottom=.068,wspace=.49,hspace=.54)
    for ax in fig.axes:
        for t in ax.texts:
            if 'V25' in t.get_text():
                t.set_text(t.get_text().replace('V25','TF'))
    print('Upgraded',num,flush=True)


def energy(axes,cohorts,main,methods,labels,bp,policies,short):
    a,b,c,d,e,f,g,h,i=axes.flat
    for text in list(a.texts):
        if text.get_transform()==a.transAxes and text.get_text()!='a':
            text.remove()
    ins=a.inset_axes([.55,.46,.425,.27])
    for group,col,name in cohorts:
        ins.plot(range(3),[group['methods'][m]['zt_pts_R2'] for m in main[3:]],'o-',color=col,ms=3.5,lw=1.4)
    ins.set_xticks([0,1,2],['TF 0','TF 1','TF 2'])
    ins.set_title('Full-curve '+r'$R^2$',fontsize=8,pad=2)
    ins.tick_params(labelsize=6.8,length=2)
    screen=[]
    for k in methods:
        pair=[group['methods'][k] for group,_,_ in cohorts]
        screen.append([100*v['top10_recall'] for v in pair]+[100*v['screening_thresholds'][key]['f1'] for key in ['zt_ge_1.0','zt_ge_1.5'] for v in pair])
    reset(c,'c','Screening performance')
    cells(c,screen,labels,['Uns.','Ext.']*3,Normalize(40,100),'.1f',True,7.8)
    for x in [1.5,3.5]:
        c.axvline(x,c='white',lw=3)
    for x,name in zip([.5,2.5,4.5],['Top 10%','F1 ≥1.0','F1 ≥1.5']):
        c.text(x,-.62,name,ha='center',fontsize=7.5)
    c.set_xlabel('Recall and threshold F1 (%)')
    errors=[5,10,20,30,50]
    for group,col,name in cohorts:
        ep=group['eta_error_propagation']
        high=[ep[f'kappa_err_{k}pct']['eta_P95_pp_underest'] for k in errors]
        med=[ep[f'kappa_err_{k}pct']['eta_MAE_pp_underest'] for k in errors]
        e.fill_between(errors,med,high,color=col,alpha=.11)
        e.plot(errors,high,':',lw=1.15,c=col)
    e.set_ylim(0,8)
    e.text(.04,.675,'Dotted   P95 under.',transform=e.transAxes,fontsize=8.2)
    reset(g,'g','Unseen chemical formulas')
    g.set_yticks(range(5),labels[3:])
    g.set_ylim(4.65,-1.5)
    points=[]
    for j,(group,col,name) in enumerate(cohorts):
        for idx,k in enumerate(methods[3:]):
            r=group['unseen_formulas'][k]
            scores=[100*r[key] for key in ('top5_recall','top10_recall','top20_recall')]
            points.extend(scores)
            y=idx+(j-.5)*.39
            g.plot([min(scores),max(scores)],[y,y],color=col,lw=1,alpha=.7)
            for score,marker in zip(scores,['|','o','s']):
                g.plot(score,y,ls='none',marker=marker,ms=6 if marker=='|' else 4,mfc=col if marker!='s' else 'white',mec=col,mew=1)
        g.text(.02+j*.52,.94,f"{name} ({group['n_unseen_formula']})",transform=g.transAxes,color=col,fontsize=8)
    g.set_xlim(min(points)-3,103)
    g.set_xlabel('Recall at three shortlist sizes (%)')
    g.legend(handles=[Line2D([],[],ls='none',marker=m,color=ink,ms=4,label=n) for m,n in zip(['|','o','s'],['5%','10%','20%'])],ncols=3,loc='upper center',bbox_to_anchor=(.5,.924),handletextpad=.1,columnspacing=1,fontsize=7)
    sub=h.inset_axes([.48,.36,.49,.26])
    for key,name,col,m,ls in policies[1:]:
        gains=[100*(1-z['zt_max_MAE']/r['zt_max_MAE']) for z,r in zip(bp[key],bp['Random'])]
        sub.plot([z['avg_budget'] for z in bp[key]],gains,ls,marker=m,ms=2.5,color=col,lw=1)
    sub.set_title('Gain vs random (%)',fontsize=7.6,pad=1)
    sub.tick_params(labelsize=6.3,length=2)
    sub.axhline(0,c=ink,lw=.5)
    i.fill_between([z['time_saved_vs_6step_pct'] for z in bp['PF_x_UQ_VOI']],[100*z['top10_recall'] for z in bp['Random']],[100*z['top10_recall'] for z in bp['PF_x_UQ_VOI']],color=gold,alpha=.36)

