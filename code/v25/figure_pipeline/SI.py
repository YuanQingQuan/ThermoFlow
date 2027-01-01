from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
import pymupdf as pdf

out=Path(__file__).resolve().parents[3]/'outputs'/'figures'/'_staging'
root=Path(__file__).resolve().parents[3]
data=root/'outputs/peerreview_response'
def read(name):
    return pd.read_csv(data/(name+'.csv'))

blue,sky,ice,yellow,gold,orange,red,ink='#4573b4','#acd2e5','#d2edf2','#fef9b7','#fee395','#f2724d','#d7312d','#172f49'
plt.rcParams.update({'font.family':'Palatino Linotype','font.size':9.5,'axes.labelsize':10,'xtick.labelsize':8.6,'ytick.labelsize':8.6,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#536574','axes.linewidth':.7,'legend.frameon':False,'legend.fontsize':8.3,'pdf.fonttype':42,'svg.fonttype':'none','mathtext.fontset':'stix','text.color':ink,'axes.labelcolor':ink})
score=r'$R^2_{\Delta}$'
ratio=r'$T_q/T_1$'
def layout(titles):
    fig,axes=plt.subplots(2,3,figsize=(13.4,8.1))
    fig.subplots_adjust(left=.09,right=.98,top=.92,bottom=.105,wspace=.53,hspace=.49)
    for a,l,t in zip(axes.flat,'abcdef',titles):
        a.set_title(t,loc='left',fontsize=11.5,pad=12,color=ink)
        a.text(-.07,1.045,l,transform=a.transAxes,ha='right',va='bottom',fontsize=14)
        a.tick_params(length=3,width=.7)
        a.set_axisbelow(True)
    return fig,axes.flat

def save(fig,n):
    fig.canvas.draw()
    for a in fig.axes:
        for t in a.texts:
            assert fig.bbox.contains(*t.get_window_extent().get_points()[0]),t.get_text()
    for ext in ['pdf','svg','png']:
        fig.savefig(out/f'FigS{n}.{ext}',dpi=300)
    plt.close(fig)

def rows(a,names):
    a.set_yticks(range(len(names)),names)
    a.set_ylim(len(names)-.5,-.95)
    a.tick_params(axis='y',length=0,pad=5)
    a.grid(axis='x',color='#e5ebef',lw=.6)

def pair(a,x,y,names,labels,limit):
    rows(a,names)
    a.set_xlim(0,limit)
    for i,(u,v) in enumerate(zip(x,y)):
        a.plot([u,v],[i,i],color=sky,lw=4,solid_capstyle='round')
        a.scatter([u,v],[i,i],color=[blue,red],s=46,edgecolor='white',lw=.7,zorder=4)
        for val,c,dy in [(u,blue,-.19),(v,red,.25)]:
            a.text(val,i+dy,f'{val:.1f}',ha='center',va='center',color=c,fontsize=8.5)
    for j,c in enumerate([blue,red]):
        a.text(.03+j*.49,.95,labels[j],transform=a.transAxes,color=c,fontsize=8.6)

fig,(a,b,c,d,e,f)=layout(['Zero-shot architectural controls','Gain over no-basis GBDT','Noise in both anchors','Anchor spacing at 3% noise','Heat capacity across 588 curves','LFA-467 detector transients'])
ab=read('exp1_v25_ablations_and_pod')
arr=ab[['unseen_r2','new10_r2','local_r2']].values[::-1]
cmap=LinearSegmentedColormap.from_list('scores',[red,orange,gold,yellow,ice,sky,blue])
a.pcolormesh(np.arange(4)-.5,np.arange(9)-.5,arr,cmap=cmap,norm=TwoSlopeNorm(0,-.25,.71),edgecolors='white',lw=1.2)
for (i,j),val in np.ndenumerate(arr):
    a.text(j,i,f'{val:.4f}',ha='center',va='center',color='white' if val>.555 or val<-.15 else ink,fontsize=9)
a.set_yticks(range(8),['Full model','No gate','No basis','Bounded basis','Free basis','Matched MLP','POD + GBDT','POD + Ridge'])
a.set_xticks(range(3),['Unseen','10 new DBs','LFA-467'])
a.invert_yaxis()
a.spines[:].set_visible(False)
a.tick_params(length=0,pad=5)
a.set_xlabel('Zero-shot '+score)
st=read('exp1_v25_vs_gbdt_stratified')
delta=list(st.loc[st.axis=='provenance','delta_v25_minus_gbdt'])
for k in ['Top-10% OOD Tail','>=2.5x']:
    delta.append(st.loc[(st.cohort=='unseen')&(st.bin==k),'delta_v25_minus_gbdt'].item())
delta.append(ab.local_r2.iloc[-1]-ab.local_r2.iloc[5])
rows(b,['Starrydata2','6 seen libs','10 new DBs','Top 10% OOD','Ratio ≥2.5','LFA-467'])
b.axvline(0,c=ink,lw=.8)
b.set_xlim(-.015,.04)
for i,v in enumerate(delta):
    col=red if v<0 else blue
    b.plot([0,v],[i,i],lw=2.6,color=col)
    b.scatter(v,i,color=col,s=38,zorder=3)
    b.text(v+np.sign(v)*.0016,i,f'{v:+.4f}',ha='left' if v>0 else 'right',va='center',color=col,fontsize=8)
b.set_xlabel('Full model − no-basis GBDT  ('+score+' difference)')
ns=read('exp4a_anchor_noise_propagation')
for k,n,col,m in zip(['unseen','external','local'],['Unseen','External','LFA-467'],[blue,red,'#e98623'],['o','s','^']):
    g=ns[ns.cohort==k]
    for key,ls in [('v25','-'),('cold_slope','--')]:
        x=g.anchor_noise_pct.values
        y=g[key+'_r2_mean'].values
        sd=g[key+'_r2_std'].values
        c.fill_between(x,y-sd,y+sd,color=col,alpha=.14)
        c.plot(x,y,ls,marker=m,c=col,ms=4.5,mec='white',mew=.5,lw=1.55,label=n if ls=='-' else None)
c.axhline(0,c=ink,lw=.65,ls=':')
c.set(xlabel='Anchor noise (%)',ylabel='Zero-shot '+score,ylim=(-4.9,1.12))
c.legend(loc='lower left',bbox_to_anchor=(0,.085),handlelength=1.5)
c.text(.03,.035,'Solid: model     Dashed: cold slope',transform=c.transAxes,fontsize=8)
sp=read('exp4a_anchor_noise_by_dT01').query("cohort=='unseen'")
pair(d,sp.v25_medape,sp.cold_slope_medape,['<40 K','40–70 K','70–100 K','≥100 K'],['Full model','Cold slope'],24)
d.set_xlabel('MedAPE (%)')
cp=read('exp4b_cp_bridge_audit').iloc[1:]
for i,(key,col,name) in enumerate([('cp_bridge',blue,'Debye–Sommerfeld'),('const_cp',red,'Constant $C_p$')]):
    pos=np.arange(3)+(i-.5)*.34
    med=cp[key+'_medape_pct'].values
    high=cp[key+'_p90_ape_pct'].values
    e.bar(pos,med,.29,color=col,label=name)
    e.vlines(pos,med,high,color=col,lw=1.25)
    e.scatter(pos,high,marker='_',color=col,s=54)
    for x,y in zip(pos,med):
        e.text(x,y+.9,f'{y:.1f}',ha='center',color=col,bbox=dict(fc='white',ec='none',pad=.25),fontsize=8)
e.set_xticks(range(3),['1.0–1.5','1.5–2.0','≥2.0'])
e.set(xlabel='Temperature ratio '+ratio,ylabel=r'Relative $\Delta C_p$ error (%)',ylim=(0,60))
e.legend(loc='upper left')
e.text(.035,.67,'Bars: median\nCaps: 90th percentile',transform=e.transAxes,fontsize=8.3)
bundle=np.load(root/'data/local/lfa467_eval_tasks.npz')
for idx,col in zip([0,120,310,520],[blue,'#6491c1','#f79015',red]):
    wave=bundle['curves'][idx,1,0]
    temp=bundle['support_T'][idx,1]+273.15
    t=np.linspace(0,1,len(wave))
    f.plot(t,wave,c=col,lw=1.55,label=f'#{idx}  ({temp:.0f} K)')
    f.scatter(t[::6],wave[::6],s=8,c=col)
f.legend(loc='lower right')
f.set(xlabel=r'Normalized pulse time $t/t_{\rm end}$',ylabel='Normalized detector signal',xlim=(0,1))
save(fig,2)


fig,(a,b,c,d,e,f)=layout(['Half-budget acquisition','Four-sample carousel','Conformal interval width','Coverage at the 90% target','Temperature horizon','Cold-slope dependence'])
pol=read('exp2_active_dopt_comparison')
seeds=read('exp2_random_50seeds')
groups=['Unseen_Pubs','External_Clean','ThirdParty_16','New_10_DBs']
for i,k in enumerate(groups):
    random=seeds[seeds.cohort==k].r2.values
    assert len(random)==50
    v=a.violinplot(random,positions=[i],widths=.64,showextrema=False)
    v['bodies'][0].set(facecolor=sky,edgecolor=blue,alpha=.72)
    a.scatter(i+np.random.default_rng(i).uniform(-.105,.105,50),random,s=4,c=blue,alpha=.45,edgecolors='none')
    sub=pol[(pol.cohort==k)&(pol.budget==.5)]
    for j,(key,marker,col,name) in enumerate([('D-Optimal_Design','D','#f79015','D-optimal'),('V25_Calibrated_UQ','o',red,'Calibrated UQ')]):
        val=sub.loc[sub.policy==key,'r2'].item()
        a.scatter(i+(.085 if j else -.085),val,color=col,marker=marker,s=45,edgecolors='white',lw=.65,zorder=4,label=name if i==0 else None)
        if j:
            a.text(i,val+.023,f'{val:.3f}',ha='center',color=ink)
a.scatter([],[],s=25,c=sky,label='Random (50 seeds)')
a.set_xticks(range(4),['Unseen','External','16 sources','10 new'])
a.set(ylim=(.25,1.04),ylabel='Half-budget '+score,xlabel='Mean budget of 0.5 probes per curve')
a.legend(loc='lower left',handletextpad=.35)
par=read('exp2_lfa_walltime_pareto')
for k,col,name in [('External_Clean',blue,'External'),('New_10_DBs',red,'10 new DBs')]:
    s=par[(par.cohort==k)&(par.carousel_m==4)]
    p=s[s.policy=='V25_UQ_Batched']
    q=s[s.policy=='V25_UQ_2/1/0_Batched'].iloc[0]
    b.plot(100-p.time_saved_vs_full6_pct,p.r2,'o-',c=col,lw=1.6,ms=4.8,mec='white',mew=.6,label=name)
    b.scatter(100-q.time_saved_vs_full6_pct,q.r2,marker='*',s=145,c=col,ec=ink,lw=.55,zorder=5)
    if k=='External_Clean':
        b.annotate(f'{q.wall_time_hours:.1f} h vs {p.wall_time_hours.iloc[-1]:.1f} h\n'+score+f' = {q.r2:.4f}',xy=(100-q.time_saved_vs_full6_pct,q.r2-.025),xytext=(18,.52),arrowprops=dict(arrowstyle='->',color=ink,lw=.8),fontsize=9)
b.plot([],[],'*',c=ink,ms=8,label='2/1/0 allocation')
b.set(xlabel='Wall time (% of six-step protocol)',ylabel='Pooled '+score,ylim=(.1,1.05))
b.legend(loc='lower right')
conf=read('exp3_conformal_sharpness_temporal')
cohorts=['Unseen_Pubs','External_Clean','External_10_New_DBs','LFA467_All','LFA467_Temporal_2023+',next(x for x in conf.cohort if x.startswith('Prospective_Blind'))]
names=['Unseen','External','10 new DBs','LFA-467','LFA 2023+','Blind 2026']
def extract(method,col):
    return conf[conf.method==method].set_index('cohort').loc[cohorts,col].values
rows(c,names)
c.axvspan(3,5,color=ice,alpha=.8)
c.axvspan(20,26,color=yellow,alpha=.75)
c.set_xlim(0,39)
for i,(u,v) in enumerate(zip(extract('OOD_Modulated_Conformal_50','med_rel_hw_pct'),extract('OOD_Modulated_Conformal_90','med_rel_hw_pct'))):
    c.plot([u,v],[i,i],lw=3,c=sky)
    c.scatter([u,v],[i,i],color=[blue,red],s=37,zorder=3)
    c.text(v+1,i,f'{v:.1f}',va='center',color=red)
c.text(.15,.947,'50% interval',transform=c.transAxes,color=blue)
c.text(.63,.947,'90% interval',transform=c.transAxes,color=red)
c.set_xlabel('Median relative half-width (%)')
rows(d,names)
d.axvline(90,color=ink,ls=':',lw=1.1)
d.set_xlim(83,98)
for i,(u,v) in enumerate(zip(extract('Unmodulated_Conformal_90','empirical_cov_pct'),extract('OOD_Modulated_Conformal_90','empirical_cov_pct'))):
    d.plot([u,v],[i+.13,i-.13],color=sky,lw=1.6)
    d.scatter(u,i+.13,marker='s',color=blue,s=24,zorder=3)
    d.scatter(v,i-.13,color=red,s=34,zorder=4)
    d.text(v+.45,i-.12,f'{v:.1f}',color=red,va='center')
d.text(.02,.95,'Unmodulated',color=blue,transform=d.transAxes)
d.text(.55,.95,'OOD-modulated',color=red,transform=d.transAxes)
d.set_xlabel('Empirical coverage (%)')
domain=read('exp5a_domain_of_applicability_4d')
for ax,key,labels,xlabel in [(e,'Tq/T1_ratio',['1–1.4','1.4–1.8','1.8–2.3','2.3–3','≥3'],ratio),(f,'Cold_Slope_|s0|',['0–0.3','0.3–0.7','0.7–1.2','≥1.2'],r'Cold slope $|s_0|$')]:
    sub=domain[domain.axis==key]
    x=np.arange(len(sub))
    ax.bar(x,sub.medape_pct,width=.62,color=sky,edgecolor=blue,lw=.8,label='MedAPE')
    ax.plot(x,sub.severe50_pct,'o-',color=red,lw=1.6,mec='white',ms=6,label='APE >50%')
    for j,value in enumerate(sub.severe50_pct):
        ax.annotate(f'{value:.1f}%',(j,value),xytext=(0,7),textcoords='offset points',ha='center',color='#ab2428',fontsize=8.6)
    ax.set_xticks(x,labels)
    ax.set(xlabel=xlabel,ylabel='Error or failure rate (%)',ylim=(0,30 if ax==e else 13))
    ax.legend(loc='upper left',ncol=2,columnspacing=1)
save(fig,3)
doc=pdf.open()
for n in [2,3]:
    page=pdf.open(out/f'FigS{n}.pdf')
    assert 'V25' not in page[0].get_text().upper()
    doc.insert_pdf(page)
    page[0].get_pixmap(matrix=pdf.Matrix(1,1)).save(out/f'PreviewS{n}.png')
doc.save(out/'Figures_S2-S3.pdf',deflate=True,garbage=4)

