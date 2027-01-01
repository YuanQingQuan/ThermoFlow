from pathlib import Path
import sys
import numpy as np
import pandas as pd
import os
os.environ['POLARS_SKIP_CPU_CHECK'] = '1'

out = Path(__file__).resolve().parents[3] / 'outputs' / 'figures' / '_staging'
root = Path(__file__).resolve().parents[3]
out.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(root / 'code/v25'))
import redraw_v25_figures as base
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D

tables = root / 'outputs/tables'
blue, teal, red, ink = '#305E9F', '#007D78', '#D7452E', '#172F49'
div = LinearSegmentedColormap.from_list('contrast', ['#244e87','#7cb9d3','#faf8f3','#f1a170','#b22e32'])
base.CMAP = div
base.NAVY,base.BLUE,base.SKY = blue,'#5397b9','#a3d3df'
base.RED,base.CORAL,base.ORANGE,base.GOLD = red,teal,'#ed973d','#f8d279'
base.SHCOL = dict(zip(base.SHAPES,[blue,red,'#efa745','#88c7c7','#ffdc87']))
plt.rcParams.update({'axes.labelsize':9.3,'xtick.labelsize':8,'ytick.labelsize':8,
                     'axes.edgecolor':'#536574','axes.linewidth':.7,'lines.linewidth':1.65})

def heading(ax,letter,s):
    ax.set_title(s,loc='left',fontsize=10.9,pad=11,color=ink)
    write = ax.text2D if ax.name=='3d' else ax.text
    write(-.065,1.04,letter,transform=ax.transAxes,fontsize=14,va='bottom',ha='right',color=ink)

base.title = heading
keys = ['oot_strict_clean','external_clean','local_all']
names = ['Unseen','External','LFA-467']

def panel(ax, letter, title):
    ax.clear()
    base.axes(ax)
    base.title(ax, letter, title)

def matrix(ax, data, rows, columns, fmt, norm, cmap=div):
    ax.imshow(data, aspect='auto', cmap=cmap, norm=norm)
    ax.set_xticks(range(len(columns)), columns)
    ax.set_yticks(range(len(rows)), rows)
    for (i,j), value in np.ndenumerate(data):
        color = cmap(norm(value))
        light = np.dot(color[:3], [.299,.587,.114])
        ax.text(j,i,format(value,fmt),ha='center',va='center',fontsize=8.1,
                color=ink if light > .58 else 'white')
    for i in range(len(rows)-1):
        ax.axhline(i+.5,color='white',lw=1.6)
    for j in range(len(columns)-1):
        ax.axvline(j+.5,color='white',lw=1.6)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=5)

def failure(ax):
    panel(ax,'g','Failure at maximum temperature')
    df = pd.read_csv(tables/'failure_thresholds.csv')
    groups = keys[:2]+['ext_new10_clean','local_all']
    data = df[df.cutoff==.5].pivot(index='cohort',columns='method',values='rate_pct')
    values = data.loc[groups,['invT','const','cold_slope','v25_full']].values
    heat = LinearSegmentedColormap.from_list('risk',['#eff7fb','#ffdf9f','#e97b4d','#ac2434'])
    matrix(ax,values,['Unseen','External','10 new','LFA-467'],['1/T','Const.','Slope','V25'],'.1f',plt.Normalize(0,45),heat)
    ax.set_xlabel('Curves with error >50% (%)')

def timing(ax):
    panel(ax,'c','Timing across cohorts')
    d = base.D
    g = d[(d['shape']=='upturn') & d.has_e & d.Tsp.notna()].copy()
    g['cohort'] = g.cohort.replace({'train':'Discovery','val':'Discovery'})
    groups = [(k,z.Tmin/z.Tsp) for k,z in g.groupby('cohort') if len(z)>=8]
    ax.axvline(1,ls='--',c=red,lw=1)
    labels = []
    for i,(k,x) in enumerate(groups):
        bins = np.arange(0, max(2.5,x.max()+.1),.05)
        hist,edges = np.histogram(x,bins)
        density = np.convolve(hist,[.2,.6,.2],'same')
        ax.fill_between(edges[:-1]+.025,i,i+.68*density/density.max(),color=blue,alpha=.76)
        lo,mid,hi = x.quantile([.25,.5,.75])
        ax.plot([lo,hi],[i,i],lw=2,c=ink)
        ax.scatter(mid,i,color=red,s=19,zorder=4)
        ax.text(.99,i+.13,f'{100*(x<=1).mean():.1f}%',transform=ax.get_yaxis_transform(),ha='right')
        labels.append(base.COHLABEL.get(k,k)+f' ({len(x)})')
    ax.set_yticks(range(len(groups)),labels,fontsize=7)
    ax.set_xlim(0, max(x.max() for k,x in groups)+.58)
    ax.set_xlabel('Tmin / TS     •     share at or below 1')
    ax.set_ylim(-.25,len(groups)-.1)

def paired(ax):
    panel(ax,'h','Matched two-probe comparison')
    d = pd.read_csv(tables/'paired_strict.csv').iloc[1:]
    ax.axvspan(0,.035,color='#fdf2ec')
    ax.axvline(0,color=ink,lw=.9)
    for i,row in enumerate(d.itertuples()):
        c = red if row.difference>0 else blue
        ax.plot([row.lo,row.hi],[i,i],c=c,lw=1.6)
        ax.scatter(row.difference,i,c=c,s=30,zorder=4)
        ax.text(row.difference,i-.18,f'{row.difference:+.4f}',ha='center',color=c)
    ax.set_yticks(range(5),['Validation','Unseen','External','Non-Umk.','LFA-467'])
    ax.set(xlim=(-.035,.035),ylim=(4.4,-.66),xlabel='V25 − PCHIP  (ΔR², curve bootstrap)')
    ax.set_xticks([-.03,-.015,0,.015,.03])

def noise(ax):
    panel(ax,'c','One-probe accuracy under noise')
    scores = base.J25['fig4c_noise_robustness']
    values = np.array([[scores[s][k]['k1_'+model] for model in ['flat','pchip','v25']]
                       for k in keys for s in ['3pct','5pct']])
    heat = LinearSegmentedColormap.from_list('score',['#f3f7fb','#97d6d3','#006964'])
    matrix(ax,values,[f'{n}  {s}%' for n in names for s in [3,5]],['Flat','PCHIP','V25'],'.4f',
           plt.Normalize(values.min(),values.max()),heat)
    for i,row in enumerate(values):
        ax.add_patch(plt.Rectangle((row.argmax()-.47,i-.45),.94,.9,fill=False,color=ink,lw=1.3))
    ax.set_xlabel('R²Δ   (outlined row maximum)')

def selective(ax):
    panel(ax,'h','Selective prediction vs full data')
    sel = base.J25['fig4_uq_s16']['selective']
    retained = [50,60,70,80,90,100]
    for i,(k,n) in enumerate(zip(keys,names)):
        vals = np.array([sel[k][str(r)] for r in retained])
        a = ax.inset_axes([0,.68-i*.34,1,.29])
        a.axhline(0,lw=.7,color=ink)
        diff = vals-vals[-1]
        a.bar(retained,diff,width=7,color=np.where(diff>=0,teal,red))
        a.set_ylim(-.105,.09)
        a.set_yticks([-.08,0,.08])
        a.set_xticks(retained)
        a.tick_params(labelbottom=i==2,length=2)
        a.text(.99,.79,f'{n}   full R²Δ {vals[-1]:.3f}',ha='right',transform=a.transAxes,fontsize=7.4)
        a.spines[:].set_visible(False)
    ax.spines[:].set_visible(False)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel('Retained data (%)',labelpad=19)
    ax.set_ylabel('Change in R²Δ',labelpad=27)

def blind(ax):
    panel(ax,'e','Low-risk curves with a rebound')
    b = base.B
    m = b[(b.has_e==1)&(b.ai_upt<.1)&(b.upturn==1)&(b.klat_upturn==1)&(b.rise>.15)].sort_values('rise')
    for i,row in enumerate(m.itertuples()):
        color = red if '157094' in row.doi else blue if '8b01163' in row.doi else '#99afbc'
        ax.plot([15,row.rise*100],[i,i],c=color,lw=2)
        ax.scatter(row.rise*100,i,c=color,s=24,zorder=3)
        ax.text(108,i,f'{row.ai_upt:.3f}',ha='right',va='center',fontsize=7.2)
    ax.set(xlim=(10,110),ylim=(-1,len(m)+2),xlabel='Measured rebound (%)',ylabel='Curves ranked by rebound')
    ax.set_xticks([15,30,45,60,75,90])
    ax.set_yticks([])
    ax.text(108,len(m)+.25,'Risk',ha='right')
    ax.text(14,len(m)+.25,'AgCuSe',color=red)
    ax.text(46,len(m)+.25,'CaMnO₃',color=blue)

def budget(ax):
    panel(ax,'f','One probe per curve on average')
    d = pd.read_csv(tables/'table2_acquisition.csv')
    d = d[d.budget.str.startswith('1.0')]
    ax.axvline(0,c=ink,lw=.9)
    for i,row in enumerate(d.itertuples()):
        v = row.diff_R2
        color = teal if v>0 else red
        ax.barh(i,v,height=.37,color=color)
        ax.text(v+np.sign(v)*.001,i,f'{v:+.4f}',va='center',ha='left' if v>0 else 'right',color=color,fontsize=8)
        ax.text(0,i+.36,f'{row.baseline_R2:.3f}  to  {row.adaptive_R2:.3f}',ha='center',fontsize=7.5,bbox=dict(fc='white',ec='none',pad=.6))
    ax.set_yticks(range(4),['Unseen','External','3rd party','10 new'])
    ax.set(xlim=(-.03,.042),ylim=(3.65,-.52),xlabel='Adaptive − uniform  (ΔR²)')

def tail(ax):
    panel(ax,'e','Tail error at half-probe budget')
    d = pd.read_csv(tables/'table2_acquisition.csv')
    d = d[d.budget.str.startswith('0.5')]
    for i,r in enumerate(d.itertuples()):
        lo,hi = r.pure_uq_P95,r.random_P95
        ax.plot([lo,hi],[i,i],lw=5,c='#d6e6eb',solid_capstyle='round')
        ax.scatter([lo,hi],[i,i],c=[teal,blue],s=48,zorder=4)
        ax.text(lo-1.6,i,f'{lo:.1f}',ha='right',va='center',color=teal)
        ax.text(hi+1.6,i,f'{hi:.1f}',va='center',color=blue)
        ax.text((lo+hi)/2,i-.23,f'−{hi-lo:.1f} pp',ha='center',fontsize=7.5)
    ax.set_yticks(range(4),['Unseen','External','3rd party','10 new'])
    ax.set(xlim=(10,63),ylim=(3.45,-.9),xlabel='95th percentile of absolute percentage error (%)')
    ax.text(.08,.94,'V25 uncertainty',transform=ax.transAxes,color=teal)
    ax.text(.69,.94,'Random',transform=ax.transAxes,color=blue)

def polish(ax):
    if ax.name!='rectilinear' or not ax.get_title(loc='left'):
        return
    ax.set_axisbelow(True)
    if ax.containers or (1<=len(ax.lines)<=10 and not ax.images):
        ax.grid(axis='y',lw=.55,color='#dfe7ec',alpha=.8)
    for line in ax.lines:
        if len(line.get_xdata())>=3 and line.get_linestyle() in ['-','--']:
            line.set_linewidth(max(1.55,line.get_linewidth()))
            if line.get_marker() in ['o','s','D']:
                line.set_markersize(4.4)
                line.set_markeredgecolor('white')
                line.set_markeredgewidth(.55)
    for bar in ax.patches:
        if isinstance(bar,plt.Rectangle) and bar.get_width()<1:
            bar.set_edgecolor('white')
            bar.set_linewidth(.65)
    for label in ax.texts:
        if label.get_fontsize()<7:
            label.set_fontsize(7)

def family(ax):
    panel(ax,'a','Cold slope vs V25 by family')
    data = base.J25['fig5_family_and_sse']['families']
    rows = sorted([(v['v25_R2'],v['cold_slope_R2'],base.short(k),v['n_points'])
                   for k,v in data.items() if v['n_points']>=200 and k!='Carbon_Graphite'])
    for i,(score,slope,name,n) in enumerate(rows):
        ax.plot([slope,score],[i,i],color='#c4d8e3',lw=3)
        ax.scatter([slope,score],[i,i],color=[blue,red],s=24,zorder=3)
        ax.text(1.13,i,f'{score:.2f}',va='center',fontsize=7.4,color=red)
    ax.axvline(0,c=ink,ls=':',lw=.8)
    ax.set_yticks(range(len(rows)),[r[2] for r in rows],fontsize=7.2)
    ax.set(xlim=(-4.15,1.96),ylim=(-.65,len(rows)+.65),xlabel='R²Δ')
    ax.text(-3.9,len(rows)-.2,'Cold slope',color=blue)
    ax.text(1.1,len(rows)-.2,'V25',color=red)

def scaling(ax):
    panel(ax,'i','Training fraction by publication')
    d = pd.read_csv(base.R/'v29_learning_curve/learning_curve.csv')
    d = d.assign(frac=pd.to_numeric(d.frac,errors='coerce')).dropna(subset=['frac']).sort_values('frac')
    ax.spines[:].set_visible(False)
    ax.set_xticks([])
    ax.set_yticks([])
    for i,co in enumerate(['unseen','external','local']):
        child = ax.inset_axes([0,.70-i*.35,1,.30])
        x = np.arange(len(d))
        y0,y1 = d[co+'_k0'].values,d[co+'_k1'].values
        child.fill_between(x,y0,y1,color='#e1eef3')
        child.plot(x,y0,'s--',color=blue,ms=3,lw=1.1)
        child.plot(x,y1,'o-',color=red,ms=4,lw=1.5)
        child.set_xticks(x,[f'{v*100:g}' for v in d.frac])
        child.tick_params(labelbottom=i==2,length=2)
        child.set_ylim((.1,1.12) if i<2 else (-5,1.8))
        child.set_yticks([.25,.5,1] if i<2 else [-4,-2,0])
        child.set_xlim(-.16,len(x)+.35)
        child.text(.995,.48,names[i],ha='right',transform=child.transAxes,fontsize=8)
        child.spines[['right','top']].set_visible(False)
    ax.set_xlabel('Training DOIs (%)',labelpad=17)
    ax.set_ylabel('R²Δ    (blue: 0 probes, red: 1 probe)',labelpad=25)

def portfolio(ax):
    panel(ax,'d','Half-probe allocation strategies')
    data = base.J67['fig6def_active_acquisition']
    groups = keys[:2]+['third_party_16_clean','new_10_dbs_clean']
    for i,k in enumerate(groups):
        d = data[k]['B05']
        for j,key in enumerate(['low_kappa_prior','pure_uq','uq_plus_risk']):
            v = 100*(1-d[key]['RMSE']/d['random_mean']['RMSE'])
            y = i+(j-1)*.24
            c = ['#d99438',blue,teal][j]
            ax.barh(y,v,height=.18,color=c)
            ax.text(v+.9,y,f'{v:.2f}',va='center',color=ink,fontsize=7.1)
    ax.set_yticks(range(4),['Unseen','External','3rd party','10 new'])
    ax.set(xlim=(0,61),ylim=(3.5,-1),xlabel='RMSE reduction vs random (%)')
    for x,t,c in zip([.02,.41,.65],['High-κ prior','UQ','UQ + risk'],['#a86111',blue,teal]):
        ax.text(x,.94,t,color=c,transform=ax.transAxes,fontsize=8)

def finish(fig,num):
    a = fig.axes
    if num==1:
        failure(a[6])
    if num==2:
        a[1].set_title('Thermal minimum vs Seebeck peak',loc='left')
        timing(a[2])
    if num==3:
        zoom = a[6].inset_axes([.39,.42,.57,.33])
        for line in a[6].lines[:6:2]:
            zoom.plot(line.get_xdata()[1:],line.get_ydata()[1:],'o-',ms=3,color=line.get_color())
        zoom.set_xticks([1,2,3,4,5])
        zoom.set_title('V25 detail',fontsize=8,pad=2)
        zoom.tick_params(length=2,labelsize=7)
        base.axes(zoom)
        paired(a[7])
        scaling(a[8])
    if num==4:
        noise(a[2])
        selective(a[7])
    if num==5:
        family(a[0])
        for t in a[8].texts:
            if t.get_position()[1]>65:
                t.set_color('white')
        blind(a[4])
        for ax in a[5:7]:
            ax.texts[-1].remove()
            ax.legend(handles=[Line2D([],[],c=ink,marker='o',ms=3,label='Measured'),
                               Line2D([],[],c=ink,ls='--',label='V25'),
                               plt.Rectangle((0,0),1,1,fc='#d9dfeb',label='90% PI')],
                      loc='upper left',ncols=3,fontsize=6.5,columnspacing=.9,handlelength=1.5)
            ax.set_ylim(top=ax.get_ylim()[1]*1.12)
    if num==6:
        portfolio(a[3])
        tail(a[4])
        budget(a[5])
        for ax in a[1:3]:
            for t in ax.get_legend().get_texts():
                t.set_text(t.get_text().replace('90% CI','90% PI'))
    for ax in a:
        polish(ax)
    from matplotlib.text import Text
    for label in fig.findobj(Text):
        label.set_text(label.get_text().replace(' (V25)','').replace('V25 op.','Model').replace('V25 operator','Operator').replace('V25','Model').replace('Learned Operator','Learned operator'))
    for axis in fig.axes:
        for get_ticks,set_ticks,get_labels in [(axis.get_xticks,axis.set_xticks,axis.get_xticklabels),(axis.get_yticks,axis.set_yticks,axis.get_yticklabels)]:
            labels=[t.get_text() for t in get_labels()]
            if any('V25' in name for name in labels):
                set_ticks(get_ticks(),[name.replace('V25','Model') for name in labels])
    expand.upgrade(fig,num,base)
    fig.canvas.draw()
    for ax in fig.axes:
        for t in ax.texts:
            box=t.get_window_extent()
            if box.x0<0 or box.x1>fig.bbox.width or box.y0<0 or box.y1>fig.bbox.height:
                print('Check',num,t.get_text())
    fig.savefig(out/f'Fig{num}.pdf',dpi=340)
    fig.savefig(out/f'Fig{num}.png',dpi=150)
    plt.close(fig)
    print('Saved',num,flush=True)


import expand_panels as expand
out=expand.out
base.finish=finish
base.NAVY,base.CORAL,base.RED=expand.blue,'#f79015',expand.red
base.CMAP=expand.scale
base.SHCOL=dict(zip(base.SHAPES,[expand.blue,expand.red,expand.coral,expand.sky,expand.gold]))
for n in map(int,sys.argv[1:] or [4,6,2]):
    getattr(base,f'fig{n}')()
