"""Thermoelectric screening panels from the frozen evaluation results."""
from pathlib import Path
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize, LogNorm
import pymupdf as pdf

out = Path(__file__).resolve().parents[3] / 'outputs' / 'figures' / '_staging'
source = Path(__file__).resolve().parents[3] / 'outputs' / 'nature_energy'
data = json.loads((source/'ne_thermoelectric_results.json').read_text(encoding='utf8'))
unseen, external = data['unseen_publications'], data['external_clean']
blue, sky, ice = '#4573b4','#acd2e5','#d2edf2'
red, coral, gold, pale = '#d7312d','#f2724d','#fee395','#fef9b7'
ink = '#172f49'
cohorts = [(unseen, blue, 'Unseen'), (external, red, 'External')]
methods = ['1_over_T','ConstAnchor','ColdSlope','ThermoFlow_0p','PCHIP_1p','ThermoFlow_1p','PCHIP_2p','ThermoFlow_2p']
labels = ['1/T','Constant','Cold slope','TF 0','PCHIP 1','TF 1','PCHIP 2','TF 2']
main = [methods[i] for i in [0,1,2,3,5,7]]
short = ['1/T','Const.','Slope','TF 0','TF 1','TF 2']
plt.rcParams.update({'font.family':'Palatino Linotype','font.size':9,'axes.labelsize':9.6,
    'xtick.labelsize':8.3,'ytick.labelsize':8.3,'axes.spines.top':False,'axes.spines.right':False,
    'axes.edgecolor':'#536574','axes.linewidth':.7,'legend.frameon':False,'legend.fontsize':8,
    'pdf.fonttype':42,'svg.fonttype':'none','mathtext.fontset':'stix','text.color':ink,'axes.labelcolor':ink})
fig, axes = plt.subplots(3,3,figsize=(12.4,12.8))
fig.subplots_adjust(left=.082,right=.964,top=.947,bottom=.066,wspace=.46,hspace=.535)
titles = [r'Peak $zT$ recovery','Operating temperature','Screening performance',
          'Ioffe efficiency error','Sensitivity to conductivity error','Transfer across material families',
          'Unseen chemical formulas','Peak error under a probe budget','Screening versus furnace time']
for ax,letter,title in zip(axes.flat,'abcdefghi',titles):
    ax.set_title(title,loc='left',fontsize=11.2,pad=11,color=ink)
    ax.text(-.07,1.04,letter,transform=ax.transAxes,fontsize=14,ha='right',va='bottom')
    ax.tick_params(length=3,width=.7)
    ax.set_axisbelow(True)
    ax.grid(axis='y',lw=.55,color='#e4eaf0')
a,b,c,d,e,f,g,h,i = axes.flat

def heatmap(ax,values,rows,cols,norm,fmt,reverse=False):
    colors = [blue,sky,ice,pale,gold,coral,red]
    cmap = LinearSegmentedColormap.from_list('scores',colors[::-1] if reverse else colors)
    ax.grid(False)
    ax.pcolormesh(np.arange(len(cols)+1)-.5,np.arange(len(rows)+1)-.5,values,cmap=cmap,norm=norm)
    ax.set_ylim(len(rows)-.5,-.5)
    ax.spines[:].set_visible(False)
    ax.set_yticks(range(len(rows)),rows)
    ax.set_xticks(range(len(cols)),cols)
    ax.tick_params(length=0,pad=5)
    for j in range(1,len(rows)):
        ax.axhline(j-.5,color='white',lw=1.3)
    for j in range(1,len(cols)):
        ax.axvline(j-.5,color='white',lw=1.3)
    for (y,x),v in np.ndenumerate(values):
        rgb = cmap(norm(v))[:3]
        shade = 'white' if np.dot(rgb,[.299,.587,.114]) < .56 else ink
        ax.text(x,y,format(v,fmt),ha='center',va='center',color=shade,fontsize=8.5)

x = np.arange(6)
for j,(group,color,name) in enumerate(cohorts):
    vals = [group['methods'][k]['zt_max_MAE'] for k in main]
    pos = x + (j-.5)*.37
    a.bar(pos,vals,width=.35,color=color,label=f"{name}  (n = {group['n_curves']:,})")
    for m,(p,v) in enumerate(zip(pos,vals)):
        top = max(cohort['methods'][main[m]]['zt_max_MAE'] for cohort,_,_ in cohorts)
        a.text(p,top+.009+.026*j,f'{v:.3f}',ha='center',fontsize=7.6,color=color)
    r2 = group['methods'][main[3]]['zt_pts_R2']
    a.text(.53,.67-j*.065,f'{name}   {r2:.3f}',transform=a.transAxes,color=color)
a.text(.53,.745,r'Zero-probe $zT(T)$  $R^2$',transform=a.transAxes)
a.set_xticks(x,short)
a.set(ylim=(0,.52),ylabel=r'Mean absolute error in $zT_{\max}$',xlabel='Method and probe count')
a.legend(loc='upper right')

b.grid(False)
b.set_yticks(x,short)
b.set(ylim=(5.55,-1.14),xlim=(0,54),xlabel=r'MAE in $T_{\rm opt}$ (K)')
b.set_xticks([0,10,20,30])
b.spines['bottom'].set_bounds(0,34)
b.axvline(34.5,color=sky,lw=.75)
b.text(44.5,-.74,r'Retained $zT$ (%)',ha='center')
for row,k in enumerate(main):
    points = [group['methods'][k]['Topt_MAE_K'] for group,_,_ in cohorts]
    b.plot(points,[row,row],color=sky,lw=3)
    for j,(group,color,name) in enumerate(cohorts):
        b.scatter(points[j],row,s=37,c=color,zorder=3)
        b.text(points[j],row-.21 if not j else row+.33,f'{points[j]:.1f}',ha='center',color=color,fontsize=7.8)
        retained = group['methods'][k]['Topt_zT_retained_mean_pct']
        b.text(39.5+j*10,row,f'{retained:.2f}',va='center',ha='center',fontsize=8,color=color)
for j,(_,color,name) in enumerate(cohorts):
    b.text(2+15*j,-.74,name,color=color,fontsize=8.3)

screen = []
for k in methods:
    pair = [group['methods'][k] for group,_,_ in cohorts]
    screen.append([100*v['top10_recall'] for v in pair]+[100*v['screening_thresholds']['zt_ge_1.0']['f1'] for v in pair])
heatmap(c,np.array(screen),labels,['Recall\nUnseen','Recall\nExternal','F1\nUnseen','F1\nExternal'],Normalize(45,100),'.1f',True)
c.axvline(1.5,c='white',lw=3)
c.set_xlabel(r'Top-decile recall and F1 at $zT_{\max}\geq1$ (%)')

d.grid(False)
d.grid(axis='x',lw=.6,color='#e4eaf0')
d.set_yticks(range(8),labels)
d.set(xlim=(0,2.04),ylim=(7.6,-1.45),xlabel=r'MAE in estimated $\eta_{\max}$ (percentage points)')
for j,(group,color,name) in enumerate(cohorts):
    vals = [group['methods'][k]['eta_ioffe_MAE_pp'] for k in methods]
    y = np.arange(8)+(j-.5)*.38
    d.barh(y,vals,height=.31,color=color)
    for p,v in zip(y,vals):
        d.text(v+.035,p,f'{v:.3f}',va='center',fontsize=7.5,color=color)
    d.text(.15+j*.87,-.92,name,color=color)
for y in [2.5,3.5,5.5]:
    d.axhline(y,c=sky,alpha=.5,lw=.6)

errors = [5,10,20,30,50]
for j,(group,color,name) in enumerate(cohorts):
    ep = group['eta_error_propagation']
    for key,ls,mark in [('underest','-','o'),('overest','--','s')]:
        vals = [ep[f'kappa_err_{k}pct']['eta_MAE_pp_'+key] for k in errors]
        e.plot(errors,vals,ls,marker=mark,color=color,lw=1.7,ms=5,mec='white',mew=.55,label=name if ls=='-' else None)
e.set_xticks(errors)
e.set(xlabel=r'Imposed $|\Delta\kappa|$ (%)',ylabel=r'Efficiency MAE (percentage points)',ylim=(0,None))
e.legend(loc='upper left')
e.text(.04,.74,'Solid     Underestimate\nDashed  Overestimate',transform=e.transAxes,fontsize=8.2)

families = ['HalfHeusler','Skutterudite','Cu_Chalcogenide','Mg_Zintl_Silicide','Bi2Te3_Chalcogenide','PbTe_Chalcogenide','Oxide_Compound']
family_names = ['Half-Heusler','Skutterudite','Cu chalc.','Mg–Zintl',r'Bi$_2$Te$_3$','PbTe','Oxide']
family_data = [unseen['per_family'][fam] for fam in families]
vals = np.array([[row[k]['zt_max_MAE'] for k in [main[0],*main[3:]]] for row in family_data])
heatmap(f,vals,family_names,['1/T','TF 0','TF 1','TF 2'],LogNorm(vals.min(),vals.max()),'.3f')
f.set_xlabel(r'Peak $zT$ MAE (log color scale)')


g.grid(False)
g.grid(axis='x',lw=.6,color='#e4eaf0')
g.set_yticks(range(5),labels[3:])
g.set(xlim=(72,101),ylim=(4.65,-1.24),xlabel='Top-decile recall (%)')
for row,k in enumerate(methods[3:]):
    vals = [100*group['unseen_formulas'][k]['top10_recall'] for group,_,_ in cohorts]
    g.plot(vals,[row,row],c=sky,lw=3)
    for j,(group,color,name) in enumerate(cohorts):
        g.scatter(vals[j],row,marker='o' if j==0 else 'D',s=44,c=color,lw=.6,edgecolor='white',zorder=3)
        g.text(vals[j],row-.22 if not j else row+.34,f'{vals[j]:.1f}',ha='center',color=color,fontsize=8.3)
        if row==0:
            g.text(72.7+14*j,-.82,f"{name} ({group['n_unseen_formula']})",color=color,fontsize=8)
bp = external['budget_pareto']
policies = [('Random','Random','#6090c1','o','--'),('ThermoFlow_UQ','Uncertainty',blue,'s','-'),('PF_x_UQ_VOI','PF × UQ',red,'D','-')]
for key,name,color,mark,style in policies:
    records = bp[key]
    for ax,xkey,ykey,factor in [(h,'avg_budget','zt_max_MAE',1),(i,'time_saved_vs_6step_pct','top10_recall',100)]:
        ax.plot([r[xkey] for r in records],[factor*r[ykey] for r in records],style,marker=mark,c=color,lw=1.7,ms=5.2,mec='white',mew=.55,label=name)
for ax,xkey,ykey,factor in [(h,'avg_budget','zt_max_MAE',1),(i,'time_saved_vs_6step_pct','top10_recall',100)]:
    star=bp['VOI_210_B1']
    ax.scatter(star[xkey],star[ykey]*factor,c=gold,edgecolor=ink,marker='*',s=109,zorder=5,lw=.7,label='PF × UQ (2/1/0)')
h.set(xlabel='Mean probes per curve',ylabel=r'External $zT_{\max}$ MAE')
h.legend(loc='upper right')
i.set(xlabel='Modeled time saved vs six steps (%)',ylabel='External top-decile recall (%)',ylim=(79,97))
i.legend(loc='lower left',fontsize=7.6)
point=bp['PF_x_UQ_VOI'][1]
i.annotate(f"{point['avg_budget']:.1f} probes per curve\n{point['time_saved_vs_6step_pct']:.1f}% saved, {100*point['top10_recall']:.1f}% recall",xy=(point['time_saved_vs_6step_pct'],100*point['top10_recall']),xytext=(69,95.2),ha='center',fontsize=8,arrowprops=dict(arrowstyle='->',lw=.8,color=ink))
import expand_panels as expand
expand.energy(axes,cohorts,main,methods,labels,bp,policies,short)
out=expand.out
stem='Fig_NE_Thermoelectric_Screening'
for ext in ['pdf','png','svg']:
    fig.savefig(out/f'{stem}.{ext}',dpi=320)
plt.close(fig)
page=pdf.open(out/f'{stem}.pdf')[0]
assert 'V25' not in page.get_text().upper()
page.get_pixmap(matrix=pdf.Matrix(1.12,1.12)).save(out/'NE_preview.png')

