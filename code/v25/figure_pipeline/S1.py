from pathlib import Path
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap,TwoSlopeNorm
import pymupdf as pdf

out = Path(__file__).resolve().parents[3] / 'outputs' / 'figures' / '_staging'
root = Path(__file__).resolve().parents[3]
data = json.loads((root/'outputs/v25/v25_full_benchmark.json').read_text(encoding='utf8'))
blue,sky,ice,red,orange,gold,pale,ink = '#4573b4','#acd2e5','#d2edf2','#d7312d','#f2724d','#fee395','#fef9b7','#172f49'
plt.rcParams.update({'font.family':'Palatino Linotype','font.size':9,'axes.labelsize':9.6,
    'xtick.labelsize':8.5,'ytick.labelsize':8.5,'axes.spines.top':False,'axes.spines.right':False,
    'axes.edgecolor':'#536574','axes.linewidth':.7,'legend.frameon':False,'legend.fontsize':8,
    'pdf.fonttype':42,'svg.fonttype':'none','mathtext.fontset':'stix','text.color':ink,'axes.labelcolor':ink})
fig,axes=plt.subplots(2,2,figsize=(11.6,8.15))
fig.subplots_adjust(left=.109,right=.97,bottom=.10,top=.925,wspace=.41,hspace=.47)
titles=['Severe error at the highest temperature','Thermal-only model comparisons','Two-probe performance on held-out curves','Transport basis activity and contribution']
for ax,letter,title in zip(axes.flat,'abcd',titles):
    ax.set_title(title,loc='left',fontsize=11.6,pad=12,color=ink)
    ax.text(-.055,1.045,letter,transform=ax.transAxes,ha='right',va='bottom',fontsize=14)
    ax.tick_params(length=3,width=.7)
    ax.set_axisbelow(True)
a,b,c,d=axes.flat
groups=['oot_strict_clean','external_clean','ext_new10_clean','local_all']
names=['Unseen','External','10 new DBs','LFA-467']
x=np.arange(4)
for j,(key,name,color) in enumerate([('invT','1/T',red),('const','Constant','#fcb777'),('cold_slope','Cold slope',sky),('v25_full','ThermoFlow',blue)]):
    y=[data['zero_shot'][k][key]['fail50'] for k in groups]
    pos=x+(j-1.5)*.208
    a.bar(pos,y,.19,color=color,label=name)
    for idx,(p,v) in enumerate(zip(pos,y)):
        a.text(p,v+.9+(2.4 if j%2 and idx>=2 else 0),f'{v:.1f}',ha='center',fontsize=7.6)
a.set_xticks(x,[f'{name}\n({n:,})' for name,n in zip(names,[2153,1506,242,160])])
a.set(ylabel=r'Curves with error $>50\%$ at $T_{\max}$ (%)',ylim=(0,54))
a.grid(axis='y',color='#e4eaf0',lw=.55)
a.legend(ncol=2,loc='upper right',columnspacing=1)
rows=[]
for k in groups[:3]+['anomaly_holdout',groups[3]]:
    row=data['ablations'][k]
    rows.append([row[m]['baseline_R2'] for m in ['mlp_no_basis','mlp_generic_poly','gbdt_no_basis']]+[row['v25_full_R2']])
cmap=LinearSegmentedColormap.from_list('scores',[red,orange,gold,pale,ice,sky,blue])
norm=TwoSlopeNorm(0,-.72,.85)
b.pcolormesh(np.arange(5)-.5,np.arange(6)-.5,rows,norm=norm,cmap=cmap,edgecolors='white',lw=1.4)
b.invert_yaxis()
b.set_xticks(range(4),['Plain MLP','Poly. MLP','No-basis GBDT','ThermoFlow'])
b.set_yticks(range(5),names[:3]+['Non-Umklapp',names[3]])
b.set_xlabel(r'Zero-probe $R^2_{\Delta}$')
b.spines[:].set_visible(False)
b.tick_params(length=0,pad=5)
for (y,x),v in np.ndenumerate(rows):
    color='white' if np.dot(cmap(norm(v))[:3],[.299,.587,.114])<.58 else ink
    b.text(x,y,f'{v:.4f}',va='center',ha='center',color=color,fontsize=9.2)
for y,k in enumerate([groups[0],'ext_starry_clean','ext_seen6_clean',groups[2],'anomaly_holdout',groups[3]]):
    pair=data['probes'][k]['2p']
    for j,(m,label,col,marker) in enumerate([('pure_pchip','PCHIP',red,'s'),('v25_mix','ThermoFlow',blue,'o')]):
        r=pair[m]
        level=y+(j-.5)*.34
        c.plot([r['ci_lo'],r['ci_hi']],[level,level],c=col,lw=1.5)
        c.scatter(r['R2'],level,s=32,marker=marker,c=col,ec='white',lw=.55,zorder=3,label=label if not y else None)
    diff=pair['v25_mix']['R2']-pair['pure_pchip']['R2']
    c.text(1.086,y,f'{diff:+.4f}',ha='right',va='center',color=blue if diff>0 else red)
c.set_yticks(range(6),['Unseen','Starrydata2','6 seen libraries','10 new DBs','Non-Umklapp','LFA-467'])
c.set(xlim=(.62,1.09),ylim=(5.55,-1.28),xlabel=r'$R^2_{\Delta}$ with 95% curve bootstrap intervals')
c.set_xticks([.65,.7,.75,.8,.85,.9,.95,1])
c.spines['bottom'].set_bounds(.62,1)
c.axvline(.95,ls=':',c=ink,lw=.85)
c.legend(loc='upper left',ncol=2,columnspacing=1)
c.text(1.086,-.82,'Difference',ha='right',fontsize=8.3)
bases=sorted(data['basis_audit']['bases'],key=lambda v:-v['active_pct'])
d.set_yticks(range(10),[v['basis'].replace('_',' ') for v in bases])
d.set(xlim=(0,151),ylim=(9.65,-1.26),xlabel=r'Out-of-sample queries with $|c_k B_k|\geq0.01$ (%)')
d.set_xticks([0,20,40,60,80,100])
d.spines['bottom'].set_bounds(0,100)
for y,row in enumerate(bases):
    v=row['active_pct']
    d.barh(y,v,height=.56,color=blue)
    d.text(v+1.3,y,f'{v:.1f}',va='center',fontsize=8)
    d.barh(y,.81*row['share_pct'],left=114,height=.56,color='#fcb777')
    d.text(150,y,format(row['share_pct'],'.1f'),va='center',ha='right',fontsize=8)
d.text(114,-.8,'Share (%)',color=ink)
d.text(0,-.8,'Active queries (%)',color=blue)
ins=d.inset_axes([.452,.135,.276,.215])
cov=[data['uncertainty'][k]['cov90_pct'] for k in [groups[0],groups[1],groups[3]]]
ins.axhline(90,c=ink,ls=':',lw=.7)
ins.scatter(range(3),cov,c=red,s=20)
for j,v in enumerate(cov):
    ins.text(j,v+.45,f'{v:.1f}',ha='center',fontsize=7.5)
ins.set(ylim=(88.8,93.3),xlim=(-.55,2.55))
ins.set_xticks(range(3),['Unseen','Ext.','LFA'])
ins.set_yticks([90,92])
ins.tick_params(length=2,labelsize=7)
ins.set_title('90% coverage (%)',fontsize=8,pad=2)
for ext in ['pdf','svg','png']:
    fig.savefig(out/f'FigS1.{ext}',dpi=300)
page=pdf.open(out/'FigS1.pdf')[0]
assert 'V25' not in page.get_text() and not page.get_images()
page.get_pixmap(matrix=pdf.Matrix(1.2,1.2)).save(out/'S1_preview.png')

