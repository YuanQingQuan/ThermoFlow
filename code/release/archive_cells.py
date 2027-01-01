"""Map archival prototype measurements to named estimates and LaTeX cells."""
from pathlib import Path
import csv
import json
import re
import pandas as pd
root=Path(__file__).resolve().parents[2]
out=root/'outputs/audit'
archive=root/'data/archive'
p0=json.loads((archive/'p0_results.json').read_text(encoding='utf8'))
old=json.loads((archive/'reviewer_strengthening_results.json').read_text(encoding='utf8'))
si=root/'manuscript/sciadv-supplementary.tex'
if not si.exists():
    raise SystemExit("manuscript/ is not included in this package; archive_cells requires the SI sources.")
raw=si.read_text(encoding='utf8')
blocks=re.findall(r'\\begin\{table\}.*?\\end\{table\}',raw,re.S)
assert len(blocks)==31
def lines(n):
    return [x.split(" & ") for x in blocks[n-1].splitlines() if " & " in x]
rows=[]
def record(table,row,col,src,keys,metric,precision):
    obj=p0 if src=='p0_results.json' else old
    for key in keys:
        obj=obj[key]
    val=obj[metric]
    text=lines(table)[row][col]
    printed=f'{val:.{precision}f}'
    tokens=re.findall(r'-?\d+\.\d+|\d+',text.replace(',',''))
    rows.append(dict(table=f'S{table}',row=lines(table)[row][0],column=col+1,source=src,
                     json_key='/'.join([*keys,metric]),value=val,rounded=printed,
                     paper_cell=text,matched=printed in tokens))
proto='p0_results.json'
review='reviewer_strengthening_results.json'
m2='module2_neural_necessity'
rows8=[('oot_frozen_full',),('oot_frozen_zero_comp_infer',),('oot_retrained_strict_2pt','pure_net_2pt'),
       ('oot_retrained_strict_2pt','pure_tree_2pt'),('oot_retrained_strict_2pt','coupled_2pt_only'),
       ('local_frozen_full',),('local_retrained_strict_2pt','pure_net_2pt'),('local_retrained_strict_2pt','pure_tree_2pt')]
for i,key in enumerate(rows8):
    for j,(metric,digits) in enumerate([('n_queries',0),('r2_delta',4),('medape_pct',2)]):
        record(8,len(lines(8))-8+i,j+2,proto,['p0_1_strict_two_point',*key],metric,digits)
for i,model in enumerate(['pure_neural_no_basis','pure_neural_phys_op_net10','pure_slope_anchored_op','pure_trees_no_basis','pure_trees_ensemble_with_basis','full_coupled_operator']):
    for j,domain in enumerate(['oot','local']):
        group=domain+('_no_basis_ablation' if model.endswith('no_basis') else '_frozen_components')
        for offset,(metric,places) in enumerate([('r2_delta',4),('medape_pct',2)]):
            record(9,i+2,1+2*j+offset,proto,['p0_2_component_ablation',group,model],metric,places)
a=old[m2]
for i,model in enumerate(['param_matched_mlp','neural_phys_op','pure_trees_with_basis','full_coupled']):
    for j,cohort in enumerate(['oot_all','oot_extreme_ge900K_or_2p5x','local_lfa467']):
        for metric,places in [('r2_delta',4),('medape_pct' if j==2 else 'p95_ape_pct',2)]:
            record(15,1+i,1+j,review,[m2,cohort,model],metric,places)
for j,(model,obj) in enumerate(a['smoothness'].items()):
    for i,metric in enumerate(['mean_d2_tv','pct_curves_ge3_flips']):
        record(15,6+i,[1,3,4][j],review,[m2,'smoothness',model],metric,[4,1][i])
for i,(family,group) in enumerate(a['lofo_component_dissection'].items()):
    for j,model in enumerate(['neural_phys_op','gbdt_no_basis','gbdt_with_basis','coupled_op']):
        for metric,places in [('r2_delta',4),('p95_ape_pct' if i==0 else 'medape_pct',2)]:
            record(15,8+i,1+j,review,[m2,'lofo_component_dissection',family,model],metric,places)
df=pd.DataFrame(rows)
df.to_csv(out/'archival_cell_links.csv',index=False,encoding='utf-8-sig')
print(df.groupby('table').matched.agg(['sum','size']))
print(df.loc[~df.matched,['table','json_key','rounded','paper_cell']].head(6).to_string(index=False))

assert df.matched.all()
