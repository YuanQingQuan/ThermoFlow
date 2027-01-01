"""Post-hoc error concentration and literal metadata recovery; no model fitting.

Formula-like text is only a name-derived candidate, never verified composition.
Fragment matches are review candidates, never automatic physical-sample joins.
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .data import ROOT,DEFAULT_CACHE,DEFAULT_DATA,load_prepared
from .train import json_write

ELEMENTS=('H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr '
    'Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu '
    'Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg '
    'Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og').split()
TOKEN='(?:'+'|'.join(sorted(ELEMENTS,key=lambda v:(-len(v),v)))+r')(?:\d+(?:\.\d+)?)?'
BLOCK=re.compile(r'(?<![A-Za-z])(?:'+TOKEN+r'){2,}(?![a-z])')
ATOM=re.compile(r'([A-Z][a-z]?)(\d+(?:\.\d+)?)?')


def formula_candidates(text):
    result=[]
    for match in BLOCK.finditer(str(text)):
        tokens=ATOM.findall(match.group())
        if len({element for element,_ in tokens})<2 or not any(number for _,number in tokens):continue
        result.append(dict(literal=match.group(),elements=sorted({e for e,_ in tokens}),
            tokens=[dict(element=e,literal_count=n or None) for e,n in tokens]))
    return result


def run(args):
    base=Path(args.base);out=base/'response_failure_audit'
    out.mkdir(exist_ok=False)
    frame,_,_,_=load_prepared(args.prepared)
    records=pd.read_csv(Path(args.data)/'measurements.csv')
    future=pd.read_csv(base/'temporal_v5/future_predictions.csv')
    future=future[~future.is_reference].copy()
    future['squared_log_error']=(future.selected_logalpha-future.target_logalpha)**2
    future['absolute_log_error']=np.sqrt(future.squared_log_error)
    future=future.sort_values('squared_log_error',ascending=False)
    total=float(future.squared_log_error.sum())
    future['cumulative_squared_error_fraction']=future.squared_log_error.cumsum()/total
    future.to_csv(out/'ranked_future_errors.csv',index=False,encoding='utf-8-sig')
    grouped=future.groupby('split_group').agg(queries=('cell','size'),measurements=('mment_id','nunique'),
        squared_log_error=('squared_log_error','sum')).sort_values('squared_log_error',ascending=False)
    grouped['squared_error_fraction']=grouped.squared_log_error/total
    grouped.to_csv(out/'group_error_concentration.csv',encoding='utf-8-sig')
    recovered=[]
    for row in records.itertuples():
        for field in ['sample_name','material']:
            for candidate in formula_candidates(getattr(row,field)):
                recovered.append(dict(mment_id=row.mment_id,field=field,source_text=str(getattr(row,field)),
                    literal=candidate['literal'],elements=';'.join(candidate['elements']),
                    tokens_json=json.dumps(candidate['tokens']),status='literal_name_candidate_not_verified_composition'))
    nominal=pd.DataFrame(recovered)
    nominal.to_csv(out/'nominal_formula_candidates.csv',index=False,encoding='utf-8-sig')
    # Conservative exact-label fragment review: full descriptors retained.
    prepared_ids=set(frame.mment_id);m=records[records.mment_id.isin(prepared_ids)].copy()
    m['calendar_date']=pd.to_datetime(m.date,format='mixed',dayfirst=True,errors='coerce').dt.date.astype(str)
    names=m.sample_name.fillna('').astype(str).str.strip()
    customers=m.customer.fillna('').astype(str).str.strip()
    mask=names.str.len().gt(5)&customers.str.len().gt(0)&~names.str.fullmatch(r'[\d.\-]+')
    matches=[]
    for _,g in m[mask].groupby(['customer','sample_name','calendar_date'],dropna=False):
        if len(g)<2:continue
        for row in g.itertuples():
            cells=frame[frame.mment_id.eq(row.mment_id)]
            matches.append(dict(mment_id=row.mment_id,customer=row.customer,sample_name=row.sample_name,
                calendar_date=row.calendar_date,date=row.date,shape=row.shape,n_layers=row.n_layers,
                thickness_mm=row.thickness_mm,diameter_mm=row.diameter_mm,coating=row.coating,
                prepared_min_T=float(cells.T_C.min()),prepared_max_T=float(cells.T_C.max()),
                prepared_cells=len(cells),status='review_candidate_do_not_auto_merge'))
    pd.DataFrame(matches).to_csv(out/'same_day_exact_label_fragment_candidates.csv',index=False,encoding='utf-8-sig')
    summary=dict(future_queries=len(future),top10_squared_log_error_fraction=float(future.head(10).squared_log_error.sum()/total),
        top_group_squared_log_error_fraction=float(grouped.squared_error_fraction.iloc[0]),
        nominal_formula_candidate_records=int(nominal.mment_id.nunique()) if len(nominal) else 0,
        fragment_candidate_records=len(matches),
        boundary='Post-hoc diagnosis only. No exclusions, relabeling, composition confirmation, sample merges or model selection.')
    json_write(out/'summary.json',summary)
    lines=['# 温度迁移失败：先查数据语义，再继续改模型','',
        f"晚期非参比{len(future)}个查询中，最大10项误差贡献了{summary['top10_squared_log_error_fraction']:.1%}的总平方对数误差。",
        '高误差样品名称集中出现Eu/Ga/Ge等字面片段，但名称并不等于已确认的实际成分。',
        f"全档案发现{summary['nominal_formula_candidate_records']}条带多元素数字串的记录，候选逐字保留在CSV中；没有修改原材料分类。",
        f"另发现{len(matches)}条同客户、同完整样品名、同日的重复记录候选，已导出温区、几何和涂层供核对。",
        '这些记录可能是分段采集，也可能涉及状态变化；当前没有自动合并，也不把同名当作同一物理样品的证明。',
        '', '## 对下一步优化的意义','',
        '- 先检验失败是否集中于可追溯的温度响应类型，避免无目的扩大模型。',
        '- 核查字面化学串能否成为可靠材料元数据；单个Ga代码不能补成完整化学式，Y前缀不能擅自解释为掺钇。',
        '- 核查分段采集语义后才能决定是否构造跨记录支持/查询任务；必须保留历史评价任务作为对照。',
        '- 以上均为事后诊断，不删除难样本，不将这些高温标签回填为模型输入。']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(summary),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prepared',type=Path,default=DEFAULT_CACHE);p.add_argument('--data',type=Path,default=DEFAULT_DATA)
    p.add_argument('--base',type=Path,default=ROOT/'reports/response_learning')
    run(p.parse_args())
