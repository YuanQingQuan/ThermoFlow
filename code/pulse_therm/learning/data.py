"""Auditable preprocessing and support/query tasks; never uses query curves."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path, PureWindowsPath

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATA = ROOT / 'data/local/raw'
DEFAULT_CACHE = ROOT / 'data/local/prepared'
SCHEMA = 1
AUX_NAMES = ['log_thickness_mm', 'log_response_span_native',
             'log_pulse_span_native', 'log_nominal_pulse_ms', 'log1p_alpha_cv']


def file_sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


REF_SPECIMEN_PAT = re.compile(
    r'pyroceram|proceram|9606|graphite\s*poco|poco|参比|标样|canbi|in600|inconel|stainless\s*steel\s*310|copper-cb|Pure\s*Cu|纯Cu',
    re.I,
)
REF_PURE_CU_THICKNESS = (1.94, 1.961, 1.995, 2.0, 2.5, 2.54, 2.543)


def is_reference_specimen(
    status: str | None,
    sample_name: str | None = None,
    material: str | None = None,
    system: str | None = None,
    thickness_mm: float | None = None,
) -> bool:
    """Canonical calibration-reference detector catching mislabeled Pyroceram/POCO/IN600/310SS/Cu standards."""
    if str(status or '').strip() == '参比样' or str(system or '').strip() == '参比/标样':
        return True
    text = f"{sample_name or ''} {material or ''}"
    if REF_SPECIMEN_PAT.search(text):
        return True
    mat_low = str(material or '').strip().lower()
    sn_low = str(sample_name or '').strip().lower()
    if mat_low == 'copper' and sn_low in {'cu', 'copper', '1', 'canbi', '参比', '标样', 'copper-cb'}:
        if thickness_mm is not None and np.isfinite(thickness_mm):
            if any(abs(float(thickness_mm) - d_ref) < 0.015 for d_ref in REF_PURE_CU_THICKNESS):
                return True
    return False


def normalize_curve(t, v, length=128):
    """Resample after trigger on own native time span, without alpha or t_half."""
    t, v = np.asarray(t, dtype=float), np.asarray(v, dtype=float)
    if len(t) < 8 or t.shape != v.shape or not np.isfinite([t, v]).all():
        raise ValueError('Invalid curve')
    if np.any(np.diff(t) <= 0):
        raise ValueError('Nonmonotonic curve time')
    pre = v[t < 0]
    baseline = np.median(pre) if len(pre) else np.median(v[:max(2, len(v)//20)])
    post = t >= 0
    if post.sum() < 4:
        raise ValueError('Insufficient post-trigger samples')
    tp, vp = t[post], v[post] - baseline
    scale = np.quantile(np.abs(vp), .99)
    if scale < 1e-12 or tp[-1] <= tp[0]:
        raise ValueError('Degenerate curve')
    grid = np.linspace(0., 1., length)
    y = np.interp(grid, (tp-tp[0])/(tp[-1]-tp[0]), vp / scale)
    return np.clip(y, -3., 3.).astype('float32'), float(tp[-1]-tp[0])


def _text(value):
    return re.sub(r'\s+', '', str(value).lower()) if pd.notna(value) else ''


def assign_splits(meta: pd.DataFrame, seed=17):
    """Union acquisition folders and explicit repeat identities before splitting.

    This is a conservative proxy for sample independence, not a verified inventory.
    Numeric/generic names do not join unrelated customers/folders.
    """
    meta = meta.copy().reset_index(drop=True)
    parent = list(range(len(meta)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        parent[find(j)] = find(i)

    seen = {}
    generic = re.compile(r'^(?:[\d.\-]+|样品?\d*|sample\d*|陶瓷|参比|标样|unknown|nan)?$')
    for i, row in meta.iterrows():
        folder = str(PureWindowsPath(row.db).parent).lower()
        keys = [('folder', folder)]
        customer, identity = _text(row.customer), _text(row.identity)
        sample, material = _text(row.sample_name), _text(row.material)
        # Explicit named identities get bound across files even if thickness changes.
        if customer and identity and not generic.fullmatch(identity):
            keys.append(('identity', customer, identity, material))
        if customer and sample and not generic.fullmatch(sample):
            keys.append(('sample', customer, sample, material,
                         round(float(row.thickness_mm), 2)))
        for key in keys:
            if key in seen:
                union(i, seen[key])
            else:
                seen[key] = i
    groups = np.asarray([find(i) for i in range(len(meta))])
    if len(np.unique(groups)) < 5:
        raise ValueError('Too few independent acquisition groups')
    dev, test = next(GroupShuffleSplit(n_splits=1, test_size=.2,
                                      random_state=seed).split(meta, groups=groups))
    tr, va = next(GroupShuffleSplit(n_splits=1, test_size=.25,
                                   random_state=seed+1).split(meta.iloc[dev], groups=groups[dev]))
    labels = np.full(len(meta), 'test', dtype=object)
    labels[dev[tr]], labels[dev[va]] = 'train', 'val'
    meta['split'] = labels
    # Stable, human-auditable identifier independent of row ordering.
    names = {g: hashlib.sha256('|'.join(sorted(meta.loc[groups == g, 'mment_id'])).encode()).hexdigest()[:16]
             for g in np.unique(groups)}
    meta['split_group'] = [names[g] for g in groups]
    return meta


def prepare(data_dir=DEFAULT_DATA, out=DEFAULT_CACHE, seed=17, length=128, strict_qc=True):
    from pulse_therm.audit.cleaning import unified_shot_qc_mask
    data_dir, out = Path(data_dir), Path(out)
    if (out / 'manifest.json').exists():
        raise FileExistsError(f'{out} already prepared; choose another --out to preserve the split')
    q = pd.read_parquet(data_dir/'clean_shots_v2.parquet')
    m = pd.read_csv(data_dir/'measurements.csv')
    material = pd.read_csv(data_dir/'material_map.csv')[['mment_id', 'system', 'status']]
    m = m.merge(material, on='mment_id', validate='one_to_one')
    q = q.merge(m[['mment_id', 'shape']], on='mment_id', validate='many_to_one')
    qc_mask = (
        unified_shot_qc_mask(q, max_rel_err=0.05, min_snr_db=35.0)
        if strict_qc
        else (q.usable.fillna(False) & ~q.ex_pulse_trunc.fillna(True) & ~q.flag_trigger_spike.fillna(True))
    )
    keep = (qc_mask & q['shape'].eq(2) & q.resp_unit.eq('ms')
            & q.n_layers.eq(1) & q.thickness_mm.gt(0)
            & np.isfinite(q.T_C) & np.isfinite(q.alpha_raw) & q.alpha_raw.gt(0))
    q = q[keep].copy()
    initial_n = len(q)
    # Remove every member of exact-blob duplicate sets, including inconsistent labels.
    wanted = set(q.shot_id)
    wave, digest_ids, invalid = {}, {}, []
    for batch in pq.ParquetFile(data_dir/'lfa467_raw_curves.parquet').iter_batches(batch_size=128):
        for row in batch.to_pylist():
            sid = row['shot_id']
            if sid not in wanted:
                continue
            h = hashlib.sha256()
            for key in ['pulse_t_ms', 'pulse_v_mV', 'resp_t_ms', 'resp_v_mV']:
                values = np.asarray(row[key], dtype='<f4')
                h.update(np.asarray([len(values)], dtype='<i8').tobytes())
                h.update(values.tobytes())
            digest_ids.setdefault(h.hexdigest(), []).append(sid)
            try:
                r, rs = normalize_curve(row['resp_t_ms'], row['resp_v_mV'], length)
                p, ps = normalize_curve(row['pulse_t_ms'], row['pulse_v_mV'], length)
                wave[sid] = (np.stack([r, p]), rs, ps)
            except ValueError:
                invalid.append(sid)
    duplicates = {sid for ids in digest_ids.values() if len(ids)>1 for sid in ids}
    q = q[q.shot_id.isin(set(wave)-duplicates)].copy()
    present = set(q.mment_id)
    split = assign_splits(m[m.mment_id.isin(present)], seed)
    lookup = split.set_index('mment_id')
    rows, curves, aux = [], [], []
    for (mid, tid), g in q.groupby(['mment_id', 'tempstep_id'], sort=True):
        ws = np.stack([wave[s][0] for s in g.shot_id])
        median = np.median(ws, axis=0)
        # MAD captures repeat dispersion; singletons have zero MAD, explicitly counted.
        mad = 1.4826*np.median(np.abs(ws-median), axis=0)
        curves.append(np.concatenate([median, mad], axis=0))
        alpha = float(g.alpha_raw.median())
        cv = float(1.4826*np.median(np.abs(g.alpha_raw-alpha))/alpha)
        info = lookup.loc[mid]
        rows.append(dict(cell=len(rows), mment_id=mid, tempstep_id=tid,
                         T_C=float(g.T_C.median()), alpha=alpha, alpha_cv=cv,
                         n_shots=len(g), split=info.split, split_group=info.split_group,
                         system=info.system, material_status=info.status,
                         identity=info.identity, sample_name=info.sample_name, db=info.db,
                         is_reference=is_reference_specimen(
                             info.status, info.sample_name, info.material, info.system, info.thickness_mm
                         ),
                         shot_ids=';'.join(sorted(g.shot_id))))
        aux.append([np.log(float(g.thickness_mm.median())),
                    np.log(np.median([wave[s][1] for s in g.shot_id])),
                    np.log(np.median([wave[s][2] for s in g.shot_id])),
                    np.log(max(float(g.pulse_ms_nominal.median()), 1e-6)), np.log1p(cv)])
    frame = pd.DataFrame(rows)
    out.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out/'cells.csv', index=False, encoding='utf-8-sig')
    split.to_csv(out/'measurement_split.csv', index=False, encoding='utf-8-sig')
    np.savez_compressed(out/'features.npz', curves=np.asarray(curves, dtype='float32'),
                        aux=np.asarray(aux, dtype='float32'))
    files = ['clean_shots_v2.parquet', 'measurements.csv', 'material_map.csv',
             'lfa467_raw_curves.parquet']
    manifest = dict(schema=SCHEMA, seed=seed, curve_length=length, aux_names=AUX_NAMES,
                    source_sha256={f:file_sha(data_dir/f) for f in files},
                    retained_before_blob_check=initial_n, retained_shots=len(q),
                    removed_duplicate_shots=sorted(duplicates), invalid_curves=invalid,
                    cells=len(frame), measurements=int(frame.mment_id.nunique()),
                    split_counts=frame.groupby('split').agg(cells=('cell','size'),
                        measurements=('mment_id','nunique'),groups=('split_group','nunique')).to_dict('index'),
                    label='instrument alpha_raw in mm^2/s; not independent physical truth',
                    unit_policy='existing ms classification only; not independently certified',
                    identity_policy='folder + explicit customer/name unions; residual unknown identity risk')
    manifest['features_sha256'] = file_sha(out/'features.npz')
    manifest['cells_sha256'] = file_sha(out/'cells.csv')
    (out/'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({k:manifest[k] for k in ['retained_shots','cells','measurements','split_counts']}, ensure_ascii=True))
    return frame


def load_prepared(path):
    path = Path(path)
    manifest = json.loads((path/'manifest.json').read_text(encoding='utf-8'))
    if manifest['schema'] != SCHEMA:
        raise ValueError('Unsupported prepared data schema')
    for name, key in [('features.npz','features_sha256'), ('cells.csv','cells_sha256')]:
        if file_sha(path/name) != manifest[key]:
            raise ValueError(f'Prepared file changed: {name}')
    frame = pd.read_csv(path/'cells.csv').fillna({'system':'未知', 'sample_name':'', 'identity':''})
    with np.load(path/'features.npz', allow_pickle=False) as a:
        curves, aux = a['curves'].copy(), a['aux'].copy()
    if not (np.isfinite(curves).all() and np.isfinite(aux).all()):
        raise ValueError('Nonfinite features')
    return frame, curves, aux, manifest


def make_tasks(frame, split, anchors=2, min_delta=5.):
    """Fixed cold-prefix extrapolation. Query observations never enter features."""
    tasks = []
    for mid, g in frame[frame.split.eq(split)].groupby('mment_id', sort=True):
        g = g.sort_values(['T_C', 'cell'])
        # Consolidate near-identical platforms by selecting earliest platform, not labels.
        selected = []
        for row in g.itertuples():
            if not selected or row.T_C-selected[-1].T_C >= min_delta:
                selected.append(row)
        if len(selected) <= anchors:
            continue
        support = [r.cell for r in selected[:anchors]]
        for r in selected[anchors:]:
            tasks.append(dict(mment_id=mid, support=support, query=r.cell))
    return tasks


def task_arrays(frame, curves, aux, tasks):
    """Only support indices select waveform, alpha and metadata input arrays."""
    if not tasks:
        raise ValueError('No eligible tasks in split')
    s = np.asarray([t['support'] for t in tasks], dtype=int)
    q = np.asarray([t['query'] for t in tasks], dtype=int)
    temperatures = frame.T_C.to_numpy(dtype='float32')
    alphas = frame.alpha.to_numpy(dtype='float32')
    return dict(curves=curves[s].copy(), aux=aux[s].copy(),
                support_T=temperatures[s], support_logalpha=np.log(alphas[s]),
                query_T=temperatures[q], target=np.log(alphas[q]), query_idx=q)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, default=DEFAULT_DATA)
    p.add_argument('--out', type=Path, default=DEFAULT_CACHE)
    p.add_argument('--seed', type=int, default=17)
    p.add_argument('--length', type=int, default=128)
    a = p.parse_args()
    prepare(a.data, a.out, a.seed, a.length)
