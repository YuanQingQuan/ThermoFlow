"""Causal intensive thermodynamic, transport-basis, and chemistry features.

Design invariants:
- Strictly zero query-label or query-curve leakage: only support pairs (T0, T1, alpha0, alpha1)
  and query temperature Tq enter thermal transport features.
- No extensive/instrument confounding: thickness, holder diameter, customer, date, and split_group
  are excluded from predictive transport descriptors.
- Chemical/material descriptors derive solely from textbook periodic-table constants (atomic mass,
  Klemens mass variance Gamma_M, Pauling electronegativity, III-IV cage stoichiometry) and
  case-sensitive element boundary tokens, never overfitting to sample serial IDs.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from .failure_audit import formula_candidates
from .law_model import law_changes, validate_law_inputs

PERIODIC_MASS = {
    'H': 1.01, 'He': 4.00, 'Li': 6.94, 'Be': 9.01, 'B': 10.81, 'C': 12.01, 'N': 14.01,
    'O': 16.00, 'F': 19.00, 'Na': 22.99, 'Mg': 24.31, 'Al': 26.98, 'Si': 28.09, 'P': 30.97,
    'S': 32.06, 'K': 39.10, 'Ca': 40.08, 'Sc': 44.96, 'Ti': 47.87, 'V': 50.94, 'Cr': 52.00,
    'Mn': 54.94, 'Fe': 55.85, 'Co': 58.93, 'Ni': 58.69, 'Cu': 63.55, 'Zn': 65.38, 'Ga': 69.72,
    'Ge': 72.63, 'As': 74.92, 'Se': 78.97, 'Rb': 85.47, 'Sr': 87.62, 'Y': 88.91, 'Zr': 91.22,
    'Nb': 92.91, 'Mo': 95.95, 'Ru': 101.07, 'Rh': 102.91, 'Pd': 106.42, 'Ag': 107.87,
    'Cd': 112.41, 'In': 114.82, 'Sn': 118.71, 'Sb': 121.76, 'Te': 127.60, 'Cs': 132.91,
    'Ba': 137.33, 'La': 138.91, 'Ce': 140.12, 'Nd': 144.24, 'Sm': 150.36, 'Eu': 151.96,
    'Gd': 157.25, 'Dy': 162.50, 'Er': 167.26, 'Yb': 173.05, 'Lu': 174.97, 'Hf': 178.49,
    'Ta': 180.95, 'W': 183.84, 'Pt': 195.08, 'Au': 196.97, 'Pb': 207.20, 'Bi': 208.98,
}

PERIODIC_EN = {
    'H': 2.20, 'Li': 0.98, 'Be': 1.57, 'B': 2.04, 'C': 2.55, 'N': 3.04, 'O': 3.44, 'F': 3.98,
    'Na': 0.93, 'Mg': 1.31, 'Al': 1.61, 'Si': 1.90, 'P': 2.19, 'S': 2.58, 'K': 0.82, 'Ca': 1.00,
    'Ti': 1.54, 'V': 1.63, 'Cr': 1.66, 'Mn': 1.55, 'Fe': 1.83, 'Co': 1.88, 'Ni': 1.91, 'Cu': 1.90,
    'Zn': 1.65, 'Ga': 1.81, 'Ge': 2.01, 'As': 2.18, 'Se': 2.55, 'Sr': 0.95, 'Y': 1.22, 'Zr': 1.33,
    'Nb': 1.60, 'Mo': 2.16, 'Ag': 1.93, 'In': 1.78, 'Sn': 1.96, 'Sb': 2.05, 'Te': 2.10, 'Ba': 0.89,
    'La': 1.10, 'Ce': 1.12, 'Sm': 1.17, 'Eu': 1.20, 'Gd': 1.20, 'Yb': 1.10, 'W': 2.36, 'Pt': 2.28,
    'Au': 2.54, 'Pb': 2.33, 'Bi': 2.02,
}

# Case-sensitive standalone chemical element tokens (rejects lowercase prose or all-caps GAEP/GLASS)
_STANDALONE_ELEM_RE = re.compile(
    r'(?<![A-Za-z])(Ga|Ge|Eu|Yb|Ba|Sr|Be|Al|Si)(?:(\d+(?:\.\d+)?)|(?=[-\s_/]|$))'
)

MAT_FEATURE_NAMES = [
    'has_chem', 'm_bar', 'gamma_m', 'en_bar', 'en_std',
    'ga_ratio', 'has_ga', 'is_c_sp2', 'is_ceramic', 'is_metal', 'is_be',
]

PHYS_BASIS_NAMES = [
    'umklapp_excess', 'alloy_saturation', 'wf_electronic_rise',
    'bipolar_low_on', 'bipolar_mid_on', 'radiative_t3',
    'power_vs_recip', 'sat_vs_recip', 'lin_vs_recip',
]

# Batch-naming indicator `has_chem` (index 0 of MAT_FEATURE_NAMES) is retained for
# interpretability metadata only and excluded from predictive trees/retrieval to prevent cohort drift.
SUP_FEATURE_NAMES = [
    'T0_K', 'T1_K', 'dT_sup', 'y0', 'y1', 'sup_dy', 'sup_n_eff', 'sup_eucken',
    'sup_slope', 'y1_n_eff',
] + [f'm_{c}' for c in MAT_FEATURE_NAMES[1:]]

TAB_FEATURE_NAMES = SUP_FEATURE_NAMES + [
    'Tq_K', 'dT_q', 'invT_diff', 'log_Tratio',
    'recip_dy', 'power_dy', 'sat_dy', 'lin_dy', 'lin_vs_recip',
    'act_180', 'act_280', 'rad_t3', 'ga_b_low', 'ga_b_mid',
]


def parse_material_chemistry(sample_name: str = '', material: str = '', system: str = '') -> np.ndarray:
    """Extract fixed-length periodic-table & bond-class descriptors from specimen labels."""
    sn = '' if sample_name is None else str(sample_name)
    mat = '' if material is None else str(material)
    sys_s = '' if system is None else str(system)
    combined = f'{mat} {sn} {sys_s}'
    low = combined.lower()

    elems: dict[str, float] = {}
    for cand in formula_candidates(f'{mat} {sn}'):
        for tok in cand['tokens']:
            el = tok['element']
            val = float(tok['literal_count']) if tok['literal_count'] is not None else 1.0
            elems[el] = max(elems.get(el, 0.0), val)

    for el, num in _STANDALONE_ELEM_RE.findall(f'{sn} {mat}'):
        # Avoid interpreting sample numbering prefix 'Al' without ceramic/metal context only if not followed by number?
        # Case-sensitive element boundary already rejects lowercase; standalone Ga/Ge/Be/Eu/Yb/Si/Al are specific.
        if num:
            elems.setdefault(el, float(num))
        elif el in {'Ga', 'Ge', 'Eu', 'Yb', 'Ba', 'Sr'}:
            elems.setdefault(el, 1.0)

    total = sum(elems.values())
    if total > 0.0:
        fracs = {k: v / total for k, v in elems.items()}
        m_bar = sum(fracs[k] * PERIODIC_MASS.get(k, 60.0) for k in fracs)
        gamma_m = sum(fracs[k] * ((PERIODIC_MASS.get(k, 60.0) - m_bar) / max(m_bar, 1.0)) ** 2 for k in fracs)
        en_bar = sum(fracs[k] * PERIODIC_EN.get(k, 1.8) for k in fracs)
        en_std = float(np.sqrt(sum(fracs[k] * (PERIODIC_EN.get(k, 1.8) - en_bar) ** 2 for k in fracs)))
        ga = elems.get('Ga', 0.0)
        ge = elems.get('Ge', 0.0)
        if ga > 0.0 and ge > 0.0:
            ga_ratio = ga / (ga + ge)
        elif 10.0 <= ga <= 22.0:
            # Standard Type-I clathrate 46-atom framework estimate when Ge omitted
            ga_ratio = ga / 46.0
        else:
            ga_ratio = 0.0
    else:
        m_bar, gamma_m, en_bar, en_std, ga_ratio = 0.0, 0.0, 0.0, 0.0, 0.0

    # Carbon sp2 (graphene/graphite/CNT); explicitly exclude GA-only false positives
    is_c_sp2 = float(any(k in low for k in ['石墨', 'graphene', 'cnt', '碳纳米', 'graphite']))
    is_ceramic = float(any(k in low for k in ['aln', 'sic', 'si3n4', 'bn', 'al2o3', 'zro2', 'ceramic', 'pyroceram', '氧化铝', '陶瓷']))
    is_metal = float(any(k in low for k in ['in600', 'inconel', 'stainless', 'copper', '合金', 'mosi']) or bool(re.search(r'(?<![a-z])cu(?![a-z])', low)))
    is_be = float('be' in sys_s.lower() or bool(re.search(r'(?<![A-Za-z])Be(?=[-\d])', f'{sn} {mat}')))
    has_ga = float('Ga' in elems)

    return np.asarray([
        float(total > 0.0), m_bar, gamma_m, en_bar, en_std,
        ga_ratio, has_ga, is_c_sp2, is_ceramic, is_metal, is_be,
    ], dtype=np.float32)


def cell_material_matrix(frame: pd.DataFrame, data_dir: Path | None = None) -> np.ndarray:
    """Build deterministic `(len(frame), len(MAT_FEATURE_NAMES))` chemistry matrix for prepared cells."""
    if data_dir is not None and (Path(data_dir) / 'measurements.csv').exists():
        m = pd.read_csv(Path(data_dir) / 'measurements.csv', usecols=['mment_id', 'material'])
        mat_map = dict(zip(m.mment_id, m.material.fillna('')))
    else:
        mat_map = {}

    unique_mids = frame.mment_id.unique()
    # Map once per measurement (every cell of a measurement shares specimen identity)
    mid_vecs: dict[str, np.ndarray] = {}
    first_rows = frame.drop_duplicates('mment_id').set_index('mment_id')
    for mid in unique_mids:
        row = first_rows.loc[mid]
        mat = mat_map.get(mid, '')
        mid_vecs[mid] = parse_material_chemistry(row.sample_name, mat, row.system)

    return np.vstack([mid_vecs[mid] for mid in frame.mment_id]).astype(np.float32)


def phys_basis_matrix(support_T: np.ndarray, support_logalpha: np.ndarray, query_T: np.ndarray) -> np.ndarray:
    """Closed-form multi-channel solid-state transport deviations from `reciprocal_T`.

    Every basis column vanishes identically at `query_T == support_T[:, -1]`,
    preserving exact anchoring at the highest observed support temperature.
    """
    a_tmp = dict(
        support_T=np.asarray(support_T, dtype='float32'),
        support_logalpha=np.asarray(support_logalpha, dtype='float32'),
        query_T=np.asarray(query_T, dtype='float32'),
    )
    validate_law_inputs(a_tmp)
    lc = law_changes(a_tmp)
    recip_dy = lc[:, 2]

    T1K = a_tmp['support_T'][:, -1].astype('float64') + 273.15
    TqC = a_tmp['query_T'].astype('float64')
    TqK = TqC + 273.15
    tau = np.maximum((TqK - T1K) / np.maximum(T1K, 200.0), 0.0)

    sig1 = 1.0 / (1.0 + np.exp(-np.clip((TqC - 180.0) / 35.0, -30.0, 30.0)))
    sig2 = 1.0 / (1.0 + np.exp(-np.clip((TqC - 285.0) / 35.0, -30.0, 30.0)))
    b_low = np.maximum(0.0, np.exp(-3481.0 / TqK) - np.exp(-3481.0 / T1K)) * sig1 * 300.0
    b_mid = np.maximum(0.0, np.exp(-5222.0 / TqK) - np.exp(-5222.0 / T1K)) * sig2 * 1500.0
    rad = np.maximum(0.0, (TqK / 600.0) ** 3 - (T1K / 600.0) ** 3)

    return np.column_stack([
        -np.log1p(tau),
        tau / (1.0 + tau),
        np.log1p(tau),
        b_low,
        b_mid,
        rad,
        lc[:, 1] - recip_dy,
        lc[:, 4] - recip_dy,
        lc[:, 6] - recip_dy,
    ]).astype(np.float32), recip_dy.astype(np.float32), lc


def build_feature_bundle(a: dict, use_materials: bool = True) -> dict[str, np.ndarray]:
    """Assemble strictly non-leaky support (`X_sup`), tabular (`X_tab`), and physical bases."""
    B_phys, recip_dy, lc = phys_basis_matrix(a['support_T'], a['support_logalpha'], a['query_T'])

    T0 = np.asarray(a['support_T'][:, 0], dtype='float64')
    T1 = np.asarray(a['support_T'][:, -1], dtype='float64')
    Tq = np.asarray(a['query_T'], dtype='float64')
    T0K, T1K, TqK = T0 + 273.15, T1 + 273.15, Tq + 273.15
    y0 = np.asarray(a['support_logalpha'][:, 0], dtype='float64')
    y1 = np.asarray(a['support_logalpha'][:, -1], dtype='float64')
    a0, a1 = np.exp(y0), np.exp(y1)
    dT_s = np.maximum(T1 - T0, 5.0)

    n_eff = np.clip((y1 - y0) / np.maximum(np.log(T1K / T0K), 1e-4), -5.0, 5.0)
    eucken = np.clip((1.0 / np.maximum(a1, 1e-4) - 1.0 / np.maximum(a0, 1e-4)) / dT_s * a1, -0.05, 0.05)
    sup_slope = np.clip((y1 - y0) / dT_s, -0.02, 0.02)

    sup_core = np.column_stack([
        T0K, T1K, dT_s, y0, y1, y1 - y0, n_eff, eucken, sup_slope, y1 * n_eff,
    ]).astype(np.float32)

    n = len(Tq)
    if use_materials and 'mat_feats' in a and a['mat_feats'] is not None:
        mat_full = np.asarray(a['mat_feats'], dtype=np.float32)
        if mat_full.shape != (n, len(MAT_FEATURE_NAMES)):
            raise ValueError(f'Expected mat_feats shape {(n, len(MAT_FEATURE_NAMES))}, got {mat_full.shape}')
    else:
        mat_full = np.zeros((n, len(MAT_FEATURE_NAMES)), dtype=np.float32)

    mat_pred = mat_full[:, 1:]
    has_ga = (mat_full[:, 6] > 0.5).astype(np.float32)
    discrete_classes = (mat_full[:, 6:11] > 0.5)

    X_sup = np.hstack([sup_core, mat_pred]).astype(np.float32)

    query_cols = np.column_stack([
        TqK, Tq - T1, 300.0 / TqK - 300.0 / T1K, np.log(TqK / T1K),
        recip_dy, lc[:, 1], lc[:, 4], lc[:, 6], B_phys[:, 8],
        B_phys[:, 3] / 300.0, B_phys[:, 4] / 1500.0, B_phys[:, 5],
        has_ga * B_phys[:, 3], has_ga * B_phys[:, 4],
    ]).astype(np.float32)

    X_tab = np.hstack([X_sup, query_cols]).astype(np.float32)
    return dict(
        X_sup=X_sup, X_tab=X_tab, B_phys=B_phys, recip_dy=recip_dy,
        y1=y1.astype(np.float32), discrete_classes=discrete_classes,
    )


def equal_group_weights(groups: np.ndarray, mids: np.ndarray) -> np.ndarray:
    """Balance measurements within each group and groups across the archive."""
    dfw = pd.DataFrame({'g': groups, 'm': mids})
    q_per_m = dfw.groupby('m')['g'].transform('size').to_numpy(dtype='float64')
    m_per_g = dfw.groupby('g')['m'].transform('nunique').to_numpy(dtype='float64')
    w = 1.0 / np.maximum(q_per_m * m_per_g, 1.0)
    return (w / np.mean(w)).astype(np.float32)
