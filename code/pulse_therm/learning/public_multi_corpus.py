"""Clean, deduplicated public multi-regime & multi-property thermophysical corpus builder (v9).

Unifies three verifiable open experimental datasets without DOI or curve leakage:
1. NIMS Starrydata2 (`cache/starrydata2/all_curves.csv.gz`): full-spectrum kappa(T), alpha(T),
   and sample-paired electrical sigma(T) & Seebeck S(T) spanning 0.3 K to > 1800 K.
2. sysTEm dataset (`cache/public_multi/sysTEm_dataset.xlsx`): curated thermoelectric trajectories
   (10-1275 K) including verified kappa_total, kappa_L, kappa_e, sigma, S.
3. teMatDb v1.1.6 (`cache/public_multi/tematdb_v1.1.6_completeTEPset.csv` + metadata):
   self-consistent ZT-filtered transport trajectories.

All trajectories are deduplicated by canonical `(doi_norm, norm_formula)` + curve fingerprint and
featurized with a universal recursive periodic-table stoichiometry parser covering 80+ elements.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import CACHE

DEFAULT_STARRYDATA = CACHE / 'starrydata2'
DEFAULT_PUBLIC_MULTI = CACHE / 'public_multi'

# Physical constants for Lorenz & Arrhenius transport
LORENZ_DEGENERATE = 2.44e-8  # W * Ohm / K^2

# Approximate nominal stoichiometries (at. or mol frac) for named engineering alloys/ceramics/polymers
ENGINEERING_COMPOSITION_MAP: dict[str, tuple[str, str]] = {
    'ALUMINUM_PURE': ('Al', 'Metal_Alloy'),
    'ALUMINUM_ALLOY_5083-T0': ('Al0.95Mg0.045Mn0.005', 'Metal_Alloy'),
    'ALUMINUM_ALLOY_6061-T6': ('Al0.975Mg0.011Si0.006Cu0.003Fe0.003Cr0.002', 'Metal_Alloy'),
    'CARBON_FIBER_NORMAL_TO_FIBER': ('C', 'Carbon_Graphite'),
    'CARBON_FIBER_PARALLEL': ('C', 'Carbon_Graphite'),
    'COPPER-NICKEL_57-43': ('Cu0.55Ni0.45', 'Metal_Alloy'),
    'COPPER-NICKEL_70-30': ('Cu0.68Ni0.32', 'Metal_Alloy'),
    'COPPER-NICKEL_90-10': ('Cu0.89Ni0.11', 'Metal_Alloy'),
    'COPPER_PURE': ('Cu', 'Metal_Alloy'),
    'COPPER_ZINC_90_10': ('Cu0.90Zn0.10', 'Metal_Alloy'),
    'COPPER-C11000': ('Cu', 'Metal_Alloy'),
    'EPOXY': ('C15H16O2', 'Polymer_Composite'),
    'G10_NORMAL_TO_CLOTH': ('SiO2C5H8O2', 'Polymer_Composite'),
    'G10_PARALLEL_TO_FILL': ('SiO2C5H8O2', 'Polymer_Composite'),
    'G10_PARALLEL_TO_WRAP': ('SiO2C5H8O2', 'Polymer_Composite'),
    'GOLD_PURE': ('Au', 'Metal_Alloy'),
    'INVAR-36': ('Fe0.65Ni0.35', 'Metal_Alloy'),
    'INVAR-36-ALLOY': ('Fe0.65Ni0.35', 'Metal_Alloy'),
    'INCONEL-625': ('Ni0.63Cr0.25Mo0.06Fe0.05Nb0.01', 'Metal_Alloy'),
    'KAPTON': ('C22H10N2O5', 'Polymer_Composite'),
    'LEAD_PURE': ('Pb', 'Metal_Alloy'),
    'SAPPHIRE_PURE': ('Al2O3', 'Oxide_Compound'),
    'STAINLESS_STEEL_304L': ('Fe0.70Cr0.19Ni0.10Mn0.01', 'Metal_Alloy'),
    'STAINLESS-304': ('Fe0.70Cr0.19Ni0.10Mn0.01', 'Metal_Alloy'),
    'STAINLESS_STEEL_310L': ('Fe0.53Cr0.26Ni0.20Mn0.01', 'Metal_Alloy'),
    'STEEL-1018-COLD-DRAWN': ('Fe0.99C0.01', 'Metal_Alloy'),
    'STEEL-4130-NORMALIZED': ('Fe0.98Cr0.01Mo0.005C0.005', 'Metal_Alloy'),
    'STEEL-H13': ('Fe0.91Cr0.055Mo0.015V0.01C0.01', 'Metal_Alloy'),
    'TITANIUM_PURE': ('Ti', 'Metal_Alloy'),
    'TITANIUM-6AL-4V': ('Ti0.86Al0.10V0.04', 'Metal_Alloy'),
    'TITANIUM-TI64-DMLS-HEAT-TREATED': ('Ti0.86Al0.10V0.04', 'Metal_Alloy'),
}

# Periodic table atomic properties: mass (g/mol), Pauling EN, covalent radius (A), valence electrons, orbital block
# Tuple: (mass, en, cov_r_A, valence, block_code) where block_code: 0=s, 1=p, 2=d, 3=f
ELEM_PROPS: dict[str, tuple[float, float, float, float, int]] = {
    'H': (1.008, 2.20, 0.31, 1, 0), 'He': (4.003, 0.0, 0.28, 0, 0),
    'Li': (6.941, 0.98, 1.28, 1, 0), 'Be': (9.012, 1.57, 0.96, 2, 0),
    'B': (10.81, 2.04, 0.84, 3, 1), 'C': (12.011, 2.55, 0.76, 4, 1),
    'N': (14.007, 3.04, 0.71, 5, 1), 'O': (15.999, 3.44, 0.66, 6, 1),
    'F': (18.998, 3.98, 0.57, 7, 1), 'Na': (22.990, 0.93, 1.66, 1, 0),
    'Mg': (24.305, 1.31, 1.41, 2, 0), 'Al': (26.982, 1.61, 1.21, 3, 1),
    'Si': (28.085, 1.90, 1.11, 4, 1), 'P': (30.974, 2.19, 1.07, 5, 1),
    'S': (32.06, 2.58, 1.05, 6, 1), 'Cl': (35.45, 3.16, 1.02, 7, 1),
    'K': (39.098, 0.82, 2.03, 1, 0), 'Ca': (40.078, 1.00, 1.76, 2, 0),
    'Sc': (44.956, 1.36, 1.70, 3, 2), 'Ti': (47.867, 1.54, 1.60, 4, 2),
    'V': (50.942, 1.63, 1.53, 5, 2), 'Cr': (51.996, 1.66, 1.39, 6, 2),
    'Mn': (54.938, 1.55, 1.39, 7, 2), 'Fe': (55.845, 1.83, 1.32, 8, 2),
    'Co': (58.933, 1.88, 1.26, 9, 2), 'Ni': (58.693, 1.91, 1.24, 10, 2),
    'Cu': (63.546, 1.90, 1.32, 11, 2), 'Zn': (65.38, 1.65, 1.22, 12, 2),
    'Ga': (69.723, 1.81, 1.22, 3, 1), 'Ge': (72.630, 2.01, 1.20, 4, 1),
    'As': (74.922, 2.18, 1.19, 5, 1), 'Se': (78.971, 2.55, 1.20, 6, 1),
    'Br': (79.904, 2.96, 1.20, 7, 1), 'Rb': (85.468, 0.82, 2.20, 1, 0),
    'Sr': (87.62, 0.95, 1.95, 2, 0), 'Y': (88.906, 1.22, 1.90, 3, 2),
    'Zr': (91.224, 1.33, 1.75, 4, 2), 'Nb': (92.906, 1.60, 1.64, 5, 2),
    'Mo': (95.95, 2.16, 1.54, 6, 2), 'Ru': (101.07, 2.20, 1.46, 8, 2),
    'Rh': (102.91, 2.28, 1.42, 9, 2), 'Pd': (106.42, 2.20, 1.39, 10, 2),
    'Ag': (107.87, 1.93, 1.45, 11, 2), 'Cd': (112.41, 1.69, 1.44, 12, 2),
    'In': (114.82, 1.78, 1.42, 3, 1), 'Sn': (118.71, 1.96, 1.39, 4, 1),
    'Sb': (121.76, 2.05, 1.39, 5, 1), 'Te': (127.60, 2.10, 1.38, 6, 1),
    'I': (126.90, 2.66, 1.39, 7, 1), 'Cs': (132.91, 0.79, 2.44, 1, 0),
    'Ba': (137.33, 0.89, 2.15, 2, 0), 'La': (138.91, 1.10, 2.07, 3, 3),
    'Ce': (140.12, 1.12, 2.04, 4, 3), 'Pr': (140.91, 1.13, 2.03, 3, 3),
    'Nd': (144.24, 1.14, 2.01, 3, 3), 'Sm': (150.36, 1.17, 1.98, 3, 3),
    'Eu': (151.96, 1.20, 1.98, 2, 3), 'Gd': (157.25, 1.20, 1.96, 3, 3),
    'Tb': (158.93, 1.20, 1.94, 3, 3), 'Dy': (162.50, 1.22, 1.92, 3, 3),
    'Ho': (164.93, 1.23, 1.92, 3, 3), 'Er': (167.26, 1.24, 1.89, 3, 3),
    'Tm': (168.93, 1.25, 1.90, 3, 3), 'Yb': (173.05, 1.10, 1.87, 2, 3),
    'Lu': (174.97, 1.27, 1.87, 3, 3), 'Hf': (178.49, 1.30, 1.75, 4, 2),
    'Ta': (180.95, 1.50, 1.70, 5, 2), 'W': (183.84, 2.36, 1.62, 6, 2),
    'Re': (186.21, 1.90, 1.51, 7, 2), 'Os': (190.23, 2.20, 1.44, 8, 2),
    'Ir': (192.22, 2.20, 1.41, 9, 2), 'Pt': (195.08, 2.28, 1.36, 10, 2),
    'Au': (196.97, 2.54, 1.36, 11, 2), 'Hg': (200.59, 2.00, 1.32, 12, 2),
    'Tl': (204.38, 1.62, 1.45, 3, 1), 'Pb': (207.20, 2.33, 1.46, 4, 1),
    'Bi': (208.98, 2.02, 1.48, 5, 1), 'Th': (232.04, 1.30, 2.06, 4, 3),
    'U': (238.03, 1.38, 1.96, 6, 3), 'Np': (237.05, 1.36, 1.90, 5, 3),
    'Pu': (244.06, 1.28, 1.87, 4, 3), 'Am': (243.06, 1.30, 1.80, 3, 3),
    'Cm': (247.07, 1.30, 1.69, 3, 3),
}

_CHALCOGENS = frozenset({'S', 'Se', 'Te'})
_PNICTOGENS = frozenset({'N', 'P', 'As', 'Sb', 'Bi'})
_OXIDE_HALIDES = frozenset({'O', 'F', 'Cl', 'Br', 'I'})
_METALS = frozenset({
    el for el, prop in ELEM_PROPS.items()
    if prop[4] in (0, 2, 3) and el not in {'H', 'He'}
    or el in {'Al', 'Ga', 'In', 'Sn', 'Tl', 'Pb', 'Bi'}
})

EXT_MAT_NAMES = [
    'has_chem', 'm_bar', 'gamma_m', 'en_bar', 'en_std',
    'ga_ratio', 'has_ga', 'is_c_sp2', 'is_ceramic', 'is_metal', 'is_be',
    'en_diff_max', 'cov_r_bar', 'cov_r_std', 'valence_bar', 'p_frac', 'd_frac',
    'chalcogen_frac', 'pnictogen_frac', 'oxide_halide_frac', 'metal_frac',
    'n_elems', 'mix_entropy',
]

_TOKEN_RE = re.compile(r'([A-Z][a-z]?|\(|\)|(?:\d+(?:\.\d*)?|\.\d+))')


_DOI_RE = re.compile(r'10\.\d{4,9}/[^\s,;]+')


def parse_paper_id(s: object) -> tuple[str, str]:
    """Extract normalized paper identifier and explicit type (`doi`, `url`, `ref`, `missing`)."""
    txt = str(s or '').strip()
    if not txt or txt.lower() in {'nan', 'none', 'unknown'}:
        return 'missing:unknown', 'missing'
    m = _DOI_RE.search(txt.lower())
    if m:
        return m.group(0).rstrip('.,;)'), 'doi'
    low = re.sub(r'\s+', '', txt.lower())
    if low.startswith('http://') or low.startswith('https://'):
        return low, 'url'
    return f'ref:{low}', 'ref'


def norm_doi(s: object) -> str:
    pid, _ = parse_paper_id(s)
    return pid


def canonical_formula(text: object) -> str:
    """Reduce stoichiometry strings to a sorted, fraction-normalized canonical key."""
    elems = parse_formula_dict(text)
    if not elems:
        return re.sub(r'[^a-z0-9]+', '', str(text or '').lower()) or 'unknown'
    tot = sum(elems.values())
    if tot <= 0:
        return re.sub(r'[^a-z0-9]+', '', str(text or '').lower()) or 'unknown'
    parts = [f'{el}{elems[el] / tot:.3f}' for el in sorted(elems.keys()) if elems[el] / tot >= 1e-4]
    return '|'.join(parts) if parts else 'unknown'


def curve_fingerprint(channel: str, tk: np.ndarray, y: np.ndarray) -> str:
    """Full-curve rounded `(T_K, y)` SHA-1 digest for cross-corpus exact duplicate removal."""
    tk_s = ','.join(f'{float(v):.1f}' for v in tk)
    y_s = ','.join(f'{float(v):.4g}' for v in y)
    return hashlib.sha1(f'{channel}|{tk_s}|{y_s}'.encode('utf-8')).hexdigest()


def parse_formula_dict(text: object) -> dict[str, float]:
    """Recursively parse stoichiometry strings like `Ag(Sb0.95Sn0.05)Te2`, `(Ge20Te77Se3)85Cu15`, or LFA sample labels."""
    if text is None:
        return {}
    s_raw = str(text).strip()
    if not s_raw or s_raw.lower() in {'nan', 'none', 'unknown', 'undefined', '未知', '参比', '陶瓷'}:
        return {}

    # 1. Strip LFA holder suffixes (` - A1`, ` - B2`, ` - A`, ` - B`), batch codes (`-4-5a-9c`), thickness (`0.05mm`), `_IQC`
    s = re.sub(r'\s+-\s+[AB]\d*\b', ' ', s_raw)
    s = re.sub(r'(?:^|\s)[AB][1-4](?:\s|$)', ' ', s)
    s = re.sub(r'-\d+-\d+[a-z]?-\d+[a-z]?\b', ' ', s, flags=re.IGNORECASE)
    s = re.sub(r'-\d+[a-z]-\d+-\d+[a-z]\b', ' ', s, flags=re.IGNORECASE)
    s = re.sub(r'\b\d+(?:\.\d+)?\s*mm\b', ' ', s, flags=re.IGNORECASE)
    s = re.sub(r'_IQC\b', '', s, flags=re.IGNORECASE)
    s = re.sub(r'\bBe-\d+\b', 'Be', s)
    s = re.sub(r'\bMoSi2-\d+(?:\.\d+)?\b', 'MoSi2', s)

    # 2. Expand clathrate shorthand (`Y-Ga15`, `X-Ga16`, `Y-Eu8.4Ga15Ge31`)
    s = re.sub(r'\b[XY]-(?=Eu|Ba|Sr|Yb)', '', s)
    m_clath = re.search(r'\b([XY])-Ga(\d+(?:\.\d+)?)\b', s)
    if m_clath:
        ga_v = float(m_clath.group(2))
        ge_v = max(46.0 - ga_v, 20.0)
        guest = 'Yb8' if m_clath.group(1) == 'Y' else 'Ba8'
        s = f'{guest}Ga{ga_v:g}Ge{ge_v:g}'

    # 3. Check named Chinese/English engineering and polymer materials
    low = s.lower()
    if any(k in low for k in ['纳米碳铜', 'cu-c']):
        return {'Cu': 0.98, 'C': 0.02}
    if any(k in low for k in ['石墨烯', '石墨', '碳纳米管', 'shimo', 'graphite', 'graphene', 'carbon nanotube', 'cnt', '217-']):
        return {'C': 1.0}
    if 'pyroceram' in low or 'bcr-724' in low or s_raw.strip().lower() == 'py':
        return {'Mg': 2.0, 'Al': 4.0, 'Si': 5.0, 'O': 18.0}
    if 'stainless' in low and '310' in low:
        return {'Fe': 0.53, 'Cr': 0.26, 'Ni': 0.20, 'Mn': 0.01}
    if 'stainless' in low or '304' in low or '316' in low:
        return {'Fe': 0.70, 'Cr': 0.19, 'Ni': 0.10, 'Mn': 0.01}
    if 'inconel' in low or 'in600' in low:
        return {'Ni': 0.72, 'Cr': 0.16, 'Fe': 0.08}
    if 'pedot' in low or 'ethylenedioxythiophene' in low:
        return {'C': 6.0, 'H': 6.0, 'O': 2.0, 'S': 1.0}
    if 'pani' in low or 'polyaniline' in low:
        return {'C': 6.0, 'H': 5.0, 'N': 1.0}
    if '氧化铝' in low:
        return {'Al': 2.0, 'O': 3.0}
    if '二硅化钼' in low:
        return {'Mo': 1.0, 'Si': 2.0}

    # Normalize common rare-earth pseudo-symbols (`Mm`, `DD`, `Ln`) & uppercase typos
    s = re.sub(r'\b(?:Mm|DD|Ln)\b', 'Ce', s)
    s = s.replace('MNSb', 'MnSb').replace('TI0.', 'Tl0.')

    # Purely numeric / anonymous sample codes (`6`, `216-1`, `AAA`, `BBB`, `CCC`, `DDD`, `FFF`, `16a`, `7-3`) -> empty
    s = re.sub(r'\b([A-Za-z])\1+\b', ' ', s)
    s_clean = re.sub(r'[\s\d\.\-\(\)\[\]\{\}_/,;:]+', '', s)
    if not s_clean or s_clean.upper() in {'A', 'B', 'C', 'AA', 'AAA', 'BBB', 'CCC', 'DDD', 'EEE', 'FFF', 'PY'}:
        if s_clean != 'C':
            return {}

    s = re.sub(r'\s+', '', s.replace('[', '(').replace(']', ')').replace('{', '(').replace('}', ')'))
    parts = s.split('+') if '+' in s else [s]
    total_counts: dict[str, float] = {}
    for part in parts:
        tokens = _TOKEN_RE.findall(part)
        if not tokens:
            continue
        stack: list[dict[str, float]] = [{}]
        i = 0
        while i < len(tokens):
            tok = tokens[i]
            if tok == '(':
                stack.append({})
                i += 1
            elif tok == ')':
                if len(stack) > 1:
                    grp = stack.pop()
                    mult = 1.0
                    if i + 1 < len(tokens) and re.fullmatch(r'(?:\d+(?:\.\d*)?|\.\d+)', tokens[i + 1]):
                        mult = float(tokens[i + 1])
                        i += 1
                    for k, v in grp.items():
                        stack[-1][k] = stack[-1].get(k, 0.0) + v * mult
                i += 1
            elif tok in ELEM_PROPS:
                mult = 1.0
                if i + 1 < len(tokens) and re.fullmatch(r'(?:\d+(?:\.\d*)?|\.\d+)', tokens[i + 1]):
                    mult = float(tokens[i + 1])
                    i += 1
                stack[-1][tok] = stack[-1].get(tok, 0.0) + mult
                i += 1
            else:
                # Skip stray annotation token or leading number without wiping valid parsed stoichiometry
                i += 1
        while len(stack) > 1:
            grp = stack.pop()
            for k, v in grp.items():
                stack[-1][k] = stack[-1].get(k, 0.0) + v
        for k, v in stack[0].items():
            if v > 0:
                total_counts[k] = total_counts.get(k, 0.0) + v
    return total_counts


def featurize_formula_v9(formula: object, extra_text: object = '') -> np.ndarray:
    """Compute 23-dim universal intensive stoichiometry descriptor vector (`EXT_MAT_NAMES`)."""
    f_str = '' if formula is None else str(formula)
    x_str = '' if extra_text is None else str(extra_text)
    low = f'{f_str} {x_str}'.lower()

    elems = parse_formula_dict(f_str)
    if not elems and x_str:
        elems = parse_formula_dict(x_str)

    tot = sum(elems.values())
    if tot > 0.0:
        fracs = {k: v / tot for k, v in elems.items()}
        masses = {k: ELEM_PROPS[k][0] for k in fracs}
        ens = {k: ELEM_PROPS[k][1] for k in fracs}
        covs = {k: ELEM_PROPS[k][2] for k in fracs}
        vals = {k: ELEM_PROPS[k][3] for k in fracs}
        blks = {k: ELEM_PROPS[k][4] for k in fracs}

        m_bar = sum(fracs[k] * masses[k] for k in fracs)
        gamma_m = sum(fracs[k] * ((masses[k] - m_bar) / max(m_bar, 1.0)) ** 2 for k in fracs)
        en_bar = sum(fracs[k] * ens[k] for k in fracs)
        en_std = float(np.sqrt(sum(fracs[k] * (ens[k] - en_bar) ** 2 for k in fracs)))
        en_diff_max = float(max(ens.values()) - min(ens.values()))
        cov_r_bar = sum(fracs[k] * covs[k] for k in fracs)
        cov_r_std = float(np.sqrt(sum(fracs[k] * (covs[k] - cov_r_bar) ** 2 for k in fracs)))
        valence_bar = sum(fracs[k] * vals[k] for k in fracs)
        p_frac = sum(fracs[k] for k in fracs if blks[k] == 1)
        d_frac = sum(fracs[k] for k in fracs if blks[k] == 2)
        chal_frac = sum(fracs[k] for k in fracs if k in _CHALCOGENS)
        pnic_frac = sum(fracs[k] for k in fracs if k in _PNICTOGENS)
        ox_frac = sum(fracs[k] for k in fracs if k in _OXIDE_HALIDES)
        met_frac = sum(fracs[k] for k in fracs if k in _METALS)
        n_elems = float(len(fracs))
        mix_entropy = float(-sum(p * np.log(max(p, 1e-12)) for p in fracs.values()))

        ga, ge = elems.get('Ga', 0.0), elems.get('Ge', 0.0)
        if ga > 0.0 and ge > 0.0:
            ga_ratio = ga / (ga + ge)
        elif 10.0 <= ga <= 22.0:
            ga_ratio = ga / 46.0
        else:
            ga_ratio = 0.0
    else:
        (m_bar, gamma_m, en_bar, en_std, ga_ratio, en_diff_max, cov_r_bar, cov_r_std,
         valence_bar, p_frac, d_frac, chal_frac, pnic_frac, ox_frac, met_frac, n_elems, mix_entropy) = (0.0,) * 17

    is_c_sp2 = float(any(k in low for k in ['石墨', 'graphene', 'cnt', '碳纳米', 'graphite']) or (set(elems.keys()) == {'C'}))
    is_ceramic = float(
        any(k in low for k in ['aln', 'sic', 'si3n4', 'bn', 'al2o3', 'zro2', 'ceramic', 'pyroceram', '氧化铝', '陶瓷'])
        or (len(elems) >= 2 and ('O' in elems or 'N' in elems or 'C' in elems) and any(el in elems for el in ('Si', 'Al', 'Zr', 'Mg', 'Ti', 'Be', 'B')))
    )
    is_metal = float(
        any(k in low for k in ['in600', 'inconel', 'stainless', 'copper', '合金', 'mosi'])
        or (len(elems) >= 1 and all(el in _METALS or el == 'Si' for el in elems) and 'Te' not in elems and 'Se' not in elems)
    )
    is_be = float(elems.get('Be', 0.0) > 0 and len(elems) <= 2)
    has_ga = float('Ga' in elems)

    return np.asarray([
        float(tot > 0.0), m_bar, gamma_m, en_bar, en_std,
        ga_ratio, has_ga, is_c_sp2, is_ceramic, is_metal, is_be,
        en_diff_max, cov_r_bar, cov_r_std, valence_bar, p_frac, d_frac,
        chal_frac, pnic_frac, ox_frac, met_frac, n_elems, mix_entropy,
    ], dtype=np.float32)


def assign_chemical_family(formula: object) -> str:
    """Assign a coarse, auditable material chemistry family for multi-family LOFO tests."""
    elems = parse_formula_dict(formula)
    es = set(elems.keys())
    if not es:
        return 'Unknown'
    if 'Ga' in es and 'Ge' in es and bool(es & {'Ba', 'Eu', 'Sr', 'Yb', 'K'}):
        return 'Clathrate_GaGe'
    if 'Ge' in es and 'Te' in es:
        return 'GeTe_Chalcogenide'
    if 'Bi' in es and ('Te' in es or 'Se' in es):
        return 'Bi2Te3_Chalcogenide'
    if 'Pb' in es and ('Te' in es or 'Se' in es or 'S' in es):
        return 'PbTe_Chalcogenide'
    if 'Sn' in es and ('Se' in es or 'Te' in es or 'S' in es):
        return 'SnSe_Chalcogenide'
    if 'Cu' in es and ('Se' in es or 'Te' in es or 'S' in es):
        return 'Cu_Chalcogenide'
    if 'Sb' in es and ('Co' in es or 'Fe' in es or 'Ni' in es):
        return 'Skutterudite'
    if len(es) >= 3 and bool(es & {'Zr', 'Hf', 'Ti', 'Nb', 'V'}) and bool(es & {'Co', 'Ni', 'Fe'}) and bool(es & {'Sb', 'Sn', 'Bi'}):
        return 'HalfHeusler'
    if 'Si' in es and 'Ge' in es:
        return 'SiGe_Alloy'
    if 'Mg' in es and bool(es & {'Sb', 'Bi', 'Si', 'Sn', 'Ge'}):
        return 'Mg_Zintl_Silicide'
    if es == {'C'}:
        return 'Carbon_Graphite'
    if 'H' in es and 'C' in es and ('O' in es or 'N' in es or 'S' in es):
        return 'Polymer_Composite'
    if 'O' in es:
        return 'Oxide_Compound'
    if bool(es & {'N', 'C', 'B'}) and not ('Te' in es or 'Se' in es or 'S' in es):
        return 'Nitride_Carbide_Boride'
    if es <= _METALS:
        return 'Metal_Alloy'
    return 'Other_Compound'


def _clean_curve(tk: np.ndarray, y: np.ndarray, min_pts: int = 4, min_span_k: float = 100.0) -> tuple[np.ndarray, np.ndarray] | None:
    ok = np.isfinite(tk) & np.isfinite(y) & (tk >= 10.0) & (tk <= 2600.0) & (y > 0.0)
    tk, y = tk[ok], y[ok]
    if len(tk) < min_pts:
        return None
    order = np.argsort(tk)
    tk, y = tk[order], y[order]
    dedup = [0]
    for j in range(1, len(tk)):
        if tk[j] - tk[dedup[-1]] >= 4.0:
            dedup.append(j)
    tk, y = tk[dedup], y[dedup]
    if len(tk) < min_pts or (tk[-1] - tk[0]) < min_span_k:
        return None
    return tk.astype('float64'), y.astype('float64')


def _extract_paired_elec(
    tk_grid: np.ndarray,
    elec_tk: np.ndarray | None,
    elec_sig: np.ndarray | None,
    seeb_tk: np.ndarray | None,
    seeb_uvk: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Interpolate paired sigma (S/m) and Seebeck S (uV/K) onto thermal T_K without T extrapolation."""
    n = len(tk_grid)
    sig_out = np.full(n, np.nan, dtype='float64')
    s_out = np.full(n, np.nan, dtype='float64')
    if elec_tk is not None and len(elec_tk) >= 2:
        in_rng = (tk_grid >= elec_tk[0] - 5.0) & (tk_grid <= elec_tk[-1] + 5.0)
        if in_rng.any():
            sig_out[in_rng] = np.interp(tk_grid[in_rng], elec_tk, elec_sig)
    if seeb_tk is not None and len(seeb_tk) >= 2:
        in_rng = (tk_grid >= seeb_tk[0] - 5.0) & (tk_grid <= seeb_tk[-1] + 5.0)
        if in_rng.any():
            s_out[in_rng] = np.interp(tk_grid[in_rng], seeb_tk, seeb_uvk)
    has_elec = np.isfinite(sig_out) & np.isfinite(s_out) & (sig_out > 0.0)
    return sig_out, s_out, has_elec


def _select_best_candidate(
    tk_grid: np.ndarray,
    cands: list[tuple[np.ndarray, np.ndarray, int]] | None,
    target_fig_id: int = -1,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Choose the paired candidate curve maximizing `(tk_grid coverage, figure match, span)`."""
    if not cands:
        return None, None
    best = None
    best_score = (-1, -1, -1.0)
    for c_tk, c_y, fig_id in cands:
        in_rng = (tk_grid >= c_tk[0] - 5.0) & (tk_grid <= c_tk[-1] + 5.0)
        cov = int(in_rng.sum())
        if cov < 2:
            continue
        same_fig = int(target_fig_id >= 0 and fig_id == target_fig_id)
        span = float(min(tk_grid[-1], c_tk[-1]) - max(tk_grid[0], c_tk[0]))
        score = (cov, same_fig, span)
        if score > best_score:
            best_score = score
            best = (c_tk, c_y)
    return best if best is not None else (None, None)


def _split_monotonic_system_segments(g: pd.DataFrame) -> list[pd.DataFrame]:
    """Split a sysTEm `(paper_id, Pretty Formula)` group into verified continuous specimen runs.

    Breaks whenever row index `#` is non-contiguous OR temperature resets/duplicates.
    """
    g = g.sort_values('#').copy()
    row_nums = pd.to_numeric(g['#'], errors='coerce').fillna(-999999).to_numpy(dtype=np.int64)
    temps = pd.to_numeric(g['Temperature (K)'], errors='coerce').to_numpy(dtype=np.float64)
    if len(g) == 0:
        return []
    breaks = np.zeros(len(g), dtype=bool)
    breaks[0] = True
    for i in range(1, len(g)):
        if (row_nums[i] - row_nums[i - 1]) != 1 or not np.isfinite(temps[i]) or not np.isfinite(temps[i - 1]) or (temps[i] <= temps[i - 1] + 1e-6):
            breaks[i] = True
    seg_ids = np.cumsum(breaks)
    return [g.iloc[np.flatnonzero(seg_ids == sid)] for sid in np.unique(seg_ids)]


def build_public_multi_corpus(
    sd_dir: Path = DEFAULT_STARRYDATA,
    pub_multi_dir: Path = DEFAULT_PUBLIC_MULTI,
    max_starry_kappa: int | None = None,
) -> pd.DataFrame:
    """Load, verify specimen pairing, deduplicate by curve fingerprint + canonical formula, and diversify corpus.

    Sources integrated:
    1. `sysTEm_dataset.xlsx`: contiguous monotonic specimen-segmented trajectories with `(kappa, kl, ke, sigma, S)`.
    2. `teMatDb v1.1.6`: self-consistent ZT-filtered transport trajectories.
    3. `Starrydata2 all_curves.csv.gz` (+ `all_samples.csv.gz` composition rescue & `project_names`):
       `kappa(T)`, `alpha(T)`, overlap-selected `(sigma, S)` & `(kl, ke)`.
    4. `SolidProps` (NIST cryogenic 4-300 K CSVs): metals, alloys (`SS304L/310L`, `Invar-36`, `Cu-Ni`, `Al5083/6061`, `Ti`),
       sapphire ceramic, polymers & composites (`Kapton`, `Epoxy`, `G10`, `Carbon Fiber`), emitting both `kappa` and `alpha`.
    5. `Engineering-Materials-Database`: verified multi-T alloy reference tables (`Inconel-625`, `Ti-6Al-4V`, `SS304`, steels).
    """
    records: list[dict] = []
    seen_canon_keys: set[tuple] = set()
    seen_fps: set[str] = set()

    def _try_append(
        *,
        record_uid: str,
        source: str,
        paper_raw: object,
        paper_override: tuple[str, str] | None = None,
        source_sid: int = -1,
        source_sample_id: int = -1,
        source_figure_id: int = -1,
        project_names: str = '',
        comp: str,
        family_override: str | None = None,
        channel: str,
        tk: np.ndarray,
        y: np.ndarray,
        sig: np.ndarray,
        seeb: np.ndarray,
        kl: np.ndarray,
        ke: np.ndarray,
    ) -> None:
        paper_id, id_type = paper_override if paper_override is not None else parse_paper_id(paper_raw)
        c_comp = canonical_formula(comp)
        fp = curve_fingerprint(channel, tk, y)
        ck = (paper_id, c_comp, round(float(tk[0]), 0), round(float(y[0]), 3), channel)
        if fp in seen_fps or ck in seen_canon_keys:
            return
        seen_fps.add(fp)
        seen_canon_keys.add(ck)
        fam = family_override or assign_chemical_family(comp)
        records.append(dict(
            record_uid=record_uid,
            source=source,
            doi=paper_id,
            id_type=id_type,
            source_sid=int(source_sid),
            source_sample_id=int(source_sample_id),
            source_figure_id=int(source_figure_id),
            project_names=str(project_names or ''),
            composition=str(comp),
            canon_formula=c_comp,
            curve_fp=fp,
            family=fam,
            channel=channel,
            tk=tk, y=y, sigma=sig, seebeck=seeb, kl=kl, ke=ke,
        ))

    # 1. sysTEm dataset (monotonic specimen-segmented trajectories; never mixes conflicting samples)
    sys_path = pub_multi_dir / 'sysTEm_dataset.xlsx'
    if sys_path.exists():
        sdf = pd.read_excel(sys_path)
        sdf['#'] = pd.to_numeric(sdf['#'], errors='coerce').fillna(-1).astype(int)
        sdf['pid_pair'] = sdf['Source Paper'].map(parse_paper_id)
        sdf['doi_norm'] = sdf['pid_pair'].map(lambda x: x[0])
        for (doi_n, comp), grp in sdf.groupby(['doi_norm', 'Pretty Formula'], dropna=False):
            id_t = grp['pid_pair'].iloc[0][1]
            for seg in _split_monotonic_system_segments(grp):
                sub = seg.dropna(subset=['Temperature (K)', 'Total Thermal Conductivity (W/mK)'])
                cleaned = _clean_curve(sub['Temperature (K)'].to_numpy(float), sub['Total Thermal Conductivity (W/mK)'].to_numpy(float))
                if cleaned is None:
                    continue
                tk, y = cleaned
                sub_s = sub.sort_values('Temperature (K)').drop_duplicates('Temperature (K)')
                t_raw = sub_s['Temperature (K)'].to_numpy(float)

                def _seg_interp(col: str, mult: float = 1.0) -> np.ndarray:
                    if col not in sub_s.columns:
                        return np.full_like(tk, np.nan)
                    ok = np.isfinite(pd.to_numeric(sub_s[col], errors='coerce').to_numpy(float))
                    if ok.sum() < 2:
                        return np.full_like(tk, np.nan)
                    vals = pd.to_numeric(sub_s[col], errors='coerce').to_numpy(float) * mult
                    out = np.full_like(tk, np.nan)
                    in_r = (tk >= t_raw[ok][0] - 5.0) & (tk <= t_raw[ok][-1] + 5.0)
                    if in_r.any():
                        out[in_r] = np.interp(tk[in_r], t_raw[ok], vals[ok])
                    return out

                sig = _seg_interp('Electrical Conductivity (S/cm)', 100.0)
                sig = np.where(np.isfinite(sig) & (sig > 0), sig, np.nan)
                seeb = _seg_interp('Seebeck Coefficient (µV/K)', 1.0)
                kl = _seg_interp('Lattice Thermal Conductivity (W/mK)', 1.0)
                ke = _seg_interp('Electronic Thermal Conductivity (W/mK)', 1.0)
                r0, r1 = int(sub_s['#'].iloc[0]), int(sub_s['#'].iloc[-1])
                _try_append(
                    record_uid=f'sysTEm:{r0}-{r1}',
                    source='sysTEm',
                    paper_raw=doi_n,
                    paper_override=(doi_n, id_t),
                    source_sample_id=r0,
                    project_names='ThermoelectricMaterials',
                    comp=str(comp),
                    channel='kappa',
                    tk=tk, y=y, sig=sig, seeb=seeb, kl=kl, ke=ke,
                )

    # 2. teMatDb v1.1.6 (Sc-ZT filtered curated dataset)
    tm_csv = pub_multi_dir / 'tematdb_v1.1.6_completeTEPset.csv'
    tm_meta = pub_multi_dir / 'teMatDb_meta.xlsx'
    if tm_csv.exists() and tm_meta.exists():
        tm = pd.read_csv(tm_csv)
        meta = pd.read_excel(tm_meta, sheet_name='list')[['sample_id', 'DOI', 'Composition_detailed', 'Composition_by_element']].copy()
        meta['comp'] = meta['Composition_detailed'].fillna(meta['Composition_by_element']).astype(str)
        m_map = meta.set_index('sample_id')[['DOI', 'comp']].to_dict('index')
        for sid, g in tm.groupby('sample_id'):
            info = m_map.get(sid)
            if not info:
                continue
            comp = info['comp']
            gk = g[g['tepname'].eq('kappa')]
            cleaned = _clean_curve(gk['Temperature'].to_numpy(float), gk['tepvalue'].to_numpy(float))
            if cleaned is None:
                continue
            tk, y = cleaned
            gr = g[g['tepname'].eq('rho')].sort_values('Temperature')
            ga = g[g['tepname'].eq('alpha')].sort_values('Temperature')
            elec_tk = gr['Temperature'].to_numpy(float) if len(gr) >= 2 else None
            elec_sig = (1.0 / np.maximum(gr['tepvalue'].to_numpy(float), 1e-12)) if len(gr) >= 2 else None
            seeb_tk = ga['Temperature'].to_numpy(float) if len(ga) >= 2 else None
            seeb_uvk = (ga['tepvalue'].to_numpy(float) * 1e6) if len(ga) >= 2 else None
            sig, seeb, _ = _extract_paired_elec(tk, elec_tk, elec_sig, seeb_tk, seeb_uvk)
            _try_append(
                record_uid=f'teMatDb:{int(sid)}',
                source='teMatDb',
                paper_raw=info['DOI'],
                source_sample_id=int(sid),
                project_names='ThermoelectricMaterials',
                comp=str(comp),
                channel='kappa',
                tk=tk, y=y, sig=sig, seeb=seeb,
                kl=np.full_like(tk, np.nan), ke=np.full_like(tk, np.nan),
            )

    # 3. Starrydata2 all_curves.csv.gz (+ sample_name formula rescue & non-destructive pairing)
    sd_path = sd_dir / 'all_curves.csv.gz'
    if sd_path.exists():
        sample_name_map: dict[tuple[int, int], str] = {}
        samp_path = sd_dir / 'all_samples.csv.gz'
        if samp_path.exists():
            ss = pd.read_csv(samp_path, usecols=['SID', 'sample_id', 'sample_name'])
            for r in ss.itertuples():
                if pd.notna(r.sample_name):
                    sample_name_map[(int(r.SID), int(r.sample_id))] = str(r.sample_name)

        sd = pd.read_csv(
            sd_path,
            usecols=['SID', 'DOI', 'sample_id', 'figure_id', 'composition', 'prop_x', 'prop_y', 'unit_x', 'unit_y', 'x', 'y', 'project_names'],
        )
        is_t = sd['prop_x'].isin(['Temperature', 'T']) & sd['unit_x'].isin(['K', 'degC', 'C'])
        sd = sd[is_t].copy()

        elec_cands: dict[tuple[int, int], list] = {}
        seeb_cands: dict[tuple[int, int], list] = {}
        kl_cands: dict[tuple[int, int], list] = {}
        ke_cands: dict[tuple[int, int], list] = {}

        for r in sd[sd['prop_y'].isin(['Electrical conductivity', 'Electrical resistivity'])].itertuples():
            try:
                xs = np.asarray(json.loads(r.x), dtype='float64')
                ys = np.asarray(json.loads(r.y), dtype='float64')
                tk = xs if r.unit_x == 'K' else xs + 273.15
                sig = ys if r.prop_y == 'Electrical conductivity' else (1.0 / np.where(ys > 1e-12, ys, np.nan))
                c = _clean_curve(tk, sig, min_pts=3, min_span_k=40.0)
                if c is not None:
                    fig = int(r.figure_id) if pd.notna(r.figure_id) else -1
                    elec_cands.setdefault((int(r.SID), int(r.sample_id)), []).append((c[0], c[1], fig))
            except Exception:
                continue

        for r in sd[sd['prop_y'].eq('Seebeck coefficient')].itertuples():
            try:
                xs = np.asarray(json.loads(r.x), dtype='float64')
                ys = np.asarray(json.loads(r.y), dtype='float64')
                tk = xs if r.unit_x == 'K' else xs + 273.15
                uy = str(getattr(r, 'unit_y', 'V*K^(-1)') or 'V*K^(-1)').strip().lower()
                s_mult = 1.0 if ('uv' in uy or 'μv' in uy) else (1e3 if 'mv' in uy else 1e6)
                ok = np.isfinite(tk) & np.isfinite(ys) & (tk >= 2.0)
                if ok.sum() >= 3:
                    tk_ok = tk[ok]
                    ys_uvk = ys[ok] * s_mult
                    # Physical Seebeck bound for solid-state transport: reject unit-mislabeled |S| > 5000 uV/K
                    if float(np.max(np.abs(ys_uvk))) > 5000.0:
                        continue
                    ord_i = np.argsort(tk_ok)
                    fig = int(r.figure_id) if pd.notna(r.figure_id) else -1
                    seeb_cands.setdefault((int(r.SID), int(r.sample_id)), []).append((tk_ok[ord_i], ys_uvk[ord_i], fig))
            except Exception:
                continue

        for prop_y, store in [('Lattice thermal conductivity', kl_cands), ('Electronic thermal conductivity', ke_cands)]:
            for r in sd[sd['prop_y'].eq(prop_y)].itertuples():
                try:
                    xs = np.asarray(json.loads(r.x), dtype='float64')
                    ys = np.asarray(json.loads(r.y), dtype='float64')
                    tk = xs if r.unit_x == 'K' else xs + 273.15
                    c = _clean_curve(tk, ys, min_pts=3, min_span_k=40.0)
                    if c is not None:
                        fig = int(r.figure_id) if pd.notna(r.figure_id) else -1
                        store.setdefault((int(r.SID), int(r.sample_id)), []).append((c[0], c[1], fig))
                except Exception:
                    continue

        for ch, prop_name, scale in [('alpha', 'Thermal diffusivity', 1e6), ('kappa', 'Thermal conductivity', 1.0)]:
            sub = sd[sd['prop_y'].eq(prop_name)]
            if ch == 'kappa' and max_starry_kappa is not None:
                sub = sub.iloc[:max_starry_kappa]
            for r in sub.itertuples():
                try:
                    xs = np.asarray(json.loads(r.x), dtype='float64')
                    ys_raw = np.asarray(json.loads(r.y), dtype='float64')
                    fin_y = ys_raw[np.isfinite(ys_raw) & (ys_raw > 0)]
                    # Guard against Starrydata2 alpha curves already digitized in mm^2/s (~0.1-10) instead of m^2/s (~1e-7-1e-5)
                    scale_eff = 1.0 if (ch == 'alpha' and len(fin_y) > 0 and float(np.median(fin_y)) > 0.05) else scale
                    ys = ys_raw * scale_eff
                except Exception:
                    continue
                tk_raw = xs if r.unit_x == 'K' else xs + 273.15
                c = _clean_curve(tk_raw, ys)
                if c is None:
                    continue
                tk, y = c
                k_sid = (int(r.SID), int(r.sample_id))
                fig = int(r.figure_id) if pd.notna(r.figure_id) else -1

                comp = str(r.composition)
                if not parse_formula_dict(comp):
                    sname = sample_name_map.get(k_sid, '')
                    if parse_formula_dict(sname):
                        comp = sname

                etk, esig = _select_best_candidate(tk, elec_cands.get(k_sid), fig)
                stk, svals = _select_best_candidate(tk, seeb_cands.get(k_sid), fig)
                sig, seeb, _ = _extract_paired_elec(tk, etk, esig, stk, svals)

                kl_arr = np.full_like(tk, np.nan)
                ke_arr = np.full_like(tk, np.nan)
                if ch == 'kappa':
                    kltk, klvals = _select_best_candidate(tk, kl_cands.get(k_sid), fig)
                    ketk, kevals = _select_best_candidate(tk, ke_cands.get(k_sid), fig)
                    if kltk is not None and ketk is not None:
                        in_kl = (tk >= kltk[0] - 5.0) & (tk <= kltk[-1] + 5.0)
                        in_ke = (tk >= ketk[0] - 5.0) & (tk <= ketk[-1] + 5.0)
                        both = in_kl & in_ke
                        if both.sum() >= 3:
                            kl_arr[both] = np.interp(tk[both], kltk, klvals)
                            ke_arr[both] = np.interp(tk[both], ketk, kevals)

                _try_append(
                    record_uid=f'SD2:{k_sid[0]}:{k_sid[1]}:{fig}:{ch}',
                    source='Starrydata2',
                    paper_raw=r.DOI,
                    source_sid=k_sid[0],
                    source_sample_id=k_sid[1],
                    source_figure_id=fig,
                    project_names=str(r.project_names or ''),
                    comp=comp,
                    channel=ch,
                    tk=tk, y=y, sig=sig, seeb=seeb, kl=kl_arr, ke=ke_arr,
                )

    # 4. SolidProps (NIST cryogenic 10-300 K metals, alloys, stainless steels, ceramics, polymers, composites)
    sp_dir = pub_multi_dir / 'diverse' / 'solidprops_csv'
    if sp_dir.exists():
        sample_grid = np.array([10, 14, 20, 28, 38, 50, 65, 85, 105, 130, 155, 180, 210, 240, 270, 300], dtype='float64')
        for csv_p in sorted(sp_dir.glob('*.csv')):
            stem = csv_p.stem.upper()
            nom_comp, nom_fam = ENGINEERING_COMPOSITION_MAP.get(stem, (stem, 'Other_Compound'))
            df_sp = pd.read_csv(csv_p)
            t_col = df_sp['T/K'].to_numpy(float)
            k_col = pd.to_numeric(df_sp['K/(W/(m.K))'], errors='coerce').to_numpy(float)
            cp_col = pd.to_numeric(df_sp['cp/(J/(kg.K))'], errors='coerce').to_numpy(float)
            rho_col = pd.to_numeric(df_sp['rho/(kg/m3)'], errors='coerce').to_numpy(float)
            res_col = pd.to_numeric(df_sp['resistivity/(ohm.m)'], errors='coerce').to_numpy(float)

            grid = sample_grid[(sample_grid >= np.nanmin(t_col)) & (sample_grid <= np.nanmax(t_col))]
            k_s = np.interp(grid, t_col, k_col)
            cp_s = np.interp(grid, t_col, cp_col)
            rho_s = np.interp(grid, t_col, rho_col)
            res_s = np.interp(grid, t_col, res_col)
            sig_s = np.where(np.isfinite(res_s) & (res_s > 1e-12), 1.0 / np.maximum(res_s, 1e-12), np.nan)
            seeb_s = np.zeros_like(grid) if np.isfinite(sig_s).any() else np.full_like(grid, np.nan)

            pid = (f'ref:solidprops_{csv_p.stem.lower()}', 'ref')
            c_k = _clean_curve(grid, k_s)
            if c_k is not None:
                ok_sig = np.isfinite(sig_s)
                sig_k = np.interp(c_k[0], grid[ok_sig], sig_s[ok_sig]) if ok_sig.sum() >= 2 else np.full_like(c_k[0], np.nan)
                sig_k = np.where((c_k[0] >= grid[ok_sig][0] - 1.0) & (c_k[0] <= grid[ok_sig][-1] + 1.0), sig_k, np.nan) if ok_sig.sum() >= 2 else sig_k
                seeb_k = np.zeros_like(c_k[0]) if np.isfinite(sig_k).any() else np.full_like(c_k[0], np.nan)
                _try_append(
                    record_uid=f'SolidProps:{stem}:kappa',
                    source='SolidProps',
                    paper_raw=pid[0],
                    paper_override=pid,
                    project_names='CryogenicEngineering',
                    comp=nom_comp,
                    family_override=nom_fam,
                    channel='kappa',
                    tk=c_k[0], y=c_k[1], sig=sig_k, seeb=seeb_k,
                    kl=np.full_like(c_k[0], np.nan), ke=np.full_like(c_k[0], np.nan),
                )
            ok_al = (rho_s > 0.0) & (cp_s > 0.0) & (k_s > 0.0)
            if ok_al.sum() >= 4:
                a_s = (k_s[ok_al] / (rho_s[ok_al] * cp_s[ok_al])) * 1e6
                c_a = _clean_curve(grid[ok_al], a_s)
                if c_a is not None:
                    sig_a = np.interp(c_a[0], grid, sig_s) if np.isfinite(sig_s).sum() >= 2 else np.full_like(c_a[0], np.nan)
                    seeb_a = np.zeros_like(c_a[0]) if np.isfinite(sig_a).any() else np.full_like(c_a[0], np.nan)
                    _try_append(
                        record_uid=f'SolidProps:{stem}:alpha',
                        source='SolidProps',
                        paper_raw=pid[0],
                        paper_override=pid,
                        project_names='CryogenicEngineering',
                        comp=nom_comp,
                        family_override=nom_fam,
                        channel='alpha',
                        tk=c_a[0], y=c_a[1], sig=sig_a, seeb=seeb_a,
                        kl=np.full_like(c_a[0], np.nan), ke=np.full_like(c_a[0], np.nan),
                    )

    # 5. Engineering-Materials-Database multi-T engineering metals/alloys
    eng_dir = pub_multi_dir / 'diverse' / 'Engineering-Materials-Database' / 'materials'
    if eng_dir.exists():
        for jp in sorted(eng_dir.rglob('*.json')):
            if jp.name == 'index.json':
                continue
            d = json.loads(jp.read_text(encoding='utf-8'))
            phys = d.get('physical', {})
            k_obj = phys.get('thermal_conductivity', {})
            k_tbl = k_obj.get('table', []) if isinstance(k_obj, dict) else []
            if len(k_tbl) < 4:
                continue
            stem = jp.stem.upper()
            nom_comp, nom_fam = ENGINEERING_COMPOSITION_MAP.get(stem, (stem, 'Metal_Alloy'))
            tk_arr = np.array([float(r['temp']) + 273.15 for r in k_tbl], dtype='float64')
            k_arr = np.array([float(r['k']) for r in k_tbl], dtype='float64')
            c_k = _clean_curve(tk_arr, k_arr)
            if c_k is None:
                continue
            ref_tag = str(k_obj.get('ref') or jp.stem)
            pid = (f'ref:engmat_{ref_tag}', 'ref')
            _try_append(
                record_uid=f'EngMatDB:{jp.stem}:kappa',
                source='EngMatDB',
                paper_raw=pid[0],
                paper_override=pid,
                project_names='EngineeringAlloys',
                comp=nom_comp,
                family_override=nom_fam,
                channel='kappa',
                tk=c_k[0], y=c_k[1],
                sig=np.full_like(c_k[0], np.nan), seeb=np.full_like(c_k[0], np.nan),
                kl=np.full_like(c_k[0], np.nan), ke=np.full_like(c_k[0], np.nan),
            )
            cp_tbl = phys.get('specific_heat', {}).get('table', []) if isinstance(phys.get('specific_heat'), dict) else []
            rho_val = phys.get('density', {}).get('value') if isinstance(phys.get('density'), dict) else None
            if len(cp_tbl) >= 4 and rho_val is not None and float(rho_val) > 0:
                rho_kgm3 = float(rho_val) * 1000.0 if float(rho_val) < 30.0 else float(rho_val)
                cp_t = np.array([float(r['temp']) + 273.15 for r in cp_tbl], dtype='float64')
                cp_v = np.array([float(r['cp']) for r in cp_tbl], dtype='float64')
                ord_cp = np.argsort(cp_t)
                cp_interp = np.interp(c_k[0], cp_t[ord_cp], cp_v[ord_cp])
                alpha_vals = (c_k[1] / (rho_kgm3 * np.maximum(cp_interp, 1e-6))) * 1e6
                _try_append(
                    record_uid=f'EngMatDB:{jp.stem}:alpha',
                    source='EngMatDB',
                    paper_raw=pid[0],
                    paper_override=pid,
                    project_names='EngineeringAlloys',
                    comp=nom_comp,
                    family_override=nom_fam,
                    channel='alpha',
                    tk=c_k[0], y=alpha_vals,
                    sig=np.full_like(c_k[0], np.nan), seeb=np.full_like(c_k[0], np.nan),
                    kl=np.full_like(c_k[0], np.nan), ke=np.full_like(c_k[0], np.nan),
                )

    out = pd.DataFrame(records)
    out['t_min_k'] = out['tk'].map(lambda v: float(v[0]))
    out['t_max_k'] = out['tk'].map(lambda v: float(v[-1]))
    out['n_pts'] = out['tk'].map(len)
    out['has_elec'] = out.apply(lambda r: bool((np.isfinite(r['sigma']) & np.isfinite(r['seebeck']) & (r['sigma'] > 0)).all()), axis=1)
    return out


def corpus_to_tasks(
    corpus_df: pd.DataFrame,
    anchor_mode: str = 'lowest2',
    min_tq_k: float | None = None,
    max_t1_k: float | None = None,
) -> tuple[dict, pd.DataFrame]:
    """Convert multi-T corpus rows into strictly zero-leakage `(support, query)` task dicts.

    `anchor_mode='lowest2'`: anchor on `[T_0, T_1]`, query `[T_2 .. T_{n-1}]`.
    `anchor_mode='upto_500C'`: take highest 2 points <= 773.15 K as support, query strictly `> 773.15 K`!
    """
    sup_t, sup_la, q_t, tgt, mat_rows = [], [], [], [], []
    ch_is_alpha, sup_elec, q_elec = [], [], []
    meta_rows = []

    chem_cache: dict[str, np.ndarray] = {}
    for c_idx, r in enumerate(corpus_df.itertuples()):
        tk = r.tk
        tc = tk - 273.15
        y = r.y
        la = np.log(y)
        sig = np.full(len(tk), np.nan, dtype='float64') if r.sigma is None else np.asarray(r.sigma, dtype='float64')
        seeb = np.full(len(tk), np.nan, dtype='float64') if r.seebeck is None else np.asarray(r.seebeck, dtype='float64')
        has_e_arr = np.isfinite(sig) & np.isfinite(seeb) & (sig > 0.0)

        if anchor_mode == 'lowest2':
            if len(tk) < 4:
                continue
            i0 = 0
            cand_i1 = np.flatnonzero(tk - tk[i0] >= 6.0)
            if len(cand_i1) == 0:
                continue
            i1 = int(cand_i1[0])
            q_indices = [j for j in range(i1 + 1, len(tk)) if tk[j] - tk[i1] >= 1.0]
            if not q_indices:
                continue
        elif anchor_mode == 'upto_500C':
            low_idx = np.flatnonzero(tk <= 773.15)
            hi_idx = np.flatnonzero(tk > 773.15)
            if len(low_idx) < 2 or len(hi_idx) < 1:
                continue
            i0, i1 = int(low_idx[0]), int(low_idx[-1])
            if tk[i1] - tk[i0] < 6.0:
                continue
            q_indices = [int(j) for j in hi_idx if tk[j] - tk[i1] >= 1.0]
            if not q_indices:
                continue
        else:
            raise ValueError(f'Unknown anchor_mode: {anchor_mode}')

        if max_t1_k is not None and tk[i1] > max_t1_k:
            continue

        comp = str(r.composition)
        if comp not in chem_cache:
            chem_cache[comp] = featurize_formula_v9(comp)
        chem_v = chem_cache[comp]

        # Causal cold-support electrical stats at [i0, i1]
        if has_e_arr[i0] and has_e_arr[i1]:
            e_sup_ok = 1.0
            ls0, ls1 = float(np.log(sig[i0])), float(np.log(sig[i1]))
            dlogT = max(float(np.log(tk[i1] / tk[i0])), 1e-3)
            e_slope = float(np.clip((ls1 - ls0) / dlogT, -6.0, 6.0))
            s0, s1 = float(seeb[i0]), float(seeb[i1])
            ds_dt = float(np.clip((abs(s1) - abs(s0)) / max(tk[i1] - tk[i0], 5.0), -2.0, 2.0))
            l0_est = (1.5 + np.exp(-abs(s1) / 116.0)) * 1e-8 if r.channel == 'kappa' else LORENZ_DEGENERATE
            k_wf1 = float(l0_est * sig[i1] * tk[i1]) if r.channel == 'kappa' else 0.0
            wf_frac1 = float(np.clip(k_wf1 / max(y[i1], 1e-3), 0.0, 2.0)) if r.channel == 'kappa' else 0.0
            s_vec = np.asarray([e_sup_ok, ls1, e_slope, abs(s1) / 100.0, ds_dt, wf_frac1], dtype=np.float32)
        else:
            s_vec = np.zeros(6, dtype=np.float32)

        s_t_pair = np.asarray([tc[i0], tc[i1]], dtype=np.float32)
        s_y_pair = np.asarray([la[i0], la[i1]], dtype=np.float32)
        is_al = 1.0 if r.channel == 'alpha' else 0.0

        for j in q_indices:
            if min_tq_k is not None and tk[j] < min_tq_k:
                continue
            sup_t.append(s_t_pair)
            sup_la.append(s_y_pair)
            q_t.append(float(tc[j]))
            tgt.append(float(la[j]))
            mat_rows.append(chem_v)
            ch_is_alpha.append(is_al)
            sup_elec.append(s_vec)

            if has_e_arr[j] and has_e_arr[i1]:
                lq_sig = float(np.log(sig[j]))
                sq = float(seeb[j])
                s1_q = float(seeb[i1])
                l_q = (1.5 + np.exp(-abs(sq) / 116.0)) * 1e-8
                l_1 = (1.5 + np.exp(-abs(s1_q) / 116.0)) * 1e-8
                ke_q = float(l_q * sig[j] * tk[j])
                ke_1 = float(l_1 * sig[i1] * tk[i1])
                dke_frac = float(np.clip((ke_q - ke_1) / max(y[i1], 1e-3), -2.0, 5.0)) if r.channel == 'kappa' else 0.0
                ds_abs_q = float(np.clip((abs(sq) - abs(s1_q)) / 100.0, -3.0, 3.0))
                dlog_sig_q = float(np.clip(lq_sig - float(np.log(sig[i1])), -6.0, 6.0))
                qe_vec = np.asarray([1.0, lq_sig, dlog_sig_q, abs(sq) / 100.0, ds_abs_q, dke_frac], dtype=np.float32)
            else:
                ke_q = np.nan
                qe_vec = np.zeros(6, dtype=np.float32)
            q_elec.append(qe_vec)

            meta_rows.append(dict(
                curve_idx=c_idx,
                record_uid=getattr(r, 'record_uid', f'{r.source}:{c_idx}'),
                source=r.source,
                doi=r.doi,
                id_type=getattr(r, 'id_type', 'doi'),
                family=r.family,
                channel=r.channel,
                composition=comp,
                T0_C=float(tc[i0]),
                T1_C=float(tc[i1]),
                Tq_C=float(tc[j]),
                Tq_K=float(tk[j]),
                y_anchor=float(y[i1]),
                y_true=float(y[j]),
                log_anchor=float(la[i1]),
                log_true=float(la[j]),
                has_sup_elec=bool(s_vec[0] > 0.5),
                has_q_elec=bool(qe_vec[0] > 0.5),
                ke_wf_kim=float(ke_q) if np.isfinite(ke_q) else np.nan,
                kl_true=float(r.kl[j]) if np.isfinite(r.kl[j]) else np.nan,
                ke_true=float(r.ke[j]) if np.isfinite(r.ke[j]) else np.nan,
            ))

    meta_df = pd.DataFrame(meta_rows)
    tasks = dict(
        support_T=np.asarray(sup_t, dtype='float32'),
        support_logalpha=np.asarray(sup_la, dtype='float32'),
        query_T=np.asarray(q_t, dtype='float32'),
        target=np.asarray(tgt, dtype='float32'),
        mat_feats=np.asarray(mat_rows, dtype='float32'),
        is_alpha=np.asarray(ch_is_alpha, dtype='float32'),
        sup_elec=np.asarray(sup_elec, dtype='float32'),
        q_elec=np.asarray(q_elec, dtype='float32'),
        mids=meta_df['curve_idx'].to_numpy() if len(meta_df) else np.array([], dtype=int),
        groups=meta_df['doi'].to_numpy() if len(meta_df) else np.array([], dtype=object),
        families=meta_df['family'].to_numpy() if len(meta_df) else np.array([], dtype=object),
        sources=meta_df['source'].to_numpy() if len(meta_df) else np.array([], dtype=object),
    )
    return tasks, meta_df
