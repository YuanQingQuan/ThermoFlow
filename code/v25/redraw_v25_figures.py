"""Redraw Main Figs. 1-6 using strictly PhysBasisOp-V25 results & overlap-cleaned cohorts.

Preserves exact publication styling (Palatino Linotype, palette, 3x3 layout, 340 dpi vector PDF)
from figures/NC_20261222_redraw/source/draw_figures.py while updating every model-dependent panel
to PhysBasisOp-V25 without touching the original V21 archive.
Outputs to outputs/figures/Fig1..6.pdf (and .png).
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
from scipy.spatial import cKDTree
from scipy.stats import beta as beta_dist, spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
ORIG = ROOT / "assets/figure_data"
DATA = ORIG
R = ORIG
SCRATCH_V25 = ROOT / "data/probes_v25"
OUT_DIR = ROOT / "outputs/v25"
OUT = ROOT / "outputs/figures"
OUT.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)
sys.path[:0] = [str(ROOT / "code"), str(ROOT / "code/v25"), str(SCRATCH_V25)]

from train_v25_final import BASIS_V25_NAMES, NEW_10_DBS, SEEN_6_LIBS
from run_v25_figs2_to_5 import update_curve_residuals
from v25_canonical_audit import canon_doi
from v25_finalize_and_benchmark import frac_slots

RED, CORAL, ORANGE, GOLD, PALE, SKY, BLUE, NAVY = '#d7312d', '#f2724d', '#fcb777', '#fee395', '#fef9b7', '#acd2e5', '#6090c1', '#4573b4'
COL = [NAVY, BLUE, SKY, GOLD, ORANGE, RED]
INK = '#24262b'
CMAP = LinearSegmentedColormap.from_list('card', [NAVY, SKY, PALE, ORANGE, RED])

plt.rcParams.update({
    'font.family': 'Palatino Linotype', 'font.weight': 'normal', 'axes.titleweight': 'normal',
    'axes.labelweight': 'normal', 'font.size': 8.5, 'axes.titlesize': 10, 'axes.labelsize': 8.6,
    'xtick.labelsize': 7.6, 'ytick.labelsize': 7.6, 'axes.linewidth': 0.75, 'axes.edgecolor': INK,
    'text.color': INK, 'axes.labelcolor': INK, 'legend.fontsize': 7, 'legend.frameon': False,
    'pdf.fonttype': 42, 'ps.fonttype': 42, 'mathtext.fontset': 'custom',
    'mathtext.rm': 'Palatino Linotype', 'mathtext.it': 'Palatino Linotype:italic',
    'mathtext.bf': 'Palatino Linotype', 'savefig.facecolor': 'white',
})

SHAPES = ['monotone_down', 'upturn', 'monotone_up', 'wiggle', 'downturn_peak']
SHCOL = dict(zip(SHAPES, [NAVY, RED, ORANGE, SKY, GOLD]))
SHLABEL = ['Decline', 'Upturn', 'Rise', 'Wiggle', 'Peak']
COHORTS = ['train', 'val', 'oot_strict', 'external_sd2', 'pure_third_party', 'anomaly_holdout', 'fresh']
COHLABEL = {'train': 'Train', 'val': 'Validation', 'oot_strict': 'Unseen DOIs', 'external_sd2': 'External SD2',
            'pure_third_party': 'Third-party', 'anomaly_holdout': 'Non-Umklapp', 'fresh': 'Fresh',
            'unseen': 'Unseen DOIs', 'external': 'External', 'local': 'LFA-467',
            'oot_strict_clean': 'Unseen DOIs', 'external_clean': 'External', 'local_all': 'LFA-467'}
KAP = 'κ (W m⁻¹ K⁻¹)'
R2 = 'R²Δ'

D = pd.read_parquet(DATA / 'corpus_curves.parquet')
B = pd.read_csv(DATA / 'bipolar_gap_curves.csv')
J25 = json.loads((OUT_DIR / "v25_figs2_to_5_results.json").read_text(encoding="utf-8"))
J67 = json.loads((OUT_DIR / "v25_fig6_fig7c_results.json").read_text(encoding="utf-8"))
JMAIN = json.loads((OUT_DIR / "v25_full_benchmark.json").read_text(encoding="utf-8"))


def short(name):
    return str(name).replace('_Chalcogenide', '').replace('_Compound', '').replace('_Alloy', '').replace('_GaGe', '').replace('_Zintl_Silicide', ' Zintl').replace('Nitride_Carbide_Boride', 'N/C/B').replace('Other_', 'Other ').replace('_', ' ')


def clean_shape(v):
    y = np.log(np.asarray(v))
    dy = np.diff(y)
    up = (dy > 0.02).sum()
    dn = (dy < -0.02).sum()
    if not up: return 'monotone_down'
    if not dn: return 'monotone_up'
    j = np.argmin(y); k = np.argmax(y)
    if 0 < j < len(y) - 1 and y[-1] - y[j] > 0.05: return 'upturn'
    if 0 < k < len(y) - 1 and y[k] - y[-1] > 0.05: return 'downturn_peak'
    return 'wiggle'


def v25_pts(key):
    return pd.read_parquet(SCRATCH_V25 / f"v25_points_{key}.parquet")


def title(ax, letter, s):
    ax.set_title(s, loc='left', pad=10, fontsize=10.5)
    write = ax.text2D if ax.name == '3d' else ax.text
    write(-.06, 1.035, letter, transform=ax.transAxes, fontsize=13, va='bottom', ha='right', clip_on=False)


def axes(ax, grid=False):
    ax.spines[['top', 'right']].set_visible(False)
    ax.tick_params(direction='out', length=3, width=.7)
    if grid:
        ax.grid(alpha=.17, color='#6090c1', lw=.6)
        ax.set_axisbelow(True)


def figgrid():
    f, aa = plt.subplots(3, 3, figsize=(12.4, 12.8), gridspec_kw=dict(left=.085, right=.925, bottom=.07, top=.935, hspace=.57, wspace=.47))
    return f, list(aa.flat)


def finish(f, num):
    f.savefig(OUT / f'Fig{num}.png', dpi=240)
    f.savefig(OUT / f'Fig{num}.pdf', dpi=340)
    plt.close(f)
    print(f'V25 Fig{num} saved', flush=True)


def label(ax, x=None, y=None):
    if x: ax.set_xlabel(x)
    if y: ax.set_ylabel(y)


def txt(ax, s, x=.04, y=.94):
    ax.text(x, y, s, transform=ax.transAxes, ha='left', va='top', fontsize=8, bbox=dict(fc='white', ec='none', alpha=.92, pad=2))


def line_collection(ax, df, xlim=None, normalize=False):
    for sh, g in df.groupby('shape'):
        ls = [np.c_[t, k / k[0] if normalize else k] for t, k in zip(g.t, g.k)]
        ax.add_collection(LineCollection(ls, colors=SHCOL[sh], lw=.34, alpha=.12, rasterized=True))
    ax.autoscale(); ax.set_yscale('log')
    if xlim: ax.set_xlim(*xlim)


def cell_grid(ax, values, cmap, norm, labels, fontsize=7):
    rows, cols = values.shape
    im = ax.pcolormesh(np.arange(cols + 1) - .5, np.arange(rows + 1) - .5, values,
                       cmap=cmap, norm=norm, edgecolors='white', linewidth=.7)
    ax.set_ylim(rows - .5, -.5)
    ax.tick_params(length=0, pad=4)
    for (i, j), v in np.ndenumerate(values):
        if not np.isfinite(v):
            ax.add_patch(Rectangle((j - .47, i - .47), .94, .94, facecolor='#f1f4f8', edgecolor='white'))
            ax.text(j, i, '–', ha='center', va='center', fontsize=8)
            continue
        red, green, blue, _ = cmap(norm(v))
        shade = 'white' if .21 * red + .72 * green + .07 * blue < .54 else INK
        ax.text(j, i, labels[i, j], fontsize=fontsize, ha='center', va='center', color=shade)
    return im


def score_r2(y, p, a):
    dy = y - a
    return float(1.0 - np.sum((y - p) ** 2) / max(np.sum((dy - dy.mean()) ** 2), 1e-12))


def ci(k, n):
    return (beta_dist.ppf(.025, k, n - k + 1) if k else 0, beta_dist.ppf(.975, k + 1, n - k) if k < n else 1)


def proportion_bars(ax, y, ratios, counts, colour, name):
    bounds = np.array([ci(round(rate * n), int(n)) for rate, n in zip(ratios, counts)])
    rates = np.asarray(ratios, float)
    delta = 100 * np.maximum(0, np.vstack((rates - bounds[:, 0], bounds[:, 1] - rates)))
    ax.barh(y, 100 * rates, .34, color=colour, label=name, xerr=delta,
            error_kw=dict(ecolor=INK, capsize=1.25, elinewidth=.62, capthick=.62))


def shape_label(s):
    return SHLABEL[SHAPES.index(s)] if s in SHAPES else s


def fig1():
    f = plt.figure(figsize=(14.1, 16.25))
    gs = f.add_gridspec(3, 4, height_ratios=[2.22, 1, 1], left=.07, right=.97, bottom=.065, top=.966, hspace=.34, wspace=.50)
    a = f.add_subplot(gs[0, :]); a.axis('off')
    art = ORIG / 'Fig1a_Architecture.png'
    if art.exists():
        a.imshow(plt.imread(art)); a.set_aspect('auto')
    a.text(-.015, 1.0, 'a', transform=a.transAxes, va='bottom', fontsize=14)
    A = [f.add_subplot(gs[i, j]) for i in [1, 2] for j in range(4)]

    # b: Experimental atlas (unchanged corpus)
    ax = A[0]; title(ax, 'b', 'Experimental atlas'); line_collection(ax, D)
    ax.set_xlim(245, 2620); ax.set_ylim(.07, 3000); label(ax, 'Temperature (K)', KAP)
    txt(ax, f'{len(D):,} curves\n{D.n.sum():,} measured points')
    inset = ax.inset_axes([.61, .065, .36, .29])
    tx = np.concatenate(D.t); ky = np.concatenate(D.k)
    inset.hexbin(tx, np.log10(ky), gridsize=34, cmap=CMAP, mincnt=1, bins='log', rasterized=True)
    inset.set_title('Full log κ range', fontsize=6.4, pad=2)
    inset.set_xticks([300, 2400]); inset.set_yticks([-8, 0]); inset.tick_params(labelsize=5.6, length=2, pad=1)

    # c: Cold-window ambiguity
    ax = A[1]; title(ax, 'c', 'Cold-window ambiguity'); g = D[(D.T1 <= 375) & (D.Tmax > 430)]
    line_collection(ax, g, (250, 850), True); ax.axvspan(250, 375, color=SKY, alpha=.24); ax.axvline(375, c=NAVY, ls='--', lw=.8)
    label(ax, 'Temperature (K)', 'κ / κ₀'); ax.set_ylim(.1, 10); txt(ax, f'{len(g):,} overlapping records')

    # d: Departure from 1/T
    ax = A[2]; title(ax, 'd', 'Departure from 1/T')
    for i, (fam, sh) in enumerate([('Bi2Te3_Chalcogenide', 'upturn'), ('PbTe_Chalcogenide', 'upturn'), ('Skutterudite', 'monotone_down'), ('Metal_Alloy', 'monotone_up'), ('Cu_Chalcogenide', 'downturn_peak')]):
        g = D[(D.family == fam) & (D['shape'] == sh) & (D.Tmax > 650)].sort_values('n', ascending=False)
        if len(g):
            r = g.iloc[0]; lbl = 'Cu chalcogenide' if fam == 'Cu_Chalcogenide' else short(fam)
            ax.plot(r.t, r.k, marker='o', ms=2.2, lw=1.2, c=COL[i], label=lbl)
    t = np.array([300, 1100]); ax.plot(t, 14 * (t / 300) ** -1, '--', c=INK, lw=.9, label='T⁻¹ reference')
    ax.plot(t, [.32, .32], ':', c=INK, lw=.9, label='Constant')
    ax.set(xscale='log', yscale='log', xlabel='Temperature (K)', ylabel=KAP); ax.set_ylim(.24, 150)
    ax.legend(loc='upper center', ncols=2, fontsize=6.1)

    # e: Experimental coverage
    ax = A[3]; title(ax, 'e', 'Experimental coverage')
    counts = D.groupby('source').n.agg(['size', 'sum']).sort_values('size', ascending=False)
    top = counts.head(8).copy(); top.loc['Other sources'] = counts.iloc[8:].sum(); y = np.arange(len(top))
    ax.hlines(y, top['size'], top['sum'], color=SKY, lw=3)
    for key, color, name in [('size', NAVY, 'Curves'), ('sum', RED, 'Points')]:
        ax.scatter(top[key], y, c=color, s=21, label=name, zorder=3)
        for j, value in enumerate(top[key]):
            ax.annotate(f'{value:,}', (value, j), xytext=(-5 if key == 'size' else 5, 0),
                        xycoords='data', textcoords='offset points', ha='right' if key == 'size' else 'left', va='center', fontsize=6.5)
    ax.set_yticks(y, [short(k)[:19] for k in top.index], fontsize=6.7)
    ax.set(xscale='log', xlim=(8, 3400000), ylim=(9.5, -.65), xlabel='Record count')
    ax.set_xticks([10, 100, 1000, 10000, 100000, 1000000]); ax.legend(ncols=2, loc='lower center', fontsize=6.6)

    # f: Shape fractions
    ax = A[4]; title(ax, 'f', 'Shape fractions')
    tab = pd.crosstab(D.cohort, D['shape'], normalize='index').reindex(COHORTS).fillna(0)
    xx = np.arange(len(tab)); bottom = np.zeros(len(tab))
    for sh in SHAPES:
        share = tab[sh].to_numpy() * 100
        ax.bar(xx, share, bottom=bottom, color=SHCOL[sh], edgecolor='white', lw=.5, label=shape_label(sh), width=.82)
        for j, val in enumerate(share):
            if val >= 11:
                ax.text(j, bottom[j] + val / 2, f'{val:.0f}', ha='center', va='center', color='white' if sh in SHAPES[:2] else INK, fontsize=6.8)
        bottom += share
    for j, co in enumerate(tab.index):
        ax.text(j, 102, f'{(D.cohort == co).sum():,}', ha='center', fontsize=6.1)
    ax.set_xticks(xx, [COHLABEL[k] for k in tab.index], rotation=68, ha='right', fontsize=7)
    ax.set_ylim(0, 128); ax.set_yticks([0, 25, 50, 75, 100]); label(ax, None, 'Fraction (%)'); ax.legend(ncols=3, loc='upper center', fontsize=6.4)

    # g: V25 Multi-baseline High-temperature failure (>50% at T_max)
    ax = A[5]; title(ax, 'g', 'High-temperature failure (>50%)')
    zs = JMAIN["zero_shot"]
    co_list = [("oot_strict_clean", "Unseen\n(2,153)"), ("external_clean", "External\n(1,506)"), ("ext_new10_clean", "10 New DBs\n(242)")]
    methods = [("invT", "1/T", NAVY), ("const", "Const.", SKY), ("cold_slope", "Cold slope", ORANGE), ("v25_full", "V25 op.", RED)]
    w = 0.19
    for ci_idx, (ckey, clbl) in enumerate(co_list):
        for mi, (mkey, mlbl, col) in enumerate(methods):
            rate = zs[ckey][mkey]["fail50"]
            xpos = ci_idx + (mi - 1.5) * w
            ax.bar(xpos, rate, w * 0.94, color=col, label=(mlbl if ci_idx == 0 else None), edgecolor='white', lw=0.4)
            if mkey in ("invT", "cold_slope", "v25_full"):
                ax.text(xpos, rate + 1.5, f"{rate:.1f}", ha='center', va='bottom', fontsize=5.8, color=RED if mkey == "v25_full" else INK)
    ax.set_xticks(range(len(co_list)), [c[1] for c in co_list], fontsize=7)
    ax.set_ylim(0, 58); ax.set_yticks([0, 15, 30, 45])
    label(ax, None, 'Severe failure >50% at Tmax (%)')
    ax.legend(ncols=2, loc='upper right', fontsize=6.2)

    # h: Upturn prevalence
    ax = A[6]; title(ax, 'h', 'Upturn prevalence'); th = np.array([3, 5, 8, 10, 12, 15, 20, 30]); rates, lo, hi = [], [], []
    for t in th:
        g = D[D.kap > t]; k = (g['shape'] == 'upturn').sum(); n = len(g); p = k / n; cl, ch = ci(k, n)
        rates.append(p * 100); lo.append(cl * 100); hi.append(ch * 100)
    ax.fill_between(th, lo, hi, color=SKY, alpha=.55); ax.plot(th, rates, 'o-', c=NAVY, ms=4); ax.axvline(15, c=RED, ls='--', lw=.9)
    label(ax, 'Cold-end κ threshold', 'Upturn rate (%)'); txt(ax, f'κ > 15: {(D.kap > 15).sum():,} curves')

    # i: High-κ exceptions
    ax = A[7]; title(ax, 'i', 'High-κ exceptions'); g = D[D.kap > 15]
    tab = g.groupby('cohort')['shape'].agg(n='size', up=lambda x: (x == 'upturn').sum()).reindex(COHORTS).dropna()
    tab.loc['Gen3CSP'] = [13, 1]
    for j, (_, row) in enumerate(tab.iterrows()):
        lo_v, hi_v = ci(int(row.up), int(row.n)); rate = 100 * row.up / row.n
        ax.hlines(j, 100 * lo_v, 100 * hi_v, lw=1.5, color=BLUE)
        ax.vlines([100 * lo_v, 100 * hi_v], j - .11, j + .11, color=NAVY, lw=.9)
        ax.scatter(rate, j, s=36, c=RED if row.up else NAVY, zorder=3, edgecolors='white', linewidths=.5)
        ax.text(38, j, f'{int(row.up)}/{int(row.n)}', va='center', fontsize=7.3)
    ax.axvline(100 * (g['shape'] == 'upturn').mean(), ls=':', lw=.9, c=RED)
    ax.set_yticks(np.arange(len(tab)), [COHLABEL.get(k, k) for k in tab.index], fontsize=6.9)
    ax.invert_yaxis(); ax.set_xlim(-1, 49); ax.set_xticks([0, 10, 20, 30]); label(ax, 'Upturn rate with 95% CI (%)')
    for ax in A: axes(ax)
    finish(f, 1)


def fig2():
    f, A = figgrid()
    G = D[(D['shape'] == 'upturn') & D.has_e & D.Tsp.notna()].copy(); G['ratio'] = G.Tmin / G.Tsp
    U = D[(D['shape'] == 'upturn') & D.has_e].copy()

    # a-f unchanged corpus physics
    ax = A[0]; title(ax, 'a', 'Electronic subtraction')
    t = U.groupby('family').agg(n=('kap', 'size'), valid=('ke80', 'count'), ke=('ke80', 'mean'), kl=('kl_up', 'mean')).query('n>=25').sort_values('kl')
    y = np.arange(len(t))
    proportion_bars(ax, y - .19, t.ke, t.valid, BLUE, 'Electronic ≥80%')
    proportion_bars(ax, y + .19, t.kl, t.valid, CORAL, 'Residual rises')
    ax.set_yticks(y, [short(i) for i in t.index], fontsize=6.8); ax.set_ylim(-1.95, len(t) - .45)
    label(ax, 'Share (%)'); ax.legend(loc='lower center', ncols=2, fontsize=6.3)
    for j, n in enumerate(t.n): ax.text(101, j, f'{t.valid.iloc[j]}/{n}', va='center', ha='left', fontsize=6.3)
    ax.set_xlim(0, 131); ax.set_xticks([0, 25, 50, 75, 100])

    ax = A[1]; title(ax, 'b', 'Thermal minima precede Seebeck peaks')
    rho, p = spearmanr(G.Tsp, G.Tmin)
    ax.scatter(G.Tsp, G.Tmin, c=G.ratio, cmap=CMAP, vmin=.65, vmax=1.25, s=10, alpha=.6, edgecolors='none', rasterized=True)
    mn = min(G.Tsp.min(), G.Tmin.min()); mx = max(G.Tsp.max(), G.Tmin.max()); ax.plot([mn, mx], [mn, mx], '--', c=INK, lw=.8)
    label(ax, 'Seebeck peak temperature (K)', 'Thermal minimum (K)')
    txt(ax, f'n = {len(G):,}\nρ = {rho:.3f}\np = {p:.2e}\nTmin ≤ TS: {(G.ratio <= 1).mean() * 100:.1f}%')

    ax = A[2]; title(ax, 'c', 'Cross-cohort timing'); g = G.copy(); g['cohort'] = g.cohort.replace({'train': 'Discovery', 'val': 'Discovery'})
    t_list = [(k, z.ratio) for k, z in g.groupby('cohort') if len(z) >= 8]
    bp = ax.boxplot([z for k, z in t_list], patch_artist=True, showfliers=False, widths=.48)
    rng = np.random.default_rng(25)
    for i, ((k, z), box) in enumerate(zip(t_list, bp['boxes'])):
        color = CMAP(i / (len(t_list) - 1)); box.set_facecolor(color); box.set_alpha(.65)
        ax.scatter(i + 1 + rng.uniform(-.32, .32, len(z)), z, s=5, c=[color], alpha=.45, edgecolors='none', rasterized=True, zorder=1)
    ax.axhline(1, ls='--', c=INK, lw=.8); ax.set_xticks(range(1, len(t_list) + 1), [COHLABEL.get(k, k) for k, z in t_list], rotation=40, ha='right', fontsize=7); label(ax, None, 'Tmin / TS')

    ax = A[3]; title(ax, 'd', 'Family timing fingerprints')
    families = G.groupby('family').size(); fs = G[G.family.isin(families[families >= 15].index)].groupby('family').ratio.median().sort_values()
    rng = np.random.default_rng(17)
    for i, k in enumerate(fs.index):
        z = G[G.family == k].ratio; ax.scatter(z, i + rng.uniform(-.27, .27, len(z)), s=5, color=CMAP(i / max(1, len(fs) - 1)), alpha=.48, rasterized=True)
        ax.plot(fs[k], i, 'D', c=INK, ms=3)
    ax.axvline(1, ls='--', c=INK, lw=.8); ax.set_yticks(range(len(fs)), [short(k) for k in fs.index], fontsize=6.7); label(ax, 'Tmin / TS')

    def twin(ax, letter, heading, family, early):
        title(ax, letter, heading); g = G[G.family == family].copy()
        if len(g) == 0: g = G
        g = g.iloc[(g.ratio - (.88 if early else 1.06)).abs().argsort()]; r = g.iloc[0]
        ax.axvspan(min(r.Tmin, r.Tsp), max(r.Tmin, r.Tsp), color=GOLD, alpha=.25)
        ax.plot(r.t, r.k, 'o-', c=NAVY, lw=1.5, ms=3); ax.axvline(r.Tmin, c=NAVY, ls='--', lw=.75); ax.set_ylabel(KAP, color=NAVY); ax.set_xlabel('Temperature (K)')
        ax2 = ax.twinx(); ax2.plot(r.t, np.abs(r.s), 's-', c=RED, lw=1.4, ms=2.8); ax2.axvline(r.Tsp, c=RED, ls=':', lw=.85)
        ax2.set_ylabel('|S| (µV K⁻¹)', color=RED); ax2.spines['top'].set_visible(False); ax.margins(y=.22); ax2.margins(y=.22)
        txt(ax, f'{short(r.family)}\nTmin/TS = {r.ratio:.2f}', .04, .94)

    twin(A[4], 'e', 'Early thermal upturn', 'Bi2Te3_Chalcogenide', True)
    twin(A[5], 'f', 'Late thermal upturn', 'SnSe_Chalcogenide', False)

    # g-i: V25 10 active bounded physical bases across 3,819 clean test curves
    p = pd.concat([v25_pts(k) for k in ['oot_strict_clean', 'external_clean', 'local_all']], keys=['OOT', 'External', 'LFA'], names=['cohort', 'idx']).reset_index(level=0)
    bc = [f"c_{b}" for b in BASIS_V25_NAMES]
    q = p.groupby(['cohort', 'curve'], sort=False)[bc].mean().reset_index()
    sh_map = p.sort_values('T').groupby(['cohort', 'curve'], sort=False).apply(lambda g: clean_shape(np.exp(np.r_[g.anchor.iloc[0], g.truth.to_numpy()])), include_groups=False)
    q['shape'] = [sh_map.loc[(c, i)] for c, i in zip(q.cohort, q.curve)]
    data = StandardScaler().fit_transform(q[bc].to_numpy(dtype="float64"))
    pc = PCA().fit(data); z = pc.transform(data); vr = 100 * pc.explained_variance_ratio_

    ax = A[6]; title(ax, 'g', 'V25 operator dimensionality (10 bases)')
    xx = np.arange(1, 11); total = (z ** 2).sum(); bottom = np.zeros(10)
    for co, col in [('OOT', NAVY), ('External', CORAL), ('LFA', GOLD)]:
        share = 100 * (z[q.cohort.eq(co)] ** 2).sum(axis=0) / total
        ax.bar(xx, share, bottom=bottom, color=col, width=.78, label=co); bottom += share
    ax.set_xticks([1, 2, 4, 6, 8, 10]); ax.set_ylim(0, 42); label(ax, 'Principal component', 'Variance share (%)')
    cum = ax.twinx(); cum.plot(xx, np.cumsum(vr), 'o-', ms=3, lw=1.1, c=INK)
    cum.set_ylim(0, 130); cum.set_yticks([0, 25, 50, 75, 100]); cum.set_ylabel('Cumulative (%)'); cum.spines['top'].set_visible(False)
    for j in [4, 6]:
        v = sum(vr[:j]); cum.annotate(f'{v:.1f}%', (j, v), xytext=(4, -14), textcoords='offset points', fontsize=7.2, color=INK)
    ax.legend(ncols=3, loc='upper center', fontsize=6.7)

    ax = A[7]; spec = ax.get_subplotspec(); ax.remove(); ax = f.add_subplot(spec, projection='3d'); A[7] = ax
    title(ax, 'h', 'Learned V25 operator manifold')
    gcol = q['shape'].map(SHCOL)
    ax.scatter(z[:, 0], z[:, 1], z[:, 2], c=gcol, s=9, alpha=.56, edgecolors='none', depthshade=False)
    ax.set(xlabel='PC 1', ylabel='PC 2', zlabel='PC 3'); ax.zaxis.labelpad = 0; ax.view_init(elev=23, azim=-58)
    ax.text2D(.02, .94, f'{len(q):,} clean curves', transform=ax.transAxes, fontsize=8)
    handles = [plt.Line2D([0], [0], marker='o', linestyle='none', ms=4, color=SHCOL[k], label=shape_label(k)) for k in SHAPES]
    ax.legend(handles=handles, ncols=3, loc='lower center', bbox_to_anchor=(.5, -.18), fontsize=6.0)

    ax = A[8]; title(ax, 'i', 'V25 active basis loadings')
    load = pc.components_[:6].T  # 10 bases x 6 PCs
    idx = np.argsort(np.argmax(abs(load), axis=1), kind='stable'); load = load[idx]
    yy, xx_m = np.indices(load.shape)
    ax.pcolormesh(np.arange(7) - .5, np.arange(11) - .5, load, cmap=CMAP, vmin=-.8, vmax=.8, alpha=.23, edgecolors='white', linewidth=.6)
    im = ax.scatter(xx_m, yy, s=200 * abs(load), c=load, cmap=CMAP, vmin=-.8, vmax=.8, edgecolor='#ffffff', linewidth=.3)
    ax.scatter(np.argmax(abs(load), axis=1), np.arange(10), marker='s', facecolor='none', edgecolor=INK, s=165, lw=.6)
    ax.set_yticks(range(10), [BASIS_V25_NAMES[i].replace('_', ' ') for i in idx], fontsize=6.8)
    ax.set_xticks(range(6), np.arange(1, 7)); ax.set_xlabel('Principal component'); ax.set_ylim(9.5, -.5); ax.tick_params(length=0)
    f.colorbar(im, ax=ax, fraction=.045, pad=.04, label='Loading')
    for ax in A:
        if ax.name != '3d': axes(ax)
    finish(f, 2)


def compute_2p_points(df):
    rows = []
    for cid, g in df.groupby("curve", sort=False):
        g = g.sort_values("T")
        n = len(g)
        if n <= 2: continue
        pr = sorted(frac_slots(np.arange(n), [0.50, 0.80]))
        if len(pr) < 2: continue
        m = np.ones(n, dtype=bool); m[pr] = False
        if not np.any(m): continue
        pv = update_curve_residuals(float(g["T1"].iloc[0]), g["T"].to_numpy(), g["pred"].to_numpy(), g["truth"].to_numpy(), pr, mode="mix")
        sub = g.iloc[m].copy(); sub["pred2"] = pv[m]
        rows.append(sub[["truth", "anchor", "pred2"]])
    return pd.concat(rows, ignore_index=True)


def fig3():
    f, A = figgrid()
    keys = [('train', 'Training'), ('val', 'Validation'), ('oot_strict_clean', 'Unseen DOIs'),
            ('external_clean', 'External clean'), ('anomaly_holdout', 'Non-Umklapp holdout'), ('local_all', 'In-house LFA-467')]
    for i, (key, lbl) in enumerate(keys):
        ax = A[i]; p = compute_2p_points(v25_pts(key))
        err = np.abs(np.expm1(p.pred2 - p.truth))
        title(ax, 'abcdef'[i], lbl)
        x = p.truth - p.anchor; y = p.pred2 - p.anchor
        lim = [min(x.min(), y.min()), max(x.max(), y.max())]; pad = .045 * np.ptp(lim); lim = [lim[0] - pad, lim[1] + pad]
        ax.set_xscale('symlog', linthresh=.3); ax.set_yscale('symlog', linthresh=.3)
        ticks = [v for v in [-30, -10, -3, -1, -.3, 0, .3, 1, 3, 10, 30] if lim[0] < v < lim[1]]
        if len(ticks) < 4: ticks = [v for v in [-.8, -.4, -.2, 0, .2, .4, .8] if lim[0] < v < lim[1]]
        ax.set_xticks(ticks, [f'{v:g}' for v in ticks]); ax.set_yticks(ticks, [f'{v:g}' for v in ticks])
        # Subsample density calc for speed on train if > 30k
        if len(p) > 35000:
            p_sub = p.sample(35000, random_state=42)
            xs, ys = p_sub.truth - p_sub.anchor, p_sub.pred2 - p_sub.anchor
        else:
            xs, ys = x, y
        coords = ax.xaxis.get_transform().transform(np.r_[xs.values, ys.values]).reshape(2, -1).T
        radius = cKDTree(coords).query(coords, k=min(15, len(xs)))[0][:, -1]
        weight = 1 / np.maximum(radius, np.quantile(radius, .025) + 1e-7); o = np.argsort(weight)
        ax.scatter(xs.iloc[o], ys.iloc[o], s=4 if len(xs) > 10000 else 12, c=np.log1p(weight[o]),
                   vmin=np.log1p(np.quantile(weight, .07)), cmap=CMAP, alpha=.55 if len(xs) > 10000 else .82, edgecolors='none', rasterized=True)
        ax.plot(lim, lim, c=INK, lw=.8, ls='--')
        ax.set(xlim=lim, ylim=lim, xlabel='Measured log response change', ylabel='Predicted log response change')
        r2 = score_r2(p.truth.values, p.pred2.values, p.anchor.values)
        txt(ax, f'n = {len(p):,}\nR²Δ = {r2:.4f}\nMedAPE = {np.median(err) * 100:.2f}%')

    # g: V25 probe budget frontier k=0..5
    ax = A[6]; title(ax, 'g', 'V25 probe budget frontier')
    bud = J25["fig3g_budget_scaling"]
    ks = [0, 1, 2, 3, 4, 5]
    for i, co in enumerate(["oot_strict_clean", "external_clean", "local_all"]):
        yv = [bud[co][str(k)]["v25_R2"] for k in ks]
        yf = [bud[co][str(k)]["flat_R2"] for k in ks]
        ax.plot(ks, yv, 'o-', color=[NAVY, CORAL, RED][i], ms=3.5, label=COHLABEL[co])
        ax.plot(ks, yf, 's--', color=[NAVY, CORAL, RED][i], ms=2.5, alpha=.72, label=('Constant (dashed)' if i == 0 else None))
    label(ax, 'Probes per curve', R2); ax.legend(loc='lower right', fontsize=6.2); ax.axhline(0, c=INK, lw=.5)

    # h: V25 vs Pure PCHIP & baselines across cohorts (clean table heatmap)
    ax = A[7]; title(ax, 'h', 'V25 vs baselines under 0–2 probes')
    co_keys = [("oot_strict_clean", "Unseen"), ("external_clean", "External"), ("ext_new10_clean", "10 New DBs"), ("anomaly_holdout", "Non-Umk."), ("local_all", "LFA-467")]
    mat = []
    for ck, _ in co_keys:
        z0 = JMAIN["zero_shot"][ck]
        p2 = JMAIN["probes"][ck]
        mat.append([z0["cold_slope"]["R2"], z0["pure_slope_v21"]["R2"], z0["v25_full"]["R2"], p2["2p"]["pure_pchip"]["R2"], p2["2p"]["v25_mix"]["R2"]])
    mat = np.asarray(mat, dtype=float)
    sig = np.clip((mat + 0.5) / 1.5, 0, 1)
    lbls = np.array([[f'{v:+.3f}' if j < 3 else f'{v:.3f}' for j, v in enumerate(row)] for row in mat])
    cell_grid(ax, sig, CMAP, matplotlib.colors.Normalize(0, 1), lbls, 6.7)
    ax.set_yticks(range(len(co_keys)), [c[1] for c in co_keys], fontsize=7)
    ax.set_xticks(range(5), ['Cold\n0p', 'Slope\n0p', 'V25\n0p', 'PCHIP\n2p', 'V25\n2p'], fontsize=6.6)
    ax.axvline(2.5, c='white', lw=2.5); ax.set_xlabel('Zero-shot vs two-probe R²Δ')

    # i: DOI-disjoint scaling (from archived learning_curve.csv)
    ax = A[8]; title(ax, 'i', 'DOI-disjoint scaling')
    d = pd.read_csv(R / 'v29_learning_curve/learning_curve.csv')
    d = d.assign(frac=pd.to_numeric(d.frac, errors='coerce')).dropna(subset=['frac']).sort_values('frac')
    for i, co in enumerate(['unseen', 'external', 'local']):
        ax.plot(d.frac * 100, d[co + '_k1'], 'o-', c=[NAVY, CORAL, RED][i], ms=3, label=COHLABEL[co] + ' 1p')
        ax.plot(d.frac * 100, d[co + '_k0'], 's--', c=[NAVY, CORAL, RED][i], ms=3, label=COHLABEL[co] + ' 0p')
    ax.set_xscale('log'); ax.set_xticks([5, 10, 25, 50, 100], ['5', '10', '25', '50', '100'])
    label(ax, 'Training DOI fraction (%)', R2); ax.legend(ncols=2, loc='lower right', fontsize=6.0)
    for ax in A: axes(ax)
    finish(f, 3)


def fig4():
    f, A = figgrid()
    d_oot = v25_pts("oot_strict_clean"); d_ext = v25_pts("external_clean"); d_loc = v25_pts("local_all")
    for d in (d_oot, d_ext, d_loc):
        d["err"] = np.abs(d["truth"] - d["pred"])

    # a: V25 morphology-stratified k=1 advantage
    ax = A[0]; title(ax, 'a', 'Shape-dependent advantage (k=1)')
    m_data = J25["fig4a_morphology_1p"]
    sh_map = [("monotonic_decrease", "Decline"), ("v_upturn", "Upturn"), ("monotonic_increase", "Rise"), ("non_monotonic_peak", "Peak")]
    rows = []
    for sk, slbl in sh_map:
        for ck, clbl in [("oot_strict_clean", "Unseen"), ("external_clean", "Ext"), ("local_all", "LFA")]:
            if sk in m_data[ck]:
                r = m_data[ck][sk]
                rows.append((slbl, clbl, r["flat_R2"], r["v25_R2"], r["gain_vs_flat"], r["n_points"]))
    y = np.arange(len(rows))
    for j, (slbl, clbl, base, model, diff, n) in enumerate(rows):
        if j % 2 == 0: ax.axhspan(j - .5, j + .5, color='#f0f6fb', zorder=0)
        ax.plot([base, model], [j, j], lw=2.3, c=ORANGE)
        ax.scatter(base, j, c=NAVY, s=19, zorder=3, label='Constant' if j == 0 else None)
        ax.scatter(model, j, facecolors='none', edgecolors=RED, s=45, lw=1.2, zorder=4, label='V25 op.' if j == 0 else None)
        ax.text(1.02, j, f'{diff:+.3f}', va='center', fontsize=7.0, color=RED if diff > 0 else NAVY)
        ax.text(1.20, j, f'{n:,}', ha='right', va='center', fontsize=6.7)
    ax.text(1.02, -1, 'ΔR²Δ', fontsize=7.2, va='center'); ax.text(1.20, -1, 'n', fontsize=7.2, ha='right', va='center')
    ax.set_yticks(y, [f'{s} · {c}' for s, c, *_ in rows], fontsize=6.7)
    ax.set(xlim=(.66, 1.22), ylim=(len(rows) - .5, -1.6), xlabel=R2); ax.set_xticks([.7, .8, .9, 1]); ax.tick_params(axis='y', length=0)
    ax.legend(ncols=2, loc='upper left', fontsize=6.8)

    # b: V25 single-probe placement sweep
    ax = A[1]; title(ax, 'b', 'Single-probe placement (V25)')
    sw = J25["fig4b_placement_sweep"]["sweep"]
    fracs = sorted([float(k) for k in sw.keys()])
    yv = [sw[f"{fr:.2f}"]["v25_R2"] for fr in fracs]
    yf = [sw[f"{fr:.2f}"]["flat_R2"] for fr in fracs]
    xp = [fr * 100 for fr in fracs]
    ax.fill_between(xp, yf, yv, color=SKY, alpha=.45)
    ax.plot(xp, yv, 'o-', color=RED, ms=4, label='V25 operator')
    ax.plot(xp, yf, 's--', color=NAVY, ms=3, label='Constant')
    txt(ax, f'Sens. drop: {J25["fig4b_placement_sweep"]["sensitivity_reduction_vs_flat_pct"]:.1f}%\nLead @5%: +{J25["fig4b_placement_sweep"]["lead_at_05_vs_flat"]:.3f}', .38, .30)
    label(ax, 'Probe position (% of span)', R2); ax.legend(loc='lower right')

    # c: V25 measurement noise robustness (3% and 5%)
    ax = A[2]; title(ax, 'c', 'Measurement noise (k=1)')
    nd = J25["fig4c_noise_robustness"]
    for i, co in enumerate(["oot_strict_clean", "external_clean", "local_all"]):
        yv = [nd["3pct"][co]["k1_v25"], nd["5pct"][co]["k1_v25"]]
        yf = [nd["3pct"][co]["k1_flat"], nd["5pct"][co]["k1_flat"]]
        ax.plot([3, 5], yv, 'o-', c=[NAVY, CORAL, RED][i], ms=4, label=COHLABEL[co])
        ax.plot([3, 5], yf, 's--', c=[NAVY, CORAL, RED][i], ms=3, alpha=.72)
    ax.set_xticks([3, 5]); ax.set_xlim(2.6, 5.4); label(ax, 'Probe noise (%)', R2); ax.legend(loc='lower left', fontsize=6.5)

    # d & e: V25 Upturn ROC & Enrichment (re-evaluate curves cleanly for smooth plot)
    bg = B.copy(); bg["doi_c"] = bg["doi"].map(canon_doi)
    c_rows = []
    for d in (d_oot, d_ext):
        for cid, g in d.groupby("curve", sort=False):
            g = g.sort_values("T"); dy_p = g["dy_pred"].to_numpy()
            c_rows.append({
                "doi": canon_doi(g["group"].iloc[0]), "T1": float(g["T1"].iloc[0]), "Tmax": float(g["T"].max()),
                "k_T1": float(np.exp(g["y1"].iloc[0])),
                "v25_late_rise": float(dy_p[-1] - np.min(dy_p)) if len(dy_p) >= 2 else 0.0,
                "v25_end_dy": float(dy_p[-1]), "v25_min_dy": float(np.min(dy_p)),
                "v25_cold_s": float((g["y1"].iloc[0] - g["y0"].iloc[0]) / max(np.log(g["T1"].iloc[0] / g["T0"].iloc[0]), 0.03)),
                "c_bip20": float(g["c_bipolar_020"].mean()), "c_bip40": float(g["c_bipolar_040"].mean()),
                "c_quad": float(g["c_quad_curv"].mean()), "c_umk": float(g["c_umklapp_log"].mean()),
            })
    v25_c = pd.DataFrame(c_rows); v25_by_doi = {k: grp for k, grp in v25_c.groupby("doi")}
    m_feats, m_idx = [], []
    for i, r in bg.iterrows():
        grp = v25_by_doi.get(r["doi_c"])
        if grp is None or len(grp) == 0: continue
        dist = np.abs(grp["T1"] - r["T1"]) / 50.0 + np.abs(grp["Tmax"] - r["Tmax"]) / 100.0 + np.abs(np.log(np.maximum(grp["k_T1"], 1e-6)) - np.log(max(r["k_T1"], 1e-6)))
        best = int(dist.idxmin())
        if float(dist.loc[best]) < 0.8:
            m_idx.append(i); m_feats.append(grp.loc[best])
    m_bg = bg.loc[m_idx].reset_index(drop=True); m_v25 = pd.DataFrame(m_feats).reset_index(drop=True)
    veg = m_bg["Eg_GS"].notna() & np.isfinite(m_bg["Eg_GS"])
    sub_bg = m_bg.loc[veg].reset_index(drop=True); sub_v25 = m_v25.loc[veg].reset_index(drop=True)
    y_eg = sub_bg["upturn"].to_numpy(dtype=int); g_eg = sub_bg["doi_c"].to_numpy()
    X_v25 = np.column_stack([sub_v25[["v25_late_rise", "v25_end_dy", "v25_min_dy", "v25_cold_s", "c_bip20", "c_bip40", "c_quad", "c_umk"]].to_numpy(),
                             np.log(np.maximum(sub_bg["k_T1"].to_numpy(), 1e-6)), sub_bg["Tmax"].to_numpy() / 1000.0])
    gkf = GroupKFold(5)
    p_v25 = np.zeros(len(y_eg))
    for tr_i, te_i in gkf.split(X_v25, y_eg, g_eg):
        sc = StandardScaler().fit(X_v25[tr_i])
        p_v25[te_i] = LogisticRegression(C=0.5, max_iter=500).fit(sc.transform(X_v25[tr_i]), y_eg[tr_i]).predict_proba(sc.transform(X_v25[te_i]))[:, 1]
    ax = A[3]; title(ax, 'd', 'Cold-end V25 risk vs band-gap')
    for lbl_r, sc_r, col in [('Cold κ', -np.log(np.maximum(sub_bg["k_T1"].to_numpy(), 1e-6)), BLUE),
                             ('Seebeck gap', -sub_bg["Eg_GS"].to_numpy(), ORANGE),
                             ('V25 risk', p_v25, RED)]:
        fpr, tpr, _ = roc_curve(y_eg, sc_r); auc_v = roc_auc_score(y_eg, sc_r)
        ax.plot(fpr, tpr, color=col, lw=1.5, label=f'{lbl_r} {auc_v:.3f}')
    ax.plot([0, 1], [0, 1], ls='--', color='#aaaaaa', lw=.8); label(ax, 'False positive rate', 'True positive rate'); ax.legend(loc='lower right', fontsize=6.8)

    # e: Top-400 enrichment on all matched curves
    y_all = m_bg["upturn"].to_numpy(dtype=int); g_all = m_bg["doi_c"].to_numpy()
    X_all = np.column_stack([m_v25[["v25_late_rise", "v25_end_dy", "v25_min_dy", "v25_cold_s", "c_bip20", "c_bip40", "c_quad", "c_umk"]].to_numpy(),
                             np.log(np.maximum(m_bg["k_T1"].to_numpy(), 1e-6)), m_bg["Tmax"].to_numpy() / 1000.0])
    p_all = np.zeros(len(y_all))
    for tr_i, te_i in gkf.split(X_all, y_all, g_all):
        sc = StandardScaler().fit(X_all[tr_i])
        p_all[te_i] = LogisticRegression(C=0.5, max_iter=500).fit(sc.transform(X_all[tr_i]), y_all[tr_i]).predict_proba(sc.transform(X_all[te_i]))[:, 1]
    ord_r = np.argsort(-p_all); ranks = np.arange(1, len(y_all) + 1); rates = 100 * np.cumsum(y_all[ord_r]) / ranks
    ax = A[4]; title(ax, 'e', 'V25 risk-based enrichment')
    ax.fill_between(ranks, 100 * y_all.mean(), rates, color=ORANGE, alpha=.34); ax.plot(ranks, rates, color=RED, lw=1.4)
    ax.axhline(100 * y_all.mean(), ls='--', c=INK, lw=.8); ax.scatter([400], [rates[399]], c=NAVY, zorder=3)
    ax.annotate(f'Top 400 · {rates[399]:.1f}%', (400, rates[399]), xytext=(.44, .84), textcoords='axes fraction', arrowprops=dict(arrowstyle='-', color=INK, lw=.7), fontsize=7.8)
    label(ax, 'Top-ranked curve count', 'Observed upturn (%)')

    # f: V25 Epistemic std vs abs log error on external clean
    ax = A[5]; title(ax, 'f', 'Uncertainty tracks errors (V25)')
    x = d_ext["ep_std"]; yv = d_ext["err"]
    ax.hexbin(x, yv, gridsize=42, mincnt=1, cmap=CMAP, bins='log', rasterized=True)
    g_bin = d_ext.groupby(pd.qcut(x, 15, duplicates='drop'), observed=True).agg(x=('ep_std', 'median'), e=('err', 'median'))
    ax.plot(g_bin.x, g_bin.e, 'o-', color=INK, lw=1.3, ms=3)
    label(ax, 'Epistemic standard deviation', 'Absolute log error')
    txt(ax, f'ρ = {spearmanr(x, yv).statistic:.3f}', .56, .16)

    # g: V25 OOD-modulated 90% coverage across width deciles
    ax = A[6]; title(ax, 'g', 'OOD-modulated 90% coverage')
    for i, (co, g) in enumerate([("Unseen DOIs", d_oot), ("External", d_ext), ("LFA-467", d_loc)]):
        gs = g.sort_values("ci90_hw")
        grps = np.array_split((gs["err"] <= gs["ci90_hw"]).to_numpy(), 10)
        rt = [100 * part.mean() for part in grps]
        ax.plot(range(1, 11), rt, 'o-', ms=3, c=[NAVY, CORAL, RED][i], label=f'{co}  {100 * np.mean(gs["err"] <= gs["ci90_hw"]):.1f}%')
    ax.axhline(90, ls='--', lw=.8, c=INK); ax.set_ylim(68, 103); ax.set_xticks([1, 3, 5, 7, 10])
    label(ax, 'Interval width decile', 'Empirical coverage (%)'); ax.legend(loc='lower left', fontsize=6.5)

    # h: V25 selective prediction
    ax = A[7]; title(ax, 'h', 'Selective prediction (V25)')
    sel = J25["fig4_uq_s16"]["selective"]
    rets = [100, 90, 80, 70, 60, 50]
    for i, co in enumerate(["oot_strict_clean", "external_clean", "local_all"]):
        ax.plot(rets, [sel[co][str(r)] for r in rets], 'o-', ms=3.5, c=[NAVY, CORAL, RED][i], label=COHLABEL[co])
    ax.set_ylim(.48, .79); label(ax, 'Retained data (%)', R2); ax.legend(loc='lower left', ncols=3, fontsize=6.1)

    # i: V25 OOD score CDFs
    ax = A[8]; title(ax, 'i', 'OOD shift score distributions')
    for i, (co, g) in enumerate([("Unseen DOIs", d_oot), ("External", d_ext), ("LFA-467", d_loc)]):
        x = np.sort(np.maximum(g["ood"].to_numpy(), 1e-3))
        ax.plot(x, 100 * np.arange(1, len(x) + 1) / len(x), lw=1.5, c=[NAVY, CORAL, RED][i], label=co)
        ax.scatter(np.quantile(x, [.25, .5, .75]), [25, 50, 75], c=[NAVY, CORAL, RED][i], s=14)
    ax.set_xscale('log'); label(ax, 'OOD shift score', 'Cumulative fraction (%)'); ax.legend(loc='lower right')
    for ax in A: axes(ax)
    finish(f, 4)


def fig5():
    f, A = figgrid()
    d_oot = v25_pts("oot_strict_clean"); d_ext = v25_pts("external_clean"); d_loc = v25_pts("local_all")
    for d in (d_oot, d_ext, d_loc):
        d["err"] = np.abs(d["truth"] - d["pred"])
    q = pd.concat([d_oot.assign(cohort='unseen'), d_ext.assign(cohort='external')], ignore_index=True)

    # a: V25 Family-resolved complexity
    ax = A[0]; title(ax, 'a', 'Family-resolved complexity (V25)')
    fams = J25["fig5_family_and_sse"]["families"]
    rows = [[k, v["n_points"], v["cold_slope_R2"], v["v25_R2"]] for k, v in fams.items() if v["n_points"] >= 200 and k != "Carbon_Graphite"]
    t = pd.DataFrame(rows, columns=['family', 'n', 'slope', 'v25']); t['family_short'] = t.family.map(short)
    ax.scatter(t.slope, t.v25, s=14 + np.sqrt(t.n) * 2, c=t.v25, cmap=CMAP, vmin=.2, vmax=.9, alpha=.85, edgecolor='white', lw=.7)
    ax.axhline(.5, ls=':', c=INK, lw=.7); ax.axvline(0, ls=':', c=INK, lw=.7)
    ax.set_xlim(min(-4.2, t.slope.min() - 0.5), 1.3); ax.set_ylim(.22, .88)
    label(ax, 'Unified cold slope baseline', R2 + ' (V25)')
    for j, (_, r) in enumerate(t.nlargest(11, 'n').iterrows()):
        ax.annotate(r.family_short[:15], (r.slope, r.v25), xytext=((5 if r.slope < -.4 else -4), 4 + (j % 3) * 7 - 4),
                    ha='left' if r.slope < -.4 else 'right', textcoords='offset points', fontsize=5.8)

    # b: Family enrichment by shape (unchanged corpus)
    ax = A[1]; title(ax, 'b', 'Family enrichment by shape')
    counts = pd.crosstab(D.family, D['shape'])[SHAPES]
    counts = counts.loc[counts.sum(axis=1).sort_values(ascending=False).index]
    freq = counts.div(counts.sum(axis=1), axis=0)
    enrichment = np.log2(freq.div(counts.sum() / len(D), axis=1).clip(lower=.125))
    labels = np.array([[f'{v:.1f}' if v >= .001 or v == 0 else '<0.1' for v in row] for row in 100 * freq.to_numpy()])
    im = cell_grid(ax, enrichment.to_numpy(), CMAP, matplotlib.colors.Normalize(-3, 3), labels, 6.6)
    ax.set_xticks(range(5), SHLABEL, rotation=30, ha='right', fontsize=7)
    names = [short(k).replace('Carbon Graphite', 'Carbon').replace('Polymer Composite', 'Polymer') for k in counts.index]
    ax.set_yticks(range(len(names)), [f'{name}  {n:,}' for name, n in zip(names, counts.sum(axis=1))], fontsize=6.0)
    f.colorbar(im, ax=ax, fraction=.045, pad=.035, label='log₂ enrichment', ticks=[-3, 0, 3], extend='both')
    ax.set_xlabel('Within-family share (%)')

    # c: V25 Residual-based unit audit
    ax = A[2]; title(ax, 'c', 'Residual-based unit audit (V25)')
    stats = []
    for (co, cid), g in q.groupby(['cohort', 'curve']):
        if len(g) < 4: continue
        x = np.log(g["T"]); y = g["truth"]; res = y - np.polyval(np.polyfit(x, y, min(2, len(y) - 2)), x)
        stats.append([co, cid, canon_doi(g["group"].iloc[0]), np.sqrt(np.mean(res ** 2)), g["err"].median()])
    s = pd.DataFrame(stats, columns=['cohort', 'curve', 'doi', 'smooth', 'abs_err'])
    ax.scatter(s.smooth, s.abs_err, s=10, c=BLUE, alpha=.45, edgecolors='none', rasterized=True)
    bad = s[s.doi == '10.1016/j.jpcs.2020.109802']
    ax.scatter(bad.smooth, bad.abs_err, s=35, marker='D', c=RED, edgecolor=INK, lw=.4)
    ax.set_xscale('log'); label(ax, 'Within-curve smoothness error', 'Median absolute log error')
    txt(ax, f'Audited {len(s):,} curves\nRed: suspect DOI')

    # d: Composition metadata audit
    ax = A[3]; title(ax, 'd', 'Composition metadata audit')
    q["doi_c"] = q["group"].map(canon_doi)
    g_bad = q[q["doi_c"] == '10.1016/j.mattod.2020.01.002']
    base = q[q.family.isin(['Skutterudite', 'HalfHeusler'])]
    for fam in ['Skutterudite', 'HalfHeusler']:
        for _, z in base[base.family == fam].groupby(['cohort', 'curve']):
            if len(z) < 2: continue
            z = z.sort_values('T'); ax.plot(z['T'], np.exp(z['truth']), c=NAVY if fam == 'Skutterudite' else SKY, alpha=.085, lw=.7)
    for _, z in g_bad.groupby(['cohort', 'curve']):
        z = z.sort_values('T'); ax.plot(z['T'], np.exp(z['truth']), c=RED, lw=1.1)
    ax.set_yscale('log'); label(ax, 'Temperature (K)', KAP); txt(ax, 'Suspect Hf–Zr–Ni–Sn\nRed traces')

    # e: Cold-end blind spots
    ax = A[4]; title(ax, 'e', 'Cold-end blind spots')
    m = B[(B.has_e == 1) & (B.ai_upt < .1) & (B.upturn == 1) & (B.klat_upturn == 1) & (B.rise > .15)].copy()
    for doi, z in m.groupby('doi'):
        ax.scatter(z.ai_upt, z.rise * 100, s=46, color=RED if '157094' in doi else NAVY if '8b01163' in doi else ORANGE, edgecolor=INK, lw=.25)
    label(ax, 'Near-ambient upturn risk', 'Measured rebound (%)'); txt(ax, f'{len(m)} curves\nRed: AgCuSe\nBlue: CaMnO₃')
    ax.axvline(.1, ls='--', c=INK, lw=.8); ax.axhline(15, ls='--', c=INK, lw=.8)

    # f, g: AgCuSe & CaMnO3 with V25 predictions & 90% conformal intervals
    def pred_case_v25(ax, letter, heading, doi_str):
        title(ax, letter, heading)
        g = q[q["doi_c"] == doi_str].copy()
        n_plotted = 0
        for i, (_, r) in enumerate(g.groupby(['cohort', 'curve'])):
            if n_plotted >= 4: break
            r = r.sort_values('T'); x = r['T'].to_numpy(); y = np.exp(r['truth']); b = np.exp(r['pred']); h = r['ci90_hw']
            c = [NAVY, BLUE, CORAL, RED][n_plotted]
            ax.plot(x, y, 'o-', c=c, ms=2.5, lw=1.0, alpha=.9)
            ax.plot(x, b, '--', c=c, lw=1.0)
            ax.fill_between(x, np.exp(r['pred'] - h), np.exp(r['pred'] + h), color=c, alpha=.08)
            n_plotted += 1
        label(ax, 'Temperature (K)', KAP); txt(ax, f'{n_plotted} V25 cases')

    pred_case_v25(A[5], 'f', 'AgCuSe superionic transition', '10.1016/j.jallcom.2020.157094'); A[5].axvspan(470, 500, color=PALE, alpha=.35)
    pred_case_v25(A[6], 'g', 'CaMnO₃ delayed high-T upturn', '10.1021/acs.inorgchem.8b01163'); A[6].axvline(673, ls=':', c=RED)

    # h: Gen3CSP Nickel 201 (unchanged experimental)
    ax = A[7]; title(ax, 'h', 'Gen3CSP Nickel 201')
    g = pd.read_csv(ORIG / 'gen3csp_curves.csv')
    g = g[(g.property == 'kappa_W_mK') & g.material.str.contains('Nickel 201', case=False, regex=False)].sort_values('T_C')
    if len(g):
        x = g.T_C + 273.15; y = g.value; ax.plot(x, y, 'o-', c=NAVY, ms=4); ax.axvline(627, ls='--', c=BLUE, lw=.8)
        label(ax, 'Temperature (K)', KAP); ax2 = ax.twinx(); ax2.plot((x.values[1:] + x.values[:-1]) / 2, np.diff(y) / np.diff(x), 's-', c=RED, ms=3, lw=1)
        ax2.set_ylabel('dκ/dT', color=RED); ax2.spines['top'].set_visible(False)

    # i: V25 Sources of squared error
    ax = A[8]; title(ax, 'i', 'Sources of squared error (V25)')
    sse = J25["fig5_family_and_sse"]["sse_decomposition"]
    parts = [[sse[co]["group_offset_pct"], sse[co]["curve_offset_pct"], sse[co]["shape_residual_pct"]] for co in ["oot_strict_clean", "external_clean", "local_all"]]
    x = np.arange(3); bottom = np.zeros(3)
    for j, (name, col) in enumerate([('Group', NAVY), ('Curve', SKY), ('Shape', CORAL)]):
        heights = np.array(parts)[:, j]
        ax.bar(x, heights, bottom=bottom, width=.62, color=col, label=name, edgecolor='white', lw=.65)
        for i, h in enumerate(heights):
            ax.text(i, bottom[i] + h / 2, f'{h:.1f}%', fontsize=8, ha='center', va='center', color='white' if j == 0 else INK)
            if i < 2:
                ax.fill_between([i + .31, i + .69], bottom[i:i + 2], (bottom + heights)[i:i + 2], color=col, alpha=.22)
        bottom += heights
    ax.set_xticks(x, ['Unseen', 'External', 'LFA-467']); ax.set_ylim(0, 115); ax.set_yticks([0, 25, 50, 75, 100])
    label(ax, None, 'Share of log squared error (%)'); ax.legend(loc='upper center', ncols=3, fontsize=6.9)
    for ax in A: axes(ax)
    finish(f, 5)


def fig6():
    f, A = figgrid()
    d_ext = v25_pts("external_clean"); d_loc = v25_pts("local_all")
    d_tp = d_ext[~d_ext["source"].str.startswith("Starrydata2")].copy()
    d_tp["err"] = np.abs(d_tp["truth"] - d_tp["pred"])

    # a: 16 overlap-cleaned third-party DBs (6 held-out libs + 10 new DBs)
    ax = A[0]; title(ax, 'a', '16 Clean third-party DBs (V25)')
    tp16 = J67["fig6a_third_party_16"]
    rows = []
    for src, v in tp16.items():
        rows.append([src, 0 if v["provenance"] == "seen_6_libs" else 1, v["n_curves"], v["r2_0p"], v["r2_1p"], v["r2_2p"]])
    t = pd.DataFrame(rows, columns=['source', 'is_new', 'curves', '0p', '1p', '2p']).sort_values(['is_new', 'curves'], ascending=[True, False]).reset_index(drop=True)
    y = np.arange(len(t)); vals = t[['0p', '1p', '2p']].to_numpy()
    signal = np.where(np.isfinite(vals), np.where(vals < 0, -np.log1p(abs(vals)), vals), np.nan)
    norm = TwoSlopeNorm(vmin=-2.1, vcenter=0, vmax=1)
    lbls = np.array([[f'{v:.3f}' if np.isfinite(v) else '–' for v in r] for r in vals])
    cell_grid(ax, signal, CMAP, norm, lbls, 6.6)
    names = [str(src).split('_Z')[0].split('_Dryad')[0].replace('Extended MRL', 'Ext.').replace('_2025', '').replace('This Work', 'TW') for src in t.source]
    ax.set_yticks(y, names, fontsize=6.3); ax.set_xticks([0, 1, 2, 3.45], ['0p', '1p', '2p', 'Curves']); ax.set_xlim(-.5, 4.55)
    ax.axhline(5.5, color=INK, lw=1.2, ls='--')
    ax.barh(y, np.log10(t.curves) * .51, left=2.65, height=.61, color=[BLUE if x == 0 else CORAL for x in t.is_new])
    for j, n in enumerate(t.curves):
        ax.text(2.73 + .51 * np.log10(n), j, str(n), va='center', fontsize=6.4)
        rmax = np.nanmax(vals[j])
        for col in np.flatnonzero(np.isfinite(vals[j]) & np.isclose(vals[j], rmax)):
            ax.plot(col, j + .355, marker='_', color=INK, ms=10, mew=.85)
    label(ax, 'V25 R²Δ (top 6: train libs; bottom 10: new)')

    # b, c: Representative third-party & Tetrahedrite trajectories with V25 0/1/2p
    def example_v25(ax, letter, head, src_sub):
        title(ax, letter, head)
        sub = d_tp[d_tp["source"].str.contains(src_sub, case=False, regex=False)]
        grps = [g.sort_values("T") for _, g in sub.groupby("curve") if len(g) >= 7]
        if not grps: grps = [g.sort_values("T") for _, g in sub.groupby("curve") if len(g) >= 5]
        grps.sort(key=lambda g: g["err"].median()); g = grps[len(grps) // 2]
        x = g["T"].to_numpy(); y_v = np.exp(g["truth"].to_numpy()); base = g["pred"].to_numpy()
        ax.plot(x, y_v, 'o-', ms=3, lw=1, c=INK, label='Experiment')
        for k, col in enumerate([BLUE, ORANGE, RED]):
            if k == 0:
                pr_y = base; mask = np.ones(len(x), bool)
            else:
                pr = sorted(frac_slots(np.arange(len(x)), [0.80] if k == 1 else [0.50, 0.80]))
                mask = np.ones(len(x), bool); mask[pr] = False
                pr_y = update_curve_residuals(float(g["T1"].iloc[0]), x, base, g["truth"].to_numpy(), pr, mode="mix")
            ax.plot(x, np.exp(pr_y), ls='--' if k == 0 else '-', color=col, lw=1.3, label=(f'{k} probe' if k == 1 else f'{k} probes'))
            if not mask.all(): ax.scatter(x[~mask], y_v[~mask], c=col, marker='x', s=36, zorder=4)
        ax.fill_between(x, np.exp(base - g["ci90_hw"].to_numpy()), np.exp(base + g["ci90_hw"].to_numpy()), color=SKY, alpha=.27, label='0p 90% CI')
        label(ax, 'Temperature (K)', KAP); ax.legend(fontsize=6.2, loc='best')

    example_v25(A[1], 'b', 'Representative third-party (V25)', 'teMatDb')
    example_v25(A[2], 'c', 'Complex tetrahedrite (V25)', 'Tetrahedrite')

    # d: Half-probe portfolio replay (V25)
    ax = A[3]; title(ax, 'd', 'Half-probe portfolio replay (V25)')
    act = J67["fig6def_active_acquisition"]
    order = [("oot_strict_clean", "Unseen"), ("external_clean", "External"), ("third_party_16_clean", "3rd party"), ("new_10_dbs_clean", "10 New")]
    x_pos = np.arange(len(order)); w = 0.25
    for pi, (pkey, plbl, col) in enumerate([("low_kappa_prior", "High-κ prior", ORANGE), ("pure_uq", "Pure V25 UQ", NAVY), ("uq_plus_risk", "UQ + risk", RED)]):
        vals_r = [100.0 * (1.0 - act[ck]["B05"][pkey]["RMSE"] / act[ck]["B05"]["random_mean"]["RMSE"]) for ck, _ in order]
        ax.bar(x_pos + (pi - 1) * w, vals_r, w * 0.94, color=col, label=plbl, edgecolor='white', lw=0.4)
        if pkey == "uq_plus_risk":
            for j, vr in enumerate(vals_r):
                ax.text(x_pos[j] + w, vr + 1.8, f'{vr:.1f}%', ha='center', fontsize=6.6, color=RED)
    ax.axhline(0, c=INK, lw=.7); ax.set_xticks(x_pos, [o[1] for o in order], fontsize=7)
    ax.set_ylim(-5, 62); label(ax, None, 'RMSE reduction vs random (%)'); ax.legend(loc='upper right', ncols=2, fontsize=6.0)

    # e: Error-tail P95 APE reduction (V25 bar comparison across cohorts)
    ax = A[4]; title(ax, 'e', 'Tail P95 APE reduction (B=0.5)')
    p95_rand = [act[ck]["B05"]["random_mean"]["P95_APE"] for ck, _ in order]
    p95_uq = [act[ck]["B05"]["pure_uq"]["P95_APE"] for ck, _ in order]
    w2 = 0.35
    ax.bar(x_pos - w2 / 2, p95_rand, w2, color=BLUE, label='Random', edgecolor='white', lw=.4)
    ax.bar(x_pos + w2 / 2, p95_uq, w2, color=RED, label='V25 UQ', edgecolor='white', lw=.4)
    for j in range(len(order)):
        ax.text(x_pos[j] - w2 / 2, p95_rand[j] + 1.2, f'{p95_rand[j]:.1f}', ha='center', fontsize=6.5, color=NAVY)
        ax.text(x_pos[j] + w2 / 2, p95_uq[j] + 1.2, f'{p95_uq[j]:.1f}', ha='center', fontsize=6.5, color=RED)
    ax.set_xticks(x_pos, [o[1] for o in order], fontsize=7); ax.set_ylim(0, 64)
    label(ax, None, '95th-percentile APE (%)'); ax.legend(loc='upper left', ncols=2, fontsize=6.6)

    # f: Equal one-probe budget B=1.0 (V25)
    ax = A[5]; title(ax, 'f', 'Equal one-probe budget (B=1.0)')
    for j, (ck, clbl) in enumerate(order):
        u_r2 = act[ck]["B10"]["uniform_1pt"]["R2_delta"]
        a_r2 = act[ck]["B10"]["adaptive_210"]["R2_delta"]
        ax.plot([u_r2, a_r2], [j, j], lw=2.2, color=SKY)
        ax.plot(u_r2, j, 'o', ms=7, c=NAVY, label='Uniform 1p' if j == 0 else None)
        ax.plot(a_r2, j, 'D', ms=6, c=RED, label='Adaptive 2/1/0' if j == 0 else None)
        ax.text(0.5 * (u_r2 + a_r2), j - .24, f'Δ {a_r2 - u_r2:+.3f}', ha='center', fontsize=7.5, color=RED if a_r2 > u_r2 else NAVY)
    ax.set_xlim(.77, .99); ax.set_yticks(range(len(order)), [o[1] for o in order], fontsize=7); ax.set_ylim(len(order) - .4, -1.0)
    label(ax, R2); ax.legend(loc='upper left', ncols=2, fontsize=6.6)

    # g: V25 LFA-467 transfer progression
    ax = A[6]; title(ax, 'g', 'LFA-467 transfer (V25)')
    lfa = J67["fig6gh_lfa_transfer"]
    vals_l = [lfa["zero_shot"]["R2_delta"], lfa["loao_residual_cal"]["R2_delta"], lfa["one_probe"]["R2_delta"], lfa["two_probe"]["R2_delta"]]
    cnts_l = [642, 642, lfa["one_probe"]["n_points"], lfa["two_probe"]["n_points"]]
    xl = np.arange(4)
    ax.bar(xl, vals_l, color=[NAVY, BLUE, ORANGE, RED], width=.63)
    for j, v in enumerate(vals_l): ax.text(j, v + .026, f'{v:.3f}', ha='center', fontsize=8)
    ax.set_xticks(xl, ['Zero-shot', 'LOAO cal.', '1 probe', '2 probes'], rotation=24, ha='right')
    ax.set_ylim(0, 1.38); ax.set_yticks([0, .25, .5, .75, 1]); ax.set_ylabel(R2)
    strip = ax.inset_axes([0, .805, 1, .19]); strip.set_xlim(ax.get_xlim())
    strip.plot(xl, cnts_l, 'o-', lw=1.1, color=NAVY, ms=3); strip.fill_between(xl, cnts_l, 0, color=SKY, alpha=.38)
    for j, n in enumerate(cnts_l): strip.text(j, n + 60, str(n), fontsize=7, ha='center')
    strip.set_ylim(0, 950); strip.set_xticks([]); strip.set_yticks([]); strip.set_ylabel('Points', fontsize=7.5); strip.spines[['top', 'right']].set_visible(False)

    # h: V25 LFA-467 chronological 2023+ & LOAO summary
    ax = A[7]; title(ax, 'h', 'LFA-467 drift & LOAO stability')
    # Compare chronological 2023+ zero-shot (PureSlope vs V25) + 2p LOAO jackknife range.
    # The earlier V21 prototype is intentionally omitted from this V25-only release.
    l23 = JMAIN["zero_shot"]["local_2023plus"]
    cats = ["PureSlope\n2023+", "V25\n2023+", "V25 All\n0p", "V25 JK\n2p"]
    v_h = [l23["pure_slope_v21"]["R2"], l23["v25_full"]["R2"], lfa["zero_shot"]["R2_delta"], lfa["jackknife_2p"]["mean"]]
    c_h = [SKY, RED, BLUE, NAVY]
    ax.bar(range(4), v_h, color=c_h, width=.62, edgecolor='white', lw=.5)
    ax.axhline(0, c=INK, lw=.8)
    for j, v in enumerate(v_h):
        ax.text(j, v + (0.03 if v >= 0 else -0.08), f'{v:+.3f}' if j < 2 else f'{v:.3f}', ha='center', fontsize=6.8, color=RED if j == 1 else INK)
    ax.set_xticks(range(4), cats, fontsize=6.5); ax.set_ylim(-0.36, 1.12); label(ax, None, R2)
    txt(ax, f'30-archive JK 2p:\n[{lfa["jackknife_2p"]["min"]:.4f}, {lfa["jackknife_2p"]["max"]:.4f}]', .04, .95)

    # i: Local experimental traces (unchanged raw LFA-467)
    ax = A[8]; title(ax, 'i', 'Local experimental traces')
    anchors = np.load(DATA / 'local_modules.npz')
    for k, g in d_loc.groupby('curve'):
        x = np.r_[anchors['anchors'][k], g['T']]
        y = np.r_[anchors['measured'][k], g['truth']]
        c = CMAP(np.clip(.5 + (y[-1] - y[1]), 0, 1))
        ax.plot(x, np.exp(y), '.-', ms=2.8, lw=.75, color=c, alpha=.75)
    ax.set_yscale('log'); ax.set_ylim(top=1300)
    label(ax, 'Temperature (K)', 'Measured diffusivity (mm² s⁻¹)'); txt(ax, '160 series · 962 readings')
    for ax in A: axes(ax)
    finish(f, 6)


def main():
    if not (OUT / "Fig1.pdf").exists(): fig1()
    if not (OUT / "Fig2.pdf").exists(): fig2()
    fig3()
    fig4()
    fig5()
    fig6()
    # Frozen figure PDFs live under outputs/figures; no manuscript tree is
    # modified by this release.
    print("Wrote V25 Figs 1-6 to", OUT, flush=True)


if __name__ == "__main__":
    main()
