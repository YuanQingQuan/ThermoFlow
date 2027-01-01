"""Draw V25 Fig1a_Architecture (.png, .pdf, .svg, .pptx) from the locked V25 model and local bundle.

Preserves the exact publication styling and layout of the original architecture diagram
while updating every data tile and label to match PhysBasisOp-V25:
  - 10 zero-anchored bounded physical bases (rank 9 at high T)
  - 642 x 97 scale-invariant tree input features
  - 10 basis coefficients, 2 neural paths (basis + slope), 9 tree regressors
  - 4 alpha expert weights (wa4 = [0.1979, 0.1381, 0.4501, 0.2139], 33.6% basis+slope)
  - Smooth anchor gate tanh(|Delta ln T|/0.015) with exact anchor Delta(T1) = 0
  - OOD-modulated 90% conformal interval and strict two-probe PCHIP+GP residual update
"""
from __future__ import annotations

import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle, FancyBboxPatch, Polygon, Rectangle
import numpy as np
import pandas as pd
try:
    from pptx import Presentation
    from pptx.dml.color import RGBColor
    from pptx.enum.dml import MSO_LINE_DASH_STYLE
    from pptx.enum.shapes import MSO_AUTO_SHAPE_TYPE, MSO_CONNECTOR
    from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
    from pptx.util import Inches, Pt
    HAS_PPTX = True
except ImportError:
    HAS_PPTX = False

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "code"), str(ROOT / "code/v25")]

import train_v25_final  # noqa: F401,E402
from train_v25_final import BASIS_V25_NAMES, _build_tree_feats, phys_basis_v25  # noqa: E402
from v25_finalize_and_benchmark import explain_v25_gated, frac_slots, smooth_gate  # noqa: E402
from run_v25_figs2_to_5 import update_curve_residuals  # noqa: E402
from pulse_therm.learning.evaluate_curve_study import local_reference  # noqa: E402
from pulse_therm.learning.evaluate_transport_v23 import thermal  # noqa: E402

OUT = ROOT / "assets" / "figure_data"
ASSETS = OUT / "module_views_v25"
ASSETS.mkdir(parents=True, exist_ok=True)

W, H = 18.0, 9.5
BLUE, SKY, PALE, ORANGE, RED, CORAL = "#4573b4", "#acd2e5", "#fef9b7", "#fcb777", "#d7312d", "#f2724d"
INK, GRAY, WHITE = "#24262b", "#677889", "#ffffff"
COLORS = [BLUE, "#6090c1", ORANGE, RED]
CMAP = LinearSegmentedColormap.from_list("card", [BLUE, SKY, PALE, ORANGE, RED])

plt.rcParams.update({
    "font.family": "Palatino Linotype",
    "font.weight": "normal",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

fig, ax = plt.subplots(figsize=(W, H))
fig.subplots_adjust(0, 0, 1, 1)
ax.set(xlim=(0, W), ylim=(H, 0), aspect="equal")
ax.axis("off")

if HAS_PPTX:
    prs = Presentation()
    prs.slide_width = Inches(W)
    prs.slide_height = Inches(H)
    slide = prs.slides.add_slide(prs.slide_layouts[6])
else:
    prs = None
    slide = None


def rgb(color: str):
    return RGBColor.from_string(color.strip("#").upper())


def text(x, y, w, h, s, size=14, c=INK, align="center"):
    ax.text(x + w / 2 if align == "center" else x + 0.06, y + h / 2, s,
            ha=align, va="center", fontsize=size, color=c)
    if not HAS_PPTX:
        return
    p = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = p.text_frame
    tf.clear()
    tf.margin_left = Inches(0.035)
    tf.margin_right = Inches(0.035)
    tf.margin_top = tf.margin_bottom = Inches(0)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    for i, ln in enumerate(s.split("\n")):
        pp = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        pp.alignment = PP_ALIGN.CENTER if align == "center" else PP_ALIGN.LEFT
        pp.space_after = Pt(0)
        rr = pp.add_run()
        rr.text = ln
        rr.font.name = "Palatino Linotype"
        rr.font.size = Pt(size)
        rr.font.bold = False
        rr.font.color.rgb = rgb(c)


def line(x1, y1, x2, y2, c=BLUE, lw=1.5):
    ax.plot([x1, x2], [y1, y2], color=c, lw=lw, solid_capstyle="round")
    if not HAS_PPTX:
        return
    p = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    p.line.color.rgb = rgb(c)
    p.line.width = Pt(lw)


def poly(points, fill, edge, lw=0.6):
    ax.add_patch(Polygon(points, closed=True, fc=fill, ec=edge, lw=lw))
    if not HAS_PPTX:
        return
    b = slide.shapes.build_freeform(Inches(points[0][0]), Inches(points[0][1]))
    b.add_line_segments([(Inches(x), Inches(y)) for x, y in points[1:]], close=True)
    s = b.convert_to_shape()
    s.fill.solid()
    s.fill.fore_color.rgb = rgb(fill)
    s.line.color.rgb = rgb(edge)
    s.line.width = Pt(lw)


def dot(x, y, r, c):
    ax.add_patch(Circle((x, y), r, fc=c, ec=WHITE, lw=0.4))
    if not HAS_PPTX:
        return
    s = slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.OVAL, Inches(x - r), Inches(y - r), Inches(r * 2), Inches(r * 2))
    s.fill.solid()
    s.fill.fore_color.rgb = rgb(c)
    s.line.color.rgb = rgb(WHITE)
    s.line.width = Pt(0.4)


def arrow(x1, y1, x2, y2, c=BLUE, lw=1.8):
    line(x1, y1, x2, y2, c, lw)
    v = np.array([x2 - x1, y2 - y1], dtype=float)
    v = v / np.linalg.norm(v)
    o = np.array([-v[1], v[0]])
    tip = np.array([x2, y2], dtype=float)
    poly([tuple(tip), tuple(tip - v * 0.16 + o * 0.07), tuple(tip - v * 0.16 - o * 0.07)], c, c)


def frame(x, y, w, h, label, c):
    ax.add_patch(Rectangle((x, y), w, h, fill=False, edgecolor=c, ls=(0, (5, 4)), lw=1))
    if HAS_PPTX:
        p = slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
        p.fill.background()
        p.line.color.rgb = rgb(c)
        p.line.width = Pt(1)
        p.line.dash_style = MSO_LINE_DASH_STYLE.DASH
    text(x + 0.06, y + 0.055, w - 0.12, 0.33, label, 17, c)


def picture(path: Path, x, y, w, h):
    ax.imshow(plt.imread(path), extent=(x, x + w, y + h, y), aspect="auto", zorder=1)
    if HAS_PPTX:
        slide.shapes.add_picture(str(path), Inches(x), Inches(y), Inches(w), Inches(h))


def tile(name, x, y, w, h, draw, mesh=False):
    f = plt.figure(figsize=(w, h))
    a = f.add_axes([0, 0, 1, 1], projection="3d" if mesh else None)
    a.set_axis_off()
    draw(a)
    path = ASSETS / f"{name}.png"
    f.savefig(path, dpi=300, transparent=True)
    plt.close(f)
    picture(path, x, y, w, h)


def main():
    ck = joblib.load(ROOT / "models" / "v25_locked.joblib")
    model = ck["model"]
    wa4 = np.asarray(ck["wa4"], dtype=float)

    tasks, _ = local_reference()
    th = thermal(tasks)
    out = explain_v25_gated(model, th, ck["wk"], ck["wa4"], ck["ood_model"],
                            ck["ood_s0"], ck["cp_gamma"], ck["cp_q90"])
    cur = model._raw_experts(th)
    B_all = cur["B"]
    X_inv, _ = _build_tree_feats(th, model.cp_bridge, B_all)
    gate_vals = smooth_gate(cur["st"]["dlnT_1q"])

    # Extract 4 alpha scale-invariant experts [slope, cat, lgb_inv, xgb_inv]
    experts_all = np.column_stack([cur["dy_s"], gate_vals * cur["dy_cat"], gate_vals * cur["dy_li"], gate_vals * cur["dy_xi"]])
    raw_tree = cur["dy_li"]

    local = pd.read_parquet(ROOT / "data" / "probes_v25" / "v25_points_local_all.parquet")
    # Pick curve 153 (10 query points) for the detailed right-hand illustration
    r = local.query("curve == 153").sort_values("T")
    ix = r.index.to_numpy()
    t = r["T"].to_numpy()
    t1 = float(r["T1"].iloc[0])
    y1 = float(r["y1"].iloc[0])
    truth = r["truth"].to_numpy()
    base = r["pred"].to_numpy()
    hw = r["ci90_hw"].to_numpy()

    p_slots = frac_slots(np.arange(len(t)), (0.50, 0.80))
    pred2 = update_curve_residuals(t1, t, base, truth, list(p_slots), mode="mix")
    is_probe = np.zeros(len(t), dtype=bool)
    is_probe[list(p_slots)] = True

    b_cols = [f"b_{n}" for n in BASIS_V25_NAMES]
    c_cols = [f"c_{n}" for n in BASIS_V25_NAMES]
    b_mat = r[b_cols].to_numpy()
    c_mat = r[c_cols].to_numpy()
    cp_col = local["b_debye_cp"].to_numpy()

    features = X_inv.astype(float)
    features = (features - features.mean(0)) / (features.std(0) + 1e-6)
    e = experts_all[ix]

    def surface(a, z):
        yy, xx = np.indices(z.shape)
        lim = max(abs(z).max(), 1e-8)
        a.plot_surface(xx, yy, z, cmap=CMAP, vmin=-lim, vmax=lim, edgecolor="#425b7540", linewidth=0.28)
        a.contourf(xx, yy, z, zdir="z", offset=-lim * 1.55, cmap=CMAP, levels=20, vmin=-lim, vmax=lim)
        a.set_zlim(-lim * 1.55, lim)
        a.set_box_aspect((1.55, 1, 0.78), zoom=1.3)
        a.view_init(29, -53)

    def family(a, values):
        for j, v in enumerate(values.T):
            a.plot(t, v, "o-", lw=1.35, ms=2.3, c=CMAP(j / max(1, values.shape[1] - 1)))
        a.axhline(0, color=GRAY, lw=0.5, ls=":")

    def density(a, x, y):
        a.hexbin(x, y, gridsize=23, mincnt=1, cmap=CMAP, bins="log", linewidths=0.1)

    def atlas(a):
        for _, grp in local.groupby("curve"):
            g = grp.sort_values("T")
            x = np.r_[g["T0"].iloc[0], g["T1"].iloc[0], g["T"].to_numpy()]
            y = np.r_[g["y0"].iloc[0], g["y1"].iloc[0], g["truth"].to_numpy()]
            a.plot(x, y - y[1], ".-", ms=1.7, lw=0.7, alpha=0.65, c=CMAP(np.clip(0.5 + (y[-1] - y[1]), 0, 1)))

    def curves(a, mode):
        if mode == "interval":
            a.fill_between(t, np.exp(base - hw), np.exp(base + hw), color=SKY, alpha=0.6)
        a.plot(t, np.exp(base), "--", lw=1.6, c=BLUE)
        if mode == "update":
            a.plot(t, np.exp(pred2), "-", c=RED, lw=2.2)
        a.plot(t, np.exp(truth), "o-", color=INK, ms=4, lw=0.8)
        if mode != "interval":
            a.scatter(t[is_probe], np.exp(truth[is_probe]), s=72, facecolor=ORANGE, edgecolor=RED, zorder=5)

    def heads(a):
        w_mat = np.tile(wa4, (len(ix), 1))
        bot = np.zeros(len(ix))
        for j in range(4):
            a.bar(np.arange(len(ix)), w_mat[:, j], bottom=bot, color=COLORS[j], width=0.91)
            bot += w_mat[:, j]

    def residuals(a):
        a.axhline(0, color=GRAY, lw=0.7)
        a.plot(t, truth - base, "o:", ms=3, c=BLUE)
        a.plot(t, pred2 - base, "-", lw=2, c=RED)
        a.scatter(t[is_probe], (truth - base)[is_probe], color=RED, s=35, zorder=5)

    def gate_plot(a):
        a.scatter(raw_tree, gate_vals * raw_tree, c=gate_vals, cmap=CMAP, s=8, alpha=0.85)
        lim = max(abs(raw_tree).max(), 0.2)
        a.plot([-lim, lim], [-lim, lim], ls="--", lw=0.7, c=GRAY)

    # Left column: Local experiment + Thermal response
    frame(0.12, 0.16, 3.08, 4.08, "Local experiment", RED)
    picture(OUT / "LFA467.jpg", 0.41, 0.69, 2.5, 2.08)
    text(0.19, 2.88, 2.94, 0.33, "NETZSCH LFA 467", 15, BLUE)
    text(0.19, 3.33, 2.94, 0.67, "Thermal diffusivity α\n160 series · 642 queries", 14)

    frame(0.12, 4.55, 3.08, 4.15, "Thermal response", BLUE)
    tile("atlas", 0.29, 5.12, 2.74, 1.47, atlas)
    text(0.17, 6.63, 2.98, 0.36, "Local Δln α versus T", 14)
    for i, x in enumerate([0.64, 1.35, 2.06, 2.77]):
        if i < 3:
            line(x, 7.48, x + 0.71, 7.48, GRAY, 1)
        dot(x, 7.48, 0.10, [BLUE, BLUE, ORANGE, RED][i])
        text(x - 0.32, 7.66, 0.64, 0.32, ["T₀", "T₁", "T", "T′"][i], 14)
    text(0.16, 8.12, 3.0, 0.34, "Cold anchors and queries", 14, BLUE)

    # Middle 3 rows
    rows = [
        (0.16, "I    Bounded physical basis manifold and cold-anchor features", BLUE),
        (3.07, "II    PhysBasisOp-V25 hybrid operator    ·    exact anchor Δ(T₁) = 0    ·    α / κ convex fusion", RED),
        (5.98, "III    Anchor gating, OOD-modulated uncertainty and risk", BLUE),
    ]
    for y, name, c in rows:
        frame(3.56, y, 10.87, 2.72, name, c)
    for y in [1.58, 4.49, 7.40]:
        for x in [5.54, 7.68, 9.82, 11.96]:
            if y == 4.49 and x >= 9.82:
                arrow(x, y, x + 0.30, y, INK, 1.25)
            else:
                text(x - 0.02, y - 0.18, 0.34, 0.36, "+", 16, GRAY)
    for y in [2.89, 5.80]:
        arrow(8.99, y, 8.99, y + 0.17, INK, 1.1)

    line(14.43, 7.40, 14.61, 7.40, INK, 1.2)
    line(14.61, 7.40, 14.61, 1.58, INK, 1.2)
    arrow(14.61, 1.58, 14.79, 1.58, INK, 1.2)
    arrow(3.20, 1.58, 3.55, 1.58, INK, 1.3)
    line(3.20, 6.60, 3.37, 6.60, BLUE, 1.2)
    arrow(3.37, 6.60, 3.37, 1.60, BLUE, 1.2)

    def cell(row, col, name, caption, draw, mesh=False):
        x = 3.68 + 2.14 * col
        y = rows[row][0]
        text(x - 0.07, y + 0.47, 2.01, 0.31, name, 13.5, INK)
        tile(f"stage{row}_{col}", x, y + 0.82, 1.85, 1.32, draw, mesh)
        text(x - 0.10, y + 2.23, 2.06, 0.31, caption, 12.2, rows[row][2])

    cell(0, 0, "Cold anchors", "ln α₁ versus ln α₀",
         lambda a: density(a, local["y0"].to_numpy(), local["y1"].to_numpy()))
    cell(0, 1, "Heat capacity", "Debye Δln Cp",
         lambda a: density(a, local["T"].to_numpy() - local["T1"].to_numpy(), cp_col))
    cell(0, 2, "Transport bases", "10 bases × 10 T",
         lambda a: family(a, b_mat))
    cell(0, 3, "Basis matrix", "B(T, mode) · rank 9",
         lambda a: surface(a, b_mat), True)
    cell(0, 4, "Input features", f"{features.shape[0]} × {features.shape[1]}",
         lambda a: a.imshow(features, aspect="auto", cmap=CMAP, vmin=-2, vmax=2, interpolation="nearest"))

    cell(1, 0, "Basis network", "10 coefficients",
         lambda a: a.imshow(c_mat.T, cmap=CMAP, vmin=-0.22, vmax=0.22, aspect="auto"))
    cell(1, 1, "Neural paths", "Basis net + slope net",
         lambda a: family(a, e[:, :2]))
    cell(1, 2, "Tree ensemble", "Cat · 4 LGB · 4 XGB",
         lambda a: family(a, e[:, 2:]))
    cell(1, 3, "Convex fusion", "4 α / 6 κ experts", heads)
    cell(1, 4, "Fused response", "33.6% α · 37.5% κ",
         lambda a: family(a, np.c_[(e * wa4[None, :]).sum(1), base - y1]))

    cell(2, 0, "Anchor gate", "tanh(|Δln T|/0.015)", gate_plot)
    cell(2, 1, "Expert spread", "Epistemic deviations",
         lambda a: surface(a, e - e.mean(1, keepdims=True)), True)
    cell(2, 2, "Interval width", "σ versus 90% hw",
         lambda a: density(a, local["ep_std"].to_numpy(), local["ci90_hw"].to_numpy()))
    cell(2, 3, "OOD score", "T versus residual OOD",
         lambda a: density(a, local["T"].to_numpy(), local["ood"].to_numpy()))
    cell(2, 4, "Conformal scale", "OOD-modulated hw",
         lambda a: density(a, local["ood"].to_numpy(), local["ci90_hw"].to_numpy()))

    # Right column: Probe update
    t_lo, t_hi = int(round(t.min())), int(round(t.max()))
    tp1, tp2 = int(round(t[p_slots[0]])), int(round(t[p_slots[1]]))
    frame(14.80, 0.16, 3.07, 8.54, "Probe update", RED)
    text(14.84, 0.64, 2.99, 0.35, f"LFA-467 · {t_lo}–{t_hi} K", 14)
    tile("prior", 14.99, 1.08, 2.69, 1.45, lambda a: curves(a, "interval"))
    text(14.85, 2.62, 2.97, 0.33, "Prior · 90% interval", 14, BLUE)
    arrow(16.33, 3.03, 16.33, 3.36, INK, 1.2)
    text(14.85, 3.43, 2.97, 0.31, f"{tp1} K and {tp2} K", 14)
    tile("correction", 14.99, 3.84, 2.69, 1.38, residuals)
    text(14.85, 5.31, 2.97, 0.32, "PCHIP+GP residual update", 13.5, RED)
    arrow(16.33, 5.73, 16.33, 6.06, INK, 1.2)
    tile("updated", 14.99, 6.16, 2.69, 1.46, lambda a: curves(a, "update"))
    text(14.85, 7.75, 2.97, 0.33, "Measured α · two probes", 14)
    text(14.85, 8.14, 2.97, 0.33, "Updated prediction", 14, RED)

    line(16.33, 8.72, 16.33, 9.04, RED, 1.4)
    line(16.33, 9.04, 1.64, 9.04, RED, 1.4)
    arrow(1.64, 9.04, 1.64, 8.72, RED, 1.4)
    text(3.10, 9.09, 11.80, 0.32,
         "Measurement replay   ·   select two temperature steps (50%/80%)   ·   anchor r(T₁) = 0   ·   score remaining steps",
         13, RED)

    fig.savefig(OUT / "Fig1a_Architecture.png", dpi=220)
    fig.savefig(OUT / "Fig1a_Architecture.pdf")
    fig.savefig(OUT / "Fig1a_Architecture.svg")
    if HAS_PPTX:
        for shape in slide.shapes:
            if shape.has_text_frame and shape.text:
                shape.text_frame.word_wrap = False
                shape.text_frame.auto_size = MSO_AUTO_SIZE.NONE
        prs.save(OUT / "Fig1a_Architecture.pptx")
    print(f"Wrote V25 Fig1a_Architecture (.png/.pdf/.svg{('/.pptx' if HAS_PPTX else '')}) to {OUT}")


if __name__ == "__main__":
    main()
