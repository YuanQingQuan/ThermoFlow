"""Regenerate the figure set used by the manuscript.

Two classes of artifact live here:

* **generated** - the six data figures are re-rendered from the frozen results
  by ``code/v25/redraw_v25_figures_enhanced.py`` and the four scripts in
  ``code/v25/figure_pipeline``.  When ``manuscript/`` is present they are
  pixel-compared with the submitted PDFs and the run fails on any difference.
* **artwork** - ``Fig1_ThermoFlow.pdf``, ``Fig4_Atlas.pdf`` and
  ``Fig7_Theory_Blind.pdf`` are vector layouts composed outside the analysis
  code.  They are copied from ``manuscript/`` unchanged when it is present;
  packages without the manuscript skip this step.
"""

from __future__ import annotations

import shutil
import subprocess
import sys

import pymupdf

from . import config

FIG_DIR = config.OUTPUTS / "figures"
STAGE = FIG_DIR / "_staging"
MANUSCRIPT_FIGS = FIG_DIR / "manuscript"

# stage file -> filename used by the manuscript sources
GENERATED = {
    "Fig2.pdf": "Fig2.pdf",
    "Fig4.pdf": "Fig4.pdf",
    "Fig6.pdf": "Fig6.pdf",
    "Fig_NE_Thermoelectric_Screening.pdf": "Fig_NE_Thermoelectric_Screening.pdf",
    "FigS1.pdf": "FigS1_ThermoFlow_Audit.pdf",
    "FigS2.pdf": "FigS2_Ablation_Noise.pdf",
    "FigS3.pdf": "FigS3_Active_Conformal_DOA.pdf",
}

ARTWORK = ("Fig1_ThermoFlow.pdf", "Fig4_Atlas.pdf", "Fig7_Theory_Blind.pdf")


def _run(script, *args: str) -> None:
    subprocess.run([sys.executable, str(script), *args], check=True, cwd=config.ROOT / "code")


def _pixels(path):
    doc = pymupdf.open(path)
    page = doc[0]
    pix = page.get_pixmap(dpi=60, colorspace=pymupdf.csRGB)
    return pix.samples, pix.width, pix.height


def compare(generated, submitted) -> None:
    """Raise unless the two PDFs render to identical pixels."""
    a, wa, ha = _pixels(generated)
    b, wb, hb = _pixels(submitted)
    if (wa, ha) != (wb, hb) or a != b:
        raise AssertionError(f"figure mismatch: {generated} != {submitted}")


def main(argv=None) -> None:
    STAGE.mkdir(parents=True, exist_ok=True)
    MANUSCRIPT_FIGS.mkdir(parents=True, exist_ok=True)

    # Base rendering.  Fig5 is used verbatim as fig. S4; the other base panels
    # are the data reference behind the two artwork layouts.
    _run(config.ROOT / "code" / "v25" / "redraw_v25_figures_enhanced.py")

    pipeline = config.ROOT / "code" / "v25" / "figure_pipeline"
    _run(pipeline / "build_expanded.py", "4", "6", "2")
    _run(pipeline / "NE_expanded.py")
    _run(pipeline / "S1.py")
    _run(pipeline / "SI.py")

    for src, dst in GENERATED.items():
        shutil.copy2(STAGE / src, MANUSCRIPT_FIGS / dst)
    shutil.copy2(FIG_DIR / "Fig5.pdf", MANUSCRIPT_FIGS / "Fig5.pdf")
    manuscript = config.ROOT / "manuscript"
    if manuscript.exists():
        for name in ARTWORK:
            shutil.copy2(manuscript / name, MANUSCRIPT_FIGS / name)
        for dst in (*GENERATED.values(), "Fig5.pdf"):
            compare(MANUSCRIPT_FIGS / dst, manuscript / dst)
        print(f"figures: {len(GENERATED) + 4} files in {MANUSCRIPT_FIGS}; "
              f"{len(GENERATED) + 1} generated, {len(ARTWORK)} submitted artwork")
    else:
        print(f"figures: {len(GENERATED) + 1} generated files in {MANUSCRIPT_FIGS}; "
              "manuscript/ not included, pixel comparison skipped")


if __name__ == "__main__":
    main()
