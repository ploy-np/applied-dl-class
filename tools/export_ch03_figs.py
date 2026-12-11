"""Export the book's Chapter 3 matplotlib figures as SVG for the slides.

Reuses mybook/shared/figures-src/ch03_figures.py unchanged: only the output
folder and the file format are redirected.
Run:  ~/.venvs/dlbook/bin/python tools/export_ch03_figs.py   (from applied-dl-class/)
"""
import importlib.util
import sys
from pathlib import Path

import matplotlib.figure

SITE = Path(__file__).resolve().parents[1]
SRC = SITE.parent / "mybook" / "shared" / "figures-src" / "ch03_figures.py"
OUT = SITE / "assets" / "fig" / "ch03"
OUT.mkdir(parents=True, exist_ok=True)

_save = matplotlib.figure.Figure.savefig
def _svg(self, fname, *a, **k):
    p = OUT / (Path(fname).stem + ".svg")
    k.pop("format", None)
    print("->", p.relative_to(SITE))
    return _save(self, p, *a, format="svg", **k)
matplotlib.figure.Figure.savefig = _svg

import matplotlib
matplotlib.rcParams["svg.fonttype"] = "path"   # text as outlines: <img> SVGs cannot use web fonts

spec = importlib.util.spec_from_file_location("ch03_figures", SRC)
mod = importlib.util.module_from_spec(spec)
sys.argv = [str(SRC)]
spec.loader.exec_module(mod)
mod.OUT = OUT
for name in ["fig_init_depth", "fig_momentum", "fig_schedules",
             "fig_grid_random", "fig_optimizers", "fig_curve_gallery"]:
    getattr(mod, name)()
