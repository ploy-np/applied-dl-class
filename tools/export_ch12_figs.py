"""Export the book's Chapter 12 matplotlib figures as SVG for the slides.

Reuses mybook/shared/figures-src/ch12_figures.py unchanged: only the output folder and
the file format are redirected. Needs mybook/shared/code/_cache/ch12_retrieval.json and
ch12_agent.json (written by ch12_retrieval.py and ch12_agent.py).
Run:  ~/.venvs/dlbook/bin/python tools/export_ch12_figs.py   (from applied-dl-class/)
"""
import importlib.util
import sys
from pathlib import Path

import matplotlib
import matplotlib.figure

SITE = Path(__file__).resolve().parents[1]
BOOK = SITE.parent / "mybook" / "shared"
OUT = SITE / "assets" / "fig" / "ch12"
OUT.mkdir(parents=True, exist_ok=True)

_save = matplotlib.figure.Figure.savefig
def _svg(self, fname, *a, **k):
    p = OUT / (Path(fname).stem + ".svg")
    k.pop("format", None)
    print("->", p.relative_to(SITE))
    return _save(self, p, *a, format="svg", **k)
matplotlib.figure.Figure.savefig = _svg
matplotlib.rcParams["svg.fonttype"] = "path"   # text as outlines: <img> SVGs cannot use web fonts

src = BOOK / "figures-src" / "ch12_figures.py"
spec = importlib.util.spec_from_file_location("ch12_figures", src)
mod = importlib.util.module_from_spec(spec)
sys.argv = [str(src)]
spec.loader.exec_module(mod)
for name in ["fig_chunking", "fig_compound"]:
    getattr(mod, name)()
