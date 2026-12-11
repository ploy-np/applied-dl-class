"""Export the book's Chapter 4 matplotlib figures as SVG for the slides.

Reuses mybook/shared/figures-src/ch04_figures.py and the Grad-CAM figure of
mybook/shared/code/ch04_gradcam.py unchanged: only the output folder and the
file format are redirected. Needs the trained CNN in mybook/shared/code/_cache/
(run ch04_cnn_fashionmnist.py first, about 5 minutes on a CPU).
Run:  ~/.venvs/dlbook/bin/python tools/export_ch04_figs.py   (from applied-dl-class/)
"""
import importlib.util
import runpy
import sys
from pathlib import Path

import matplotlib
import matplotlib.figure

SITE = Path(__file__).resolve().parents[1]
BOOK = SITE.parent / "mybook" / "shared"
OUT = SITE / "assets" / "fig" / "ch04"
OUT.mkdir(parents=True, exist_ok=True)

_save = matplotlib.figure.Figure.savefig
def _svg(self, fname, *a, **k):
    p = OUT / (Path(fname).stem + ".svg")
    k.pop("format", None)
    print("->", p.relative_to(SITE))
    return _save(self, p, *a, format="svg", **k)
matplotlib.figure.Figure.savefig = _svg
matplotlib.rcParams["svg.fonttype"] = "path"   # text as outlines: <img> SVGs cannot use web fonts

src = BOOK / "figures-src" / "ch04_figures.py"
spec = importlib.util.spec_from_file_location("ch04_figures", src)
mod = importlib.util.module_from_spec(spec)
sys.argv = [str(src)]
spec.loader.exec_module(mod)
for name in ["fig_edges", "fig_shift", "fig_filters"]:
    getattr(mod, name)()

# the Grad-CAM figure is drawn by the script's __main__ block
sys.argv = [str(BOOK / "code" / "ch04_gradcam.py")]
runpy.run_path(str(BOOK / "code" / "ch04_gradcam.py"), run_name="__main__")
