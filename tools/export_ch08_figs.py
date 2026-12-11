"""Export the three result plots of Chapter 8 from the compiled book PDF as SVG.

The slides redraw the book's TikZ figures as inline SVG and replace the
explanatory matplotlib plots (sqrt(d_k), positional encoding) with live demos.
Only plots of our own experiments, which can't be redrawn from a formula, are copied:
  ch08-bottleneck.svg  copy task: GRU encoder-decoder with and without attention
  ch08-prepost.svg     6+6-layer date translator: Post-LN vs Pre-LN, with/without warmup
  ch08-attnmap.svg     cross-attention of the date translator (last layer, mean of heads)
Each is cropped (in PDF points) on the page whose caption starts with the key
below, so page renumbering in the book does not matter. Text stays as outlines,
so the SVGs look the same everywhere.
Rebuild the book first if those figures changed (mybook/en: latexmk main.tex).
Run:  python tools/export_ch08_figs.py   (from applied-dl-class/; needs pymupdf)
"""
from pathlib import Path

import pymupdf

SITE = Path(__file__).resolve().parents[1]
PDF = SITE.parent / "in-use" / "mybook" / "en" / "main.pdf"
OUT = SITE / "assets" / "fig" / "ch08"
OUT.mkdir(parents=True, exist_ok=True)

# name, caption key, crop box (x0, y0, x1, y1) in points on that page
FIGS = [
    ("ch08-bottleneck", "Copying a random string. (a)", (40, 111, 370, 251)),
    ("ch08-prepost", "Training loss of a 6+6-layer", (50, 44, 381, 183)),
    ("ch08-attnmap", "Cross-attention weights of the last decoder", (40, 282, 372, 445)),
]

src = pymupdf.open(PDF)
for name, key, box in FIGS:
    page = next(p for p in src if p.search_for(key))
    clip = pymupdf.Rect(box)
    one = pymupdf.open()
    dst_page = one.new_page(width=clip.width, height=clip.height)
    dst_page.show_pdf_page(dst_page.rect, src, page.number, clip=clip)
    dst = OUT / f"{name}.svg"
    dst.write_text(dst_page.get_svg_image(text_as_path=True), encoding="utf-8")
    print(f"-> {dst.relative_to(SITE)}  (book page {page.number + 1})")
