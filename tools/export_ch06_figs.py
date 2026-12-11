"""Export the two photo figures of Chapter 6 from the compiled book PDF.

The slides redraw the book's TikZ figures as inline SVG and replace its
matplotlib plots with live demos; only the two photo grids are copied:
  ch06-unet-results.png  Oxford-IIIT Pet masks: photo / truth / U-Net / no skips
  ch06-detect.png        cat and dog heads: COCO detector vs fine-tuned
Each is cropped at 300 dpi around the images on the page whose caption
starts with the key below, so page renumbering in the book does not matter.
Rebuild the book first if those figures changed (mybook/en: latexmk main.tex).
Run:  python tools/export_ch06_figs.py   (from applied-dl-class/; needs pymupdf)
"""
from pathlib import Path

import pymupdf

SITE = Path(__file__).resolve().parents[1]
PDF = SITE.parent / "in-use" / "mybook" / "en" / "main.pdf"
OUT = SITE / "assets" / "fig" / "ch06"
OUT.mkdir(parents=True, exist_ok=True)

# name, caption key, extra margin (left, top, right, bottom) in points for the row/column labels
FIGS = [
    ("ch06-unet-results", "Three test photos", (4, 16, 4, 3)),
    ("ch06-detect", "Four test photos", (26, 4, 4, 3)),
]

doc = pymupdf.open(PDF)
for name, key, (ml, mt, mr, mb) in FIGS:
    page = next(p for p in doc if p.search_for(key) and p.get_image_info())
    boxes = [pymupdf.Rect(i["bbox"]) for i in page.get_image_info()]
    r = boxes[0]
    for b in boxes[1:]:
        r |= b
    clip = pymupdf.Rect(r.x0 - ml, r.y0 - mt, r.x1 + mr, r.y1 + mb)
    dst = OUT / f"{name}.png"
    page.get_pixmap(clip=clip, dpi=300).save(dst)
    print(f"-> {dst.relative_to(SITE)}  (book page {page.number + 1})")
