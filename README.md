# 2301458 Applied Deep Learning: course site

HTML slides with live demos that run in the browser. The site is hosted with GitHub Pages and styled to match the Chula Beamer theme (`chulatheme-lecture.sty`). The slides follow the course book (`../mybook`, English edition), with one chapter per 2–2.5 h lecture.

```
index.html                  course homepage: about, chapter cards, code & labs, keys
ch01-foundations.html       Chapter 1 slides
ch02-neural-networks.html   Chapter 2 slides
ch03-training-practice.html Chapter 3 slides
chapter-template.html       copy this to start a new chapter
assets/css/theme.css        the ONE shared theme (colours, layouts, components, demos)
assets/js/slides.js         slide engine (navigation, steps, footer, dividers, timers)
assets/js/math.js           KaTeX set-up + the book's notation macros (\vx, \vw, \mX, \T, \norm …)
assets/js/demos.js          live demos (the full list is at the top of the file)
assets/js/icons.js          shared line icons:  <i data-icon="code"></i>
assets/vendor/katex/        KaTeX 0.16.22 (MIT licence), stored here so slides work offline
assets/fig/chNN/            figures exported as SVG from the book's figure scripts
code/chNN/                  the book's runnable scripts for each chapter
pdf/                        ready-made PDFs for students
tools/export_ch01_figs.py   re-exports the Chapter 1 book figures as SVG
tools/export_ch02_figs.py   re-exports the Chapter 2 book figures as SVG
tools/export_ch03_figs.py   re-exports the Chapter 3 book figures as SVG
make-pdf.sh                 rebuilds the PDFs with headless Chrome
```

The site is derived from the SUIC-IT site (`../../SUIC-IT/htm-it-class`) and shares its engine and theme. Additions: maths, figures, code listings, demos and the Design Card.

## Present
Open a chapter, press **F** for fullscreen, then use these keys:

| Key | Action |
|---|---|
| → or Space | next step |
| ← | previous step |
| O | overview of all slides |
| N | speaker notes (timing per part, demo scripts, exercise answers) |
| P | print or save as PDF |
| H | back to the course homepage |

To link straight to a slide, add `#12` to the end of the URL. Arrow keys inside a demo's slider move the slider, not the slide.

## Add a chapter
1. Copy `chapter-template.html` to `chNN-short-name.html`. Change the `<title>`, `data-footer` and `data-pdf`.
2. Write the slides from `../mybook/en/chapters/chNN-*.tex` using the shared classes. Don't add per-chapter CSS, so every chapter stays consistent.
   - **Pacing:** 2–2.5 h. Put `~N min` in each slide's notes and the total on the title slide. Add a `Break` slide (`class="slide plain"`) halfway.
   - **Slides:** each slide is `<section class="slide">`. A section divider is `<section class="slide divider" data-title="…">`; its roadmap is generated automatically.
   - **Step-by-step reveal:** add `class="fragment"` to an element. Add `data-step="n"` to group elements into the same step.
   - **Maths:** `\( … \)` inline and `\[ … \]` display (dollar signs are left alone). Book macros such as `\vx`, `\mX`, `\T`, `\norm{}`, `\dataterm{}`, `\regterm{}` and `\hero{}` are defined in `assets/js/math.js`; add new ones there. In a macro, write colours without `#` (e.g. `\color{E0006C}`).
   - **Derivations:** `.derive` grid, with each row as a pair of cells: maths, then `<div class="why">reason</div>`. Give both cells the same `data-step`.
   - **Building blocks:** `cols`, `card`, `block` (with `alert`, `example` or `info`), `eq`, `design-card`, `pill`, `node`, `flow`, `arrow`, `think`, `poll` with `options` (mark the answer `li.correct.fragment`), `timer`, `steps`, `exlist` (exercises), `xline` and `cline` (pitfall lines), `pre.code` (code listings), `figure.fig` (figures).
3. **Figures:** copy `tools/export_ch01_figs.py` to `tools/export_chNN_figs.py`, point it at the chapter's `figures-src/chNN_figures.py` and its figure functions, and run it with the book's Python environment (`~/.venvs/dlbook/bin/python`). Text is exported as outlines, so the SVGs look the same everywhere. Redraw TikZ figures as HTML/inline SVG.
4. **Demos:** `<div class="demo" data-demo="NAME" data-…>`; the options are listed at the top of `assets/js/demos.js`. To add a new demo, add a `builders.NAME = function (d) { … return draw; }` there.
5. **Code:** copy the chapter's runnable scripts from `../mybook/shared/code/` into `code/chNN/`. Leave out internal `*_check_numbers.py` files. Then add a `code-row` to the Code & labs section of `index.html`.
6. In `index.html`, change the chapter's card from `ch soon` to the available style, with links to the slides and the PDF.
7. Run `./make-pdf.sh chNN-short-name` to create the PDF. The PDF shows every step, and each demo in its starting state.

## Publish on GitHub Pages
```bash
cd applied-dl-class
git remote add origin https://github.com/ploy-np/applied-dl-class.git
git push -u origin main
```
On GitHub, go to **Settings → Pages → Build and deployment → Deploy from a branch → `main` / root**. The site will be at `https://ploy-np.github.io/applied-dl-class/`.
