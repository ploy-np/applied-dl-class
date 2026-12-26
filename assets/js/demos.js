/* =========================================================================
   Live teaching demos shared by every chapter (no libraries).
   Put  <div class="demo" data-demo="NAME" data-…="…"></div>  on a slide and load
   this file before slides.js. Each demo draws its default state on load, so it
   also appears in the PDF / print version.

   NAME          what it shows                                  options (data-*)
   poly-fit      polynomial degree → over/underfitting          degree, ridge="1" (adds a λ slider), lambda
   gd            gradient descent on a 2-D loss contour         eta, standardise="1"
   threshold     threshold → confusion matrix, P/R/F1, ROC, PR  prevalence (0.5 | 0.1 | 0.01), t
   softmax       logits (+ temperature) → softmax → CE loss     logits="2,1,0.1", labels="a,b,c", true="1",
                                                                gdstep="1" (adds a gradient-step button), eta
   l1l2          L2 ball vs L1 ball: why L1 gives exact zeros   lambda
   conv          a 3×3 kernel sliding over a 6×6 image (Ch 4)   image (book|edge|flip|hedge|square), kernel (vertical|horizontal|sobel|blur|identity), pos
   conv-size     output size, parameters, MACs of a conv layer  n, f, p, s, cin, cout
   receptive     receptive field of stacked layers, in 1-D      preset (three|one7|ours|strided)
   shift         equivariance/invariance vs a dense unit        t (shift in pixels)
   gradcam       Grad-CAM in six steps on two 2×2 maps          head (gap|deep), step
   mlp-play      a small MLP trained live by backprop on 2-D    data (xor | circle | spiral), act (relu | tanh |
                 toy data: decision regions + hidden features   sigmoid | linear), layers (1 | 2), units, eta
   lr1d          gradient descent on L(w) = w²                  eta
   minibatch     full-batch vs mini-batch vs B = 1 paths        b (256 | 64 | 16 | 1), eta
   backprop      step through forward and backward passes of   eta
                 the Ch 2 scalar graph, then take a GD step
   --- Chapter 3 (code in the "Chapter 3 demos" block) ---
   init-depth    spread of z through 20 layers per init scheme  scheme (small | default | xavier | he | large), act (relu | tanh)
   batchnorm     one unit's batch → BN output; running stats    m (1 | 2 | 4 | 8), gamma, beta
   ema           momentum as a moving average; bias correction  beta, pattern (steady | zigzag | noisy | drift)
   optim         GD vs momentum vs Adam on an elongated bowl    eta, beta, adam
   dropout       random masks, inverted dropout, mask averages  p
   search        grid vs random search, uniform vs log scale    n (9 | 16 | 25)
   --- Chapter 6 (code in the "Chapter 6 helpers" block) ---
   iou           drag a predicted box: box formats, I, union, IoU  pred="x1,y1,x2,y2"
   anchor        offsets t from an anchor: encode / decode a box   (sliders t_x, t_y, t_w, t_h; presets)
   nms           greedy NMS step by step; NMS vs score threshold   set (book | crowd), nms, score, stage (0 | all)
   focal         focal-loss curves + who owns the total loss       gamma
   ap            ranked TP/FP list → PR curve, interpolation, AP   preset (dog | turn | lc | ex)
   dice          pixel counts → accuracy, IoU, Dice of a mask      object (big | small)
   --- Chapter 7 (code in the "Chapter 7 demos" block) ---
   bpe           byte-pair encoding, one merge per click;       corpus (book | ex), word (segmented live), merges
                 segments a new word with the merges so far
   tfidf         BoW, df, IDF, TF-IDF and cosine similarity     docs="text|text|text", idf (book | sk)
                 of editable reviews
   sgns          one SGNS gradient step on 2-D vectors          eta
                 (drag v_w, u_c, u_n)
   rnn-grad      (w·tanh')^n of a plain RNN vs f^n of the       w, gamma, f
                 LSTM cell path, log scale
   clip          norm clipping vs value clipping in 2-D         g="3,4", tau
   lstm-cell     one LSTM unit, one step: gates, c_t, h_t, f^n  preset (book | copy | erase | init)
   --- Chapter 8 (code in the "Chapter 8 demos" block) ---
   attn-lookup   attention as a soft dictionary lookup in 2-D:  beta
                 drag the query and keys; weights, context c
   attn-matrix   S = QKᵀ, ÷√d_k, mask, row softmax A, Z = AV;   preset (book | ex), scale (1 | 0),
                 editable Q, K, V; follow one row               mask (none | causal | pad)
   sqrtdk        softmax of 10 random scores vs d_k: largest    m (d_k = 2^m), scale (0 | 1), seed
                 weight and gradient size, with/without scale
   pe            sinusoidal positional encoding heatmap; dot    d (4 | 16 | 64 | 128), p, k
                 products depend only on the distance
   beam          greedy vs beam search with a length penalty    k (1–3), alpha, run="1"
                 on the toy decoder of exercise E6
   --- Chapter 5 (code in the "Chapter 5 demos" block) ---
   resgrad       gradient through L blocks: ∏F′ vs ∏(1 + F′)     fprime, depth, noise
   dwsep         standard vs depthwise-separable MACs, weights  preset (fig | real | ex | f5)
   augment       6 random augmentations; flags label changes    subject (bottle | glass | six | bee), rot, jitter, hue, crop, flip
   triplet       drag a, p, n: margin band, loss, one GD step   preset (book | hard | easy), m, eta
   --- Chapter 9 (code in the "Chapter 9 demos" block) ---
   graph-mats    walks counted by A^k (click a cell) and fᵀLf     k (1–4), f="1,0.5,1.5,1"
                 as a sum over edges, on the running graph
   gcn-layer     one layer on a chosen node: Â = A, A + I, mean,  mode (none | sum | mean | gcn | gat), renumber="1"
                 GCN or one GAT head; renumbering (equivariance)
   wl            1-WL colour refinement on two graphs; sum vs     pair (cyc | ps | run), rounds
                 mean aggregation and sum readout
   smoothing     repeated averaging P^k x: over-smoothing         k, op (mean | gcn | sum), x="1,0.5,1.5,1"
   transe        TransE / RotatE in 2-D with the margin loss       preset (e6a | e6b | symT | symR), norm (1 | 2)
   --- Chapter 10 (code in the "Chapter 10 demos" block) ---
   lm-loss       −ln p per token, NLL ℒ and perplexity of a      preset (book | stop | lc | ex1a | ex1b)
                 sentence; edit each p(true next | prefix)
   sampling      temperature → softmax → top-p nucleus →         preset (book | ex | week), temp, topp
                 renormalise; sample 1 or 100 tokens
   llm-size      N ≈ |V|d + 12Ld², memory to run (+ KV cache)    preset (gpt2 | e4 | llama | gpt3)
                 and to train with Adam, vs GPU sizes
   lora          W₀ + BA drawn to scale; trainable parameters     shape (sq | kv | db), r
                 per matrix and per model (DistilBERT, Llama)
   infonce       cosine matrix → softmax over rows / columns,    preset (book | e11 | eq | zs), tau
                 InfoNCE and CLIP loss, gradient p_ij/τ; zero-shot
   ========================================================================= */
(function () {
  "use strict";
  var PINK = "#E0006C", NAVY = "#1A2B4C", BLUE = "#6B83AC", MUTED = "#5F6368", LINE = "#E3E6EA",
      GREEN = "#34A853", PINKSOFT = "rgba(224,0,108,.12)";
  var FONT = '"Sarabun", "Helvetica Neue", Arial, sans-serif';
  var DPR = Math.max(2, window.devicePixelRatio || 1);

  /* ---------------- small helpers ---------------- */
  function el(tag, cls, html) { var e = document.createElement(tag); if (cls) e.className = cls; if (html != null) e.innerHTML = html; return e; }
  function attr(d, k, def) { var v = d.getAttribute("data-" + k); return v == null ? def : v; }
  function canvas(w, h) {
    var c = el("canvas"); c.width = w * DPR; c.height = h * DPR; c.style.width = w + "px"; c.style.height = h + "px";
    var ctx = c.getContext("2d"); ctx.scale(DPR, DPR); c._w = w; c._h = h; return { cv: c, ctx: ctx };
  }
  // pointer position in canvas units (the stage is CSS-scaled, so use the rendered size)
  function pointer(cv, e) {
    var r = cv.getBoundingClientRect();
    return { x: (e.clientX - r.left) * cv._w / r.width, y: (e.clientY - r.top) * cv._h / r.height };
  }
  function slider(label, min, max, step, value, fmt) {
    var w = el("label", "ctrl"); w.appendChild(document.createTextNode(label));
    var i = el("input"); i.type = "range"; i.min = min; i.max = max; i.step = step; i.value = value;
    var o = el("output"); w.appendChild(i); w.appendChild(o);
    var upd = function () { o.textContent = fmt ? fmt(+i.value) : i.value; }; i.addEventListener("input", upd); upd();
    return { wrap: w, input: i, out: o, refresh: upd };
  }
  function button(text) { var b = el("button", "", text); b.type = "button"; return b; }
  function select(label, opts, value) {
    var w = el("label", "ctrl"); w.appendChild(document.createTextNode(label));
    var s = el("select"); opts.forEach(function (o) { var op = el("option", "", o[1]); op.value = o[0]; s.appendChild(op); });
    s.value = value; w.appendChild(s); return { wrap: w, input: s };
  }
  function readout(rows) { // rows: [[label, id]]
    var d = el("div", "read"), spans = {};
    rows.forEach(function (r) { d.appendChild(el("b", "", r[0])); spans[r[1]] = d.appendChild(el("span")); });
    return { el: d, s: spans };
  }
  function fmtNum(v) {
    if (!isFinite(v)) return "∞";
    var a = Math.abs(v);
    if (a >= 1e4) return v.toExponential(1).replace("e+", "e");
    if (a >= 100) return v.toFixed(0);
    return v.toFixed(3);
  }
  // seeded RNG (mulberry32) + Gaussian (Box–Muller)
  function rng(seed) {
    var a = seed >>> 0;
    var u = function () { a |= 0; a = a + 0x6D2B79F5 | 0; var t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
    u.normal = function () { return Math.sqrt(-2 * Math.log(u() + 1e-12)) * Math.cos(2 * Math.PI * u()); };
    return u;
  }
  // least squares by Householder QR (stable even for degree-11 polynomials)
  function lstsq(A, b) {
    var m = A.length, n = A[0].length, i, j, k, s;
    A = A.map(function (r) { return r.slice(); }); b = b.slice();
    for (k = 0; k < n; k++) {
      var nrm = 0; for (i = k; i < m; i++) nrm += A[i][k] * A[i][k]; nrm = Math.sqrt(nrm);
      if (nrm === 0) continue;
      var alpha = A[k][k] > 0 ? -nrm : nrm, v = [];
      for (i = k; i < m; i++) v.push(A[i][k]); v[0] -= alpha;
      var vn = 0; v.forEach(function (t) { vn += t * t; }); if (vn === 0) continue;
      for (j = k; j < n; j++) { s = 0; for (i = k; i < m; i++) s += v[i - k] * A[i][j]; s *= 2 / vn; for (i = k; i < m; i++) A[i][j] -= s * v[i - k]; }
      s = 0; for (i = k; i < m; i++) s += v[i - k] * b[i]; s *= 2 / vn; for (i = k; i < m; i++) b[i] -= s * v[i - k];
    }
    var x = new Array(n).fill(0);
    for (k = n - 1; k >= 0; k--) { s = b[k]; for (j = k + 1; j < n; j++) s -= A[k][j] * x[j]; x[k] = Math.abs(A[k][k]) < 1e-13 ? 0 : s / A[k][k]; }
    return x;
  }
  // axes: box = {x, y, w, h}; xr/yr = [min, max]; opt.logy for a log10 y-axis
  function Plot(ctx, box, xr, yr, opt) {
    opt = opt || {};
    var ly = function (v) { return opt.logy ? Math.log10(Math.max(v, 1e-300)) : v; };
    var y0 = ly(yr[0]), y1 = ly(yr[1]);
    this.X = function (v) { return box.x + (v - xr[0]) / (xr[1] - xr[0]) * box.w; };
    this.Y = function (v) { return box.y + box.h - (ly(v) - y0) / (y1 - y0) * box.h; };
    this.inv = function (px, py) { return [xr[0] + (px - box.x) / box.w * (xr[1] - xr[0]), yr[0] + (box.y + box.h - py) / box.h * (yr[1] - yr[0])]; };
    this.box = box; this.ctx = ctx;
    this.axes = function (xt, yt, xl, yl) {
      var self = this;
      ctx.save(); ctx.strokeStyle = MUTED; ctx.lineWidth = 1.2; ctx.fillStyle = MUTED; ctx.font = "13px " + FONT;
      ctx.beginPath(); ctx.moveTo(box.x, box.y); ctx.lineTo(box.x, box.y + box.h); ctx.lineTo(box.x + box.w, box.y + box.h); ctx.stroke();
      ctx.textAlign = "center"; ctx.textBaseline = "top";
      (xt || []).forEach(function (t) { var x = self.X(t); ctx.beginPath(); ctx.moveTo(x, box.y + box.h); ctx.lineTo(x, box.y + box.h + 4); ctx.stroke(); ctx.fillText(opt.xfmt ? opt.xfmt(t) : t, x, box.y + box.h + 6); });
      ctx.textAlign = "right"; ctx.textBaseline = "middle";
      (yt || []).forEach(function (t) { var y = self.Y(t); ctx.beginPath(); ctx.moveTo(box.x - 4, y); ctx.lineTo(box.x, y); ctx.stroke(); ctx.fillText(opt.yfmt ? opt.yfmt(t) : t, box.x - 7, y); });
      ctx.font = "600 14px " + FONT; ctx.fillStyle = MUTED;
      if (xl) { ctx.textAlign = "center"; ctx.textBaseline = "top"; ctx.fillText(xl, box.x + box.w / 2, box.y + box.h + 24); }
      if (yl) { ctx.save(); ctx.translate(box.x - (opt.ylOff || 40), box.y + box.h / 2); ctx.rotate(-Math.PI / 2); ctx.textAlign = "center"; ctx.textBaseline = "bottom"; ctx.fillText(yl, 0, 0); ctx.restore(); }
      ctx.restore();
    };
    this.clip = function () { ctx.save(); ctx.beginPath(); ctx.rect(box.x, box.y, box.w, box.h); ctx.clip(); };
    this.line = function (xs, ys, color, width, dash) {
      ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = width || 2; if (dash) ctx.setLineDash(dash); ctx.beginPath();
      var started = false;
      for (var i = 0; i < xs.length; i++) {
        if (!isFinite(ys[i])) { started = false; continue; }
        var px = this.X(xs[i]), py = Math.max(-1e4, Math.min(1e4, this.Y(ys[i])));
        if (!started) { ctx.moveTo(px, py); started = true; } else ctx.lineTo(px, py);
      }
      ctx.stroke(); ctx.restore();
    };
    this.dot = function (x, y, r, fill, stroke) {
      ctx.beginPath(); ctx.arc(this.X(x), this.Y(y), r, 0, 2 * Math.PI);
      if (fill) { ctx.fillStyle = fill; ctx.fill(); } if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = 1.5; ctx.stroke(); }
    };
  }
  function star(ctx, x, y, r, color) {
    ctx.save(); ctx.beginPath();
    for (var i = 0; i < 10; i++) { var a = -Math.PI / 2 + i * Math.PI / 5, rr = i % 2 ? r * 0.45 : r; ctx.lineTo(x + rr * Math.cos(a), y + rr * Math.sin(a)); }
    ctx.closePath(); ctx.fillStyle = color; ctx.fill(); ctx.strokeStyle = "#fff"; ctx.lineWidth = 1; ctx.stroke(); ctx.restore();
  }
  // filled contour bands + lines of f over a plot box, cached as an image
  function contourImage(plot, f, fmin, nLevels) {
    var b = plot.box, W = Math.round(b.w * DPR), H = Math.round(b.h * DPR);
    var off = document.createElement("canvas"); off.width = W; off.height = H;
    var octx = off.getContext("2d"), img = octx.createImageData(W, H), lev = new Int16Array(W * H), i, j;
    for (j = 0; j < H; j++) for (i = 0; i < W; i++) {
      var p = plot.inv(b.x + (i + 0.5) / DPR, b.y + (j + 0.5) / DPR);
      lev[j * W + i] = Math.min(nLevels, Math.floor(Math.log(1 + (f(p[0], p[1]) - fmin)) * 2.2));
    }
    for (j = 0; j < H; j++) for (i = 0; i < W; i++) {
      var k = j * W + i, L = lev[k], o = k * 4;
      var edge = (i + 1 < W && lev[k + 1] !== L) || (j + 1 < H && lev[k + W] !== L) || (i + 2 < W && lev[k + 2] !== L) || (j + 2 < H && lev[k + 2 * W] !== L);
      var t = Math.min(1, L / nLevels);           // 0 at the minimum → 1 far away
      if (edge) { img.data[o] = 107; img.data[o + 1] = 131; img.data[o + 2] = 172; img.data[o + 3] = 170; }
      else { img.data[o] = 238 + 17 * t; img.data[o + 1] = 244 + 11 * t; img.data[o + 2] = 254 + 1 * t; img.data[o + 3] = 255; }
    }
    octx.putImageData(img, 0, 0);
    return off;
  }
  function blitContours(ctx, plot, img) { ctx.drawImage(img, plot.box.x, plot.box.y, plot.box.w, plot.box.h); }

  var builders = {};

  /* =====================================================================
     poly-fit: price vs area with a polynomial of degree D (Sec. 1.3)
     ===================================================================== */
  builders["poly-fit"] = function (d) {
    var curve = function (x) { return 0.4 + 0.16 * x - 0.0005 * x * x; };   // = area_curve in ch01_data.py
    var NTR = +attr(d, "n", 12), seed = 1, ridge = attr(d, "ridge", "0") === "1";
    var LAMS = [0, 1e-5, 1e-4, 1e-3, 1e-2, 0.1, 1];
    var rv = rng(7), xv = [], yv = [];
    for (var i = 0; i < 300; i++) { var x = 22 + 98 * rv(); xv.push(x); yv.push(curve(x) + 0.5 * rv.normal()); }
    var xt, yt;
    function sample() { var r = rng(seed * 7919 + 3); xt = []; yt = []; for (var i = 0; i < NTR; i++) { var x = 22 + 98 * r(); xt.push(x); yt.push(curve(x) + 0.5 * r.normal()); } }
    var u = function (x) { return (x - 71) / 49; };
    function design(xs, D) { return xs.map(function (x) { var r = [], v = 1, uu = u(x); for (var k = 0; k <= D; k++) { r.push(v); v *= uu; } return r; }); }
    function fit(D, lam) {
      var A = design(xt, D), b = yt.slice();
      if (lam > 0) for (var k = 1; k <= D; k++) { var row = new Array(D + 1).fill(0); row[k] = Math.sqrt(NTR * lam); A.push(row); b.push(0); }
      return lstsq(A, b);
    }
    var pred = function (w, x) { var s = 0, v = 1, uu = u(x); for (var k = 0; k < w.length; k++) { s += w[k] * v; v *= uu; } return s; };
    var mse = function (w, xs, ys) { var s = 0; for (var i = 0; i < xs.length; i++) { var e = ys[i] - pred(w, xs[i]); s += e * e; } return s / xs.length; };

    var ctrls = el("div", "ctrls");
    var deg = slider("degree D", 0, 11, 1, +attr(d, "degree", 1));
    ctrls.appendChild(deg.wrap);
    var lam = null;
    if (ridge) { lam = slider("L2 strength λ", 0, LAMS.length - 1, 1, +attr(d, "lambda", 0), function (k) { return LAMS[k] === 0 ? "0" : String(LAMS[k]); }); ctrls.appendChild(lam.wrap); }
    var bNew = button("New training sample"), bVal = button("Show validation data");
    ctrls.appendChild(bNew); ctrls.appendChild(bVal);
    var showVal = attr(d, "showval", "0") === "1"; if (showVal) bVal.classList.add("on");
    var main = canvas(600, 360), side = el("div", "side"), mini = canvas(330, 200);
    var ro = readout([["parameters", "p"], ["training MSE", "tr"], ["validation MSE", "va"]]);
    side.appendChild(ro.el); side.appendChild(mini.cv);
    side.appendChild(el("div", "legend-row", '<span><i class="key" style="background:' + NAVY + '"></i>training</span><span><i class="key" style="background:' + PINK + '"></i>validation</span>'));
    var body = el("div", "demo-body"); body.appendChild(main.cv); body.appendChild(side);
    d.appendChild(ctrls); d.appendChild(body);

    function draw() {
      var D = +deg.input.value, L = lam ? LAMS[+lam.input.value] : 0, w = fit(D, L);
      var ctx = main.ctx; ctx.clearRect(0, 0, 600, 360);
      var P = new Plot(ctx, { x: 58, y: 14, w: 524, h: 290 }, [20, 122], [0, 16]);
      P.axes([20, 40, 60, 80, 100, 120], [0, 4, 8, 12, 16], "floor area (m²)", "price (MB)");
      P.clip();
      if (showVal) xv.forEach(function (x, i) { P.dot(x, yv[i], 2.2, "rgba(224,0,108,.28)"); });
      var gx = [], gy = []; for (var k = 0; k <= 400; k++) { var x = 20 + 102 * k / 400; gx.push(x); gy.push(pred(w, x)); }
      P.line(gx, gy, PINK, 3);
      xt.forEach(function (x, i) { P.dot(x, yt[i], 6, NAVY, "#fff"); });
      ctx.restore();
      var tr = mse(w, xt, yt), va = mse(w, xv, yv);
      ro.s.p.textContent = (D + 1) + " (for " + NTR + " points)";
      ro.s.tr.textContent = tr < 5e-4 ? "0.000" : fmtNum(tr);
      ro.s.va.textContent = fmtNum(va); ro.s.va.className = va > 1 ? "bad" : (va < 0.33 ? "good" : "");
      // U-curve: train / validation MSE for every degree
      var c2 = mini.ctx; c2.clearRect(0, 0, 330, 200);
      var Q = new Plot(c2, { x: 56, y: 10, w: 260, h: 140 }, [0, 11], [1e-3, 1e4], { logy: true, yfmt: function (t) { return "10" + ["⁻³", "⁻²", "⁻¹", "⁰", "¹", "²", "³", "⁴"][Math.round(Math.log10(t)) + 3]; }, ylOff: 46 });
      Q.axes([0, 2, 4, 6, 8, 10], [1e-3, 1e-1, 1e1, 1e3], "degree D", "MSE");
      var ds = [], trs = [], vas = [];
      for (var k2 = 0; k2 <= 11; k2++) { var wk = fit(k2, L); ds.push(k2); trs.push(Math.max(1.1e-3, mse(wk, xt, yt))); vas.push(Math.min(9e3, mse(wk, xv, yv))); }
      c2.save(); c2.strokeStyle = MUTED; c2.setLineDash([3, 3]); c2.beginPath(); c2.moveTo(Q.X(D), 10); c2.lineTo(Q.X(D), 150); c2.stroke(); c2.restore();
      Q.line(ds, trs, NAVY, 2); Q.line(ds, vas, PINK, 2);
      ds.forEach(function (k) { Q.dot(k, trs[k], 3, NAVY); Q.dot(k, vas[k], 3, PINK); });
    }
    sample(); draw();
    deg.input.addEventListener("input", draw);
    if (lam) lam.input.addEventListener("input", draw);
    bNew.addEventListener("click", function () { seed++; sample(); draw(); });
    bVal.addEventListener("click", function () { showVal = !showVal; bVal.classList.toggle("on", showVal); draw(); });
    return draw;
  };

  /* =====================================================================
     gd: gradient descent on the MSE of  ŷ = w·x + b  (Sec. 1.5)
     ===================================================================== */
  builders.gd = function (d) {
    var r = rng(5), xs = [], ys = [];
    for (var i = 0; i < 60; i++) { var area = 22 + 98 * r(); xs.push(area / 50); ys.push(0.5 + 0.11 * area + 0.6 * r.normal()); }
    var mode = attr(d, "standardise", "0") === "1";
    var M, wStar, bStar, Lmin, path = [], lmax;
    function setup() {
      var x = xs;
      if (mode) { var m = 0, s = 0; xs.forEach(function (v) { m += v; }); m /= xs.length; xs.forEach(function (v) { s += (v - m) * (v - m); }); s = Math.sqrt(s / xs.length); x = xs.map(function (v) { return (v - m) / s; }); }
      var n = x.length, Sx = 0, Sxx = 0, Sy = 0, Sxy = 0, Syy = 0;
      for (var i = 0; i < n; i++) { Sx += x[i]; Sxx += x[i] * x[i]; Sy += ys[i]; Sxy += x[i] * ys[i]; Syy += ys[i] * ys[i]; }
      M = { Sx: Sx / n, Sxx: Sxx / n, Sy: Sy / n, Sxy: Sxy / n, Syy: Syy / n };
      var det = M.Sxx - M.Sx * M.Sx; wStar = (M.Sxy - M.Sx * M.Sy) / det; bStar = M.Sy - wStar * M.Sx;
      Lmin = loss(wStar, bStar);
      // largest eigenvalue of the Hessian 2[[Sxx, Sx],[Sx, 1]]  →  GD is stable for η < 2/λmax
      var tr = M.Sxx + 1, dt = M.Sxx - M.Sx * M.Sx; lmax = 2 * (tr / 2 + Math.sqrt(Math.max(0, tr * tr / 4 - dt)));  // max(0, …): rounding when the eigenvalues are equal
    }
    function loss(w, b) { return w * w * M.Sxx + 2 * w * b * M.Sx + b * b - 2 * w * M.Sxy - 2 * b * M.Sy + M.Syy; }
    function grad(w, b) { return [2 * (w * M.Sxx + b * M.Sx - M.Sxy), 2 * (w * M.Sx + b - M.Sy)]; }

    var ctrls = el("div", "ctrls");
    var eta = slider("learning rate η", 0.01, 1.05, 0.01, +attr(d, "eta", 0.05), function (v) { return v.toFixed(2); });
    var bStep = button("Step"), bRun = button("Run 25 steps"), bReset = button("Reset"), bStd = button("Standardise x");
    if (mode) bStd.classList.add("on");
    [eta.wrap, bStep, bRun, bReset, bStd].forEach(function (e) { ctrls.appendChild(e); });
    var main = canvas(620, 380), side = el("div", "side");
    var ro = readout([["step", "k"], ["loss", "L"], ["w", "w"], ["b", "b"], ["stable if η <", "max"], ["status", "st"]]);
    side.appendChild(ro.el);
    side.appendChild(el("div", "hint", "Click the contour plot to choose a start point."));
    var body = el("div", "demo-body"); body.appendChild(main.cv); body.appendChild(side);
    d.appendChild(ctrls); d.appendChild(body);

    var P, img;
    function build() {
      setup();
      P = new Plot(main.ctx, { x: 56, y: 12, w: 548, h: 318 }, [wStar - 7, wStar + 7], [bStar - 9, bStar + 9]);
      img = contourImage(P, loss, Lmin, 26);
      reset([wStar - 6, bStar + 7]);
    }
    function reset(start) { path = [start || path[0]]; draw(); }
    function draw() {
      var ctx = main.ctx; ctx.clearRect(0, 0, 620, 380);
      blitContours(ctx, P, img);
      var xt = [], yt = [], k;
      for (k = Math.ceil(wStar - 7); k <= wStar + 7; k += 2) xt.push(k);
      for (k = Math.ceil(bStar - 9); k <= bStar + 9; k += 3) yt.push(k);
      P.axes(xt, yt, "weight w", "bias b");
      star(ctx, P.X(wStar), P.Y(bStar), 10, NAVY);
      P.clip();
      P.line(path.map(function (p) { return p[0]; }), path.map(function (p) { return p[1]; }), PINK, 2);
      path.forEach(function (p, i) { P.dot(p[0], p[1], i === 0 ? 6 : 3.5, i === 0 ? "#fff" : PINK, PINK); });
      ctx.restore();
      var last = path[path.length - 1], L = loss(last[0], last[1]);
      ro.s.k.textContent = path.length - 1;
      ro.s.L.textContent = fmtNum(L);
      ro.s.w.textContent = fmtNum(last[0]) + "  (w* = " + wStar.toFixed(2) + ")";
      ro.s.b.textContent = fmtNum(last[1]) + "  (b* = " + bStar.toFixed(2) + ")";
      ro.s.max.textContent = (2 / lmax).toFixed(2);
      var e = +eta.input.value, st;
      if (e >= 2 / lmax) { st = "diverges"; ro.s.st.className = "bad"; }
      else if (L - Lmin < 0.01) { st = "converged"; ro.s.st.className = "good"; }
      else { st = path.length > 1 ? "descending" : "ready"; ro.s.st.className = ""; }
      ro.s.st.textContent = st;
    }
    function step() {
      var p = path[path.length - 1]; if (Math.abs(loss(p[0], p[1])) > 1e7) return;
      var g = grad(p[0], p[1]), e = +eta.input.value;
      path.push([p[0] - e * g[0], p[1] - e * g[1]]); draw();
    }
    var timer = null;
    function run() {
      if (timer) return; var n = 0;
      timer = setInterval(function () { step(); if (++n >= 25) { clearInterval(timer); timer = null; } }, 70);
    }
    bStep.addEventListener("click", step);
    bRun.addEventListener("click", run);
    bReset.addEventListener("click", function () { reset(); });
    bStd.addEventListener("click", function () { mode = !mode; bStd.classList.toggle("on", mode); build(); });
    eta.input.addEventListener("input", function () { reset(); });
    main.cv.addEventListener("pointerdown", function (e) {
      var q = pointer(main.cv, e), b = P.box;
      if (q.x < b.x || q.x > b.x + b.w || q.y < b.y || q.y > b.y + b.h) return;
      reset(P.inv(q.x, q.y));
    });
    build();
    return draw;
  };

  /* =====================================================================
     threshold: one scorer, a moving threshold (Sec. 1.4)
     scores: positives ~ N(1.5, 1), negatives ~ N(0, 1), as in the book's ROC/PR figure
     ===================================================================== */
  function probit(p) { // inverse standard-normal CDF (Acklam)
    var a = [-39.69683028665376, 220.9460984245205, -275.9285104469687, 138.357751867269, -30.66479806614716, 2.506628277459239],
        b = [-54.47609879822406, 161.5858368580409, -155.6989798598866, 66.80131188771972, -13.28068155288572],
        c = [-0.007784894002430293, -0.3223964580411365, -2.400758277161838, -2.549732539343734, 4.374664141464968, 2.938163982698783],
        dd = [0.007784695709041462, 0.3224671290700398, 2.445134137142996, 3.754408661907416], q, r;
    if (p < 0.02425) { q = Math.sqrt(-2 * Math.log(p)); return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((dd[0] * q + dd[1]) * q + dd[2]) * q + dd[3]) * q + 1); }
    if (p > 1 - 0.02425) { q = Math.sqrt(-2 * Math.log(1 - p)); return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((dd[0] * q + dd[1]) * q + dd[2]) * q + dd[3]) * q + 1); }
    q = p - 0.5; r = q * q;
    return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1);
  }
  builders.threshold = function (d) {
    var sig = function (s) { return 1 / (1 + Math.exp(-1.4 * (s - 0.75))); };  // score → probability
    var data, curves;
    function build(prev) {
      var N = 2000, nPos = Math.round(N * prev), nNeg = N - nPos, i;
      data = [];
      for (i = 0; i < nPos; i++) data.push({ p: sig(1.5 + probit((i + 0.5) / nPos)), y: 1 });
      for (i = 0; i < nNeg; i++) data.push({ p: sig(probit((i + 0.5) / nNeg)), y: 0 });
      data.sort(function (a, b) { return b.p - a.p; });
      var tp = 0, fp = 0, roc = [[0, 0]], pr = [], auc = 0, ap = 0, lastR = 0;
      data.forEach(function (o) {
        if (o.y) tp++; else fp++;
        var R = tp / nPos, F = fp / nNeg, Pp = tp / (tp + fp);
        auc += (F - roc[roc.length - 1][0]) * (R + roc[roc.length - 1][1]) / 2;
        roc.push([F, R]); pr.push([R, Pp]);
        if (o.y) { ap += (R - lastR) * Pp; lastR = R; }
      });
      curves = { roc: roc, pr: pr, auc: auc, ap: ap, nPos: nPos, nNeg: nNeg, prev: prev };
    }
    var ctrls = el("div", "ctrls");
    var th = slider("threshold t", 0.01, 0.99, 0.01, +attr(d, "t", 0.5), function (v) { return v.toFixed(2); });
    var pv = select("positives in the data", [["0.5", "50%"], ["0.1", "10%"], ["0.01", "1% (rare)"]], attr(d, "prevalence", "0.5"));
    ctrls.appendChild(th.wrap); ctrls.appendChild(pv.wrap);
    var hist = canvas(560, 250), roc = canvas(262, 250), pr = canvas(262, 250);
    var left = el("div", "side"); left.appendChild(hist.cv);
    var low = el("div"); low.style.cssText = "display:flex;gap:26px;align-items:center";
    var cm = el("table", "cm", '<tr><th></th><th>flagged +</th><th>not flagged</th></tr><tr><th>actual +</th><td class="tp"></td><td class="fn"></td></tr><tr><th>actual −</th><td class="fp"></td><td class="tn"></td></tr>');
    var ro = readout([["accuracy", "acc"], ["precision", "P"], ["recall", "R"], ["F1", "F"]]);
    low.appendChild(cm); low.appendChild(ro.el); left.appendChild(low);
    var right = el("div", "side"); var two = el("div"); two.style.cssText = "display:flex;gap:12px"; two.appendChild(roc.cv); two.appendChild(pr.cv); right.appendChild(two);
    var ro2 = readout([["ROC-AUC", "auc"], ["average precision (AP)", "ap"], ["“always negative” accuracy", "base"]]); right.appendChild(ro2.el);
    var body = el("div", "demo-body"); body.style.gridTemplateColumns = "auto 1fr"; body.appendChild(left); body.appendChild(right);
    d.appendChild(ctrls); d.appendChild(body);

    function draw() {
      var t = +th.input.value, TP = 0, FP = 0, FN = 0, TN = 0;
      data.forEach(function (o) { var f = o.p >= t; if (o.y) { if (f) TP++; else FN++; } else { if (f) FP++; else TN++; } });
      // histogram: positives above the axis, negatives below (same count scale)
      var c = hist.ctx; c.clearRect(0, 0, 560, 260);
      var bins = 40, hp = new Array(bins).fill(0), hn = new Array(bins).fill(0), mx = 1;
      data.forEach(function (o) { var k = Math.min(bins - 1, Math.floor(o.p * bins)); if (o.y) hp[k]++; else hn[k]++; });
      hp.concat(hn).forEach(function (v) { mx = Math.max(mx, v); });
      var bx = 20, bw = 520, top = 8, hh = 92, mid = top + hh;
      c.fillStyle = PINKSOFT; c.fillRect(bx + t * bw, top, bw - t * bw, 2 * hh + 4);
      for (var k = 0; k < bins; k++) {
        var x = bx + k * bw / bins, w = bw / bins - 1.5, a = hp[k] / mx * hh, b = hn[k] / mx * hh;
        c.fillStyle = PINK; c.fillRect(x, mid - a, w, a);
        c.fillStyle = BLUE; c.fillRect(x, mid + 2, w, b);
      }
      c.strokeStyle = MUTED; c.beginPath(); c.moveTo(bx, mid + 1); c.lineTo(bx + bw, mid + 1); c.stroke();
      c.strokeStyle = NAVY; c.lineWidth = 3; c.beginPath(); c.moveTo(bx + t * bw, top - 4); c.lineTo(bx + t * bw, mid + hh + 8); c.stroke(); c.lineWidth = 1;
      // labels where the bars are short: positives top-left, negatives bottom-right
      c.font = "700 14px " + FONT; c.fillStyle = PINK; c.textAlign = "left"; c.fillText("▲ actual positives (" + curves.nPos + ")", bx + 4, top + 14);
      c.fillStyle = BLUE; c.textAlign = "right"; c.fillText("actual negatives (" + curves.nNeg + ") ▼", bx + bw - 4, mid + hh);
      c.fillStyle = MUTED; c.font = "13px " + FONT; c.textAlign = "center";
      [0, 0.25, 0.5, 0.75, 1].forEach(function (v) { c.fillText(v, bx + v * bw, mid + hh + 24); });
      c.font = "600 13px " + FONT; c.fillText("model's probability p  ·  shaded = flagged (p ≥ t)", bx + bw / 2, mid + hh + 42);
      // tables
      var tds = cm.querySelectorAll("td"); tds[0].textContent = TP; tds[1].textContent = FN; tds[2].textContent = FP; tds[3].textContent = TN;
      var N = TP + FP + FN + TN, P = TP + FP ? TP / (TP + FP) : NaN, R = TP / (TP + FN), F = 2 * TP / (2 * TP + FP + FN);
      ro.s.acc.textContent = (100 * (TP + TN) / N).toFixed(1) + "%";
      ro.s.P.textContent = isNaN(P) ? "—" : P.toFixed(2); ro.s.R.textContent = R.toFixed(2); ro.s.F.textContent = F.toFixed(2);
      ro2.s.auc.textContent = curves.auc.toFixed(2); ro2.s.ap.textContent = curves.ap.toFixed(2);
      ro2.s.base.textContent = (100 * curves.nNeg / N).toFixed(1) + "%";
      // ROC and PR with the current point
      [[roc, curves.roc, "false positive rate", "recall (TPR)", [FP / curves.nNeg, R], function (Q) { Q.line([0, 1], [0, 1], MUTED, 1, [3, 3]); }],
       [pr, curves.pr, "recall", "precision", [R, P], function (Q) { Q.line([0, 1], [curves.prev, curves.prev], MUTED, 1, [3, 3]); }]].forEach(function (s) {
        var cc = s[0].ctx; cc.clearRect(0, 0, 262, 250);
        var Q = new Plot(cc, { x: 48, y: 10, w: 200, h: 184 }, [0, 1], [0, 1], { ylOff: 34 });
        Q.axes([0, 0.5, 1], [0, 0.5, 1], s[2], s[3]); s[5](Q);
        Q.line(s[1].map(function (p) { return p[0]; }), s[1].map(function (p) { return p[1]; }), NAVY, 2.2);
        if (isFinite(s[4][1])) Q.dot(s[4][0], s[4][1], 7, PINK, "#fff");
      });
    }
    build(+pv.input.value); draw();
    th.input.addEventListener("input", draw);
    pv.input.addEventListener("change", function () { build(+pv.input.value); draw(); });
    return draw;
  };

  /* =====================================================================
     softmax: logits → probabilities → cross-entropy (Sec. 1.2)
     ===================================================================== */
  builders.softmax = function (d) {
    var z0 = attr(d, "logits", "2,1,0.1").split(",").map(Number), names = attr(d, "labels", "paper,plastic,glass").split(",");
    var ctrls = el("div", "ctrls"), sl = [], gdOn = attr(d, "gdstep", "0") === "1";
    var T = slider("temperature T", 0.25, 4, 0.05, +attr(d, "temp", 1), function (v) { return v.toFixed(2); });
    var tr = select("true class", names.map(function (n, i) { return [String(i), n]; }), attr(d, "true", "1"));
    ctrls.appendChild(T.wrap); ctrls.appendChild(tr.wrap);
    var grid = el("div"); grid.style.cssText = "display:grid;grid-template-columns:130px 300px 110px 1fr 70px;gap:10px 18px;align-items:center;font-size:20px";
    ["class", "logit z<sub>k</sub>", "e<sup>z<sub>k</sub>/T</sup>", "probability p<sub>k</sub>", ""].forEach(function (h) { grid.appendChild(el("b", "", h)).style.cssText = "font-size:15px;color:" + MUTED; });
    var rows = names.map(function (n, i) {
      var name = grid.appendChild(el("div", "", n)); name.style.fontWeight = 700;
      var s = slider("", -4, 4, gdOn ? "any" : 0.1, z0[i] != null ? z0[i] : 0, function (v) { return v.toFixed(gdOn ? 2 : 1); }); s.wrap.style.gap = "8px"; grid.appendChild(s.wrap); sl.push(s);
      var ex = grid.appendChild(el("div")); ex.style.fontFamily = "var(--mono)";
      var barw = grid.appendChild(el("div")); barw.style.cssText = "height:30px;background:var(--gray-fill);border-radius:6px;overflow:hidden";
      var bar = barw.appendChild(el("div")); bar.style.cssText = "height:100%;transition:width .15s";
      var pv = grid.appendChild(el("div")); pv.style.cssText = "font-family:var(--mono);font-weight:700";
      return { name: name, ex: ex, bar: bar, p: pv };
    });
    var ro = readout([["Σ p<sub>k</sub>", "sum"], ["cross-entropy −log p<sub>true</sub>", "ce"], ["gradient p − y (w.r.t. z)", "g"]]);
    ro.el.style.marginTop = "6px";
    d.appendChild(ctrls); d.appendChild(grid); d.appendChild(ro.el);
    function draw() {
      var t = +T.input.value, y = +tr.input.value;
      var e = sl.map(function (s) { return Math.exp(+s.input.value / t); }), S = e.reduce(function (a, b) { return a + b; }, 0);
      var p = e.map(function (v) { return v / S; });
      rows.forEach(function (r, i) {
        r.ex.textContent = e[i] >= 1000 ? e[i].toExponential(1) : e[i].toFixed(3);
        r.bar.style.width = (100 * p[i]).toFixed(1) + "%"; r.bar.style.background = i === y ? PINK : BLUE;
        r.p.textContent = p[i].toFixed(3); r.name.style.color = i === y ? PINK : "";
      });
      ro.s.sum.textContent = "1.000";
      ro.s.ce.textContent = (-Math.log(p[y])).toFixed(3);
      ro.s.g.textContent = "(" + p.map(function (v, i) { return (v - (i === y ? 1 : 0)).toFixed(2); }).join(", ") + ")";
    }
    sl.forEach(function (s) { s.input.addEventListener("input", draw); });
    T.input.addEventListener("input", draw); tr.input.addEventListener("change", draw);
    if (gdOn) {
      // one gradient step directly on the logits: z ← z − η ∂L/∂z, with ∂L/∂z = (p − y)/T
      var etaS = +attr(d, "eta", 1), z00 = sl.map(function (s) { return +s.input.value; });
      var bStepZ = button("Gradient step on z (η = " + etaS + ")"), bResetZ = button("Reset logits");
      ctrls.appendChild(bStepZ); ctrls.appendChild(bResetZ);
      bStepZ.addEventListener("click", function () {
        var t = +T.input.value, y = +tr.input.value;
        var e = sl.map(function (s) { return Math.exp(+s.input.value / t); }), S = e.reduce(function (a, b) { return a + b; }, 0);
        sl.forEach(function (s, i) {
          var g = (e[i] / S - (i === y ? 1 : 0)) / t;
          s.input.value = Math.max(-4, Math.min(4, +s.input.value - etaS * g)); s.refresh();
        });
        draw();
      });
      bResetZ.addEventListener("click", function () { sl.forEach(function (s, i) { s.input.value = z00[i]; s.refresh(); }); draw(); });
    }
    draw();
    return draw;
  };

  /* =====================================================================
     l1l2: penalised least squares in 2-D, L2 ball vs L1 ball (Sec. 1.3)
     data term (w − w0)ᵀ A (w − w0)
     ===================================================================== */
  builders.l1l2 = function (d) {
    var A = [[1.0, 0.45], [0.45, 0.7]], w0 = [2.0, 0.55];
    var f = function (a, b) { var u = a - w0[0], v = b - w0[1]; return A[0][0] * u * u + 2 * A[0][1] * u * v + A[1][1] * v * v; };
    function ridge(l) { // (A + λI) w = A w0
      var a = A[0][0] + l, b = A[0][1], c = A[1][1] + l, r0 = A[0][0] * w0[0] + A[0][1] * w0[1], r1 = A[1][0] * w0[0] + A[1][1] * w0[1], det = a * c - b * b;
      return [(c * r0 - b * r1) / det, (a * r1 - b * r0) / det];
    }
    function lasso(l) { // coordinate descent with soft-thresholding
      var w = w0.slice();
      for (var it = 0; it < 300; it++) for (var j = 0; j < 2; j++) {
        var k = 1 - j, r = w0[j] - A[j][k] * (w[k] - w0[k]) / A[j][j], th = l / (2 * A[j][j]);
        w[j] = Math.sign(r) * Math.max(Math.abs(r) - th, 0);
      }
      return w;
    }
    var ctrls = el("div", "ctrls");
    var lam = slider("penalty strength λ", 0, 3, 0.05, +attr(d, "lambda", 0.6), function (v) { return v.toFixed(2); });
    ctrls.appendChild(lam.wrap);
    ctrls.appendChild(el("span", "hint", "★ = no penalty · pink dot = penalised solution · dotted = path as λ grows"));
    var pair = el("div"); pair.style.cssText = "display:grid;grid-template-columns:1fr 1fr;gap:26px";
    var sides = ["L2 (ridge)  ‖w‖₂² ", "L1 (lasso)  ‖w‖₁"].map(function (title) {
      var col = el("div", "side"), cv = canvas(420, 330); col.appendChild(cv.cv);
      var ro = readout([["w₁", "a"], ["w₂", "b"]]); col.appendChild(ro.el); pair.appendChild(col);
      return { cv: cv, ro: ro, title: title };
    });
    d.appendChild(ctrls); d.appendChild(pair);
    var box = { x: 46, y: 30, w: 360, h: 260 }, P0 = new Plot(sides[0].cv.ctx, box, [-1.2, 3.2], [-1.0, 2.2]);
    var img = contourImage(P0, f, 0, 22);
    var paths = [[], []];
    for (var l = 0; l <= 3.001; l += 0.05) { paths[0].push(ridge(l)); paths[1].push(lasso(l)); }
    function draw() {
      var l = +lam.input.value, sol = [ridge(l), lasso(l)];
      sides.forEach(function (s, k) {
        var c = s.cv.ctx; c.clearRect(0, 0, 420, 330);
        var P = new Plot(c, box, [-1.2, 3.2], [-1.0, 2.2]);
        blitContours(c, P, img);
        P.axes([-1, 0, 1, 2, 3], [-1, 0, 1, 2], "w₁", "w₂");
        c.font = "700 16px " + FONT; c.fillStyle = NAVY; c.textAlign = "left"; c.fillText(s.title, box.x, 18);
        P.clip();
        c.strokeStyle = MUTED; c.lineWidth = 1; c.beginPath(); c.moveTo(P.X(0), box.y); c.lineTo(P.X(0), box.y + box.h); c.moveTo(box.x, P.Y(0)); c.lineTo(box.x + box.w, P.Y(0)); c.stroke();
        var w = sol[k];
        c.beginPath();
        if (k === 0) { var rad = Math.hypot(w[0], w[1]); c.ellipse(P.X(0), P.Y(0), P.X(rad) - P.X(0), P.Y(0) - P.Y(rad), 0, 0, 2 * Math.PI); }
        else { var rr = Math.abs(w[0]) + Math.abs(w[1]); c.moveTo(P.X(rr), P.Y(0)); c.lineTo(P.X(0), P.Y(rr)); c.lineTo(P.X(-rr), P.Y(0)); c.lineTo(P.X(0), P.Y(-rr)); c.closePath(); }
        c.fillStyle = "rgba(224,0,108,.16)"; c.fill(); c.strokeStyle = PINK; c.lineWidth = 2; c.stroke();
        P.line(paths[k].map(function (p) { return p[0]; }), paths[k].map(function (p) { return p[1]; }), NAVY, 1.5, [2, 4]);
        c.restore();
        star(c, P.X(w0[0]), P.Y(w0[1]), 10, NAVY);
        P.dot(w[0], w[1], 7, PINK, "#fff");
        [["a", w[0]], ["b", w[1]]].forEach(function (q) {
          var zero = Math.abs(q[1]) < 1e-9;
          s.ro.s[q[0]].textContent = zero ? "0  (exactly zero)" : q[1].toFixed(3);
          s.ro.s[q[0]].className = zero ? "good" : "";
        });
      });
    }
    lam.input.addEventListener("input", draw);
    draw();
    return draw;
  };

  /* =====================================================================
     Chapter 3 demos
     ===================================================================== */
  var C3SUP = ["⁰", "¹", "²", "³", "⁴", "⁵", "⁶", "⁷", "⁸", "⁹"];
  function c3pow10(t) { return "10" + c3sup(Math.round(Math.log10(t))); }
  function c3sup(n) { return (n < 0 ? "⁻" : "") + String(Math.abs(n)).split("").map(function (c) { return C3SUP[+c]; }).join(""); }
  function c3sci(v) { // 1.14e-19 → "1.14×10⁻¹⁹"
    if (!isFinite(v)) return "∞"; if (v === 0) return "0"; var a = Math.abs(v);
    if (a >= 1e-2 && a < 1e3) return v.toFixed(3);
    var p = v.toExponential(2).split("e"); return p[0] + "×10" + c3sup(+p[1]);
  }

  /* ---------------------------------------------------------------------
     init-depth: how the spread of z^(l) changes over 20 ReLU (or tanh) layers (Sec. 3.1)
     width 128 (the book uses 256); 48 random standardised inputs
     --------------------------------------------------------------------- */
  builders["init-depth"] = function (d) {
    var N = 128, B = 48, L = 20;
    var SCH = [
      ["small", "N(0, 0.01²)", function () { return 0.01; }, "#9B8E6A"],
      ["default", "PyTorch default U(±1/√n)", function (n) { return Math.sqrt(1 / (3 * n)); }, BLUE],
      ["xavier", "Xavier  2/(n_in+n_out)", function (n) { return Math.sqrt(2 / (n + n)); }, "#6B8174"],
      ["he", "He  2/n_in", function (n) { return Math.sqrt(2 / n); }, PINK],
      ["large", "N(0, 0.1²)", function () { return 0.1; }, NAVY]];
    var ctrls = el("div", "ctrls");
    var sc = select("initialisation", SCH.map(function (s) { return [s[0], s[1]]; }), attr(d, "scheme", "small"));
    var ac = select("activation", [["relu", "ReLU"], ["tanh", "tanh"]], attr(d, "act", "relu"));
    var ly = slider("histogram at layer", 1, L, 1, L);
    var bNew = button("New random weights");
    [sc.wrap, ac.wrap, ly.wrap, bNew].forEach(function (e) { ctrls.appendChild(e); });
    var main = canvas(620, 360), side = el("div", "side"), hist = canvas(330, 170);
    var ro = readout([["spread at layer 1", "a"], ["spread at layer 20", "b"], ["factor per layer", "f"], ["verdict", "v"]]);
    side.appendChild(ro.el); side.appendChild(hist.cv);
    side.appendChild(el("div", "hint", "Faint lines: the other initialisations. Spread = standard deviation of z across inputs."));
    var body = el("div", "demo-body"); body.appendChild(main.cv); body.appendChild(side);
    d.appendChild(ctrls); d.appendChild(body);
    var seed = 11, prof = {}, last = {};
    function simulate() {
      var act = ac.input.value;
      SCH.forEach(function (s) {
        var r = rng(seed), h = [], i, j, k, l;
        for (i = 0; i < B; i++) { var row = new Float64Array(N); for (j = 0; j < N; j++) row[j] = r.normal(); h.push(row); }
        var out = [], zs = [];
        for (l = 0; l < L; l++) {
          var sd = s[2](N), W = new Float64Array(N * N);
          for (k = 0; k < N * N; k++) W[k] = s[0] === "default" ? (2 * r() - 1) / Math.sqrt(N) : sd * r.normal();
          var z = [], v = 0;
          for (i = 0; i < B; i++) {
            var zi = new Float64Array(N), hi = h[i];
            for (j = 0; j < N; j++) { var acc = 0, off = j * N; for (k = 0; k < N; k++) acc += W[off + k] * hi[k]; zi[j] = acc; }
            z.push(zi);
          }
          for (j = 0; j < N; j++) { var m = 0; for (i = 0; i < B; i++) m += z[i][j]; m /= B; for (i = 0; i < B; i++) v += (z[i][j] - m) * (z[i][j] - m); }
          out.push(Math.sqrt(v / (N * (B - 1))));
          zs.push(z);
          h = z.map(function (zi) { var o = new Float64Array(N); for (var j2 = 0; j2 < N; j2++) o[j2] = act === "relu" ? Math.max(0, zi[j2]) : Math.tanh(zi[j2]); return o; });
        }
        prof[s[0]] = out; last[s[0]] = zs;
      });
    }
    function draw() {
      var key = sc.input.value, s = SCH.filter(function (q) { return q[0] === key; })[0], p = prof[key];
      var ctx = main.ctx; ctx.clearRect(0, 0, 620, 360);
      var P = new Plot(ctx, { x: 70, y: 14, w: 530, h: 290 }, [1, L], [1e-22, 1e4], { logy: true, yfmt: c3pow10, ylOff: 56 });
      ctx.save(); ctx.fillStyle = "rgba(52,168,83,.10)"; ctx.fillRect(P.box.x, P.Y(10), P.box.w, P.Y(0.1) - P.Y(10)); ctx.restore();
      P.axes([1, 5, 10, 15, 20], [1e-20, 1e-15, 1e-10, 1e-5, 1], "layer l", "spread of z⁽ˡ⁾");
      var xs = []; for (var i = 1; i <= L; i++) xs.push(i);
      P.clip();
      SCH.forEach(function (q) { if (q[0] !== key) P.line(xs, prof[q[0]].map(function (v) { return Math.max(v, 1e-30); }), "rgba(95,99,104,.35)", 1.5); });
      P.line(xs, p.map(function (v) { return Math.max(v, 1e-30); }), s[3], 3.5);
      p.forEach(function (v, i2) { P.dot(i2 + 1, Math.max(v, 1e-30), 4, s[3]); });
      var lsel = +ly.input.value; P.dot(lsel, Math.max(p[lsel - 1], 1e-30), 8, null, NAVY);
      ctx.restore();
      ctx.font = "600 13px " + FONT; ctx.fillStyle = "#1E7B3C"; ctx.textAlign = "right"; ctx.fillText("healthy range", P.box.x + P.box.w - 6, P.Y(10) + 14);
      var f = Math.pow(p[L - 1] / p[0], 1 / (L - 1));
      ro.s.a.textContent = c3sci(p[0]); ro.s.b.textContent = c3sci(p[L - 1]); ro.s.f.textContent = "× " + f.toFixed(3);
      var v = p[L - 1] < 1e-3 ? ["vanishes: every input looks the same", "bad"] : p[L - 1] > 30 ? ["explodes", "bad"] : ["survives", "good"];
      ro.s.v.textContent = v[0]; ro.s.v.className = v[1];
      // histogram of z at the chosen layer, on its own scale
      var z = last[key][lsel - 1], vals = []; z.forEach(function (zi) { for (var j = 0; j < N; j++) vals.push(zi[j]); });
      var mx = 0; vals.forEach(function (t) { mx = Math.max(mx, Math.abs(t)); }); mx = mx || 1;
      var bins = 41, hcount = new Array(bins).fill(0); vals.forEach(function (t) { hcount[Math.min(bins - 1, Math.floor((t / mx + 1) / 2 * bins))]++; });
      var c = hist.ctx; c.clearRect(0, 0, 330, 170); var top = Math.max.apply(null, hcount);
      for (var k = 0; k < bins; k++) { var hh = hcount[k] / top * 120; c.fillStyle = s[3]; c.fillRect(12 + k * 306 / bins, 136 - hh, 306 / bins - 1, hh); }
      c.strokeStyle = MUTED; c.beginPath(); c.moveTo(12, 137); c.lineTo(318, 137); c.stroke();
      c.fillStyle = MUTED; c.font = "13px " + FONT; c.textAlign = "left"; c.fillText("−" + c3sci(mx), 12, 154); c.textAlign = "right"; c.fillText(c3sci(mx), 318, 154);
      c.textAlign = "center"; c.font = "600 13px " + FONT; c.fillText("values of z at layer " + lsel, 165, 168);
    }
    simulate(); draw();
    sc.input.addEventListener("change", draw);
    ac.input.addEventListener("change", function () { simulate(); draw(); });
    ly.input.addEventListener("input", draw);
    bNew.addEventListener("click", function () { seed++; simulate(); draw(); });
    return draw;
  };

  /* ---------------------------------------------------------------------
     batchnorm: one unit, one mini-batch; training vs evaluation mode (Sec. 3.1)
     the book's batch (1, 2, 3, 6) with gamma = 2, beta = 0.5 is the default
     --------------------------------------------------------------------- */
  builders.batchnorm = function (d) {
    var EPS = 1e-5, ALPHA = 0.1, MU = 3, SD = 1.9;   // the "data": z ~ N(3, 1.9²)
    var ctrls = el("div", "ctrls");
    var ms = select("batch size m", [["1", "1"], ["2", "2"], ["4", "4"], ["8", "8"]], attr(d, "m", "4"));
    var ga = slider("γ", 0, 3, 0.1, +attr(d, "gamma", 2), function (v) { return v.toFixed(1); });
    var be = slider("β", -2, 2, 0.1, +attr(d, "beta", 0.5), function (v) { return v.toFixed(1); });
    var mode = select("mode", [["train", "model.train()"], ["eval", "model.eval()"]], "train");
    var bStep = button("Training step"), b100 = button("100 steps"), bReset = button("Reset");
    [ms.wrap, ga.wrap, be.wrap, mode.wrap, bStep, b100, bReset].forEach(function (e) { ctrls.appendChild(e); });
    var main = canvas(640, 330), side = el("div", "side");
    var ro = readout([["batch mean μ_B", "mu"], ["batch variance σ²_B", "var"], ["steps trained", "k"], ["running mean μ̂", "rm"], ["running var σ̂²", "rv"], ["test input z = 6 → y", "t"]]);
    side.appendChild(ro.el);
    side.appendChild(el("div", "hint", "Running statistics start at μ̂ = 0, σ̂² = 1 and move 10% of the way per step (PyTorch momentum = 0.1)."));
    var body = el("div", "demo-body"); body.appendChild(main.cv); body.appendChild(side);
    d.appendChild(ctrls); d.appendChild(body);
    var r = rng(3), batch, steps, rm, rv;
    function newBatch() {
      var m = +ms.input.value;
      batch = (m === 4 && steps === 0) ? [1, 2, 3, 6] : Array.from({ length: m }, function () { return Math.round((MU + SD * r.normal()) * 10) / 10; });
    }
    function stats(b) { var m = b.length, mu = 0, v = 0; b.forEach(function (z) { mu += z; }); mu /= m; b.forEach(function (z) { v += (z - mu) * (z - mu); }); return [mu, v / m]; }
    function reset() { steps = 0; rm = 0; rv = 1; newBatch(); draw(); }
    function trainStep() {
      var m = +ms.input.value; if (m < 2) { draw(); return; }
      var s = stats(batch); rm = (1 - ALPHA) * rm + ALPHA * s[0]; rv = (1 - ALPHA) * rv + ALPHA * s[1] * m / (m - 1); steps++;
      newBatch(); draw();
    }
    function draw() {
      var g = +ga.input.value, bb = +be.input.value, ev = mode.input.value === "eval", m = batch.length, s = stats(batch);
      var mu = ev ? rm : s[0], vv = ev ? rv : s[1], fail = !ev && m < 2;
      var ys = batch.map(function (z) { return g * (z - mu) / Math.sqrt(vv + EPS) + bb; });
      var c = main.ctx; c.clearRect(0, 0, 640, 330);
      var X1 = function (v) { return 40 + (v + 2) / 14 * 560; }, X2 = function (v) { return 40 + (v + 7) / 21 * 560; };
      [[70, X1, [-2, 0, 2, 4, 6, 8, 10, 12], "input z (one unit, " + m + " example" + (m > 1 ? "s" : "") + " in the batch)"], [250, X2, [-6, -3, 0, 3, 6, 9, 12], "output y = γ·ẑ + β"]].forEach(function (a) {
        c.strokeStyle = MUTED; c.lineWidth = 1.2; c.beginPath(); c.moveTo(40, a[0]); c.lineTo(600, a[0]); c.stroke();
        c.fillStyle = MUTED; c.font = "13px " + FONT; c.textAlign = "center";
        a[2].forEach(function (t) { c.beginPath(); c.moveTo(a[1](t), a[0]); c.lineTo(a[1](t), a[0] + 5); c.stroke(); c.fillText(t, a[1](t), a[0] + 20); });
        c.font = "600 14px " + FONT; c.textAlign = "left"; c.fillText(a[3], 40, a[0] - 30);
      });
      if (fail) {
        c.fillStyle = "#EA4335"; c.font = "700 17px " + FONT; c.textAlign = "center";
        c.fillText("ValueError: Expected more than 1 value per channel when training", 320, 175);
        c.font = "14px " + FONT; c.fillText("with m = 1, ẑ = (z − μ_B)/σ_B is 0/0: there is nothing to normalise", 320, 198);
      } else {
        batch.forEach(function (z, i) {
          var y = ys[i], x1 = X1(z), x2 = X2(Math.max(-7, Math.min(14, y)));
          c.strokeStyle = "rgba(107,131,172,.55)"; c.lineWidth = 1.5; c.beginPath(); c.moveTo(x1, 76); c.lineTo(x2, 244); c.stroke();
          c.beginPath(); c.arc(x1, 70, 8, 0, 7); c.fillStyle = NAVY; c.fill();
          c.beginPath(); c.arc(x2, 250, 8, 0, 7); c.fillStyle = PINK; c.fill();
          if (m <= 4) { c.font = "600 13px " + FONT; c.textAlign = "center"; c.fillStyle = NAVY; c.fillText(z.toFixed(1), x1, 52); c.fillStyle = PINK; c.fillText(y.toFixed(3), x2, i % 2 ? 282 : 236); }
        });
        // the normalisation reference: mean and ± 1 std
        c.strokeStyle = NAVY; c.setLineDash([4, 4]); c.beginPath(); c.moveTo(X1(mu), 40); c.lineTo(X1(mu), 100); c.stroke(); c.setLineDash([]);
        c.fillStyle = NAVY; c.font = "600 13px " + FONT; c.textAlign = "center"; c.fillText(ev ? "μ̂ (running)" : "μ_B", X1(mu), 118);
      }
      c.fillStyle = ev ? "#1E7B3C" : PINK; c.font = "700 15px " + FONT; c.textAlign = "right";
      c.fillText(ev ? "evaluation: uses running μ̂, σ̂²" : "training: uses this batch's μ_B, σ²_B", 600, 318);
      ro.s.mu.textContent = m > 1 ? s[0].toFixed(3) : s[0].toFixed(3); ro.s["var"].textContent = s[1].toFixed(3);
      ro.s.k.textContent = steps; ro.s.rm.textContent = rm.toFixed(3); ro.s.rv.textContent = rv.toFixed(3);
      var t = g * (6 - rm) / Math.sqrt(rv + EPS) + bb;
      ro.s.t.textContent = (ev ? "" : "in eval: ") + t.toFixed(2);
    }
    ms.input.addEventListener("change", function () { newBatch(); draw(); });
    [ga, be].forEach(function (s) { s.input.addEventListener("input", draw); });
    mode.input.addEventListener("change", draw);
    bStep.addEventListener("click", trainStep);
    b100.addEventListener("click", function () { for (var i = 0; i < 100; i++) trainStep(); });
    bReset.addEventListener("click", reset);
    reset();
    return draw;
  };

  /* ---------------------------------------------------------------------
     ema: momentum v_t = β v_{t-1} + (1-β) g_t as a moving average; bias correction (Sec. 3.2)
     --------------------------------------------------------------------- */
  builders.ema = function (d) {
    var ctrls = el("div", "ctrls");
    var bs = slider("β", 0, 0.99, 0.01, +attr(d, "beta", 0.9), function (v) { return v.toFixed(2); });
    var pat = select("gradients g_t", [["steady", "steady: g = 1"], ["zigzag", "zigzag: +1, −1, +1, …"], ["noisy", "noisy: 1 + noise"], ["drift", "noisy, mean flips at t = 30"]], attr(d, "pattern", "steady"));
    var bc = button("Bias correction ÷ (1 − βᵗ)");
    [bs.wrap, pat.wrap, bc].forEach(function (e) { ctrls.appendChild(e); });
    var left = canvas(400, 330), right = canvas(520, 330);
    var pair = el("div"); pair.style.cssText = "display:grid;grid-template-columns:auto auto;gap:22px;justify-content:start";
    pair.appendChild(left.cv); pair.appendChild(right.cv);
    var ro = readout([["window 1/(1−β)", "w"], ["weight of the last 10 steps", "m"], ["v₁, v₂, v₃", "v"]]);
    d.appendChild(ctrls); d.appendChild(pair); d.appendChild(ro.el);
    ro.el.style.gridTemplateColumns = "auto 1fr auto 1fr auto 1fr";
    var corr = false, T = 60, noise = rng(4), eps = []; for (var i = 0; i < T; i++) eps.push(noise.normal());
    function grads() {
      var p = pat.input.value; return eps.map(function (e, t) {
        if (p === "steady") return 1; if (p === "zigzag") return t % 2 ? -1 : 1;
        if (p === "noisy") return 1 + 1.2 * e; return (t < 30 ? 1 : -1) + 1.2 * e;
      });
    }
    function draw() {
      var b = +bs.input.value, g = grads(), v = [], s = 0;
      for (var t = 0; t < T; t++) { s = b * s + (1 - b) * g[t]; v.push(corr ? s / (1 - Math.pow(b, t + 1)) : s); }
      // left: weights (1-β)β^k
      var c = left.ctx; c.clearRect(0, 0, 400, 330);
      var P = new Plot(c, { x: 54, y: 16, w: 330, h: 260 }, [-0.5, 39.5], [0, Math.max(0.12, 1 - b)], { ylOff: 44 });
      P.axes([0, 10, 20, 30], [0, Math.max(0.12, 1 - b) / 2, Math.max(0.12, 1 - b)].map(function (q) { return +q.toFixed(2); }), "steps back, k", "weight (1−β)βᵏ");
      var win = b < 1 ? 1 / (1 - b) : Infinity;
      for (var k = 0; k < 40; k++) { var wk = (1 - b) * Math.pow(b, k), x = P.X(k); c.fillStyle = k < win ? PINK : "rgba(224,0,108,.35)"; c.fillRect(x - 3.5, P.Y(wk), 7, P.Y(0) - P.Y(wk)); }
      if (win < 40) { c.strokeStyle = NAVY; c.setLineDash([4, 4]); c.beginPath(); c.moveTo(P.X(win - 0.5), 16); c.lineTo(P.X(win - 0.5), 276); c.stroke(); c.setLineDash([]); c.fillStyle = NAVY; c.font = "600 13px " + FONT; c.textAlign = "left"; c.fillText("window", P.X(win - 0.5) + 4, 30); }
      // right: g_t and v_t
      var c2 = right.ctx; c2.clearRect(0, 0, 520, 330);
      var Q = new Plot(c2, { x: 50, y: 16, w: 450, h: 260 }, [1, T], [-3, 3.5], { ylOff: 36 });
      Q.axes([1, 10, 20, 30, 40, 50, 60], [-3, -2, -1, 0, 1, 2, 3], "step t", "");
      Q.line([1, T], [0, 0], LINE, 1);
      var ts = g.map(function (_, t) { return t + 1; });
      g.forEach(function (gv, t) { Q.dot(t + 1, gv, 2.6, "rgba(107,131,172,.75)"); });
      Q.line(ts, v, PINK, 3);
      c2.font = "600 14px " + FONT; c2.textAlign = "left"; c2.fillStyle = BLUE; c2.fillText("● gradient gₜ", 60, 30); c2.fillStyle = PINK; c2.fillText("— average vₜ" + (corr ? " (corrected)" : ""), 170, 30);
      ro.s.w.textContent = b < 1 ? (1 / (1 - b)).toFixed(1) + " steps" : "∞";
      ro.s.m.textContent = (1 - Math.pow(b, 10)).toFixed(3);
      ro.s.v.textContent = v.slice(0, 3).map(function (q) { return q.toFixed(3); }).join(", ");
    }
    bs.input.addEventListener("input", draw); pat.input.addEventListener("change", draw);
    bc.addEventListener("click", function () { corr = !corr; bc.classList.toggle("on", corr); draw(); });
    draw();
    return draw;
  };

  /* ---------------------------------------------------------------------
     optim: GD, momentum (PyTorch form v = βv + g) and Adam on f(w) = (w1² + 100 w2²)/2 (Sec. 3.2)
     the book's figure: η = 0.018, β = 0.9, start (−4, 0.5): after 40 steps GD is 1.93 away, momentum 0.03
     --------------------------------------------------------------------- */
  builders.optim = function (d) {
    var A = 1, Bc = 100, START = [-4, 0.5];
    var f = function (x, y) { return 0.5 * (A * x * x + Bc * y * y); };
    var ctrls = el("div", "ctrls");
    var eta = slider("η (GD, momentum)", 0.001, 0.025, 0.001, +attr(d, "eta", 0.018), function (v) { return v.toFixed(3); });
    var bet = slider("momentum β", 0, 0.99, 0.01, +attr(d, "beta", 0.9), function (v) { return v.toFixed(2); });
    var ad = slider("Adam η", 0.01, 0.5, 0.01, +attr(d, "adam", 0.1), function (v) { return v.toFixed(2); });
    var st = slider("steps", 0, 100, 1, 40);
    [eta.wrap, bet.wrap, ad.wrap, st.wrap].forEach(function (e) { ctrls.appendChild(e); });
    var main = canvas(660, 330), side = el("div", "side");
    var ro = readout([["distance to ★ after the steps", "h"], ["gradient descent", "gd"], ["momentum", "mo"], ["Adam", "ad"], ["GD stable if η <", "s"]]);
    side.appendChild(ro.el);
    side.appendChild(el("div", "legend-row", '<span><i class="key" style="background:' + NAVY + '"></i>GD</span><span><i class="key" style="background:' + PINK + '"></i>momentum</span><span><i class="key" style="background:#2A9D8F"></i>Adam</span>'));
    side.appendChild(el("div", "hint", "Curvature is 100× larger across the valley (w₂) than along it (w₁). Click the plot to choose a start."));
    var body = el("div", "demo-body"); body.appendChild(main.cv); body.appendChild(side);
    d.appendChild(ctrls); d.appendChild(body);
    var P = new Plot(main.ctx, { x: 50, y: 12, w: 594, h: 270 }, [-4.6, 1.6], [-1.6, 1.6]), img = contourImage(P, f, 0, 24), start = START.slice();
    function run(kind) {
      var w = start.slice(), v = [0, 0], m = [0, 0], s = [0, 0], pts = [w.slice()], e = +eta.input.value, b = +bet.input.value, ea = +ad.input.value, n = +st.input.value;
      for (var t = 1; t <= n; t++) {
        var g = [A * w[0], Bc * w[1]];
        for (var j = 0; j < 2; j++) {
          if (kind === "gd") w[j] -= e * g[j];
          else if (kind === "mo") { v[j] = b * v[j] + g[j]; w[j] -= e * v[j]; }
          else { m[j] = 0.9 * m[j] + 0.1 * g[j]; s[j] = 0.999 * s[j] + 0.001 * g[j] * g[j]; w[j] -= ea * (m[j] / (1 - Math.pow(0.9, t))) / (Math.sqrt(s[j] / (1 - Math.pow(0.999, t))) + 1e-8); }
        }
        if (Math.abs(w[0]) + Math.abs(w[1]) > 1e6) break;
        pts.push(w.slice());
      }
      return pts;
    }
    function draw() {
      var ctx = main.ctx; ctx.clearRect(0, 0, 660, 330);
      blitContours(ctx, P, img);
      P.axes([-4, -3, -2, -1, 0, 1], [-1.5, 0, 1.5], "w₁ (shallow direction)", "w₂ (steep)");
      star(ctx, P.X(0), P.Y(0), 10, NAVY);
      P.clip();
      [["gd", NAVY], ["mo", PINK], ["ad", "#2A9D8F"]].forEach(function (k) {
        var pts = run(k[0]); P.line(pts.map(function (p) { return p[0]; }), pts.map(function (p) { return p[1]; }), k[1], 2);
        pts.forEach(function (p) { P.dot(p[0], p[1], 2.4, k[1]); });
        var q = pts[pts.length - 1], dist = Math.hypot(q[0], q[1]);
        ro.s[k[0]].textContent = isFinite(dist) && dist < 1e5 ? dist.toFixed(3) : "diverged";
        ro.s[k[0]].className = !(dist < 1e5) ? "bad" : dist < 0.05 ? "good" : "";
      });
      ctx.restore();
      P.dot(start[0], start[1], 6, "#fff", NAVY);
      ro.s.h.textContent = st.input.value + " steps";
      ro.s.s.textContent = (2 / Bc).toFixed(3);
    }
    [eta, bet, ad, st].forEach(function (s) { s.input.addEventListener("input", draw); });
    main.cv.addEventListener("pointerdown", function (e) {
      var q = pointer(main.cv, e), b = P.box;
      if (q.x < b.x || q.x > b.x + b.w || q.y < b.y || q.y > b.y + b.h) return;
      start = P.inv(q.x, q.y); draw();
    });
    draw();
    return draw;
  };

  /* ---------------------------------------------------------------------
     dropout: a 4-6-6-3 network with random masks; inverted dropout keeps the mean (Sec. 3.3)
     --------------------------------------------------------------------- */
  builders.dropout = function (d) {
    var H = [2, 1, 4, 3, 2.5, 1.5];      // one hidden layer's outputs h (the book's example + two more units)
    var ctrls = el("div", "ctrls");
    var ps = slider("PyTorch p (drop probability)", 0, 0.9, 0.1, +attr(d, "p", 0.5), function (v) { return v.toFixed(1); });
    var bMask = button("New mask"), bMany = button("Average 1000 masks"), bInv = button("Rescale by 1/(1−p)"), bEval = button("model.eval()");
    bInv.classList.add("on");
    [ps.wrap, bMask, bMany, bInv, bEval].forEach(function (e) { ctrls.appendChild(e); });
    var net = canvas(470, 330), side = el("div", "side"), bars = canvas(430, 250);
    side.appendChild(bars.cv);
    var ro = readout([["masks averaged", "n"], ["units on in this mask", "k"]]); side.appendChild(ro.el);
    var body = el("div", "demo-body"); body.appendChild(net.cv); body.appendChild(side);
    d.appendChild(ctrls); d.appendChild(body);
    var r = rng(9), inv = true, evalMode = false, mask1, mask2, sum, count;
    function draw1(m) { return H.map(function () { return r() >= +ps.input.value ? 1 : 0; }); }
    function reset() { sum = H.map(function () { return 0; }); count = 0; }
    function sample(n) {
      for (var i = 0; i < n; i++) { mask1 = draw1(); mask2 = draw1(); var p = +ps.input.value, sc = inv && p < 1 ? 1 / (1 - p) : 1; sum = sum.map(function (s, j) { return s + mask1[j] * H[j] * sc; }); count++; }
      draw();
    }
    function draw() {
      var p = +ps.input.value, sc = inv ? 1 / (1 - p) : 1;
      var c = net.ctx; c.clearRect(0, 0, 470, 330);
      var layers = [[4, 60], [6, 180], [6, 300], [3, 420]], pos = layers.map(function (L) { var a = []; for (var i = 0; i < L[0]; i++) a.push([L[1], 165 + (i - (L[0] - 1) / 2) * 48]); return a; });
      var on = [[1, 1, 1, 1], evalMode ? H.map(function () { return 1; }) : mask1, evalMode ? H.map(function () { return 1; }) : mask2, [1, 1, 1]];
      for (var l = 0; l < 3; l++) pos[l].forEach(function (a, i) { pos[l + 1].forEach(function (b, j) {
        var live = on[l][i] && on[l + 1][j]; c.strokeStyle = live ? "rgba(26,43,76,.45)" : "rgba(95,99,104,.12)"; c.lineWidth = live ? 1.4 : 1;
        c.setLineDash(live ? [] : [3, 4]); c.beginPath(); c.moveTo(a[0], a[1]); c.lineTo(b[0], b[1]); c.stroke(); }); });
      c.setLineDash([]);
      var fills = ["#AECBFA", "#C6F6D5", "#C6F6D5", "#FFE8A3"];
      pos.forEach(function (L, l) { L.forEach(function (a, i) {
        c.beginPath(); c.arc(a[0], a[1], 17, 0, 7);
        if (on[l][i]) { c.fillStyle = fills[l]; c.fill(); c.strokeStyle = l === 1 ? NAVY : "rgba(26,43,76,.4)"; c.lineWidth = l === 1 ? 2 : 1; c.stroke(); }
        else { c.fillStyle = "#fff"; c.fill(); c.strokeStyle = "#BDC1C6"; c.setLineDash([3, 3]); c.stroke(); c.setLineDash([]); c.strokeStyle = "#EA4335"; c.lineWidth = 2; c.beginPath(); c.moveTo(a[0] - 8, a[1] - 8); c.lineTo(a[0] + 8, a[1] + 8); c.moveTo(a[0] + 8, a[1] - 8); c.lineTo(a[0] - 8, a[1] + 8); c.stroke(); }
      }); });
      c.fillStyle = MUTED; c.font = "600 13px " + FONT; c.textAlign = "center";
      ["input", "hidden 1 (h)", "hidden 2", "output"].forEach(function (t, l) { c.fillText(t, layers[l][1], 318); });
      c.fillStyle = evalMode ? "#1E7B3C" : PINK; c.font = "700 15px " + FONT; c.fillText(evalMode ? "evaluation: every unit on, no scaling" : "training: a thinned network", 235, 20);
      // bars: h, this mask's output, running average
      var b2 = bars.ctx; b2.clearRect(0, 0, 430, 250);
      var Pp = new Plot(b2, { x: 40, y: 26, w: 380, h: 180 }, [-0.5, 5.5], [0, 13], { ylOff: 30 });
      Pp.axes([], [0, 4, 8, 12], "", "");
      var cur = evalMode ? H : H.map(function (h, j) { return mask1[j] * h * sc; }), avg = count ? sum.map(function (s) { return s / count; }) : null;
      H.forEach(function (h, j) {
        var x = Pp.X(j);
        b2.fillStyle = "rgba(26,43,76,.18)"; b2.fillRect(x - 24, Pp.Y(h), 18, Pp.Y(0) - Pp.Y(h));
        b2.fillStyle = PINK; b2.fillRect(x - 4, Pp.Y(Math.min(cur[j], 13)), 18, Pp.Y(0) - Pp.Y(Math.min(cur[j], 13)));
        if (avg) { b2.strokeStyle = "#1E7B3C"; b2.lineWidth = 3; b2.beginPath(); b2.moveTo(x - 28, Pp.Y(avg[j])); b2.lineTo(x + 18, Pp.Y(avg[j])); b2.stroke(); }
        b2.fillStyle = MUTED; b2.font = "12px " + FONT; b2.textAlign = "center"; b2.fillText("h" + (j + 1) + "=" + h, x, 222);
      });
      b2.font = "600 13px " + FONT; b2.textAlign = "left";
      b2.fillStyle = "rgba(26,43,76,.55)"; b2.fillText("■ h (eval output)", 40, 14);
      b2.fillStyle = PINK; b2.fillText("■ this step", 170, 14);
      b2.fillStyle = "#1E7B3C"; b2.fillText("— average over masks", 262, 14);
      ro.s.n.textContent = count; ro.s.k.textContent = evalMode ? "6 of 6" : mask1.reduce(function (a, b) { return a + b; }, 0) + " of 6";
    }
    ps.input.addEventListener("input", function () { reset(); sample(1); });
    bMask.addEventListener("click", function () { sample(1); });
    bMany.addEventListener("click", function () { sample(1000); });
    bInv.addEventListener("click", function () { inv = !inv; bInv.classList.toggle("on", inv); reset(); sample(1); });
    bEval.addEventListener("click", function () { evalMode = !evalMode; bEval.classList.toggle("on", evalMode); draw(); });
    mask1 = [1, 0, 0, 1, 1, 0]; mask2 = [1, 1, 0, 1, 0, 1]; reset();
    sum = H.map(function (h, j) { return mask1[j] * h * 2; }); count = 1; draw();
    return draw;
  };

  /* ---------------------------------------------------------------------
     search: grid vs random search over (log10 learning rate, dropout) (Sec. 3.5)
     validation accuracy depends sharply on the learning rate and hardly on dropout
     --------------------------------------------------------------------- */
  builders.search = function (d) {
    var U0 = -5, U1 = -1, US = -2.62;
    var acc = function (u, v) { return 0.10 + 0.79 * Math.exp(-(u - US) * (u - US) / (2 * 0.22 * 0.22)) + 0.012 * Math.sin(6 * v); };
    var ctrls = el("div", "ctrls");
    var nb = select("budget", [["9", "9 runs"], ["16", "16 runs"], ["25", "25 runs"]], attr(d, "n", "9"));
    var sm = select("random search samples η", [["log", "log-uniform: η = 10^U(−5,−1)"], ["lin", "uniform on [10⁻⁵, 10⁻¹]"]], "log");
    var bNew = button("New random draw");
    [nb.wrap, sm.wrap, bNew].forEach(function (e) { ctrls.appendChild(e); });
    var pair = el("div"); pair.style.cssText = "display:grid;grid-template-columns:1fr 1fr;gap:26px";
    var cols = ["Grid search", "Random search"].map(function (t) {
      var col = el("div", "side"), cv = canvas(500, 340); col.appendChild(cv.cv);
      var ro = readout([["distinct η values", "d"], ["best validation accuracy", "b"], ["at η", "e"]]); col.appendChild(ro.el); pair.appendChild(col);
      return { cv: cv, ro: ro, title: t };
    });
    d.appendChild(ctrls); d.appendChild(pair);
    var seed = 1;
    function trials(kind) {
      var n = +nb.input.value, k = Math.round(Math.sqrt(n)), out = [], i, j;
      if (kind === 0) { for (i = 0; i < k; i++) for (j = 0; j < k; j++) out.push([U0 + (U1 - U0) * (i + 0.5) / k, 0.5 * (j + 0.5) / k]); return out; }
      var r = rng(seed * 101 + 7);
      for (i = 0; i < n; i++) { var u = sm.input.value === "log" ? U0 + (U1 - U0) * r() : Math.log10(1e-5 + (1e-1 - 1e-5) * r()); out.push([u, 0.5 * r()]); }
      return out;
    }
    function draw() {
      cols.forEach(function (col, kind) {
        var c = col.cv.ctx, pts = trials(kind); c.clearRect(0, 0, 500, 340);
        c.font = "700 16px " + FONT; c.fillStyle = NAVY; c.textAlign = "left"; c.fillText(col.title, 56, 16);
        // top: accuracy as a function of the learning rate
        var T = new Plot(c, { x: 56, y: 26, w: 424, h: 92 }, [U0, U1], [0, 1], { ylOff: 40 });
        T.axes([], [0, 0.5, 1], "", "val. acc.");
        var xs = [], ys = []; for (var i = 0; i <= 200; i++) { var u = U0 + (U1 - U0) * i / 200; xs.push(u); ys.push(acc(u, 0.25)); }
        T.line(xs, ys, NAVY, 2);
        pts.forEach(function (p) { T.dot(p[0], acc(p[0], p[1]), 4.5, PINK, "#fff"); });
        // bottom: the trials in the 2-D search space
        var B = new Plot(c, { x: 56, y: 132, w: 424, h: 160 }, [U0, U1], [0, 0.5], { ylOff: 40, xfmt: function (t) { return c3pow10(Math.pow(10, t)); } });
        pts.forEach(function (p) { c.strokeStyle = "#EBF0F8"; c.lineWidth = 1; c.beginPath(); c.moveTo(B.X(p[0]), 132); c.lineTo(B.X(p[0]), 292); c.stroke(); });
        B.axes([-5, -4, -3, -2, -1], [0, 0.25, 0.5], "learning rate η (important)", "dropout");
        pts.forEach(function (p) { B.dot(p[0], p[1], 6, PINK, "#fff"); });
        var best = pts.reduce(function (a, p) { return acc(p[0], p[1]) > acc(a[0], a[1]) ? p : a; });
        B.dot(best[0], best[1], 10, null, NAVY);
        var uniq = {}; pts.forEach(function (p) { uniq[p[0].toFixed(6)] = 1; });
        col.ro.s.d.textContent = Object.keys(uniq).length + " of " + pts.length;
        var ba = acc(best[0], best[1]); col.ro.s.b.textContent = (100 * ba).toFixed(1) + "%"; col.ro.s.b.className = ba > 0.8 ? "good" : ba < 0.5 ? "bad" : "";
        col.ro.s.e.textContent = Math.pow(10, best[0]).toExponential(1);
        if (kind === 1) { var top = pts.filter(function (p) { return p[0] > -2; }).length; c.font = "600 13px " + FONT; c.fillStyle = MUTED; c.textAlign = "right"; c.fillText(top + " of " + pts.length + " draws in the top decade [10⁻², 10⁻¹]", 480, 16); }
      });
    }
    nb.input.addEventListener("change", draw); sm.input.addEventListener("change", draw);
    bNew.addEventListener("click", function () { seed++; draw(); });
    draw();
    return draw;
  };

  /* =====================================================================
     Chapter 4 helpers: signed colours for feature maps and kernels
     (navy = negative, white = 0, green = positive, as in the book's figures)
     ===================================================================== */
  function c4mix(c1, c2, t) { // hex colours, t in [0, 1]
    var a = [1, 3, 5].map(function (i) { return parseInt(c1.substr(i, 2), 16); }), b = [1, 3, 5].map(function (i) { return parseInt(c2.substr(i, 2), 16); });
    return "rgb(" + a.map(function (v, i) { return Math.round(v + (b[i] - v) * t); }).join(",") + ")";
  }
  function c4signed(v, m) { if (!m) return "#FFFFFF"; var t = Math.min(1, Math.abs(v) / m); return v >= 0 ? c4mix("#FFFFFF", "#6B8174", t) : c4mix("#FFFFFF", "#1A2B4C", t); }
  function c4heat(v, m) { if (!m) return "#FFFFFF"; var t = Math.max(0, Math.min(1, v / m)); return t < 0.5 ? c4mix("#FFFFFF", "#FFE8A3", 2 * t) : c4mix("#FFE8A3", "#C9A227", 2 * t - 1); }
  function c4nice(v, dp) { // −5, 0.5, 3.11 … with a real minus sign
    dp = dp == null ? 2 : dp;
    var r = Math.round(v * Math.pow(10, dp)) / Math.pow(10, dp);
    var s = Math.abs(r - Math.round(r)) < 1e-9 ? String(Math.round(r)) : String(+r.toFixed(dp));
    if (s === "-0") s = "0";
    return s.replace("-", "−");
  }
  function c4conv(X, K, s) { // valid cross-correlation, Eq. (4.1); X: H×W, K: f×f
    s = s || 1; var f = K.length, H = X.length, W = X[0].length, Y = [];
    for (var i = 0; i + f <= H; i += s) { var row = []; for (var j = 0; j + f <= W; j += s) { var t = 0; for (var u = 0; u < f; u++) for (var v = 0; v < f; v++) t += K[u][v] * X[i + u][j + v]; row.push(t); } Y.push(row); }
    return Y;
  }
  function c4absMax(M) { var m = 0; M.forEach(function (r) { r.forEach(function (v) { m = Math.max(m, Math.abs(v)); }); }); return m; }
  function c4ink(fill) { // white text on dark fills
    var m = /rgb\((\d+),(\d+),(\d+)\)/.exec(fill || ""); if (!m) return null;
    return (0.299 * m[1] + 0.587 * m[2] + 0.114 * m[3]) / 255 < 0.5 ? "#FFFFFF" : null;
  }
  function c4grid(ctx, x0, y0, M, cs, fill, opt) { // draw a matrix of cells; fill(v, i, j) → colour or null
    opt = opt || {};
    for (var i = 0; i < M.length; i++) for (var j = 0; j < M[i].length; j++) {
      var c = fill(M[i][j], i, j); if (c) { ctx.fillStyle = c; ctx.fillRect(x0 + j * cs, y0 + i * cs, cs, cs); }
      if (opt.grid !== false) { ctx.strokeStyle = opt.gridColor || "rgba(95,99,104,.35)"; ctx.lineWidth = 1; ctx.strokeRect(x0 + j * cs + 0.5, y0 + i * cs + 0.5, cs - 1, cs - 1); }
      if (opt.text) { var t = opt.text(M[i][j], i, j); if (t != null) { ctx.fillStyle = c4ink(c) || opt.textColor || "#202124"; ctx.font = (opt.font || "600 16px ") + FONT; ctx.textAlign = "center"; ctx.textBaseline = "middle"; ctx.fillText(t, x0 + (j + 0.5) * cs, y0 + (i + 0.5) * cs + 1); } }
    }
  }
  function c4frame(ctx, x, y, w, h, color, width, dash) { ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = width || 3; if (dash) ctx.setLineDash(dash); ctx.strokeRect(x, y, w, h); ctx.restore(); }
  function c4label(ctx, text, x, y, opt) { opt = opt || {}; ctx.save(); ctx.font = (opt.font || "600 15px ") + FONT; ctx.fillStyle = opt.color || MUTED; ctx.textAlign = opt.align || "center"; ctx.textBaseline = opt.base || "alphabetic"; ctx.fillText(text, x, y); ctx.restore(); }

  /* =====================================================================
     conv: slide a 3×3 kernel over a 6×6 image, one window at a time (Sec. 4.1)
     ===================================================================== */
  builders.conv = function (d) {
    var IMGS = {
      book: [[3, 0, 1, 2, 7, 4], [1, 5, 8, 9, 3, 1], [2, 7, 2, 5, 1, 3], [0, 1, 3, 1, 7, 8], [4, 2, 1, 6, 2, 8], [2, 4, 5, 2, 3, 9]],
      edge: [0, 1, 2, 3, 4, 5].map(function () { return [10, 10, 10, 0, 0, 0]; }),
      flip: [0, 1, 2, 3, 4, 5].map(function () { return [0, 0, 0, 10, 10, 10]; }),
      hedge: [10, 10, 10, 0, 0, 0].map(function (v) { return [v, v, v, v, v, v]; }),
      square: [0, 1, 2, 3, 4, 5].map(function (i) { return [0, 1, 2, 3, 4, 5].map(function (j) { return (i >= 1 && i <= 4 && j >= 1 && j <= 4) ? 10 : 0; }); })
    };
    var n9 = 1 / 9, KERS = {
      vertical: [[1, 0, -1], [1, 0, -1], [1, 0, -1]],
      horizontal: [[1, 1, 1], [0, 0, 0], [-1, -1, -1]],
      sobel: [[1, 0, -1], [2, 0, -2], [1, 0, -1]],
      blur: [[n9, n9, n9], [n9, n9, n9], [n9, n9, n9]],
      identity: [[0, 0, 0], [0, 1, 0], [0, 0, 0]]
    };
    var ctrls = el("div", "ctrls");
    var imS = select("image", [["book", "book example"], ["edge", "bright | dark"], ["flip", "dark | bright"], ["hedge", "bright above dark"], ["square", "bright square (both edges)"]], attr(d, "image", "book"));
    var kS = select("kernel", [["vertical", "vertical edge"], ["horizontal", "horizontal edge"], ["sobel", "Sobel (vertical)"], ["blur", "box blur 1/9"], ["identity", "identity"]], attr(d, "kernel", "vertical"));
    var pos = slider("window", 1, 16, 1, +attr(d, "pos", 1), function (v) { return v + " / 16"; });
    var bPrev = button("◀"), bNext = button("▶"), bAll = button("Show all 16");
    [imS.wrap, kS.wrap, pos.wrap, bPrev, bNext, bAll].forEach(function (e) { ctrls.appendChild(e); });
    var main = canvas(1100, 330);
    var info = el("div", "hint"); info.style.fontSize = "17px";
    d.appendChild(ctrls); d.appendChild(main.cv); d.appendChild(info);
    function kText(v) { return Math.abs(v - n9) < 1e-12 ? "1/9" : c4nice(v); }
    function draw() {
      var X = IMGS[imS.input.value], K = KERS[kS.input.value], Y = c4conv(X, K), k = +pos.input.value - 1, wi = Math.floor(k / 4), wj = k % 4;
      var ctx = main.ctx; ctx.clearRect(0, 0, 1100, 330);
      var cs = 42, x0 = 14, y0 = 34;
      c4label(ctx, "image X (6×6)", x0 + 3 * cs, 22);
      c4grid(ctx, x0, y0, X, cs, function () { return "#EEF4FE"; }, { text: function (v) { return c4nice(v); } });
      c4frame(ctx, x0 + wj * cs, y0 + wi * cs, 3 * cs, 3 * cs, PINK, 4);
      // kernel
      var kx = 318, ky = y0 + 63;
      c4label(ctx, "∗", 290, y0 + 3 * cs + 8, { font: "700 34px " });
      c4label(ctx, "kernel K", kx + 63, ky - 12);
      c4grid(ctx, kx, ky, K, cs, function (v) { return c4signed(v, 2.2); }, { text: kText, font: "700 15px " });
      // element-wise products of the current window
      var P = [0, 1, 2].map(function (u) { return [0, 1, 2].map(function (v) { return K[u][v] * X[wi + u][wj + v]; }); });
      var px = 520, pc = 58;
      c4label(ctx, "=", 488, y0 + 3 * cs + 8, { font: "700 30px " });
      c4label(ctx, "window ⊙ kernel", px + 1.5 * pc, ky - 12);
      c4grid(ctx, px, ky, P, pc, function (v) { return c4signed(v, Math.max(1, c4absMax(P))); }, {
        text: function (v, u, w) { return c4nice(X[wi + u][wj + w]) + "·" + kText(K[u][w]); }, font: "500 13px "
      });
      var sum = Y[wi][wj];
      c4label(ctx, "add up (b = 0):  " + c4nice(sum), px + 1.5 * pc, ky + 3 * pc + 26, { font: "700 18px ", color: PINK });
      // output feature map
      var ox = 800, oc = 58, oy = y0 + 1;
      c4label(ctx, "→", 778, y0 + 3 * cs + 8, { font: "700 28px " });
      c4label(ctx, "feature map Y (4×4)", ox + 2 * oc, 22);
      var m = Math.max(1e-9, c4absMax(Y));
      c4grid(ctx, ox, oy, Y, oc, function (v, i, j) { return i * 4 + j <= k ? c4signed(v, m) : "#F8F9FA"; }, {
        text: function (v, i, j) { return i * 4 + j <= k ? c4nice(v, 1) : null; }, font: "700 17px ",
        textColor: "#202124"
      });
      c4frame(ctx, ox + wj * oc, oy + wi * oc, oc, oc, PINK, 4);
      // text below
      var name = kS.input.value, img = imS.input.value, msg;
      if (name === "vertical" && img === "book") msg = "Left column minus right column of each window. First window: (3+1+2) − (1+8+2) = −5.";
      else if (name === "vertical" && img === "edge") msg = "Windows inside one half give 0; windows across the edge give 30: every row is (0, 30, 30, 0).";
      else if (name === "vertical" && img === "flip") msg = "Dark on the left: the stripe becomes −30. The sign tells the direction of the change.";
      else if (name === "vertical" && img === "hedge") msg = "A horizontal edge: the vertical-edge kernel sees no left–right change, so the map is all 0.";
      else if (name === "vertical" && img === "square") msg = "Left side of the square gives −, right side gives +; the top and bottom edges give 0. Switch to the horizontal kernel.";
      else if (name === "horizontal" && img === "square") msg = "Now the top edge gives − and the bottom edge gives +; the left and right sides give 0. Each kernel finds only its own edges.";
      else if (name === "horizontal") msg = "Top row minus bottom row: responds to horizontal edges (change from top to bottom).";
      else if (name === "blur") msg = "All weights 1/9: each output is the window's mean, a smoothed copy of the image.";
      else if (name === "identity") msg = "Only the centre weight is 1: the output copies the image (without its border).";
      else msg = "Sobel weights the middle row twice: a vertical-edge detector that is less sensitive to noise.";
      info.innerHTML = "<b>Y<sub>" + (wi + 1) + (wj + 1) + "</sub> = " + c4nice(sum) + "</b> &nbsp;·&nbsp; " + msg;
    }
    function go(v) { pos.input.value = Math.max(1, Math.min(16, v)); pos.refresh(); draw(); }
    pos.input.addEventListener("input", draw);
    imS.input.addEventListener("change", draw); kS.input.addEventListener("change", draw);
    bPrev.addEventListener("click", function () { go(+pos.input.value - 1); });
    bNext.addEventListener("click", function () { go(+pos.input.value + 1); });
    bAll.addEventListener("click", function () { go(16); });
    draw();
    return draw;
  };

  /* =====================================================================
     conv-size: output size, parameters and MACs of one conv layer (Sec. 4.2)
     ===================================================================== */
  builders["conv-size"] = function (d) {
    var CH = [1, 3, 6, 10, 16, 32, 64, 128, 256, 512];
    var ctrls = el("div", "ctrls");
    var sn = slider("input n", 3, 32, 1, +attr(d, "n", 7)), sf = slider("kernel f", 1, 7, 1, +attr(d, "f", 3)),
        sp = slider("padding p", 0, 3, 1, +attr(d, "p", 0)), ss = slider("stride s", 1, 4, 1, +attr(d, "s", 2));
    var ci = slider("C_in", 0, CH.length - 1, 1, CH.indexOf(+attr(d, "cin", 3)), function (k) { return CH[k]; }),
        co = slider("C_out", 0, CH.length - 1, 1, CH.indexOf(+attr(d, "cout", 10)), function (k) { return CH[k]; });
    [sn, sf, sp, ss, ci, co].forEach(function (s) { s.input.style.width = "120px"; ctrls.appendChild(s.wrap); });
    var pre = el("div", "ctrls");
    [["edge example", 6, 3, 0, 1], ["same padding", 6, 3, 1, 1], ["stride 2", 7, 3, 0, 2], ["the floor bites", 8, 3, 0, 2], ["5×5, same", 9, 5, 2, 1]].forEach(function (q) {
      var b = button(q[0]); pre.appendChild(b);
      b.addEventListener("click", function () { sn.input.value = q[1]; sf.input.value = q[2]; sp.input.value = q[3]; ss.input.value = q[4]; [sn, sf, sp, ss].forEach(function (s) { s.refresh(); }); draw(); });
    });
    var main = canvas(720, 400), side = el("div", "side");
    var ro = readout([["output size", "o"], ["", "eq"], ["same size as input?", "same"], ["dropped by the floor", "drop"], ["parameters", "par"], ["", "pareq"], ["multiply–adds", "mac"]]);
    side.appendChild(ro.el);
    side.appendChild(el("div", "legend-row", '<span><i class="key" style="background:#AECBFA"></i>image</span><span><i class="key" style="background:#fff;border:1px dashed #5F6368"></i>zero padding</span><span><i class="key" style="background:#F8C9C4"></i>never covered</span><span><i class="key" style="background:#C6F6D5"></i>output</span>'));
    var body = el("div", "demo-body"); body.appendChild(main.cv); body.appendChild(side);
    d.appendChild(ctrls); d.appendChild(pre); d.appendChild(body);
    function draw() {
      var n = +sn.input.value, f = +sf.input.value, p = +sp.input.value, s = +ss.input.value, Cin = CH[+ci.input.value], Cout = CH[+co.input.value];
      var N = n + 2 * p, ctx = main.ctx; ctx.clearRect(0, 0, 720, 400);
      var cs = Math.min(34, Math.floor(350 / N)), x0 = 16, y0 = 30;
      c4label(ctx, "padded input (" + N + "×" + N + ")", x0 + N * cs / 2, 20);
      if (f > N) {
        c4label(ctx, "The kernel is bigger than the padded input: no window fits.", 360, 200, { color: "#EA4335", font: "700 17px " });
        ro.s.o.textContent = "—"; ro.s.eq.textContent = "f > n + 2p"; ro.s.same.textContent = ""; ro.s.drop.textContent = ""; ro.s.par.textContent = ""; ro.s.pareq.textContent = ""; ro.s.mac.textContent = "";
        return;
      }
      var kmax = Math.floor((N - f) / s), no = kmax + 1, covered = kmax * s + f, drop = N - covered;
      for (var i = 0; i < N; i++) for (var j = 0; j < N; j++) {
        var pad = i < p || j < p || i >= N - p || j >= N - p, unc = i >= covered || j >= covered;
        ctx.fillStyle = unc ? "#F8C9C4" : (pad ? "#FFFFFF" : "#AECBFA"); ctx.fillRect(x0 + j * cs, y0 + i * cs, cs, cs);
        ctx.save(); ctx.strokeStyle = pad ? "rgba(95,99,104,.5)" : "rgba(255,255,255,.9)"; if (pad) ctx.setLineDash([3, 3]); ctx.lineWidth = 1;
        ctx.strokeRect(x0 + j * cs + 0.5, y0 + i * cs + 0.5, cs - 1, cs - 1); ctx.restore();
        if (pad && cs >= 18) c4label(ctx, "0", x0 + (j + 0.5) * cs, y0 + (i + 0.5) * cs + 1, { base: "middle", font: "500 12px " });
      }
      // windows along the first row: first (solid), second (dashed), last (dotted)
      c4frame(ctx, x0 + 1.5, y0 + 1.5, f * cs - 3, f * cs - 3, PINK, 3);
      if (kmax >= 1) c4frame(ctx, x0 + s * cs + 1.5, y0 + 1.5, f * cs - 3, f * cs - 3, PINK, 2, [6, 4]);
      if (kmax >= 2) c4frame(ctx, x0 + kmax * s * cs + 1.5, y0 + 1.5, f * cs - 3, f * cs - 3, PINK, 2, [2, 3]);
      // window starts along the top edge
      ctx.fillStyle = PINK; for (var k = 0; k <= kmax; k++) { ctx.beginPath(); ctx.arc(x0 + (k * s + 0.5) * cs, y0 - 6, 3.5, 0, 2 * Math.PI); ctx.fill(); }
      // output map, same cell size
      var ox = x0 + N * cs + 50, oy = y0;
      c4label(ctx, "→", ox - 25, y0 + Math.min(N, 6) * cs / 2, { font: "700 28px " });
      c4label(ctx, "output (" + no + "×" + no + ")", ox + no * cs / 2, 20);
      for (i = 0; i < no; i++) for (j = 0; j < no; j++) { ctx.fillStyle = "#C6F6D5"; ctx.fillRect(ox + j * cs, oy + i * cs, cs, cs); ctx.strokeStyle = "#fff"; ctx.strokeRect(ox + j * cs + 0.5, oy + i * cs + 0.5, cs - 1, cs - 1); }
      c4frame(ctx, ox + 1.5, oy + 1.5, cs - 3, cs - 3, PINK, 3);
      if (kmax >= 1) c4frame(ctx, ox + cs + 1.5, oy + 1.5, cs - 3, cs - 3, PINK, 2, [6, 4]);
      if (kmax >= 2) c4frame(ctx, ox + kmax * cs + 1.5, oy + 1.5, cs - 3, cs - 3, PINK, 2, [2, 3]);
      ro.s.o.textContent = no + " × " + no;
      ro.s.eq.textContent = "⌊(" + n + " + " + 2 * p + " − " + f + ")/" + s + "⌋ + 1 = ⌊" + (N - f) + "/" + s + "⌋ + 1 = " + no;
      ro.s.same.textContent = no === n ? "yes" : "no" + (s === 1 && f % 2 === 1 ? "  (same needs p = " + (f - 1) / 2 + ")" : "");
      ro.s.same.className = no === n ? "good" : "";
      ro.s.drop.textContent = drop ? drop + " row" + (drop > 1 ? "s" : "") + " and column" + (drop > 1 ? "s" : "") : "none";
      ro.s.drop.className = drop ? "bad" : "";
      var par = (f * f * Cin + 1) * Cout, mac = no * no * Cout * f * f * Cin;
      ro.s.par.textContent = par.toLocaleString("en-US");
      ro.s.pareq.textContent = "(" + f + "·" + f + "·" + Cin + " + 1)·" + Cout + "  (no n in it!)";
      ro.s.mac.textContent = mac.toLocaleString("en-US");
    }
    [sn, sf, sp, ss, ci, co].forEach(function (s) { s.input.addEventListener("input", draw); });
    draw();
    return draw;
  };

  /* =====================================================================
     receptive: stack layers in 1-D and watch the receptive field grow (Eq. 4.6)
     ===================================================================== */
  builders.receptive = function (d) {
    var C3 = { f: 3, s: 1, name: "conv 3×3" }, C5 = { f: 5, s: 1, name: "conv 5×5" }, C7 = { f: 7, s: 1, name: "conv 7×7" },
        P2 = { f: 2, s: 2, name: "max pool 2" }, C3S = { f: 3, s: 2, name: "conv 3×3, s=2" };
    var PRE = { three: [C3, C3, C3], one7: [C7], ours: [C3, C3, P2, C3, C3, P2], strided: [C3, C3S, C3, C3S] };
    var layers = (PRE[attr(d, "preset", "three")] || PRE.three).slice();
    var ctrls = el("div", "ctrls");
    var ps = select("preset", [["three", "three 3×3 convs"], ["one7", "one 7×7 conv"], ["ours", "our FashionMNIST CNN"], ["strided", "convs with stride 2"]], attr(d, "preset", "three"));
    ctrls.appendChild(ps.wrap);
    var adds = [[C3, "+ conv 3×3"], [C5, "+ conv 5×5"], [P2, "+ pool 2"], [C3S, "+ conv 3×3, s=2"]];
    adds.forEach(function (a) { var b = button(a[1]); ctrls.appendChild(b); b.addEventListener("click", function () { if (layers.length < 8) { layers.push(a[0]); draw(); } }); });
    var bUndo = button("remove top layer"); ctrls.appendChild(bUndo);
    bUndo.addEventListener("click", function () { if (layers.length > 1) { layers.pop(); draw(); } });
    ps.input.addEventListener("change", function () { layers = PRE[ps.input.value].slice(); draw(); });
    var main = canvas(700, 400), side = el("div", "side");
    var tbl = el("table", "cm"); tbl.style.fontSize = "15px";
    var big = readout([["top unit sees", "r"], ["neighbours are", "j"]]);
    side.appendChild(big.el); side.appendChild(tbl);
    var body = el("div", "demo-body"); body.appendChild(main.cv); body.appendChild(side);
    d.appendChild(ctrls); d.appendChild(body);
    function draw() {
      var L = layers.length, r = [1], j = [1];
      layers.forEach(function (l, i) { r.push(r[i] + (l.f - 1) * j[i]); j.push(j[i] * l.s); });
      var R = r[L];
      // which units of each layer the top unit depends on (indices in that layer)
      var lo = [], hi = []; lo[L] = 0; hi[L] = 0;
      for (var l = L; l >= 1; l--) { lo[l - 1] = lo[l] * layers[l - 1].s; hi[l - 1] = hi[l] * layers[l - 1].s + layers[l - 1].f - 1; }
      var ctx = main.ctx; ctx.clearRect(0, 0, 760, 400);
      var left = 118, width = 560, cs = Math.min(30, width / (R + 4)), rowH = Math.min(62, 340 / (L + 1)), yb = Math.min(385, 215 + L * rowH / 2);
      var X = function (pos) { return left + (pos + 2) * cs; };
      var Yr = function (l) { return yb - l * rowH; };
      // cone
      ctx.fillStyle = "rgba(224,0,108,.10)"; ctx.beginPath();
      ctx.moveTo(X((R - 1) / 2) - cs * 0.6, Yr(L) - cs * 0.5); ctx.lineTo(X((R - 1) / 2) + cs * 0.6, Yr(L) - cs * 0.5);
      ctx.lineTo(X(R - 1) + cs * 0.6, Yr(0) + cs * 0.5); ctx.lineTo(X(0) - cs * 0.6, Yr(0) + cs * 0.5); ctx.closePath(); ctx.fill();
      for (l = 0; l <= L; l++) {
        var center = function (i) { return i * j[l] + (r[l] - 1) / 2; }, y = Yr(l), w = Math.max(4, cs * 0.8);
        for (var i = -Math.ceil(3 / j[l]); center(i) <= R + 1; i++) {
          var c = center(i); if (c < -2) continue;
          var inside = i >= lo[l] && i <= hi[l];
          ctx.fillStyle = inside ? (l === 0 ? "#AECBFA" : "#C6F6D5") : "#E8EAED";
          ctx.fillRect(X(c) - w / 2, y - w / 2, w, w);
          if (l === L && i === 0) c4frame(ctx, X(c) - w / 2, y - w / 2, w, w, PINK, 3);
        }
        c4label(ctx, l === 0 ? "input" : layers[l - 1].name, left - 10, y + 5, { align: "right", font: "600 14px " });
      }
      c4label(ctx, "the top unit depends on " + R + " input pixel" + (R > 1 ? "s" : ""), X((R - 1) / 2), 18, { color: PINK, font: "700 16px " });
      big.s.r.textContent = R + " × " + R + " pixels (in 2-D)";
      big.s.j.textContent = j[L] + " pixel" + (j[L] > 1 ? "s" : "") + " apart";
      var td = "<td style='width:46px;height:28px'>", tn = "<td style='width:auto;height:28px;white-space:nowrap;font-family:var(--font);font-size:14px;text-align:left;padding:0 8px'>";
      var h = "<tr><th>layer</th><th>f</th><th>s</th><th>r</th><th>j</th></tr><tr>" + tn + "input</td>" + td + "–</td>" + td + "–</td>" + td + "1</td>" + td + "1</td></tr>";
      layers.forEach(function (ly, i) { h += "<tr>" + tn + ly.name + "</td>" + td + ly.f + "</td>" + td + ly.s + "</td><td style='width:46px;height:28px;color:" + PINK + "'>" + r[i + 1] + "</td>" + td + j[i + 1] + "</td></tr>"; });
      tbl.innerHTML = h;
    }
    draw();
    return draw;
  };

  /* =====================================================================
     shift: equivariance vs invariance, CNN features vs a dense unit (Sec. 4.2, 4.4)
     ===================================================================== */
  builders.shift = function (d) {
    var S = 20, base = [];
    for (var i = 0; i < S; i++) { base.push([]); for (var j = 0; j < S; j++) base[i].push(0); }
    // a small T-shirt: sleeves, body, a darker stripe, a neck opening
    for (i = 4; i <= 16; i++) for (j = 5; j <= 11; j++) base[i][j] = 0.9;
    for (i = 4; i <= 7; i++) for (j = 2; j <= 14; j++) base[i][j] = 0.9;
    for (j = 5; j <= 11; j++) base[11][j] = 0.35;
    base[4][7] = base[4][8] = base[4][9] = 0; base[5][8] = 0;
    function shifted(t) { return base.map(function (row) { return row.map(function (v, j) { var k = j - t; return k >= 0 && k < S ? row[k] : 0; }); }); }
    var Kv = [[1, 0, -1], [1, 0, -1], [1, 0, -1]], Kh = [[1, 1, 1], [0, 0, 0], [-1, -1, -1]];
    var neg = function (K) { return K.map(function (r) { return r.map(function (v) { return -v; }); }); };
    var relu = function (M) { return M.map(function (r) { return r.map(function (v) { return Math.max(0, v); }); }); };
    var pool = function (M) { var o = []; for (var i = 0; i + 1 < M.length; i += 2) { var r = []; for (var j = 0; j + 1 < M[0].length; j += 2) r.push(Math.max(M[i][j], M[i][j + 1], M[i + 1][j], M[i + 1][j + 1])); o.push(r); } return o; };
    var gap = function (M) { var s = 0, n = 0; M.forEach(function (r) { r.forEach(function (v) { s += v; n++; }); }); return s / n; };
    var KS = [Kv, neg(Kv), Kh], KN = ["vertical edges, bright | dark", "vertical edges, dark | bright", "horizontal edges, bright above dark"];
    function feats(X) { return KS.map(function (K) { var a = relu(c4conv(X, K)), p = pool(a); return { a: a, p: p, g: gap(p) }; }); }
    // a dense unit: one weight per pixel, matched to the centred shirt
    var mean = gap(base), w = base.map(function (r) { return r.map(function (v) { return v - mean; }); });
    var dense = function (X) { var s = 0; X.forEach(function (r, i) { r.forEach(function (v, j) { s += w[i][j] * v; }); }); return s; };
    var d0 = dense(base), F0 = feats(base);
    var ctrls = el("div", "ctrls");
    var sh = slider("shift right by", -2, 4, 1, +attr(d, "t", 0), function (v) { return v + " px"; });
    ctrls.appendChild(sh.wrap);
    ctrls.appendChild(el("span", "hint", "pink line = where the sleeve's right edge was before the shift"));
    var main = canvas(1100, 300);
    var ro = el("div"); ro.style.cssText = "display:grid;grid-template-columns:1fr 1fr 1fr;gap:16px;font-size:17px";
    var cA = el("div", "read"), cB = el("div", "read"), cC = el("div", "read");
    [cA, cB, cC].forEach(function (c) { ro.appendChild(c); });
    d.appendChild(ctrls); d.appendChild(main.cv); d.appendChild(ro);
    function draw() {
      var t = +sh.input.value, X = shifted(t), F = feats(X), ctx = main.ctx; ctx.clearRect(0, 0, 1100, 300);
      var cs = 11, y0 = 40;
      c4label(ctx, "input (20×20)", 10 + 110, 26);
      c4grid(ctx, 10, y0, X, cs, function (v) { return c4mix("#FFFFFF", "#3B5BA9", v); }, { gridColor: "rgba(95,99,104,.12)" });
      ctx.save(); ctx.strokeStyle = PINK; ctx.lineWidth = 2; ctx.setLineDash([4, 3]); ctx.beginPath(); ctx.moveTo(10 + 15 * cs, y0 - 4); ctx.lineTo(10 + 15 * cs, y0 + S * cs + 4); ctx.stroke(); ctx.restore();
      // conv map (left-edge channel), equivariant
      var A = F[0].a, mA = Math.max(1e-9, c4absMax(F0[0].a));
      c4label(ctx, "conv + ReLU: vertical edges (18×18)", 270 + 99, 26);
      c4grid(ctx, 270, y0 + 11, A, cs, function (v) { return c4signed(v, mA); }, { gridColor: "rgba(95,99,104,.12)" });
      ctx.save(); ctx.strokeStyle = PINK; ctx.lineWidth = 2; ctx.setLineDash([4, 3]); ctx.beginPath(); ctx.moveTo(270 + 15 * cs, y0 + 7); ctx.lineTo(270 + 15 * cs, y0 + 11 + 18 * cs + 4); ctx.stroke(); ctx.restore();
      // pooled
      c4label(ctx, "max pool 2 (9×9)", 510 + 99, 26);
      c4grid(ctx, 510, y0 + 11, F[0].p, 22, function (v) { return c4signed(v, mA); }, { gridColor: "rgba(95,99,104,.2)" });
      // GAP features as bars (unshifted values ghosted)
      var bx = 760, by = y0 + 10, gm = Math.max.apply(null, F0.map(function (f) { return f.g; })) * 1.4;
      c4label(ctx, "GAP: one number per channel", bx + 160, 26);
      F.forEach(function (f, k) {
        var y = by + k * 62;
        c4label(ctx, KN[k], bx, y + 14, { align: "left", font: "600 14px " });
        ctx.fillStyle = "#E8EAED"; ctx.fillRect(bx, y + 22, 300, 22);
        ctx.fillStyle = "#6B8174"; ctx.fillRect(bx, y + 22, 300 * f.g / gm, 22);
        ctx.strokeStyle = PINK; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(bx + 300 * F0[k].g / gm, y + 18); ctx.lineTo(bx + 300 * F0[k].g / gm, y + 48); ctx.stroke();
        c4label(ctx, f.g.toFixed(3), bx + 306, y + 39, { align: "left", font: "700 14px ", color: "#202124" });
      });
      c4label(ctx, "pink tick = value with no shift", bx + 150, by + 3 * 62 + 14, { font: "500 13px " });
      // readouts
      var err = 0; for (var i2 = 0; i2 < 18; i2++) for (var j2 = 0; j2 < 18; j2++) { var k2 = j2 - t; if (k2 >= 0 && k2 < 18) err = Math.max(err, Math.abs(A[i2][j2] - F0[0].a[i2][k2])); }
      cA.innerHTML = "<b>conv map vs shifted original</b><span class='" + (err < 1e-9 ? "good" : "bad") + "'>" + (err < 1e-9 ? "identical: equivariant" : "differs") + "</span>";
      var dg = Math.max.apply(null, F.map(function (f, k) { return Math.abs(f.g - F0[k].g) / F0[k].g; }));
      cB.innerHTML = "<b>CNN features (GAP) change by</b><span class='" + (dg < 0.15 ? "good" : "bad") + "'>" + (100 * dg).toFixed(1) + "%</span>";
      var dr = dense(X) / d0;
      cC.innerHTML = "<b>dense unit (one weight per pixel)</b><span class='" + (dr > 0.85 ? "good" : "bad") + "'>" + (100 * dr).toFixed(0) + "% of its response</span>";
    }
    sh.input.addEventListener("input", draw);
    draw();
    return draw;
  };

  /* =====================================================================
     gradcam: Grad-CAM in six steps on two 2×2 maps (Sec. 4.5)
     ===================================================================== */
  builders.gradcam = function (d) {
    var CASES = {
      gap: { A: [[[1, 0], [2, 1]], [[0, 3], [1, 0]]], G: [[[0.5, 0.5], [0.5, 0.5]], [[-0.25, -0.25], [-0.25, -0.25]]], w: [2, -1] },
      deep: { A: [[[1, 0], [2, 1]], [[0, 3], [1, 0]]], G: [[[0.4, 0.1], [0.6, 0.5]], [[-0.2, -0.6], [0, -0.4]]] }
    };
    var ctrls = el("div", "ctrls");
    var hs = select("head", [["gap", "GAP head, w = (2, −1)"], ["deep", "deeper head (book figure)"]], attr(d, "head", "deep"));
    var st = slider("step", 1, 6, 1, +attr(d, "step", 6));
    var bN = button("next step ▶"), bSm = button("explain p^c instead of y^c");
    var pc = slider("p^c", 0.5, 0.999, 0.001, 0.9, function (v) { return v.toFixed(3); });
    pc.wrap.style.display = "none";
    [hs.wrap, st.wrap, bN, bSm, pc.wrap].forEach(function (e) { ctrls.appendChild(e); });
    var grid = el("div", "gc"); d.appendChild(ctrls); d.appendChild(grid);
    var foot = el("div", "hint"); foot.style.fontSize = "17px"; d.appendChild(foot);
    var useP = false;
    var TITLES = ["feature maps A<sup>k</sup>", "gradients ∂y<sup>c</sup>/∂A<sup>k</sup>", "weights α<sub>k</sub> = GAP of the gradients", "weighted sum Σ<sub>k</sub> α<sub>k</sub>A<sup>k</sup>", "ReLU: keep positive evidence", "upsample onto the image"];
    var pans = TITLES.map(function (t, i) { var p = el("div", "pan"); p.innerHTML = "<h4><span class='gcn'>" + (i + 1) + "</span>" + t + "</h4>"; var b = el("div", "gcb"); p.appendChild(b); grid.appendChild(p); return b; });
    var up = canvas(150, 150);
    function mg(M, fill, cap) {
      var h = "<div class='gcm'><table class='mgrid'>";
      M.forEach(function (r) { h += "<tr>" + r.map(function (v) { var f = fill(v), k = c4ink(f); return "<td style='background:" + f + (k ? ";color:" + k : "") + "'>" + c4nice(v, 3) + "</td>"; }).join("") + "</tr>"; });
      return h + "</table><div class='cap'>" + cap + "</div></div>";
    }
    function draw() {
      var C = CASES[hs.input.value], step = +st.input.value, p = +pc.input.value, sc = useP ? p * (1 - p) : 1;
      var G = C.G.map(function (M) { return M.map(function (r) { return r.map(function (v) { return v * sc; }); }); });
      var alpha = G.map(function (M) { return (M[0][0] + M[0][1] + M[1][0] + M[1][1]) / 4; });
      var Sm = [0, 1].map(function (i) { return [0, 1].map(function (j) { return alpha[0] * C.A[0][i][j] + alpha[1] * C.A[1][i][j]; }); });
      var Lc = Sm.map(function (r) { return r.map(function (v) { return Math.max(0, v); }); });
      var green = function () { return "#C6F6D5"; }, pinkS = function (v) { return v === 0 ? "#fff" : (v > 0 ? "#FCE4EC" : "#EBF0F8"); };
      var m0 = 0.9; // fixed colour scale (the y^c case), so saturation shows as fading
      pans[0].innerHTML = mg(C.A[0], green, "A<sup>1</sup>") + mg(C.A[1], green, "A<sup>2</sup>");
      pans[1].innerHTML = mg(G[0], pinkS, "∂y<sup>c</sup>/∂A<sup>1</sup>") + mg(G[1], pinkS, "∂y<sup>c</sup>/∂A<sup>2</sup>");
      pans[2].innerHTML = "<div class='gca'>α<sub>1</sub> = " + c4nice(alpha[0], 4) + "</div><div class='gca'>α<sub>2</sub> = " + c4nice(alpha[1], 4) + "</div>" +
        (hs.input.value === "gap" && !useP ? "<div class='cap' style='width:100%'>= w<sup>c</sup>/Z = (2, −1)/4</div>" : "");
      pans[3].innerHTML = mg(Sm, function (v) { return c4signed(v, m0); }, c4nice(alpha[0], 3) + "·A<sup>1</sup> + (" + c4nice(alpha[1], 3) + ")·A<sup>2</sup>");
      pans[4].innerHTML = mg(Lc, function (v) { return c4heat(v, m0); }, "L<sup>c</sup><sub>Grad-CAM</sub>") +
        (hs.input.value === "gap" && !useP ? mg([[2, -3], [3, 2]], function (v) { return c4signed(v, 3.5); }, "CAM M<sub>c</sub> = 2A<sup>1</sup> − A<sup>2</sup>") : "");
      pans[5].innerHTML = ""; pans[5].appendChild(up.cv);
      var ctx = up.ctx; ctx.clearRect(0, 0, 150, 150);
      // a faint 'object' under the heat: the bottom-left and the left column
      for (var i = 0; i < 8; i++) for (var j = 0; j < 8; j++) {
        var u = Math.min(Math.max((i + 0.5) / 4 - 0.5, 0), 1), v = Math.min(Math.max((j + 0.5) / 4 - 0.5, 0), 1);
        var val = (1 - u) * (1 - v) * Lc[0][0] + (1 - u) * v * Lc[0][1] + u * (1 - v) * Lc[1][0] + u * v * Lc[1][1];
        ctx.fillStyle = c4heat(val, m0); ctx.fillRect(3 + j * 18, 3 + i * 18, 18, 18);
      }
      ctx.strokeStyle = "#AECBFA"; ctx.lineWidth = 3; ctx.strokeRect(3, 3, 144, 144);
      pans.forEach(function (b, i) { b.parentNode.classList.toggle("off", i >= step); });
      var mx = Math.max(Lc[0][0], Lc[0][1], Lc[1][0], Lc[1][1]);
      if (useP) foot.innerHTML = "Explaining the probability p<sup>c</sup> multiplies every gradient by p<sup>c</sup>(1 − p<sup>c</sup>) = <b>" + c4nice(sc, 4) + "</b> (two-class head). Largest map value: <b>" + c4nice(mx, 4) + "</b>. Push p<sup>c</sup> towards 1: the softmax saturates and the map goes blank. Use the score y<sup>c</sup>.";
      else if (hs.input.value === "gap") foot.innerHTML = "GAP head: every gradient of map k is w<sup>c</sup><sub>k</sub>/Z, so Grad-CAM = ReLU(CAM)/4. The top-right cell is evidence <b>against</b> the class: CAM shows −3, Grad-CAM shows 0.";
      else foot.innerHTML = "Deeper head: the gradients vary over the map, and the GAP in step 3 turns them into one weight per channel. Result: ReLU(0.4·A<sup>1</sup> − 0.3·A<sup>2</sup>).";
    }
    st.input.addEventListener("input", draw); hs.input.addEventListener("change", draw); pc.input.addEventListener("input", draw);
    bN.addEventListener("click", function () { st.input.value = +st.input.value >= 6 ? 1 : +st.input.value + 1; st.refresh(); draw(); });
    bSm.addEventListener("click", function () { useP = !useP; bSm.classList.toggle("on", useP); pc.wrap.style.display = useP ? "" : "none"; draw(); });
    draw();
    return draw;
  };

  /* =====================================================================
     mlp-play: a small MLP trained live by backprop on 2-D toy data (Ch 2)
     full-batch gradient descent on the mean binary cross-entropy;
     the backward pass is exactly Eq. (2.8): δ ← (δW) ⊙ φ'(z)
     ===================================================================== */
  builders["mlp-play"] = function (d) {
    var ACT = {
      relu: [function (z) { return z > 0 ? z : 0; }, function (z) { return z > 0 ? 1 : 0; }],
      tanh: [Math.tanh, function (z, h) { return 1 - h * h; }],
      sigmoid: [function (z) { return 1 / (1 + Math.exp(-z)); }, function (z, h) { return h * (1 - h); }],
      linear: [function (z) { return z; }, function () { return 1; }]
    };
    var X, Y, W, B, f, df, it, hist, timer = null, seed = 1;
    function makeData(kind) {
      var r = rng(11), n = 200, i, t, rad;
      X = []; Y = [];
      if (kind === "xor") {
        while (X.length < n) { var a = 2 * r() - 1, b = 2 * r() - 1; if (Math.abs(a) < 0.06 || Math.abs(b) < 0.06) continue; X.push([a, b]); Y.push(a * b > 0 ? 1 : 0); }
      } else if (kind === "circle") {
        for (i = 0; i < n; i++) { var inner = i % 2 === 0; rad = inner ? 0.5 * Math.sqrt(r()) : 0.7 + 0.3 * r(); t = 2 * Math.PI * r(); X.push([rad * Math.cos(t), rad * Math.sin(t)]); Y.push(inner ? 1 : 0); }
      } else {
        for (i = 0; i < n / 2; i++) {
          t = (0.25 + 0.75 * i / (n / 2 - 1)) * 3.5 * Math.PI; rad = t / (3.5 * Math.PI);
          X.push([rad * Math.cos(t) + 0.04 * r.normal(), rad * Math.sin(t) + 0.04 * r.normal()]); Y.push(1);
          X.push([-rad * Math.cos(t) + 0.04 * r.normal(), -rad * Math.sin(t) + 0.04 * r.normal()]); Y.push(0);
        }
      }
    }
    function init() {
      var H = +units.input.value, L = +layers.input.value, sizes = [2], r = rng(seed * 101 + 7), l, j, k;
      for (l = 0; l < L; l++) sizes.push(H); sizes.push(1);
      W = []; B = [];
      for (l = 0; l + 1 < sizes.length; l++) {
        var s = Math.sqrt(2 / sizes[l]), Wl = [], bl = [];
        for (j = 0; j < sizes[l + 1]; j++) { var row = []; for (k = 0; k < sizes[l]; k++) row.push(s * r.normal()); Wl.push(row); bl.push(0); }
        W.push(Wl); B.push(bl);
      }
      f = ACT[act.input.value][0]; df = ACT[act.input.value][1];
      it = 0; hist = [];
    }
    // forward pass of one input; returns every layer's z and h (hs[0] = x)
    function forward(x) {
      var hs = [x], zs = [], nL = W.length;
      for (var l = 0; l < nL; l++) {
        var Wl = W[l], z = [], h = [];
        for (var j = 0; j < Wl.length; j++) { var s = B[l][j], row = Wl[j], hp = hs[l]; for (var k = 0; k < row.length; k++) s += row[k] * hp[k]; z.push(s); h.push(l < nL - 1 ? f(s) : s); }
        zs.push(z); hs.push(h);
      }
      return { hs: hs, zs: zs };
    }
    function trainStep() {
      var nL = W.length, N = X.length, eta = +lr.input.value, loss = 0, correct = 0, l, j, k;
      var gW = W.map(function (Wl) { return Wl.map(function (r) { return r.map(function () { return 0; }); }); });
      var gB = B.map(function (bl) { return bl.map(function () { return 0; }); });
      for (var i = 0; i < N; i++) {
        var fw = forward(X[i]), z = fw.hs[nL][0], y = Y[i], p = 1 / (1 + Math.exp(-z));
        loss += Math.max(z, 0) - y * z + Math.log(1 + Math.exp(-Math.abs(z)));   // stable BCE on the logit
        if ((p >= 0.5 ? 1 : 0) === y) correct++;
        var delta = [(p - y) / N];                                                // ∂L/∂z at the output: p − y
        for (l = nL - 1; l >= 0; l--) {
          var hp = fw.hs[l];
          for (j = 0; j < delta.length; j++) { gB[l][j] += delta[j]; for (k = 0; k < hp.length; k++) gW[l][j][k] += delta[j] * hp[k]; }
          if (l > 0) {
            var nd = [];
            for (k = 0; k < hp.length; k++) { var s = 0; for (j = 0; j < delta.length; j++) s += delta[j] * W[l][j][k]; nd.push(s * df(fw.zs[l - 1][k], hp[k])); }
            delta = nd;
          }
        }
      }
      for (l = 0; l < nL; l++) for (j = 0; j < W[l].length; j++) { B[l][j] -= eta * gB[l][j]; for (k = 0; k < W[l][j].length; k++) W[l][j][k] -= eta * gW[l][j][k]; }
      it++;
      return { loss: loss / N, acc: correct / N };
    }

    var ctrls = el("div", "ctrls");
    var data = select("data", [["xor", "XOR"], ["circle", "circle"], ["spiral", "spiral"]], attr(d, "data", "xor"));
    var act = select("activation φ", [["relu", "ReLU"], ["tanh", "tanh"], ["sigmoid", "sigmoid"], ["linear", "none (linear)"]], attr(d, "act", "relu"));
    var layers = select("hidden layers", [["1", "1"], ["2", "2"]], attr(d, "layers", "1"));
    var units = slider("units per layer", 1, 16, 1, +attr(d, "units", 4));
    var lr = slider("learning rate η", 0.05, 3, 0.05, +attr(d, "eta", 0.5), function (v) { return v.toFixed(2); });
    var bTrain = button("Train ▶"), bReset = button("New initial weights");
    [data.wrap, act.wrap, layers.wrap, units.wrap, lr.wrap, bTrain, bReset].forEach(function (e) { ctrls.appendChild(e); });
    var main = canvas(400, 400), side = el("div", "side"), curve = canvas(330, 110);
    var ro = readout([["iterations", "it"], ["parameters", "np"], ["training loss (BCE)", "L"], ["training accuracy", "acc"]]);
    side.appendChild(ro.el); side.appendChild(curve.cv);
    side.appendChild(el("div", "hint", "What each unit of hidden layer 1 computes, over the same square (pink = large output):"));
    var tilesWrap = el("div"); tilesWrap.style.cssText = "display:grid;grid-template-columns:repeat(8,58px);gap:6px";
    side.appendChild(tilesWrap);
    var body = el("div", "demo-body"); body.appendChild(main.cv); body.appendChild(side);
    d.appendChild(ctrls); d.appendChild(body);

    var G = 64, R = 1.25;
    var off = document.createElement("canvas"); off.width = G; off.height = G;
    var octx = off.getContext("2d");
    function mix(t, a, b) { return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]; }
    var C0 = [207, 216, 236], C1 = [248, 196, 220], CW = [255, 255, 255];
    function heat(ctx, x0, y0, size, val, signed) {   // val(x, y) → [0,1] (or [−1,1] if signed)
      var img = octx.createImageData(G, G);
      for (var j = 0; j < G; j++) for (var i = 0; i < G; i++) {
        var v = val(-R + 2 * R * (i + 0.5) / G, R - 2 * R * (j + 0.5) / G), c;
        if (signed) c = v >= 0 ? mix(Math.min(1, v), CW, [224, 0, 108]) : mix(Math.min(1, -v), CW, [107, 131, 172]);
        else c = v >= 0.5 ? mix((v - 0.5) * 2, CW, C1) : mix((0.5 - v) * 2, CW, C0);
        var o = 4 * (j * G + i); img.data[o] = c[0]; img.data[o + 1] = c[1]; img.data[o + 2] = c[2]; img.data[o + 3] = 255;
      }
      octx.putImageData(img, 0, 0);
      ctx.save(); ctx.imageSmoothingEnabled = true; ctx.drawImage(off, x0, y0, size, size); ctx.restore();
    }
    var tiles = [];
    function buildTiles() {
      tilesWrap.innerHTML = ""; tiles = [];
      var n = Math.min(8, W[0].length);
      for (var j = 0; j < n; j++) { var c = canvas(58, 58); c.cv.style.borderRadius = "6px"; c.cv.style.boxShadow = "none"; tilesWrap.appendChild(c.cv); tiles.push(c); }
    }
    function draw(last) {
      var ctx = main.ctx; ctx.clearRect(0, 0, 400, 400);
      heat(ctx, 0, 0, 400, function (a, b) { var z = forward([a, b]).hs[W.length][0]; return 1 / (1 + Math.exp(-z)); });
      // decision boundary p = 0.5 is where the colours meet; points on top
      var px = function (v) { return (v + R) / (2 * R) * 400; };
      X.forEach(function (x, i) {
        ctx.beginPath(); ctx.arc(px(x[0]), 400 - px(x[1]), 4.2, 0, 2 * Math.PI);
        ctx.fillStyle = Y[i] ? PINK : NAVY; ctx.fill(); ctx.strokeStyle = "#fff"; ctx.lineWidth = 1.2; ctx.stroke();
      });
      // hidden-unit tiles: h_j(x) of layer 1, scaled by its largest |value| on the square
      tiles.forEach(function (c, j) {
        var vals = [], mx = 1e-9, g = 16, a, b;
        for (b = 0; b < g; b++) for (a = 0; a < g; a++) { var h = f(B[0][j] + W[0][j][0] * (-R + 2 * R * (a + .5) / g) + W[0][j][1] * (R - 2 * R * (b + .5) / g)); mx = Math.max(mx, Math.abs(h)); }
        heat(c.ctx, 0, 0, 58, function (u, v) { return f(B[0][j] + W[0][j][0] * u + W[0][j][1] * v) / mx; }, true);
      });
      var np = 0; W.forEach(function (Wl) { np += Wl.length * (Wl[0].length + 1); });
      ro.s.it.textContent = it; ro.s.np.textContent = np;
      var st = last || evalAll();
      ro.s.L.textContent = st.loss.toFixed(3);
      ro.s.acc.textContent = (100 * st.acc).toFixed(1) + "%"; ro.s.acc.className = st.acc > 0.97 ? "good" : "";
      // loss curve
      var c2 = curve.ctx; c2.clearRect(0, 0, 330, 110);
      var Q = new Plot(c2, { x: 44, y: 8, w: 276, h: 74 }, [0, Math.max(500, it)], [0, 1]);
      Q.axes([0, Math.max(500, it)], [0, 0.5, 1], "iteration", "loss", null);
      if (hist.length > 1) Q.line(hist.map(function (h) { return h[0]; }), hist.map(function (h) { return Math.min(1, h[1]); }), PINK, 2);
    }
    function evalAll() {
      var loss = 0, correct = 0, nL = W.length;
      X.forEach(function (x, i) { var z = forward(x).hs[nL][0], y = Y[i]; loss += Math.max(z, 0) - y * z + Math.log(1 + Math.exp(-Math.abs(z))); if ((z >= 0 ? 1 : 0) === y) correct++; });
      return { loss: loss / X.length, acc: correct / X.length };
    }
    function stop() { if (timer) { clearInterval(timer); timer = null; } bTrain.textContent = "Train ▶"; bTrain.classList.remove("on"); }
    function reset() { stop(); init(); buildTiles(); var s = evalAll(); hist = [[0, s.loss]]; draw(s); }
    function start() {
      if (timer) { stop(); return; }
      bTrain.textContent = "Pause ❚❚"; bTrain.classList.add("on");
      timer = setInterval(function () {
        var s;
        for (var k = 0; k < 10; k++) { s = trainStep(); if (it % 10 === 0) hist.push([it, s.loss]); }
        draw(s);
        if (it >= 4000) stop();
      }, 30);
    }
    makeData(data.input.value); reset();
    bTrain.addEventListener("click", start);
    bReset.addEventListener("click", function () { seed++; reset(); });
    data.input.addEventListener("change", function () { makeData(data.input.value); reset(); });
    [act.input, layers.input].forEach(function (e) { e.addEventListener("change", reset); });
    units.input.addEventListener("input", reset);
    return function () { draw(); };
  };

  /* =====================================================================
     lr1d: gradient descent on L(w) = w², w ← (1 − 2η) w  (Sec. 2.2)
     ===================================================================== */
  builders.lr1d = function (d) {
    var ctrls = el("div", "ctrls");
    var eta = slider("learning rate η", 0.01, 1.1, 0.01, +attr(d, "eta", 0.05), function (v) { return v.toFixed(2); });
    var bStep = button("Step"), bRun = button("Run 8 steps"), bReset = button("Reset");
    [eta.wrap, bStep, bRun, bReset].forEach(function (e) { ctrls.appendChild(e); });
    var main = canvas(600, 360), side = el("div", "side"), mini = canvas(330, 190);
    var ro = readout([["step k", "k"], ["w", "w"], ["L(w) = w²", "L"], ["each step × (1 − 2η)", "f"], ["status", "st"]]);
    side.appendChild(ro.el); side.appendChild(mini.cv);
    var body = el("div", "demo-body"); body.appendChild(main.cv); body.appendChild(side);
    d.appendChild(ctrls); d.appendChild(body);
    var ws = [1.5];
    function draw() {
      var e = +eta.input.value, fac = 1 - 2 * e, ctx = main.ctx; ctx.clearRect(0, 0, 600, 360);
      var P = new Plot(ctx, { x: 50, y: 12, w: 530, h: 300 }, [-3.6, 3.6], [0, 12]);
      P.axes([-3, -2, -1, 0, 1, 2, 3], [0, 4, 8, 12], "weight w", "loss L(w)");
      P.clip();
      var gx = [], gy = []; for (var k = 0; k <= 200; k++) { var x = -3.6 + 7.2 * k / 200; gx.push(x); gy.push(x * x); }
      P.line(gx, gy, MUTED, 2);
      P.line(ws, ws.map(function (w) { return w * w; }), PINK, 2);
      ws.forEach(function (w, i) { P.dot(w, w * w, i === 0 ? 7 : 5, i === 0 ? NAVY : PINK, "#fff"); });
      ctx.restore();
      var w = ws[ws.length - 1];
      ro.s.k.textContent = ws.length - 1; ro.s.w.textContent = fmtNum(w); ro.s.L.textContent = fmtNum(w * w);
      ro.s.f.textContent = fac.toFixed(2);
      var st, cls = "";
      if (Math.abs(fac) < 1) { st = fac < 0 ? "converges, flipping sign" : (fac < 0.5 ? "converges fast" : "converges slowly"); cls = "good"; }
      else if (Math.abs(fac) === 1) st = "never gets closer";
      else { st = "diverges"; cls = "bad"; }
      ro.s.st.textContent = st; ro.s.st.className = cls;
      var c2 = mini.ctx; c2.clearRect(0, 0, 330, 190);
      var Q = new Plot(c2, { x: 46, y: 10, w: 270, h: 140 }, [0, Math.max(8, ws.length - 1)], [-4, 4]);
      Q.axes([0, 2, 4, 6, 8], [-4, -2, 0, 2, 4], "step k", "w");
      Q.line([0, Math.max(8, ws.length - 1)], [0, 0], LINE, 1);
      Q.clip(); Q.line(ws.map(function (w, i) { return i; }), ws, PINK, 2); ws.forEach(function (w, i) { Q.dot(i, w, 3.5, PINK); }); c2.restore();
    }
    function step() { var w = ws[ws.length - 1]; if (Math.abs(w) > 1e3) return; ws.push(w - +eta.input.value * 2 * w); draw(); }
    var timer = null;
    bStep.addEventListener("click", step);
    bRun.addEventListener("click", function () { if (timer) return; var n = 0; timer = setInterval(function () { step(); if (++n >= 8) { clearInterval(timer); timer = null; } }, 260); });
    bReset.addEventListener("click", function () { ws = [1.5]; draw(); });
    eta.input.addEventListener("input", function () { ws = [1.5]; draw(); });
    draw();
    return draw;
  };

  /* =====================================================================
     minibatch: GD with batch size B on the MSE of ŷ = w·x + b  (Sec. 2.2)
     same data as the book's ch02-sgd-paths figure (N = 256, slope 1.5, intercept 0.5)
     ===================================================================== */
  builders.minibatch = function (d) {
    var r = rng(3), N = 256, xs = [], ys = [], i;
    for (i = 0; i < N; i++) { var x = 2 * r() - 1; xs.push(x); ys.push(1.5 * x + 0.5 + 0.4 * r.normal()); }
    var Sx = 0, Sxx = 0, Sy = 0, Sxy = 0, Syy = 0;
    for (i = 0; i < N; i++) { Sx += xs[i]; Sxx += xs[i] * xs[i]; Sy += ys[i]; Sxy += xs[i] * ys[i]; Syy += ys[i] * ys[i]; }
    Sx /= N; Sxx /= N; Sy /= N; Sxy /= N; Syy /= N;
    var wS = (Sxy - Sx * Sy) / (Sxx - Sx * Sx), bS = Sy - wS * Sx;
    var loss = function (w, b) { return w * w * Sxx + 2 * w * b * Sx + b * b - 2 * w * Sxy - 2 * b * Sy + Syy; };
    var START = [-1.0, -1.5], COL = { 256: NAVY, 64: GREEN, 16: PINK, 1: BLUE };
    var runs = {}, cur = null, shuf = rng(9);
    function newRun(B) { return { B: B, path: [START.slice()], order: [], pos: N, seen: 0 }; }
    function step(run) {
      if (run.pos + run.B > N) { run.order = []; for (var i = 0; i < N; i++) run.order.push(i); for (i = N - 1; i > 0; i--) { var j = Math.floor(shuf() * (i + 1)), t = run.order[i]; run.order[i] = run.order[j]; run.order[j] = t; } run.pos = 0; }
      var p = run.path[run.path.length - 1], gw = 0, gb = 0, e = +eta.input.value;
      for (var k = 0; k < run.B; k++) { var n = run.order[run.pos + k], res = p[0] * xs[n] + p[1] - ys[n]; gw += 2 * res * xs[n]; gb += 2 * res; }
      run.pos += run.B; run.seen += run.B;
      run.path.push([p[0] - e * gw / run.B, p[1] - e * gb / run.B]);
    }
    var ctrls = el("div", "ctrls");
    var bs = select("batch size B", [["256", "256 (full batch)"], ["64", "64"], ["16", "16"], ["1", "1 (one example)"]], attr(d, "b", "256"));
    var eta = slider("learning rate η", 0.02, 1.0, 0.01, +attr(d, "eta", 0.15), function (v) { return v.toFixed(2); });
    var bStep = button("Step"), bRun = button("Run 60 steps"), bReset = button("Clear paths");
    [bs.wrap, eta.wrap, bStep, bRun, bReset].forEach(function (e) { ctrls.appendChild(e); });
    var main = canvas(620, 380), side = el("div", "side");
    var ro = readout([["iterations (updates)", "it"], ["examples used", "seen"], ["epochs", "ep"], ["full-data loss", "L"], ["distance to ★", "dist"]]);
    side.appendChild(ro.el);
    var leg = el("div", "legend-row"); side.appendChild(leg);
    side.appendChild(el("div", "hint", "Paths for other batch sizes stay on the plot, so you can compare them. N = 256 examples; one epoch = ⌈N/B⌉ iterations."));
    var body = el("div", "demo-body"); body.appendChild(main.cv); body.appendChild(side);
    d.appendChild(ctrls); d.appendChild(body);
    var P = new Plot(main.ctx, { x: 56, y: 12, w: 548, h: 318 }, [-1.6, 3.0], [-2.0, 2.2]);
    var img = contourImage(P, loss, loss(wS, bS), 22);
    function draw() {
      var ctx = main.ctx; ctx.clearRect(0, 0, 620, 380);
      blitContours(ctx, P, img);
      P.axes([-1, 0, 1, 2, 3], [-2, -1, 0, 1, 2], "slope w", "intercept b");
      star(ctx, P.X(wS), P.Y(bS), 10, NAVY);
      P.clip();
      Object.keys(runs).forEach(function (k) {
        var run = runs[k], c = COL[k];
        P.line(run.path.map(function (p) { return p[0]; }), run.path.map(function (p) { return p[1]; }), c, k === bs.input.value ? 2.4 : 1.4, k === "1" ? [5, 3] : null);
        run.path.forEach(function (p, i) { if (i) P.dot(p[0], p[1], k === bs.input.value ? 3 : 2, c); });
      });
      P.dot(START[0], START[1], 6, "#fff", NAVY);
      ctx.restore();
      var run = runs[bs.input.value] || newRun(+bs.input.value), last = run.path[run.path.length - 1];
      ro.s.it.textContent = run.path.length - 1; ro.s.seen.textContent = run.seen;
      ro.s.ep.textContent = (run.seen / N).toFixed(2); ro.s.L.textContent = loss(last[0], last[1]).toFixed(3);
      ro.s.dist.textContent = Math.hypot(last[0] - wS, last[1] - bS).toFixed(3);
      leg.innerHTML = ["256", "64", "16", "1"].map(function (k) { return '<span><i class="key" style="background:' + COL[k] + '"></i>B = ' + k + "</span>"; }).join("");
    }
    function ensure() { var k = bs.input.value; if (!runs[k]) runs[k] = newRun(+k); return runs[k]; }
    var timer = null;
    bStep.addEventListener("click", function () { step(ensure()); draw(); });
    bRun.addEventListener("click", function () {
      if (timer) return; var run = ensure(), n = 0;
      timer = setInterval(function () { step(run); draw(); if (++n >= 60) { clearInterval(timer); timer = null; } }, 45);
    });
    bReset.addEventListener("click", function () { runs = {}; draw(); });
    bs.input.addEventListener("change", draw);
    eta.input.addEventListener("input", function () { runs = {}; draw(); });
    draw();
    return draw;
  };

  /* =====================================================================
     backprop: the scalar graph of Sec. 2.3, one node at a time
     x → z1 = w1 x + b1 → h = σ(z1) → ŷ = w2 h + b2 → L = (ŷ − y)²
     ===================================================================== */
  builders.backprop = function (d) {
    var P0 = { w1: 0.5, b1: -0.5, w2: 2, b2: -1 }, x = 2, y = 1, p, stage = 0, losses = [];
    function reset() { p = { w1: P0.w1, b1: P0.b1, w2: P0.w2, b2: P0.b2 }; stage = 0; losses = []; }
    function calc() {
      var z1 = p.w1 * x + p.b1, h = 1 / (1 + Math.exp(-z1)), yh = p.w2 * h + p.b2, L = (yh - y) * (yh - y);
      var dyh = 2 * (yh - y), dh = dyh * p.w2, dz1 = dh * h * (1 - h);
      return { z1: z1, h: h, yh: yh, L: L, dyh: dyh, dh: dh, dz1: dz1, dw1: dz1 * x, db1: dz1, dw2: dyh * h, db2: dyh };
    }
    var f3 = function (v) { return (v < 0 ? "−" : "") + Math.abs(v).toFixed(3); };
    var ctrls = el("div", "ctrls");
    var bNext = button("Next ▶"), bAll = button("Show all");
    var eta = slider("learning rate η", 0.05, 1, 0.05, +attr(d, "eta", 0.1), function (v) { return v.toFixed(2); });
    var bUpd = button("Gradient step θ ← θ − η∇L"), bReset = button("Reset");
    [bNext, bAll, eta.wrap, bUpd, bReset].forEach(function (e) { ctrls.appendChild(e); });
    var wrap = el("div"); wrap.style.cssText = "background:var(--surface);border:1px solid var(--line);border-radius:10px;box-shadow:var(--shadow);padding:6px 10px";
    var box = function (id, cx, cy, w, fill, stroke, label) {
      return '<g id="bp-' + id + '"><rect x="' + (cx - w / 2) + '" y="' + (cy - 26) + '" width="' + w + '" height="52" rx="10" fill="' + fill + '" stroke="' + stroke + '" stroke-width="2"/>' +
        '<text x="' + cx + '" y="' + (cy + 7) + '" text-anchor="middle" style="font-size:20px;font-weight:700;fill:#202124">' + label + "</text></g>";
    };
    var arrow = function (x1, y1, x2, y2) { return '<line x1="' + x1 + '" y1="' + y1 + '" x2="' + x2 + '" y2="' + y2 + '" stroke="#5F6368" stroke-width="2" marker-end="url(#bp-ah)"/>'; };
    var tx = function (cls, xx, yy, anchor, extra) { return '<text class="' + cls + '" x="' + xx + '" y="' + yy + '" text-anchor="' + (anchor || "middle") + '" style="font-size:19px;font-family:var(--mono);font-weight:700;' + (extra || "") + '"></text>'; };
    var svg = '<svg viewBox="0 0 1100 300" width="1100" style="display:block;max-width:100%">' +
      '<defs><marker id="bp-ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0L10,5L0,10z" fill="#5F6368"/></marker></defs>' +
      arrow(92, 150, 178, 150) + arrow(352, 150, 418, 150) + arrow(562, 150, 638, 150) + arrow(832, 150, 898, 150) +
      arrow(215, 72, 230, 122) + arrow(305, 72, 290, 122) + arrow(685, 72, 700, 122) + arrow(775, 72, 760, 122) + arrow(975, 238, 975, 178) +
      box("x", 62, 150, 56, "#AECBFA", "#AECBFA", "x") +
      box("z1", 265, 150, 170, "#C6F6D5", "#C6F6D5", "z₁ = w₁x + b₁") +
      box("h", 490, 150, 140, "#C6F6D5", "#C6F6D5", "h = σ(z₁)") +
      box("yh", 735, 150, 190, "#FFE8A3", "#FFE8A3", "ŷ = w₂h + b₂") +
      box("L", 975, 150, 150, "#FCE4EC", "#E0006C", "L = (ŷ − y)²") +
      box("w1", 205, 46, 64, "#C6F6D5", "#C6F6D5", "w₁") + box("b1", 315, 46, 64, "#C6F6D5", "#C6F6D5", "b₁") +
      box("w2", 675, 46, 64, "#C6F6D5", "#C6F6D5", "w₂") + box("b2", 785, 46, 64, "#C6F6D5", "#C6F6D5", "b₂") +
      box("y", 975, 262, 56, "#FFE8A3", "#FFE8A3", "y") +
      // fixed values: x, y and the parameters (muted, next to their boxes)
      '<text x="62" y="200" text-anchor="middle" style="font-size:18px;font-family:var(--mono);fill:#5F6368">2</text>' +
      '<text x="1018" y="268" style="font-size:18px;font-family:var(--mono);fill:#5F6368">1</text>' +
      tx("v-w1", 205, 14, "middle", "fill:#5F6368;font-weight:600") + tx("v-b1", 315, 14, "middle", "fill:#5F6368;font-weight:600") +
      tx("v-w2", 675, 14, "middle", "fill:#5F6368;font-weight:600") + tx("v-b2", 785, 14, "middle", "fill:#5F6368;font-weight:600") +
      // forward values above the arrows (navy)
      tx("f-z1", 385, 138, "middle", "fill:#1A2B4C") + tx("f-h", 600, 138, "middle", "fill:#1A2B4C") + tx("f-yh", 865, 138, "middle", "fill:#1A2B4C") + tx("f-L", 975, 108, "middle", "fill:#1A2B4C") +
      // gradients under the nodes / beside the parameters (pink)
      tx("g-z1", 265, 204, "middle", "fill:#E0006C") + tx("g-h", 490, 204, "middle", "fill:#E0006C") + tx("g-yh", 735, 204, "middle", "fill:#E0006C") +
      tx("g-w1", 168, 52, "end", "fill:#E0006C") + tx("g-b1", 352, 52, "start", "fill:#E0006C") + tx("g-w2", 638, 52, "end", "fill:#E0006C") + tx("g-b2", 822, 52, "start", "fill:#E0006C") +
      '<text class="dir" x="550" y="292" text-anchor="middle" style="font-size:16px;font-weight:700"></text>' +
      "</svg>";
    wrap.innerHTML = svg;
    var expl = el("div"); expl.style.cssText = "display:grid;grid-template-columns:1fr 330px;gap:22px;align-items:start";
    var say = el("div"); say.style.cssText = "font-size:21px;line-height:1.45;min-height:64px";
    var ro = readout([["step", "st"], ["loss history", "hist"]]);
    expl.appendChild(say); expl.appendChild(ro.el);
    d.appendChild(ctrls); d.appendChild(wrap); d.appendChild(expl);
    var q = function (c) { return wrap.querySelector("." + c); };
    var STEPS = [
      "Start: the inputs x = 2, y = 1 and the four parameters. Press <b>Next</b> to run the forward pass.",
      function (v) { return "Forward: z₁ = w₁·x + b₁ = " + f3(p.w1) + "·2 + (" + f3(p.b1) + ") = <b>" + f3(v.z1) + "</b>"; },
      function (v) { return "Forward: h = σ(z₁) = σ(" + f3(v.z1) + ") = <b>" + f3(v.h) + "</b>  (cached for the backward pass)"; },
      function (v) { return "Forward: ŷ = w₂·h + b₂ = " + f3(p.w2) + "·" + f3(v.h) + " + (" + f3(p.b2) + ") = <b>" + f3(v.yh) + "</b>"; },
      function (v) { return "Forward: L = (ŷ − y)² = (" + f3(v.yh) + " − 1)² = <b>" + f3(v.L) + "</b>. Now go backwards, starting from ∂L/∂L = 1."; },
      function (v) { return "Backward: <span class='pink'>∂L/∂ŷ = 2(ŷ − y) = <b>" + f3(v.dyh) + "</b></span>. Since ŷ = w₂h + b₂: ∂L/∂b₂ = ∂L/∂ŷ · 1 = " + f3(v.db2) + ", ∂L/∂w₂ = ∂L/∂ŷ · h = " + f3(v.dw2); },
      function (v) { return "Backward: <span class='pink'>∂L/∂h = ∂L/∂ŷ · w₂ = " + f3(v.dyh) + " × " + f3(p.w2) + " = <b>" + f3(v.dh) + "</b></span>"; },
      function (v) { return "Backward: <span class='pink'>∂L/∂z₁ = ∂L/∂h · h(1 − h) = " + f3(v.dh) + " × " + f3(v.h * (1 - v.h)) + " = <b>" + f3(v.dz1) + "</b></span>; so ∂L/∂b₁ = " + f3(v.db1); },
      function (v) { return "Backward: <span class='pink'>∂L/∂w₁ = ∂L/∂z₁ · x = " + f3(v.dz1) + " × 2 = <b>" + f3(v.dw1) + "</b></span>. Every gradient reused the cached values and the shared product from the right."; }
    ];
    function draw() {
      var v = calc(), s = stage;
      [["w1", p.w1], ["b1", p.b1], ["w2", p.w2], ["b2", p.b2]].forEach(function (a) { q("v-" + a[0]).textContent = f3(a[1]); });
      var set = function (c, show, val) { q(c).textContent = show ? f3(val) : ""; };
      set("f-z1", s >= 1, v.z1); set("f-h", s >= 2, v.h); set("f-yh", s >= 3, v.yh); set("f-L", s >= 4, v.L);
      set("g-yh", s >= 5, v.dyh); set("g-b2", s >= 5, v.db2); set("g-w2", s >= 5, v.dw2);
      set("g-h", s >= 6, v.dh); set("g-z1", s >= 7, v.dz1); set("g-b1", s >= 7, v.db1); set("g-w1", s >= 8, v.dw1);
      ["x", "z1", "h", "yh", "L"].forEach(function (id, k) {
        var r = wrap.querySelector("#bp-" + id + " rect"), on = (s >= 1 && s <= 4 && k === s) || (s >= 5 && ((s === 5 && id === "yh") || (s === 6 && id === "h") || (s >= 7 && id === "z1")));
        r.setAttribute("stroke", on ? "#E0006C" : (id === "L" ? "#E0006C" : r.getAttribute("fill"))); r.setAttribute("stroke-width", on ? 4 : 2);
      });
      var dir = q("dir");
      dir.textContent = s === 0 ? "" : (s <= 4 ? "forward pass: values flow left → right" : "backward pass: ∂L/∂(·) flows right → left");
      dir.style.fill = s <= 4 ? "#1A2B4C" : "#E0006C";
      var t = STEPS[s]; say.innerHTML = typeof t === "function" ? t(v) : t;
      ro.s.st.textContent = s + " / 8" + (s <= 4 ? (s ? "  (forward)" : "") : "  (backward)");
      ro.s.hist.textContent = losses.concat([s >= 4 ? v.L : NaN]).filter(isFinite).map(function (L) { return L.toFixed(3); }).join(" → ") || "—";
    }
    bNext.addEventListener("click", function () { if (stage < 8) stage++; draw(); });
    bAll.addEventListener("click", function () { stage = 8; draw(); });
    bUpd.addEventListener("click", function () {
      var v = calc(), e = +eta.input.value;
      losses.push(v.L);
      p.w1 -= e * v.dw1; p.b1 -= e * v.db1; p.w2 -= e * v.dw2; p.b2 -= e * v.db2;
      stage = 4; draw();
      say.innerHTML = "Updated all four parameters with η = " + e.toFixed(2) + ", then reran the forward pass: ŷ = <b>" + f3(calc().yh) + "</b>, L = <b>" + f3(calc().L) + "</b>. Press <b>Next</b> for the new gradients.";
    });
    bReset.addEventListener("click", function () { reset(); draw(); });
    reset(); stage = attr(d, "reveal", "") === "all" ? 8 : 0; draw();
    return draw;
  };

  /* =====================================================================
     Chapter 5 demos
     ===================================================================== */
  function c5sup(n) { // 10⁻¹²
    var m = { "-": "⁻", "0": "⁰", "1": "¹", "2": "²", "3": "³", "4": "⁴", "5": "⁵", "6": "⁶", "7": "⁷", "8": "⁸", "9": "⁹" };
    return String(n).split("").map(function (c) { return m[c] || c; }).join("");
  }
  function c5exp(v) { // 0.0000000001 → "1.0 × 10⁻¹⁰", 2.594 → "2.594"
    var a = Math.abs(v), s = v < 0 ? "−" : "";
    if (a === 0) return "0";
    if (a >= 1e-3 && a < 1e4) return s + a.toFixed(3);
    var e = Math.floor(Math.log10(a)), m = a / Math.pow(10, e);
    return s + m.toFixed(1) + " × 10" + c5sup(e);
  }
  function c5int(v) { return Math.round(v).toLocaleString("en-US"); }
  function c5arrow(ctx, x1, y1, x2, y2, color, width, dash) {
    var a = Math.atan2(y2 - y1, x2 - x1), L = Math.hypot(x2 - x1, y2 - y1); if (L < 2) return;
    var h = Math.min(12, L * 0.45);
    ctx.save(); ctx.strokeStyle = color; ctx.fillStyle = color; ctx.lineWidth = width || 2.5; if (dash) ctx.setLineDash(dash);
    ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2 - h * 0.8 * Math.cos(a), y2 - h * 0.8 * Math.sin(a)); ctx.stroke(); ctx.setLineDash([]);
    ctx.beginPath(); ctx.moveTo(x2, y2); ctx.lineTo(x2 - h * Math.cos(a - 0.4), y2 - h * Math.sin(a - 0.4)); ctx.lineTo(x2 - h * Math.cos(a + 0.4), y2 - h * Math.sin(a + 0.4)); ctx.closePath(); ctx.fill();
    ctx.restore();
  }

  /* =====================================================================
     resgrad: the gradient through L blocks, plain ∏ F′ vs residual ∏ (1 + F′)  (Sec. 5.1)
     ===================================================================== */
  builders.resgrad = function (d) {
    var ctrls = el("div", "ctrls");
    var fp = slider("each layer's own derivative F′", -0.9, 0.9, 0.05, +attr(d, "fprime", 0.1), function (v) { return v.toFixed(2).replace("-", "−"); });
    var dep = slider("blocks L", 2, 50, 1, +attr(d, "depth", 10));
    var nz = slider("spread between layers", 0, 0.5, 0.05, +attr(d, "noise", 0), function (v) { return "± " + v.toFixed(2); });
    var bNew = button("new random layers");
    [fp.wrap, dep.wrap, nz.wrap, bNew].forEach(function (e) { ctrls.appendChild(e); });
    var main = canvas(660, 370), side = el("div", "side");
    var ro = readout([["plain  ∏ F′ᵢ", "pl"], ["residual  ∏ (1 + F′ᵢ)", "rs"], ["residual / plain", "ra"]]);
    side.appendChild(ro.el);
    side.appendChild(el("div", "legend-row", '<span><i class="key" style="background:' + NAVY + '"></i>plain block, x ← G(x)</span><span><i class="key" style="background:' + PINK + '"></i>residual block, x ← x + F(x)</span>'));
    var say = el("div", "small"); say.style.cssText = "font-size:17px;line-height:1.4;color:var(--muted)";
    side.appendChild(say);
    var body = el("div", "demo-body"); body.appendChild(main.cv); body.appendChild(side);
    d.appendChild(ctrls); d.appendChild(body);
    var seed = 1;
    function draw() {
      var L = +dep.input.value, f = +fp.input.value, s = +nz.input.value, r = rng(seed * 101 + 7), i, k;
      var fac = []; for (i = 0; i < L; i++) fac.push(f + s * (2 * r() - 1));
      var xs = [0], gp = [1], gr = [1];
      for (k = 1; k <= L; k++) { xs.push(k); gp.push(gp[k - 1] * fac[L - k]); gr.push(gr[k - 1] * (1 + fac[L - k])); }
      var cl = function (v) { return Math.min(1e5, Math.max(1e-13, Math.abs(v))); };
      var ctx = main.ctx; ctx.clearRect(0, 0, 660, 370);
      var P = new Plot(ctx, { x: 78, y: 14, w: 560, h: 290 }, [0, L], [1e-12, 1e4], { logy: true, ylOff: 60, yfmt: function (t) { return "10" + c5sup(Math.round(Math.log10(t))); } });
      var st = L <= 12 ? 1 : (L <= 24 ? 2 : (L <= 40 ? 5 : 10)), xt = []; for (k = 0; k <= L; k += st) xt.push(k);
      P.axes(xt, [1e-12, 1e-8, 1e-4, 1, 1e4], "blocks the gradient has passed on its way down", "|gradient| relative to the top");
      P.clip();
      P.line([0, L], [1, 1], LINE, 1.5, [5, 4]);
      P.line(xs, gp.map(cl), NAVY, 2.5); P.line(xs, gr.map(cl), PINK, 3);
      xs.forEach(function (x, j) { P.dot(x, cl(gp[j]), 3, NAVY); P.dot(x, cl(gr[j]), 3.5, PINK); });
      ctx.restore();
      var pl = gp[L], rs = gr[L];
      ro.s.pl.textContent = c5exp(pl); ro.s.pl.className = Math.abs(pl) < 1e-3 || Math.abs(pl) > 1e3 ? "bad" : "";
      ro.s.rs.textContent = c5exp(rs); ro.s.rs.className = Math.abs(rs) < 1e-3 || Math.abs(rs) > 1e3 ? "bad" : "good";
      ro.s.ra.textContent = pl === 0 ? "∞" : c5exp(rs / pl);
      var allSmall = Math.abs(f) + s < 0.35;
      say.innerHTML = allSmall
        ? "Small weights make every F′ small. A plain block then multiplies the gradient by almost <b>0</b>; a residual block by almost <b>1</b>, thanks to the identity in  I + ∂F/∂x."
        : "Large F′ can still make the residual product drift (1.5<sup>L</sup> explodes): the shortcut fixes the <b>default</b>, not every network. Factors near −1 cancel the shortcut (Exercise E1c).";
    }
    [fp, dep, nz].forEach(function (c) { c.input.addEventListener("input", draw); });
    bNew.addEventListener("click", function () { seed++; draw(); });
    draw();
    return draw;
  };

  /* =====================================================================
     dwsep: standard vs depthwise-separable convolution, MACs and weights  (Sec. 5.2)
     ===================================================================== */
  builders.dwsep = function (d) {
    var CH = [1, 3, 5, 8, 16, 24, 32, 64, 96, 128, 144, 256, 512, 1024], FS = [1, 3, 5, 7], HS = [4, 7, 14, 28, 56, 112, 224];
    var PRE = { fig: [3, 5, 3, 4], real: [256, 256, 3, 14], ex: [32, 64, 3, 112], f5: [128, 128, 5, 28] };
    var ix = function (arr, v) { var k = arr.indexOf(v); return k < 0 ? 0 : k; };
    var p0 = PRE[attr(d, "preset", "fig")] || PRE.fig;
    var ctrls = el("div", "ctrls");
    var ps = select("preset", [["fig", "the figure: 6×6×3 → 4×4×5"], ["real", "a real layer: 256 → 256, 14×14"], ["ex", "Exercise E3: 32 → 64, 112×112"], ["f5", "5×5 kernels: 128 → 128"]], attr(d, "preset", "fig"));
    var ci = slider("C_in", 0, CH.length - 1, 1, ix(CH, p0[0]), function (k) { return CH[k]; });
    var co = slider("C_out", 0, CH.length - 1, 1, ix(CH, p0[1]), function (k) { return CH[k]; });
    var fk = slider("kernel f", 0, FS.length - 1, 1, ix(FS, p0[2]), function (k) { return FS[k] + "×" + FS[k]; });
    var hk = slider("output H = W", 0, HS.length - 1, 1, ix(HS, p0[3]), function (k) { return HS[k]; });
    [ps.wrap, ci.wrap, co.wrap, fk.wrap, hk.wrap].forEach(function (e) { ctrls.appendChild(e); });
    var main = canvas(660, 300), side = el("div", "side");
    var ro = readout([["weights, standard", "ws"], ["weights, separable", "wd"], ["cost ratio (counted)", "rc"], ["1/C_out + 1/f²", "rf"], ["saving", "sv"]]);
    side.appendChild(ro.el);
    var body = el("div", "demo-body"); body.appendChild(main.cv); body.appendChild(side);
    d.appendChild(ctrls); d.appendChild(body);
    function draw() {
      var Ci = CH[+ci.input.value], Co = CH[+co.input.value], f = FS[+fk.input.value], H = HS[+hk.input.value], HW = H * H;
      var std = HW * Co * f * f * Ci, dw = HW * Ci * f * f, pw = HW * Co * Ci, tot = dw + pw;
      var ctx = main.ctx; ctx.clearRect(0, 0, 660, 300);
      var x0 = 190, W = 300, mx = Math.max(std, tot);
      var rows = [["standard", "H·W · C_out · f²·C_in", std, NAVY], ["depthwise", "H·W · C_in · f²", dw, "#6B8174"], ["pointwise 1×1", "H·W · C_out · C_in", pw, "#6B83AC"], ["depthwise + pointwise", "", tot, PINK]];
      rows.forEach(function (r, i) {
        var y = 24 + i * 66 + (i === 3 ? 10 : 0), w = Math.max(2, W * r[2] / mx);
        c4label(ctx, r[0], x0 - 12, y + 18, { align: "right", font: "700 16px ", color: i === 3 ? PINK : "#202124" });
        if (r[1]) c4label(ctx, r[1], x0 - 12, y + 38, { align: "right", font: "13px " });
        ctx.fillStyle = r[3]; ctx.globalAlpha = i === 3 ? 1 : 0.85; ctx.fillRect(x0, y, w, 30); ctx.globalAlpha = 1;
        c4label(ctx, c5int(r[2]) + " MACs", x0 + w + 10, y + 21, { align: "left", font: "600 15px ", color: "#202124" });
      });
      ctx.strokeStyle = LINE; ctx.beginPath(); ctx.moveTo(20, 222); ctx.lineTo(640, 222); ctx.stroke();
      var ratio = tot / std, form = 1 / Co + 1 / (f * f);
      ro.s.ws.textContent = c5int(f * f * Ci * Co);
      ro.s.wd.textContent = c5int(f * f * Ci + Ci * Co) + "  (" + c5int(f * f * Ci) + " + " + c5int(Ci * Co) + ")";
      ro.s.rc.textContent = ratio.toFixed(4);
      ro.s.rf.textContent = "1/" + Co + " + 1/" + (f * f) + " = " + form.toFixed(4);
      ro.s.sv.textContent = ratio >= 1 ? "none: f = 1 has nothing to separate" : (1 / ratio).toFixed(1) + "× cheaper";
      ro.s.sv.className = ratio >= 1 ? "bad" : "good";
    }
    ps.input.addEventListener("change", function () { var p = PRE[ps.input.value]; ci.input.value = ix(CH, p[0]); co.input.value = ix(CH, p[1]); fk.input.value = ix(FS, p[2]); hk.input.value = ix(HS, p[3]); [ci, co, fk, hk].forEach(function (c) { c.refresh(); }); draw(); });
    [ci, co, fk, hk].forEach(function (c) { c.input.addEventListener("input", draw); });
    draw();
    return draw;
  };

  /* =====================================================================
     augment: random label-preserving transforms, and the ones that change the label  (Sec. 5.3)
     ===================================================================== */
  builders.augment = function (d) {
    var S = 150, SUB = {
      bottle: { name: "plastic bottle", label: "plastic", bg: "#DCE3EA" },
      glass: { name: "green glass bottle", label: "green glass", bg: "#DCE3EA" },
      six: { name: "handwritten 6", label: "6", bg: "#FFFFFF" },
      bee: { name: "the letter b", label: "b", bg: "#FFFFFF" }
    };
    function paint(key) { // the clean image, drawn at 2× for sharpness
      var off = document.createElement("canvas"); off.width = off.height = 2 * S; var c = off.getContext("2d"); c.scale(2, 2);
      c.fillStyle = SUB[key].bg; c.fillRect(0, 0, S, S);
      if (key === "bottle" || key === "glass") {
        c.strokeStyle = "rgba(95,99,104,.18)"; c.lineWidth = 3; for (var k = -S; k < S; k += 22) { c.beginPath(); c.moveTo(k, S); c.lineTo(k + S, 0); c.stroke(); }
        var body = key === "glass" ? "#2E7D32" : "rgba(120,170,230,.85)", edge = key === "glass" ? "#1B5E20" : "#3B5BA9";
        c.save(); c.translate(80, 76); c.rotate(-0.35);
        c.fillStyle = body; c.strokeStyle = edge; c.lineWidth = 2.5;
        c.beginPath(); c.moveTo(-17, -12); c.quadraticCurveTo(-17, -26, -7, -32); c.lineTo(-7, -44); c.lineTo(7, -44); c.lineTo(7, -32); c.quadraticCurveTo(17, -26, 17, -12);
        c.lineTo(17, 46); c.quadraticCurveTo(17, 52, 11, 52); c.lineTo(-11, 52); c.quadraticCurveTo(-17, 52, -17, 46); c.closePath(); c.fill(); c.stroke();
        c.fillStyle = key === "glass" ? "#C9A227" : "#E0006C"; c.fillRect(-9, -52, 18, 9);                // cap
        c.fillStyle = key === "glass" ? "#F4E8C1" : "#FFFFFF"; c.fillRect(-17, 4, 34, 22);               // label
        c.fillStyle = edge; c.font = "700 9px " + FONT; c.textAlign = "center"; c.fillText(key === "glass" ? "SODA" : "AQUA", 0, 19);
        c.fillStyle = "rgba(255,255,255,.55)"; c.fillRect(-12, -8, 4, 10); c.fillRect(-12, 30, 4, 14);   // highlight on the left only
        c.restore();
      } else {
        c.fillStyle = "#1A2B4C"; c.font = (key === "six" ? "italic 700 118px " : "700 120px ") + '"Comic Sans MS", "Chalkboard", ' + FONT;
        c.textAlign = "center"; c.textBaseline = "middle"; c.fillText(key === "six" ? "6" : "b", S / 2, S / 2 + 4);
      }
      return off;
    }
    var ctrls = el("div", "ctrls");
    var sub = select("image", Object.keys(SUB).map(function (k) { return [k, SUB[k].name]; }), attr(d, "subject", "bottle"));
    var bCrop = button("random crop"), bFlip = button("horizontal flip");
    var rot = slider("rotate up to ±", 0, 180, 5, +attr(d, "rot", 15), function (v) { return v + "°"; });
    var jit = slider("brightness / contrast / saturation ±", 0, 0.6, 0.05, +attr(d, "jitter", 0.2), function (v) { return v.toFixed(2); });
    var hue = slider("hue shift up to ±", 0, 180, 5, +attr(d, "hue", 0), function (v) { return v + "°"; });
    var bNew = button("draw 6 new augmentations");
    var crop = attr(d, "crop", "1") === "1", flip = attr(d, "flip", "1") === "1";
    bCrop.classList.toggle("on", crop); bFlip.classList.toggle("on", flip);
    [sub.wrap, bCrop, bFlip, rot.wrap, jit.wrap, hue.wrap, bNew].forEach(function (e) { ctrls.appendChild(e); });
    var grid = el("div"); grid.style.cssText = "display:grid;grid-template-columns:repeat(7, 150px);gap:12px;justify-content:center";
    var tiles = [];
    for (var t = 0; t < 7; t++) {
      var box = el("div"); box.style.cssText = "display:grid;gap:4px;justify-items:center";
      var cv = canvas(S, S); var cap = el("div"); cap.style.cssText = "font-size:14.5px;line-height:1.25;text-align:center;min-height:38px";
      box.appendChild(cv.cv); box.appendChild(cap); grid.appendChild(box); tiles.push({ c: cv, cap: cap });
    }
    var sum = el("div"); sum.style.cssText = "font-size:18px;text-align:center";
    d.appendChild(ctrls); d.appendChild(grid); d.appendChild(sum);
    var seed = 3, img = null;
    function colour(ctx, cv, b, c, s, h) {
      if (b === 1 && c === 1 && s === 1 && h === 0) return;
      var im = ctx.getImageData(0, 0, cv.width, cv.height), p = im.data, a = h * Math.PI / 180, co = Math.cos(a), si = Math.sin(a);
      var M = [.213 + co * .787 - si * .213, .715 - co * .715 - si * .715, .072 - co * .072 + si * .928,
               .213 - co * .213 + si * .143, .715 + co * .285 + si * .140, .072 - co * .072 - si * .283,
               .213 - co * .213 - si * .787, .715 - co * .715 + si * .715, .072 + co * .928 + si * .072];
      for (var i = 0; i < p.length; i += 4) {
        var r = p[i], g = p[i + 1], bl = p[i + 2];
        var r2 = M[0] * r + M[1] * g + M[2] * bl, g2 = M[3] * r + M[4] * g + M[5] * bl, b2 = M[6] * r + M[7] * g + M[8] * bl;
        var lum = .2126 * r2 + .7152 * g2 + .0722 * b2;
        r2 = lum + s * (r2 - lum); g2 = lum + s * (g2 - lum); b2 = lum + s * (b2 - lum);
        p[i] = (r2 * b - 128) * c + 128; p[i + 1] = (g2 * b - 128) * c + 128; p[i + 2] = (b2 * b - 128) * c + 128;
      }
      ctx.putImageData(im, 0, 0);
    }
    function verdict(key, T) {
      var big = Math.abs(T.ang) > 90;
      if (key === "six") { if (big && T.flip) return "mirrored 9: not a digit"; if (big) return "now reads as 9"; if (T.flip) return "mirrored 6: not a digit"; }
      if (key === "bee") { if (big && T.flip) return "now a p"; if (big) return "now a q"; if (T.flip) return "now a d"; }
      if (key === "glass" && Math.abs(T.hue) > 35) return "no longer green glass";
      return null;
    }
    function draw() {
      var key = sub.input.value, R = rng(seed * 31 + 5), bad = 0, mr = +rot.input.value, mj = +jit.input.value, mh = +hue.input.value;
      img = paint(key);
      tiles.forEach(function (tl, n) {
        var T = n === 0 ? { s: 1, ox: 0, oy: 0, flip: false, ang: 0, b: 1, c: 1, sa: 1, hue: 0 } : {
          s: crop ? 1 + 0.45 * R() : 1, u: R(), v: R(), flip: flip && R() < 0.5, ang: (2 * R() - 1) * mr,
          b: 1 + (2 * R() - 1) * mj, c: 1 + (2 * R() - 1) * mj, sa: 1 + (2 * R() - 1) * mj, hue: (2 * R() - 1) * mh };
        if (n > 0) { T.ox = (T.u - 0.5) * (T.s - 1) * S; T.oy = (T.v - 0.5) * (T.s - 1) * S; }
        var ctx = tl.c.ctx; ctx.save(); ctx.setTransform(DPR, 0, 0, DPR, 0, 0);
        ctx.fillStyle = SUB[key].bg; ctx.fillRect(0, 0, S, S);
        ctx.translate(S / 2 + T.ox, S / 2 + T.oy); ctx.rotate(T.ang * Math.PI / 180); ctx.scale(T.flip ? -T.s : T.s, T.s);
        ctx.drawImage(img, -S / 2, -S / 2, S, S); ctx.restore();
        colour(ctx, tl.c.cv, T.b, T.c, T.sa, T.hue);
        if (n === 0) { tl.cap.innerHTML = "<b>original</b><br>label: " + SUB[key].label; tl.c.cv.style.borderColor = NAVY; return; }
        var v = verdict(key, T); if (v) bad++;
        var bits = []; if (T.s > 1.02) bits.push("crop"); if (T.flip) bits.push("flip"); if (Math.abs(T.ang) >= 1) bits.push(Math.round(T.ang) + "°"); if (mj > 0) bits.push("jitter"); if (Math.abs(T.hue) >= 1) bits.push("hue " + Math.round(T.hue) + "°");
        tl.cap.innerHTML = '<span style="color:var(--muted)">' + (bits.join(", ") || "unchanged") + "</span><br>" + (v ? '<b style="color:var(--chula-red)">✗ ' + v + "</b>" : '<b style="color:#1E7B3C">✓ still ' + SUB[key].label + "</b>");
        tl.c.cv.style.borderColor = v ? "#D93025" : "";
      });
      sum.innerHTML = bad ? '<b style="color:var(--chula-red)">' + bad + " of 6</b> augmentations changed the label: this transform family is the wrong prior for this task." : '<b style="color:#1E7B3C">6 of 6</b> augmentations keep the label: six new training examples, for free.';
    }
    bCrop.addEventListener("click", function () { crop = !crop; bCrop.classList.toggle("on", crop); draw(); });
    bFlip.addEventListener("click", function () { flip = !flip; bFlip.classList.toggle("on", flip); draw(); });
    [rot, jit, hue].forEach(function (c) { c.input.addEventListener("input", draw); });
    sub.input.addEventListener("change", draw);
    bNew.addEventListener("click", function () { seed++; draw(); });
    draw();
    return draw;
  };

  /* =====================================================================
     triplet: drag anchor, positive and negative; see the margin band, the loss and one GD step  (Sec. 5.4)
     ===================================================================== */
  builders.triplet = function (d) {
    var PRE = { book: [[0, 0], [0.6, 0.8], [0, 1.2]], hard: [[0, 0], [0.9, 0.5], [-0.4, 0.55]], easy: [[0, 0], [0.6, 0.8], [-1.3, 0.9]] };
    var pts, hist;
    function reset(k) { pts = PRE[k].map(function (p) { return p.slice(); }); hist = []; }
    reset(attr(d, "preset", "book"));
    var ctrls = el("div", "ctrls");
    var ps = select("start", [["book", "the book's example"], ["hard", "a hard negative"], ["easy", "an easy negative"]], attr(d, "preset", "book"));
    var mg = slider("margin m", 0, 1, 0.05, +attr(d, "m", 0.5), function (v) { return v.toFixed(2); });
    var et = slider("step size η", 0.05, 1, 0.05, +attr(d, "eta", 0.5), function (v) { return v.toFixed(2); });
    var bStep = button("take a gradient step"), bUndo = button("undo");
    [ps.wrap, mg.wrap, et.wrap, bStep, bUndo].forEach(function (e) { ctrls.appendChild(e); });
    var main = canvas(600, 420), side = el("div", "side");
    var ro = readout([["d_ap", "dap"], ["d_an", "dan"], ["s = d_ap − d_an + m", "s"], ["loss max(0, s)", "L"], ["the negative is", "reg"], ["∂L/∂p", "gp"], ["∂L/∂n", "gn"], ["∂L/∂a", "ga"]]);
    side.appendChild(ro.el);
    side.appendChild(el("div", "legend-row", '<span><i class="key" style="background:rgba(217,48,37,.35)"></i>hard: closer than p</span><span><i class="key" style="background:rgba(224,0,108,.25)"></i>semi-hard: inside the margin</span><span><i class="key" style="background:#fff;border:1px solid #ccc"></i>easy: zero gradient</span>'));
    side.appendChild(el("div", "hint", "Drag a, p or n. Dashed arrows: where one step of gradient descent moves each point."));
    var body = el("div", "demo-body"); body.appendChild(main.cv); body.appendChild(side);
    d.appendChild(ctrls); d.appendChild(body);
    var P, NAMES = ["a", "p", "n"], COL = [NAVY, "#1E7B3C", PINK];
    var sub = function (u, v) { return [u[0] - v[0], u[1] - v[1]]; }, len = function (u) { return Math.hypot(u[0], u[1]); };
    function state() {
      var a = pts[0], p = pts[1], n = pts[2], m = +mg.input.value;
      var dap = len(sub(p, a)), dan = len(sub(n, a)), s = dap - dan + m, on = s > 0 ? 1 : 0;
      var uap = dap ? [(p[0] - a[0]) / dap, (p[1] - a[1]) / dap] : [0, 0], uan = dan ? [(n[0] - a[0]) / dan, (n[1] - a[1]) / dan] : [0, 0];
      return { dap: dap, dan: dan, s: s, L: Math.max(0, s), m: m,
        gp: [on * uap[0], on * uap[1]], gn: [-on * uan[0], -on * uan[1]], ga: [on * (-uap[0] + uan[0]), on * (-uap[1] + uan[1])],
        reg: dan < dap ? "hard" : (dan < dap + m ? "semi-hard" : "easy") };
    }
    var v2 = function (g) { return "(" + c4nice(g[0], 2) + ", " + c4nice(g[1], 2) + ")"; };
    function draw() {
      var S = state(), ctx = main.ctx, a = pts[0]; ctx.clearRect(0, 0, 600, 420);
      P = new Plot(ctx, { x: 0, y: 0, w: 600, h: 420 }, [-1.75, 1.75], [-0.6, 1.85]);
      var u = P.X(1) - P.X(0), cx = P.X(a[0]), cy = P.Y(a[1]);
      // grid
      ctx.strokeStyle = "#F1F3F4"; ctx.lineWidth = 1;
      for (var g = -1.5; g <= 1.51; g += 0.5) { ctx.beginPath(); ctx.moveTo(P.X(g), 0); ctx.lineTo(P.X(g), 420); ctx.stroke(); }
      for (g = -0.5; g <= 1.81; g += 0.5) { ctx.beginPath(); ctx.moveTo(0, P.Y(g)); ctx.lineTo(600, P.Y(g)); ctx.stroke(); }
      // regions around the anchor
      ctx.fillStyle = "rgba(224,0,108,.14)"; ctx.beginPath(); ctx.arc(cx, cy, (S.dap + S.m) * u, 0, 2 * Math.PI); ctx.fill();
      ctx.fillStyle = "rgba(217,48,37,.16)"; ctx.beginPath(); ctx.arc(cx, cy, S.dap * u, 0, 2 * Math.PI); ctx.fill();
      ctx.save(); ctx.setLineDash([6, 5]); ctx.lineWidth = 1.5;
      ctx.strokeStyle = "#D93025"; ctx.beginPath(); ctx.arc(cx, cy, S.dap * u, 0, 2 * Math.PI); ctx.stroke();
      ctx.strokeStyle = PINK; ctx.beginPath(); ctx.arc(cx, cy, (S.dap + S.m) * u, 0, 2 * Math.PI); ctx.stroke(); ctx.restore();
      c4label(ctx, "d_ap + m", cx + (S.dap + S.m) * u * 0.707 + 6, cy - (S.dap + S.m) * u * 0.707 - 4, { align: "left", color: PINK, font: "600 14px " });
      // distances
      ctx.save(); ctx.lineWidth = 2; ctx.strokeStyle = "rgba(30,123,60,.6)"; ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(P.X(pts[1][0]), P.Y(pts[1][1])); ctx.stroke();
      ctx.strokeStyle = "rgba(224,0,108,.6)"; ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(P.X(pts[2][0]), P.Y(pts[2][1])); ctx.stroke(); ctx.restore();
      // one GD step: −η ∇
      var e = +et.input.value, G = [S.ga, S.gp, S.gn];
      if (S.s > 0) pts.forEach(function (q, i) { var t = [q[0] - e * G[i][0], q[1] - e * G[i][1]]; c5arrow(ctx, P.X(q[0]), P.Y(q[1]), P.X(t[0]), P.Y(t[1]), COL[i], 2.5, [6, 4]); });
      // points
      pts.forEach(function (q, i) {
        ctx.beginPath(); ctx.arc(P.X(q[0]), P.Y(q[1]), 11, 0, 2 * Math.PI); ctx.fillStyle = COL[i]; ctx.fill(); ctx.strokeStyle = "#fff"; ctx.lineWidth = 2; ctx.stroke();
        c4label(ctx, NAMES[i], P.X(q[0]), P.Y(q[1]) + 5, { color: "#fff", font: "700 15px " });
      });
      ro.s.dap.textContent = S.dap.toFixed(3); ro.s.dan.textContent = S.dan.toFixed(3);
      ro.s.s.textContent = c4nice(S.s, 3); ro.s.L.textContent = c4nice(S.L, 3); ro.s.L.className = S.L > 0 ? "bad" : "good";
      ro.s.reg.textContent = S.reg + (S.reg === "easy" ? ": no gradient" : ""); ro.s.reg.className = S.reg === "easy" ? "good" : "bad";
      ro.s.gp.textContent = v2(S.gp); ro.s.gn.textContent = v2(S.gn); ro.s.ga.textContent = v2(S.ga);
      bUndo.disabled = !hist.length;
    }
    bStep.addEventListener("click", function () {
      var S = state(), e = +et.input.value, G = [S.ga, S.gp, S.gn];
      hist.push(pts.map(function (q) { return q.slice(); }));
      pts = pts.map(function (q, i) { return [q[0] - e * G[i][0], q[1] - e * G[i][1]]; });
      draw();
    });
    bUndo.addEventListener("click", function () { if (hist.length) { pts = hist.pop(); draw(); } });
    ps.input.addEventListener("change", function () { reset(ps.input.value); draw(); });
    [mg, et].forEach(function (c) { c.input.addEventListener("input", draw); });
    var drag = -1, cv = main.cv;
    cv.addEventListener("pointerdown", function (ev) {
      var q = pointer(cv, ev), best = 22; drag = -1;
      pts.forEach(function (p, i) { var dd = Math.hypot(P.X(p[0]) - q.x, P.Y(p[1]) - q.y); if (dd < best) { best = dd; drag = i; } });
      if (drag >= 0) { cv.setPointerCapture(ev.pointerId); hist.push(pts.map(function (p) { return p.slice(); })); ev.preventDefault(); }
    });
    cv.addEventListener("pointermove", function (ev) {
      if (drag < 0) { var q0 = pointer(cv, ev), near = pts.some(function (p) { return Math.hypot(P.X(p[0]) - q0.x, P.Y(p[1]) - q0.y) < 22; }); cv.style.cursor = near ? "grab" : "default"; return; }
      var q = pointer(cv, ev), w = P.inv(q.x, q.y);
      pts[drag] = [Math.max(-1.7, Math.min(1.7, w[0])), Math.max(-0.55, Math.min(1.8, w[1]))]; draw();
    });
    var end = function () { drag = -1; };
    cv.addEventListener("pointerup", end); cv.addEventListener("pointercancel", end);
    draw();
    return draw;
  };

  /* =====================================================================
     Chapter 7 demos: bpe, tfidf, sgns, rnn-grad, clip, lstm-cell
     ===================================================================== */
  function c7chips(symbols, size) { // a row of token chips
    var w = el("span", "tokens"); w.style.cssText = "display:inline-flex;flex-wrap:nowrap;gap:3px;white-space:nowrap;font-size:" + (size || 18) + "px";
    symbols.forEach(function (s) { w.appendChild(el("span", "tok", s.replace(/&/g, "&amp;").replace(/</g, "&lt;"))).style.padding = "1px 6px"; });
    return w;
  }
  function c7input(value, width) {
    var i = el("input"); i.type = "text"; i.value = value;
    i.style.cssText = "font:inherit;font-size:17px;width:" + (width || 160) + "px;padding:4px 8px;border:1px solid var(--line);border-radius:6px";
    return i;
  }
  function c7arrow(ctx, x0, y0, x1, y1, color, width, dash) {
    var a = Math.atan2(y1 - y0, x1 - x0), h = 8 + 2 * (width || 2);
    ctx.save(); ctx.strokeStyle = color; ctx.fillStyle = color; ctx.lineWidth = width || 2; if (dash) ctx.setLineDash(dash);
    ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1 - 0.8 * h * Math.cos(a), y1 - 0.8 * h * Math.sin(a)); ctx.stroke();
    ctx.setLineDash([]); ctx.beginPath(); ctx.moveTo(x1, y1);
    ctx.lineTo(x1 - h * Math.cos(a - 0.4), y1 - h * Math.sin(a - 0.4)); ctx.lineTo(x1 - h * Math.cos(a + 0.4), y1 - h * Math.sin(a + 0.4));
    ctx.closePath(); ctx.fill(); ctx.restore();
  }
  function c7sig(x) { return 1 / (1 + Math.exp(-x)); }
  var GREEN7 = "#1E7B3C";
  var SUP = function (k) { return String(k).replace(/-/g, "⁻").replace(/\d/g, function (c) { return "⁰¹²³⁴⁵⁶⁷⁸⁹"[+c]; }); };

  /* bpe: byte-pair encoding, one merge at a time (Sec. 7.1) */
  builders.bpe = function (d) {
    var PRE = { book: [["low", 5], ["lower", 2], ["newest", 6], ["widest", 3]],
                ex: [["low", 5], ["lowest", 2], ["new", 6], ["newer", 3], ["wider", 3]] };
    var ctrls = el("div", "ctrls");
    var cs = select("corpus", [["book", "low ×5, lower ×2, newest ×6, widest ×3"], ["ex", "exercise E2"]], attr(d, "corpus", "book"));
    var bMerge = button("Merge the most frequent pair"), bReset = button("Reset");
    var tw = el("label", "ctrl"); tw.appendChild(document.createTextNode("new word")); var test = c7input(attr(d, "word", "lowest"), 130); tw.appendChild(test);
    ctrls.appendChild(cs.wrap); ctrls.appendChild(bMerge); ctrls.appendChild(bReset); ctrls.appendChild(tw);
    var body = el("div", "demo-body"); body.style.gridTemplateColumns = "1.05fr 1fr";
    var left = el("div"), side = el("div", "side");
    body.appendChild(left); body.appendChild(side);
    var foot = el("div"); foot.style.cssText = "display:flex;gap:14px;align-items:center;font-size:18px;flex-wrap:wrap";
    d.appendChild(ctrls); d.appendChild(body); d.appendChild(foot);
    var words, merges;
    function reset() { words = PRE[cs.input.value].map(function (w) { return { sym: w[0].split("").concat(["_"]), n: w[1] }; }); merges = []; }
    function pairs() {
      var m = {}, order = 0, list = [];
      words.forEach(function (w) { for (var i = 0; i + 1 < w.sym.length; i++) {
        var k = w.sym[i] + "\u0001" + w.sym[i + 1];
        if (!m[k]) { m[k] = { a: w.sym[i], b: w.sym[i + 1], c: 0, first: order++ }; list.push(m[k]); }
        m[k].c += w.n; } });
      return list.sort(function (p, q) { return q.c - p.c || p.first - q.first; });
    }
    function apply(sym, a, b) { var out = []; for (var i = 0; i < sym.length; i++) { if (i + 1 < sym.length && sym[i] === a && sym[i + 1] === b) { out.push(a + b); i++; } else out.push(sym[i]); } return out; }
    function draw() {
      left.innerHTML = "";
      var t = el("table", "cm"); t.style.fontSize = "17px";
      t.innerHTML = "<tr><th style='text-align:left;white-space:nowrap'>word, split into symbols</th><th>count</th></tr>";
      words.forEach(function (w) { var tr = el("tr"), a = el("td"), b = el("td", "", "×" + w.n); a.style.cssText = "text-align:left;padding:3px 8px;white-space:nowrap"; b.style.fontWeight = 700; a.appendChild(c7chips(w.sym)); tr.appendChild(a); tr.appendChild(b); t.appendChild(tr); });
      left.appendChild(t);
      var ml = el("div", "small"); ml.style.marginTop = "10px";
      ml.innerHTML = "<b>Merges so far:</b> " + (merges.length ? merges.map(function (m, i) { return (i + 1) + ". (" + m.a + ", " + m.b + ") → <b class='pink'>" + m.a + m.b + "</b> <span class='muted'>(" + m.c + ")</span>"; }).join(" &nbsp; ") : "none yet");
      left.appendChild(ml);
      side.innerHTML = "";
      var P = pairs(), pt = el("table", "cm"); pt.style.fontSize = "17px";
      pt.innerHTML = "<tr><th>adjacent pair</th><th>count (weighted)</th></tr>";
      P.slice(0, 7).forEach(function (p, i) { var tr = el("tr"); tr.innerHTML = "<td style='padding:2px 12px;font-family:var(--mono)" + (i === 0 ? ";background:var(--chula-pink-soft);font-weight:700" : "") + "'>(" + p.a + ", " + p.b + ")</td><td style='padding:3px 12px" + (i === 0 ? ";background:var(--chula-pink-soft);font-weight:700;color:var(--chula-pink)" : "") + "'>" + p.c + "</td>"; pt.appendChild(tr); });
      side.appendChild(pt);
      var base = {}; PRE[cs.input.value].forEach(function (w) { (w[0] + "_").split("").forEach(function (c) { base[c] = 1; }); });
      var h = el("div", "hint", P.length ? "Next merge: <b>(" + P[0].a + ", " + P[0].b + ")</b>, " + P[0].c + " times. Ties go to the pair met first, reading the words left to right." : "Every word is one symbol: nothing left to merge.");
      side.appendChild(h);
      var vs = el("div", "read"); vs.innerHTML = "<b>vocabulary</b><span>" + Object.keys(base).length + " base symbols + " + merges.length + " merges = " + (Object.keys(base).length + merges.length) + "</span>"; side.appendChild(vs);
      foot.innerHTML = "";
      var wv = (test.value || "").toLowerCase().replace(/[^a-z]/g, "");
      var seg = wv.split("").concat(["_"]); merges.forEach(function (m) { seg = apply(seg, m.a, m.b); });
      foot.appendChild(el("b", "", "“" + wv + "” with these merges, in order:")); foot.appendChild(c7chips(seg, 22));
      foot.appendChild(el("span", "muted small", seg.length + " tokens, none unknown"));
      bMerge.disabled = !P.length;
    }
    bMerge.addEventListener("click", function () { var P = pairs(); if (!P.length) return; var p = P[0]; merges.push(p); words.forEach(function (w) { w.sym = apply(w.sym, p.a, p.b); }); draw(); });
    bReset.addEventListener("click", function () { reset(); draw(); });
    cs.input.addEventListener("change", function () { reset(); draw(); });
    test.addEventListener("input", draw);
    reset(); for (var k = +attr(d, "merges", 0); k > 0; k--) bMerge.click(); draw();
    return draw;
  };

  /* tfidf: bag of words, document frequency, IDF and cosine similarity (Sec. 7.1) */
  builders.tfidf = function (d) {
    var docs0 = attr(d, "docs", "film was brilliant|film was boring|brilliant film brilliant acting").split("|");
    var ctrls = el("div", "ctrls"), ins = [];
    docs0.forEach(function (t, i) { var w = el("label", "ctrl"); w.appendChild(document.createTextNode("d" + (i + 1))); var inp = c7input(t, 215); w.appendChild(inp); ctrls.appendChild(w); ins.push(inp); });
    var idfSel = select("IDF", [["book", "log(N / df)"], ["sk", "scikit-learn: log((1+N)/(1+df)) + 1"]], attr(d, "idf", "book"));
    ctrls.appendChild(idfSel.wrap);
    var tbl = el("table", "cm"); tbl.style.cssText = "font-size:16px";
    var ro = readout([["cosine(d1, d2)", "c12"], ["cosine(d1, d3)", "c13"], ["cosine(d2, d3)", "c23"]]);
    var hint = el("div", "hint");
    var side = el("div", "side"); side.appendChild(ro.el); side.appendChild(hint);
    ro.el.style.gridTemplateColumns = "auto"; 
    var body = el("div", "demo-body"); body.appendChild(tbl); body.appendChild(side);
    d.appendChild(ctrls); d.appendChild(body);
    function cos(a, b) { var s = 0, na = 0, nb = 0; for (var i = 0; i < a.length; i++) { s += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]; } return na && nb ? s / Math.sqrt(na * nb) : 0; }
    function draw() {
      var toks = ins.map(function (i) { return i.value.toLowerCase().split(/[^a-z0-9']+/).filter(Boolean); });
      var V = {}; toks.forEach(function (t) { t.forEach(function (w) { V[w] = 1; }); });
      var vocab = Object.keys(V).sort().slice(0, 12), N = toks.length, sk = idfSel.input.value === "sk";
      var bow = toks.map(function (t) { return vocab.map(function (w) { return t.filter(function (x) { return x === w; }).length; }); });
      var df = vocab.map(function (w, j) { return bow.filter(function (r) { return r[j] > 0; }).length; });
      var idf = df.map(function (f) { return sk ? Math.log((1 + N) / (1 + f)) + 1 : Math.log(N / f); });
      var tf = bow.map(function (r) { return r.map(function (c, j) { return c * idf[j]; }); });
      var cell = "padding:2px 7px;font-family:var(--mono)", h = "<tr><th></th>" + vocab.map(function (w) { return "<th style='font-size:15px'>" + w + "</th>"; }).join("") + "</tr>";
      bow.forEach(function (r, i) { h += "<tr><th style='text-align:right'>BoW d" + (i + 1) + "</th>" + r.map(function (c) { return "<td style='" + cell + "'>" + c + "</td>"; }).join("") + "</tr>"; });
      h += "<tr><th style='text-align:right'>df</th>" + df.map(function (f) { return "<td style='" + cell + ";color:var(--muted)'>" + f + "</td>"; }).join("") + "</tr>";
      h += "<tr><th style='text-align:right'>idf</th>" + idf.map(function (v) { return "<td style='" + cell + ";font-weight:700;" + (v < 1e-9 ? "background:var(--chula-red-soft);color:var(--chula-red)" : "background:var(--pastel-yellow-soft)") + "'>" + v.toFixed(3) + "</td>"; }).join("") + "</tr>";
      tf.forEach(function (r, i) { h += "<tr><th style='text-align:right;color:var(--chula-pink)'>TF-IDF d" + (i + 1) + "</th>" + r.map(function (v) { return "<td style='" + cell + (v > 0 ? ";background:var(--chula-pink-soft);font-weight:700" : ";color:#B0B4BA") + "'>" + (v ? v.toFixed(3) : "0") + "</td>"; }).join("") + "</tr>"; });
      tbl.innerHTML = h;
      [["c12", 0, 1], ["c13", 0, 2], ["c23", 1, 2]].forEach(function (p) { ro.s[p[0]].innerHTML = "counts " + cos(bow[p[1]], bow[p[2]]).toFixed(3) + " &nbsp;→&nbsp; TF-IDF <span style='color:var(--chula-pink)'>" + cos(tf[p[1]], tf[p[2]]).toFixed(3) + "</span>"; });
      var zero = vocab.filter(function (w, j) { return idf[j] < 1e-9; });
      hint.innerHTML = (zero.length ? "In every document, so IDF = 0 and erased: <b>" + zero.join(", ") + "</b>. " : "") + (sk ? "Smoothed IDF: a word in every document keeps weight 1. scikit-learn also scales each row to unit length (cosines don't change)." : "Edit the reviews: a word gets weight when it is frequent <em>here</em> and rare <em>elsewhere</em>.");
    }
    ins.forEach(function (i) { i.addEventListener("input", draw); }); idfSel.input.addEventListener("change", draw);
    draw();
    return draw;
  };

  /* sgns: one skip-gram negative-sampling step in 2-D (Sec. 7.2) */
  builders.sgns = function (d) {
    var BOOK = { v: [1, 0.5], c: [0.4, 1.2], n: [0.5, -1] };
    var S = { v: BOOK.v.slice(), c: BOOK.c.slice(), n: BOOK.n.slice() }, prev = null, both = false;
    var ctrls = el("div", "ctrls");
    var eta = slider("learning rate η", 0.1, 2, 0.05, +attr(d, "eta", 0.5), function (v) { return v.toFixed(2); });
    var bStep = button("Take a step"), bBoth = button("Also update u<sub>c</sub> and u<sub>n</sub>"), bReset = button("Book example");
    ctrls.appendChild(eta.wrap); ctrls.appendChild(bStep); ctrls.appendChild(bBoth); ctrls.appendChild(bReset);
    var main = canvas(520, 430), side = el("div", "side");
    var ro = readout([["score s<sub>c</sub> = u<sub>c</sub>ᵀv<sub>w</sub>", "sc"], ["σ(s<sub>c</sub>): real pair", "pc"], ["score s<sub>n</sub> = u<sub>n</sub>ᵀv<sub>w</sub>", "sn"], ["σ(s<sub>n</sub>): fake pair", "pn"], ["loss", "L"], ["∇<sub>v</sub>L", "g"], ["after the step", "after"]]);
    side.appendChild(ro.el);
    side.appendChild(el("div", "legend-row", '<span><i class="key" style="background:' + NAVY + '"></i>centre v<sub>w</sub></span><span><i class="key" style="background:' + GREEN7 + '"></i>context u<sub>c</sub></span><span><i class="key" style="background:' + PINK + '"></i>negative u<sub>n</sub></span>'));
    side.appendChild(el("div", "hint", "Drag the tips of the arrows. The dashed grey arrow is the step −η∇<sub>v</sub>L."));
    var body = el("div", "demo-body"); body.appendChild(main.cv); body.appendChild(side);
    d.appendChild(ctrls); d.appendChild(body);
    var P = new Plot(main.ctx, { x: 20, y: 15, w: 480, h: 400 }, [-1.6, 2.0], [-1.4, 1.6]);
    function grads() {
      var v = S.v, c = S.c, n = S.n, sc = c[0] * v[0] + c[1] * v[1], sn = n[0] * v[0] + n[1] * v[1], pc = c7sig(sc), pn = c7sig(sn);
      return { sc: sc, sn: sn, pc: pc, pn: pn, L: -Math.log(pc) - Math.log(1 - pn),
               gv: [(pc - 1) * c[0] + pn * n[0], (pc - 1) * c[1] + pn * n[1]], gc: [(pc - 1) * v[0], (pc - 1) * v[1]], gn: [pn * v[0], pn * v[1]] };
    }
    var f3 = function (x) { return x.toFixed(3); }, vec = function (a) { return "(" + f3(a[0]) + ", " + f3(a[1]) + ")"; };
    function draw() {
      var ctx = main.ctx, g = grads(), e = +eta.input.value; ctx.clearRect(0, 0, 520, 430);
      ctx.save(); ctx.strokeStyle = LINE; ctx.lineWidth = 1;
      for (var t = -1.5; t <= 2.01; t += 0.5) { ctx.beginPath(); ctx.moveTo(P.X(t), 15); ctx.lineTo(P.X(t), 415); ctx.stroke(); }
      for (t = -1.0; t <= 1.51; t += 0.5) { ctx.beginPath(); ctx.moveTo(20, P.Y(t)); ctx.lineTo(500, P.Y(t)); ctx.stroke(); }
      ctx.strokeStyle = "#9AA0A6"; ctx.beginPath(); ctx.moveTo(P.X(0), 15); ctx.lineTo(P.X(0), 415); ctx.moveTo(20, P.Y(0)); ctx.lineTo(500, P.Y(0)); ctx.stroke(); ctx.restore();
      if (prev) c7arrow(ctx, P.X(0), P.Y(0), P.X(prev[0]), P.Y(prev[1]), "rgba(26,43,76,.25)", 2, [4, 4]);
      c7arrow(ctx, P.X(0), P.Y(0), P.X(S.c[0]), P.Y(S.c[1]), GREEN7, 3);
      c7arrow(ctx, P.X(0), P.Y(0), P.X(S.n[0]), P.Y(S.n[1]), PINK, 3);
      c7arrow(ctx, P.X(0), P.Y(0), P.X(S.v[0]), P.Y(S.v[1]), NAVY, 4);
      var nv = [S.v[0] - e * g.gv[0], S.v[1] - e * g.gv[1]];
      c7arrow(ctx, P.X(S.v[0]), P.Y(S.v[1]), P.X(nv[0]), P.Y(nv[1]), MUTED, 2, [6, 4]);
      [["v", "w", S.v, NAVY], ["u", "c", S.c, GREEN7], ["u", "n", S.n, PINK]].forEach(function (q) {
        P.dot(q[2][0], q[2][1], 7, "#fff", q[3]);
        var lx = P.X(q[2][0]) + 14, lyy = P.Y(q[2][1]) - 10;
        c4label(ctx, q[0], lx, lyy, { color: q[3], font: "italic 700 20px ", align: "left" });
        c4label(ctx, q[1], lx + 11, lyy + 6, { color: q[3], font: "italic 700 14px ", align: "left" });
      });
      ro.s.sc.textContent = f3(g.sc); ro.s.pc.textContent = f3(g.pc); ro.s.sn.textContent = f3(g.sn); ro.s.pn.textContent = f3(g.pn);
      ro.s.L.textContent = f3(g.L); ro.s.g.textContent = vec(g.gv);
      var nc = both ? [S.c[0] - e * g.gc[0], S.c[1] - e * g.gc[1]] : S.c, nn = both ? [S.n[0] - e * g.gn[0], S.n[1] - e * g.gn[1]] : S.n;
      ro.s.after.innerHTML = "s<sub>c</sub> → <span class='good'>" + f3(nc[0] * nv[0] + nc[1] * nv[1]) + "</span>, s<sub>n</sub> → <span class='good'>" + f3(nn[0] * nv[0] + nn[1] * nv[1]) + "</span>";
    }
    bStep.addEventListener("click", function () {
      var g = grads(), e = +eta.input.value; prev = S.v.slice();
      S.v = [S.v[0] - e * g.gv[0], S.v[1] - e * g.gv[1]];
      if (both) { S.c = [S.c[0] - e * g.gc[0], S.c[1] - e * g.gc[1]]; S.n = [S.n[0] - e * g.gn[0], S.n[1] - e * g.gn[1]]; }
      draw();
    });
    bBoth.addEventListener("click", function () { both = !both; bBoth.classList.toggle("on", both); draw(); });
    bReset.addEventListener("click", function () { S = { v: BOOK.v.slice(), c: BOOK.c.slice(), n: BOOK.n.slice() }; prev = null; draw(); });
    eta.input.addEventListener("input", draw);
    var drag = null;
    main.cv.addEventListener("pointerdown", function (ev) {
      var p = pointer(main.cv, ev), best = 18;
      ["v", "c", "n"].forEach(function (k) { var dd = Math.hypot(P.X(S[k][0]) - p.x, P.Y(S[k][1]) - p.y); if (dd < best) { best = dd; drag = k; } });
      if (drag) { main.cv.setPointerCapture(ev.pointerId); ev.preventDefault(); }
    });
    main.cv.addEventListener("pointermove", function (ev) {
      if (!drag) return; var p = P.inv(pointer(main.cv, ev).x, pointer(main.cv, ev).y);
      S[drag] = [Math.max(-1.55, Math.min(1.95, p[0])), Math.max(-1.35, Math.min(1.55, p[1]))]; prev = null; draw();
    });
    main.cv.addEventListener("pointerup", function () { drag = null; });
    draw();
    return draw;
  };

  /* rnn-grad: how a gradient decays (or explodes) over n steps back in time (Sec. 7.3, 7.4) */
  builders["rnn-grad"] = function (d) {
    var ctrls = el("div", "ctrls");
    var w = slider("RNN weight w", 0.2, 2, 0.05, +attr(d, "w", 0.5), function (v) { return v.toFixed(2); });
    var gm = slider("tanh′(a) per step", 0.1, 1, 0.05, +attr(d, "gamma", 1), function (v) { return v.toFixed(2); });
    var fg = slider("LSTM forget gate f", 0.3, 1, 0.001, +attr(d, "f", 0.5), function (v) { return v.toFixed(3); });
    ctrls.appendChild(w.wrap); ctrls.appendChild(gm.wrap); ctrls.appendChild(fg.wrap);
    var ctrlsB = el("div", "ctrls");
    [["w = 0.5", 0.5, 1, null], ["w = 1.5", 1.5, 1, null], ["w = 1.5, saturated", 1.5, 0.6, null], ["LSTM, default init", null, null, 0.5], ["LSTM, forget bias 3", null, null, 0.953]].forEach(function (p) {
      var b = button(p[0]); ctrlsB.appendChild(b);
      b.addEventListener("click", function () { if (p[1] != null) { w.input.value = p[1]; gm.input.value = p[2]; w.refresh(); gm.refresh(); } if (p[3] != null) { fg.input.value = p[3]; fg.refresh(); } draw(); });
    });
    var main = canvas(640, 360), side = el("div", "side");
    var ro = readout([["RNN factor per step", "r"], ["RNN after 10 · 20 · 50", "rv"], ["LSTM cell path per step", "l"], ["LSTM after 10 · 20 · 50", "lv"]]);
    side.appendChild(ro.el);
    side.appendChild(el("div", "legend-row", '<span><i class="key" style="background:' + NAVY + '"></i>plain RNN: (w·tanh′)ⁿ</span><span><i class="key" style="background:' + PINK + '"></i>LSTM cell path: fⁿ</span>'));
    side.appendChild(el("div", "hint", "The scalar case of Eq. (7.7): every step back multiplies the gradient by the same factor. Below the dotted line (10⁻³) the signal is practically gone."));
    var body = el("div", "demo-body"); body.appendChild(main.cv); body.appendChild(side);
    d.appendChild(ctrls); d.appendChild(ctrlsB); d.appendChild(body);
    var fmt = function (v) { return v >= 1e4 ? v.toExponential(1).replace("e+", "e") : v >= 0.01 ? v.toFixed(3) : v.toExponential(1); };
    function draw() {
      var ctx = main.ctx; ctx.clearRect(0, 0, 640, 360);
      var P = new Plot(ctx, { x: 70, y: 14, w: 550, h: 290 }, [0, 50], [1e-8, 1e4], { logy: true, yfmt: function (t) { return "10" + SUP(Math.round(Math.log10(t))); }, ylOff: 52 });
      P.axes([0, 10, 20, 30, 40, 50], [1e-8, 1e-6, 1e-4, 1e-2, 1, 1e2, 1e4], "steps back in time, n = T − k", "gradient factor");
      P.line([0, 50], [1, 1], "#9AA0A6", 1.2); P.line([0, 50], [1e-3, 1e-3], MUTED, 1.2, [2, 4]);
      var r = +w.input.value * +gm.input.value, f = +fg.input.value, xs = [], ry = [], ly = [];
      for (var n = 0; n <= 50; n++) { xs.push(n); ry.push(Math.pow(r, n)); ly.push(Math.pow(f, n)); }
      P.clip(); P.line(xs, ry, NAVY, 3); P.line(xs, ly, PINK, 3); ctx.restore();
      ro.s.r.textContent = r.toFixed(3); ro.s.r.className = r > 1.001 ? "bad" : "";
      ro.s.rv.textContent = [10, 20, 50].map(function (k) { return fmt(Math.pow(r, k)); }).join(" · ");
      ro.s.l.textContent = f.toFixed(3);
      ro.s.lv.textContent = [10, 20, 50].map(function (k) { return fmt(Math.pow(f, k)); }).join(" · ");
    }
    [w, gm, fg].forEach(function (s) { s.input.addEventListener("input", draw); });
    draw();
    return draw;
  };

  /* clip: clipping a gradient by its norm versus by value (Sec. 7.3) */
  builders.clip = function (d) {
    var g = attr(d, "g", "3,4").split(",").map(Number);
    var ctrls = el("div", "ctrls");
    var tau = slider("threshold τ", 0.25, 4.5, 0.05, +attr(d, "tau", 1), function (v) { return v.toFixed(2); });
    ctrls.appendChild(tau.wrap);
    var main = canvas(460, 440), side = el("div", "side");
    var ro = readout([["gradient g", "g"], ["‖g‖", "n"], ["clip the norm", "cn"], ["clip each entry", "cv"], ["direction change", "ang"]]);
    side.appendChild(ro.el);
    side.appendChild(el("div", "legend-row", '<span><i class="key" style="background:' + NAVY + '"></i>g</span><span><i class="key" style="background:' + PINK + '"></i>g · min(1, τ/‖g‖)</span><span><i class="key" style="background:' + BLUE + '"></i>each entry clipped to [−τ, τ]</span>'));
    side.appendChild(el("div", "hint", "Drag the tip of g. Norm clipping only shortens the step; value clipping also turns it."));
    var body = el("div", "demo-body"); body.appendChild(main.cv); body.appendChild(side);
    d.appendChild(ctrls); d.appendChild(body);
    var P = new Plot(main.ctx, { x: 20, y: 20, w: 400, h: 400 }, [-5, 5], [-5, 5]);
    var f2 = function (a) { return "(" + a[0].toFixed(2) + ", " + a[1].toFixed(2) + ")"; };
    function draw() {
      var ctx = main.ctx, t = +tau.input.value, n = Math.hypot(g[0], g[1]), s = Math.min(1, t / (n || 1));
      var gn = [g[0] * s, g[1] * s], gv = g.map(function (x) { return Math.max(-t, Math.min(t, x)); });
      ctx.clearRect(0, 0, 460, 440);
      ctx.save(); ctx.strokeStyle = LINE; ctx.lineWidth = 1;
      for (var k = -5; k <= 5; k++) { ctx.beginPath(); ctx.moveTo(P.X(k), 20); ctx.lineTo(P.X(k), 420); ctx.moveTo(20, P.Y(k)); ctx.lineTo(420, P.Y(k)); ctx.stroke(); }
      ctx.strokeStyle = "#9AA0A6"; ctx.beginPath(); ctx.moveTo(P.X(0), 20); ctx.lineTo(P.X(0), 420); ctx.moveTo(20, P.Y(0)); ctx.lineTo(420, P.Y(0)); ctx.stroke();
      ctx.setLineDash([6, 4]); ctx.lineWidth = 2;
      ctx.strokeStyle = PINK; ctx.beginPath(); ctx.arc(P.X(0), P.Y(0), P.X(t) - P.X(0), 0, 2 * Math.PI); ctx.stroke();
      ctx.strokeStyle = BLUE; ctx.strokeRect(P.X(-t), P.Y(t), P.X(t) - P.X(-t), P.Y(-t) - P.Y(t)); ctx.restore();
      c7arrow(ctx, P.X(0), P.Y(0), P.X(g[0]), P.Y(g[1]), NAVY, 3);
      c7arrow(ctx, P.X(0), P.Y(0), P.X(gv[0]), P.Y(gv[1]), BLUE, 3);
      c7arrow(ctx, P.X(0), P.Y(0), P.X(gn[0]), P.Y(gn[1]), PINK, 4);
      P.dot(g[0], g[1], 7, "#fff", NAVY);
      var dot = g[0] * gv[0] + g[1] * gv[1], nv = Math.hypot(gv[0], gv[1]), ang = n && nv ? Math.acos(Math.max(-1, Math.min(1, dot / (n * nv)))) * 180 / Math.PI : 0;
      ro.s.g.textContent = f2(g); ro.s.n.textContent = n.toFixed(2);
      ro.s.cn.textContent = f2(gn) + ", norm " + Math.hypot(gn[0], gn[1]).toFixed(2);
      ro.s.cv.textContent = f2(gv) + ", norm " + nv.toFixed(2);
      ro.s.ang.textContent = "norm clip 0.0°, value clip " + ang.toFixed(1) + "°"; ro.s.ang.className = ang > 0.05 ? "bad" : "";
    }
    tau.input.addEventListener("input", draw);
    var drag = false;
    main.cv.addEventListener("pointerdown", function (ev) { var p = pointer(main.cv, ev); if (Math.hypot(P.X(g[0]) - p.x, P.Y(g[1]) - p.y) < 20) { drag = true; main.cv.setPointerCapture(ev.pointerId); ev.preventDefault(); } });
    main.cv.addEventListener("pointermove", function (ev) { if (!drag) return; var p = pointer(main.cv, ev), q = P.inv(p.x, p.y); g = [Math.max(-5, Math.min(5, Math.round(q[0] * 10) / 10)), Math.max(-5, Math.min(5, Math.round(q[1] * 10) / 10))]; draw(); });
    main.cv.addEventListener("pointerup", function () { drag = false; });
    draw();
    return draw;
  };

  /* lstm-cell: one LSTM unit, one time step (Sec. 7.4) */
  builders["lstm-cell"] = function (d) {
    var PRE = { book: [2, 2, 0, 1, 1], copy: [2, 6, -6, 1, 1], erase: [2, -6, 6, 1, 1], init: [2, 0, 0, 1, 0] };
    var ctrls = el("div", "ctrls");
    var ps = select("preset", [["book", "book example"], ["copy", "copy: f ≈ 1, i ≈ 0"], ["erase", "erase: f ≈ 0, i ≈ 1"], ["init", "default init: gates ≈ 0.5"]], attr(d, "preset", "book"));
    ctrls.appendChild(ps.wrap);
    var names = [["old memory cₜ₋₁", -3, 3], ["forget pre-activation", -6, 6], ["input pre-activation", -6, 6], ["candidate pre-activation", -3, 3], ["output pre-activation", -6, 6]];
    var sl = names.map(function (n, i) { return slider(n[0], n[1], n[2], 0.1, PRE[attr(d, "preset", "book")][i], function (v) { return v.toFixed(1); }); });
    var steps = slider("steps n", 1, 100, 1, 20);
    var main = canvas(640, 330), side = el("div", "side");
    sl.forEach(function (s) { s.wrap.style.justifyContent = "space-between"; s.input.style.width = "130px"; side.appendChild(s.wrap); });
    var ro = readout([["fⁿ: gradient kept along the cell path", "keep"]]);
    side.appendChild(steps.wrap); side.appendChild(ro.el);
    var body = el("div", "demo-body"); body.appendChild(main.cv); body.appendChild(side);
    d.appendChild(ctrls); d.appendChild(body);
    function box(ctx, x, y, w, h, fill, title, val, color) {
      ctx.save(); ctx.fillStyle = fill; ctx.strokeStyle = color || "#9AA0A6"; ctx.lineWidth = 1.5;
      ctx.beginPath(); if (ctx.roundRect) ctx.roundRect(x - w / 2, y - h / 2, w, h, 8); else ctx.rect(x - w / 2, y - h / 2, w, h); ctx.fill(); ctx.stroke(); ctx.restore();
      c4label(ctx, title, x, y - 4, { font: "600 14px ", color: MUTED });
      c4label(ctx, val, x, y + 17, { font: "700 18px ", color: color || "#202124" });
    }
    function op(ctx, x, y, s) { ctx.save(); ctx.fillStyle = "#fff"; ctx.strokeStyle = NAVY; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(x, y, 15, 0, 2 * Math.PI); ctx.fill(); ctx.stroke(); ctx.restore(); c4label(ctx, s, x, y + 7, { font: "700 20px ", color: NAVY }); }
    function line(ctx, pts, color, w) { ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = w || 2; ctx.beginPath(); pts.forEach(function (p, i) { if (i) ctx.lineTo(p[0], p[1]); else ctx.moveTo(p[0], p[1]); }); ctx.stroke(); ctx.restore(); }
    function draw() {
      var v = sl.map(function (s) { return +s.input.value; });
      var c0 = v[0], f = c7sig(v[1]), i = c7sig(v[2]), g = Math.tanh(v[3]), o = c7sig(v[4]), c1 = f * c0 + i * g, h = o * Math.tanh(c1);
      var ctx = main.ctx; ctx.clearRect(0, 0, 640, 330);
      line(ctx, [[60, 70], [580, 70]], PINK, 5);
      c4label(ctx, "cell state: the additive memory path", 320, 30, { color: PINK, font: "700 15px " });
      line(ctx, [[200, 70], [200, 150]], NAVY); line(ctx, [[360, 70], [360, 150]], NAVY);
      line(ctx, [[500, 70], [500, 170]], NAVY); line(ctx, [[500, 230], [500, 270], [560, 270]], NAVY); line(ctx, [[420, 270], [470, 270]], NAVY);
      op(ctx, 200, 70, "×"); op(ctx, 360, 70, "+"); op(ctx, 500, 270, "×");
      box(ctx, 60, 70, 100, 54, "#EEF4FE", "cₜ₋₁", c0.toFixed(3));
      box(ctx, 580, 70, 100, 54, "#FFE8A3", "cₜ", c1.toFixed(3), PINK);
      box(ctx, 200, 175, 120, 54, "#F0FDF4", "forget f = σ(·)", f.toFixed(3), GREEN7);
      box(ctx, 360, 175, 150, 54, "#F0FDF4", "i · g = " + i.toFixed(2) + " · " + g.toFixed(2), (i * g).toFixed(3), GREEN7);
      box(ctx, 500, 200, 110, 54, "#fff", "tanh(cₜ)", Math.tanh(c1).toFixed(3));
      box(ctx, 380, 270, 100, 54, "#F0FDF4", "output o", o.toFixed(3), GREEN7);
      box(ctx, 590, 270, 90, 54, "#FFE8A3", "hₜ", h.toFixed(3), PINK);
      c4label(ctx, "cₜ = " + f.toFixed(3) + "·" + c0.toFixed(2) + " + " + i.toFixed(3) + "·" + g.toFixed(3) + " = " + c1.toFixed(3), 200, 250, { font: "600 15px ", color: MUTED });
      c4label(ctx, "kept " + Math.round(100 * f) + "% of the old memory", 200, 300, { font: "600 15px ", color: MUTED });
      var n = +steps.input.value, k = Math.pow(f, n);
      ro.s.keep.textContent = f.toFixed(3) + SUP(n) + " = " + (k >= 0.01 ? k.toFixed(3) : k.toExponential(1));
    }
    sl.concat([steps]).forEach(function (s) { s.input.addEventListener("input", draw); });
    ps.input.addEventListener("change", function () { PRE[ps.input.value].forEach(function (x, i) { sl[i].input.value = x; sl[i].refresh(); }); draw(); });
    draw();
    return draw;
  };

  /* =====================================================================
     Chapter 6 helpers: boxes in image coordinates (x to the right, y DOWN),
     always xyxy in pixels, as in torchvision
     ===================================================================== */
  function c6iou(a, b) { // Eq. (6.1)
    var x1 = Math.max(a[0], b[0]), y1 = Math.max(a[1], b[1]), x2 = Math.min(a[2], b[2]), y2 = Math.min(a[3], b[3]);
    var iw = Math.max(0, x2 - x1), ih = Math.max(0, y2 - y1), I = iw * ih;
    var U = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - I;
    return { I: I, U: U, v: U > 0 ? I / U : 0, iw: iw, ih: ih, box: iw > 0 && ih > 0 ? [x1, y1, x2, y2] : null };
  }
  function c6view(xr, yr, S, ox, oy) { // image coordinates → canvas pixels
    return { S: S, xr: xr, yr: yr,
      X: function (x) { return ox + (x - xr[0]) * S; }, Y: function (y) { return oy + (y - yr[0]) * S; },
      x: function (px) { return xr[0] + (px - ox) / S; }, y: function (py) { return yr[0] + (py - oy) / S; } };
  }
  function c6image(ctx, V, step, lab) { // the image area: light pixel grid and coordinate ticks (y grows downwards)
    var x0 = V.X(V.xr[0]), y0 = V.Y(V.yr[0]), x1 = V.X(V.xr[1]), y1 = V.Y(V.yr[1]), x, y;
    ctx.save(); ctx.fillStyle = "#F4F6F8"; ctx.fillRect(x0, y0, x1 - x0, y1 - y0);
    ctx.strokeStyle = "rgba(95,99,104,.13)"; ctx.lineWidth = 1;
    for (x = Math.ceil(V.xr[0] / step) * step; x <= V.xr[1]; x += step) { ctx.beginPath(); ctx.moveTo(V.X(x), y0); ctx.lineTo(V.X(x), y1); ctx.stroke(); }
    for (y = Math.ceil(V.yr[0] / step) * step; y <= V.yr[1]; y += step) { ctx.beginPath(); ctx.moveTo(x0, V.Y(y)); ctx.lineTo(x1, V.Y(y)); ctx.stroke(); }
    ctx.fillStyle = MUTED; ctx.font = "12px " + FONT; ctx.textAlign = "center"; ctx.textBaseline = "bottom";
    for (x = Math.ceil(V.xr[0] / lab) * lab; x <= V.xr[1]; x += lab) ctx.fillText(x, V.X(x), y0 - 3);
    ctx.textAlign = "right"; ctx.textBaseline = "middle";
    for (y = Math.ceil(V.yr[0] / lab) * lab; y <= V.yr[1]; y += lab) ctx.fillText(y, x0 - 5, V.Y(y));
    ctx.restore();
  }
  function c6box(ctx, V, b, color, o) { // one box, with an optional label tag above (or below) its top-left corner
    o = o || {};
    var lw = o.width || 3, x = V.X(b[0]), y = V.Y(b[1]), w = (b[2] - b[0]) * V.S, h = (b[3] - b[1]) * V.S;
    ctx.save();
    if (o.alpha != null) ctx.globalAlpha = o.alpha;
    if (o.fill) { ctx.fillStyle = o.fill; ctx.fillRect(x, y, w, h); }
    ctx.strokeStyle = color; ctx.lineWidth = lw; if (o.dash) ctx.setLineDash(o.dash); ctx.strokeRect(x, y, w, h);
    if (o.label) {
      ctx.setLineDash([]); ctx.font = "700 14px " + FONT;
      var tw = ctx.measureText(o.label).width + 10, ly = o.below ? y + h + lw / 2 : y - 20 - lw / 2, lx = o.right ? x + w + lw / 2 - tw : x - lw / 2;
      ctx.fillStyle = o.labelBg || color; ctx.fillRect(lx, ly, tw, 20);
      ctx.fillStyle = o.labelInk || "#fff"; ctx.textAlign = "left"; ctx.textBaseline = "middle"; ctx.fillText(o.label, lx + 5, ly + 10.5);
    }
    ctx.restore();
  }
  function c6f(v, dp) { var s = Math.abs(v).toFixed(dp == null ? 3 : dp); return (v < 0 && +s !== 0 ? "−" : "") + s; }
  function c6tup(a, dp) { return "(" + a.map(function (v) { return c6f(v, dp == null ? 0 : dp); }).join(", ") + ")"; }
  function c6n(v) { return Math.round(v).toLocaleString("en-US"); }
  function c6clamp(v, a, b) { return Math.max(a, Math.min(b, v)); }
  function c6lab(s, html) { s.wrap.replaceChild(el("span", "", html), s.wrap.firstChild); return s; } // slider label with <sub>

  /* =====================================================================
     iou: drag a predicted box against the ground truth (Sec. 6.1)
     ===================================================================== */
  builders.iou = function (d) {
    var G = [40, 20, 120, 100], XMAX = 200, YMAX = 125;
    var PRE = { exact: [40, 20, 120, 100], s10: [50, 30, 130, 110], s20: [60, 40, 140, 120], wide: [40, 20, 160, 100], inside: [60, 40, 100, 80], apart: [140, 55, 190, 115] };
    var P = attr(d, "pred", "50,30,130,110").split(",").map(Number);
    var ctrls = el("div", "ctrls");
    [["exact", "exact"], ["s10", "shift 10 px"], ["s20", "shift 20 px"], ["wide", "1.5× too wide"], ["inside", "half size, inside"], ["apart", "no overlap"]].forEach(function (p) {
      var b = button(p[1]); ctrls.appendChild(b);
      b.addEventListener("click", function () { P = PRE[p[0]].slice(); draw(); });
    });
    ctrls.appendChild(el("span", "hint", "drag the pink box · drag a corner square to resize"));
    var CW = 650, CH = 420, V = c6view([0, XMAX], [0, YMAX], 3, 36, 30);
    var main = canvas(CW, CH), side = el("div", "side");
    var ro = readout([["B<sub>p</sub> in xyxy", "xyxy"], ["xywh (COCO)", "xywh"], ["cxcywh ÷ (640, 480) (YOLO)", "yolo"], ["intersection I", "I"], ["union", "U"], ["IoU = I / union", "iou"], ["a hit at IoU ≥ 0.5?", "hit"]]);
    side.appendChild(ro.el);
    side.appendChild(el("div", "legend-row", '<span><i class="key" style="background:' + NAVY + '"></i>B<sub>g</sub>, ground truth (40, 20, 120, 100)</span><span><i class="key" style="background:' + PINK + '"></i>B<sub>p</sub>, prediction</span><span><i class="key" style="background:#FFE9A8"></i>union</span><span><i class="key" style="background:rgba(224,0,108,.35)"></i>intersection</span>'));
    side.appendChild(el("div", "hint", "Coordinates are pixels in the top-left corner of a 640×480 belt frame; y grows downwards."));
    var body = el("div", "demo-body"); body.appendChild(main.cv); body.appendChild(side);
    d.appendChild(ctrls); d.appendChild(body);
    function fill(ctx, b, c) { ctx.fillStyle = c; ctx.fillRect(V.X(b[0]), V.Y(b[1]), (b[2] - b[0]) * V.S, (b[3] - b[1]) * V.S); }
    function draw() {
      var ctx = main.ctx, r = c6iou(P, G), w = P[2] - P[0], h = P[3] - P[1];
      ctx.clearRect(0, 0, CW, CH);
      c6image(ctx, V, 10, 20);
      fill(ctx, G, "#FFE9A8"); fill(ctx, P, "#FFE9A8");          // the union …
      if (r.box) fill(ctx, r.box, "rgba(224,0,108,.30)");        // … and the intersection inside it
      c6box(ctx, V, G, NAVY, { dash: [9, 6], label: "ground truth" });
      c6box(ctx, V, P, PINK, { label: "prediction", below: true, right: true });
      [[P[0], P[1]], [P[2], P[3]]].forEach(function (c) { ctx.fillStyle = "#fff"; ctx.strokeStyle = PINK; ctx.lineWidth = 2.5; ctx.fillRect(V.X(c[0]) - 6, V.Y(c[1]) - 6, 12, 12); ctx.strokeRect(V.X(c[0]) - 6, V.Y(c[1]) - 6, 12, 12); });
      ro.s.xyxy.textContent = c6tup(P);
      ro.s.xywh.textContent = c6tup([P[0], P[1], w, h]);
      ro.s.yolo.textContent = c6tup([(P[0] + P[2]) / 2 / 640, (P[1] + P[3]) / 2 / 480, w / 640, h / 480], 3);
      ro.s.I.textContent = r.iw + " × " + r.ih + " = " + c6n(r.I);
      ro.s.U.textContent = c6n(w * h) + " + 6,400 − " + c6n(r.I) + " = " + c6n(r.U);
      ro.s.iou.textContent = r.v.toFixed(3); ro.s.iou.className = r.v >= 0.5 ? "good" : "bad";
      ro.s.hit.textContent = r.v >= 0.5 ? "yes: true positive" : "no: false positive"; ro.s.hit.className = r.v >= 0.5 ? "good" : "bad";
    }
    var drag = null;
    function where(e) { var p = pointer(main.cv, e); return { x: V.x(p.x), y: V.y(p.y) }; }
    function hit(q) {
      var tol = 9 / V.S;
      if (Math.abs(q.x - P[2]) < tol && Math.abs(q.y - P[3]) < tol) return "br";
      if (Math.abs(q.x - P[0]) < tol && Math.abs(q.y - P[1]) < tol) return "tl";
      if (q.x > P[0] && q.x < P[2] && q.y > P[1] && q.y < P[3]) return "mv";
      return null;
    }
    main.cv.addEventListener("pointerdown", function (e) {
      var q = where(e), m = hit(q); if (!m) return;
      drag = { m: m, dx: q.x - P[0], dy: q.y - P[1] };
      main.cv.setPointerCapture(e.pointerId); e.preventDefault();
    });
    main.cv.addEventListener("pointermove", function (e) {
      var q = where(e);
      if (!drag) { var m = hit(q); main.cv.style.cursor = m === "mv" ? "move" : m ? "nwse-resize" : "default"; return; }
      var w = P[2] - P[0], h = P[3] - P[1], x = Math.round(q.x), y = Math.round(q.y);
      if (drag.m === "mv") { var nx = c6clamp(Math.round(q.x - drag.dx), 0, XMAX - w), ny = c6clamp(Math.round(q.y - drag.dy), 0, YMAX - h); P = [nx, ny, nx + w, ny + h]; }
      else if (drag.m === "br") { P[2] = c6clamp(x, P[0] + 6, XMAX); P[3] = c6clamp(y, P[1] + 6, YMAX); }
      else { P[0] = c6clamp(x, 0, P[2] - 6); P[1] = c6clamp(y, 0, P[3] - 6); }
      draw();
    });
    ["pointerup", "pointercancel"].forEach(function (ev) { main.cv.addEventListener(ev, function () { drag = null; }); });
    draw();
    return draw;
  };

  /* =====================================================================
     anchor: encode a box as offsets t from an anchor, decode t back (Eqs. 6.2–6.3)
     ===================================================================== */
  builders.anchor = function (d) {
    var G = [40, 20, 120, 100], A = { x: 88, y: 64, w: 64, h: 128 };
    var T = [(80 - A.x) / A.w, (60 - A.y) / A.h, Math.log(80 / A.w), Math.log(80 / A.h)];   // targets for B_g, Eq. (6.2)
    var ctrls = el("div", "ctrls");
    var f3 = function (v) { return c6f(v, 3); };
    var sx = c6lab(slider("t", -0.6, 0.6, 0.005, 0, f3), "t<sub>x</sub>"), sy = c6lab(slider("t", -0.6, 0.6, 0.005, 0, f3), "t<sub>y</sub>");
    var sw = c6lab(slider("t", -1.2, 1.2, 0.005, 0, f3), "t<sub>w</sub>"), sh = c6lab(slider("t", -1.2, 1.2, 0.005, 0, f3), "t<sub>h</sub>");
    [sx, sy, sw, sh].forEach(function (s) { s.input.style.width = "130px"; ctrls.appendChild(s.wrap); });
    var b0 = button("t = 0: the anchor"), bT = button("the targets t*"), bY = button("your turn: (0.25, 0, log 1.5, 0)");
    var ctrls2 = el("div", "ctrls"); [b0, bT, bY].forEach(function (b) { ctrls2.appendChild(b); });
    function set(t) { [sx, sy, sw, sh].forEach(function (s, k) { s.input.value = t[k]; s.refresh(); }); draw(); }
    b0.addEventListener("click", function () { set([0, 0, 0, 0]); });
    bT.addEventListener("click", function () { set(T); });
    bY.addEventListener("click", function () { set([0.25, 0, Math.log(1.5), 0]); });
    var CW = 600, CH = 410, V = c6view([0, 210], [-10, 140], 2.55, 40, 22);
    var main = canvas(CW, CH), side = el("div", "side");
    var ro = readout([["anchor: centre, size", "a"], ["targets t* for B<sub>g</sub> (Eq. 6.2)", "t"], ["decoded centre x<sub>a</sub> + t<sub>x</sub>w<sub>a</sub>, y<sub>a</sub> + t<sub>y</sub>h<sub>a</sub>", "c"], ["decoded size w<sub>a</sub>e<sup>t<sub>w</sub></sup> × h<sub>a</sub>e<sup>t<sub>h</sub></sup>", "s"], ["decoded box (xyxy)", "b"], ["IoU with B<sub>g</sub>", "iou"]]);
    side.appendChild(ro.el);
    side.appendChild(el("div", "legend-row", '<span><i class="key" style="background:' + NAVY + '"></i>B<sub>g</sub> (40, 20, 120, 100)</span><span><i class="key" style="background:' + BLUE + '"></i>anchor</span><span><i class="key" style="background:' + PINK + '"></i>decoded prediction</span>'));
    side.appendChild(el("div", "hint", "t<sub>w</sub> = ±0.693 doubles or halves the width: equal steps in log space."));
    var body = el("div", "demo-body"); body.appendChild(main.cv); body.appendChild(side);
    d.appendChild(ctrls); d.appendChild(ctrls2); d.appendChild(body);
    function draw() {
      var t = [+sx.input.value, +sy.input.value, +sw.input.value, +sh.input.value];
      var x = A.x + t[0] * A.w, y = A.y + t[1] * A.h, w = A.w * Math.exp(t[2]), h = A.h * Math.exp(t[3]);   // Eq. (6.3)
      var B = [x - w / 2, y - h / 2, x + w / 2, y + h / 2], Ab = [A.x - A.w / 2, A.y - A.h / 2, A.x + A.w / 2, A.y + A.h / 2];
      var ctx = main.ctx; ctx.clearRect(0, 0, CW, CH);
      c6image(ctx, V, 10, 20);
      c6box(ctx, V, G, NAVY, { dash: [9, 6], label: "ground truth" });
      c6box(ctx, V, Ab, BLUE, { dash: [4, 4], width: 2.5, label: "anchor", labelBg: BLUE, below: true, right: true });
      c6box(ctx, V, B, PINK, { width: 3, fill: "rgba(224,0,108,.08)" });
      ctx.save(); ctx.strokeStyle = PINK; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(V.X(A.x), V.Y(A.y)); ctx.lineTo(V.X(x), V.Y(y)); ctx.stroke(); ctx.restore();
      ctx.fillStyle = BLUE; ctx.beginPath(); ctx.arc(V.X(A.x), V.Y(A.y), 4.5, 0, 7); ctx.fill();
      ctx.fillStyle = PINK; ctx.beginPath(); ctx.arc(V.X(x), V.Y(y), 5, 0, 7); ctx.fill();
      var r = c6iou(B, G).v;
      ro.s.a.textContent = "(88, 64), 64 × 128";
      ro.s.t.textContent = c6tup(T, 3);
      ro.s.c.textContent = "(" + c6f(x, 1) + ", " + c6f(y, 1) + ")";
      ro.s.s.textContent = c6f(w, 1) + " × " + c6f(h, 1) + "  (×" + Math.exp(t[2]).toFixed(2) + ", ×" + Math.exp(t[3]).toFixed(2) + ")";
      ro.s.b.textContent = c6tup(B, 0);
      ro.s.iou.textContent = r.toFixed(3); ro.s.iou.className = r >= 0.5 ? "good" : "bad";
    }
    [sx, sy, sw, sh].forEach(function (s) { s.input.addEventListener("input", draw); });
    draw();
    return draw;
  };

  /* =====================================================================
     nms: greedy non-maximum suppression, step by step (Sec. 6.1, Listing 6.1)
     ===================================================================== */
  builders.nms = function (d) {
    var SETS = {
      book: { name: "book example: 4 bottle boxes", boxes: [["A", [40, 20, 120, 100], 0.9, "tl"], ["B", [50, 25, 128, 104], 0.8, "br"], ["C", [150, 30, 210, 100], 0.7, "tl"], ["D", [60, 40, 140, 120], 0.3, "bl"]] },
      crowd: { name: "crowded: two bottles side by side + a can", boxes: [["A", [40, 12, 110, 112], 0.92, "tl"], ["B", [80, 15, 150, 115], 0.88, "tr"], ["C", [46, 17, 114, 117], 0.74, "bl"], ["D", [76, 9, 146, 109], 0.55, "br"], ["E", [168, 50, 214, 116], 0.4, "tl"]] }
    };
    var ctrls = el("div", "ctrls");
    var set = select("detections", [["book", SETS.book.name], ["crowd", SETS.crowd.name]], attr(d, "set", "book"));
    var nt = slider("NMS IoU threshold", 0.1, 0.95, 0.05, +attr(d, "nms", 0.5), function (v) { return v.toFixed(2); });
    var st = slider("score threshold", 0, 0.95, 0.05, +attr(d, "score", 0), function (v) { return v.toFixed(2); });
    nt.input.style.width = st.input.style.width = "130px";
    [set.wrap, nt.wrap, st.wrap].forEach(function (w) { ctrls.appendChild(w); });
    var ctrls2 = el("div", "ctrls"), bN = button("Next step ▶"), bA = button("Run all"), bR = button("Reset");
    [bN, bA, bR].forEach(function (b) { ctrls2.appendChild(b); });
    ctrls2.appendChild(el("span", "hint", "green = kept · red dashed = removed as a duplicate · faded = below the score threshold"));
    var CW = 600, CH = 380, V = c6view([0, 225], [0, 125], 2.45, 38, 30);
    var main = canvas(CW, CH), side = el("div", "side");
    var log = el("div"); log.style.cssText = "display:grid;gap:7px;font-size:16px;line-height:1.35;max-width:520px";
    var ro = readout([["output", "out"]]);
    side.appendChild(log); side.appendChild(ro.el);
    var body = el("div", "demo-body"); body.appendChild(main.cv); body.appendChild(side);
    d.appendChild(ctrls); d.appendChild(ctrls2); d.appendChild(body);
    var ev = [], stage = 0, boxes = [];
    function run() { // the whole greedy run as a list of events
      boxes = SETS[set.input.value].boxes.map(function (b) { return { id: b[0], b: b[1], s: b[2], pos: b[3] }; });   // pos: where the label tag goes (t/b, l/r)
      var order = boxes.slice().sort(function (a, b) { return b.s - a.s; }), t = +nt.input.value, s0 = +st.input.value;
      ev = [{ t: "score", ids: order.filter(function (o) { return o.s < s0; }).map(function (o) { return o.id; }) }];
      var rest = order.filter(function (o) { return o.s >= s0; });
      while (rest.length) {
        var k = rest[0], sup = [], stay = [];
        rest.slice(1).forEach(function (o) { var v = c6iou(k.b, o.b).v; (v > t ? sup : stay).push({ id: o.id, v: v }); });
        ev.push({ t: "keep", id: k.id, s: k.s, sup: sup, stay: stay });
        rest = rest.slice(1).filter(function (o) { return !sup.some(function (z) { return z.id === o.id; }); });
      }
    }
    function byId(id) { return boxes.filter(function (b) { return b.id === id; })[0]; }
    function draw() {
      var t = +nt.input.value, s0 = +st.input.value, state = {}, note = {}, lines = [], last = null;
      boxes.forEach(function (b) { state[b.id] = "raw"; });
      var sorted = boxes.slice().sort(function (a, b) { return b.s - a.s; });
      lines.push("Sorted by score: " + sorted.map(function (b) { return "<b>" + b.id + "</b> " + b.s.toFixed(2); }).join(", ") + ".");
      for (var k = 0; k < stage && k < ev.length; k++) {
        var e = ev[k];
        if (e.t === "score") {
          e.ids.forEach(function (id) { state[id] = "score"; });
          lines.push(s0 === 0 ? "No score threshold: every box goes to NMS." :
            "Score threshold " + s0.toFixed(2) + ": " + (e.ids.length ? "drop " + e.ids.map(function (id) { return "<b>" + id + "</b> (" + byId(id).s.toFixed(2) + ")"; }).join(", ") : "nothing is below it") + ".");
        } else {
          state[e.id] = "kept"; last = e.id;
          e.sup.forEach(function (z) { state[z.id] = "sup"; note[z.id] = "IoU " + z.v.toFixed(2) + " with " + e.id; });
          var txt = "Keep <b style='color:#1E7B3C'>" + e.id + "</b> (" + e.s.toFixed(2) + ").";
          if (e.sup.length) txt += " " + e.sup.map(function (z) { return "IoU(" + e.id + "," + z.id + ") = " + z.v.toFixed(2); }).join(", ") + " &gt; " + t.toFixed(2) + ": <b style='color:#D93025'>remove " + e.sup.map(function (z) { return z.id; }).join(", ") + "</b>.";
          if (e.stay.length) txt += " " + e.stay.map(function (z) { return z.id + " (" + z.v.toFixed(2) + ")"; }).join(", ") + (e.stay.length > 1 ? " stay." : " stays.");
          if (!e.sup.length && !e.stay.length) txt += " Nothing left to compare.";
          lines.push(txt);
        }
      }
      var done = stage >= ev.length;
      if (!done) lines.push("<span style='color:#5F6368'>Press <b>Next step</b>.</span>");
      log.innerHTML = lines.map(function (l, i) { return "<div" + (i === lines.length - 1 && done ? " style='font-weight:600'" : "") + ">" + (i ? i + ". " : "") + l + "</div>"; }).join("");
      var kept = boxes.filter(function (b) { return state[b.id] === "kept"; }).map(function (b) { return b.id; });
      ro.s.out.textContent = done ? "{" + kept.join(", ") + "}  (" + kept.length + " box" + (kept.length === 1 ? "" : "es") + ")" : "…";
      var ctx = main.ctx; ctx.clearRect(0, 0, CW, CH);
      c6image(ctx, V, 10, 25);
      var rank = { score: 0, sup: 1, raw: 2, kept: 3 };
      boxes.slice().sort(function (a, b) { return rank[state[a.id]] - rank[state[b.id]]; }).forEach(function (b) {
        var s = state[b.id], lab = b.id + " " + b.s.toFixed(2), bl = b.pos.charAt(0) === "b", rt = b.pos.charAt(1) === "r";
        if (s === "score") c6box(ctx, V, b.b, MUTED, { dash: [2, 4], width: 2, alpha: 0.4, label: lab, labelBg: MUTED, below: bl, right: rt });
        else if (s === "sup") c6box(ctx, V, b.b, "#D93025", { dash: [7, 5], width: 2.5, alpha: 0.75, label: lab + " ✗ " + note[b.id], labelBg: "#D93025", below: bl, right: rt });
        else if (s === "kept") c6box(ctx, V, b.b, "#1E7B3C", { width: b.id === last ? 5 : 4, fill: b.id === last ? "rgba(52,168,83,.12)" : null, label: lab + " ✓", labelBg: "#1E7B3C", below: bl, right: rt });
        else c6box(ctx, V, b.b, NAVY, { width: 2.5, label: lab, below: bl, right: rt });
      });
    }
    function rerun(all) { run(); stage = all ? ev.length : 0; draw(); }
    set.input.addEventListener("change", function () { rerun(false); });
    nt.input.addEventListener("input", function () { rerun(true); });
    st.input.addEventListener("input", function () { rerun(true); });
    bN.addEventListener("click", function () { if (stage < ev.length) stage++; draw(); });
    bA.addEventListener("click", function () { stage = ev.length; draw(); });
    bR.addEventListener("click", function () { stage = 0; draw(); });
    run(); stage = attr(d, "stage", "0") === "all" ? ev.length : 0; draw();
    return draw;
  };

  /* =====================================================================
     focal: FL(p_t) = −(1 − p_t)^γ log p_t, and who owns the loss (Eq. 6.6)
     ===================================================================== */
  builders.focal = function (d) {
    var ctrls = el("div", "ctrls");
    var gs = c6lab(slider("γ", 0, 5, 0.1, +attr(d, "gamma", 2), function (v) { return v.toFixed(1); }), "focusing parameter γ");
    var es = c6lab(slider("p", 0.9, 0.999, 0.001, 0.99, function (v) { return v.toFixed(3); }), "easy background anchors: p<sub>t</sub> =");
    ctrls.appendChild(gs.wrap); ctrls.appendChild(es.wrap);
    ctrls.appendChild(el("span", "hint", "α<sub>t</sub> = 1 throughout, to isolate γ"));
    var main = canvas(600, 380), side = el("div", "side"), bars = canvas(500, 190);
    var ro = readout([["factor (1 − p<sub>t</sub>)<sup>γ</sup> at p<sub>t</sub> = 0.9", "f9"], ["factor at p<sub>t</sub> = 0.5", "f5"], ["100,000 easy background anchors", "bg"], ["100 hard object anchors, p<sub>t</sub> = 0.5", "ob"]]);
    side.appendChild(ro.el); side.appendChild(bars.cv);
    var body = el("div", "demo-body"); body.appendChild(main.cv); body.appendChild(side);
    d.appendChild(ctrls); d.appendChild(body);
    var FL = function (p, g) { return -Math.pow(1 - p, g) * Math.log(p); };
    function draw() {
      var g = +gs.input.value, pe = +es.input.value, ctx = main.ctx; ctx.clearRect(0, 0, 600, 380);
      var P = new Plot(ctx, { x: 62, y: 16, w: 516, h: 306 }, [0, 1], [0, 4]);
      P.axes([0, 0.2, 0.4, 0.6, 0.8, 1], [0, 1, 2, 3, 4], "pₜ: probability of the true class", "loss");
      P.clip();
      var xs = []; for (var i = 1; i <= 400; i++) xs.push(i / 400);
      [0, 0.5, 1, 2, 5].forEach(function (gg) { P.line(xs, xs.map(function (p) { return FL(p, gg); }), "#C4C9D0", 1.6); });
      [0.5, 0.9].forEach(function (p) { ctx.save(); ctx.strokeStyle = MUTED; ctx.setLineDash([4, 4]); ctx.beginPath(); ctx.moveTo(P.X(p), P.Y(0)); ctx.lineTo(P.X(p), P.Y(4)); ctx.stroke(); ctx.restore(); });
      P.line(xs, xs.map(function (p) { return FL(p, 0); }), NAVY, 2.2, [6, 4]);
      P.line(xs, xs.map(function (p) { return FL(p, g); }), PINK, 3.5);
      [0.5, 0.9].forEach(function (p) { P.dot(p, FL(p, g), 6, PINK, "#fff"); P.dot(p, FL(p, 0), 5, NAVY, "#fff"); });
      ctx.restore();
      c4label(ctx, "γ = 0: cross-entropy", P.X(0.2) + 4, P.Y(FL(0.2, 0)) - 8, { align: "left", color: NAVY, font: "700 14px " });
      c4label(ctx, "γ = " + g.toFixed(1), P.X(0.1) - 2, P.Y(Math.min(3.9, FL(0.1, g))) - 8, { align: "left", color: PINK, font: "700 15px " });
      c4label(ctx, "grey: γ = 0.5, 1, 2, 5", P.X(1) - 4, P.Y(3.75), { align: "right", font: "500 13px " });
      var f9 = Math.pow(0.1, g), f5 = Math.pow(0.5, g);
      ro.s.f9.textContent = f9.toFixed(4) + (g > 0 ? "  (" + c6n(1 / f9) + "× smaller)" : "");
      ro.s.f5.textContent = f5.toFixed(3) + (g > 0 ? "  (" + (1 / f5).toFixed(1) + "× smaller)" : "");
      var bg0 = 1e5 * FL(pe, 0), ob0 = 100 * FL(0.5, 0), bg = 1e5 * FL(pe, g), ob = 100 * FL(0.5, g);
      ro.s.bg.textContent = "CE " + c6f(bg0, 1) + "  →  FL " + (bg < 10 ? bg.toFixed(2) : c6f(bg, 1));
      ro.s.ob.textContent = "CE " + c6f(ob0, 1) + "  →  FL " + c6f(ob, 1);
      var c = bars.ctx; c.clearRect(0, 0, 500, 190);
      c4label(c, "who owns the total loss?", 0, 18, { align: "left", font: "700 15px ", color: "#202124" });
      [["cross-entropy", bg0, ob0], ["focal, γ = " + g.toFixed(1), bg, ob]].forEach(function (r, k) {
        var y = 40 + k * 72, sb = r[1] / (r[1] + r[2]);
        c4label(c, r[0] + ":", 0, y + 12, { align: "left", font: "600 14px " });
        c4label(c, "background " + (100 * sb).toFixed(1) + "%", 130, y + 12, { align: "left", color: NAVY, font: "700 14px " });
        c4label(c, "objects " + (100 * (1 - sb)).toFixed(1) + "%", 480, y + 12, { align: "right", color: PINK, font: "700 14px " });
        c.fillStyle = NAVY; c.fillRect(0, y + 20, 480 * sb, 28);
        c.fillStyle = PINK; c.fillRect(480 * sb, y + 20, 480 * (1 - sb), 28);
      });
    }
    gs.input.addEventListener("input", draw); es.input.addEventListener("input", draw);
    draw();
    return draw;
  };

  /* =====================================================================
     ap: precision–recall from a ranked list, interpolation, AP (Eqs. 6.7–6.8)
     ===================================================================== */
  builders.ap = function (d) {
    var PRESETS = {
      dog: { name: "dog example (book)", G: 4, s: [0.9, 0.8, 0.7, 0.6, 0.5, 0.3, 0.2], img: [3, 3, 1, 1, 2, 1, 3], tp: [1, 0, 1, 0, 1, 0, 0] },
      turn: { name: "your turn: the 0.5 box scores 0.95", G: 4, s: [0.95, 0.9, 0.8, 0.7, 0.6, 0.3, 0.2], img: [2, 3, 3, 1, 1, 1, 3], tp: [1, 1, 0, 1, 0, 0, 0] },
      lc: { name: "learning check: TP, FP, TP, TP", G: 4, s: [0.9, 0.8, 0.7, 0.6], img: null, tp: [1, 0, 1, 1] },
      ex: { name: "exercise E4: ten detections", G: 5, s: [0.95, 0.9, 0.85, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2], img: null, tp: [1, 1, 0, 1, 0, 0, 1, 0, 0, 0] }
    };
    var ctrls = el("div", "ctrls");
    var pre = select("ranked list", Object.keys(PRESETS).map(function (k) { return [k, PRESETS[k].name]; }), attr(d, "preset", "dog"));
    var gS = slider("ground-truth boxes G", 1, 12, 1, 4);
    var b11 = button("show 11-point rule");
    [pre.wrap, gS.wrap, b11].forEach(function (w) { ctrls.appendChild(w); });
    ctrls.appendChild(el("span", "hint", "click a row to flip TP ↔ FP"));
    var CW = 520, CH = 360, main = canvas(CW, CH), side = el("div", "side");
    var tbl = el("table", "dt"); tbl.style.cssText = "font-size:15px;border-collapse:collapse";
    var ro = readout([["AP, all-point (Eq. 6.8)", "ap"], ["AP, 11-point (VOC 2007)", "ap11"]]);
    side.appendChild(tbl); side.appendChild(ro.el);
    var body = el("div", "demo-body"); body.appendChild(main.cv); body.appendChild(side);
    d.appendChild(ctrls); d.appendChild(body);
    var cur, show11 = false;
    function load() { var p = PRESETS[pre.input.value]; cur = { s: p.s.slice(), img: p.img, tp: p.tp.slice() }; gS.input.value = p.G; gS.refresh(); }
    function stats() {
      var G = +gS.input.value, tp = 0, P = [], R = [];
      cur.tp.forEach(function (t, k) { tp += t; P.push(tp / (k + 1)); R.push(tp / G); });   // Eq. (6.7)
      var steps = [], prev = 0;   // distinct recall levels, reached at each TP
      cur.tp.forEach(function (t, k) { if (t) { var pi = 0; for (var j = 0; j < P.length; j++) if (R[j] >= R[k] - 1e-12) pi = Math.max(pi, P[j]); steps.push({ r0: prev, r: R[k], p: pi }); prev = R[k]; } });
      var ap = 0; steps.forEach(function (s) { ap += (s.r - s.r0) * s.p; });
      var p11 = [], ap11 = 0;
      for (var i = 0; i <= 10; i++) { var t = i / 10, m = 0; for (var j2 = 0; j2 < P.length; j2++) if (R[j2] >= t - 1e-12) m = Math.max(m, P[j2]); p11.push(m); ap11 += m / 11; }
      return { G: G, P: P, R: R, steps: steps, ap: ap, p11: p11, ap11: ap11 };
    }
    var frac = function (a, b) { return a + "/" + b; };
    function draw() {
      var S = stats(), ntp = 0;
      // table: one row per detection, clickable
      var h = "<tr><th>rank</th><th>score</th>" + (cur.img ? "<th>image</th>" : "") + "<th>TP/FP</th><th>P<sub>k</sub></th><th>R<sub>k</sub></th></tr>";
      cur.tp.forEach(function (t, k) {
        ntp += t;
        h += "<tr data-k='" + k + "' style='cursor:pointer'><td>" + (k + 1) + "</td><td>" + cur.s[k].toFixed(2) + "</td>" + (cur.img ? "<td>" + cur.img[k] + "</td>" : "") +
          "<td style='font-weight:700;color:" + (t ? "#1E7B3C" : "#D93025") + "'>" + (t ? "TP" : "FP") + "</td><td>" + frac(ntp, k + 1) + "</td><td>" + frac(ntp, S.G) + "</td></tr>";
      });
      tbl.innerHTML = h;
      tbl.querySelectorAll("td").forEach(function (td) { td.style.padding = "3px 12px"; td.style.textAlign = "center"; });
      tbl.querySelectorAll("th").forEach(function (th) { th.style.padding = "3px 12px"; });
      ro.s.ap.textContent = S.steps.length ? S.steps.map(function (s) { return c6f(s.r - s.r0, 2) + "·" + c6f(s.p, 3); }).join(" + ") + " = " + S.ap.toFixed(3) : "0";
      ro.s.ap11.textContent = S.ap11.toFixed(3);
      var ctx = main.ctx; ctx.clearRect(0, 0, CW, CH);
      var P = new Plot(ctx, { x: 60, y: 14, w: 440, h: 290 }, [0, 1], [0, 1.05]);
      P.axes([0, 0.25, 0.5, 0.75, 1], [0, 0.25, 0.5, 0.75, 1], "recall", "precision");
      ctx.fillStyle = "rgba(224,0,108,.14)";   // the area AP measures
      S.steps.forEach(function (s) { ctx.fillRect(P.X(s.r0), P.Y(s.p), P.X(s.r) - P.X(s.r0), P.Y(0) - P.Y(s.p)); });
      if (S.steps.length) {   // interpolated curve: a staircase
        ctx.save(); ctx.strokeStyle = PINK; ctx.lineWidth = 3; ctx.beginPath(); ctx.moveTo(P.X(0), P.Y(S.steps[0].p));
        S.steps.forEach(function (s, i) { ctx.lineTo(P.X(s.r), P.Y(s.p)); if (i + 1 < S.steps.length) ctx.lineTo(P.X(s.r), P.Y(S.steps[i + 1].p)); });
        ctx.stroke(); ctx.restore();
      }
      P.line(S.R, S.P, NAVY, 1.4, [4, 3]);
      S.R.forEach(function (r, k) { P.dot(r, S.P[k], 5.5, cur.tp[k] ? NAVY : "#fff", NAVY); });
      if (show11) S.p11.forEach(function (p, i) { P.dot(i / 10, p, 4, PINK); });
      c4label(ctx, "AP = " + S.ap.toFixed(3), P.X(1) - 4, P.Y(1.0), { align: "right", color: PINK, font: "700 17px " });
      c4label(ctx, "● TP   ○ FP   pink: interpolated", P.X(1) - 4, P.Y(0.93), { align: "right", font: "500 13px " });
    }
    tbl.addEventListener("click", function (e) {
      var tr = e.target.closest("tr[data-k]"); if (!tr) return;
      var k = +tr.getAttribute("data-k"); cur.tp[k] = 1 - cur.tp[k];
      var n = cur.tp.reduce(function (a, b) { return a + b; }, 0);
      if (n > +gS.input.value) { gS.input.value = n; gS.refresh(); }   // can't find more boxes than exist
      draw();
    });
    gS.input.addEventListener("input", function () {
      var n = cur.tp.reduce(function (a, b) { return a + b; }, 0);
      if (+gS.input.value < n) { gS.input.value = n; gS.refresh(); }
      draw();
    });
    pre.input.addEventListener("change", function () { load(); draw(); });
    b11.addEventListener("click", function () { show11 = !show11; b11.classList.toggle("on", show11); draw(); });
    load(); draw();
    return draw;
  };

  /* =====================================================================
     dice: pixel counts → accuracy, IoU and Dice for a mask (Eq. 6.9)
     ===================================================================== */
  builders.dice = function (d) {
    var NC = 32, NR = 24, CS = 13;
    var OBJ = { big: { cx: 15.5, cy: 12, rx: 11, ry: 8.5 }, small: { cx: 21, cy: 8.5, rx: 2.4, ry: 2.4 } };
    var ctrls = el("div", "ctrls");
    var ob = select("true object", [["big", "a pet (big)"], ["small", "a lesion (small)"]], attr(d, "object", "big"));
    var dx = slider("shift x", -8, 8, 1, 2), dy = slider("shift y", -6, 6, 1, 1), gr = slider("grow / shrink", -3, 3, 1, 0, function (v) { return (v > 0 ? "+" : "") + v + " px"; });
    [dx, dy].forEach(function (s) { s.input.style.width = "110px"; });
    var bBg = button("predict all background");
    [ob.wrap, dx.wrap, dy.wrap, gr.wrap, bBg].forEach(function (w) { ctrls.appendChild(w); });
    var CW = 450, CH = 352, main = canvas(CW, CH), side = el("div", "side");
    var cm = el("table", "cm");
    var ro = readout([["pixel accuracy (TP + TN) / N", "acc"], ["IoU = TP / (TP + FP + FN)", "iou"], ["Dice = 2TP / (2TP + FP + FN)", "dice"], ["check: 2·IoU / (1 + IoU)", "chk"]]);
    side.appendChild(cm); side.appendChild(ro.el);
    side.appendChild(el("div", "legend-row", '<span><i class="key" style="background:#34A853"></i>TP</span><span><i class="key" style="background:' + PINK + '"></i>FP</span><span><i class="key" style="background:#E9A23B"></i>FN</span><span><i class="key" style="background:#fff;border:1px solid #ccc"></i>TN</span><span style="color:' + NAVY + '">navy outline: the true mask</span>'));
    var body = el("div", "demo-body"); body.appendChild(main.cv); body.appendChild(side);
    d.appendChild(ctrls); d.appendChild(body);
    var allBg = false;
    function inside(o, i, j, ex, sx, sy) { var rx = o.rx + ex, ry = o.ry + ex; if (rx <= 0 || ry <= 0) return false; var u = (j + 0.5 - o.cx - sx) / rx, v = (i + 0.5 - o.cy - sy) / ry; return u * u + v * v <= 1; }
    function draw() {
      var o = OBJ[ob.input.value], sx = +dx.input.value, sy = +dy.input.value, ex = +gr.input.value;
      var n = { tp: 0, fp: 0, fn: 0, tn: 0 }, ctx = main.ctx, x0 = 17, y0 = 14;
      ctx.clearRect(0, 0, CW, CH);
      for (var i = 0; i < NR; i++) for (var j = 0; j < NC; j++) {
        var t = inside(o, i, j, 0, 0, 0), p = !allBg && inside(o, i, j, ex, sx, sy), k = t ? (p ? "tp" : "fn") : (p ? "fp" : "tn");
        n[k]++;
        ctx.fillStyle = { tp: "#34A853", fn: "#E9A23B", fp: PINK, tn: "#FFFFFF" }[k];
        ctx.fillRect(x0 + j * CS, y0 + i * CS, CS, CS);
      }
      ctx.strokeStyle = "rgba(95,99,104,.15)"; ctx.lineWidth = 1;
      for (i = 0; i <= NR; i++) { ctx.beginPath(); ctx.moveTo(x0, y0 + i * CS); ctx.lineTo(x0 + NC * CS, y0 + i * CS); ctx.stroke(); }
      for (j = 0; j <= NC; j++) { ctx.beginPath(); ctx.moveTo(x0 + j * CS, y0); ctx.lineTo(x0 + j * CS, y0 + NR * CS); ctx.stroke(); }
      ctx.save(); ctx.strokeStyle = NAVY; ctx.lineWidth = 2.5; ctx.beginPath();   // outline of the true mask, cell edges
      for (i = 0; i < NR; i++) for (j = 0; j < NC; j++) {
        if (!inside(o, i, j, 0, 0, 0)) continue;
        var X = x0 + j * CS, Y = y0 + i * CS;
        if (!(i > 0 && inside(o, i - 1, j, 0, 0, 0))) { ctx.moveTo(X, Y); ctx.lineTo(X + CS, Y); }
        if (!(i < NR - 1 && inside(o, i + 1, j, 0, 0, 0))) { ctx.moveTo(X, Y + CS); ctx.lineTo(X + CS, Y + CS); }
        if (!(j > 0 && inside(o, i, j - 1, 0, 0, 0))) { ctx.moveTo(X, Y); ctx.lineTo(X, Y + CS); }
        if (!(j < NC - 1 && inside(o, i, j + 1, 0, 0, 0))) { ctx.moveTo(X + CS, Y); ctx.lineTo(X + CS, Y + CS); }
      }
      ctx.stroke(); ctx.restore();
      var N = NR * NC, acc = (n.tp + n.tn) / N, den = n.tp + n.fp + n.fn, iou = den ? n.tp / den : 0, dice = den ? 2 * n.tp / (2 * n.tp + n.fp + n.fn) : 0;
      c4label(ctx, NC + " × " + NR + " = " + N + " pixels; the object covers " + (100 * (n.tp + n.fn) / N).toFixed(0) + "%", x0, y0 + NR * CS + 20, { align: "left", font: "500 14px " });
      cm.innerHTML = "<tr><th></th><th>true: object</th><th>true: background</th></tr><tr><th>pred: object</th><td class='tp'>TP " + n.tp + "</td><td class='fp'>FP " + n.fp + "</td></tr><tr><th>pred: background</th><td class='fn'>FN " + n.fn + "</td><td class='tn'>TN " + n.tn + "</td></tr>";
      cm.querySelectorAll("td").forEach(function (td) { td.style.width = "120px"; });
      ro.s.acc.textContent = (100 * acc).toFixed(1) + "%"; ro.s.acc.className = acc > 0.9 ? "good" : "";
      ro.s.iou.textContent = iou.toFixed(3); ro.s.iou.className = iou < 0.5 ? "bad" : "good";
      ro.s.dice.textContent = dice.toFixed(3); ro.s.dice.className = dice < 0.5 ? "bad" : "good";
      ro.s.chk.textContent = (2 * iou / (1 + iou)).toFixed(3);
    }
    [dx, dy, gr].forEach(function (s) { s.input.addEventListener("input", draw); });
    ob.input.addEventListener("change", draw);
    bBg.addEventListener("click", function () { allBg = !allBg; bBg.classList.toggle("on", allBg); draw(); });
    draw();
    return draw;
  };

  /* =====================================================================
     Chapter 8 demos: attn-lookup, attn-matrix, sqrtdk, pe, beam
     ===================================================================== */
  var SUBD = function (k) { return String(k).replace(/\d/g, function (c) { return "₀₁₂₃₄₅₆₇₈₉"[+c]; }); };
  function c8f(v, dp) { // number with a real minus sign; −∞ for masked scores
    if (v === -Infinity) return "−∞"; if (!isFinite(v)) return "NaN";
    dp = dp == null ? 3 : dp; if (Math.abs(v) < 0.5 * Math.pow(10, -dp)) v = 0;
    return v.toFixed(dp).replace("-", "−");
  }
  function c8vec(a, dp) { return "(" + a.map(function (v) { return c8f(v, dp); }).join(", ") + ")"; }
  function c8softmax(s) { // −∞ entries get weight exactly 0; a row of −∞ gives NaN, as in PyTorch
    var m = -Infinity; s.forEach(function (v) { if (v > m) m = v; });
    if (m === -Infinity) return s.map(function () { return NaN; });
    var e = s.map(function (v) { return v === -Infinity ? 0 : Math.exp(v - m); }), S = e.reduce(function (a, b) { return a + b; }, 0);
    return e.map(function (v) { return v / S; });
  }
  function c8pink(t) { return c4mix("#FFFFFF", "#E0006C", 0.8 * Math.max(0, Math.min(1, t))); }
  function c8ink(t) { return t > 0.62 ? "#fff" : "#202124"; }

  /* attn-lookup: attention as a soft dictionary lookup in 2-D (Sec. 8.1) */
  builders["attn-lookup"] = function (d) {
    var BOOK = { q: [1, 0], h: [[2, 0], [0, 1], [1, 1]] };
    var S = { q: BOOK.q.slice(), h: BOOK.h.map(function (v) { return v.slice(); }) };
    var ctrls = el("div", "ctrls");
    var beta = slider("sharpness β (scores × β)", 0.25, 8, 0.25, +attr(d, "beta", 1), function (v) { return v.toFixed(2); });
    var bBook = button("Book example");
    ctrls.appendChild(beta.wrap); ctrls.appendChild(bBook);
    var main = canvas(460, 420), side = el("div", "side");
    var tbl = el("table", "cm");
    var ro = readout([["context c = Σⱼ αⱼ hⱼ", "c"], ["lookup", "kind"]]);
    side.appendChild(tbl); side.appendChild(ro.el);
    side.appendChild(el("div", "legend-row", '<span><i class="key" style="background:' + PINK + '"></i>query s</span><span><i class="key" style="background:' + NAVY + '"></i>keys = values hⱼ (thicker = more weight)</span><span><i class="key" style="background:#C9A227"></i>context c</span>'));
    side.appendChild(el("div", "hint", "Drag the query or any key. As β grows, the soft lookup becomes a hard one: all the weight goes to the best-matching key."));
    var body = el("div", "demo-body"); body.appendChild(main.cv); body.appendChild(side);
    d.appendChild(ctrls); d.appendChild(body);
    var P = new Plot(main.ctx, { x: 20, y: 10, w: 420, h: 400 }, [-1.5, 2.7], [-1.3, 2.7]);
    var cell = "width:auto;height:36px;padding:2px 12px;font-size:17px;white-space:nowrap";
    function draw() {
      var b = +beta.input.value, e = S.h.map(function (h) { return S.q[0] * h[0] + S.q[1] * h[1]; });
      var a = c8softmax(e.map(function (v) { return b * v; })), c = [0, 0], ex = e.map(function (v) { return Math.exp(b * v); });
      S.h.forEach(function (h, j) { c[0] += a[j] * h[0]; c[1] += a[j] * h[1]; });
      var ctx = main.ctx, k; ctx.clearRect(0, 0, 460, 420);
      ctx.save(); ctx.strokeStyle = LINE; ctx.lineWidth = 1;
      for (k = -1; k <= 2; k++) { ctx.beginPath(); ctx.moveTo(P.X(k), 10); ctx.lineTo(P.X(k), 410); ctx.moveTo(20, P.Y(k)); ctx.lineTo(440, P.Y(k)); ctx.stroke(); }
      ctx.strokeStyle = "#9AA0A6"; ctx.beginPath(); ctx.moveTo(P.X(0), 10); ctx.lineTo(P.X(0), 410); ctx.moveTo(20, P.Y(0)); ctx.lineTo(440, P.Y(0)); ctx.stroke(); ctx.restore();
      for (k = -1; k <= 2; k++) if (k) { c4label(ctx, c8f(k, 0), P.X(k), P.Y(0) + 18, { font: "500 13px " }); c4label(ctx, c8f(k, 0), P.X(0) - 8, P.Y(k) + 5, { font: "500 13px ", align: "right" }); }
      S.h.forEach(function (h, j) {
        c7arrow(ctx, P.X(0), P.Y(0), P.X(h[0]), P.Y(h[1]), "rgba(26,43,76," + (0.25 + 0.75 * a[j]).toFixed(2) + ")", 1.5 + 7 * a[j]);
        c4label(ctx, "h" + SUBD(j + 1) + "   α = " + a[j].toFixed(2), P.X(h[0]) + 10, P.Y(h[1]) - 10, { align: "left", color: NAVY, font: "700 15px " });
      });
      c7arrow(ctx, P.X(0), P.Y(0), P.X(S.q[0]), P.Y(S.q[1]), PINK, 3.5);
      c4label(ctx, "query s", P.X(S.q[0]) + 10, P.Y(S.q[1]) + 20, { align: "left", color: PINK, font: "700 15px " });
      ctx.save(); ctx.setLineDash([4, 4]); ctx.strokeStyle = "#C9A227"; ctx.lineWidth = 1.5;
      S.h.forEach(function (h) { ctx.beginPath(); ctx.moveTo(P.X(c[0]), P.Y(c[1])); ctx.lineTo(P.X(h[0]), P.Y(h[1])); ctx.stroke(); }); ctx.restore();
      ctx.save(); ctx.translate(P.X(c[0]), P.Y(c[1])); ctx.rotate(Math.PI / 4); ctx.fillStyle = "#C9A227"; ctx.fillRect(-7, -7, 14, 14); ctx.restore();
      c4label(ctx, "c", P.X(c[0]) - 12, P.Y(c[1]) - 10, { color: "#C9A227", font: "700 18px " });
      [S.q].concat(S.h).forEach(function (v, i) { P.dot(v[0], v[1], 6, "#fff", i ? NAVY : PINK); });
      var h = "<tr><th>key</th><th>h<sub>j</sub></th><th>score s·h<sub>j</sub></th><th>e<sup>β·score</sup></th><th>weight α<sub>j</sub></th></tr>";
      S.h.forEach(function (hv, j) {
        h += "<tr><th>h" + (j + 1) + "</th><td style='" + cell + "'>" + c8vec(hv, 1) + "</td><td style='" + cell + "'>" + c8f(e[j], 2) + "</td><td style='" + cell + ";color:var(--muted)'>" + (ex[j] >= 1e4 ? ex[j].toExponential(1) : c8f(ex[j], 3)) + "</td><td style='" + cell + ";background:" + c8pink(a[j]) + ";color:" + c8ink(a[j]) + "'>" + a[j].toFixed(3) + "</td></tr>";
      });
      h += "<tr><th></th><td></td><td></td><td style='" + cell + ";font-size:14px;color:var(--muted)'>sum " + c8f(ex.reduce(function (x, y) { return x + y; }, 0), 3) + "</td><td style='" + cell + ";font-size:15px'>Σ = 1</td></tr>";
      tbl.innerHTML = h;
      ro.s.c.textContent = c8vec(c, 3);
      var mx = Math.max.apply(null, a);
      ro.s.kind.textContent = mx > 0.99 ? "hard: one key takes it all" : mx > 0.6 ? "soft, one key dominates" : "soft: a blend of several values";
    }
    beta.input.addEventListener("input", draw);
    bBook.addEventListener("click", function () { S.q = BOOK.q.slice(); S.h = BOOK.h.map(function (v) { return v.slice(); }); beta.input.value = 1; beta.refresh(); draw(); });
    var drag = null;
    main.cv.addEventListener("pointerdown", function (ev) {
      var p = pointer(main.cv, ev), best = 22;
      [S.q].concat(S.h).forEach(function (v) { var r = Math.hypot(P.X(v[0]) - p.x, P.Y(v[1]) - p.y); if (r < best) { best = r; drag = v; } });
      if (drag) { main.cv.setPointerCapture(ev.pointerId); ev.preventDefault(); }
    });
    main.cv.addEventListener("pointermove", function (ev) {
      if (!drag) return; var q = P.inv(pointer(main.cv, ev).x, pointer(main.cv, ev).y);
      drag[0] = Math.max(-1.4, Math.min(2.6, Math.round(q[0] * 10) / 10)); drag[1] = Math.max(-1.2, Math.min(2.6, Math.round(q[1] * 10) / 10)); draw();
    });
    main.cv.addEventListener("pointerup", function () { drag = null; });
    draw();
    return draw;
  };

  /* attn-matrix: scaled dot-product attention with every intermediate matrix (Sec. 8.2) */
  builders["attn-matrix"] = function (d) {
    var PRE = {
      book: { tok: ["not", "very", "good"], Q: [[1, 0, 1, 0], [0, 2, 0, 0], [1, 1, 1, 1]], K: [[1, 0, 1, 0], [0, 1, 0, 1], [1, 1, 0, 0]], V: [[1, 0], [0, 1], [1, 1]] },
      ex: { tok: ["t1", "t2", "t3"], Q: [[1, 0], [0, 1], [1, 1]], K: [[1, 0], [1, 1], [0, 1]], V: [[2, 0], [0, 2], [1, 1]] }
    };
    var ctrls = el("div", "ctrls");
    var ps = select("example", [["book", "book: “not very good”, d_k = 4"], ["ex", "exercise E1, d_k = 2"]], attr(d, "preset", "book"));
    var sc = select("scale", [["1", "÷ √d_k"], ["0", "none"]], attr(d, "scale", "1"));
    var mk = select("mask", [["none", "none"], ["causal", "causal (decoder)"], ["pad", "padding: token 3 is &lt;pad&gt;"]], attr(d, "mask", "none"));
    ctrls.appendChild(ps.wrap); ctrls.appendChild(sc.wrap); ctrls.appendChild(mk.wrap);
    var top = el("div"); top.style.cssText = "display:flex;gap:30px;align-items:flex-start;flex-wrap:wrap";
    var bot = el("div"); bot.style.cssText = "display:flex;gap:30px;align-items:flex-start;flex-wrap:wrap";
    var info = el("div", "read"); info.style.cssText = "grid-template-columns:auto 1fr;font-size:17px";
    var hint = el("div", "hint", "Edit any entry of Q, K or V. Click a row of A to follow it. Every row of A sums to 1; a masked key gets exactly 0.");
    d.appendChild(ctrls); d.appendChild(top); d.appendChild(bot); d.appendChild(info); d.appendChild(hint);
    var M, inputs, row = 0;
    var thS = "font-size:15px;color:var(--muted);font-weight:600;padding:0 6px", cS = "width:auto;min-width:54px;height:34px;padding:0 6px;font-size:16px";
    function title(t) { var h = el("div", "", t); h.style.cssText = "font-weight:700;font-size:16px;margin-bottom:4px"; return h; }
    function load() {
      var p = PRE[ps.input.value]; M = { tok: p.tok, Q: p.Q.map(function (r) { return r.slice(); }), K: p.K.map(function (r) { return r.slice(); }), V: p.V.map(function (r) { return r.slice(); }) };
      top.innerHTML = ""; inputs = {};
      ["Q", "K", "V"].forEach(function (name) {
        var w = el("div"); w.appendChild(title("<span style='font-family:KaTeX_Main,serif;font-weight:700'>" + name + "</span> <span class='muted' style='font-weight:500'>" + M.tok.length + " × " + M[name][0].length + "</span>"));
        var t = el("table", "cm");
        M[name].forEach(function (r, i) {
          var tr = el("tr"); tr.appendChild(el("th", "", M.tok[i])).style.cssText = thS + ";text-align:right";
          r.forEach(function (v, j) {
            var td = el("td"); td.style.cssText = "width:auto;height:auto;padding:1px;background:" + (name === "V" ? "var(--pastel-yellow-soft)" : "var(--pastel-blue-soft)");
            var inp = el("input"); inp.type = "number"; inp.step = "0.5"; inp.value = v;
            inp.style.cssText = "width:50px;font:600 16px var(--mono);text-align:center;border:1px solid var(--line);border-radius:4px;padding:3px 0;background:#fff";
            inp.addEventListener("input", function () { var x = parseFloat(inp.value); M[name][i][j] = isFinite(x) ? x : 0; draw(); });
            td.appendChild(inp); tr.appendChild(td);
          });
          t.appendChild(tr);
        });
        w.appendChild(t); top.appendChild(w);
      });
    }
    function mat(titleHTML, X, fill, opt) {
      opt = opt || {};
      var w = el("div"); w.appendChild(title(titleHTML));
      var t = el("table", "cm");
      X.forEach(function (r, i) {
        var tr = el("tr"); tr.appendChild(el("th", "", mk.input.value === "pad" && i === M.tok.length - 1 ? "&lt;pad&gt;" : M.tok[i])).style.cssText = thS + ";text-align:right";
        r.forEach(function (v, j) {
          var td = el("td", "", opt.fmt ? opt.fmt(v) : c8f(v, 3)), f = fill(v, i, j);
          td.style.cssText = cS + ";background:" + (f[0] || "#fff") + ";color:" + (f[1] || "#202124") + (i === row ? ";outline:3px solid " + PINK + ";outline-offset:-3px" : "");
          if (opt.click) { td.style.cursor = "pointer"; td.addEventListener("click", function () { row = i; draw(); }); }
          tr.appendChild(td);
        });
        t.appendChild(tr);
      });
      w.appendChild(t); return w;
    }
    function draw() {
      var n = M.tok.length, dk = M.Q[0].length, dv = M.V[0].length, scale = sc.input.value === "1" ? Math.sqrt(dk) : 1, m = mk.input.value;
      var S = M.Q.map(function (q) { return M.K.map(function (k) { return q.reduce(function (s, x, t) { return s + x * k[t]; }, 0); }); });
      var allowed = function (i, j) { return m === "causal" ? j <= i : m === "pad" ? j !== n - 1 : true; };
      var St = S.map(function (r, i) { return r.map(function (v, j) { return allowed(i, j) ? v / scale : -Infinity; }); });
      var A = St.map(c8softmax);
      var Z = A.map(function (a) { var z = []; for (var c = 0; c < dv; c++) z.push(a.reduce(function (s, w, j) { return s + w * M.V[j][c]; }, 0)); return z; });
      bot.innerHTML = "";
      bot.appendChild(mat("S = QKᵀ <span class='muted' style='font-weight:500'>" + n + " × " + n + "</span>", S, function () { return ["var(--gray-fill)"]; }, { fmt: function (v) { return c8f(v, 2); } }));
      bot.appendChild(mat((scale > 1 ? "S / √" + dk : "S") + (m !== "none" ? " + M" : ""), St, function (v) { return v === -Infinity ? ["var(--chula-red-soft)", "var(--chula-red)"] : ["var(--gray-fill)"]; }, { fmt: function (v) { return c8f(v, 2); } }));
      bot.appendChild(mat("A = softmax by row", A, function (v) { return [c8pink(v), c8ink(v)]; }, { click: true }));
      bot.appendChild(mat("Z = AV <span class='muted' style='font-weight:500'>" + n + " × " + dv + "</span>", Z, function () { return ["var(--pastel-yellow)"]; }));
      var i = row, ex = St[i].map(function (v) { return v === -Infinity ? 0 : Math.exp(v); }), sum = ex.reduce(function (a, b) { return a + b; }, 0);
      var padRow = m === "pad" && i === n - 1;
      info.innerHTML = "<b>row " + (i + 1) + " (“" + M.tok[i] + "”)</b><span>scores " + c8vec(S[i], 2) + (scale > 1 ? " → ÷ " + c8f(scale, 0) + " → " + c8vec(St[i], 2) : (m !== "none" ? " → masked " + c8vec(St[i], 2) : "")) + "</span>" +
        "<b>e<sup>·</sup>, sum</b><span>" + c8vec(ex, 3) + ", sum " + c8f(sum, 3) + "</span>" +
        "<b>weights</b><span style='color:var(--chula-pink)'>" + c8vec(A[i], 3) + "</span>" +
        "<b>z<sub>" + (i + 1) + "</sub> = Σⱼ A<sub>" + (i + 1) + "j</sub> vⱼ</b><span>" + c8vec(Z[i], 3) + (padRow ? " <span class='muted' style='font-family:var(--font);font-weight:500'>(a pad's own row: computed, then ignored by the pooling)</span>" : "") + "</span>";
    }
    ps.input.addEventListener("change", function () { row = 0; load(); draw(); });
    sc.input.addEventListener("change", draw); mk.input.addEventListener("change", draw);
    load(); draw();
    return draw;
  };

  /* sqrtdk: why divide by sqrt(d_k): softmax saturation and its gradient (Sec. 8.2) */
  builders.sqrtdk = function (d) {
    var NK = 10, NS = 500, M = 10;
    // s_j = q·k_j with unit-variance entries. Given q, the s_j are independent N(0, |q|²): sample |q| exactly, then 10 normals.
    function sample(r, dk) { var q2 = 0; for (var i = 0; i < dk; i++) { var z = r.normal(); q2 += z * z; } var nq = Math.sqrt(q2), s = []; for (var j = 0; j < NK; j++) s.push(nq * r.normal()); return s; }
    function stats(p) { // largest weight, Frobenius norm of ∂p/∂s = diag(p) − ppᵀ
      var mx = 0, f = 0; for (var i = 0; i < NK; i++) { mx = Math.max(mx, p[i]); for (var j = 0; j < NK; j++) { var v = (i === j ? p[i] : 0) - p[i] * p[j]; f += v * v; } }
      return [mx, Math.sqrt(f)];
    }
    var curve = { raw: [], sc: [], sd: [] }, r0 = rng(8);
    for (var m = 0; m <= M; m++) {
      var dk = Math.pow(2, m), acc = [0, 0, 0, 0], v2 = 0;
      for (var t = 0; t < NS; t++) {
        var s = sample(r0, dk), a = stats(c8softmax(s)), b = stats(c8softmax(s.map(function (x) { return x / Math.sqrt(dk); })));
        acc[0] += a[0]; acc[1] += a[1]; acc[2] += b[0]; acc[3] += b[1]; s.forEach(function (x) { v2 += x * x; });
      }
      curve.raw.push([acc[0] / NS, acc[1] / NS]); curve.sc.push([acc[2] / NS, acc[3] / NS]); curve.sd.push(Math.sqrt(v2 / (NS * NK)));
    }
    var ctrls = el("div", "ctrls");
    var dkS = slider("d_k", 0, M, 1, +attr(d, "m", 6), function (v) { return String(Math.pow(2, v)); });
    var sc = select("scores", [["0", "q·k (no scale)"], ["1", "q·k / √d_k"]], attr(d, "scale", "0"));
    var bNew = button("New random q and keys");
    ctrls.appendChild(dkS.wrap); ctrls.appendChild(sc.wrap); ctrls.appendChild(bNew);
    var main = canvas(680, 340), side = el("div", "side");
    var ro = readout([["std of the scores", "sd"], ["largest weight, this draw", "one"], ["largest weight, mean", "mx"], ["‖∂p/∂s‖, mean", "g"]]);
    side.appendChild(ro.el);
    side.appendChild(el("div", "legend-row", '<span><i class="key" style="background:' + NAVY + '"></i>no scale</span><span><i class="key" style="background:' + PINK + '"></i>÷ √d_k</span>'));
    side.appendChild(el("div", "hint", "One query against 10 keys, entries of q and k drawn from N(0, 1). Means over " + NS + " draws per d_k."));
    var body = el("div", "demo-body"); body.appendChild(main.cv); body.appendChild(side);
    d.appendChild(ctrls); d.appendChild(body);
    var rr = rng(+attr(d, "seed", 3)), cur = null, curM = -1;
    var xf = function (v) { return v % 2 ? "" : String(Math.pow(2, v)); };
    var Pa = new Plot(main.ctx, { x: 60, y: 34, w: 280, h: 250 }, [0.4, NK + 0.6], [0, 1]);
    var Pb = new Plot(main.ctx, { x: 430, y: 34, w: 230, h: 95 }, [0, M], [0, 1], { xfmt: xf });
    var Pc = new Plot(main.ctx, { x: 430, y: 189, w: 230, h: 95 }, [0, M], [0, 0.4], { xfmt: xf });
    function draw() {
      var m = +dkS.input.value, dk = Math.pow(2, m), scaled = sc.input.value === "1";
      if (curM !== m || !cur) { cur = sample(rr, dk); curM = m; }
      var s = scaled ? cur.map(function (x) { return x / Math.sqrt(dk); }) : cur, p = c8softmax(s), st = stats(p);
      var ctx = main.ctx; ctx.clearRect(0, 0, 680, 340);
      Pa.axes([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], [0, 0.25, 0.5, 0.75, 1], "key j", "weight pⱼ");
      var imax = p.indexOf(Math.max.apply(null, p));
      p.forEach(function (v, j) {
        var x0 = Pa.X(j + 1) - 11; ctx.fillStyle = j === imax ? PINK : BLUE; ctx.fillRect(x0, Pa.Y(v), 22, Pa.Y(0) - Pa.Y(v));
        c4label(ctx, c8f(s[j], Math.abs(s[j]) >= 10 ? 0 : 1), Pa.X(j + 1), 26, { font: "500 10px ", color: MUTED });
      });
      c4label(ctx, "scores:", 56, 26, { font: "600 11px ", align: "right" });
      c4label(ctx, "(a) one draw: the softmax of 10 scores", 200, 330, { font: "600 14px ", color: "#202124" });
      Pb.axes([0, 2, 4, 6, 8, 10], [0, 0.5, 1], null, null);
      Pc.axes([0, 2, 4, 6, 8, 10], [0, 0.2, 0.4], null, null);
      [[Pb, 0], [Pc, 1]].forEach(function (pp) {
        var P = pp[0], k = pp[1], xs = curve.raw.map(function (_, i) { return i; });
        P.line(xs, curve.raw.map(function (c) { return c[k]; }), NAVY, 2.5, [6, 4]);
        P.line(xs, curve.sc.map(function (c) { return c[k]; }), PINK, 2.5);
        var y = (scaled ? curve.sc : curve.raw)[m][k];
        ctx.save(); ctx.strokeStyle = "#9AA0A6"; ctx.setLineDash([2, 3]); ctx.beginPath(); ctx.moveTo(P.X(m), P.box.y); ctx.lineTo(P.X(m), P.box.y + P.box.h); ctx.stroke(); ctx.restore();
        P.dot(m, y, 6, scaled ? PINK : NAVY, "#fff");
      });
      c4label(ctx, "(b) mean largest weight", 545, 24, { font: "600 14px ", color: "#202124" });
      c4label(ctx, "(c) mean gradient size ‖∂p/∂s‖", 545, 179, { font: "600 14px ", color: "#202124" });
      c4label(ctx, "d_k = 1, 4, 16, … 1024 (log scale)", 545, 330, { font: "600 13px " });
      ro.s.sd.textContent = c8f(scaled ? curve.sd[m] / Math.sqrt(dk) : curve.sd[m], 2) + (scaled ? "" : "  (√d_k = " + c8f(Math.sqrt(dk), 1) + ")");
      ro.s.one.textContent = c8f(st[0], 3);
      var c = (scaled ? curve.sc : curve.raw)[m];
      ro.s.mx.textContent = c8f(c[0], 2); ro.s.mx.className = c[0] > 0.8 ? "bad" : "";
      ro.s.g.textContent = c8f(c[1], 2) + (scaled ? "" : "  (scaled: " + c8f(curve.sc[m][1], 2) + ")"); ro.s.g.className = c[1] < 0.25 ? "bad" : "good";
    }
    dkS.input.addEventListener("input", draw); sc.input.addEventListener("change", draw);
    bNew.addEventListener("click", function () { cur = null; draw(); });
    draw();
    return draw;
  };

  /* pe: sinusoidal positional encoding, and dot products that depend only on the distance (Sec. 8.3) */
  builders.pe = function (d) {
    var NP = 64;
    var ctrls = el("div", "ctrls");
    var dd = select("width d", [["4", "4"], ["16", "16"], ["64", "64"], ["128", "128"]], attr(d, "d", "64"));
    var pS = slider("position p", 0, NP - 1, 1, +attr(d, "p", 20));
    var kS = slider("offset k", 0, 30, 1, +attr(d, "k", 3));
    ctrls.appendChild(dd.wrap); ctrls.appendChild(pS.wrap); ctrls.appendChild(kS.wrap);
    var main = canvas(700, 330), side = el("div", "side");
    var ro = readout([["PE_p, first 4", "pe"], ["PE_p · PE_{p+k}", "dk"], ["PE_0 · PE_k", "d0"], ["PE_p · PE_p = d/2", "nn"]]);
    side.appendChild(ro.el);
    side.appendChild(el("div", "hint", "Each column pair is one clock hand: fast on the left, slow on the right. The two dot products agree for every p: only the distance k matters."));
    var body = el("div", "demo-body"); body.appendChild(main.cv); body.appendChild(side);
    d.appendChild(ctrls); d.appendChild(body);
    function pe(p, D) { var v = []; for (var i = 0; i < D / 2; i++) { var w = Math.pow(10000, -2 * i / D); v.push(Math.sin(p * w), Math.cos(p * w)); } return v; }
    function dot(a, b) { return a.reduce(function (s, x, i) { return s + x * b[i]; }, 0); }
    function draw() {
      var D = +dd.input.value, p = +pS.input.value, k = +kS.input.value, ctx = main.ctx;
      ctx.clearRect(0, 0, 700, 330);
      var x0 = 50, y0 = 30, W = 260, H = 256, cw = W / D, ch = H / NP, i, j;
      for (i = 0; i < NP; i++) { var v = pe(i, D); for (j = 0; j < D; j++) { var t = v[j]; ctx.fillStyle = t >= 0 ? c4mix("#FFFFFF", "#E0006C", 0.85 * t) : c4mix("#FFFFFF", "#1A2B4C", -0.85 * t); ctx.fillRect(x0 + j * cw, y0 + i * ch, cw + 0.4, ch + 0.4); } }
      c4frame(ctx, x0 - 2, y0 + p * ch - 1, W + 4, ch + 2, PINK, 2.5);
      if (p + k < NP && k) c4frame(ctx, x0 - 2, y0 + (p + k) * ch - 1, W + 4, ch + 2, "#C9A227", 2.5, [5, 3]);
      c4label(ctx, "(a) PE: 64 positions × " + D + " columns", x0 + W / 2, 18, { font: "600 14px ", color: "#202124" });
      c4label(ctx, "column 0 → " + (D - 1), x0 + W / 2, y0 + H + 20, { font: "500 13px " });
      [0, 16, 32, 48, 63].forEach(function (q) { c4label(ctx, String(q), x0 - 6, y0 + (q + 0.8) * ch, { font: "500 12px ", align: "right" }); });
      ctx.save(); ctx.translate(16, y0 + H / 2); ctx.rotate(-Math.PI / 2); c4label(ctx, "position", 0, 0, { font: "600 13px " }); ctx.restore();
      c4label(ctx, "−1", x0 + 10, y0 + H + 42, { font: "600 12px ", color: NAVY }); c4label(ctx, "+1", x0 + W - 10, y0 + H + 42, { font: "600 12px ", color: PINK });
      var P = new Plot(ctx, { x: 400, y: 30, w: 280, h: 240 }, [0, NP - 1], [-D / 2 - 2, D / 2 + 2]);
      P.axes([0, 16, 32, 48, 63], [-D / 2, 0, D / 2], "position p′", "PE_p · PE_p′");
      var xs = [], ys = [], ys0 = [], P0 = pe(p, D), Z = pe(0, D);
      for (i = 0; i < NP; i++) { xs.push(i); ys.push(dot(P0, pe(i, D))); }
      P.line(xs, ys, PINK, 2.5);
      ctx.save(); ctx.strokeStyle = "#9AA0A6"; ctx.setLineDash([3, 3]); ctx.beginPath(); ctx.moveTo(P.X(p), 30); ctx.lineTo(P.X(p), 270); ctx.stroke(); ctx.restore();
      if (p + k < NP) P.dot(p + k, dot(P0, pe(p + k, D)), 6, "#C9A227", "#fff");
      P.dot(p, D / 2, 6, PINK, "#fff");
      c4label(ctx, "(b) dot product of position p with every p′", 540, 18, { font: "600 14px ", color: "#202124" });
      var a = dot(P0, pe(p + k, D)), b = dot(Z, pe(k, D));
      ro.s.pe.textContent = c8vec(P0.slice(0, 4), 3);
      ro.s.dk.textContent = c8f(a, 3); ro.s.d0.textContent = c8f(b, 3); ro.s.d0.className = Math.abs(a - b) < 1e-9 ? "good" : "";
      ro.s.nn.textContent = c8f(dot(P0, P0), 3);
    }
    [pS, kS].forEach(function (s) { s.input.addEventListener("input", draw); }); dd.input.addEventListener("change", draw);
    draw();
    return draw;
  };

  /* beam: greedy vs beam search with a length penalty on a toy decoder (Sec. 8.4; exercise E6) */
  builders.beam = function (d) {
    var EOS = "<eos>";
    var TREE = { tok: "<bos>", ch: [
      { tok: "A", p: 0.6, ch: [{ tok: EOS, p: 0.4 }, { tok: "x", p: 0.3, ch: [{ tok: EOS, p: 1 }] }, { tok: "y", p: 0.3, ch: [{ tok: EOS, p: 1 }] }] },
      { tok: "B", p: 0.4, ch: [{ tok: "x", p: 0.9, ch: [{ tok: EOS, p: 1 }] }, { tok: EOS, p: 0.1 }] }] };
    var nodes = [], leaf = 0;
    (function lay(n, depth, parent) { // depth-first layout: leaves get rows, parents sit at their children's mean
      n.depth = depth; n.parent = parent; n.id = nodes.length; nodes.push(n);
      n.P = parent ? parent.P * n.p : 1; n.toks = parent ? parent.toks.concat([n.tok]) : [];
      if (n.ch) { n.ch.forEach(function (c) { lay(c, depth + 1, n); }); n.row = n.ch.reduce(function (s, c) { return s + c.row; }, 0) / n.ch.length; }
      else n.row = leaf++;
    })(TREE, 0, null);
    var ctrls = el("div", "ctrls");
    var kS = slider("beam width k (1 = greedy)", 1, 3, 1, +attr(d, "k", 2));
    var aS = slider("length penalty α", 0, 1.5, 0.1, +attr(d, "alpha", 0.6), function (v) { return v.toFixed(1); });
    var bStep = button("Next step"), bRun = button("Run to the end"), bReset = button("Reset");
    ctrls.appendChild(kS.wrap); ctrls.appendChild(aS.wrap); ctrls.appendChild(bStep); ctrls.appendChild(bRun); ctrls.appendChild(bReset);
    var main = canvas(640, 330), side = el("div", "side");
    var tbl = el("table", "cm"), msg = el("div", "hint");
    side.appendChild(el("b", "", "Finished outputs")); side.appendChild(tbl); side.appendChild(msg);
    side.appendChild(el("div", "legend-row", '<span><i class="key" style="background:#FFE8A3;outline:2px solid ' + PINK + '"></i>in the beam</span><span><i class="key" style="background:#C6F6D5"></i>finished</span><span><i class="key" style="background:#E8EAED"></i>pruned</span>'));
    var body = el("div", "demo-body"); body.appendChild(main.cv); body.appendChild(side);
    d.appendChild(ctrls); d.appendChild(body);
    var st, beam, fin, done, step;
    function reset() { st = {}; beam = [TREE]; fin = []; done = false; step = 0; st[TREE.id] = "past"; draw(); }
    function name(n) { var t = n.toks.filter(function (x) { return x !== EOS; }); return t.length ? t.join(" ") : "(empty)"; }
    function advance() {
      if (done) return;
      var k = +kS.input.value, cands = [];
      beam.forEach(function (h) { st[h.id] = "past"; (h.ch || []).forEach(function (c) { cands.push(c); }); });
      cands.sort(function (a, b) { return b.P - a.P || a.id - b.id; });   // stable: ties go to the hypothesis met first
      var nb = [];
      cands.forEach(function (c, r) {
        if (nb.length >= k || (k === 1 && r > 0)) { st[c.id] = "pruned"; return; }
        if (c.tok === EOS || !c.ch) { st[c.id] = "fin"; fin.push(c); } // greedy (k = 1) stops here: only rank 0 is considered
        else { st[c.id] = "beam"; nb.push(c); }
      });
      beam = nb.filter(Boolean); step++;
      if (!beam.length) done = true;
      draw();
    }
    function lp(n, a) { return Math.pow((5 + n.toks.length) / 6, a); }
    function draw() {
      var ctx = main.ctx, a = +aS.input.value; ctx.clearRect(0, 0, 640, 330);
      var X = function (n) { return 50 + n.depth * 175; }, Y = function (n) { return 40 + n.row * 62; };
      var best = null; fin.forEach(function (f) { f.score = Math.log(f.P) / lp(f, a); if (!best || f.score > best.score) best = f; });
      nodes.forEach(function (n) { if (!n.parent) return; var s = st[n.id], on = s && s !== "pruned";
        ctx.save(); ctx.strokeStyle = on ? NAVY : "#C4C7CC"; ctx.lineWidth = on ? 2.5 : 1.3; if (!s) ctx.setLineDash([4, 4]);
        ctx.beginPath(); ctx.moveTo(X(n.parent) + (n.parent.parent ? 50 : 35), Y(n.parent)); ctx.lineTo(X(n) - 50, Y(n)); ctx.stroke(); ctx.restore();
        c4label(ctx, c8f(n.p, n.p < 0.1 ? 2 : 1), (X(n.parent) + X(n)) / 2 - 2, (Y(n.parent) + Y(n)) / 2 - 6, { font: "600 13px ", color: on ? NAVY : "#9AA0A6" });
      });
      nodes.forEach(function (n) {
        var s = st[n.id], x = X(n), y = Y(n), w = n.parent ? 100 : 70;
        var fill = { beam: "#FFE8A3", fin: "#C6F6D5", pruned: "#E8EAED", past: "#FFF8DB" }[s] || "#fff";
        ctx.save(); ctx.fillStyle = n.parent ? fill : "#AECBFA"; ctx.strokeStyle = s === "beam" ? PINK : n === best && done ? PINK : s ? "#9AA0A6" : "#D0D3D7";
        ctx.lineWidth = s === "beam" || (n === best && done) ? 3 : 1.2; if (!s) ctx.setLineDash([4, 3]);
        ctx.beginPath(); if (ctx.roundRect) ctx.roundRect(x - w / 2, y - 16, w, 32, 7); else ctx.rect(x - w / 2, y - 16, w, 32); ctx.fill(); ctx.stroke(); ctx.restore();
        var txt = n.parent ? n.tok + "  " + c8f(n.P, 2) : n.tok;
        c4label(ctx, txt, x, y + 5, { font: "700 14px ", color: s === "pruned" || !s ? "#9AA0A6" : "#202124" });
        if (n === best && done) c4label(ctx, "★ best", x, y - 22, { font: "700 14px ", color: PINK });
      });
      ["step 1", "step 2", "step 3"].forEach(function (t, i) { c4label(ctx, t, 50 + (i + 1) * 175, 322, { font: "600 13px ", color: i < step ? NAVY : "#9AA0A6" }); });
      var h = "<tr><th>output</th><th>p</th><th>log p</th><th>|y|</th><th>lp</th><th>score</th></tr>", cs = "width:auto;height:30px;padding:0 8px;font-size:15px";
      fin.slice().sort(function (p, q) { return q.score - p.score; }).forEach(function (f) {
        var hi = done && f === best ? ";background:var(--chula-pink-soft);color:var(--chula-pink)" : "";
        h += "<tr><td style='" + cs + hi + "'>" + name(f) + "</td><td style='" + cs + hi + "'>" + c8f(f.P, 2) + "</td><td style='" + cs + hi + "'>" + c8f(Math.log(f.P), 3) + "</td><td style='" + cs + hi + "'>" + f.toks.length + "</td><td style='" + cs + hi + "'>" + c8f(lp(f, a), 3) + "</td><td style='" + cs + hi + "'>" + c8f(f.score, 3) + "</td></tr>";
      });
      tbl.innerHTML = fin.length ? h : "<tr><td style='" + "width:auto;height:30px;padding:0 8px;font-size:15px;font-family:var(--font);font-weight:500;color:var(--muted)" + "'>none yet</td></tr>";
      msg.innerHTML = done ? "Done. " + (+kS.input.value === 1 ? "Greedy" : "Beam search") + " returns <b>“" + name(best) + "”</b>. |y| counts &lt;eos&gt;; score = log p / lp, lp = ((5 + |y|)/6)<sup>α</sup>." : "Click “Next step”. Finished outputs (ending in &lt;eos&gt;) leave the beam; the beam keeps the k most probable unfinished ones.";
      bStep.disabled = bRun.disabled = done;
    }
    bStep.addEventListener("click", advance);
    bRun.addEventListener("click", function () { var g = 0; while (!done && g++ < 10) advance(); });
    bReset.addEventListener("click", reset); kS.input.addEventListener("input", reset); aS.input.addEventListener("input", draw);
    reset();
    if (attr(d, "run", "0") === "1") bRun.click();
    return draw;
  };

  /* =====================================================================
     Chapter 9 demos: graphs, message passing, GCN, WL, over-smoothing, TransE
     All use the book's running graph: 1 method A, 2 method B, 3 survey, 4 tutorial,
     edges {1,2}, {1,3}, {2,3}, {3,4}.
     ===================================================================== */
  var G9 = { names: ["method A", "method B", "survey", "tutorial"], edges: [[0, 1], [0, 2], [1, 2], [2, 3]] };
  var BLUE9 = "#AECBFA", BLUE9D = "#3B5BA9";
  function c9adj(n, edges) { var A = []; for (var i = 0; i < n; i++) { A.push(new Array(n).fill(0)); } edges.forEach(function (e) { A[e[0]][e[1]] = 1; A[e[1]][e[0]] = 1; }); return A; }
  function c9mul(A, B) { var n = A.length, m = B[0].length, C = []; for (var i = 0; i < n; i++) { C.push(new Array(m).fill(0)); for (var k = 0; k < B.length; k++) if (A[i][k]) for (var j = 0; j < m; j++) C[i][j] += A[i][k] * B[k][j]; } return C; }
  function c9mv(A, x) { return A.map(function (r) { var s = 0; for (var j = 0; j < x.length; j++) s += r[j] * x[j]; return s; }); }
  function c9node(ctx, x, y, r, fill, stroke, label, lw) {
    ctx.save(); ctx.beginPath(); ctx.arc(x, y, r, 0, 2 * Math.PI); ctx.fillStyle = fill; ctx.fill();
    if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = lw || 2.5; ctx.stroke(); }
    ctx.restore(); if (label != null) c4label(ctx, label, x, y + 7, { color: NAVY, font: "700 20px " });
  }
  function c9line(ctx, a, b, color, w, dash) { ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = w; if (dash) ctx.setLineDash(dash); ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke(); ctx.restore(); }
  var f3_9 = function (v) { return (Math.abs(v) < 5e-4 ? 0 : v).toFixed(3); };

  /* graph-mats: powers of A count walks; f^T L f sums squared differences across edges (Sec. 9.1) */
  builders["graph-mats"] = function (d) {
    var A = c9adj(4, G9.edges), POS = [[110, 70], [110, 250], [250, 160], [390, 160]];
    var ctrls = el("div", "ctrls");
    var kS = slider("walk length k", 1, 4, 1, +attr(d, "k", 2));
    ctrls.appendChild(kS.wrap);
    var f0 = attr(d, "f", "1,0.5,1.5,1").split(",").map(Number), fS = [];
    var ctrlsF = el("div", "ctrls");
    for (var i = 0; i < 4; i++) { fS.push(slider("f" + "₁₂₃₄"[i], -1, 2, 0.25, f0[i], function (v) { return v.toFixed(2); })); ctrlsF.appendChild(fS[i].wrap); fS[i].input.style.width = "120px"; }
    [["book f", "1,0.5,1.5,1"], ["constant", "1,1,1,1"], ["neighbours disagree", "2,0,1,-1"]].forEach(function (p) {
      var b = button(p[0]); ctrls.appendChild(b);
      b.addEventListener("click", function () { p[1].split(",").forEach(function (v, i) { fS[i].input.value = v; fS[i].refresh(); }); draw(); });
    });
    var main = canvas(480, 330), side = el("div", "side");
    var tbl = el("table", "cm"), walks = el("div", "small"), ro = readout([["fᵀLf", "q"]]); tbl.style.justifySelf = "start";
    side.appendChild(tbl); side.appendChild(walks); side.appendChild(ro.el);
    side.appendChild(el("div", "hint", "Click a cell of Aᵏ to list its walks. Move the sliders: fᵀLf is 0 only when f is the same on every node, and grows when neighbours disagree."));
    var body = el("div", "demo-body"); body.appendChild(main.cv); body.appendChild(side);
    d.appendChild(ctrls); d.appendChild(ctrlsF); d.appendChild(body);
    var sel = [0, 3];
    function allWalks(i, j, k) {
      var out = [];
      (function go(path) { if (path.length === k + 1) { if (path[k] === j) out.push(path.slice()); return; }
        var u = path[path.length - 1]; for (var v = 0; v < 4; v++) if (A[u][v]) { path.push(v); go(path); path.pop(); } })([i]);
      return out;
    }
    function draw() {
      var k = +kS.input.value, f = fS.map(function (s) { return +s.input.value; });
      var Ak = A; for (var t = 1; t < k; t++) Ak = c9mul(Ak, A);
      var h = "<tr><th>A" + SUP(k) + "</th>" + [1, 2, 3, 4].map(function (j) { return "<th>" + j + "</th>"; }).join("") + "</tr>";
      for (var i = 0; i < 4; i++) {
        h += "<tr><th>" + (i + 1) + "</th>";
        for (var j = 0; j < 4; j++) {
          var on = sel[0] === i && sel[1] === j, diag = i === j;
          h += "<td data-i='" + i + "' data-j='" + j + "' style='cursor:pointer;width:52px;height:38px;" + (on ? "background:var(--chula-pink);color:#fff" : diag ? "background:var(--pastel-yellow-soft)" : Ak[i][j] ? "background:var(--pastel-blue-soft)" : "color:#B0B4BA") + "'>" + Ak[i][j] + "</td>";
        }
        h += "</tr>";
      }
      tbl.innerHTML = h;
      var W = allWalks(sel[0], sel[1], k);
      walks.innerHTML = "<b>Walks of length " + k + " from " + (sel[0] + 1) + " to " + (sel[1] + 1) + ": " + W.length + "</b><br>" +
        (W.length ? W.slice(0, 8).map(function (p) { return p.map(function (v) { return v + 1; }).join("→"); }).join(", &nbsp;") + (W.length > 8 ? ", …" : "") : "<span class='muted'>none</span>");
      var ctx = main.ctx; ctx.clearRect(0, 0, 480, 330);
      var terms = [], q = 0;
      G9.edges.forEach(function (e) {
        var dq = Math.pow(f[e[0]] - f[e[1]], 2); q += dq; terms.push(dq);
        c9line(ctx, POS[e[0]], POS[e[1]], dq > 0 ? PINK : "#9AA0A6", 2 + 3 * Math.min(dq, 3));
        var mx = (POS[e[0]][0] + POS[e[1]][0]) / 2, my = (POS[e[0]][1] + POS[e[1]][1]) / 2;
        ctx.save(); ctx.fillStyle = "rgba(255,255,255,.9)"; ctx.fillRect(mx - 24, my - 13, 48, 22); ctx.restore();
        c4label(ctx, dq.toFixed(2), mx, my + 4, { color: dq > 0 ? PINK : MUTED, font: "700 14px " });
      });
      var lo = -1, hi = 2;
      POS.forEach(function (p, i) {
        var t = (f[i] - lo) / (hi - lo), fill = "rgb(" + Math.round(238 - 150 * t) + "," + Math.round(244 - 110 * t) + "," + Math.round(254 - 60 * t) + ")";
        var on = i === sel[0] || i === sel[1];
        c9node(ctx, p[0], p[1], 26, fill, on ? PINK : BLUE9D, String(i + 1), on ? 4 : 2);
        c4label(ctx, G9.names[i], p[0], p[1] + (i === 0 ? -36 : 46), { font: "500 14px " });
        c4label(ctx, "f = " + f[i].toFixed(2), p[0] + (i === 3 ? 0 : i === 2 ? 0 : -62), p[1] + (i >= 2 ? -36 : 6), { color: NAVY, font: "700 14px " });
      });
      ro.s.q.innerHTML = terms.map(function (t) { return t.toFixed(2); }).join(" + ") + " = <span style='color:var(--chula-pink)'>" + q.toFixed(2) + "</span>";
    }
    tbl.addEventListener("click", function (e) { var td = e.target.closest("td"); if (!td) return; sel = [+td.getAttribute("data-i"), +td.getAttribute("data-j")]; draw(); });
    kS.input.addEventListener("input", draw); fS.forEach(function (s) { s.input.addEventListener("input", draw); });
    draw();
    return draw;
  };

  /* gcn-layer: one message-passing layer on node i, with a choice of Â, and renumbering (Sec. 9.2, 9.3) */
  builders["gcn-layer"] = function (d) {
    var A = c9adj(4, G9.edges), X = [[1, 0], [0, 1], [1, 1], [0, 2]];
    var POS = [[95, 75], [95, 255], [245, 165], [395, 165]];
    var NUM2 = [2, 3, 1, 4];   // numbering 2 (Fig. 9.3): survey becomes node 1
    var ctrls = el("div", "ctrls");
    var mode = select("Â", [["none", "A, no self-loops"], ["sum", "Ã = A + I, plain sum"], ["mean", "D̃⁻¹Ã, mean"], ["gcn", "D̃^-½ Ã D̃^-½, GCN"], ["gat", "GAT, one head"]], attr(d, "mode", "gcn"));
    var bNum = button("Renumber the nodes");
    ctrls.appendChild(mode.wrap); ctrls.appendChild(bNum);
    var ctrlsW = el("div", "ctrls");
    var w1 = slider("W₁", -1, 2, 0.1, 1, function (v) { return v.toFixed(1); }), w2 = slider("W₂", -1, 2, 0.1, 0.5, function (v) { return v.toFixed(1); });
    var a1 = slider("a₁", -1, 2, 0.1, 1, function (v) { return v.toFixed(1); }), a2 = slider("a₂", -1, 2, 0.1, 1, function (v) { return v.toFixed(1); });
    [w1, w2, a1, a2].forEach(function (s) { s.input.style.width = "120px"; ctrlsW.appendChild(s.wrap); });
    var main = canvas(490, 330), side = el("div", "side");
    var tbl = el("table", "cm"), brk = el("div"), hint = el("div", "hint"); tbl.style.justifySelf = "start";
    brk.style.cssText = "font-size:17px;line-height:1.5";
    side.appendChild(tbl); side.appendChild(brk); side.appendChild(hint);
    var body = el("div", "demo-body"); body.appendChild(main.cv); body.appendChild(side);
    d.appendChild(ctrls); d.appendChild(ctrlsW); d.appendChild(body);
    var sel = 2, renum = attr(d, "renumber", "0") === "1";
    var numOf = function (v) { return renum ? NUM2[v] : v + 1; };
    function weights(z) {   // M[i][j]: weight of j's message in i's update
      var m = mode.input.value, M = [], dt = A.map(function (r) { return r.reduce(function (a, b) { return a + b; }, 0) + 1; });
      for (var i = 0; i < 4; i++) {
        M.push([]);
        for (var j = 0; j < 4; j++) {
          var adj = A[i][j] || i === j, w = 0;
          if (m === "none") w = A[i][j];
          else if (m === "sum") w = adj ? 1 : 0;
          else if (m === "mean") w = adj ? 1 / dt[i] : 0;
          else if (m === "gcn") w = adj ? 1 / Math.sqrt(dt[i] * dt[j]) : 0;
          M[i].push(w);
        }
        if (m === "gat") {
          var e = [], s = 0;
          for (j = 0; j < 4; j++) { if (A[i][j] || i === j) { var x = +a1.input.value * z[i] + +a2.input.value * z[j]; x = x > 0 ? x : 0.2 * x; e.push(Math.exp(x)); s += Math.exp(x); } else e.push(0); }
          M[i] = e.map(function (v) { return v / s; });
        }
      }
      return M;
    }
    function draw() {
      var m = mode.input.value, W = [+w1.input.value, +w2.input.value];
      a1.wrap.style.display = a2.wrap.style.display = m === "gat" ? "" : "none";
      var z = X.map(function (r) { return r[0] * W[0] + r[1] * W[1]; }), M = weights(z);
      var pre = c9mv(M, z), out = pre.map(function (v) { return Math.max(0, v); });
      var ctx = main.ctx; ctx.clearRect(0, 0, 490, 330);
      G9.edges.forEach(function (e) { c9line(ctx, POS[e[0]], POS[e[1]], LINE, 2); });
      for (var j = 0; j < 4; j++) {
        var w = M[sel][j]; if (!w) continue;
        if (j === sel) {   // self-loop
          ctx.save(); ctx.strokeStyle = PINK; ctx.lineWidth = 1 + 7 * w; ctx.beginPath(); ctx.arc(POS[j][0], POS[j][1] - 42, 18, 0.15 * Math.PI, 0.85 * Math.PI, true); ctx.stroke(); ctx.restore();
          c4label(ctx, f3_9(w), POS[j][0], POS[j][1] - 66, { color: PINK, font: "700 15px " });
        } else {
          var p = POS[j], q = POS[sel], dx = q[0] - p[0], dy = q[1] - p[1], L = Math.hypot(dx, dy);
          c7arrow(ctx, p[0] + dx / L * 30, p[1] + dy / L * 30, q[0] - dx / L * 31, q[1] - dy / L * 31, PINK, 1 + 7 * w);
          var mx = (p[0] + q[0]) / 2 - dy / L * 18, my = (p[1] + q[1]) / 2 + dx / L * 18;
          c4label(ctx, f3_9(w), mx, my + 5, { color: PINK, font: "700 15px " });
        }
      }
      for (var i = 0; i < 4; i++) {
        c9node(ctx, POS[i][0], POS[i][1], 27, i === sel ? "#fff" : BLUE9, i === sel ? PINK : null, String(numOf(i)), 4);
        c4label(ctx, G9.names[i], POS[i][0], POS[i][1] + 48, { font: "500 14px " });
        c4label(ctx, "z = " + z[i].toFixed(2), POS[i][0], POS[i][1] + 66, { font: "600 13px ", color: NAVY });
      }
      c4label(ctx, "click a node to update it", 470, 318, { align: "right", font: "500 13px " });
      var order = [0, 1, 2, 3].sort(function (u, v) { return numOf(u) - numOf(v); });
      var h = "<tr><th>#</th><th>paper</th><th>x</th><th>z = xW</th><th>output</th></tr>";
      order.forEach(function (v) {
        var on = v === sel, st = on ? "background:var(--chula-pink-soft)" : "";
        h += "<tr data-v='" + v + "' style='cursor:pointer'><th>" + numOf(v) + "</th><td style='width:96px;font-family:var(--font);font-weight:600;font-size:15px;" + st + "'>" + G9.names[v] + "</td><td style='width:70px;font-size:15px;" + st + "'>(" + X[v].join(", ") + ")</td><td style='width:70px;font-size:16px;" + st + "'>" + z[v].toFixed(2) + "</td><td style='width:80px;font-size:16px;" + (on ? "background:var(--chula-pink);color:#fff" : "background:var(--pastel-yellow-soft)") + "'>" + f3_9(out[v]) + "</td></tr>";
      });
      tbl.innerHTML = h;
      var parts = [], sw = 0;
      order.forEach(function (j) { if (M[sel][j]) { parts.push(f3_9(M[sel][j]) + "·" + z[j].toFixed(2)); sw += M[sel][j]; } });
      brk.innerHTML = "<b>Node " + numOf(sel) + " (" + G9.names[sel] + "):</b> " + parts.join(" + ") + " = <b class='pink'>" + f3_9(pre[sel]) + "</b>" +
        (pre[sel] < 0 ? " → ReLU → <b class='pink'>0</b>" : "") + "<br><span class='muted'>weights sum to " + f3_9(sw) + "</span>";
      hint.innerHTML = { none: "No self-loops: a node ignores its own vector. Node 4's output is just node 3's z.",
        sum: "A plain sum: node 3, the hub, gets the largest value. Hubs dominate, and stacking layers multiplies it.",
        mean: "A mean: rows sum to 1. But node 4 gives node 3 the weight 1/4, while node 3 gives node 4 the weight 1/2: one edge, two weights.",
        gcn: "Each edge carries 1/√(d̃ᵢd̃ⱼ), the same in both directions. Renumber: every paper keeps its output, in its new row.",
        gat: "Weights from content: eᵢⱼ = LeakyReLU(a₁zᵢ + a₂zⱼ), softmax over the neighbours and the node itself. They sum to 1." }[m];
    }
    main.cv.addEventListener("pointerdown", function (ev) { var p = pointer(main.cv, ev); POS.forEach(function (q, i) { if (Math.hypot(q[0] - p.x, q[1] - p.y) < 32) sel = i; }); draw(); });
    tbl.addEventListener("click", function (e) { var tr = e.target.closest("tr[data-v]"); if (tr) { sel = +tr.getAttribute("data-v"); draw(); } });
    bNum.addEventListener("click", function () { renum = !renum; bNum.classList.toggle("on", renum); draw(); });
    if (renum) bNum.classList.add("on");
    mode.input.addEventListener("change", draw); [w1, w2, a1, a2].forEach(function (s) { s.input.addEventListener("input", draw); });
    draw();
    return draw;
  };

  /* wl: 1-WL colour refinement on two graphs; sum vs mean aggregation (Sec. 9.3, Going Further) */
  builders.wl = function (d) {
    function ring(n, r, cx, cy, a0) { var p = []; for (var i = 0; i < n; i++) { var a = (a0 || -Math.PI / 2) + 2 * Math.PI * i / n; p.push([cx + r * Math.cos(a), cy + r * Math.sin(a)]); } return p; }
    var PAIRS = {
      cyc: { a: { name: "a 6-cycle", pos: ring(6, 78, 140, 150), e: [[0, 1], [1, 2], [2, 3], [3, 4], [4, 5], [5, 0]] },
             b: { name: "two triangles", pos: ring(3, 55, 380, 150, -Math.PI / 2).concat(ring(3, 55, 500, 150, Math.PI / 2)), e: [[0, 1], [1, 2], [2, 0], [3, 4], [4, 5], [5, 3]] } },
      ps: { a: { name: "a path, 4 nodes", pos: [[50, 150], [120, 150], [190, 150], [260, 150]], e: [[0, 1], [1, 2], [2, 3]] },
            b: { name: "a star, 4 nodes", pos: [[440, 150], [440, 65], [365, 200], [515, 200]], e: [[0, 1], [0, 2], [0, 3]] } },
      run: { a: { name: "our graph", pos: [[70, 85], [70, 215], [170, 150], [270, 150]], e: G9.edges },
             b: { name: "a path, 4 nodes", pos: [[360, 150], [430, 150], [500, 150], [570, 150]], e: [[0, 1], [1, 2], [2, 3]] } } };
    var PAL = ["#AECBFA", "#FFE8A3", "#C6F6D5", "#F5B5CF", "#D7C8F3", "#FFD3B0", "#B9E6E0", "#E8EAED", "#F28B82", "#9FC5E8"];
    var ctrls = el("div", "ctrls");
    var ps = select("graphs", [["cyc", "6-cycle vs two triangles"], ["ps", "path vs star (Exercise E5)"], ["run", "our graph vs a path"]], attr(d, "pair", "cyc"));
    var bStep = button("Refine once"), bReset = button("Reset");
    ctrls.appendChild(ps.wrap); ctrls.appendChild(bStep); ctrls.appendChild(bReset);
    var main = canvas(620, 300), side = el("div", "side");
    var ro = readout([["round", "r"], ["colour counts, left", "ca"], ["colour counts, right", "cb"], ["verdict", "v"]]);
    var agg = el("div", "small");
    side.appendChild(ro.el); side.appendChild(agg);
    var body = el("div", "demo-body"); body.style.gridTemplateColumns = "auto 1fr"; body.appendChild(main.cv); body.appendChild(side);
    d.appendChild(ctrls); d.appendChild(body);
    var col, round, nCol, stable;
    function nbrs(g) { var N = g.pos.map(function () { return []; }); g.e.forEach(function (e) { N[e[0]].push(e[1]); N[e[1]].push(e[0]); }); return N; }
    function reset() { var P = PAIRS[ps.input.value]; col = { a: P.a.pos.map(function () { return 0; }), b: P.b.pos.map(function () { return 0; }) }; round = 0; nCol = 1; stable = false; }
    function refine() {
      var P = PAIRS[ps.input.value], sig = {}, keys = [];
      ["a", "b"].forEach(function (s) { var N = nbrs(P[s]); col[s] = col[s].map(function (c, i) { var k = c + "|" + N[i].map(function (u) { return col[s][u]; }).sort().join(","); if (!(k in sig)) { sig[k] = 1; keys.push(k); } return k; }); });
      keys.sort(); ["a", "b"].forEach(function (s) { col[s] = col[s].map(function (k) { return keys.indexOf(k); }); });
      round++;
      var n = keys.length; stable = n === nCol; nCol = n;
    }
    function counts(c) { var m = {}; c.forEach(function (x) { m[x] = (m[x] || 0) + 1; }); return m; }
    function chips(m) { return Object.keys(m).sort(function (x, y) { return x - y; }).map(function (k) { return "<span style='display:inline-block;padding:0 8px;margin-right:4px;border-radius:6px;background:" + PAL[k % PAL.length] + "'>" + m[k] + "</span>"; }).join(""); }
    function same(m1, m2) { var k1 = Object.keys(m1), k2 = Object.keys(m2); return k1.length === k2.length && k1.every(function (k) { return m1[k] === m2[k]; }); }
    function draw() {
      var P = PAIRS[ps.input.value], ctx = main.ctx; ctx.clearRect(0, 0, 620, 300);
      ctx.save(); ctx.strokeStyle = LINE; ctx.setLineDash([4, 4]); ctx.beginPath(); ctx.moveTo(310, 20); ctx.lineTo(310, 280); ctx.stroke(); ctx.restore();
      ["a", "b"].forEach(function (s) {
        var g = P[s]; g.e.forEach(function (e) { c9line(ctx, g.pos[e[0]], g.pos[e[1]], "#9AA0A6", 2.5); });
        g.pos.forEach(function (p, i) { c9node(ctx, p[0], p[1], 17, PAL[col[s][i] % PAL.length], NAVY, null, 1.5); c4label(ctx, String.fromCharCode(65 + col[s][i]), p[0], p[1] + 6, { color: NAVY, font: "700 16px " }); });
        c4label(ctx, g.name, s === "a" ? 155 : 465, 285, { font: "600 15px " });
      });
      var ca = counts(col.a), cb = counts(col.b), eq = same(ca, cb);
      ro.s.r.textContent = round + (round === 0 ? " (every node the same colour)" : "");
      ro.s.ca.innerHTML = chips(ca); ro.s.cb.innerHTML = chips(cb);
      ro.s.v.textContent = eq ? (stable ? "colours stopped changing, counts equal: WL (and every message-passing GNN) can't tell them apart" : "same counts so far: refine again") : "counts differ: the graphs are not isomorphic";
      ro.s.v.className = eq ? (stable ? "bad" : "") : "good";
      // one layer with every feature = 1, no self-loops
      var res = ["a", "b"].map(function (s) { var N = nbrs(P[s]); return { sum: N.map(function (n) { return n.length; }), mean: N.map(function (n) { return n.length ? 1 : 0; }) }; });
      var tot = function (v) { return v.reduce(function (x, y) { return x + y; }, 0); };
      agg.innerHTML = "<b>One layer, every feature = 1, no self-loops</b><table class='cm' style='margin-top:4px'><tr><th></th><th>left</th><th>right</th></tr>" +
        "<tr><th>sum</th><td style='width:150px;height:30px;font-size:15px'>{" + res[0].sum.slice().sort().join(",") + "}</td><td style='width:150px;height:30px;font-size:15px'>{" + res[1].sum.slice().sort().join(",") + "}</td></tr>" +
        "<tr><th>mean</th><td style='height:30px;font-size:15px'>{" + res[0].mean.join(",") + "}</td><td style='height:30px;font-size:15px'>{" + res[1].mean.join(",") + "}</td></tr>" +
        "<tr><th>sum readout of the sums</th><td style='height:30px;font-size:15px'>" + tot(res[0].sum) + "</td><td style='height:30px;font-size:15px'>" + tot(res[1].sum) + "</td></tr></table>";
    }
    bStep.addEventListener("click", function () { refine(); draw(); });
    bReset.addEventListener("click", function () { reset(); draw(); });
    ps.input.addEventListener("change", function () { reset(); draw(); });
    reset(); for (var k = +attr(d, "rounds", 0); k > 0; k--) refine(); draw();
    return draw;
  };

  /* smoothing: repeated averaging P^k x on our graph (Sec. 9.4) */
  builders.smoothing = function (d) {
    var A = c9adj(4, G9.edges), dt = A.map(function (r) { return r.reduce(function (a, b) { return a + b; }, 0) + 1; });
    var OPS = {
      mean: function (i, j) { return (A[i][j] || i === j) ? 1 / dt[i] : 0; },
      gcn: function (i, j) { return (A[i][j] || i === j) ? 1 / Math.sqrt(dt[i] * dt[j]) : 0; },
      sum: function (i, j) { return (A[i][j] || i === j) ? 1 : 0; } };
    var COLS = [NAVY, BLUE, PINK, GREEN7];
    var ctrls = el("div", "ctrls");
    var kS = slider("steps k", 0, 20, 1, +attr(d, "k", 0));
    var op = select("operator", [["mean", "P = D̃⁻¹Ã (average)"], ["gcn", "Â (GCN)"], ["sum", "Ã (plain sum)"]], attr(d, "op", "mean"));
    var st = select("start x", [["1,0.5,1.5,1", "(1, 0.5, 1.5, 1): the book"], ["4,0,0,0", "(4, 0, 0, 0): learning check"], ["0,0,0,1", "(0, 0, 0, 1)"]], attr(d, "x", "1,0.5,1.5,1"));
    ctrls.appendChild(kS.wrap); ctrls.appendChild(op.wrap); ctrls.appendChild(st.wrap);
    var main = canvas(600, 340), side = el("div", "side");
    var ro = readout([["values at step k", "v"], ["spread (max − min)", "s"], ["limit", "lim"]]);
    side.appendChild(ro.el);
    side.appendChild(el("div", "legend-row", G9.names.map(function (n, i) { return '<span><i class="key" style="background:' + COLS[i] + '"></i>' + (i + 1) + " " + n + "</span>"; }).join("")));
    var hint = el("div", "hint"); side.appendChild(hint);
    var body = el("div", "demo-body"); body.appendChild(main.cv); body.appendChild(side);
    d.appendChild(ctrls); d.appendChild(body);
    function draw() {
      var o = op.input.value, M = [0, 1, 2, 3].map(function (i) { return [0, 1, 2, 3].map(function (j) { return OPS[o](i, j); }); });
      var x = st.input.value.split(",").map(Number), traj = [x];
      for (var k = 1; k <= 20; k++) traj.push(c9mv(M, traj[k - 1]));
      var K = +kS.input.value, cur = traj[K];
      var all = []; traj.forEach(function (v) { all = all.concat(v); });
      var ymax = Math.max.apply(null, all), ymin = Math.min(0, Math.min.apply(null, all)), log = o === "sum";
      var ctx = main.ctx; ctx.clearRect(0, 0, 600, 340);
      var P = log ? new Plot(ctx, { x: 66, y: 14, w: 514, h: 270 }, [0, 20], [0.1, 1e10], { logy: true, yfmt: function (t) { return "10" + SUP(Math.round(Math.log10(t))); }, ylOff: 50 })
                  : new Plot(ctx, { x: 66, y: 14, w: 514, h: 270 }, [0, 20], [ymin, ymax * 1.08], { ylOff: 50 });
      var yt = []; if (!log) { var stp = ymax > 2.5 ? 1 : 0.5; for (var t = 0; t <= ymax * 1.08 + 1e-9; t += stp) yt.push(+t.toFixed(2)); } else yt = [0.1, 10, 1e3, 1e5, 1e7, 1e9];
      P.axes([0, 4, 8, 12, 16, 20], yt, "averaging steps k", "node value");
      ctx.save(); ctx.strokeStyle = MUTED; ctx.setLineDash([3, 3]); ctx.beginPath(); ctx.moveTo(P.X(K), 14); ctx.lineTo(P.X(K), 284); ctx.stroke(); ctx.restore();
      var pi = dt.map(function (v) { return v / 12; }), lim = pi.reduce(function (s, p, i) { return s + p * x[i]; }, 0);
      if (o === "mean") P.line([0, 20], [lim, lim], PINK, 1.5, [6, 4]);
      var ks = traj.map(function (v, k) { return k; });
      for (var i = 0; i < 4; i++) { P.line(ks, traj.map(function (v) { return Math.max(log ? 0.1 : -1e9, v[i]); }), COLS[i], 2.5); P.dot(K, Math.max(log ? 0.1 : -1e9, cur[i]), 5, COLS[i], "#fff"); }
      ro.s.v.textContent = "(" + cur.map(function (v) { return v >= 1e4 ? v.toExponential(1) : v.toFixed(3); }).join(", ") + ")";
      var sp = Math.max.apply(null, cur) - Math.min.apply(null, cur);
      ro.s.s.textContent = sp >= 1e4 ? sp.toExponential(1) : sp.toFixed(3); ro.s.s.className = o === "sum" && K > 3 ? "bad" : "";
      ro.s.lim.innerHTML = o === "mean" ? "πᵀx = " + lim.toFixed(3) + " at every node, π = (3, 3, 4, 2)/12" : o === "gcn" ? "rows ∝ √d̃ᵢ = (1.73, 1.73, 2, 1.41)" : "none: the values grow like 3.17ᵏ";
      var r = o === "gcn" ? cur.map(function (v, i) { return v / Math.sqrt(dt[i]); }) : null;
      hint.innerHTML = o === "mean" ? "Each step replaces a node by the average of itself and its neighbours: a random walk. After about 8 steps the four nodes are indistinguishable: <b>over-smoothing</b>."
        : o === "gcn" ? "The symmetric Â converges too, up to a degree-dependent scale: value / √d̃ = (" + r.map(function (v) { return v.toFixed(3); }).join(", ") + ")."
        : "Without normalisation the largest eigenvalue of Ã is 3.17, so the values explode (log scale).";
    }
    [kS.input].forEach(function (s) { s.addEventListener("input", draw); }); op.input.addEventListener("change", draw); st.input.addEventListener("change", draw);
    draw();
    return draw;
  };

  /* transe: TransE (translate) and RotatE (rotate) in two dimensions, with the margin loss (Sec. 9.5) */
  builders.transe = function (d) {
    var PRE = { e6a: { m: "transe", h: [0, 0], r: [1, 0], t: [1, 0.2], n: [0, 1] }, e6b: { m: "transe", h: [0, 0], r: [1, 0], t: [1, 0.2], n: [1, 0.5] },
                symT: { m: "transe", h: [0, 0], r: [1, 0], t: [1, 0], n: [-0.5, 1.2] }, symR: { m: "rotate", h: [1, 0], th: Math.PI, t: [-1, 0], n: [0.2, 1.2] } };
    var S = {}, ctrls = el("div", "ctrls");
    var md = select("model", [["transe", "TransE: h + r ≈ t"], ["rotate", "RotatE: h ∘ r ≈ t (one complex coordinate)"]], "transe");
    var nm = select("distance", [["1", "L1"], ["2", "L2"]], attr(d, "norm", "1"));
    var gm = slider("margin γ", 0, 3, 0.1, 1, function (v) { return v.toFixed(1); });
    var th = slider("rotation θ", 0, 360, 5, 90, function (v) { return v + "°"; });
    ctrls.appendChild(md.wrap); ctrls.appendChild(nm.wrap); ctrls.appendChild(gm.wrap); ctrls.appendChild(th.wrap);
    var ctrlsB = el("div", "ctrls");
    [["E6: t′ = (0, 1)", "e6a"], ["E6: t′ = (1, 0.5)", "e6b"], ["symmetric relation, TransE", "symT"], ["symmetric relation, RotatE", "symR"]].forEach(function (p) { var b = button(p[0]); ctrlsB.appendChild(b); b.addEventListener("click", function () { load(p[1]); }); });
    var main = canvas(470, 400), side = el("div", "side");
    var ro = readout([["d(h, r, t), true", "dt"], ["d(h, r, t′), corrupted", "dn"], ["loss [γ + d − d′]₊", "L"], ["gradient?", "g"], ["reverse d(t, r, h)", "rev"]]);
    side.appendChild(ro.el);
    side.appendChild(el("div", "legend-row", '<span><i class="key" style="background:' + NAVY + '"></i>head h</span><span><i class="key" style="background:' + GREEN7 + '"></i>true tail t</span><span><i class="key" style="background:' + PINK + '"></i>corrupted t′</span><span><i class="key" style="background:' + BLUE + '"></i>h + r or h ∘ r</span>'));
    var hint = el("div", "hint"); side.appendChild(hint);
    var body = el("div", "demo-body"); body.appendChild(main.cv); body.appendChild(side);
    d.appendChild(ctrls); d.appendChild(ctrlsB); d.appendChild(body);
    var P = new Plot(main.ctx, { x: 15, y: 15, w: 440, h: 370 }, [-1.75, 2.25], [-1.6, 1.76]);
    function load(k) { var p = PRE[k]; md.input.value = p.m; S = { h: p.h.slice(), r: (p.r || [1, 0]).slice(), t: p.t.slice(), n: p.n.slice() }; if (p.th != null) { th.input.value = Math.round(p.th * 180 / Math.PI); th.refresh(); } draw(); }
    function apply(h) { if (md.input.value === "transe") return [h[0] + S.r[0], h[1] + S.r[1]]; var a = +th.input.value * Math.PI / 180; return [h[0] * Math.cos(a) - h[1] * Math.sin(a), h[0] * Math.sin(a) + h[1] * Math.cos(a)]; }
    function dist(a, b) { var dx = a[0] - b[0], dy = a[1] - b[1]; return nm.input.value === "1" ? Math.abs(dx) + Math.abs(dy) : Math.hypot(dx, dy); }
    function draw() {
      var rot = md.input.value === "rotate"; th.wrap.style.display = rot ? "" : "none";
      var ctx = main.ctx; ctx.clearRect(0, 0, 470, 400);
      ctx.save(); ctx.strokeStyle = LINE; ctx.lineWidth = 1;
      for (var t = -1.5; t <= 2.01; t += 0.5) { ctx.beginPath(); ctx.moveTo(P.X(t), 15); ctx.lineTo(P.X(t), 385); ctx.stroke(); }
      for (t = -1.5; t <= 1.51; t += 0.5) { ctx.beginPath(); ctx.moveTo(15, P.Y(t)); ctx.lineTo(455, P.Y(t)); ctx.stroke(); }
      ctx.strokeStyle = "#9AA0A6"; ctx.beginPath(); ctx.moveTo(P.X(0), 15); ctx.lineTo(P.X(0), 385); ctx.moveTo(15, P.Y(0)); ctx.lineTo(455, P.Y(0)); ctx.stroke();
      if (rot) { ctx.setLineDash([4, 4]); ctx.beginPath(); ctx.arc(P.X(0), P.Y(0), P.X(1) - P.X(0), 0, 2 * Math.PI); ctx.stroke(); }
      ctx.restore();
      var hr = apply(S.h), g = +gm.input.value, dT = dist(hr, S.t), dN = dist(hr, S.n), L = Math.max(0, g + dT - dN);
      if (rot) { var a = +th.input.value * Math.PI / 180, r0 = Math.hypot(S.h[0], S.h[1]), a0 = Math.atan2(S.h[1], S.h[0]);
        ctx.save(); ctx.strokeStyle = BLUE; ctx.lineWidth = 2.5; ctx.beginPath(); ctx.arc(P.X(0), P.Y(0), r0 * (P.X(1) - P.X(0)), -a0, -(a0 + a), true); ctx.stroke(); ctx.restore();
        c7arrow(ctx, P.X(0), P.Y(0), P.X(S.h[0]), P.Y(S.h[1]), NAVY, 2); c7arrow(ctx, P.X(0), P.Y(0), P.X(hr[0]), P.Y(hr[1]), BLUE, 2);
      } else c7arrow(ctx, P.X(S.h[0]), P.Y(S.h[1]), P.X(hr[0]), P.Y(hr[1]), BLUE, 3);
      c9line(ctx, [P.X(hr[0]), P.Y(hr[1])], [P.X(S.t[0]), P.Y(S.t[1])], GREEN7, 2, [5, 4]);
      c9line(ctx, [P.X(hr[0]), P.Y(hr[1])], [P.X(S.n[0]), P.Y(S.n[1])], PINK, 2, [5, 4]);
      P.dot(hr[0], hr[1], 6, BLUE, "#fff");
      [["h", S.h, NAVY], ["t", S.t, GREEN7], ["t′", S.n, PINK]].forEach(function (q) { P.dot(q[1][0], q[1][1], 8, "#fff", q[2]); c4label(ctx, q[0], P.X(q[1][0]) + 14, P.Y(q[1][1]) - 10, { color: q[2], font: "italic 700 20px ", align: "left" }); });
      if (!rot) c4label(ctx, "r", (P.X(S.h[0]) + P.X(hr[0])) / 2, (P.Y(S.h[1]) + P.Y(hr[1])) / 2 - 10, { color: BLUE, font: "italic 700 20px " });
      ro.s.dt.textContent = dT.toFixed(3); ro.s.dn.textContent = dN.toFixed(3);
      ro.s.L.textContent = L.toFixed(3); ro.s.g.textContent = L > 0 ? "yes: pull t toward h∘r, push t′ away" : "no: t′ is already beyond the margin";
      ro.s.g.className = L > 0 ? "" : "good";
      var rv = dist(apply(S.t), S.h); ro.s.rev.textContent = rv.toFixed(3); ro.s.rev.className = rv < 0.15 ? "good" : rv > 0.8 ? "bad" : "";
      hint.innerHTML = rot ? "A relation is a rotation by θ. With θ = 180° it is its own inverse: the triple and its reverse both score 0, with t = −h ≠ h."
        : "Drag h, t, t′ and the tip of r. For a symmetric relation both d(h,r,t) and the reverse d(t,r,h) must be small: only r = 0 and t = h do that.";
    }
    var drag = null;
    main.cv.addEventListener("pointerdown", function (ev) {
      var p = pointer(main.cv, ev), best = 18, hr = apply(S.h); drag = null;
      [["h", S.h], ["t", S.t], ["n", S.n], ["r", hr]].forEach(function (q) { if (q[0] === "r" && md.input.value === "rotate") return; var dd = Math.hypot(P.X(q[1][0]) - p.x, P.Y(q[1][1]) - p.y); if (dd < best) { best = dd; drag = q[0]; } });
      if (drag) { main.cv.setPointerCapture(ev.pointerId); ev.preventDefault(); }
    });
    main.cv.addEventListener("pointermove", function (ev) {
      if (!drag) return; var q = pointer(main.cv, ev), p = P.inv(q.x, q.y); p = [Math.round(p[0] * 20) / 20, Math.round(p[1] * 20) / 20];
      if (drag === "r") S.r = [p[0] - S.h[0], p[1] - S.h[1]]; else S[drag] = p; draw();
    });
    main.cv.addEventListener("pointerup", function () { drag = null; });
    md.input.addEventListener("change", draw); nm.input.addEventListener("change", draw); gm.input.addEventListener("input", draw); th.input.addEventListener("input", draw);
    load(attr(d, "preset", "e6b"));
    return draw;
  };

  /* =====================================================================
     Chapter 10 demos: lm-loss, sampling, llm-size, lora, infonce
     ===================================================================== */
  function c10sm(z, t) { var m = Math.max.apply(null, z), e = z.map(function (v) { return Math.exp((v - m) / t); }), s = e.reduce(function (a, b) { return a + b; }, 0); return e.map(function (v) { return v / s; }); }
  function c10grid(cols) { var g = el("div"); g.style.cssText = "display:grid;grid-template-columns:" + cols + ";gap:6px 14px;align-items:center;font-size:18px"; return g; }
  function c10head(g, hs) { hs.forEach(function (h) { var b = g.appendChild(el("b", "", h)); b.style.cssText = "font-size:14px;color:" + MUTED; }); }
  function c10bar(g) { var w = g.appendChild(el("div")); w.style.cssText = "height:24px;background:var(--gray-fill);border-radius:6px;overflow:hidden"; var b = w.appendChild(el("div")); b.style.cssText = "height:100%;transition:width .15s"; return b; }
  function c10gb(v) { return v >= 100 ? v.toFixed(0) + " GB" : v >= 10 ? v.toFixed(1) + " GB" : v >= 0.1 ? v.toFixed(2) + " GB" : (v * 1000).toFixed(0) + " MB"; }
  function c10int(v) { return Math.round(v).toLocaleString("en-US"); }
  function c10big(v) { return v >= 1e9 ? (v / 1e9).toFixed(v >= 1e11 ? 1 : 2) + "B" : v >= 1e6 ? (v / 1e6).toFixed(1) + "M" : c10int(v); }

  /* lm-loss: per-token −ln p, the average NLL and the perplexity of one sentence (Sec. 10.1) */
  builders["lm-loss"] = function (d) {
    var PRE = {
      book: { pre: "The", t: ["midterm", "is", "on", "Friday"], p: [0.10, 0.50, 0.40, 0.35] },
      stop: { pre: "The", t: ["midterm", "is", "on", "Friday", "."], p: [0.10, 0.50, 0.40, 0.35, 0.90] },
      lc: { pre: "I", t: ["love", "deep", "learning"], p: [0.9, 0.6, 0.1] },
      ex1a: { pre: "The", t: ["final", "is", "closed-book"], p: [0.2, 0.7, 0.05] },
      ex1b: { pre: "The", t: ["final", "is", "closed", "-", "book"], p: [0.2, 0.7, 0.1, 0.8, 0.9] } };
    var ctrls = el("div", "ctrls");
    var ps = select("sentence", [["book", "The midterm is on Friday (book)"], ["stop", "… Friday. (your turn: add the full stop)"], ["lc", "I love deep learning (learning check)"], ["ex1a", "The final is closed-book (E1a)"], ["ex1b", "… closed - book, another tokenizer (E1b)"]], attr(d, "preset", "book"));
    ctrls.appendChild(ps.wrap);
    var body = el("div", "demo-body"), left = el("div"), main = canvas(560, 250), side = el("div", "side");
    var grid = c10grid("170px 260px"); left.appendChild(grid); left.appendChild(main.cv); left.style.cssText = "display:grid;gap:10px";
    var ro = readout([["total NLL −Σ ln p", "tot"], ["loss ℒ = average", "L"], ["perplexity e^ℒ", "ppl"], ["largest term", "big"], ["uniform over 50,000", "uni"]]);
    side.appendChild(ro.el); var hint = el("div", "hint"); side.appendChild(hint);
    body.appendChild(left); body.appendChild(side); d.appendChild(ctrls); d.appendChild(body);
    var S, sl = [];
    function load() {
      S = PRE[ps.input.value]; grid.innerHTML = ""; sl = [];
      c10head(grid, ["prefix → true next", "p(true next | prefix)"]);
      S.t.forEach(function (w, i) {
        var lab = grid.appendChild(el("div", "", '<span style="color:' + MUTED + '">' + (i === 0 ? S.pre : "…" + S.t[i - 1]) + " →</span> <b>" + w + "</b>"));
        lab.style.fontSize = "17px";
        var s = slider("", 0.01, 1, 0.01, S.p[i], function (v) { return v.toFixed(2); }); s.wrap.style.gap = "8px"; grid.appendChild(s.wrap); sl.push(s);
        s.input.addEventListener("input", draw);
      });
      draw();
    }
    function draw() {
      var p = sl.map(function (s) { return +s.input.value; }), nl = p.map(function (v) { return -Math.log(v); });
      var tot = nl.reduce(function (a, b) { return a + b; }, 0), L = tot / nl.length, k = nl.indexOf(Math.max.apply(null, nl));
      var ctx = main.ctx; ctx.clearRect(0, 0, 560, 250);
      var P = new Plot(ctx, { x: 56, y: 12, w: 486, h: 190 }, [0, nl.length], [0, 5], { ylOff: 40 });
      P.axes([], [0, 1, 2, 3, 4, 5], "", "−ln p");
      var bw = 486 / nl.length;
      nl.forEach(function (v, i) {
        var x0 = 56 + i * bw + bw * 0.18, w = bw * 0.64, y = P.Y(Math.min(v, 5));
        ctx.fillStyle = i === k ? PINK : BLUE; ctx.fillRect(x0, y, w, 202 - y);
        ctx.fillStyle = NAVY; ctx.font = "700 14px " + FONT; ctx.textAlign = "center"; ctx.textBaseline = "bottom"; ctx.fillText(v.toFixed(3), x0 + w / 2, y - 2);
        ctx.fillStyle = MUTED; ctx.font = "15px " + FONT; ctx.textBaseline = "top"; ctx.fillText("→ " + S.t[i], x0 + w / 2, 208);
      });
      ctx.save(); ctx.strokeStyle = NAVY; ctx.setLineDash([6, 4]); ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(56, P.Y(L)); ctx.lineTo(542, P.Y(L)); ctx.stroke(); ctx.restore();
      ctx.fillStyle = NAVY; ctx.font = "700 14px " + FONT; ctx.textAlign = "right"; ctx.textBaseline = "bottom"; ctx.fillText("ℒ = " + L.toFixed(3), 540, P.Y(L) - 3);
      ro.s.tot.textContent = tot.toFixed(3) + "  (" + nl.length + " predictions)";
      ro.s.L.textContent = L.toFixed(3) + " nats";
      ro.s.ppl.textContent = Math.exp(L).toFixed(2);
      ro.s.big.textContent = "→ " + S.t[k] + ": " + (100 * nl[k] / tot).toFixed(0) + "% of the total";
      ro.s.uni.textContent = "ℒ = ln 50,000 = 10.82, PPL = 50,000";
      hint.innerHTML = "PPL ≈ " + Math.exp(L).toFixed(1) + ": on average the model is as unsure as a uniform choice among that many tokens. A perfect model has ℒ = 0, PPL = 1. "
        + (ps.input.value === "ex1b" ? "<b>Compare the totals</b>, not the per-token averages: this tokenizer makes more, easier predictions." : "The gradient pushes hardest on the largest bar.");
    }
    ps.input.addEventListener("change", load);
    load();
    return draw;
  };

  /* sampling: temperature, then the top-p nucleus, then a sample (Sec. 10.3) */
  builders.sampling = function (d) {
    var PRE = {
      book: { w: ["Friday", "Monday", "Tuesday"], z: [2, 1, 0] },
      ex: { w: ["A", "B", "C", "D"], z: [3, 1, 0, -1] },
      week: { w: ["Thursday", "Wednesday", "Tuesday", "Friday", "Monday", "April"], z: [0.147, 0.133, 0.127, 0.115, 0.081, 0.032].map(Math.log) } };
    var ctrls = el("div", "ctrls");
    var ps = select("logits", [["book", "z = (2, 1, 0): book"], ["ex", "z = (3, 1, 0, −1): E7"], ["week", "“… is on”: Qwen's top 6 only"]], attr(d, "preset", "book"));
    var T = slider("temperature τ", 0.1, 3, 0.05, +attr(d, "temp", 1), function (v) { return v.toFixed(2); });
    var TP = slider("top-p", 0.5, 1, 0.01, +attr(d, "topp", 1), function (v) { return v.toFixed(2); });
    ctrls.appendChild(ps.wrap); ctrls.appendChild(T.wrap); ctrls.appendChild(TP.wrap);
    var ctrlsB = el("div", "ctrls"), b1 = button("Sample 1 token"), b100 = button("Sample 100"), bR = button("Clear counts");
    ctrlsB.appendChild(b1); ctrlsB.appendChild(b100); ctrlsB.appendChild(bR);
    var grid = c10grid("110px 1fr 70px 1fr 70px 70px");
    var ro = readout([["nucleus size", "n"], ["greedy (τ → 0)", "g"], ["effective choices e^H", "h"], ["last samples", "last"]]);
    var hint = el("div", "hint");
    d.appendChild(ctrls); d.appendChild(ctrlsB); d.appendChild(grid); d.appendChild(ro.el); d.appendChild(hint);
    var S, rows, counts, last, r = rng(10);
    function load() {
      S = PRE[ps.input.value]; counts = S.w.map(function () { return 0; }); last = []; grid.innerHTML = "";
      c10head(grid, ["token", "softmax(z / τ)", "", "after top-p (renormalised)", "", "drawn"]);
      rows = S.w.map(function (w) {
        var n = grid.appendChild(el("div", "", w)); n.style.fontWeight = 700;
        var b = c10bar(grid), pv = grid.appendChild(el("div")); pv.style.cssText = "font-family:var(--mono);font-weight:700;font-size:16px";
        var b2 = c10bar(grid), pv2 = grid.appendChild(el("div")); pv2.style.cssText = "font-family:var(--mono);font-weight:700;font-size:16px";
        var c = grid.appendChild(el("div")); c.style.cssText = "font-family:var(--mono);font-size:16px";
        return { n: n, b: b, p: pv, b2: b2, p2: pv2, c: c };
      });
      draw();
    }
    function probs() {
      var p = c10sm(S.z, +T.input.value), idx = p.map(function (v, i) { return i; }).sort(function (a, b) { return p[b] - p[a]; });
      var keep = p.map(function () { return false; }), cum = 0, top = +TP.input.value;
      for (var k = 0; k < idx.length; k++) { keep[idx[k]] = true; cum += p[idx[k]]; if (cum >= top - 1e-12) break; }
      var q = p.map(function (v, i) { return keep[i] ? v / cum : 0; });
      return { p: p, q: q, keep: keep };
    }
    function draw() {
      var o = probs(), tot = counts.reduce(function (a, b) { return a + b; }, 0);
      rows.forEach(function (R, i) {
        R.b.style.width = (100 * o.p[i]).toFixed(1) + "%"; R.b.style.background = o.keep[i] ? BLUE : "#C9CED6";
        R.p.textContent = o.p[i].toFixed(3);
        R.b2.style.width = (100 * o.q[i]).toFixed(1) + "%"; R.b2.style.background = PINK;
        R.p2.textContent = o.keep[i] ? o.q[i].toFixed(3) : "cut"; R.p2.style.color = o.keep[i] ? "" : MUTED;
        R.c.textContent = tot ? counts[i] + "" : "–";
        R.n.style.color = o.keep[i] ? "" : MUTED;
      });
      var nk = o.keep.filter(Boolean).length, H = -o.p.reduce(function (s, v) { return s + (v > 0 ? v * Math.log(v) : 0); }, 0);
      ro.s.n.textContent = nk + " of " + S.w.length + " tokens";
      ro.s.g.textContent = S.w[S.z.indexOf(Math.max.apply(null, S.z))];
      ro.s.h.textContent = Math.exp(H).toFixed(2) + " (before top-p)";
      ro.s.last.textContent = last.length ? last.slice(-8).join(" ") : "–";
      hint.innerHTML = "Temperature divides the logits before the softmax: the <b>ranking never changes</b>, only how far the leader leads. Top-p then keeps the smallest set of top tokens whose probabilities add up to at least p, and renormalises."
        + (ps.input.value === "week" ? " (These are only the 6 most likely of ≈152,000 tokens. With the full vocabulary and p = 0.9 the book's nucleus holds 5 tokens at τ = 0.5, 21 at τ = 1 and 38,265 at τ = 2.)" : "");
    }
    function sample(n) {
      var q = probs().q;
      for (var k = 0; k < n; k++) { var u = r(), c = 0, j = 0; for (; j < q.length; j++) { c += q[j]; if (u < c) break; } j = Math.min(j, q.length - 1); counts[j]++; last.push(S.w[j]); }
      draw();
    }
    b1.addEventListener("click", function () { sample(1); }); b100.addEventListener("click", function () { sample(100); });
    bR.addEventListener("click", function () { counts = counts.map(function () { return 0; }); last = []; draw(); });
    T.input.addEventListener("input", draw); TP.input.addEventListener("input", draw); ps.input.addEventListener("change", load);
    load();
    return draw;
  };

  /* llm-size: parameters N ≈ |V|d + 12Ld², memory to run and to train, and the KV cache (Sec. 10.2) */
  builders["llm-size"] = function (d) {
    var PRE = {
      gpt2: { name: "GPT-2 small", V: 50257, d: 768, L: 12, h: 12, kv: 12, dh: 64, ctx: 10, exact: 124439808 },
      e4: { name: "exercise E4", V: 32000, d: 2048, L: 24, h: 16, kv: 16, dh: 128, ctx: 12, exact: 0 },
      llama: { name: "Llama 3 8B", V: 128256, d: 4096, L: 32, h: 32, kv: 8, dh: 128, ctx: 17, exact: 8.03e9 },
      gpt3: { name: "GPT-3", V: 50257, d: 12288, L: 96, h: 96, kv: 96, dh: 128, ctx: 11, exact: 175e9 } };
    var ctrls = el("div", "ctrls");
    var ps = select("model", [["gpt2", "GPT-2 small"], ["e4", "exercise E4 (1.3B)"], ["llama", "Llama 3 8B"], ["gpt3", "GPT-3 175B"]], attr(d, "preset", "gpt2"));
    var by = select("precision", [["4", "32-bit (4 bytes)"], ["2", "16-bit (2 bytes)"], ["1", "8-bit (1 byte)"], ["0.5", "4-bit (½ byte)"]], "2");
    var kvS = select("KV heads", [["mha", "all heads (multi-head)"], ["gqa", "grouped-query (n_kv)"]], "gqa");
    var Ts = slider("context T", 8, 17, 1, 10, function (v) { var t = Math.pow(2, v); return t >= 1024 ? (t / 1024) + "K" : t; });
    ctrls.appendChild(ps.wrap); ctrls.appendChild(by.wrap); ctrls.appendChild(kvS.wrap); ctrls.appendChild(Ts.wrap);
    var main = canvas(560, 300), side = el("div", "side");
    var ro = readout([["shape", "sh"], ["embedding |V|·d", "emb"], ["blocks 12·L·d²", "blk"], ["N ≈ |V|d + 12Ld²", "N"], ["exact count", "ex"], ["KV bytes / token", "kvt"], ["KV cache, T tokens", "kv"]]);
    side.appendChild(ro.el); var hint = el("div", "hint"); side.appendChild(hint);
    var body = el("div", "demo-body"); body.appendChild(main.cv); body.appendChild(side);
    d.appendChild(ctrls); d.appendChild(body);
    function load() { var S = PRE[ps.input.value]; Ts.input.value = S.ctx; Ts.refresh(); kvS.wrap.style.display = S.kv < S.h ? "" : "none"; draw(); }
    function draw() {
      var S = PRE[ps.input.value], b = +by.input.value, T = Math.pow(2, +Ts.input.value), nkv = (S.kv < S.h && kvS.input.value === "mha") ? S.h : S.kv;
      var emb = S.V * S.d, blk = 12 * S.L * S.d * S.d, N = emb + blk, Nu = S.exact || N;
      var kvTok = 2 * S.L * nkv * S.dh * b, kv = kvTok * T, run = b * Nu / 1e9, kvGB = kv / 1e9, train = 16 * Nu / 1e9;
      ro.s.sh.textContent = "L = " + S.L + ", d = " + S.d.toLocaleString("en-US") + ", n_kv = " + nkv + ", d_head = " + S.dh;
      ro.s.emb.textContent = c10big(emb); ro.s.blk.textContent = c10big(blk); ro.s.N.textContent = c10big(N);
      ro.s.ex.textContent = S.exact ? c10big(S.exact) + " (used below)" : "–";
      ro.s.kvt.textContent = kvTok >= 1024 * 1024 ? (kvTok / 1048576).toFixed(2) + " MiB" : (kvTok / 1024).toFixed(0) + " KiB";
      ro.s.kv.textContent = kv >= Math.pow(2, 30) ? (kv / Math.pow(2, 30)).toFixed(2) + " GiB" : (kv / Math.pow(2, 20)).toFixed(0) + " MiB";
      var ctx = main.ctx; ctx.clearRect(0, 0, 560, 300);
      var mx = Math.max(train, run + kvGB, 80) * 1.08, lg = mx > 400;
      var X = function (v) { return 150 + (lg ? Math.log10(1 + v) / Math.log10(1 + mx) : v / mx) * 390; };
      ctx.font = "600 15px " + FONT; ctx.textBaseline = "middle"; ctx.textAlign = "right"; ctx.fillStyle = NAVY;
      ctx.fillText("run: weights", 140, 70); ctx.fillText("+ KV cache", 140, 92); ctx.fillText("train, Adam", 140, 170); ctx.fillText("(16 bytes × N)", 140, 192);
      ctx.fillStyle = BLUE; ctx.fillRect(150, 62, X(run) - 150, 38);
      ctx.fillStyle = PINK; ctx.fillRect(X(run), 62, X(run + kvGB) - X(run), 38);
      ctx.fillStyle = NAVY; ctx.fillRect(150, 162, X(train) - 150, 38);
      ctx.font = "700 14px " + FONT; ctx.textAlign = "left"; ctx.fillStyle = NAVY;
      ctx.fillText(c10gb(run) + " + " + c10gb(kvGB) + " = " + c10gb(run + kvGB), Math.min(X(run + kvGB) + 6, 400), 40);
      ctx.fillText(c10gb(train), Math.min(X(train) + 6, 470), 140);
      [[16, "16 GB"], [24, "24 GB"], [80, "80 GB GPU"]].forEach(function (g) {
        if (g[0] > mx) return; var x = X(g[0]);
        ctx.save(); ctx.strokeStyle = MUTED; ctx.setLineDash([4, 4]); ctx.beginPath(); ctx.moveTo(x, 30); ctx.lineTo(x, 225); ctx.stroke(); ctx.restore();
        ctx.fillStyle = MUTED; ctx.font = "13px " + FONT; ctx.textAlign = "center"; ctx.fillText(g[1], x, 240);
      });
      ctx.fillStyle = MUTED; ctx.font = "13px " + FONT; ctx.textAlign = "left"; ctx.fillText(lg ? "log scale" : "linear scale, GB = 10⁹ bytes", 150, 272);
      var fits = run + kvGB <= 16 ? "fits" : run + kvGB <= 24 ? "fits a 24 GB GPU, not a 16 GB one" : run + kvGB <= 80 ? "needs an 80 GB GPU" : "needs several GPUs";
      hint.innerHTML = "Running " + S.name + " at " + b + " byte" + (b === 1 ? "" : "s") + " per number with " + Ts.out.textContent + " tokens: <b>" + fits + "</b>. The cache grows linearly with T (and with the batch size)."
        + (S.kv < S.h ? " Switch to multi-head attention: the cache becomes " + (S.h / S.kv) + "× larger, the reason for grouped-query attention." : "")
        + (S.exact && Math.abs(S.exact - N) / N > 0.1 ? " The formula misses SwiGLU's wider feed-forward and the untied output layer." : "");
    }
    ps.input.addEventListener("change", load); by.input.addEventListener("change", draw); kvS.input.addEventListener("change", draw); Ts.input.addEventListener("input", draw);
    load();
    return draw;
  };

  /* lora: W0 frozen, ΔW = BA of rank ≤ r; trainable parameters per matrix and per model (Sec. 10.4) */
  builders.lora = function (d) {
    var SH = { sq: [4096, 4096, "4,096 × 4,096 (book)"], kv: [1024, 4096, "Llama 3 W^K: 4,096 → 1,024"], db: [768, 768, "DistilBERT 768 × 768"] };
    var ctrls = el("div", "ctrls");
    var sh = select("matrix", [["sq", SH.sq[2]], ["kv", SH.kv[2]], ["db", SH.db[2]]], attr(d, "shape", "sq"));
    var rS = slider("rank r", 0, 9, 1, Math.round(Math.log2(+attr(d, "r", 8))), function (v) { return Math.pow(2, v); });
    ctrls.appendChild(sh.wrap); ctrls.appendChild(rS.wrap);
    var main = canvas(520, 320), side = el("div", "side");
    var ro = readout([["full update d_out·d_in", "full"], ["LoRA r(d_in + d_out)", "lo"], ["fraction trained", "fr"], ["rank of ΔW = BA", "rk"], ["DistilBERT: W^Q, W^V × 6 layers", "db"], ["Llama 3 8B: Q, K, V, O × 32 (E6)", "ll"]]);
    side.appendChild(ro.el); var hint = el("div", "hint"); side.appendChild(hint);
    var body = el("div", "demo-body"); body.appendChild(main.cv); body.appendChild(side);
    d.appendChild(ctrls); d.appendChild(body);
    function box(ctx, x, y, w, h, fill, stroke, lab, sub) {
      ctx.fillStyle = fill; ctx.fillRect(x, y, w, h); ctx.strokeStyle = stroke; ctx.lineWidth = 2; ctx.strokeRect(x, y, w, h);
      ctx.fillStyle = NAVY; ctx.textAlign = "center"; ctx.textBaseline = "middle";
      if (lab) { ctx.font = "700 17px " + FONT; ctx.fillText(lab, x + w / 2, y + h / 2 - (sub ? 9 : 0)); }
      if (sub) { ctx.font = "14px " + FONT; ctx.fillStyle = MUTED; ctx.fillText(sub, x + w / 2, y + h / 2 + 11); }
    }
    function draw() {
      var s = SH[sh.input.value], dout = s[0], din = s[1], r = Math.pow(2, +rS.input.value);
      var full = dout * din, lo = r * (din + dout);
      var ctx = main.ctx; ctx.clearRect(0, 0, 520, 320);
      var sc = 190 / 4096, wW = din * sc, hW = dout * sc, th = Math.max(3, r * sc);
      box(ctx, 20, 30, wW, hW, "#E6F4EA", GREEN, "W₀", "frozen, " + dout + " × " + din);
      ctx.fillStyle = NAVY; ctx.font = "700 24px " + FONT; ctx.textAlign = "center"; ctx.fillText("+", 235, 30 + hW / 2);
      var bx = 262;
      box(ctx, bx, 30, th, hW, "#FCE4EC", PINK, "", "");
      box(ctx, bx + th + 14, 30, wW, th, "#FCE4EC", PINK, "", "");
      ctx.fillStyle = PINK; ctx.font = "700 17px " + FONT; ctx.textAlign = "left"; ctx.textBaseline = "top";
      ctx.fillText("B", bx, 36 + hW); ctx.fillText("A", bx + th + 14, 36 + th);
      ctx.fillStyle = MUTED; ctx.font = "13px " + FONT;
      ctx.fillText(dout + " × " + r, bx + 16, 38 + hW); ctx.fillText(r + " × " + din, bx + th + 30, 38 + th);
      ctx.fillText("B = 0 at the start, so ΔW = BA = 0", 20, 285); ctx.fillText("drawn to scale", 20, 302);
      ro.s.full.textContent = c10int(full); ro.s.lo.textContent = c10int(lo);
      ro.s.fr.textContent = (100 * lo / full).toFixed(lo / full < 0.01 ? 2 : 1) + "%"; ro.s.fr.className = lo < full ? "good" : "bad";
      ro.s.rk.textContent = "≤ " + Math.min(r, din, dout) + " (W₀ itself: up to " + Math.min(din, dout) + ")";
      var dbn = 2 * 6 * r * (768 + 768), lln = 32 * r * (2 * (4096 + 4096) + 2 * (4096 + 1024));
      ro.s.db.textContent = c10int(dbn) + " of 66.4M (" + (100 * dbn / 66.4e6).toFixed(2) + "%)";
      ro.s.ll.textContent = c10int(lln) + " of 8.03B (" + (100 * lln / 8.03e9).toFixed(2) + "%)";
      hint.innerHTML = lo >= full ? "With r this large LoRA trains <b>more</b> numbers than the matrix: full fine-tuning in disguise." :
        "Adam needs gradients and moving averages (≈16 bytes) only for the " + c10int(lo) + " trained numbers; W₀ stays at 2 bytes and never changes. After training, BA can be added into W₀ once: no extra cost at inference.";
    }
    sh.input.addEventListener("change", draw); rS.input.addEventListener("input", draw);
    draw();
    return draw;
  };

  /* infonce: the N × N cosine matrix, softmax along rows (and columns), loss and gradient vs τ (Sec. 10.6) */
  builders.infonce = function (d) {
    var PRE = {
      book: { r: ["photo 1", "photo 2", "photo 3"], c: ["caption 1", "caption 2", "caption 3"], m: [[0.9, 0.2, 0.1], [0.3, 0.8, 0.2], [0.1, 0.4, 0.7]] },
      e11: { r: ["photo 1", "photo 2"], c: ["caption 1", "caption 2"], m: [[0.30, 0.25], [0.20, 0.28]] },
      eq: { r: ["photo 1", "photo 2", "photo 3", "photo 4"], c: ["cap. 1", "cap. 2", "cap. 3", "cap. 4"], m: [[0.5, 0.5, 0.5, 0.5], [0.5, 0.5, 0.5, 0.5], [0.5, 0.5, 0.5, 0.5], [0.5, 0.5, 0.5, 0.5]] },
      zs: { r: ["TrashNet photo"], c: ["cardboard", "glass", "metal", "paper", "plastic", "trash"], m: [[0.203, 0.274, 0.236, 0.214, 0.303, 0.238]], zs: true } };
    var ctrls = el("div", "ctrls");
    var ps = select("example", [["book", "3 pairs (book)"], ["e11", "2 pairs (E11)"], ["eq", "untrained: all cosines equal"], ["zs", "zero-shot: one photo, 6 prompts"]], attr(d, "preset", "book"));
    var tS = slider("1/τ", -1, 2, 0.05, Math.log10(1 / +attr(d, "tau", 1)), function (v) { var it = Math.pow(10, v); return it.toFixed(it < 10 ? 2 : 0) + "  (τ = " + (1 / it).toFixed(it > 10 ? 3 : 2) + ")"; });
    var vw = select("softmax along", [["rows", "rows: each photo picks a caption"], ["cols", "columns: each caption picks a photo"]], "rows");
    ctrls.appendChild(ps.wrap); ctrls.appendChild(tS.wrap); ctrls.appendChild(vw.wrap);
    tS.out.style.minWidth = "150px";
    var wrap = el("div"); wrap.style.cssText = "display:grid;grid-template-columns:auto 1fr;gap:26px;align-items:start";
    var gridC = el("div"), side = el("div", "side");
    var ro = readout([["row losses", "rl"], ["mean row loss", "mr"], ["mean column loss", "mc"], ["CLIP loss (½ rows + ½ cols)", "cl"], ["log N (uniform guess)", "ln"], ["selected row: push p_ij/τ", "g"]]);
    side.appendChild(ro.el); var hint = el("div", "hint"); side.appendChild(hint);
    wrap.appendChild(gridC); wrap.appendChild(side); d.appendChild(ctrls); d.appendChild(wrap);
    var S, M, cells, sel = 0;
    function load() {
      S = PRE[ps.input.value]; M = S.m.map(function (r) { return r.slice(); }); sel = S.zs ? 0 : Math.min(S.r.length - 1, 2);
      vw.wrap.style.display = S.zs ? "none" : ""; if (S.zs) vw.input.value = "rows";
      if (S.zs) { tS.input.value = 2; tS.refresh(); }
      gridC.innerHTML = ""; var nc = S.c.length;
      var g = el("div"); g.style.cssText = "display:grid;grid-template-columns:110px repeat(" + nc + "," + (nc > 4 ? 78 : 92) + "px);gap:5px;font-size:15px;align-items:center";
      g.appendChild(el("div"));
      S.c.forEach(function (c) { var h = g.appendChild(el("b", "", c)); h.style.cssText = "font-size:13px;color:" + MUTED + ";text-align:center"; });
      cells = M.map(function (row, i) {
        var rh = g.appendChild(el("b", "", S.r[i])); rh.style.cssText = "font-size:14px;cursor:pointer"; rh.addEventListener("click", function () { sel = i; draw(); });
        return row.map(function (v, j) {
          var c = g.appendChild(el("div")); c.style.cssText = "border-radius:6px;padding:4px 2px;text-align:center;line-height:1.15;border:2px solid transparent";
          var inp = c.appendChild(el("input")); inp.type = "number"; inp.step = "0.05"; inp.min = "-1"; inp.max = "1"; inp.value = v;
          inp.style.cssText = "width:62px;font:600 14px var(--mono);text-align:center;border:1px solid var(--line);border-radius:4px;background:#fff";
          var pv = c.appendChild(el("div")); pv.style.cssText = "font:700 14px var(--mono)";
          inp.addEventListener("input", function () { var x = parseFloat(inp.value); if (isFinite(x)) { M[i][j] = Math.max(-1, Math.min(1, x)); draw(); } });
          return { c: c, p: pv };
        });
      });
      gridC.appendChild(g);
      var note = gridC.appendChild(el("div", "hint", S.zs ? "Edit a cosine; the softmax over prompts is shown under it." : "Edit a cosine; below it, the softmax probability. Diagonal = true pairs. Click a row name to select it."));
      note.style.cssText = "font-size:14px;color:" + MUTED + ";margin-top:8px;max-width:420px";
      draw();
    }
    function draw() {
      var it = Math.pow(10, +tS.input.value), n = M.length, nc = S.c.length, cols = vw.input.value === "cols";
      var R = M.map(function (row) { return c10sm(row.map(function (v) { return v * it; }), 1); });
      var C = null; if (!S.zs) { C = M.map(function () { return []; }); for (var j = 0; j < nc; j++) { var col = c10sm(M.map(function (r) { return r[j] * it; }), 1); for (var i = 0; i < n; i++) C[i][j] = col[i]; } }
      var Pm = cols ? C : R;
      cells.forEach(function (row, i) { row.forEach(function (c, j) {
        var p = Pm[i][j], pos = S.zs ? false : i === j;
        c.c.style.background = (pos ? "rgba(224,0,108," : "rgba(107,131,172,") + (0.08 + 0.6 * p).toFixed(3) + ")";
        c.c.style.borderColor = pos ? PINK : (i === sel && !cols ? NAVY : "transparent");
        c.p.textContent = p < 0.0005 ? p.toExponential(0) : p.toFixed(3);
      }); });
      if (S.zs) {
        var p = R[0], k = p.indexOf(Math.max.apply(null, p));
        ro.s.rl.textContent = "prediction: " + S.c[k] + " (p = " + p[k].toFixed(3) + ")";
        ro.s.mr.textContent = "–"; ro.s.mc.textContent = "–"; ro.s.cl.textContent = "–";
        ro.s.ln.textContent = "ln 6 = " + Math.log(6).toFixed(3); ro.s.g.textContent = "–";
        hint.innerHTML = "Zero-shot: the nearest prompt wins, whatever τ is. A small τ (CLIP's 1/τ = 100) only makes the model <b>confident</b>; τ = 1 spreads the six probabilities over 0.160–0.177. (The book's 0.943 uses unrounded cosines.)";
        return;
      }
      var rl = R.map(function (r, i) { return -Math.log(r[i]); }), cl = []; for (var j2 = 0; j2 < nc; j2++) cl.push(-Math.log(C[j2][j2]));
      var mr = rl.reduce(function (a, b) { return a + b; }, 0) / n, mc = cl.reduce(function (a, b) { return a + b; }, 0) / n;
      ro.s.rl.textContent = "(" + rl.map(function (v) { return v.toFixed(3); }).join(", ") + ")";
      ro.s.mr.textContent = mr.toFixed(4); ro.s.mc.textContent = mc.toFixed(4); ro.s.cl.textContent = ((mr + mc) / 2).toFixed(4);
      ro.s.ln.textContent = "ln " + n + " = " + Math.log(n).toFixed(3);
      var gr = R[sel].map(function (v, j) { return (v - (j === sel ? 1 : 0)) * it; });
      ro.s.g.textContent = S.r[sel] + ": (" + gr.map(function (v) { return (v > 0 ? "+" : "") + v.toFixed(3); }).join(", ") + ")";
      var negs = R[sel].map(function (v, j) { return j === sel ? -1 : v; }), a = Math.max.apply(null, negs), bmin = Math.min.apply(null, negs.filter(function (v) { return v >= 0; }));
      hint.innerHTML = "The gradient on photo " + (sel + 1) + "'s cosines is (p − y)/τ: its own caption is pulled with weight (1 − p<sub>ii</sub>)/τ, each wrong caption pushed with p<sub>ij</sub>/τ."
        + (n > 2 ? " Hardest vs easiest negative: weights in the ratio <b>" + (a / bmin).toFixed(2) + "</b>. Shrink τ and the push concentrates on the hard negative." : "")
        + (ps.input.value === "eq" ? " Every pair scores the same, so every loss is ln N: the starting loss of an untrained model." : "");
    }
    tS.input.addEventListener("input", draw); vw.input.addEventListener("change", draw); ps.input.addEventListener("change", load);
    load();
    return draw;
  };

  /* ---------------- build every demo on the page ---------------- */
  var redraws = [];
  document.querySelectorAll(".demo[data-demo]").forEach(function (d) {
    var b = builders[d.getAttribute("data-demo")];
    if (!b) { d.textContent = "Unknown demo: " + d.getAttribute("data-demo"); return; }
    try { var r = b(d); if (r) redraws.push(r); } catch (err) { d.textContent = "Demo error: " + err.message; }
  });
  // canvas text uses the web font: redraw once it has loaded
  if (document.fonts && document.fonts.ready) document.fonts.ready.then(function () { redraws.forEach(function (r) { r(); }); });
})();
