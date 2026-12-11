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
   conv          a 3×3 kernel sliding over a 6×6 image (Ch 4)   image (book|edge|flip|hedge), kernel (vertical|horizontal|sobel|blur|identity), pos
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
      hedge: [10, 10, 10, 0, 0, 0].map(function (v) { return [v, v, v, v, v, v]; })
    };
    var n9 = 1 / 9, KERS = {
      vertical: [[1, 0, -1], [1, 0, -1], [1, 0, -1]],
      horizontal: [[1, 1, 1], [0, 0, 0], [-1, -1, -1]],
      sobel: [[1, 0, -1], [2, 0, -2], [1, 0, -1]],
      blur: [[n9, n9, n9], [n9, n9, n9], [n9, n9, n9]],
      identity: [[0, 0, 0], [0, 1, 0], [0, 0, 0]]
    };
    var ctrls = el("div", "ctrls");
    var imS = select("image", [["book", "book example"], ["edge", "bright | dark"], ["flip", "dark | bright"], ["hedge", "bright above dark"]], attr(d, "image", "book"));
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
