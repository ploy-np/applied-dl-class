/* =========================================================================
   Live teaching demos shared by every chapter (no libraries).
   Put  <div class="demo" data-demo="NAME" data-…="…"></div>  on a slide and load
   this file before slides.js. Each demo draws its default state on load, so it
   also appears in the PDF / print version.

   NAME          what it shows                                  options (data-*)
   poly-fit      polynomial degree → over/underfitting          degree, ridge="1" (adds a λ slider), lambda
   gd            gradient descent on a 2-D loss contour         eta, standardise="1"
   threshold     threshold → confusion matrix, P/R/F1, ROC, PR  prevalence (0.5 | 0.1 | 0.01), t
   softmax       logits (+ temperature) → softmax → CE loss     logits="2,1,0.1", labels="a,b,c", true="1"
   l1l2          L2 ball vs L1 ball: why L1 gives exact zeros   lambda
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
      var tr = M.Sxx + 1, dt = M.Sxx - M.Sx * M.Sx; lmax = 2 * (tr / 2 + Math.sqrt(tr * tr / 4 - dt));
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
    var ctrls = el("div", "ctrls"), sl = [];
    var T = slider("temperature T", 0.25, 4, 0.05, +attr(d, "temp", 1), function (v) { return v.toFixed(2); });
    var tr = select("true class", names.map(function (n, i) { return [String(i), n]; }), attr(d, "true", "1"));
    ctrls.appendChild(T.wrap); ctrls.appendChild(tr.wrap);
    var grid = el("div"); grid.style.cssText = "display:grid;grid-template-columns:130px 300px 110px 1fr 70px;gap:10px 18px;align-items:center;font-size:20px";
    ["class", "logit z<sub>k</sub>", "e<sup>z<sub>k</sub>/T</sup>", "probability p<sub>k</sub>", ""].forEach(function (h) { grid.appendChild(el("b", "", h)).style.cssText = "font-size:15px;color:" + MUTED; });
    var rows = names.map(function (n, i) {
      var name = grid.appendChild(el("div", "", n)); name.style.fontWeight = 700;
      var s = slider("", -4, 4, 0.1, z0[i] != null ? z0[i] : 0, function (v) { return v.toFixed(1); }); s.wrap.style.gap = "8px"; grid.appendChild(s.wrap); sl.push(s);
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
