/* =========================================================================
   Chapter 10 demos (pre-training, LLMs, CLIP). Self-contained: this file does not
   touch demos.js. Use  <div class="demo" data-c10="NAME" data-…></div>  (data-c10,
   not data-demo, so demos.js ignores these). Load after demos.js, before slides.js.
   Every demo draws its default state on load, so it also appears in the PDF.
   The "real" numbers come from mybook/shared/code/_cache/ch10_*.json
   (ch10_lm.py, ch10_clip_waste.py), as printed in the book.

   NAME      what it shows                                            options (data-*)
   nll       per-word −ln p, NLL and perplexity of "The midterm is    src (example | gpt2 | gpt2ctx | qwen | qwenctx)
             on Friday" for the worked example and real models
   size      parameters, memory to run / fine-tune, KV cache, GPUs    preset (gpt2 | gpt3 | llama8b | qwen15)
   temp      temperature + top-p: toy logits or Qwen2.5-1.5B's real   mode (toy | real), tau, p
             next-token distribution; draws samples
   sft       the SFT loss mask on one chat-template example           syl (syllabus tokens in the prompt)
   lora      LoRA: W0 frozen, B·A trained; parameter counts           target (one | qv | all | distil), r
   infonce   InfoNCE on a 3×3 batch: softmax per row, gradient,       tau
             hard negatives, symmetric CLIP loss
   clip      zero-shot CLIP on one TrashNet photo (real cosines)      scale (1/τ)
   ========================================================================= */
(function () {
  "use strict";
  var PINK = "#E0006C", NAVY = "#1A2B4C", BLUE = "#6B83AC", MUTED = "#5F6368", LINE = "#E3E6EA",
      GREEN = "#34A853", YELLOW = "#E9C46A", GRAY = "#BDC1C6";
  var FONT = '"Sarabun", "Helvetica Neue", Arial, sans-serif';
  var DPR = Math.max(2, window.devicePixelRatio || 1);

  function el(tag, cls, html) { var e = document.createElement(tag); if (cls) e.className = cls; if (html != null) e.innerHTML = html; return e; }
  function attr(d, k, def) { var v = d.getAttribute("data-" + k); return v == null ? def : v; }
  function canvas(w, h) {
    var c = el("canvas"); c.width = w * DPR; c.height = h * DPR; c.style.width = w + "px"; c.style.height = h + "px";
    var ctx = c.getContext("2d"); ctx.scale(DPR, DPR); return { cv: c, ctx: ctx };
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
  function readout(rows) {
    var d = el("div", "read"), spans = {};
    rows.forEach(function (r) { d.appendChild(el("b", "", r[0])); spans[r[1]] = d.appendChild(el("span")); });
    return { el: d, s: spans };
  }
  function sum(a) { return a.reduce(function (s, v) { return s + v; }, 0); }
  function softmax(z) { var m = Math.max.apply(null, z), e = z.map(function (v) { return Math.exp(v - m); }), S = sum(e); return e.map(function (v) { return v / S; }); }
  function f3(v) { return v.toFixed(3); }
  function big(n) { // 1234567 -> "1.23M"
    var a = Math.abs(n);
    if (a >= 1e9) return (n / 1e9).toFixed(a >= 1e11 ? 1 : 2) + "B";
    if (a >= 1e6) return (n / 1e6).toFixed(a >= 1e8 ? 0 : 1) + "M";
    if (a >= 1e3) return (n / 1e3).toFixed(1) + "K";
    return String(Math.round(n));
  }
  function comma(n) { return Math.round(n).toLocaleString("en-US"); }
  function bytes(b) { // binary units, as in the book (KiB, MiB, GiB) for caches; GB for weights
    if (b >= 1073741824) return (b / 1073741824).toFixed(b >= 1e11 ? 0 : 1) + " GiB";
    if (b >= 1048576) return (b / 1048576).toFixed(0) + " MiB";
    if (b >= 1024) return (b / 1024).toFixed(0) + " KiB";
    return b + " B";
  }
  function gb(b) { return (b / 1e9).toFixed(b >= 1e11 ? 0 : b < 1e9 ? 2 : 1) + " GB"; }
  function bar(parent, css) { var w = parent.appendChild(el("div")); w.style.cssText = "height:26px;background:var(--gray-fill);border-radius:6px;overflow:hidden;position:relative" + (css || ""); var b = w.appendChild(el("div")); b.style.cssText = "height:100%;transition:width .15s"; return b; }

  var builders = {};

  /* =====================================================================
     nll: the loss on one sentence (Sec. 10.1, worked example + Fig. 10.3)
     ===================================================================== */
  var NLL_SRC = {
    example: { name: "worked example (made-up numbers)", p: [0.10, 0.50, 0.40, 0.35] },
    gpt2:    { name: "GPT-2 small, bare sentence", p: [1.926e-5, 0.0014365, 0.015486, 0.0042352] },
    gpt2ctx: { name: "GPT-2 small, after the course line", p: [6.267e-5, 0.10087, 0.029419, 0.037849] },
    qwen:    { name: "Qwen2.5-1.5B, bare sentence", p: [3.725e-6, 0.039770, 0.14441, 0.10351] },
    qwenctx: { name: "Qwen2.5-1.5B, after the course line", p: [0.040899, 0.11675, 0.29213, 0.11470] }
  };
  builders.nll = function (d) {
    var words = ["midterm", "is", "on", "Friday"], prefix = ["The", "The midterm", "The midterm is", "The midterm is on"];
    var src = select("model", Object.keys(NLL_SRC).map(function (k) { return [k, NLL_SRC[k].name]; }), attr(d, "src", "example"));
    var bDot = button("+ full stop, p = 0.9"), dot = false;
    var ctrls = el("div", "ctrls"); ctrls.appendChild(src.wrap); ctrls.appendChild(bDot);
    var ctx = el("div", "small muted"); ctx.style.cssText = "font-size:16px;margin-top:-4px";
    var grid = el("div"); grid.style.cssText = "display:grid;grid-template-columns:250px 260px 96px 1fr 70px;gap:8px 16px;align-items:center;font-size:19px";
    ["prefix → true next word", "p(true next | prefix)", "p", "−ln p (bar: 0 to 13)", ""].forEach(function (h) { grid.appendChild(el("b", "", h)).style.cssText = "font-size:14px;color:" + MUTED; });
    var rows = [];
    function addRow(i, w, pre) {
      var lab = grid.appendChild(el("div", "", '<span style="color:' + MUTED + '">' + pre + " →</span> <b>" + w + "</b>"));
      var s = slider("", -6, 0, "any", -1, function () { return ""; }); s.wrap.style.gap = "4px"; s.out.style.display = "none"; grid.appendChild(s.wrap);
      var pv = grid.appendChild(el("div")); pv.style.cssText = "font-family:var(--mono);font-size:17px";
      var b = bar(grid); var nv = grid.appendChild(el("div")); nv.style.cssText = "font-family:var(--mono);font-weight:700;font-size:17px";
      var r = { lab: lab, s: s, pv: pv, b: b, nv: nv, cells: [lab, s.wrap, pv, b.parentNode, nv] };
      s.input.addEventListener("input", draw); rows[i] = r; return r;
    }
    words.forEach(function (w, i) { addRow(i, w, prefix[i]); });
    addRow(4, ".", "… Friday");
    var ro = readout([["average loss L = −(1/T) Σ ln p", "L"], ["perplexity e<sup>L</sup>", "ppl"], ["total NLL of the sentence", "tot"], ["uniform guess over 50,257 tokens", "uni"]]);
    d.appendChild(ctrls); d.appendChild(ctx); d.appendChild(grid); d.appendChild(ro.el);
    function load() {
      var P = NLL_SRC[src.input.value].p;
      P.forEach(function (p, i) { rows[i].s.input.value = Math.log10(p); });
      rows[4].s.input.value = Math.log10(0.9);
      ctx.textContent = /ctx/.test(src.input.value) ? "Context given first: “Reminder for students in the deep learning course:”" :
        (src.input.value === "example" ? "Drag a slider to change one probability. The largest −ln p is where gradient descent pushes hardest." : "No context: the sentence starts the text.");
      draw();
    }
    function draw() {
      var n = dot ? 5 : 4, nl = [];
      rows.forEach(function (r, i) {
        var on = i < n; r.cells.forEach(function (c) { c.style.display = on ? "" : "none"; });
        var p = Math.pow(10, +r.s.input.value), l = -Math.log(p);
        r.pv.textContent = p >= 0.01 ? p.toFixed(3) : p.toExponential(1).replace("e-", "e−");
        r.nv.textContent = l.toFixed(3);
        r.b.style.width = Math.min(100, 100 * l / 13) + "%";
        if (on) nl.push(l);
      });
      var mx = Math.max.apply(null, nl);
      rows.forEach(function (r, i) { if (i < n) r.b.style.background = nl[i] === mx ? PINK : BLUE; });
      var L = sum(nl) / n;
      ro.s.L.textContent = f3(L) + " nats over " + n + " predictions";
      ro.s.ppl.textContent = Math.exp(L) >= 100 ? Math.exp(L).toFixed(0) : Math.exp(L).toFixed(2);
      ro.s.tot.textContent = f3(sum(nl)) + "   (probability of the sentence " + Math.exp(-sum(nl)).toExponential(2).replace("e-", "e−") + ")";
      ro.s.uni.textContent = "L = ln 50,257 = 10.825, PPL = 50,257";
    }
    src.input.addEventListener("change", load);
    bDot.addEventListener("click", function () { dot = !dot; bDot.classList.toggle("on", dot); draw(); });
    load();
    return draw;
  };

  /* =====================================================================
     size: how big is "large"? (Sec. 10.2: Eq. 10.5, the memory rule, Eq. 10.6)
     ===================================================================== */
  var SZ = {
    V: [32000, 50257, 128256, 151936], D: [512, 768, 1024, 1536, 2048, 2560, 3072, 4096, 5120, 8192, 12288],
    KV: [1, 2, 4, 8, 12, 16, 32, 64, 96], DH: [64, 128], T: [512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072],
    B: [[2, "16-bit (2 bytes)"], [1, "8-bit (1 byte)"], [0.5, "4-bit (0.5 byte)"]]
  };
  var SZ_PRE = {
    gpt2:    { name: "GPT-2 small (2019)", V: 50257, d: 768, L: 12, kv: 12, dh: 64, T: 1024, exact: 124439808 },
    gpt3:    { name: "GPT-3 175B (2020)", V: 50257, d: 12288, L: 96, kv: 96, dh: 128, T: 2048, exact: 175e9 },
    qwen15:  { name: "Qwen2.5-1.5B (2024)", V: 151936, d: 1536, L: 28, kv: 2, dh: 128, T: 32768, exact: 1543714304 },
    llama8b: { name: "Llama 3 8B (2024)", V: 128256, d: 4096, L: 32, kv: 8, dh: 128, T: 131072, exact: 8030261248 }
  };
  builders.size = function (d) {
    var pre = select("preset", Object.keys(SZ_PRE).map(function (k) { return [k, SZ_PRE[k].name]; }).concat([["custom", "custom"]]), attr(d, "preset", "llama8b"));
    var prec = select("weights", SZ.B.map(function (b) { return [String(b[0]), b[1]]; }), "2");
    var kT = function (t) { return t >= 1024 ? (t / 1024) + "K" : String(t); };
    var sV = slider("|V|", 0, 3, 1, 2, function (i) { return comma(SZ.V[i]); });
    var sD = slider("width d", 0, SZ.D.length - 1, 1, 7, function (i) { return comma(SZ.D[i]); });
    var sL = slider("blocks L", 1, 128, 1, 32);
    var sK = slider("KV heads", 0, SZ.KV.length - 1, 1, 3, function (i) { return SZ.KV[i]; });
    var sH = slider("d_head", 0, 1, 1, 1, function (i) { return SZ.DH[i]; });
    var sT = slider("tokens in context", 0, SZ.T.length - 1, 1, 8, function (i) { return kT(SZ.T[i]); });
    var c1 = el("div", "ctrls"), c2 = el("div", "ctrls"), c3 = el("div", "ctrls");
    [pre.wrap, prec.wrap, sT.wrap].forEach(function (w) { c1.appendChild(w); });
    [sV.wrap, sD.wrap, sL.wrap].forEach(function (w) { c2.appendChild(w); });
    [sK.wrap, sH.wrap].forEach(function (w) { c3.appendChild(w); });
    var cv = canvas(1100, 150);
    var ro = readout([["parameters  |V|·d + 12·L·d²", "N"], ["to run: weights (+ KV cache)", "run"], ["KV cache per token  2·L·n_kv·d_head·2 B", "kv"], ["full fine-tuning with Adam  ≈ 16 B × N", "ft"]]);
    d.appendChild(c1); d.appendChild(c2); d.appendChild(c3); d.appendChild(cv.cv); d.appendChild(ro.el);
    function idx(arr, v) { var k = arr.indexOf(v); return k < 0 ? 0 : k; }
    function load() {
      var p = SZ_PRE[pre.input.value]; if (!p) return;
      sV.input.value = idx(SZ.V, p.V); sD.input.value = idx(SZ.D, p.d); sL.input.value = p.L; sK.input.value = idx(SZ.KV, p.kv);
      sH.input.value = idx(SZ.DH, p.dh); sT.input.value = idx(SZ.T, p.T);
      [sV, sD, sL, sK, sH, sT].forEach(function (s) { s.refresh(); }); draw();
    }
    function draw() {
      var V = SZ.V[+sV.input.value], D = SZ.D[+sD.input.value], L = +sL.input.value, KV = SZ.KV[+sK.input.value],
          DH = SZ.DH[+sH.input.value], T = SZ.T[+sT.input.value], b = +prec.input.value;
      var emb = V * D, blk = 12 * L * D * D, N = emb + blk, p = SZ_PRE[pre.input.value];
      var Nm = p ? p.exact : N;   // memory from the exact count when a real model is selected
      var kvTok = 2 * L * KV * DH * 2, kvAll = kvTok * T, W = b * Nm;
      ro.s.N.innerHTML = big(N) + "  (embeddings " + big(emb) + " + blocks " + big(blk) + ")" +
        (p ? '<span style="color:' + MUTED + ';font-weight:400"> · exact count ' + big(p.exact) + " (memory below uses it)</span>" : "");
      ro.s.run.textContent = gb(W) + " + " + gb(kvAll) + " (" + bytes(kvAll) + ") of cache at " + kT(T) + " tokens = " + gb(W + kvAll);
      ro.s.kv.textContent = comma(kvTok) + " B = " + bytes(kvTok) + " per token" + (KV * DH < D ? "  (with all " + (D / DH) + " heads as KV heads: " + bytes(2 * L * (D / DH) * DH * 2) + ")" : "");
      ro.s.ft.textContent = gb(16 * Nm) + ", before activations";
      // bar: weights + cache against GPU sizes
      var c = cv.ctx; c.clearRect(0, 0, 1100, 150);
      var total = W + kvAll, maxGB = Math.max(90, total / 1e9 * 1.08), X = function (g) { return 20 + 1040 * g / maxGB; };
      c.font = "14px " + FONT; c.textBaseline = "middle";
      c.fillStyle = "#E8EAED"; c.fillRect(20, 40, 1040, 44);
      c.fillStyle = BLUE; c.fillRect(20, 40, X(W / 1e9) - 20, 44);
      c.fillStyle = PINK; c.fillRect(X(W / 1e9), 40, X(total / 1e9) - X(W / 1e9), 44);
      [[16, "16 GB (free Colab T4)"], [24, "24 GB"], [80, "80 GB (A100/H100)"]].forEach(function (g) {
        var x = X(g[0]); if (x > 1065) return;
        c.strokeStyle = NAVY; c.lineWidth = 2; c.setLineDash([5, 4]); c.beginPath(); c.moveTo(x, 30); c.lineTo(x, 96); c.stroke(); c.setLineDash([]);
        c.fillStyle = NAVY; c.textAlign = "center"; c.fillText(g[1], x, 18);
      });
      c.textAlign = "left"; c.font = "600 15px " + FONT;
      c.fillStyle = BLUE; c.fillRect(20, 118, 16, 16); c.fillStyle = MUTED; c.fillText("weights " + gb(W), 42, 126);
      c.fillStyle = PINK; c.fillRect(250, 118, 16, 16); c.fillStyle = MUTED; c.fillText("KV cache " + gb(kvAll) + " (one sequence)", 272, 126);
      var fits = [16, 24, 80].filter(function (g) { return total / 1e9 <= g; });
      c.textAlign = "right"; c.fillStyle = fits.length ? "#1E7B3C" : "#EA4335";
      c.fillText(fits.length ? "fits a " + fits[0] + " GB GPU (before activations)" : "needs more than one 80 GB GPU", 1060, 126);
    }
    pre.input.addEventListener("change", load);
    [sV, sD, sL, sK, sH, sT].forEach(function (s) { s.input.addEventListener("input", function () { pre.input.value = "custom"; draw(); }); });
    prec.input.addEventListener("change", draw);
    load();
    return draw;
  };

  /* =====================================================================
     temp: temperature and top-p (Sec. 10.3, Fig. 10.6)
     ===================================================================== */
  var QWEN_T = [0.5, 0.7, 1.0, 1.5, 2.0];
  var QWEN = {
    "0.5": { n90: 5, H: 1.939, top: [["Thursday", .2578], ["Wednesday", .2131], ["Tuesday", .1932], ["Friday", .1579], ["Monday", .0786], ["␣", .0397], ["April", .0126], ["October", .0096], ["March", .0069], ["the", .0051]] },
    "0.7": { n90: 10, H: 2.363, top: [["Thursday", .2055], ["Wednesday", .1794], ["Tuesday", .1672], ["Friday", .1448], ["Monday", .0880], ["␣", .0540], ["April", .0238], ["October", .0195], ["March", .0155], ["the", .0124]] },
    "1": { n90: 21, H: 3.096, top: [["Thursday", .1466], ["Wednesday", .1332], ["Tuesday", .1269], ["Friday", .1147], ["Monday", .0809], ["␣", .0575], ["April", .0324], ["October", .0282], ["March", .0239], ["the", .0206]] },
    "1.5": { n90: 4123, H: 5.804, top: [["Thursday", .0677], ["Wednesday", .0635], ["Tuesday", .0615], ["Friday", .0575], ["Monday", .0456], ["␣", .0363], ["April", .0248], ["October", .0226], ["March", .0202], ["the", .0183]] },
    "2": { n90: 38265, H: 9.100, top: [["Thursday", .0199], ["Wednesday", .0190], ["Tuesday", .0185], ["Friday", .0176], ["Monday", .0148], ["␣", .0125], ["April", .0093], ["October", .0087], ["March", .0080], ["the", .0074]] }
  };
  builders.temp = function (d) {
    var mode = select("distribution", [["toy", "toy logits (2, 1, 0)"], ["real", "Qwen2.5-1.5B after “… The midterm is on”"]], attr(d, "mode", "toy"));
    var tauS = slider("temperature τ", 0.1, 4, 0.05, +attr(d, "tau", 1), function (v) { return v.toFixed(2); });
    var tauR = slider("temperature τ", 0, 4, 1, QWEN_T.indexOf(+attr(d, "tau", 1)) < 0 ? 2 : QWEN_T.indexOf(+attr(d, "tau", 1)), function (i) { return QWEN_T[i].toFixed(1); });
    var pS = slider("top-p", 0.5, 1, 0.01, +attr(d, "p", 0.9), function (v) { return v.toFixed(2); });
    var bSamp = button("Sample 10 tokens"), bClear = button("Clear");
    var ctrls = el("div", "ctrls"); [mode.wrap, tauS.wrap, tauR.wrap, pS.wrap, bSamp, bClear].forEach(function (w) { ctrls.appendChild(w); });
    var grid = el("div"); grid.style.cssText = "display:grid;grid-template-columns:150px 1fr 70px 90px;gap:6px 14px;align-items:center;font-size:19px";
    var ro = readout([["in the nucleus", "nuc"], ["entropy (nats)", "H"], ["samples (from the renormalised nucleus)", "samp"]]);
    d.appendChild(ctrls); d.appendChild(grid); d.appendChild(ro.el);
    var samples = [], R = 12345;
    function rand() { R = (R * 1103515245 + 12345) % 2147483648; return R / 2147483648; }
    function dist() {
      if (mode.input.value === "toy") {
        var t = +tauS.input.value, p = softmax([2, 1, 0].map(function (z) { return z / t; }));
        return { names: ["Friday", "Monday", "Tuesday"], p: p, rest: 0 };
      }
      var q = QWEN[String(QWEN_T[+tauR.input.value])], P = q.top.map(function (x) { return x[1]; });
      return { names: q.top.map(function (x) { return x[0]; }), p: P, rest: Math.max(0, 1 - sum(P)), q: q };
    }
    function nucleus(D, pp) { var c = 0, k = 0; while (k < D.p.length && c < pp - 1e-12) { c += D.p[k]; k++; } return { k: k, mass: c, done: c >= pp - 1e-12 }; }
    function draw() {
      var real = mode.input.value === "real";
      tauS.wrap.style.display = real ? "none" : ""; tauR.wrap.style.display = real ? "" : "none";
      var D = dist(), pp = +pS.input.value, nu = nucleus(D, pp);
      grid.innerHTML = "";
      ["token", "probability", "p", "cumulative"].forEach(function (h) { grid.appendChild(el("b", "", h)).style.cssText = "font-size:14px;color:" + MUTED; });
      var cum = 0;
      D.names.forEach(function (n, i) {
        cum += D.p[i]; var inN = i < nu.k;
        var lab = grid.appendChild(el("div", "", n)); lab.style.cssText = "font-weight:700;color:" + (inN ? PINK : MUTED);
        var b = bar(grid, ";height:" + (real ? 20 : 30) + "px"); b.style.width = (100 * D.p[i] / (real ? 0.3 : 1)) + "%"; b.style.background = inN ? PINK : GRAY;
        grid.appendChild(el("div", "", f3(D.p[i]))).style.cssText = "font-family:var(--mono);font-size:16px";
        grid.appendChild(el("div", "", f3(cum))).style.cssText = "font-family:var(--mono);font-size:16px;color:" + MUTED;
      });
      if (real) {
        var lab = grid.appendChild(el("div", "", "151,926 others")); lab.style.cssText = "font-style:italic;color:" + (nu.done ? MUTED : PINK);
        var b = bar(grid, ";height:20px"); b.style.width = (100 * D.rest / 0.3) + "%"; b.style.background = nu.done ? GRAY : PINK;
        if (D.rest > 0.3) b.parentNode.style.outline = "2px solid " + (nu.done ? GRAY : PINK);
        grid.appendChild(el("div", "", f3(D.rest))).style.cssText = "font-family:var(--mono);font-size:16px";
        grid.appendChild(el("div", "", "1.000")).style.cssText = "font-family:var(--mono);font-size:16px;color:" + MUTED;
      }
      var H = real ? D.q.H : -sum(D.p.map(function (v) { return v > 0 ? v * Math.log(v) : 0; }));
      ro.s.nuc.textContent = nu.done ? nu.k + " token" + (nu.k > 1 ? "s" : "") + (nu.k === 1 ? ": sampling is greedy" : "") :
        "more than 10 tokens: the top 10 hold only " + f3(nu.mass);
      if (real) ro.s.nuc.textContent += "   (measured at p = 0.9: " + comma(D.q.n90) + " tokens)";
      ro.s.H.textContent = H.toFixed(2) + (real ? "" : "   (max ln 3 = 1.10)");
      ro.s.samp.textContent = samples.length ? samples.join("  ") : "—";
    }
    function sample() {
      var D = dist(), nu = nucleus(D, +pS.input.value);
      for (var s = 0; s < 10; s++) {
        var u = rand() * (nu.done ? nu.mass : 1), c = 0, pick = null;
        for (var k = 0; k < (nu.done ? nu.k : D.p.length); k++) { c += D.p[k]; if (u < c) { pick = D.names[k]; break; } }
        samples.push(pick || "(other)");
      }
      samples = samples.slice(-20); draw();
    }
    mode.input.addEventListener("change", function () { samples = []; draw(); });
    [tauS, tauR, pS].forEach(function (s) { s.input.addEventListener("input", draw); });
    bSamp.addEventListener("click", sample); bClear.addEventListener("click", function () { samples = []; draw(); });
    draw();
    return draw;
  };

  /* =====================================================================
     sft: the SFT loss mask (Sec. 10.4, Eq. 10.8, Fig. 10.8)
     Each token carries an illustrative −ln p: prompt text is hard to predict
     (who knows what the student will ask?), answer tokens are easier.
     ===================================================================== */
  builders.sft = function (d) {
    var T = [
      ["<|im_start|>", 0.1, 0], ["system", 0.4, 0], ["\\n", 0.1, 0], ["You", 2.2, 0], [" are", 0.6, 0], [" a", 0.5, 0], [" TA", 3.1, 0], [".", 0.9, 0], ["<|im_end|>", 0.2, 0],
      ["<|im_start|>", 0.1, 0], ["user", 0.3, 0], ["\\n", 0.1, 0], ["SYL", 2.0, 0], ["When", 3.4, 0], [" is", 1.2, 0], [" the", 0.8, 0], [" midterm", 4.1, 0], ["?", 0.5, 0], ["<|im_end|>", 0.2, 0],
      ["<|im_start|>", 0.1, 0], ["assistant", 0.1, 0], ["\\n", 0.1, 0],
      ["The", 0.9, 1], [" midterm", 0.6, 1], [" is", 0.3, 1], [" on", 0.4, 1], [" Friday", 1.6, 1], [".", 0.2, 1], ["<|im_end|>", 0.3, 1]
    ];
    var ctrls = el("div", "ctrls");
    var bMask = button("Mask the prompt (m = 0)"), masked = true; bMask.classList.add("on");
    var syl = slider("syllabus pasted into the prompt", 0, 3000, 50, +attr(d, "syl", 0), function (v) { return comma(v) + " tokens"; });
    ctrls.appendChild(bMask); ctrls.appendChild(syl.wrap);
    var strip = el("div"); strip.style.cssText = "display:flex;flex-wrap:wrap;gap:5px 4px;font-family:var(--mono);font-size:16px;align-items:flex-start";
    var hint = el("p", "small muted", "Click any token to flip its m<sub>t</sub>. Top: the token; bottom: −ln p<sub>θ</sub>(x<sub>t</sub> | x<sub>&lt;t</sub>) and m<sub>t</sub>. Pink tokens count in the loss.");
    hint.style.margin = "0";
    var ro = readout([["tokens in the loss  Σ m_t", "n"], ["L_SFT = −(1/Σm) Σ m_t ln p", "L"], ["share of the loss from the answer", "share"]]);
    d.appendChild(ctrls); d.appendChild(strip); d.appendChild(hint); d.appendChild(ro.el);
    var m = T.map(function (t) { return t[2]; }), chips = [];
    T.forEach(function (t, i) {
      var c = el("div"); c.style.cssText = "display:flex;flex-direction:column;align-items:center;border-radius:6px;padding:3px 5px;cursor:pointer;border:1.5px solid " + LINE;
      var top = c.appendChild(el("div")), bot = c.appendChild(el("div")); bot.style.cssText = "font-size:12px";
      c.addEventListener("click", function () { m[i] = 1 - m[i]; draw(); });
      strip.appendChild(c); chips.push({ c: c, top: top, bot: bot });
      if (t[0] === "<|im_end|>" && i < 25) strip.appendChild(el("div")).style.cssText = "flex-basis:100%;height:0";
    });
    function draw() {
      var S = +syl.input.value, num = 0, den = 0, ans = 0;
      T.forEach(function (t, i) {
        var isSyl = t[0] === "SYL", w = isSyl ? S : 1, ch = chips[i];
        ch.c.style.display = isSyl && S === 0 ? "none" : "";
        ch.top.textContent = isSyl ? "<syllabus> … " + comma(S) + " tokens … </syllabus>" : t[0];
        ch.bot.textContent = (isSyl ? "avg " : "") + t[1].toFixed(1) + " · m=" + m[i];
        ch.c.style.background = m[i] ? "var(--chula-pink-soft)" : "var(--gray-fill)";
        ch.c.style.borderColor = m[i] ? PINK : LINE; ch.c.style.color = m[i] ? "var(--text)" : MUTED;
        if (m[i]) { num += w * t[1]; den += w; if (t[2]) ans += t[1]; }
      });
      ro.s.n.textContent = comma(den);
      ro.s.L.textContent = den ? f3(num / den) : "— (nothing to learn)";
      ro.s.share.textContent = den ? (100 * ans / num).toFixed(1) + "%" : "—";
      ro.s.share.className = den && ans / num < 0.5 ? "bad" : "good";
    }
    bMask.addEventListener("click", function () {
      masked = !masked; bMask.classList.toggle("on", masked);
      T.forEach(function (t, i) { m[i] = masked ? t[2] : 1; }); draw();
    });
    syl.input.addEventListener("input", draw);
    draw();
    return draw;
  };

  /* =====================================================================
     lora: W0 frozen, ΔW = B·A trained (Sec. 10.4, Eq. 10.9)
     ===================================================================== */
  var LORA_T = {
    one:    { name: "one 4,096 × 4,096 matrix", mats: [[4096, 4096]], layers: 1, frozen: 16777216 },
    distil: { name: "DistilBERT: W^Q, W^V of 6 layers", mats: [[768, 768], [768, 768]], layers: 6, frozen: 66362880 },
    qv:     { name: "Qwen2.5-1.5B: W^Q, W^V of 28 layers", mats: [[1536, 1536], [256, 1536]], layers: 28, frozen: 1543714304 },
    all:    { name: "Qwen2.5-1.5B: all 7 matrices, 28 layers", mats: [[1536, 1536], [256, 1536], [256, 1536], [1536, 1536], [8960, 1536], [8960, 1536], [1536, 8960]], layers: 28, frozen: 1543714304 }
  };
  var RS = [1, 2, 4, 8, 16, 32, 64, 128, 256];
  builders.lora = function (d) {
    var tg = select("adapt", Object.keys(LORA_T).map(function (k) { return [k, LORA_T[k].name]; }), attr(d, "target", "one"));
    var rS = slider("rank r", 0, RS.length - 1, 1, RS.indexOf(+attr(d, "r", 8)), function (i) { return RS[i]; });
    var aS = slider("α", 1, 64, 1, 16);
    var ctrls = el("div", "ctrls"); [tg.wrap, rS.wrap, aS.wrap].forEach(function (w) { ctrls.appendChild(w); });
    var cv = canvas(1100, 250);
    var ro = readout([["trained by LoRA  r·(d_in + d_out) per matrix", "lp"], ["share of the frozen weights", "sh"], ["scale α / r", "sc"], ["training memory: 2 B × frozen + 16 B × trained", "mem"]]);
    d.appendChild(ctrls); d.appendChild(cv.cv); d.appendChild(ro.el);
    function draw() {
      var t = LORA_T[tg.input.value], r = RS[+rS.input.value], a = +aS.input.value;
      var per = sum(t.mats.map(function (m) { return r * (m[0] + m[1]); })), tot = per * t.layers;
      ro.s.lp.textContent = comma(tot) + (t.layers > 1 ? "  (" + comma(per) + " per layer × " + t.layers + ")" : "");
      ro.s.sh.textContent = (100 * tot / t.frozen).toFixed(tot / t.frozen < 0.001 ? 3 : 2) + "% of " + comma(t.frozen);
      ro.s.sc.textContent = (a / r).toFixed(a / r < 1 ? 3 : 2) + "  (B starts at 0, so ΔW = 0 at step 0)";
      ro.s.mem.textContent = gb(2 * t.frozen + 16 * tot) + "   (full fine-tuning: " + gb(16 * t.frozen) + ")";
      // picture of the first matrix: x → W0 (frozen) and x → A → B (trained)
      var c = cv.ctx; c.clearRect(0, 0, 1100, 250);
      var m = t.mats[0], dout = m[0], din = m[1], S = 180 / Math.max(dout, din);
      var wW = din * S, hW = dout * S, thick = Math.max(3, Math.min(60, r * S * 6));
      c.font = "600 16px " + FONT; c.textAlign = "center"; c.textBaseline = "middle";
      // W0
      var x0 = 120, y0 = 30;
      c.fillStyle = "#DADCE0"; c.fillRect(x0, y0, wW, hW); c.strokeStyle = MUTED; c.strokeRect(x0, y0, wW, hW);
      c.fillStyle = NAVY; c.fillText("W₀  " + dout + " × " + din, x0 + wW / 2, y0 + hW / 2 - 10);
      c.font = "14px " + FONT; c.fillStyle = MUTED; c.fillText("frozen", x0 + wW / 2, y0 + hW / 2 + 12);
      c.font = "700 34px " + FONT; c.fillStyle = NAVY; c.fillText("+", x0 + wW + 70, y0 + hW / 2);
      c.font = "600 16px " + FONT;
      // α/r · B · A
      var xb = x0 + wW + 140;
      c.fillStyle = NAVY; c.fillText("α/r ·", xb, y0 + hW / 2);
      var bx = xb + 40;
      c.fillStyle = "rgba(224,0,108,.25)"; c.fillRect(bx, y0, thick, hW); c.strokeStyle = PINK; c.lineWidth = 2; c.strokeRect(bx, y0, thick, hW);
      c.fillStyle = PINK; c.fillText("B", bx + thick / 2, y0 + hW + 16);
      c.font = "13px " + FONT; c.fillText(dout + " × " + r, bx + thick / 2, y0 + hW + 34);
      var ax = bx + thick + 22;
      c.fillStyle = "rgba(224,0,108,.25)"; c.fillRect(ax, y0, wW, thick); c.strokeRect(ax, y0, wW, thick);
      c.font = "600 16px " + FONT; c.fillStyle = PINK; c.fillText("A   " + r + " × " + din, ax + wW / 2, y0 + thick + 18);
      // numbers
      c.textAlign = "left"; c.font = "600 17px " + FONT; c.fillStyle = MUTED;
      var tx = ax + wW + 40;
      c.fillText("this matrix:", tx, 50);
      c.fillStyle = NAVY; c.fillText(comma(dout * din) + " frozen", tx, 80);
      c.fillStyle = PINK; c.fillText(comma(r * (dout + din)) + " trained", tx, 108);
      c.fillStyle = MUTED; c.font = "15px " + FONT; c.fillText("rank(BA) ≤ r = " + r, tx, 140);
      c.fillText((100 * r * (dout + din) / (dout * din)).toFixed(2) + "% of the matrix", tx, 164);
      c.fillText("(B and A drawn thicker than to scale)", tx, 196);
    }
    tg.input.addEventListener("change", draw); rS.input.addEventListener("input", draw); aS.input.addEventListener("input", draw);
    draw();
    return draw;
  };

  /* =====================================================================
     infonce: a softmax over the batch (Sec. 10.6, worked example)
     ===================================================================== */
  builders.infonce = function (d) {
    var C0 = [[0.9, 0.2, 0.1], [0.3, 0.8, 0.2], [0.1, 0.4, 0.7]];
    var lt = slider("temperature τ", -2, 1, 0.01, Math.log10(+attr(d, "tau", 1)), function (v) { var t = Math.pow(10, v); return t >= 1 ? t.toFixed(2) : t.toPrecision(2); });
    var hn = slider("cos(photo 3, caption 2)", 0, 0.95, 0.05, 0.4, function (v) { return v.toFixed(2); });
    var dir = select("softmax over", [["row", "rows: each photo picks its caption"], ["col", "columns: each caption picks its photo"]], "row");
    var bEq = button("Untrained: all cosines equal"), eq = false;
    var c1 = el("div", "ctrls"), c2 = el("div", "ctrls"); [lt.wrap, dir.wrap].forEach(function (w) { c1.appendChild(w); }); [hn.wrap, bEq].forEach(function (w) { c2.appendChild(w); });
    var body = el("div"); body.style.cssText = "display:grid;grid-template-columns:auto auto 1fr;gap:30px;align-items:start";
    var t1 = body.appendChild(el("div")), t2 = body.appendChild(el("div")), side = body.appendChild(el("div"));
    var ro = readout([["loss per row (−ln p_ii)", "Li"], ["mean over the batch", "L"], ["symmetric CLIP loss (rows + columns) / 2", "clip"], ["photo 3: push on caption 2 vs caption 1", "hn"], ["ln N (an untrained model's loss)", "ln"]]);
    side.appendChild(ro.el);
    d.appendChild(c1); d.appendChild(c2); d.appendChild(body);
    function table(title, M, cls, fmt) {
      var h = '<p class="small muted" style="margin:0 0 4px;font-size:15px;font-weight:600">' + title + '</p><table class="mgrid sm"><tr><td></td><td class="ys">c1</td><td class="ys">c2</td><td class="ys">c3</td></tr>';
      M.forEach(function (row, i) { h += '<tr><td class="ys">p' + (i + 1) + "</td>" + row.map(function (v, j) { return '<td style="' + cls(v, i, j) + '">' + fmt(v, i, j) + "</td>"; }).join("") + "</tr>"; });
      return h + "</table>";
    }
    function draw() {
      var tau = Math.pow(10, +lt.input.value), C = C0.map(function (r) { return r.slice(); });
      C[2][1] = +hn.input.value;
      if (eq) C = [[0.5, 0.5, 0.5], [0.5, 0.5, 0.5], [0.5, 0.5, 0.5]];
      var byRow = dir.input.value === "row";
      var Pr = C.map(function (r) { return softmax(r.map(function (v) { return v / tau; })); });
      var Ct = [0, 1, 2].map(function (j) { return C.map(function (r) { return r[j]; }); });
      var Pc = Ct.map(function (col) { return softmax(col.map(function (v) { return v / tau; })); }); // Pc[j][i]
      var P = byRow ? Pr : [0, 1, 2].map(function (i) { return [0, 1, 2].map(function (j) { return Pc[j][i]; }); });
      t1.innerHTML = table("cosines (diagonal = true pairs)", C, function (v, i, j) { return i === j ? "background:var(--pastel-green)" : ""; }, function (v) { return v.toFixed(2); });
      t2.innerHTML = table("softmax " + (byRow ? "of each row" : "of each column") + " (s = cos/τ)", P, function (v, i, j) {
        return "background:" + (i === j ? "rgba(52,168,83," + (0.15 + 0.7 * v) + ")" : "rgba(224,0,108," + (0.08 + 0.8 * v) + ")");
      }, function (v) { return v >= 0.995 ? v.toFixed(3) : v < 0.001 ? v.toExponential(0) : v.toFixed(3); });
      var Lr = Pr.map(function (p, i) { return -Math.log(p[i]); }), Lc = Pc.map(function (p, j) { return -Math.log(p[j]); });
      var Li = byRow ? Lr : Lc;
      ro.s.Li.textContent = Li.map(f3).join(", ");
      ro.s.L.textContent = f3(sum(Li) / 3);
      ro.s.clip.textContent = f3((sum(Lr) / 3 + sum(Lc) / 3) / 2);
      var w1 = Pr[2][0], w2 = Pr[2][1];
      ro.s.hn.textContent = (w2 / tau).toPrecision(3) + " vs " + (w1 / tau).toPrecision(3) + "  (ratio " + (w2 / w1).toFixed(w2 / w1 >= 100 ? 0 : 2) + ")";
      ro.s.ln.textContent = f3(Math.log(3));
    }
    [lt, hn].forEach(function (s) { s.input.addEventListener("input", draw); });
    dir.input.addEventListener("change", draw);
    bEq.addEventListener("click", function () { eq = !eq; bEq.classList.toggle("on", eq); draw(); });
    draw();
    return draw;
  };

  /* =====================================================================
     clip: zero-shot on one TrashNet photo (Sec. 10.6, Fig. 10.10b; real cosines)
     ===================================================================== */
  builders.clip = function (d) {
    var cls = ["cardboard", "glass", "metal", "paper", "plastic", "trash"],
        cos = [0.20316, 0.27431, 0.23638, 0.21448, 0.30283, 0.23806];
    var sc = slider("1/τ (CLIP's learned value: 100)", 1, 100, 1, +attr(d, "scale", 100), function (v) { return v.toFixed(0); });
    var ctrls = el("div", "ctrls"); ctrls.appendChild(sc.wrap);
    var note = el("p", "small muted", "Prompts: “a photo of {class}.” · image: trashnet/plastic/plastic1.jpg (true class: plastic) · cosines from CLIP ViT-B/32");
    note.style.margin = "0";
    var grid = el("div"); grid.style.cssText = "display:grid;grid-template-columns:130px 80px 1fr 70px;gap:8px 14px;align-items:center;font-size:20px";
    var ro = readout([["prediction  argmax cos", "pred"], ["p(plastic)", "pp"]]);
    d.appendChild(ctrls); d.appendChild(note); d.appendChild(grid); d.appendChild(ro.el);
    function draw() {
      var s = +sc.input.value, p = softmax(cos.map(function (c) { return c * s; })), k = cos.indexOf(Math.max.apply(null, cos));
      grid.innerHTML = "";
      ["class", "cos", "probability", ""].forEach(function (h) { grid.appendChild(el("b", "", h)).style.cssText = "font-size:14px;color:" + MUTED; });
      cls.forEach(function (c, i) {
        grid.appendChild(el("div", "", c)).style.cssText = "font-weight:700;color:" + (i === k ? PINK : "");
        grid.appendChild(el("div", "", cos[i].toFixed(3))).style.cssText = "font-family:var(--mono);font-size:17px";
        var b = bar(grid); b.style.width = (100 * p[i]) + "%"; b.style.background = i === k ? PINK : BLUE;
        grid.appendChild(el("div", "", f3(p[i]))).style.cssText = "font-family:var(--mono);font-weight:700;font-size:17px";
      });
      ro.s.pred.textContent = cls[k] + " (correct), whatever the temperature";
      ro.s.pp.textContent = f3(p[4]);
    }
    sc.input.addEventListener("input", draw);
    draw();
    return draw;
  };

  /* ---------------- build every Chapter 10 demo on the page ---------------- */
  var redraws = [];
  document.querySelectorAll(".demo[data-c10]").forEach(function (d) {
    var b = builders[d.getAttribute("data-c10")];
    if (!b) { d.textContent = "Unknown demo: " + d.getAttribute("data-c10"); return; }
    try { var r = b(d); if (r) redraws.push(r); } catch (err) { d.textContent = "Demo error: " + err.message; }
  });
  if (document.fonts && document.fonts.ready) document.fonts.ready.then(function () { redraws.forEach(function (r) { r(); }); });
})();
