/* =========================================================================
   Chapter 12 live demos (RAG and agents). Kept in their own file, with their own
   small helpers, so that the shared demos.js is untouched. Use
     <div class="demo" data-c12="NAME" data-…="…"></div>
   (data-c12, not data-demo, so demos.js skips these). Load ch12-data.js before
   this file for the "search" demo. Each demo draws its default state on load, so
   it also appears in the PDF.

   NAME       what it shows                                        options (data-*)
   cosdot     raw dot product vs cosine on draggable 2-D vectors   (book example: q=(1,0), p1=(0.8,0.6), p2=(1.2,1.6))
   bm25       one BM25 term score: IDF, saturation, length norm    nt, f, len (|d| / avg), k1, b
   search     BM25 / dense / RRF / rerank on the 69 handbook        q (question id, e.g. q01)
              questions; the chunk with the evidence is green
   mask       constrained decoding: −∞ on tokens that can't         mask ("1" starts masked)
              continue the JSON, then softmax
   compound   p^n, retries r and the share of failures detected    p, n, r, det
   passk      pass@k and pass^k: unbiased estimators vs plug-in    n, c, k
   ========================================================================= */
(function () {
  "use strict";
  var PINK = "#E0006C", NAVY = "#1A2B4C", BLUE = "#6B83AC", MUTED = "#5F6368", LINE = "#E3E6EA",
      GREEN = "#34A853", GREENSOFT = "#C6F6D5", PINKSOFT = "rgba(224,0,108,.12)";
  var FONT = '"Sarabun", "Helvetica Neue", Arial, sans-serif';
  var DPR = Math.max(2, window.devicePixelRatio || 1);

  function el(tag, cls, html) { var e = document.createElement(tag); if (cls) e.className = cls; if (html != null) e.innerHTML = html; return e; }
  function attr(d, k, def) { var v = d.getAttribute("data-" + k); return v == null ? def : v; }
  function canvas(w, h) {
    var c = el("canvas"); c.width = w * DPR; c.height = h * DPR; c.style.width = w + "px"; c.style.height = h + "px";
    var ctx = c.getContext("2d"); ctx.scale(DPR, DPR); c._w = w; c._h = h; return { cv: c, ctx: ctx };
  }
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
  function readout(rows) {
    var d = el("div", "read"), s = {};
    rows.forEach(function (r) { d.appendChild(el("b", "", r[0])); s[r[1]] = d.appendChild(el("span")); });
    return { el: d, s: s };
  }
  function f2(v) { return v.toFixed(2); }
  function f3(v) { return v.toFixed(3); }
  function rankIdx(scores) { // decreasing score, ties by index (= numpy lexsort in ch12_common.rank)
    return scores.map(function (s, i) { return i; }).sort(function (a, b) { return scores[b] - scores[a] || a - b; });
  }
  function arrow(ctx, x0, y0, x1, y1, color, width, dash) {
    var a = Math.atan2(y1 - y0, x1 - x0), h = 12;
    ctx.save(); ctx.strokeStyle = color; ctx.fillStyle = color; ctx.lineWidth = width || 3; if (dash) ctx.setLineDash(dash);
    ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1 - h * 0.7 * Math.cos(a), y1 - h * 0.7 * Math.sin(a)); ctx.stroke();
    ctx.setLineDash([]); ctx.beginPath(); ctx.moveTo(x1, y1);
    ctx.lineTo(x1 - h * Math.cos(a - 0.4), y1 - h * Math.sin(a - 0.4)); ctx.lineTo(x1 - h * Math.cos(a + 0.4), y1 - h * Math.sin(a + 0.4));
    ctx.closePath(); ctx.fill(); ctx.restore();
  }
  // simple axes on a box: X(v), Y(v)
  function axes(ctx, box, xr, yr, xt, yt, xl, yl, xfmt, yfmt) {
    var X = function (v) { return box.x + (v - xr[0]) / (xr[1] - xr[0]) * box.w; };
    var Y = function (v) { return box.y + box.h - (v - yr[0]) / (yr[1] - yr[0]) * box.h; };
    ctx.save(); ctx.strokeStyle = LINE; ctx.lineWidth = 1;
    yt.forEach(function (t) { ctx.beginPath(); ctx.moveTo(box.x, Y(t)); ctx.lineTo(box.x + box.w, Y(t)); ctx.stroke(); });
    ctx.strokeStyle = MUTED; ctx.lineWidth = 1.2; ctx.beginPath(); ctx.moveTo(box.x, box.y); ctx.lineTo(box.x, box.y + box.h); ctx.lineTo(box.x + box.w, box.y + box.h); ctx.stroke();
    ctx.fillStyle = MUTED; ctx.font = "13px " + FONT; ctx.textAlign = "center"; ctx.textBaseline = "top";
    xt.forEach(function (t) { ctx.fillText(xfmt ? xfmt(t) : t, X(t), box.y + box.h + 6); });
    ctx.textAlign = "right"; ctx.textBaseline = "middle";
    yt.forEach(function (t) { ctx.fillText(yfmt ? yfmt(t) : t, box.x - 7, Y(t)); });
    ctx.font = "600 14px " + FONT; ctx.textAlign = "center"; ctx.textBaseline = "top";
    if (xl) ctx.fillText(xl, box.x + box.w / 2, box.y + box.h + 24);
    if (yl) { ctx.save(); ctx.translate(box.x - 44, box.y + box.h / 2); ctx.rotate(-Math.PI / 2); ctx.textBaseline = "bottom"; ctx.fillText(yl, 0, 0); ctx.restore(); }
    ctx.restore();
    return { X: X, Y: Y };
  }
  function polyline(ctx, pts, color, width, dash) {
    ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = width || 2.5; if (dash) ctx.setLineDash(dash);
    ctx.beginPath(); pts.forEach(function (p, i) { if (i) ctx.lineTo(p[0], p[1]); else ctx.moveTo(p[0], p[1]); }); ctx.stroke(); ctx.restore();
  }

  var builders = {};

  /* ---------------- cosdot: dot product vs cosine ---------------- */
  builders.cosdot = function (d) {
    var W = 520, H = 440, S = 150, O = { x: 90, y: 360 };
    var c = canvas(W, H), ctx = c.ctx;
    var v = { q: [1, 0], p1: [0.8, 0.6], p2: [1.2, 1.6] };
    var norm = false, drag = null;
    var bNorm = button("Normalise to length 1"), bReset = button("Book example");
    var ro = readout([["q · p₁", "d1"], ["q · p₂", "d2"], ["cos(q, p₁)", "c1"], ["cos(q, p₂)", "c2"], ["dot ranks first", "rd"], ["cosine ranks first", "rc"]]);
    var say = el("div", "hint");
    var side = el("div", "side"); side.appendChild(ro.el); side.appendChild(say);
    var body = el("div", "demo-body"); body.appendChild(c.cv); body.appendChild(side);
    var ctr = el("div", "ctrls"); ctr.appendChild(bNorm); ctr.appendChild(bReset);
    ctr.appendChild(el("span", "hint", "Drag the tips of q, p₁ and p₂."));
    d.appendChild(body); d.appendChild(ctr);
    var P = function (a) { return [O.x + a[0] * S, O.y - a[1] * S]; };
    var len = function (a) { return Math.hypot(a[0], a[1]); };
    var dot = function (a, b) { return a[0] * b[0] + a[1] * b[1]; };
    var shown = function (k) { var a = v[k]; if (!norm) return a; var l = len(a) || 1; return [a[0] / l, a[1] / l]; };
    function draw() {
      ctx.clearRect(0, 0, W, H);
      ctx.strokeStyle = LINE; ctx.lineWidth = 1;
      for (var g = -0.5; g <= 2.5; g += 0.5) {
        ctx.beginPath(); ctx.moveTo(O.x + g * S, 20); ctx.lineTo(O.x + g * S, H - 20); ctx.stroke();
        ctx.beginPath(); ctx.moveTo(20, O.y - g * S); ctx.lineTo(W - 20, O.y - g * S); ctx.stroke();
      }
      ctx.strokeStyle = MUTED; ctx.beginPath(); ctx.moveTo(20, O.y); ctx.lineTo(W - 20, O.y); ctx.moveTo(O.x, 20); ctx.lineTo(O.x, H - 20); ctx.stroke();
      ctx.save(); ctx.setLineDash([5, 5]); ctx.strokeStyle = BLUE; ctx.beginPath(); ctx.arc(O.x, O.y, S, 0, 2 * Math.PI); ctx.stroke(); ctx.restore();
      ctx.fillStyle = MUTED; ctx.font = "13px " + FONT; ctx.fillText("unit circle", O.x + S * 0.72 + 6, O.y - S * 0.72 - 6);
      [["p2", BLUE, "p₂"], ["p1", NAVY, "p₁"], ["q", PINK, "q"]].forEach(function (k) {
        var a = shown(k[0]), t = P(a);
        if (norm) { var raw = P(v[k[0]]); ctx.save(); ctx.globalAlpha = .25; arrow(ctx, O.x, O.y, raw[0], raw[1], k[1], 2, [4, 4]); ctx.restore(); }
        arrow(ctx, O.x, O.y, t[0], t[1], k[1], 3.5);
        ctx.beginPath(); ctx.arc(t[0], t[1], 7, 0, 2 * Math.PI); ctx.fillStyle = "#fff"; ctx.fill(); ctx.strokeStyle = k[1]; ctx.lineWidth = 2.5; ctx.stroke();
        ctx.fillStyle = k[1]; ctx.font = "italic 700 22px " + FONT; ctx.fillText(k[2], t[0] + 10, t[1] - 10);
      });
      var q = shown("q"), p1 = shown("p1"), p2 = shown("p2");
      var d1 = dot(q, p1), d2 = dot(q, p2);
      var c1 = dot(v.q, v.p1) / (len(v.q) * len(v.p1)), c2 = dot(v.q, v.p2) / (len(v.q) * len(v.p2));
      ro.s.d1.textContent = f3(d1); ro.s.d2.textContent = f3(d2);
      ro.s.c1.textContent = f3(c1); ro.s.c2.textContent = f3(c2);
      var rd = d1 >= d2 ? "p₁" : "p₂", rc = c1 >= c2 ? "p₁" : "p₂";
      ro.s.rd.textContent = rd; ro.s.rc.textContent = rc;
      ro.s.rd.className = rd === rc ? "good" : "bad";
      say.innerHTML = norm ? "All vectors have length 1, so the dot product <b>is</b> the cosine: only directions matter."
        : (rd === rc ? "Both scores agree here." : "They disagree: " + rd + " wins the dot product with its <b>length</b>, not its direction.")
        + "<br>‖q‖ = " + f2(len(v.q)) + ", ‖p₁‖ = " + f2(len(v.p1)) + ", ‖p₂‖ = " + f2(len(v.p2));
      bNorm.classList.toggle("on", norm);
    }
    c.cv.addEventListener("pointerdown", function (e) {
      var m = pointer(c.cv, e), best = null, bd = 22;
      ["q", "p1", "p2"].forEach(function (k) { var t = P(shown(k)); var dd = Math.hypot(t[0] - m.x, t[1] - m.y); if (dd < bd) { bd = dd; best = k; } });
      if (best) { drag = best; c.cv.setPointerCapture(e.pointerId); e.preventDefault(); }
    });
    c.cv.addEventListener("pointermove", function (e) {
      if (!drag) return; var m = pointer(c.cv, e);
      var a = [(m.x - O.x) / S, (O.y - m.y) / S];
      if (Math.hypot(a[0], a[1]) < 0.15) return;
      if (norm) { var l = len(v[drag]); var u = Math.hypot(a[0], a[1]); a = [a[0] / u * l, a[1] / u * l]; }
      v[drag] = [Math.round(a[0] * 20) / 20, Math.round(a[1] * 20) / 20]; draw();
    });
    c.cv.addEventListener("pointerup", function () { drag = null; });
    bNorm.addEventListener("click", function () { norm = !norm; draw(); });
    bReset.addEventListener("click", function () { v = { q: [1, 0], p1: [0.8, 0.6], p2: [1.2, 1.6] }; norm = false; draw(); });
    draw(); return draw;
  };

  /* ---------------- bm25: one term's score ---------------- */
  builders.bm25 = function (d) {
    var W = 520, H = 360, N = 65;
    var c = canvas(W, H), ctx = c.ctx;
    var sN = slider("n_t (chunks with t)", 1, 60, 1, +attr(d, "nt", 2));
    var sF = slider("f(t, d)", 0, 10, 1, +attr(d, "f", 1));
    var sL = slider("|d| / avg", 0.25, 3, 0.25, +attr(d, "len", 1), f2);
    var sK = slider("k₁", 0, 3, 0.1, +attr(d, "k1", 1.5), function (v) { return v.toFixed(1); });
    var sB = slider("b", 0, 1, 0.05, +attr(d, "b", 0.75), f2);
    var ro = readout([["IDF(t)", "idf"], ["tf factor", "tf"], ["term score", "sc"], ["ceiling IDF·(k₁+1)", "cap"]]);
    var say = el("div", "hint");
    var side = el("div", "side"); [sN, sF, sL, sK, sB].forEach(function (s) { side.appendChild(s.wrap); }); side.appendChild(ro.el); side.appendChild(say);
    var body = el("div", "demo-body"); body.appendChild(c.cv); body.appendChild(side); d.appendChild(body);
    function tf(f, L, k1, b) { return f * (k1 + 1) / (f + k1 * (1 - b + b * L)); }
    function draw() {
      var nt = +sN.input.value, f = +sF.input.value, L = +sL.input.value, k1 = +sK.input.value, b = +sB.input.value;
      var idf = Math.log(1 + (N - nt + 0.5) / (nt + 0.5));
      ctx.clearRect(0, 0, W, H);
      var box = { x: 70, y: 20, w: W - 100, h: H - 80 };
      var A = axes(ctx, box, [0, 10], [0, 3], [0, 2, 4, 6, 8, 10], [0, 1, 2, 3], "count f(t, d) in the chunk", "tf factor");
      // ceiling
      polyline(ctx, [[A.X(0), A.Y(k1 + 1)], [A.X(10), A.Y(k1 + 1)]], MUTED, 1.5, [6, 5]);
      ctx.fillStyle = MUTED; ctx.font = "13px " + FONT; ctx.textAlign = "right"; ctx.fillText("ceiling k₁ + 1", A.X(10), A.Y(k1 + 1) - 6);
      // raw count (no saturation) for contrast, scaled to match slope at 0 is not meaningful: show f itself
      polyline(ctx, [[A.X(0), A.Y(0)], [A.X(3), A.Y(3)]], LINE, 2, [3, 4]);
      ctx.fillStyle = MUTED; ctx.textAlign = "left"; ctx.fillText("raw count f", A.X(2.2) + 6, A.Y(2.6));
      [[1, BLUE, "|d| = avg"], [L, PINK, "this chunk"]].forEach(function (s, j) {
        var pts = []; for (var x = 0; x <= 10.001; x += 0.1) pts.push([A.X(x), A.Y(tf(x, s[0], k1, b))]);
        if (j === 0 && Math.abs(L - 1) < 1e-9) return;
        polyline(ctx, pts, s[1], j ? 3 : 2, j ? null : [7, 5]);
      });
      var y = tf(f, L, k1, b);
      ctx.beginPath(); ctx.arc(A.X(f), A.Y(y), 7, 0, 2 * Math.PI); ctx.fillStyle = PINK; ctx.fill();
      ro.s.idf.textContent = f3(idf); ro.s.tf.textContent = f3(y);
      ro.s.sc.textContent = f3(idf * y); ro.s.cap.textContent = f3(idf * (k1 + 1));
      var y2 = tf(2 * Math.max(f, 1), L, k1, b), y1 = tf(Math.max(f, 1), L, k1, b);
      say.innerHTML = "N = 65 chunks. A word in " + nt + " chunk" + (nt > 1 ? "s" : "") + " has IDF " + f2(idf) +
        ". Doubling the count from " + Math.max(f, 1) + " to " + 2 * Math.max(f, 1) + " adds <b>" + Math.round(100 * (y2 / y1 - 1)) + "%</b>, not 100%." +
        (L !== 1 ? "<br>Pink: this chunk is " + L + "× the average length" + (b > 0 ? ", so its counts are discounted." : "; b = 0 ignores length.") : "");
    }
    [sN, sF, sL, sK, sB].forEach(function (s) { s.input.addEventListener("input", draw); });
    draw(); return draw;
  };

  /* ---------------- search: four retrievers on the handbook ---------------- */
  builders.search = function (d) {
    var D = window.CH12_DATA;
    if (!D) { d.textContent = "ch12-data.js is not loaded"; return; }
    var STOP = {};
    ("a an the of to in on for and or is are be do does did i my me can could what when where which who how why will would should it its " +
     "this that with at by from as if into am was were have has any much many there their our your you").split(" ").forEach(function (w) { STOP[w] = 1; });
    function tok(t) { return (t.toLowerCase().match(/[a-z0-9]+(?:[-.][a-z0-9]+)*/g) || []).filter(function (w) { return !STOP[w]; }); }
    // BM25 index (Eq. 12.3), k1 = 1.5, b = 0.75, the non-negative IDF of ch12_common.BM25
    var docs = D.chunks.map(function (c) { var m = {}; tok(c.text).forEach(function (w) { m[w] = (m[w] || 0) + 1; }); return m; });
    var lens = docs.map(function (m) { var s = 0; for (var k in m) s += m[k]; return s; });
    var avg = lens.reduce(function (a, b) { return a + b; }, 0) / lens.length, N = docs.length, df = {};
    docs.forEach(function (m) { for (var k in m) df[k] = (df[k] || 0) + 1; });
    function bm25(q) {
      var s = new Array(N).fill(0);
      tok(q).forEach(function (t) {
        if (!df[t]) return;
        var idf = Math.log(1 + (N - df[t] + 0.5) / (df[t] + 0.5));
        for (var i = 0; i < N; i++) { var f = docs[i][t] || 0; s[i] += idf * f * 2.5 / (f + 1.5 * (0.25 + 0.75 * lens[i] / avg)); }
      });
      return s;
    }
    function rrf(lists) {
      var s = new Array(N).fill(0);
      lists.forEach(function (r) { r.forEach(function (i, p) { s[i] += 1 / (60 + p + 1); }); });
      return { order: rankIdx(s), score: s };
    }
    function runAll(q) {
      var sb = bm25(q.q), rb = rankIdx(sb), rd = rankIdx(q.cos), h = rrf([rb, rd]);
      var rr = q.rr.slice().sort(function (a, b) { return b[1] - a[1]; });
      return {
        bm25: { order: rb, score: function (i) { return f2(sb[i]); } },
        dense: { order: rd, score: function (i) { return f3(q.cos[i]); } },
        hybrid: { order: h.order, score: function (i) { return h.score[i].toFixed(4); } },
        rerank: { order: rr.map(function (t) { return t[0]; }), score: (function () { var m = {}; rr.forEach(function (t) { m[t[0]] = t[1]; }); return function (i) { return f2(m[i]); }; })() }
      };
    }
    var METHODS = [["bm25", "BM25", "BM25"], ["dense", "dense (bge-small)", "dense"], ["hybrid", "hybrid (RRF)", "hybrid"], ["rerank", "+ cross-encoder", "rerank"]];
    var answerable = D.questions.filter(function (q) { return q.rel.length; });
    // aggregate recall@1/3 per method, computed live (should match the book's table)
    var agg = {};
    METHODS.forEach(function (m) { agg[m[0]] = [0, 0]; });
    answerable.forEach(function (q) {
      var R = runAll(q);
      METHODS.forEach(function (m) {
        var o = R[m[0]].order, p = o.findIndex(function (i) { return q.rel.indexOf(i) >= 0; });
        if (p === 0) agg[m[0]][0]++; if (p >= 0 && p < 3) agg[m[0]][1]++;
      });
    });

    var selW = el("label", "ctrl"); selW.appendChild(document.createTextNode("Question"));
    var sel = el("select"); sel.style.maxWidth = "640px";
    var groups = {};
    D.questions.forEach(function (q) {
      if (!groups[q.type]) { groups[q.type] = el("optgroup"); groups[q.type].label = q.type; }
      var o = el("option", "", q.id + " · " + q.q); o.value = q.id; groups[q.type].appendChild(o);
    });
    ["paraphrase", "keyword", "concept", "unanswerable"].forEach(function (t) { if (groups[t]) sel.appendChild(groups[t]); });
    sel.value = attr(d, "q", "q01"); selW.appendChild(sel);
    var ctr = el("div", "ctrls"); ctr.appendChild(selW);
    var info = el("div", "hint");
    var grid = el("div"); grid.style.cssText = "display:grid;grid-template-columns:repeat(4,1fr);gap:12px";
    var text = el("div"); text.style.cssText = "font-size:15px;line-height:1.4;background:var(--surface);border:1px solid var(--line);border-radius:10px;padding:8px 12px;min-height:64px";
    d.appendChild(ctr); d.appendChild(info); d.appendChild(grid); d.appendChild(text);
    var picked = null;
    function showChunk(i, q) {
      picked = i;
      var c = D.chunks[i], t = c.text.replace(/&/g, "&amp;").replace(/</g, "&lt;");
      if (q.ev) { var k = t.toLowerCase().indexOf(q.ev.toLowerCase()); if (k >= 0) t = t.slice(0, k) + '<mark style="background:#C6F6D5">' + t.slice(k, k + q.ev.length) + "</mark>" + t.slice(k + q.ev.length); }
      text.innerHTML = "<b>[" + c.id + "]</b> " + t;
    }
    function draw() {
      var q = D.questions.find(function (x) { return x.id === sel.value; }), R = runAll(q);
      grid.innerHTML = "";
      METHODS.forEach(function (m) {
        var o = R[m[0]].order, col = el("div");
        var p = o.findIndex(function (i) { return q.rel.indexOf(i) >= 0; });
        var head = el("div", "", "<b>" + m[1] + "</b><br><span class='small muted'>" +
          (q.rel.length ? (p >= 0 ? "evidence at rank <b style='color:" + (p < 3 ? "#1E7B3C" : PINK) + "'>" + (p + 1) + "</b>" : "evidence not in top 20") : "no evidence exists") + "</span>");
        head.style.cssText = "font-size:16px;margin-bottom:4px"; col.appendChild(head);
        o.slice(0, 5).forEach(function (i, r) {
          var rel = q.rel.indexOf(i) >= 0;
          var b = el("div", "", "<span style='color:var(--muted)'>" + (r + 1) + ".</span> <b>" + D.chunks[i].id + "</b> <span style='float:right;font-family:var(--mono);font-size:13px'>" + R[m[0]].score(i) + "</span>");
          b.style.cssText = "font-size:15px;padding:3px 8px;margin:2px 0;border-radius:6px;cursor:pointer;border:1px solid " + (rel ? "#34A853" : "var(--line)") + ";background:" + (rel ? "#C6F6D5" : "var(--surface)");
          b.addEventListener("click", function () { showChunk(i, q); });
          col.appendChild(b);
        });
        grid.appendChild(col);
      });
      info.innerHTML = "Type: <b>" + q.type + "</b>" + (q.ev ? " · evidence string: “" + q.ev + "”" : " · the handbook doesn't answer it: every retriever still returns 5 chunks") +
        "<br>Over all 61 answerable questions, recall@1 / recall@3: " + METHODS.map(function (m) { return m[2] + " " + f2(agg[m[0]][0] / 61) + " / " + f2(agg[m[0]][1] / 61); }).join(" · ");
      showChunk(q.rel.length ? q.rel[0] : R.rerank.order[0], q);
    }
    sel.addEventListener("change", draw);
    sel.addEventListener("keydown", function (e) { e.stopPropagation(); });
    draw(); return draw;
  };

  /* ---------------- mask: constrained decoding ---------------- */
  builders.mask = function (d) {
    var TOK = [["search", 1.6, 1], ["get", 0.4, 1], ["calc", 1.1, 1], ["The", 2.2, 0], ["I", 1.4, 0], ["{", -0.3, 0], ["\\n", 0.2, 0]];
    var W = 520, H = 330, c = canvas(W, H), ctx = c.ctx;
    var masked = attr(d, "mask", "0") === "1";
    var b = button("Mask tokens that can't continue the JSON");
    var ro = readout([["P(valid tool name)", "pv"], ["most likely token", "top"]]);
    var say = el("div", "hint");
    var pre = el("div", "", '<code style="font-size:17px">&lt;tool_call&gt;{"name": "<span style="color:#E0006C">▮</span></code>');
    var side = el("div", "side"); side.appendChild(pre); side.appendChild(b); side.appendChild(ro.el); side.appendChild(say);
    var body = el("div", "demo-body"); body.appendChild(c.cv); body.appendChild(side); d.appendChild(body);
    function draw() {
      var z = TOK.map(function (t) { return masked && !t[2] ? -Infinity : t[1]; });
      var mx = Math.max.apply(null, z), e = z.map(function (v) { return v === -Infinity ? 0 : Math.exp(v - mx); });
      var s = e.reduce(function (a, b) { return a + b; }, 0), p = e.map(function (v) { return v / s; });
      ctx.clearRect(0, 0, W, H);
      var x0 = 110, bw = W - x0 - 80, rh = 40;
      ctx.font = "600 16px " + FONT;
      TOK.forEach(function (t, i) {
        var y = 16 + i * rh;
        ctx.fillStyle = t[2] ? NAVY : MUTED; ctx.textAlign = "right"; ctx.textBaseline = "middle";
        ctx.fillText('"' + t[0] + '"', x0 - 12, y + 14);
        ctx.fillStyle = "#F3F4F6"; ctx.fillRect(x0, y + 2, bw, 24);
        ctx.fillStyle = t[2] ? PINK : (masked ? LINE : BLUE); ctx.fillRect(x0, y + 2, bw * p[i], 24);
        ctx.fillStyle = MUTED; ctx.textAlign = "left"; ctx.font = "14px " + FONT;
        ctx.fillText(z[i] === -Infinity ? "z = −∞  → 0" : "z = " + t[1].toFixed(1) + "  → " + p[i].toFixed(2), Math.min(x0 + bw * p[i] + 8, W - 110), y + 14);
        ctx.font = "600 16px " + FONT;
      });
      ctx.fillStyle = MUTED; ctx.font = "13px " + FONT; ctx.textAlign = "left";
      ctx.fillText("pink: first tokens of the three tool names; grey/blue: anything else", x0 - 100, H - 12);
      var pv = p[0] + p[1] + p[2], top = TOK[p.indexOf(Math.max.apply(null, p))][0];
      ro.s.pv.textContent = pv.toFixed(2); ro.s.top.textContent = '"' + top + '"';
      ro.s.pv.className = pv > 0.999 ? "good" : "bad";
      say.innerHTML = masked ? "Logits of invalid tokens are set to −∞ <b>before</b> the softmax (Ch 8's mask): the output parses by construction. It still doesn't make the <b>choice</b> right."
        : "Unconstrained, the model may start prose (“The…”) instead of a tool name: " + Math.round(100 * (1 - pv)) + "% of the mass is on tokens that break the format.";
      b.classList.toggle("on", masked);
    }
    b.addEventListener("click", function () { masked = !masked; draw(); });
    draw(); return draw;
  };

  /* ---------------- compound: p^n and retries ---------------- */
  builders.compound = function (d) {
    var W = 560, H = 360, c = canvas(W, H), ctx = c.ctx;
    var sP = slider("p per step", 0.5, 0.999, 0.001, +attr(d, "p", 0.9), f3);
    var sN = slider("steps n", 1, 30, 1, +attr(d, "n", 5));
    var sR = slider("attempts r", 1, 4, 1, +attr(d, "r", 2));
    var sD = slider("failures detected", 0, 1, 0.05, +attr(d, "det", 1), function (v) { return Math.round(v * 100) + "%"; });
    var ro = readout([["task, no retry pⁿ", "a"], ["step with retries", "ps"], ["task with retries", "b"]]);
    var say = el("div", "hint");
    var side = el("div", "side"); [sP, sN, sR, sD].forEach(function (s) { side.appendChild(s.wrap); }); side.appendChild(ro.el); side.appendChild(say);
    var body = el("div", "demo-body"); body.appendChild(c.cv); body.appendChild(side); d.appendChild(body);
    // a step: success p; a detected failure (prob (1-p)·det) is retried, up to r attempts in all
    function step(p, r, det) { var q = (1 - p) * det, s = 0; for (var i = 0; i < r; i++) s += p * Math.pow(q, i); return s; }
    function draw() {
      var p = +sP.input.value, n = +sN.input.value, r = +sR.input.value, det = +sD.input.value, ps = step(p, r, det);
      ctx.clearRect(0, 0, W, H);
      var box = { x: 70, y: 20, w: W - 100, h: H - 80 };
      var A = axes(ctx, box, [1, 30], [0, 1], [1, 5, 10, 15, 20, 25, 30], [0, 0.25, 0.5, 0.75, 1], "steps n", "task success");
      var a = [], b = [];
      for (var k = 1; k <= 30; k++) { a.push([A.X(k), A.Y(Math.pow(p, k))]); b.push([A.X(k), A.Y(Math.pow(ps, k))]); }
      polyline(ctx, a, NAVY, 3); if (r > 1 && det > 0) polyline(ctx, b, PINK, 3, [8, 5]);
      ctx.save(); ctx.strokeStyle = MUTED; ctx.setLineDash([3, 4]); ctx.beginPath(); ctx.moveTo(A.X(n), A.Y(0)); ctx.lineTo(A.X(n), A.Y(1)); ctx.stroke(); ctx.restore();
      [[Math.pow(p, n), NAVY], [Math.pow(ps, n), PINK]].forEach(function (t, j) { if (j && !(r > 1 && det > 0)) return; ctx.beginPath(); ctx.arc(A.X(n), A.Y(t[0]), 6, 0, 2 * Math.PI); ctx.fillStyle = t[1]; ctx.fill(); });
      ctx.font = "600 14px " + FONT; ctx.textAlign = "left";
      ctx.fillStyle = NAVY; ctx.fillText("pⁿ", A.X(30) - 30, A.Y(Math.pow(p, 30)) - 10);
      if (r > 1 && det > 0) { ctx.fillStyle = PINK; ctx.fillText("with retries", A.X(30) - 90, A.Y(Math.pow(ps, 30)) - 10); }
      ro.s.a.textContent = f3(Math.pow(p, n)); ro.s.ps.textContent = f3(ps); ro.s.b.textContent = f3(Math.pow(ps, n));
      say.innerHTML = det < 1 && r > 1 ? "Only " + Math.round(det * 100) + "% of failures are noticed; the rest are <b>silent</b> and can't be retried. Validation is what raises this share."
        : (r > 1 ? "With every failure detected, a step fails only if all " + r + " attempts fail: 1 − (1 − p)<sup>r</sup>." : "No retries: every step must work first time.");
    }
    [sP, sN, sR, sD].forEach(function (s) { s.input.addEventListener("input", draw); });
    draw(); return draw;
  };

  /* ---------------- passk: unbiased estimators ---------------- */
  builders.passk = function (d) {
    var W = 560, H = 360, c = canvas(W, H), ctx = c.ctx;
    var sN = slider("runs n", 1, 20, 1, +attr(d, "n", 10));
    var sC = slider("successes c", 0, 20, 1, +attr(d, "c", 3));
    var sK = slider("k", 1, 20, 1, +attr(d, "k", 5));
    var ro = readout([["pass@k (unbiased)", "pa"], ["plug-in 1 − (1 − ĉ)ᵏ", "pa2"], ["passᵏ (unbiased)", "pk"], ["plug-in ĉᵏ", "pk2"]]);
    var say = el("div", "hint");
    var side = el("div", "side"); [sN, sC, sK].forEach(function (s) { side.appendChild(s.wrap); }); side.appendChild(ro.el); side.appendChild(say);
    var body = el("div", "demo-body"); body.appendChild(c.cv); body.appendChild(side); d.appendChild(body);
    function binom(n, k) { if (k < 0 || k > n) return 0; var r = 1; for (var i = 1; i <= k; i++) r = r * (n - k + i) / i; return r; }
    function at(n, c, k) { return 1 - binom(n - c, k) / binom(n, k); }
    function pow(n, c, k) { return binom(c, k) / binom(n, k); }
    function draw() {
      var n = +sN.input.value;
      sC.input.max = n; sK.input.max = n;
      if (+sC.input.value > n) sC.input.value = n; if (+sK.input.value > n) sK.input.value = n;
      sC.refresh(); sK.refresh();
      var cc = +sC.input.value, k = +sK.input.value, ph = cc / n;
      ctx.clearRect(0, 0, W, H);
      var box = { x: 70, y: 20, w: W - 100, h: H - 80 };
      var A = axes(ctx, box, [1, Math.max(n, 2)], [0, 1], n <= 10 ? Array.from({ length: n }, function (_, i) { return i + 1; }) : [1, 5, 10, 15, 20].filter(function (t) { return t <= n; }), [0, 0.25, 0.5, 0.75, 1], "k", "probability");
      var L = [[function (j) { return at(n, cc, j); }, PINK, null], [function (j) { return 1 - Math.pow(1 - ph, j); }, PINK, [5, 5]],
               [function (j) { return pow(n, cc, j); }, NAVY, null], [function (j) { return Math.pow(ph, j); }, NAVY, [5, 5]]];
      L.forEach(function (l) { var pts = []; for (var j = 1; j <= n; j++) pts.push([A.X(j), A.Y(l[0](j))]); polyline(ctx, pts, l[1], l[2] ? 2 : 3, l[2]); });
      [[at(n, cc, k), PINK], [pow(n, cc, k), NAVY]].forEach(function (t) { ctx.beginPath(); ctx.arc(A.X(k), A.Y(t[0]), 6, 0, 2 * Math.PI); ctx.fillStyle = t[1]; ctx.fill(); });
      ctx.font = "600 14px " + FONT; ctx.textAlign = "left";
      ctx.fillStyle = PINK; ctx.fillText("pass@k ↑", A.X(1) + 8, A.Y(Math.min(0.97, at(n, cc, Math.min(n, 2)))) - 4);
      ctx.fillStyle = NAVY; ctx.fillText("passᵏ ↓", A.X(1) + 8, A.Y(Math.max(0.04, pow(n, cc, Math.min(n, 2)))) + 18);
      ctx.fillStyle = MUTED; ctx.font = "13px " + FONT; ctx.fillText("solid: unbiased · dashed: plug-in ĉ = c/n", box.x + 6, H - 10);
      ro.s.pa.textContent = f3(at(n, cc, k)); ro.s.pa2.textContent = f3(1 - Math.pow(1 - ph, k));
      ro.s.pk.textContent = f3(pow(n, cc, k)); ro.s.pk2.textContent = f3(Math.pow(ph, k));
      say.innerHTML = "Same runs, opposite questions: keep <b>any</b> success (pass@k, a checker picks it) or need <b>every</b> attempt to succeed (passᵏ, each attempt is a real user)." +
        (cc < k && cc > 0 ? "<br>c &lt; k: no k runs were all successes, so passᵏ = 0." : "");
    }
    [sN, sC, sK].forEach(function (s) { s.input.addEventListener("input", draw); });
    draw(); return draw;
  };

  var redraws = [];
  document.querySelectorAll(".demo[data-c12]").forEach(function (d) {
    var b = builders[d.getAttribute("data-c12")];
    if (!b) { d.textContent = "Unknown demo: " + d.getAttribute("data-c12"); return; }
    try { var r = b(d); if (r) redraws.push(r); } catch (err) { d.textContent = "Demo error: " + err.message; }
  });
  if (document.fonts && document.fonts.ready) document.fonts.ready.then(function () { redraws.forEach(function (r) { r(); }); });
})();
