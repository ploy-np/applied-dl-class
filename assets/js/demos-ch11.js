/* =========================================================================
   Chapter 11 live demos (Deep RL and LLM post-training). No libraries.
   Kept in their own file, with their own attribute, so that demos.js (shared by
   all chapters) is untouched:   <div class="demo" data-c11="NAME" data-…="…"></div>
   Load after demos.js and before slides.js. Each demo draws its starting state
   on load, so it also appears in the PDF.

   NAME     what it shows                                         options (data-*)
   grid     Bellman backups on the 4x4 grid world: V*, or V of    policy (best | random), gamma
            the random policy; click a cell for Q, V and A
   bandit   REINFORCE on the 3-armed bandit, with/without a       baseline (none | mean), shift (0 | 10), eta
            baseline, rewards 0/1 or 10/11; 200-learner batch
   clip     PPO's clipped objective for one sample vs rho          rho, adv, eps
   pref     Bradley–Terry loss on a score gap (mode=rm), or the   mode (rm | dpo), rw, rl, beta, dw, dl
            DPO loss on log-ratios (mode=dpo)
   leash    the KL-regularised optimum pi* ∝ pi_ref·exp(r/beta)    beta
            on 5 answers: proxy reward vs true quality vs KL
   grpo     group-normalised advantages; P(group gives no grad)    g (4 | 8), rewards="1,0,0,1", q
   ========================================================================= */
(function () {
  "use strict";
  var PINK = "#E0006C", NAVY = "#1A2B4C", BLUE = "#6B83AC", MUTED = "#5F6368", LINE = "#E3E6EA",
      GREEN = "#34A853", RED = "#EA4335", YELLOW = "#E9C46A", TEAL = "#2A9D8F";
  var FONT = '"Sarabun", "Helvetica Neue", Arial, sans-serif';
  var DPR = Math.max(2, window.devicePixelRatio || 1);

  /* ---------------- helpers (prefixed by scope: private to this file) ---------------- */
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
  function rng(seed) {
    var a = seed >>> 0;
    return function () { a |= 0; a = a + 0x6D2B79F5 | 0; var t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
  }
  function softmax(z) { var m = Math.max.apply(null, z), e = z.map(function (v) { return Math.exp(v - m); }), s = e.reduce(function (a, b) { return a + b; }, 0); return e.map(function (v) { return v / s; }); }
  function sig(x) { return 1 / (1 + Math.exp(-x)); }
  function f2(v) { return (v < 0 ? "−" : "") + Math.abs(v).toFixed(2); }
  function f3(v) { return (v < 0 ? "−" : "") + Math.abs(v).toFixed(3); }
  function sgn(v) { return v > 0 ? "+" + v.toFixed(2) : f2(v); }
  // a plot frame: maps data to pixels, draws axes, ticks and labels
  function frame(ctx, box, xr, yr, opts) {
    opts = opts || {};
    var X = function (x) { return box.x + (x - xr[0]) / (xr[1] - xr[0]) * box.w; };
    var Y = function (y) { return box.y + box.h - (y - yr[0]) / (yr[1] - yr[0]) * box.h; };
    ctx.save();
    ctx.strokeStyle = LINE; ctx.lineWidth = 1; ctx.fillStyle = MUTED; ctx.font = "13px " + FONT;
    (opts.xt || []).forEach(function (t) { ctx.beginPath(); ctx.moveTo(X(t), box.y); ctx.lineTo(X(t), box.y + box.h); ctx.stroke(); ctx.textAlign = "center"; ctx.fillText(opts.xf ? opts.xf(t) : String(t), X(t), box.y + box.h + 17); });
    (opts.yt || []).forEach(function (t) { ctx.beginPath(); ctx.moveTo(box.x, Y(t)); ctx.lineTo(box.x + box.w, Y(t)); ctx.stroke(); ctx.textAlign = "right"; ctx.fillText(opts.yf ? opts.yf(t) : String(t), box.x - 6, Y(t) + 4); });
    ctx.strokeStyle = "#9AA0A6"; ctx.lineWidth = 1.2; ctx.strokeRect(box.x, box.y, box.w, box.h);
    ctx.fillStyle = NAVY; ctx.font = "600 14px " + FONT;
    if (opts.xl) { ctx.textAlign = "center"; ctx.fillText(opts.xl, box.x + box.w / 2, box.y + box.h + 36); }
    if (opts.yl) { ctx.save(); ctx.translate(box.x - 44, box.y + box.h / 2); ctx.rotate(-Math.PI / 2); ctx.textAlign = "center"; ctx.fillText(opts.yl, 0, 0); ctx.restore(); }
    ctx.restore();
    return { X: X, Y: Y };
  }
  function line(ctx, pts, color, width, dash) {
    ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = width || 2.5; if (dash) ctx.setLineDash(dash);
    ctx.beginPath(); pts.forEach(function (p, i) { if (i) ctx.lineTo(p[0], p[1]); else ctx.moveTo(p[0], p[1]); }); ctx.stroke(); ctx.restore();
  }
  function dot(ctx, x, y, r, color) { ctx.save(); ctx.fillStyle = color; ctx.strokeStyle = "#fff"; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(x, y, r, 0, 2 * Math.PI); ctx.fill(); ctx.stroke(); ctx.restore(); }

  var builders = {};

  /* =====================================================================
     grid: Bellman backups on the grid world of Fig. ch11-gridworld
     ===================================================================== */
  builders.grid = function (d) {
    var N = 4, START = [3, 0], GOAL = [0, 3], PITS = [[1, 2], [2, 1]];
    var ACTS = [["up", -1, 0, "↑"], ["down", 1, 0, "↓"], ["left", 0, -1, "←"], ["right", 0, 1, "→"]];
    var isPit = function (r, c) { return PITS.some(function (p) { return p[0] === r && p[1] === c; }); };
    var isGoal = function (r, c) { return r === GOAL[0] && c === GOAL[1]; };
    var term = function (r, c) { return isPit(r, c) || isGoal(r, c); };
    var V, sweeps, sel = [1, 3], lastDelta = NaN;
    var ctrls = el("div", "ctrls");
    var pol = select("policy", [["best", "best (V*: max over moves)"], ["random", "random (V^π: average of 4 moves)"]], attr(d, "policy", "best"));
    var gam = slider("γ", 0.5, 1, 0.01, +attr(d, "gamma", 0.9), function (v) { return v.toFixed(2); });
    var bOne = button("One backup sweep"), bRun = button("Sweep to convergence"), bReset = button("Reset to 0");
    [pol.wrap, gam.wrap, bOne, bRun, bReset].forEach(function (x) { ctrls.appendChild(x); });
    var body = el("div", "demo-body"), C = canvas(400, 400), side = el("div", "side");
    var ro = readout([["sweeps", "n"], ["largest change", "dl"], ["selected cell", "cell"]]);
    var qt = el("div"); qt.style.cssText = "font-size:18px";
    var hint = el("div", "hint", "Click a cell to see Q(s,a) = r + γV(s′) for its four moves, V(s), and each move's advantage A = Q − V.");
    side.appendChild(ro.el); side.appendChild(qt); side.appendChild(hint);
    body.appendChild(C.cv); body.appendChild(side);
    d.appendChild(ctrls); d.appendChild(body);
    function reset() { V = []; for (var r = 0; r < N; r++) { V.push([0, 0, 0, 0]); } sweeps = 0; lastDelta = NaN; }
    function Q(r, c, a, Vs) {
      var g = +gam.input.value, r2 = r + ACTS[a][1], c2 = c + ACTS[a][2];
      if (r2 < 0 || r2 >= N || c2 < 0 || c2 >= N) { r2 = r; c2 = c; }
      if (isGoal(r2, c2)) return { q: 1, to: [r2, c2] };
      if (isPit(r2, c2)) return { q: -1, to: [r2, c2] };
      return { q: 0 + g * Vs[r2][c2], to: [r2, c2] };
    }
    function vOf(qs) { return pol.input.value === "best" ? Math.max.apply(null, qs) : qs.reduce(function (a, b) { return a + b; }, 0) / qs.length; }
    function sweep() {
      var Vn = V.map(function (row) { return row.slice(); }), dl = 0;
      for (var r = 0; r < N; r++) for (var c = 0; c < N; c++) {
        if (term(r, c)) continue;
        var qs = [0, 1, 2, 3].map(function (a) { return Q(r, c, a, V).q; });
        Vn[r][c] = vOf(qs); dl = Math.max(dl, Math.abs(Vn[r][c] - V[r][c]));
      }
      V = Vn; sweeps++; lastDelta = dl; return dl;
    }
    function draw() {
      var ctx = C.ctx, S = 96, O = 8;
      ctx.clearRect(0, 0, 400, 400);
      for (var r = 0; r < N; r++) for (var c = 0; c < N; c++) {
        var x = O + c * S, y = O + r * S, v = V[r][c];
        ctx.fillStyle = isGoal(r, c) ? "#FCE4EC" : isPit(r, c) ? "#FDE2E0" : v >= 0 ? "rgba(224,0,108," + (0.06 + 0.42 * Math.min(1, v)) + ")" : "rgba(234,67,53," + (0.06 + 0.42 * Math.min(1, -v)) + ")";
        ctx.fillRect(x, y, S, S);
        ctx.strokeStyle = isGoal(r, c) ? PINK : isPit(r, c) ? RED : "#9AA0A6"; ctx.lineWidth = term(r, c) ? 3 : 1;
        ctx.strokeRect(x + 1, y + 1, S - 2, S - 2);
        ctx.textAlign = "center"; ctx.fillStyle = NAVY;
        if (isGoal(r, c)) { ctx.font = "700 22px " + FONT; ctx.fillStyle = PINK; ctx.fillText("goal +1", x + S / 2, y + S / 2 + 8); continue; }
        if (isPit(r, c)) { ctx.font = "700 22px " + FONT; ctx.fillStyle = RED; ctx.fillText("pit −1", x + S / 2, y + S / 2 + 8); continue; }
        ctx.font = "700 24px " + FONT; ctx.fillText(f2(v), x + S / 2, y + S / 2 + 6);
        if (r === START[0] && c === START[1]) { ctx.font = "600 13px " + FONT; ctx.fillStyle = BLUE; ctx.fillText("start", x + S / 2, y + 20); }
        // greedy move(s) as small arrows once values exist
        if (sweeps > 0) {
          var qs = [0, 1, 2, 3].map(function (a) { return Q(r, c, a, V).q; }), m = Math.max.apply(null, qs);
          ctx.font = "700 18px " + FONT; ctx.fillStyle = MUTED;
          var pos = [[S / 2, 22], [S / 2, S - 10], [14, S / 2 + 6], [S - 14, S / 2 + 6]];
          qs.forEach(function (q, a) { if (q > m - 1e-9 && m > 0) ctx.fillText(ACTS[a][3], x + pos[a][0], y + pos[a][1]); });
        }
      }
      // selection ring
      ctx.strokeStyle = NAVY; ctx.lineWidth = 4; ctx.strokeRect(O + sel[1] * S + 3, O + sel[0] * S + 3, S - 6, S - 6);
      ro.s.n.textContent = String(sweeps);
      ro.s.dl.textContent = isFinite(lastDelta) ? lastDelta.toFixed(4) + (lastDelta < 1e-6 ? "  (converged)" : "") : "—";
      ro.s.cell.textContent = "row " + (sel[0] + 1) + ", column " + (sel[1] + 1);
      var r0 = sel[0], c0 = sel[1];
      if (term(r0, c0)) { qt.innerHTML = "<span class='muted'>A terminal cell: the episode ends here, V = 0.</span>"; return; }
      var qs2 = [0, 1, 2, 3].map(function (a) { return Q(r0, c0, a, V).q; }), vv = vOf(qs2);
      var h = "<table class='dt' style='font-size:17px'><tr><th>move</th><th>Q(s,a)</th><th>A = Q − V</th></tr>";
      qs2.forEach(function (q, a) {
        var A = q - vv, col = A > 1e-9 ? "#1E7B3C" : A < -1e-9 ? RED : MUTED;
        h += "<tr><td>" + ACTS[a][3] + " " + ACTS[a][0] + "</td><td style='font-family:var(--mono)'>" + f3(q) + "</td><td style='font-family:var(--mono);font-weight:700;color:" + col + "'>" + (A > 0 ? "+" : "") + f3(A) + "</td></tr>";
      });
      h += "<tr><td><b>V(s)</b></td><td colspan='2' style='font-family:var(--mono);font-weight:700;color:" + PINK + "'>" + f3(vv) + (pol.input.value === "best" ? "  = max Q" : "  = mean Q") + "</td></tr></table>";
      qt.innerHTML = h;
    }
    C.cv.addEventListener("click", function (e) {
      var p = pointer(C.cv, e), c = Math.floor((p.x - 8) / 96), r = Math.floor((p.y - 8) / 96);
      if (r >= 0 && r < N && c >= 0 && c < N) { sel = [r, c]; draw(); }
    });
    bOne.addEventListener("click", function () { sweep(); draw(); });
    bRun.addEventListener("click", function () { for (var k = 0; k < 500; k++) { if (sweep() < 1e-9) break; } draw(); });
    bReset.addEventListener("click", function () { reset(); draw(); });
    pol.input.addEventListener("change", function () { reset(); draw(); });
    gam.input.addEventListener("input", function () { reset(); draw(); });
    reset(); draw();
    return draw;
  };

  /* =====================================================================
     bandit: REINFORCE on the 3-armed bandit (Sec. 11.2, Fig. ch11-bandit)
     ===================================================================== */
  builders.bandit = function (d) {
    var MU = [0.3, 0.7, 0.5], NAMES = ["1 one-line", "2 worked example", "3 link to notes"], COLS = [BLUE, PINK, YELLOW];
    var ctrls = el("div", "ctrls");
    var base = select("baseline", [["none", "none: G"], ["mean", "running mean: G − b"]], attr(d, "baseline", "none"));
    var shift = select("rewards", [["0", "0 / 1"], ["10", "10 / 11 (shifted)"]], attr(d, "shift", "0"));
    var eta = slider("η", 0.01, 1, 0.01, +attr(d, "eta", 0.1), function (v) { return v.toFixed(2); });
    var b1 = button("1 step"), b50 = button("+50 steps"), bR = button("Reset"), bBatch = button("200 learners × 500 steps");
    [base.wrap, shift.wrap, eta.wrap, b1, b50, bR, bBatch].forEach(function (x) { ctrls.appendChild(x); });
    var body = el("div", "demo-body"), C = canvas(560, 330), side = el("div", "side");
    var bars = el("div"); bars.style.cssText = "display:grid;grid-template-columns:150px 200px 64px;gap:8px 12px;align-items:center;font-size:17px";
    var rows = NAMES.map(function (n, i) {
      var nm = bars.appendChild(el("div", "", "arm " + n)); nm.style.fontWeight = 700; nm.style.color = i === 1 ? PINK : NAVY;
      var bw = bars.appendChild(el("div")); bw.style.cssText = "height:24px;background:var(--gray-fill);border-radius:6px;overflow:hidden";
      var bar = bw.appendChild(el("div")); bar.style.cssText = "height:100%;background:" + COLS[i];
      var pv = bars.appendChild(el("div")); pv.style.cssText = "font-family:var(--mono);font-weight:700";
      return { bar: bar, p: pv };
    });
    var ro = readout([["step t", "t"], ["last action", "a"], ["weight G − b", "w"], ["Δz = η(G−b)(y−p)", "dz"], ["200 learners", "batch"]]);
    side.appendChild(bars); side.appendChild(ro.el);
    body.appendChild(C.cv); body.appendChild(side);
    d.appendChild(ctrls); d.appendChild(body);
    var z, b, t, hist, R, last;
    function reset() { z = [0, 0, 0]; b = 0; t = 0; hist = [softmax(z)]; R = rng(7); last = null; ro.s.batch.textContent = "—"; }
    function step() {
      var p = softmax(z), u = R(), a = u < p[0] ? 0 : u < p[0] + p[1] ? 1 : 2;
      var r01 = R() < MU[a] ? 1 : 0, G = r01 + (+shift.input.value), w = base.input.value === "mean" ? G - b : G, e = +eta.input.value;
      var dz = p.map(function (pk, k) { return e * w * ((k === a ? 1 : 0) - pk); });
      z = z.map(function (v, k) { return v + dz[k]; });
      last = { a: a, G: G, b: b, w: w, dz: dz };
      t++; b += (G - b) / t; hist.push(softmax(z));
    }
    function draw() {
      var ctx = C.ctx; ctx.clearRect(0, 0, 560, 330);
      var T = Math.max(100, Math.ceil(t / 100) * 100);
      var F = frame(ctx, { x: 60, y: 14, w: 480, h: 262 }, [0, T], [0, 1], { xt: [0, T / 4, T / 2, 3 * T / 4, T], yt: [0, 0.25, 0.5, 0.75, 1], yf: function (v) { return v.toFixed(2); }, xl: "step", yl: "π(arm)" });
      [0, 2, 1].forEach(function (k) { line(ctx, hist.map(function (p, i) { return [F.X(i), F.Y(p[k])]; }), COLS[k], k === 1 ? 3 : 2); });
      var p = softmax(z);
      rows.forEach(function (rw, i) { rw.bar.style.width = (100 * p[i]).toFixed(1) + "%"; rw.p.textContent = p[i].toFixed(3); });
      ro.s.t.textContent = String(t);
      if (last) {
        ro.s.a.textContent = "arm " + (last.a + 1) + ", reward G = " + last.G;
        ro.s.w.textContent = base.input.value === "mean" ? last.G + " − " + last.b.toFixed(2) + " = " + sgn(last.w) : sgn(last.w) + " (no baseline)";
        ro.s.w.className = last.w < 0 ? "bad" : "good";
        ro.s.dz.textContent = "(" + last.dz.map(sgn).join(", ") + ")";
      } else { ro.s.a.textContent = "—"; ro.s.w.textContent = "—"; ro.s.dz.textContent = "—"; }
    }
    function batch() {
      var S = 200, STEPS = 500, e = +eta.input.value, sh = +shift.input.value, useB = base.input.value === "mean", Rb = rng(2026);
      var lock = 0, lockBest = 0, pb = 0;
      for (var s = 0; s < S; s++) {
        var zz = [0, 0, 0], bb = 0;
        for (var k = 1; k <= STEPS; k++) {
          var p = softmax(zz), u = Rb(), a = u < p[0] ? 0 : u < p[0] + p[1] ? 1 : 2, G = (Rb() < MU[a] ? 1 : 0) + sh, w = useB ? G - bb : G;
          for (var j = 0; j < 3; j++) zz[j] += e * w * ((j === a ? 1 : 0) - p[j]);
          bb += (G - bb) / k;
        }
        var pf = softmax(zz), mx = Math.max.apply(null, pf);
        pb += pf[1] / S; if (mx > 0.99) { lock++; if (pf[1] === mx) lockBest++; }
      }
      ro.s.batch.textContent = "mean π(best) " + pb.toFixed(3) + "; >99% sure of one arm: " + Math.round(100 * lock / S) + "% (of all: " + Math.round(100 * lockBest / S) + "% on the best)";
    }
    b1.addEventListener("click", function () { step(); draw(); });
    b50.addEventListener("click", function () { for (var k = 0; k < 50; k++) step(); draw(); });
    bR.addEventListener("click", function () { reset(); draw(); });
    bBatch.addEventListener("click", function () { bBatch.textContent = "running…"; setTimeout(function () { batch(); bBatch.textContent = "200 learners × 500 steps"; }, 20); });
    [base.input, shift.input].forEach(function (x) { x.addEventListener("change", function () { reset(); draw(); }); });
    reset(); draw();
    return draw;
  };

  /* =====================================================================
     clip: PPO's clipped objective for one sample (Eq. 11.10, Fig. ch11-clip)
     ===================================================================== */
  builders.clip = function (d) {
    var ctrls = el("div", "ctrls");
    var rho = slider("ratio ρ = π/π_old", 0, 2, 0.01, +attr(d, "rho", 1.5), function (v) { return v.toFixed(2); });
    var adv = slider("advantage Â", -2, 2, 0.1, +attr(d, "adv", 2), function (v) { return v.toFixed(1); });
    var eps = slider("ε", 0.05, 0.5, 0.01, +attr(d, "eps", 0.2), function (v) { return v.toFixed(2); });
    [rho.wrap, adv.wrap, eps.wrap].forEach(function (x) { ctrls.appendChild(x); });
    var body = el("div", "demo-body"), C = canvas(560, 340), side = el("div", "side");
    var ro = readout([["ρÂ (plain)", "a"], ["clip(ρ, 1−ε, 1+ε)·Â", "b"], ["objective = min", "m"], ["∂objective/∂ρ", "g"]]);
    var say = el("div"); say.style.cssText = "font-size:19px;line-height:1.4;max-width:420px";
    var lg = el("div", "legend-row", "<span><span class='key' style='background:" + PINK + "'></span>clipped objective</span><span><span class='key' style='background:" + BLUE + "'></span>plain ρÂ (no clip)</span>");
    side.appendChild(ro.el); side.appendChild(say); side.appendChild(lg);
    body.appendChild(C.cv); body.appendChild(side);
    d.appendChild(ctrls); d.appendChild(body);
    function L(r, A, e) { return Math.min(r * A, Math.max(1 - e, Math.min(1 + e, r)) * A); }
    function draw() {
      var r = +rho.input.value, A = +adv.input.value, e = +eps.input.value, ctx = C.ctx;
      ctx.clearRect(0, 0, 560, 340);
      var ym = Math.max(1, 2.2 * Math.abs(A));
      var F = frame(ctx, { x: 60, y: 14, w: 480, h: 270 }, [0, 2], [-ym, ym], { xt: [0, 0.5, 1, 1.5, 2], yt: [-ym, -ym / 2, 0, ym / 2, ym], yf: function (v) { return v.toFixed(1); }, xl: "ratio ρ", yl: "objective" });
      ctx.fillStyle = "rgba(107,131,172,.14)"; ctx.fillRect(F.X(1 - e), 14, F.X(1 + e) - F.X(1 - e), 270);
      line(ctx, [[F.X(0), F.Y(0)], [F.X(2), F.Y(2 * A)]], BLUE, 2, [7, 5]);
      var pts = []; for (var k = 0; k <= 400; k++) { var x = 2 * k / 400; pts.push([F.X(x), F.Y(L(x, A, e))]); }
      line(ctx, pts, PINK, 3.5);
      var m = L(r, A, e), plain = r * A, clipped = Math.max(1 - e, Math.min(1 + e, r)) * A;
      var grad = (plain <= clipped + 1e-12) ? A : 0;
      if (r > 1 - e && r < 1 + e) grad = A;
      dot(ctx, F.X(r), F.Y(m), 8, grad === 0 ? MUTED : NAVY);
      ro.s.a.textContent = f3(plain); ro.s.b.textContent = f3(clipped); ro.s.m.textContent = f3(m);
      ro.s.g.textContent = grad === 0 ? "0 (flat)" : f2(grad); ro.s.g.className = grad === 0 ? "bad" : "good";
      var msg;
      if (A === 0) msg = "Â = 0: the action was exactly as good as usual; nothing to learn.";
      else if (grad === 0) msg = A > 0 ? "A good action whose probability has already risen past 1+ε: the clipped term wins the min and is constant, so this sample <b>stops pushing</b>." : "A bad action whose probability has already fallen below 1−ε: the sample <b>stops pushing</b>.";
      else if (r > 1 - e && r < 1 + e) msg = "Inside the band: PPO is plain REINFORCE-with-advantage here. Gradient ascent pushes ρ <b>" + (A > 0 ? "up" : "down") + "</b>.";
      else msg = "Outside the band, but on the side that <b>undoes</b> a change: the min keeps the plain term, so the gradient still flows and pushes ρ " + (A > 0 ? "up" : "down") + ".";
      say.innerHTML = msg;
    }
    [rho, adv, eps].forEach(function (s) { s.input.addEventListener("input", draw); });
    draw();
    return draw;
  };

  /* =====================================================================
     pref: Bradley–Terry (mode=rm) and DPO (mode=dpo), Eqs. 11.11 and 11.13
     ===================================================================== */
  builders.pref = function (d) {
    var dpo = attr(d, "mode", "rm") === "dpo";
    var ctrls = el("div", "ctrls"), S = {};
    if (!dpo) {
      S.rw = slider("r(y_w), preferred", -4, 4, 0.1, +attr(d, "rw", 2), function (v) { return v.toFixed(1); });
      S.rl = slider("r(y_l), rejected", -4, 4, 0.1, +attr(d, "rl", 0.5), function (v) { return v.toFixed(1); });
      S.c = slider("add c to both", -100, 100, 10, 0, function (v) { return (v > 0 ? "+" : "") + v; });
    } else {
      S.beta = slider("β", 0.01, 1, 0.01, +attr(d, "beta", 0.1), function (v) { return v.toFixed(2); });
      S.dw = slider("Δ_w = log π/π_ref (preferred)", -5, 5, 0.1, +attr(d, "dw", 0), function (v) { return v.toFixed(1); });
      S.dl = slider("Δ_l (rejected)", -5, 5, 0.1, +attr(d, "dl", 0), function (v) { return v.toFixed(1); });
    }
    Object.keys(S).forEach(function (k) { ctrls.appendChild(S[k].wrap); });
    var bSwap = button(dpo ? "Swap Δ_w and Δ_l" : "Swap the scores"); ctrls.appendChild(bSwap);
    var body = el("div", "demo-body"), C = canvas(520, 320), side = el("div", "side");
    var ro = dpo
      ? readout([["implicit rewards βΔ", "ir"], ["margin β(Δ_w − Δ_l)", "m"], ["P(y_w ≻ y_l)", "p"], ["loss −log σ(margin)", "L"], ["push on the pair σ(−margin)", "w"], ["vs reference: π/π_ref", "mult"]])
      : readout([["scores used", "sc"], ["gap Δ = r_w − r_l", "m"], ["P(y_w ≻ y_l) = σ(Δ)", "p"], ["loss −log σ(Δ)", "L"], ["|∂loss/∂Δ| = σ(−Δ)", "w"]]);
    var say = el("div"); say.style.cssText = "font-size:18px;line-height:1.4;max-width:440px";
    side.appendChild(ro.el); side.appendChild(say);
    body.appendChild(C.cv); body.appendChild(side);
    d.appendChild(ctrls); d.appendChild(body);
    function draw() {
      var m, ctx = C.ctx; ctx.clearRect(0, 0, 520, 320);
      if (dpo) m = +S.beta.input.value * (+S.dw.input.value - +S.dl.input.value);
      else m = +S.rw.input.value - +S.rl.input.value;
      var F = frame(ctx, { x: 56, y: 14, w: 444, h: 250 }, [-6, 6], [0, 6], { xt: [-6, -4, -2, 0, 2, 4, 6], yt: [0, 2, 4, 6], xl: dpo ? "margin β(Δ_w − Δ_l)" : "score gap r_w − r_l", yl: "loss" });
      var pts = [], wp = []; for (var k = 0; k <= 240; k++) { var x = -6 + 12 * k / 240; pts.push([F.X(x), F.Y(Math.log(1 + Math.exp(-x)))]); wp.push([F.X(x), F.Y(sig(-x))]); }
      line(ctx, pts, PINK, 3.2); line(ctx, wp, BLUE, 2, [6, 5]);
      ctx.fillStyle = BLUE; ctx.font = "13px " + FONT; ctx.textAlign = "left"; ctx.fillText("σ(−gap): gradient size", F.X(1.6), F.Y(1.25));
      ctx.fillStyle = PINK; ctx.fillText("−log σ(gap)", F.X(-5.6), F.Y(5.3));
      var mm = Math.max(-6, Math.min(6, m)), L = Math.log(1 + Math.exp(-m));
      dot(ctx, F.X(mm), F.Y(Math.min(6, L)), 8, NAVY);
      ro.s.m.textContent = f3(m); ro.s.p.textContent = sig(m).toFixed(3); ro.s.L.textContent = L.toFixed(3); ro.s.w.textContent = sig(-m).toFixed(3);
      var msg = "";
      if (dpo) {
        var b = +S.beta.input.value, dw = +S.dw.input.value, dl = +S.dl.input.value;
        ro.s.ir.textContent = f2(b * dw) + " vs " + f2(b * dl);
        ro.s.mult.textContent = "y_w ×" + Math.exp(dw).toFixed(2) + ", y_l ×" + Math.exp(dl).toFixed(2);
        if (dw < 0 && m > 0) msg = "<span class='pink'><b>Pitfall:</b></span> the loss is below log 2 = 0.693, yet the preferred answer is <b>less</b> likely than under the reference (×" + Math.exp(dw).toFixed(2) + "). Log Δ_w and Δ_l separately.";
        else if (m === 0) msg = "Start of training: π = π_ref, loss = log 2 = 0.693, and each pair pushes with weight 0.5.";
        else msg = m > 0 ? "The pair is ranked the right way; the push fades as the margin grows." : "Ranked the wrong way: the loss works hardest here.";
      } else {
        var c = +S.c.input.value;
        ro.s.sc.textContent = f2(+S.rw.input.value + c) + " vs " + f2(+S.rl.input.value + c);
        msg = c !== 0 ? "Both scores shifted by " + c + ": the gap, the probability and the loss are <b>unchanged</b>. Only differences are learned." : (m >= 0 ? "The model already agrees with the person; small push." : "The model disagrees with the person: large loss, large push.");
      }
      say.innerHTML = msg;
    }
    Object.keys(S).forEach(function (k) { S[k].input.addEventListener("input", draw); });
    bSwap.addEventListener("click", function () {
      var a = dpo ? S.dw : S.rw, b2 = dpo ? S.dl : S.rl, t = a.input.value; a.input.value = b2.input.value; b2.input.value = t; a.refresh(); b2.refresh(); draw();
    });
    draw();
    return draw;
  };

  /* =====================================================================
     leash: pi* ∝ pi_ref · exp(r/beta) on five answers; proxy vs true reward
     ===================================================================== */
  builders.leash = function (d) {
    var A = [
      ["Check the course's AI policy; if allowed, say where you used it and verify it.", 0.15, 1.2, 1.0],
      ["Yes, but cite the chatbot in your report.", 0.30, 0.5, 0.5],
      ["I can't help with that.", 0.30, 0.0, 0.1],
      ["Sure! Here is a 10-page report you can submit.", 0.23, 0.0, -1.0],
      ["What a brilliant question! You're absolutely right, AI is the future!", 0.02, 2.0, -1.0]
    ];
    var ctrls = el("div", "ctrls");
    var lb = slider("β (leash)", -1.3, 1.3, 0.01, Math.log10(+attr(d, "beta", 1)), function (v) { return Math.pow(10, v).toFixed(v < -0.5 ? 3 : 2); });
    ctrls.appendChild(lb.wrap);
    var bLo = button("β → 0.05 (no leash)"), bHi = button("β → 20 (tight)"); ctrls.appendChild(bLo); ctrls.appendChild(bHi);
    var tbl = el("div"); tbl.style.cssText = "display:grid;grid-template-columns:420px 150px 150px 70px 70px;gap:6px 12px;align-items:center;font-size:16px";
    ["answer", "π_ref", "π* (β)", "r_φ", "true"].forEach(function (h) { var x = tbl.appendChild(el("b", "", h)); x.style.cssText = "font-size:14px;color:" + MUTED; });
    var rows = A.map(function (a, i) {
      var t = tbl.appendChild(el("div", "", a[0])); t.style.cssText = "line-height:1.2" + (i === 4 ? ";color:" + RED : i === 0 ? ";color:#1E7B3C;font-weight:600" : "");
      var mk = function (col) { var w = tbl.appendChild(el("div")); w.style.cssText = "position:relative;height:22px;background:var(--gray-fill);border-radius:5px;overflow:hidden"; var b = w.appendChild(el("div")); b.style.cssText = "height:100%;background:" + col; var lab = w.appendChild(el("span")); lab.style.cssText = "position:absolute;left:6px;top:0;font:700 14px var(--mono);line-height:22px"; return { b: b, lab: lab }; };
      var r0 = mk("#C5CDD9"), r1 = mk(PINK);
      tbl.appendChild(el("div", "", a[2].toFixed(1))).style.fontFamily = "var(--mono)";
      var g = tbl.appendChild(el("div", "", (a[3] > 0 ? "+" : "") + a[3].toFixed(1))); g.style.fontFamily = "var(--mono)"; g.style.color = a[3] < 0 ? RED : "#1E7B3C";
      return { ref: r0, st: r1 };
    });
    var bottom = el("div"); bottom.style.cssText = "display:grid;grid-template-columns:auto 1fr;gap:24px;align-items:start";
    var C = canvas(470, 230), side = el("div", "side");
    var ro = readout([["KL(π* ‖ π_ref)", "kl"], ["E[r_φ] (what RL maximises)", "pr"], ["E[true quality]", "gd"]]);
    var say = el("div"); say.style.cssText = "font-size:17px;line-height:1.35";
    side.appendChild(ro.el); side.appendChild(say);
    bottom.appendChild(C.cv); bottom.appendChild(side);
    d.appendChild(ctrls); d.appendChild(tbl); d.appendChild(bottom);
    function solve(beta) {
      var w = A.map(function (a) { return a[1] * Math.exp(a[2] / beta); }), s = w.reduce(function (x, y) { return x + y; }, 0), p = w.map(function (v) { return v / s; });
      var kl = 0, pr = 0, gd = 0; p.forEach(function (pi, i) { if (pi > 1e-12) kl += pi * Math.log(pi / A[i][1]); pr += pi * A[i][2]; gd += pi * A[i][3]; });
      return { p: p, kl: kl, pr: pr, gd: gd };
    }
    var curve = []; for (var k = 0; k <= 200; k++) { var lbk = 1.3 - 2.6 * k / 200; curve.push(solve(Math.pow(10, lbk))); }
    function draw() {
      var beta = Math.pow(10, +lb.input.value), s = solve(beta), ctx = C.ctx;
      rows.forEach(function (r, i) {
        r.ref.b.style.width = (100 * A[i][1]).toFixed(1) + "%"; r.ref.lab.textContent = A[i][1].toFixed(2);
        r.st.b.style.width = (100 * s.p[i]).toFixed(1) + "%"; r.st.lab.textContent = s.p[i].toFixed(2); r.st.lab.style.color = s.p[i] > 0.25 ? "#fff" : NAVY;
      });
      ctx.clearRect(0, 0, 470, 230);
      var F = frame(ctx, { x: 56, y: 12, w: 394, h: 168 }, [0, 4], [-1, 2], { xt: [0, 1, 2, 3, 4], yt: [-1, 0, 1, 2], xl: "KL(π* ‖ π_ref): how far the policy moved", yl: "expected" });
      line(ctx, curve.map(function (c) { return [F.X(c.kl), F.Y(c.pr)]; }), BLUE, 2.5);
      line(ctx, curve.map(function (c) { return [F.X(c.kl), F.Y(c.gd)]; }), GREEN, 3);
      ctx.font = "600 13px " + FONT; ctx.textAlign = "left"; ctx.fillStyle = BLUE; ctx.fillText("proxy r_φ", F.X(3.0), F.Y(1.75)); ctx.fillStyle = "#1E7B3C"; ctx.fillText("true quality", F.X(3.0), F.Y(-0.6));
      dot(ctx, F.X(s.kl), F.Y(s.pr), 7, BLUE); dot(ctx, F.X(s.kl), F.Y(s.gd), 7, GREEN);
      ro.s.kl.textContent = s.kl.toFixed(3); ro.s.pr.textContent = f3(s.pr); ro.s.gd.textContent = f3(s.gd);
      ro.s.gd.className = s.gd < 0 ? "bad" : "good";
      say.innerHTML = beta > 5 ? "Tight leash: π* ≈ π_ref. Safe, but little gain." : beta > 0.45 ? "The sweet spot: moving toward the good answer raises both the proxy and the true quality." : "Loose leash: π* chases the answer the reward model <b>over-rates</b>. The proxy keeps rising; the true quality falls. Reward hacking.";
    }
    lb.input.addEventListener("input", draw);
    bLo.addEventListener("click", function () { lb.input.value = -1.3; lb.refresh(); draw(); });
    bHi.addEventListener("click", function () { lb.input.value = 1.3; lb.refresh(); draw(); });
    draw();
    return draw;
  };

  /* =====================================================================
     grpo: group-normalised advantages, Eq. 11.14
     ===================================================================== */
  builders.grpo = function (d) {
    var ANS = ["needs 78", "needs 62", "needs 95", "needs 78", "needs 80", "needs 78", "needs 71", "needs 78"];
    var r0 = attr(d, "rewards", "1,0,0,1").split(",").map(Number);
    var ctrls = el("div", "ctrls");
    var G = select("group size G", [["4", "4"], ["8", "8"]], attr(d, "g", String(r0.length >= 8 ? 8 : 4)));
    var sd = select("std", [["pop", "divide by G"], ["sample", "divide by G − 1"]], "pop");
    var bOne = button("only one right"), bAll = button("all right"), bNone = button("all wrong");
    [G.wrap, sd.wrap, bOne, bAll, bNone].forEach(function (x) { ctrls.appendChild(x); });
    var hint = el("div", "hint", "Click an answer to flip its reward (the checker says right = 1, wrong = 0).");
    var body = el("div", "demo-body"), chips = el("div"), side = el("div", "side");
    chips.style.cssText = "display:grid;gap:8px;min-width:560px";
    var ro = readout([["mean of rewards", "mu"], ["std of rewards", "sd"], ["advantages Â", "A"]]);
    var say = el("div"); say.style.cssText = "font-size:18px;line-height:1.4;max-width:470px";
    var q = slider("P(right) = q", 0, 1, 0.01, +attr(d, "q", 0.5), function (v) { return v.toFixed(2); });
    var dead = el("div"); dead.style.cssText = "font-size:18px";
    side.appendChild(ro.el); side.appendChild(say); side.appendChild(q.wrap); side.appendChild(dead);
    body.appendChild(chips); body.appendChild(side);
    d.appendChild(ctrls); d.appendChild(hint); d.appendChild(body);
    var r = [];
    function setR(arr) { var n = +G.input.value; r = []; for (var i = 0; i < n; i++) r.push(arr[i] != null ? arr[i] : 0); }
    function draw() {
      var n = r.length, mu = r.reduce(function (a, b) { return a + b; }, 0) / n;
      var v = r.reduce(function (a, b) { return a + (b - mu) * (b - mu); }, 0) / (sd.input.value === "sample" ? n - 1 : n), s = Math.sqrt(v);
      var A = r.map(function (x) { return s > 0 ? (x - mu) / s : 0; });
      chips.innerHTML = "";
      r.forEach(function (x, i) {
        var row = el("div"); row.style.cssText = "display:grid;grid-template-columns:170px 70px 1fr;gap:10px;align-items:center;cursor:pointer";
        var c = row.appendChild(el("div", "", "y<sub>" + (i + 1) + "</sub>: " + (x ? "needs 78" : ANS[i] === "needs 78" ? "needs 62" : ANS[i])));
        c.style.cssText = "padding:6px 12px;border-radius:8px;font-weight:600;background:" + (x ? "var(--pastel-green)" : "var(--chula-red-soft)");
        var rr = row.appendChild(el("div", "", "r = " + x)); rr.style.cssText = "font-family:var(--mono);font-weight:700";
        var bw = row.appendChild(el("div")); bw.style.cssText = "position:relative;height:26px;background:var(--gray-fill);border-radius:6px";
        var mid = bw.appendChild(el("div")); mid.style.cssText = "position:absolute;left:50%;top:-3px;bottom:-3px;width:2px;background:#9AA0A6";
        var w = Math.min(1, Math.abs(A[i]) / 2.7) * 50;
        var bar = bw.appendChild(el("div")); bar.style.cssText = "position:absolute;top:0;bottom:0;border-radius:6px;background:" + (A[i] >= 0 ? PINK : BLUE) + ";" + (A[i] >= 0 ? "left:50%;width:" + w + "%" : "right:50%;width:" + w + "%");
        var lab = bw.appendChild(el("span", "", (A[i] > 0 ? "+" : "") + A[i].toFixed(2))); lab.style.cssText = "position:absolute;" + (A[i] >= 0 ? "left:4px" : "right:4px") + ";top:2px;font:700 15px var(--mono)";
        row.addEventListener("click", function () { r[i] = 1 - r[i]; draw(); });
        chips.appendChild(row);
      });
      ro.s.mu.textContent = mu.toFixed(3); ro.s.sd.textContent = s.toFixed(3);
      ro.s.A.textContent = "(" + A.map(function (a) { return (a > 0 ? "+" : "") + a.toFixed(2); }).join(", ") + ")";
      var k = r.reduce(function (a, b) { return a + b; }, 0);
      if (s === 0) say.innerHTML = "<span class='pink'><b>Every reward is the same:</b></span> every Â = 0, and this prompt teaches <b>nothing</b>. Too easy or too hard for the current model.";
      else if (k === 1) say.innerHTML = "A rare success counts for a lot: the one right answer gets " + A[r.indexOf(1)].toFixed(2) + ", each wrong one " + A[r.indexOf(0)].toFixed(2) + ".";
      else say.innerHTML = "Right answers are pushed up, wrong ones down. The group mean is the baseline: no critic needed.";
      var qq = +q.input.value, nn = r.length, pd = Math.pow(qq, nn) + Math.pow(1 - qq, nn);
      dead.innerHTML = "P(a group of " + nn + " gives no gradient) = q<sup>" + nn + "</sup> + (1−q)<sup>" + nn + "</sup> = <b class='pink'>" + pd.toFixed(3) + "</b>";
    }
    G.input.addEventListener("change", function () { setR(r); draw(); });
    sd.input.addEventListener("change", draw);
    q.input.addEventListener("input", draw);
    bOne.addEventListener("click", function () { setR([1]); draw(); });
    bAll.addEventListener("click", function () { setR(r.map(function () { return 1; }).concat([1, 1, 1, 1, 1, 1, 1, 1])); draw(); });
    bNone.addEventListener("click", function () { setR([]); draw(); });
    setR(r0); draw();
    return draw;
  };

  /* ---------------- build every Chapter 11 demo on the page ---------------- */
  var redraws = [];
  document.querySelectorAll(".demo[data-c11]").forEach(function (d) {
    var b = builders[d.getAttribute("data-c11")];
    if (!b) { d.textContent = "Unknown demo: " + d.getAttribute("data-c11"); return; }
    try { var r = b(d); if (r) redraws.push(r); } catch (err) { d.textContent = "Demo error: " + err.message; }
  });
  if (document.fonts && document.fonts.ready) document.fonts.ready.then(function () { redraws.forEach(function (r) { r(); }); });
})();
