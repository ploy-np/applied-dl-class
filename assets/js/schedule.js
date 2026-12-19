/* Weekly schedule: reads schedule/<semester>.txt and builds the table in schedule.html.
   Chapter titles, slide links, demo/exercise counts and code files come from index.html
   (the chapter cards and the "Code & labs" rows), so the homepage stays the one source.
   The text format is described at the top of each .txt file. No dependencies.
   Page set-up (in schedule.html):  <body data-semester="2026-2nd" data-repo="owner/repo">
   URL options:  ?s=2025-2nd  opens an archived semester;  ?today=2027-01-13  fakes today's date. */
(function () {
  "use strict";

  // fallback only, used if index.html cannot be read
  var CHAPTERS = {
    1: ["Foundations of Machine Learning", "ch01-foundations"],
    2: ["Neural Networks and Backpropagation", "ch02-neural-networks"],
    3: ["Training Deep Networks in Practice", "ch03-training-practice"],
    4: ["Convolutional Neural Networks", "ch04-cnns"],
    5: ["Modern CNN Architectures and Transfer Learning", "ch05-modern-cnns"],
    6: ["Object Detection and Image Segmentation", "ch06-detection-segmentation"],
    7: ["Text Representation and Recurrent Neural Networks", "ch07-text-rnns"],
    8: ["Attention and the Transformer", "ch08-transformers"],
    9: ["Graph Neural Networks", "ch09-gnns"],
    10: ["Pre-training, Large Language Models, and Multimodal Learning", "ch10-llms"],
    11: ["Deep Reinforcement Learning and LLM Post-Training", "ch11-deep-rl"],
    12: ["Retrieval-Augmented Generation and LLM Agents", "ch12-rag-agents"]
  };
  var HEADER_KEYS = ["semester", "year", "time", "room", "announcement"];
  var WEEK_KEYS = ["week", "date", "kind", "title", "lesson", "note", "materials", "activities", "due", "present"];
  var KINDS = ["", "exam", "break", "guest"];
  var MONTHS = { jan: 0, feb: 1, mar: 2, apr: 3, may: 4, jun: 5, jul: 6, aug: 7, sep: 8, oct: 9, nov: 10, dec: 11 };

  var params = new URLSearchParams(location.search);
  var body = document.body;
  var semester = (params.get("s") || body.getAttribute("data-semester") || "").replace(/[^A-Za-z0-9_-]/g, "");
  var file = "schedule/" + semester + ".txt";
  var warnings = [];

  function $(id) { return document.getElementById(id); }
  function esc(s) { return s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;"); }

  /* ---------- inline text: [text](url) and **bold** ---------- */
  function inline(raw, line) {
    if (/\[[^\]]*\]\([^)]*$/.test(raw) || /\[[^\]]*$/.test(raw)) warn(line, "a link is missing its closing bracket: " + raw);
    var out = esc(raw);
    out = out.replace(/\[([^\]]+)\]\(([^)\s]*)\)/g, function (m, text, url) {
      if (/^todo/i.test(url) || url === "") return '<span class="todo" title="link coming soon">' + text + "</span>";
      if (!/^(https?:\/\/|mailto:|[\w.\/#-]+$)/i.test(url)) { warn(line, "not a web link: " + url); return text; }
      var ext = /^https?:/i.test(url) ? ' target="_blank" rel="noopener"' : "";
      return '<a href="' + url + '"' + ext + ">" + text + "</a>";
    });
    return out.replace(/\*\*([^*]+)\*\*/g, "<b>$1</b>");
  }
  function warn(line, msg) { warnings.push("line " + line + ": " + msg); }

  /* ---------- parser ---------- */
  function parse(text) {
    var blocks = [{ fields: {}, line: 1 }], cur = blocks[0], lastKey = null;
    text.split(/\r?\n/).forEach(function (rawLine, i) {
      var n = i + 1, s = rawLine.trim();
      if (s === "" || s.charAt(0) === "#") return;
      if (/^-{3,}$/.test(s)) { cur = { fields: {}, line: n }; blocks.push(cur); lastKey = null; return; }
      var item = s.match(/^[-*]\s+(.*)$/);
      if (item) {
        if (!lastKey) { warn(n, "a list item with no key above it"); return; }
        cur.fields[lastKey].push({ text: item[1], line: n });
        return;
      }
      var kv = s.match(/^([A-Za-z]+)\s*:\s*(.*)$/);
      var allowed = blocks.length === 1 ? HEADER_KEYS : WEEK_KEYS;
      if (kv && allowed.indexOf(kv[1].toLowerCase()) >= 0) {
        lastKey = kv[1].toLowerCase();
        cur.fields[lastKey] = kv[2] ? [{ text: kv[2], line: n }] : [];
        return;
      }
      if (kv && /^[a-z]+$/i.test(kv[1]) && !/^https?$/i.test(kv[1])) warn(n, 'unknown key "' + kv[1] + '" (ignored)');
      else warn(n, "not understood (missing a key, or a \"- \" in front?): " + s);
      lastKey = null;
    });
    var header = {};
    Object.keys(blocks[0].fields).forEach(function (k) { header[k] = (blocks[0].fields[k][0] || {}).text || ""; });
    return { header: header, weeks: blocks.slice(1).filter(function (b) { return Object.keys(b.fields).length; }) };
  }

  function first(b, k) { var v = b.fields[k]; return v && v.length ? v[0].text : ""; }

  /* ---------- dates: "6 Jan" + year; a month that goes backwards moves to the next year ---------- */
  function assignDates(weeks, year) {
    var y = parseInt(year, 10), prevMonth = -1;
    weeks.forEach(function (b) {
      var d = first(b, "date"), m = d.match(/^(\d{1,2})\s+([A-Za-z]{3})/);
      if (!d) return;
      if (!m || !(m[2].toLowerCase() in MONTHS)) { warn(b.fields.date[0].line, 'date should look like "6 Jan": ' + d); return; }
      var mon = MONTHS[m[2].toLowerCase()];
      if (prevMonth >= 0 && mon < prevMonth) y += 1;
      prevMonth = mon;
      if (!isNaN(y)) b.when = new Date(y, mon, parseInt(m[1], 10));
    });
  }
  function today() {
    var t = params.get("today"), m = t && t.match(/^(\d{4})-(\d{2})-(\d{2})$/);
    var d = m ? new Date(+m[1], +m[2] - 1, +m[3]) : new Date();
    return new Date(d.getFullYear(), d.getMonth(), d.getDate());
  }

  /* ---------- chapters from index.html ---------- */
  function readIndex(html) {
    var doc = new DOMParser().parseFromString(html, "text/html");
    doc.querySelectorAll("article.ch").forEach(function (card) {
      var n = parseInt(((card.querySelector(".num") || {}).textContent || "").replace(/\D/g, ""), 10);
      var link = card.querySelector('.actions a.btn[href$=".html"]');
      var title = card.querySelector("h3");
      if (!n || !link || !title) return;
      CHAPTERS[n] = [title.textContent.trim(), link.getAttribute("href").replace(/\.html$/, "")];
      CHAPTERS[n].meta = Array.prototype.map.call(card.querySelectorAll(".meta .pill"), function (p) { return p.textContent.trim(); });
    });
    doc.querySelectorAll(".code-row:not(.soon)").forEach(function (row) {
      var n = parseInt(((row.querySelector(".num") || {}).textContent || "").replace(/\D/g, ""), 10);
      if (!n || !CHAPTERS[n]) return;
      var files = Array.prototype.map.call(row.querySelectorAll("li a[href]"), function (a) { return [a.textContent.trim(), a.getAttribute("href")]; });
      var zip = files.filter(function (f) { return /\.zip$/i.test(f[1]); });
      CHAPTERS[n].code = zip.length ? zip : files;
    });
  }
  function chapterMaterials(entries) {
    var out = [];
    (entries || []).forEach(function (e) {
      var m = e.text.match(/^ch(?:apter)?\s*0*(\d{1,2})$/i), c = m && CHAPTERS[+m[1]];
      if (!c) return;
      var tag = entries.filter(function (x) { return /^ch/i.test(x.text); }).length > 1 ? "Ch" + (+m[1]) + " " : "";
      out.push('<div class="auto"><a href="' + c[1] + '.html">' + tag + "Slides</a>" +
        (c.meta && c.meta.length ? ' <span class="meta">(' + esc(c.meta.join(", ")) + ")</span>" : "") + "</div>");
      if (c.code && c.code.length) out.push('<div class="auto">' + tag + "Code: " + c.code.map(function (f) {
        return '<a href="' + esc(f[1]) + '" download>' + esc(f[0]) + "</a>"; }).join(" · ") + "</div>");
    });
    return out.join("");
  }

  /* ---------- rendering ---------- */
  function lessonHTML(entry) {
    var m = entry.text.match(/^ch(?:apter)?\s*0*(\d{1,2})$/i);
    if (m && CHAPTERS[+m[1]]) {
      var c = CHAPTERS[+m[1]];
      return '<a class="lesson-ch" href="' + c[1] + '.html"><b>Ch' + (+m[1]) + ":</b> " + esc(c[0]) + "</a>";
    }
    if (m) warn(entry.line, "there is no chapter " + m[1]);
    return inline(entry.text, entry.line);
  }
  function list(entries, fn) {
    if (!entries || !entries.length) return "";
    if (entries.length === 1) return "<div>" + fn(entries[0]) + "</div>";
    return "<ul>" + entries.map(function (e) { return "<li>" + fn(e) + "</li>"; }).join("") + "</ul>";
  }
  function inl(e) { return inline(e.text, e.line); }

  function rowHTML(b) {
    var kind = first(b, "kind").toLowerCase();
    if (KINDS.indexOf(kind) < 0) { warn(b.fields.kind[0].line, 'kind should be exam, break or guest: "' + kind + '"'); kind = ""; }
    var week = esc(first(b, "week")), date = esc(first(b, "date"));
    var cls = ["k-" + (kind || "class")];
    if (b.isNow) cls.push("now");
    if (b.isPast) cls.push("past");
    var head = '<td class="c-week" data-label="Week">' + week + (b.isNow ? '<span class="now-tag">this week</span>' : "") + "</td>" +
               '<td class="c-date" data-label="Date">' + date + "</td>";
    if (kind === "break") {
      var title = first(b, "title") || "No class";
      return '<tr class="' + cls.join(" ") + '"' + (b.isNow ? ' id="now"' : "") + ">" + head +
        '<td class="c-break" colspan="3">' + inline(title, (b.fields.title || [{ line: b.line }])[0].line) + "</td></tr>";
    }
    var lesson = list(b.fields.lesson, lessonHTML);
    if (kind === "guest") lesson += '<div><span class="pill blue">Invited speaker</span></div>';
    if (b.fields.note) lesson += '<div class="note">' + b.fields.note.map(inl).join("<br>") + "</div>";
    var materials = list(b.fields.materials, inl);
    if (kind === "exam" && materials) materials = '<div class="scope-label">Scope</div>' + materials;
    else materials = chapterMaterials(b.fields.lesson) + materials;
    var acts = list(b.fields.activities, inl);
    (b.fields.present || []).forEach(function (e) { acts += '<div><span class="pill pink">' + inl(e) + "</span></div>"; });
    (b.fields.due || []).forEach(function (e) { acts += '<div><span class="pill yellow">Due: ' + inl(e) + "</span></div>"; });
    return '<tr class="' + cls.join(" ") + '"' + (b.isNow ? ' id="now"' : "") + ">" + head +
      '<td class="c-lesson" data-label="Lesson">' + lesson + "</td>" +
      '<td class="c-mat" data-label="Class materials">' + materials + "</td>" +
      '<td class="c-act" data-label="Activities">' + acts + "</td></tr>";
  }

  function render(text) {
    var data = parse(text), h = data.header;
    assignDates(data.weeks, h.year);
    var t = today(), next = null;
    data.weeks.forEach(function (b) {
      if (!b.when) return;
      if (b.when < t) b.isPast = true;
      else if (!next) next = b;
    });
    // highlight the next class (today included) if it is at most 6 days away
    if (next && (next.when - t) / 864e5 <= 6) next.isNow = true;

    if (h.semester) { $("sched-semester").textContent = "Semester " + h.semester; document.title = "Weekly schedule " + h.semester + " · 2301458 Applied Deep Learning"; }
    $("sched-when").textContent = [h.time, h.room].filter(Boolean).join(" at ");
    if (h.announcement) { var a = $("sched-announce"); a.innerHTML = inline(h.announcement, 0); a.hidden = false; }

    $("sched-body").innerHTML = data.weeks.map(rowHTML).join("");
    var jump = $("sched-jump");
    if (document.getElementById("now")) { jump.hidden = false; }
    showWarnings();
  }

  function showWarnings() {
    var box = $("sched-warn");
    if (!warnings.length) { box.hidden = true; return; }
    box.hidden = false;
    box.innerHTML = "<b>Check " + esc(file) + ":</b><ul>" + warnings.map(function (w) { return "<li>" + esc(w) + "</li>"; }).join("") + "</ul>";
  }

  /* edit link for the GitHub web editor */
  var repo = body.getAttribute("data-repo");
  if (repo && $("sched-edit")) $("sched-edit").href = "https://github.com/" + repo + "/edit/main/" + file;

  if (!semester) { $("sched-body").innerHTML = '<tr><td colspan="5">No semester set.</td></tr>'; return; }
  var indexReady = fetch("index.html", { cache: "no-cache" })
    .then(function (r) { return r.ok ? r.text() : ""; })
    .then(function (h) { if (h) readIndex(h); })
    .catch(function () { /* keep the fallback titles */ });
  fetch(file, { cache: "no-cache" })
    .then(function (r) { if (!r.ok) throw new Error(r.status + " " + r.statusText); return r.text(); })
    .then(function (text) { return indexReady.then(function () { render(text); }); })
    .catch(function (e) {
      var hint = location.protocol === "file:" ? " Opened from a file: run  python3 -m http.server  in this folder and open http://localhost:8000/schedule.html" : "";
      $("sched-body").innerHTML = '<tr><td colspan="5">Could not load ' + esc(file) + " (" + esc(String(e.message || e)) + ")." + esc(hint) + "</td></tr>";
    });
})();
