"""FastAPI app: a local, read-only workbench for the generated artifacts."""

from __future__ import annotations

import difflib
import json
import math
import os
import re
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, Response

from . import data
from .html import badge, btn, esc, figure, fmt, hint, human_size, link, panel, pre, raw, stats, table
from .markdown import render_markdown

PROJECT_ROOT = Path(__file__).resolve().parents[1]

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".gif", ".svg", ".webp"}
TABLE_EXTS = {".csv", ".tsv"}
TEXT_EXTS = {".py", ".md", ".txt", ".yaml", ".yml", ".toml", ".cfg", ".ini", ".log", ".sh", ".bat", ".html", ".css", ".js"}
ZOO_DIR = ("ml_zoo", "output")


def _when(value) -> str:
    if not value:
        return "—"
    return str(value).replace("T", " ")[:19]


def _cv_key(item) -> float:
    info = item[1]
    score = info.get("best_cv_score") if isinstance(info, dict) else None
    return score if isinstance(score, (int, float)) else -1.0


def _metric(value, digits: int = 4) -> str:
    return fmt(value, digits)


def _zoo_cell(column: str, value) -> str:
    if isinstance(value, float):
        if column.endswith("_seconds"):
            return f"{value * 1000:.1f} ms"
        return fmt(value, 4)
    return fmt(value)


def _csv_cell(value: str) -> str:
    text = value.strip()
    if len(text) > 14 and "." in text and ":" not in text:
        try:
            return f"{float(text):.6g}"
        except ValueError:
            pass
    return text[:160]


def _file_glyph(entry: dict) -> str:
    if entry["is_dir"]:
        label = "DIR"
    else:
        ext = entry["ext"].lstrip(".")
        label = (ext or "file").upper()[:4]
    return f'<span class="file-icon">{esc(label)}</span>'


_BI_SLICERS = """
<div class="bi-slicers">
  <div class="slicer">
    <span class="slicer-label">Task</span>
    <div class="seg" id="task-seg">
      <button type="button" data-task="all" class="on">All</button>
      <button type="button" data-task="classification">Classification</button>
      <button type="button" data-task="regression">Regression</button>
      <button type="button" data-task="clustering">Clustering</button>
      <button type="button" data-task="runs">Runs</button>
    </div>
  </div>
  <div class="slicer">
    <label class="slicer-label" for="model-search">Model filter</label>
    <input id="model-search" class="bi-input" type="search" placeholder="filter algorithms…" autocomplete="off">
  </div>
  <div class="slicer">
    <label class="slicer-label" for="run-select">Run</label>
    <select id="run-select" class="bi-select" aria-label="Pipeline run"></select>
  </div>
  <div class="slicer" style="margin-left:auto">
    <span class="slicer-label">Actions</span>
    <div style="display:flex; gap:8px; flex-wrap:wrap">
      <button type="button" id="bi-selection" class="btn sel-chip" hidden></button>
      <a class="btn" href="/api/dashboard" download="dashboard.json">Download JSON</a>
      <button type="button" id="bi-reset" class="btn">Reset filters</button>
    </div>
  </div>
</div>
"""

_BI_SCRIPT = r"""
(function () {
  "use strict";
  var NS = "http://www.w3.org/2000/svg";
  var dataNode = document.getElementById("bi-data");
  if (!dataNode) return;
  var DATA;
  try { DATA = JSON.parse(dataNode.textContent); } catch (err) { return; }

  function defaultState() {
    return {
      task: "all", search: "", cls: "accuracy", reg: "r2",
      sel: null, selScope: null, run: DATA.latest || null,
      sortKey: "accuracy", sortDir: -1
    };
  }
  var state = defaultState();
  var PALETTE = ["#2563eb", "#0ea5e9", "#14b8a6", "#f59e0b", "#8b5cf6", "#ef4444", "#22c55e", "#ec4899", "#f97316", "#06b6d4", "#64748b"];
  var LABELS = { accuracy: "Accuracy", f1: "F1", roc_auc: "ROC-AUC", r2: "R\u00b2", rmse: "RMSE", mae: "MAE", silhouette: "Silhouette", adjusted_rand_index: "Adj. Rand index" };

  function fmt(v, d) {
    if (typeof v !== "number" || !isFinite(v)) return "\u2014";
    return v.toFixed(d === undefined ? 4 : d);
  }
  function esc(s) {
    return String(s).replace(/[&<>"]/g, function (c) {
      return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c];
    });
  }
  function mk(tag, attrs, parent) {
    var n = document.createElementNS(NS, tag);
    if (attrs) Object.keys(attrs).forEach(function (k) { n.setAttribute(k, attrs[k]); });
    if (parent) parent.appendChild(n);
    return n;
  }
  function txt(parent, x, y, str, attrs) {
    var t = mk("text", Object.assign({ x: x, y: y, fill: "#66758c", "font-size": 11 }, attrs || {}), parent);
    t.textContent = str;
    return t;
  }

  var tipEl = document.getElementById("bi-tip");
  function moveTip(ev) {
    if (!tipEl || tipEl.hidden) return;
    var pad = 14, w = tipEl.offsetWidth, h = tipEl.offsetHeight;
    var x = ev.clientX + pad, y = ev.clientY + pad;
    if (x + w > window.innerWidth - 8) x = Math.max(8, ev.clientX - w - pad);
    if (y + h > window.innerHeight - 8) y = Math.max(8, ev.clientY - h - pad);
    tipEl.style.transform = "translate(" + x + "px," + y + "px)";
  }
  function hideTip() { if (tipEl) tipEl.hidden = true; }
  function tip(elm, str) {
    elm.addEventListener("pointerenter", function (ev) {
      if (!tipEl) return;
      tipEl.textContent = str;
      tipEl.hidden = false;
      moveTip(ev);
    });
    elm.addEventListener("pointermove", moveTip);
    elm.addEventListener("pointerleave", hideTip);
  }
  function pick(name, scope) {
    if (state.sel === name && state.selScope === scope) {
      state.sel = null;
    } else {
      state.sel = name;
      state.selScope = scope;
    }
    renderAll();
  }
  function pickRun(name) {
    state.run = name;
    var select = document.getElementById("run-select");
    if (select && select.value !== name) select.value = name;
    renderRuns();
    updateChip();
  }
  function makeSvg(w, h, label) {
    var s = mk("svg", { viewBox: "0 0 " + w + " " + h, role: "img", "aria-label": label || "chart" });
    s.classList.add("chart-svg");
    return s;
  }
  function empty(box, msg) {
    if (box) box.innerHTML = '<div class="chart-empty">' + esc(msg) + "</div>";
  }
  function q(sel) { return document.querySelector(sel); }
  function cls() { return DATA.classification || { results: [] }; }
  function reg() { return DATA.regression || { results: [] }; }
  function clu() { return DATA.clustering || { results: [] }; }
  function filtered(rows, key) {
    var needle = state.search.trim().toLowerCase();
    var out = (rows || []).filter(function (r) { return r && typeof r === "object"; });
    if (!needle) return out;
    return out.filter(function (r) {
      return String(r[key || "algorithm"] || "").toLowerCase().indexOf(needle) >= 0;
    });
  }
  function niceMax(v) {
    if (!isFinite(v) || v <= 0) return 1;
    var mag = Math.pow(10, Math.floor(Math.log10(v)));
    var n = v / mag;
    var step = n <= 1 ? 1 : n <= 2 ? 2 : n <= 5 ? 5 : 10;
    return step * mag;
  }
  function tickValues(min, max, count) {
    var step = (max - min) / count;
    var out = [];
    for (var i = 0; i <= count; i++) out.push(min + i * step);
    return out;
  }
  function logTicks(min, max) {
    var out = [];
    var lo = Math.floor(Math.log10(min));
    var hi = Math.ceil(Math.log10(max));
    for (var e = lo; e <= hi; e++) {
      [1, 2].forEach(function (m) {
        var v = m * Math.pow(10, e);
        if (v >= min * 0.7 && v <= max * 1.4) out.push(v);
      });
    }
    return out.length ? out : [min, (min + max) / 2, max];
  }
  function shortRun(name) {
    var m = /^run_(\d{4})(\d{2})(\d{2})-(\d{2})(\d{2})/.exec(name || "");
    return m ? m[2] + "-" + m[3] + " " + m[4] + ":" + m[5] : String(name || "");
  }

  function barChart(box, rows, opt) {
    if (!box) return;
    if (!rows.length) { empty(box, opt.empty || "No data for this filter."); return; }
    var rowH = 29, W = 700, m = { t: 20, r: 70, b: 8, l: 190 };
    var H = m.t + m.b + rows.length * rowH;
    var svg = makeSvg(W, H, opt.title);
    var max = niceMax(Math.max.apply(null, rows.map(function (r) { return Math.max(0, r[opt.value] || 0); })));
    var plotW = W - m.l - m.r;
    for (var i = 0; i <= 4; i++) {
      var gx = m.l + (plotW * i) / 4;
      mk("line", { x1: gx, y1: m.t, x2: gx, y2: H - m.b, stroke: "#eef2f8", "stroke-width": 1 }, svg);
      txt(svg, gx, m.t - 7, fmt(max * i / 4, 2), { "text-anchor": "middle", "font-size": 10 });
    }
    var sel = state.selScope === opt.scope ? state.sel : null;
    rows.forEach(function (r, idx) {
      var y = m.t + idx * rowH + 5;
      var value = r[opt.value] || 0;
      var w = Math.max(2, (plotW * value) / max);
      var name = r[opt.label];
      var dim = !!(sel && name !== sel);
      var isSel = sel === name;
      txt(svg, m.l - 10, y + 13, name, { "text-anchor": "end", "font-size": 11.5, fill: dim ? "#aab6c8" : "#334155" });
      var bar = mk("rect", {
        x: m.l, y: y, width: w, height: rowH - 13, rx: 4,
        fill: opt.color ? opt.color(r) : "#93b4f5",
        "fill-opacity": dim ? 0.22 : 0.9,
        stroke: isSel ? "#1d4ed8" : "none",
        "stroke-width": isSel ? 1.5 : 0
      }, svg);
      if (opt.onPick) {
        bar.style.cursor = "pointer";
        bar.addEventListener("click", function () { opt.onPick(name); });
      }
      tip(bar, name + " \u2014 " + (opt.title || opt.value) + ": " + fmt(value) + (opt.extra ? " \u00b7 " + opt.extra(r) : ""));
      txt(svg, m.l + w + 8, y + 12, fmt(value), { "font-size": 11, fill: dim ? "#aab6c8" : "#475569" });
    });
    box.replaceChildren(svg);
  }

  function scatterChart(box, rows, opt) {
    if (!box) return;
    if (!rows.length) { empty(box, opt.empty || "No data for this filter."); return; }
    var W = 700, H = 300, m = { t: 18, r: 20, b: 44, l: 58 };
    var svg = makeSvg(W, H, opt.title);
    var xs = rows.map(function (r) { return r[opt.x]; }).filter(function (v) { return typeof v === "number" && isFinite(v); });
    var ys = rows.map(function (r) { return r[opt.y]; }).filter(function (v) { return typeof v === "number" && isFinite(v); });
    if (!xs.length || !ys.length) { empty(box, opt.empty || "Not enough numeric data."); return; }
    var log = opt.logX && Math.min.apply(null, xs) > 0 && Math.max.apply(null, xs) / Math.min.apply(null, xs) > 15;
    var xv = function (v) { return log ? Math.log10(v) : v; };
    var xmin = Math.min.apply(null, xs), xmax = Math.max.apply(null, xs);
    var xa = xv(xmin), xb = xv(xmax);
    if (xa === xb) { xa -= 0.5; xb += 0.5; }
    var padX = (xb - xa) * 0.08; xa -= padX; xb += padX;
    var ymin = Math.min.apply(null, ys), ymax = Math.max.apply(null, ys);
    var padY = (ymax - ymin || 0.02) * 0.14;
    var ya = ymin - padY, yb = ymax + padY;
    var plotW = W - m.l - m.r, plotH = H - m.t - m.b;
    var X = function (v) { return m.l + ((xv(v) - xa) / (xb - xa)) * plotW; };
    var Y = function (v) { return m.t + (1 - (v - ya) / (yb - ya)) * plotH; };
    tickValues(ya, yb, 4).forEach(function (v) {
      var y = Y(v);
      mk("line", { x1: m.l, y1: y, x2: W - m.r, y2: y, stroke: "#eef2f8" }, svg);
      txt(svg, m.l - 8, y + 4, fmt(v, opt.yDigits === undefined ? 3 : opt.yDigits), { "text-anchor": "end", "font-size": 10 });
    });
    (log ? logTicks(xmin, xmax) : tickValues(xa, xb, 4)).forEach(function (v) {
      var x = X(v);
      if (x < m.l - 1 || x > W - m.r + 1) return;
      mk("line", { x1: x, y1: m.t, x2: x, y2: H - m.b, stroke: "#f4f7fb" }, svg);
      txt(svg, x, H - m.b + 16, fmt(v, opt.xDigits === undefined ? 3 : opt.xDigits), { "text-anchor": "middle", "font-size": 10 });
    });
    txt(svg, m.l + plotW / 2, H - 6, opt.xLabel, { "text-anchor": "middle", "font-size": 10.5 });
    var yMid = m.t + plotH / 2;
    txt(svg, 14, yMid, opt.yLabel, { "text-anchor": "middle", "font-size": 10.5, transform: "rotate(-90 14 " + yMid + ")" });
    var sel = state.selScope === opt.scope ? state.sel : null;
    rows.forEach(function (r) {
      if (typeof r[opt.x] !== "number" || typeof r[opt.y] !== "number") return;
      var cx = X(r[opt.x]), cy = Y(r[opt.y]);
      var rad = opt.r ? Math.max(5, opt.r(r)) : 6;
      var name = r[opt.label];
      var dim = !!(sel && name !== sel);
      var isSel = sel === name;
      var c = mk("circle", {
        cx: cx, cy: cy, r: rad,
        fill: opt.color ? opt.color(r) : "#2563eb",
        "fill-opacity": dim ? 0.18 : 0.82,
        stroke: isSel ? "#1d4ed8" : "#fff",
        "stroke-width": isSel ? 2.4 : 1.5
      }, svg);
      if (opt.onPick) {
        c.style.cursor = "pointer";
        c.addEventListener("click", function () { opt.onPick(name); });
      }
      tip(c, name + " \u2014 " + opt.xLabel + " " + fmt(r[opt.x]) + ", " + opt.yLabel + " " + fmt(r[opt.y]));
    });
    if (opt.labelBest) {
      var best = rows.filter(function (r) { return typeof r[opt.y] === "number"; }).reduce(function (a, b) { return b[opt.y] > a[opt.y] ? b : a; });
      txt(svg, X(best[opt.x]) - 6, Y(best[opt.y]) - 11, best[opt.label], { "text-anchor": "end", "font-size": 10, fill: "#1d4ed8", "font-weight": 650 });
    }
    box.replaceChildren(svg);
  }

  function lineChart(box, runs, selectedRun) {
    if (!box) return;
    if (!runs.length) { empty(box, "No pipeline runs yet \u2014 train one with `python -m mlpipeline train`."); return; }
    var W = 700, H = 280, m = { t: 34, r: 22, b: 42, l: 48 };
    var svg = makeSvg(W, H, "Run metrics over time");
    var series = [
      { key: "accuracy", label: "Accuracy", color: "#2563eb" },
      { key: "f1", label: "F1", color: "#0ea5e9" },
      { key: "roc_auc", label: "ROC-AUC", color: "#14b8a6" }
    ].filter(function (s) {
      return runs.some(function (r) { return typeof r[s.key] === "number"; });
    });
    var vals = [];
    runs.forEach(function (r) { series.forEach(function (s) { if (typeof r[s.key] === "number") vals.push(r[s.key]); }); });
    var lo = Math.min.apply(null, vals), hi = 1;
    var pad = Math.max(0.004, (hi - lo) * 0.2);
    lo = Math.max(0, lo - pad);
    var plotW = W - m.l - m.r, plotH = H - m.t - m.b;
    var X = function (i) { return runs.length === 1 ? m.l + plotW / 2 : m.l + (plotW * i) / (runs.length - 1); };
    var Y = function (v) { return m.t + (1 - (v - lo) / (hi - lo)) * plotH; };
    tickValues(lo, hi, 4).forEach(function (v) {
      var y = Y(v);
      mk("line", { x1: m.l, y1: y, x2: W - m.r, y2: y, stroke: "#eef2f8" }, svg);
      txt(svg, m.l - 8, y + 4, fmt(v, 3), { "text-anchor": "end", "font-size": 10 });
    });
    runs.forEach(function (r, i) {
      var anchor = runs.length === 1 ? "middle" : i === 0 ? "start" : i === runs.length - 1 ? "end" : "middle";
      txt(svg, X(i), H - m.b + 16, shortRun(r.name), { "text-anchor": anchor, "font-size": 9.5 });
    });
    series.forEach(function (s, si) {
      var pts = [];
      runs.forEach(function (r, i) { if (typeof r[s.key] === "number") pts.push([X(i), Y(r[s.key]), r]); });
      if (pts.length > 1) {
        mk("polyline", { points: pts.map(function (p) { return p[0] + "," + p[1]; }).join(" "), fill: "none", stroke: s.color, "stroke-width": 2, "stroke-linejoin": "round" }, svg);
      }
      pts.forEach(function (p) {
        var isSel = selectedRun === p[2].name;
        var dim = !!selectedRun && !isSel;
        var c = mk("circle", {
          cx: p[0], cy: p[1], r: isSel ? 5.5 : dim ? 3.2 : 4,
          fill: s.color, "fill-opacity": dim ? 0.3 : 1,
          stroke: isSel ? "#1d4ed8" : "#fff",
          "stroke-width": isSel ? 2 : 1.5
        }, svg);
        c.style.cursor = "pointer";
        c.addEventListener("click", function () { pickRun(p[2].name); });
        tip(c, shortRun(p[2].name) + " \u2014 " + s.label + ": " + fmt(p[2][s.key]) + "\nclick to inspect this run");
      });
      mk("rect", { x: m.l + si * 112, y: 12, width: 10, height: 10, rx: 2, fill: s.color }, svg);
      txt(svg, m.l + si * 112 + 15, 21, s.label, { "font-size": 10.5 });
    });
    if (runs.length === 1) {
      txt(svg, W - m.r, m.t + 4, "1 run \u2014 train another to see a trend", { "text-anchor": "end", "font-size": 10.5, fill: "#94a3b8" });
    }
    box.replaceChildren(svg);
  }

  function renderClassifiers() {
    var rows = filtered(cls().results);
    var metric = state.cls;
    rows.sort(function (a, b) { return (b[metric] || 0) - (a[metric] || 0); });
    var best = rows.length ? rows[0][metric] : null;
    barChart(q("#chart-classifiers"), rows, {
      value: metric, label: "algorithm", title: LABELS[metric], scope: "classification",
      color: function (r) { return r[metric] === best ? "#2563eb" : "#9db9f7"; },
      extra: function (r) { return "F1 " + fmt(r.f1) + " \u00b7 AUC " + fmt(r.roc_auc); },
      onPick: function (name) { pick(name, "classification"); }
    });
  }

  function renderClassScatter() {
    var rows = filtered(cls().results).filter(function (r) { return typeof r.fit_seconds === "number"; });
    scatterChart(q("#chart-class-scatter"), rows, {
      x: "fit_seconds", y: "accuracy", label: "algorithm", scope: "classification",
      xLabel: "fit time (s, log)", yLabel: "accuracy",
      logX: true, xDigits: 3, yDigits: 3, title: "Accuracy vs fit time", labelBest: true,
      color: function (r) { return r.algorithm === cls().best_model ? "#2563eb" : "#7aa2f7"; },
      onPick: function (name) { pick(name, "classification"); }
    });
  }

  function runByName(name) {
    return (DATA.runs || []).filter(function (r) { return r.name === name; })[0] || null;
  }

  function candidateRows() {
    var run = state.run ? runByName(state.run) : null;
    var source = run && run.candidates ? run.candidates : (DATA.candidates || []);
    return filtered(source, "model").filter(function (r) { return typeof r.cv_score === "number"; });
  }

  function updateCandSub() {
    var el = document.getElementById("cand-sub");
    if (!el) return;
    var run = state.run ? runByName(state.run) : null;
    el.textContent = run ? "run " + shortRun(run.name) + " \u00b7 mean CV score" : "no pipeline runs yet";
  }

  function renderRuns() {
    lineChart(q("#chart-runs"), DATA.runs || [], state.run);
    var rows = candidateRows();
    rows.sort(function (a, b) { return b.cv_score - a.cv_score; });
    var best = rows.length ? rows[0].cv_score : null;
    var shaped = rows.map(function (r) { return Object.assign({}, r, { algorithm: r.model }); });
    barChart(q("#chart-candidates"), shaped, {
      value: "cv_score", label: "algorithm", title: "Best CV score", scope: "classification",
      color: function (r) { return r.cv_score === best ? "#0ea5e9" : "#a8cdf3"; },
      extra: function (r) { return (r.n_candidates || "?") + " combos"; },
      onPick: function (name) { pick(name, "classification"); }
    });
    updateCandSub();
  }

  var COLS = [
    { key: "algorithm", label: "Algorithm", num: false },
    { key: "accuracy", label: "Accuracy", num: true, digits: 4 },
    { key: "f1", label: "F1", num: true, digits: 4 },
    { key: "roc_auc", label: "ROC-AUC", num: true, digits: 4 },
    { key: "fit_seconds", label: "Fit time", num: true, digits: 1, ms: true }
  ];

  function cellText(col, r) {
    var v = r[col.key];
    if (col.ms && typeof v === "number") return fmt(v * 1000, 1) + " ms";
    if (typeof v === "number") return fmt(v, col.digits);
    return "\u2014";
  }

  function scorecardRows() {
    var rows = filtered(cls().results);
    var key = state.sortKey, dir = state.sortDir;
    rows.sort(function (a, b) {
      if (key === "algorithm") return dir * String(a.algorithm).localeCompare(String(b.algorithm));
      var av = typeof a[key] === "number" ? a[key] : null;
      var bv = typeof b[key] === "number" ? b[key] : null;
      if (av === null && bv === null) return 0;
      if (av === null) return 1;
      if (bv === null) return -1;
      return dir * (av - bv);
    });
    return rows;
  }

  function renderScorecard() {
    var host = q("#scorecard");
    if (!host) return;
    var rows = scorecardRows();
    if (!rows.length) {
      host.innerHTML = '<div class="chart-empty">No classifiers match the filter.</div>';
      return;
    }
    var best = null;
    rows.forEach(function (r) {
      if (typeof r.accuracy === "number" && (best === null || r.accuracy > best)) best = r.accuracy;
    });
    var head = COLS.map(function (col) {
      var active = col.key === state.sortKey;
      var arrow = active ? (state.sortDir > 0 ? " \u25b2" : " \u25bc") : "";
      var cls = (col.num ? "num" : "") + (active ? " sorted" : "");
      var aria = active ? (state.sortDir > 0 ? "ascending" : "descending") : "none";
      return '<th data-key="' + col.key + '" class="' + cls + '" aria-sort="' + aria + '">' +
        esc(col.label) + arrow + "</th>";
    }).join("");
    var sel = state.selScope === "classification" ? state.sel : null;
    var body = rows.map(function (r) {
      var cls = "row";
      if (sel && r.algorithm === sel) cls += " sel";
      if (sel && r.algorithm !== sel) cls += " dim";
      var cells = COLS.map(function (col) {
        if (col.key === "algorithm") {
          var tag = (typeof r.accuracy === "number" && r.accuracy === best)
            ? ' <span class="badge green">best</span>' : "";
          return '<td class="algo">' + esc(r.algorithm) + tag + "</td>";
        }
        return '<td class="num">' + esc(cellText(col, r)) + "</td>";
      }).join("");
      return '<tr class="' + cls + '" data-algo="' + esc(r.algorithm) + '">' + cells + "</tr>";
    }).join("");
    host.innerHTML = '<div class="table-wrap"><table class="scorecard-table"><thead><tr>' +
      head + "</tr></thead><tbody>" + body + "</tbody></table></div>";
    Array.prototype.forEach.call(host.querySelectorAll("th[data-key]"), function (th) {
      th.addEventListener("click", function () {
        var key = th.getAttribute("data-key");
        if (state.sortKey === key) state.sortDir = -state.sortDir;
        else { state.sortKey = key; state.sortDir = key === "algorithm" ? 1 : -1; }
        renderScorecard();
      });
    });
    Array.prototype.forEach.call(host.querySelectorAll("tbody tr"), function (tr) {
      tr.addEventListener("click", function () { pick(tr.getAttribute("data-algo"), "classification"); });
    });
  }

  function csvCell(v) {
    if (v === null || v === undefined) return "";
    if (typeof v === "number") return isFinite(v) ? v : "";
    var s = String(v);
    return /[",\n]/.test(s) ? '"' + s.replace(/"/g, '""') + '"' : s;
  }

  function exportCsv() {
    var rows = scorecardRows();
    var lines = ["algorithm,accuracy,f1,roc_auc,fit_seconds"];
    rows.forEach(function (r) {
      lines.push([r.algorithm, r.accuracy, r.f1, r.roc_auc, r.fit_seconds].map(csvCell).join(","));
    });
    var blob = new Blob([lines.join("\n") + "\n"], { type: "text/csv;charset=utf-8" });
    var url = URL.createObjectURL(blob);
    var a = document.createElement("a");
    a.href = url;
    a.download = "classifiers.csv";
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    setTimeout(function () { URL.revokeObjectURL(url); }, 1000);
  }

  function updateChip() {
    var chip = document.getElementById("bi-selection");
    if (!chip) return;
    chip.hidden = !state.sel;
    if (state.sel) {
      chip.textContent = "Selected: " + state.sel + "  \u00d7";
      chip.title = "Clear cross-filter";
    }
  }

  function renderRegression() {
    var rows = filtered(reg().results);
    var metric = state.reg;
    rows.sort(function (a, b) { return metric === "rmse" ? (a.rmse || 0) - (b.rmse || 0) : (b.r2 || 0) - (a.r2 || 0); });
    var best = rows.length ? rows[0][metric] : null;
    barChart(q("#chart-regression"), rows, {
      value: metric, label: "algorithm", title: LABELS[metric], scope: "regression",
      color: function (r) { return r[metric] === best ? "#0f766e" : "#99d5cd"; },
      extra: function (r) { return "R\u00b2 " + fmt(r.r2) + " \u00b7 RMSE " + fmt(r.rmse, 2); },
      onPick: function (name) { pick(name, "regression"); }
    });
  }

  function renderClusters() {
    var rows = filtered(clu().results);
    var colors = {};
    rows.forEach(function (r, i) { colors[r.algorithm] = PALETTE[i % PALETTE.length]; });
    scatterChart(q("#chart-clusters"), rows, {
      x: "silhouette", y: "adjusted_rand_index", label: "algorithm", scope: "clustering",
      xLabel: "silhouette", yLabel: "adj. Rand index", xDigits: 3, yDigits: 3,
      title: "Cluster separation vs agreement",
      r: function (r) { return 5 + (r.clusters || 0) * 1.7; },
      color: function (r) { return colors[r.algorithm]; },
      onPick: function (name) { pick(name, "clustering"); }
    });
    var legend = q("#legend-clusters");
    if (legend) {
      legend.innerHTML = rows.map(function (r) {
        return '<span><i style="background:' + colors[r.algorithm] + '"></i>' + esc(r.algorithm) + " \u00b7 " + (r.clusters || 0) + " clusters</span>";
      }).join("");
    }
  }

  function applyTask() {
    var buttons = document.querySelectorAll("#task-seg button");
    Array.prototype.forEach.call(buttons, function (b) {
      b.classList.toggle("on", b.getAttribute("data-task") === state.task);
    });
    var cards = document.querySelectorAll(".bi-card[data-section]");
    Array.prototype.forEach.call(cards, function (card) {
      card.hidden = !(state.task === "all" || card.getAttribute("data-section") === state.task);
    });
  }

  function renderAll() {
    renderClassifiers();
    renderClassScatter();
    renderRuns();
    renderRegression();
    renderClusters();
    renderScorecard();
    updateChip();
  }

  function initRunSelect() {
    var select = document.getElementById("run-select");
    if (!select) return;
    var runs = DATA.runs || [];
    if (!runs.length) {
      select.innerHTML = '<option value="">no runs yet</option>';
      select.disabled = true;
      return;
    }
    select.innerHTML = runs.slice().reverse().map(function (r) {
      return '<option value="' + esc(r.name) + '">' + esc(shortRun(r.name)) +
        " \u00b7 acc " + fmt(r.accuracy, 3) + "</option>";
    }).join("");
    select.value = state.run || runs[runs.length - 1].name;
  }

  function bind() {
    var seg = document.getElementById("task-seg");
    if (seg) seg.addEventListener("click", function (ev) {
      var btn = ev.target.closest ? ev.target.closest("button[data-task]") : null;
      if (!btn) return;
      state.task = btn.getAttribute("data-task");
      if (history.replaceState) history.replaceState(null, "", "#" + state.task);
      applyTask();
    });
    var search = document.getElementById("model-search");
    if (search) search.addEventListener("input", function () {
      state.search = search.value;
      renderAll();
    });
    var clsSelect = document.getElementById("metric-classification");
    if (clsSelect) clsSelect.addEventListener("change", function () { state.cls = clsSelect.value; renderClassifiers(); });
    var regSelect = document.getElementById("metric-regression");
    if (regSelect) regSelect.addEventListener("change", function () { state.reg = regSelect.value; renderRegression(); });
    var runSelect = document.getElementById("run-select");
    if (runSelect) runSelect.addEventListener("change", function () { pickRun(runSelect.value); });
    var exportBtn = document.getElementById("export-csv");
    if (exportBtn) exportBtn.addEventListener("click", exportCsv);
    var chip = document.getElementById("bi-selection");
    if (chip) chip.addEventListener("click", function () {
      state.sel = null;
      state.selScope = null;
      renderAll();
    });
    var reset = document.getElementById("bi-reset");
    if (reset) reset.addEventListener("click", function () {
      state = defaultState();
      if (search) search.value = "";
      if (clsSelect) clsSelect.value = "accuracy";
      if (regSelect) regSelect.value = "r2";
      if (runSelect) runSelect.value = state.run || "";
      if (history.replaceState) history.replaceState(null, "", "#all");
      applyTask();
      renderAll();
    });
  }

  var hash = (location.hash || "").replace("#", "");
  if (["classification", "regression", "clustering", "runs"].indexOf(hash) >= 0) state.task = hash;
  window.addEventListener("hashchange", function () {
    var h = (location.hash || "").replace("#", "");
    state.task = ["classification", "regression", "clustering", "runs"].indexOf(h) >= 0 ? h : "all";
    applyTask();
  });
  initRunSelect();
  bind();
  applyTask();
  renderAll();
})();
"""


# --------------------------------------------------------------------------- #
# Pages
# --------------------------------------------------------------------------- #


def _clean(value):
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    return value


def _argmax(rows, key):
    valid = [r for r in (rows or []) if isinstance(r.get(key), (int, float))]
    return max(valid, key=lambda r: r[key]) if valid else None


def _feature_chart(rows, top: int = 12):
    entries = []
    for row in rows or []:
        if len(row) < 2:
            continue
        try:
            value = float(row[1])
        except (TypeError, ValueError):
            continue
        entries.append((str(row[0]), value))
    if not entries:
        return raw("")
    entries.sort(key=lambda item: item[1], reverse=True)
    entries = entries[:top]
    width, row_h, left, right = 640, 22, 170, 62
    height = len(entries) * row_h + 8
    max_value = max((value for _, value in entries), default=0.0) or 1.0
    plot_w = width - left - right
    parts = [
        f'<svg class="fi-chart" viewBox="0 0 {width} {height}" role="img" '
        'aria-label="Feature importances (top features)">'
    ]
    for index, (name, value) in enumerate(entries):
        y = index * row_h + 3
        bar_w = max(1.0, plot_w * value / max_value)
        label = name if len(name) <= 26 else name[:25] + "…"
        parts.append(
            f'<text x="{left - 8}" y="{y + 12}" text-anchor="end" font-size="11" '
            f'fill="#334155">{esc(label)}</text>'
        )
        parts.append(
            f'<rect x="{left}" y="{y}" width="{bar_w:.1f}" height="{row_h - 7}" '
            'rx="3" fill="#93b4f5"></rect>'
        )
        parts.append(
            f'<text x="{left + bar_w + 6:.1f}" y="{y + 12}" font-size="10.5" '
            f'fill="#475569">{value:.4f}</text>'
        )
    parts.append("</svg>")
    return raw("".join(parts))


def _delta_cell(delta, digits: int = 4, higher_better: bool = True):
    if not isinstance(delta, (int, float)) or not math.isfinite(delta):
        return raw("—")
    if abs(delta) < 10 ** (-(digits + 1)):
        return raw('<span class="delta flat">±0</span>')
    cls = "up" if (delta > 0) == higher_better else "down"
    return raw(f'<span class="delta {cls}">{delta:+.{digits}f}</span>')


def _candidates_for(base: Path, run_name: str) -> list[dict]:
    manifest = data.load_run(base, run_name)["manifest"]
    out = []
    for name, info in sorted((manifest.get("candidates") or {}).items(), key=_cv_key, reverse=True):
        if isinstance(info, dict):
            out.append(
                {
                    "model": name,
                    "cv_score": info.get("best_cv_score"),
                    "cv_std": info.get("cv_std"),
                    "n_candidates": info.get("n_candidates"),
                }
            )
    return out


def _bi_payload(base: Path) -> dict:
    runs_desc = data.list_runs(base)
    latest = runs_desc[0] if runs_desc else None
    runs_full = []
    for run in runs_desc[:12]:
        item = dict(run)
        item["candidates"] = _candidates_for(base, run["name"])
        runs_full.append(item)
    candidates = runs_full[0]["candidates"] if runs_full else []

    zoo = data.zoo_payload(base) or {}

    def section(key, fields):
        sec = zoo.get(key) or {}
        rows = []
        for row in sec.get("results") or []:
            if not isinstance(row, dict):
                continue
            item = {"algorithm": row.get("algorithm")}
            for field in fields:
                item[field] = row.get(field)
            rows.append(item)
        return {
            "dataset": sec.get("dataset"),
            "mode": sec.get("mode"),
            "best_model": sec.get("best_model"),
            "results": rows,
        }

    return _clean(
        {
            "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "latest": latest["name"] if latest else None,
            "runs": list(reversed(runs_full)),
            "candidates": candidates,
            "classification": section("classification", ("accuracy", "f1", "roc_auc", "fit_seconds")),
            "regression": section("regression", ("rmse", "mae", "r2", "fit_seconds")),
            "clustering": section("clustering", ("clusters", "noise", "silhouette", "adjusted_rand_index", "fit_seconds")),
        }
    )


def _bi_card(title, subtitle, element_id, section, span2=False, select_html="", legend=False, sub_id="") -> str:
    classes = "bi-card span2" if span2 else "bi-card"
    legend_html = '<div class="legend" id="legend-clusters"></div>' if legend else ""
    sub_attr = f' id="{sub_id}"' if sub_id else ""
    return (
        f'<section class="{classes}" data-section="{section}">'
        f'<div class="bi-card-head"><div><h2>{esc(title)}</h2><p{sub_attr}>{esc(subtitle)}</p></div>{select_html}</div>'
        f'<div class="chart" id="{element_id}"></div>{legend_html}</section>'
    )


def _bi_page(base: Path) -> HTMLResponse:
    payload = _bi_payload(base)
    runs = payload["runs"]
    latest = runs[-1] if runs else None
    cls_sec = payload["classification"]
    reg_sec = payload["regression"]
    clu_sec = payload["clustering"]
    cls_best = _argmax(cls_sec["results"], "accuracy")
    reg_best = _argmax(reg_sec["results"], "r2")
    clu_best = _argmax(clu_sec["results"], "silhouette")
    spark = [r.get("accuracy") for r in runs if isinstance(r.get("accuracy"), (int, float))]

    kpis = []
    if latest:
        kpis.append(
            {
                "value": _metric(latest.get("accuracy")),
                "label": "Latest test accuracy",
                "hint": f"{latest.get('model') or '—'} · {latest['name']}",
                "href": f"/pipeline/{latest['name']}",
                "spark": spark,
            }
        )
    else:
        kpis.append(
            {
                "value": "—",
                "label": "Latest test accuracy",
                "hint": "no pipeline runs yet",
                "href": "/pipeline",
            }
        )
    kpis.append(
        {
            "value": _metric(cls_best.get("accuracy")) if cls_best else "—",
            "label": "Best classifier",
            "hint": f"{cls_best.get('algorithm')} · accuracy" if cls_best else "no zoo results",
            "href": "/zoo",
        }
    )
    kpis.append(
        {
            "value": _metric(reg_best.get("r2")) if reg_best else "—",
            "label": "Best regressor (R²)",
            "hint": f"{reg_best.get('algorithm')} · RMSE {_metric(reg_best.get('rmse'), 2)}" if reg_best else "no zoo results",
            "href": "/zoo",
        }
    )
    kpis.append(
        {
            "value": _metric(clu_best.get("silhouette"), 3) if clu_best else "—",
            "label": "Best clustering (silhouette)",
            "hint": f"{clu_best.get('algorithm')} · ARI {_metric(clu_best.get('adjusted_rand_index'), 3)}" if clu_best else "no zoo results",
            "href": "/zoo",
        }
    )

    cls_sub = f"{len(cls_sec['results'])} algorithms"
    if cls_sec.get("dataset"):
        cls_sub += f" · {cls_sec['dataset']}"
    if cls_sec.get("mode"):
        cls_sub += f" · {cls_sec['mode']}"
    reg_sub = f"{len(reg_sec['results'])} regressors · {reg_sec.get('dataset') or 'no dataset'}"
    clu_sub = f"{len(clu_sec['results'])} clusterers · {clu_sec.get('dataset') or 'no dataset'}"
    runs_sub = f"{len(runs)} run(s) · holdout test metrics" if runs else "no pipeline runs yet"
    cand_sub = "mean CV score · click a bar to cross-filter"

    classifier_select = (
        '<select id="metric-classification" class="bi-select" aria-label="Classifier metric">'
        '<option value="accuracy">Accuracy</option><option value="f1">F1 score</option>'
        '<option value="roc_auc">ROC-AUC</option></select>'
    )
    regression_select = (
        '<select id="metric-regression" class="bi-select" aria-label="Regression metric">'
        '<option value="r2">R²</option><option value="rmse">RMSE</option>'
        '<option value="mae">MAE</option></select>'
    )

    scorecard = (
        '<section class="bi-card span2" data-section="classification">'
        '<div class="bi-card-head"><div><h2>Classifier scorecard</h2>'
        "<p>sortable · click a row to cross-filter</p></div>"
        '<button type="button" id="export-csv" class="btn">Export CSV</button></div>'
        '<div class="scorecard" id="scorecard"></div>'
        "</section>"
    )

    visuals = [
        _bi_card("Classifier comparison", cls_sub, "chart-classifiers", "classification", span2=True, select_html=classifier_select),
        _bi_card("Accuracy vs fit time", "each point is an algorithm · click to cross-filter", "chart-class-scatter", "classification"),
        _bi_card("Model selection (CV)", cand_sub, "chart-candidates", "runs", sub_id="cand-sub"),
        scorecard,
        _bi_card("Pipeline run trend", runs_sub, "chart-runs", "runs", span2=True),
        _bi_card("Regression", reg_sub, "chart-regression", "regression", select_html=regression_select),
        _bi_card("Clustering", clu_sub, "chart-clusters", "clustering", legend=True),
    ]

    payload_json = (
        json.dumps(payload, separators=(",", ":"))
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
    )

    parts = [
        '<div class="bi-head"><div>'
        '<h1 class="page-title">Performance dashboard</h1>'
        '<p class="page-sub">A BI-style canvas over the artifacts. Switch task or filter models with the '
        "slicers; every visual is redrawn from <code>runs/</code> and <code>ml_zoo/output/</code> on refresh.</p>"
        "</div></div>",
        _BI_SLICERS,
        stats(kpis),
        '<div class="bi-grid">' + "".join(visuals) + "</div>",
        f'<p class="bi-note">Sources: runs/*/metrics.json, runs/*/manifest.json, ml_zoo/output/results.json · '
        f"hover a mark for details, click to cross-filter · snapshot {esc(payload['generated_at'])}</p>",
        '<div id="bi-tip" class="bi-tip" hidden></div>',
        f'<script type="application/json" id="bi-data">{payload_json}</script>',
        f"<script>{_BI_SCRIPT}</script>",
    ]
    return HTMLResponse(
        html_page(
            "Performance dashboard",
            "bi",
            raw("".join(parts)),
            crumbs=[("Workbench", "/"), ("BI dashboard", None)],
        )
    )


def _dashboard_insights(base: Path, runs: list[dict], zoo: dict) -> Markup:
    items = []
    if runs:
        latest = runs[0]
        if isinstance(latest["accuracy"], (int, float)):
            line = f"Latest run <strong>{esc(latest['name'])}</strong> scores {latest['accuracy']:.4f} accuracy"
            if len(runs) > 1 and isinstance(runs[1]["accuracy"], (int, float)):
                change = latest["accuracy"] - runs[1]["accuracy"]
                if abs(change) < 5e-5:
                    line += " — flat vs the previous run"
                else:
                    direction = "up" if change > 0 else "down"
                    line += f" — {direction} {abs(change):.4f} vs the previous run"
            items.append(line + ".")
        scored = [run for run in runs if isinstance(run["accuracy"], (int, float))]
        if scored:
            best = max(scored, key=lambda run: run["accuracy"])
            items.append(
                f"Best run is <strong>{esc(best['name'])}</strong> at {best['accuracy']:.4f} "
                f"({esc(best['model'] or 'model')})."
            )
        per_class = data.load_run(base, latest["name"])["metrics"].get("per_class") or {}
        weak = [
            (label, info.get("f1-score"))
            for label, info in per_class.items()
            if isinstance(info, dict) and isinstance(info.get("f1-score"), (int, float))
        ]
        if weak:
            label, score = min(weak, key=lambda item: item[1])
            items.append(f"Weakest class in the latest run: <strong>{esc(label)}</strong> with F1 {score:.3f}.")

    leaders = [
        ("classification", "accuracy", "classifier"),
        ("regression", "r2", "regressor"),
        ("clustering", "silhouette", "clusterer"),
    ]
    for key, metric, word in leaders:
        section = zoo.get(key) or {}
        results = [r for r in (section.get("results") or []) if isinstance(r.get(metric), (int, float))]
        if not results:
            continue
        best = max(results, key=lambda row: row[metric])
        items.append(
            f"Zoo best {word}: <strong>{esc(best.get('algorithm'))}</strong> "
            f"({metric.replace('_', ' ')} {best[metric]:.4f})."
        )

    if not items:
        body = hint("No runs or zoo results yet — train a run and regenerate the zoo to populate insights.")
    else:
        body = raw('<ul class="insights">' + "".join(f"<li>{item}</li>" for item in items) + "</ul>")
    return panel("Insights", body, meta=link("leaderboard →", "/leaderboard"))


def _dashboard(base: Path) -> HTMLResponse:
    runs = data.list_runs(base)
    zoo = data.zoo_payload(base) or {}
    latest = runs[0] if runs else None
    classification = (zoo.get("classification") or {})
    classifiers = classification.get("results") or []

    cards = []
    cards.append(
        {
            "value": fmt(len(runs)),
            "label": "Pipeline runs",
            "hint": latest["name"] if latest else "none yet",
            "href": "/pipeline",
        }
    )
    if latest:
        cards.append(
            {
                "value": _metric(latest["accuracy"]),
                "label": "Latest test accuracy",
                "hint": latest["model"] or "",
                "href": f"/pipeline/{latest['name']}",
            }
        )
        cards.append(
            {
                "value": _metric(latest["f1"]),
                "label": "Latest F1 score",
                "hint": f"ROC-AUC {_metric(latest['roc_auc'])}",
                "href": f"/pipeline/{latest['name']}",
            }
        )
    cards.append(
        {
            "value": fmt(len(classifiers)),
            "label": "Zoo classifiers",
            "hint": classification.get("best_model") or "run the zoo to populate",
            "href": "/zoo",
        }
    )

    parts = [
        '<h1 class="page-title">Project dashboard</h1>',
        '<p class="page-sub">A read-only console over the artifacts produced by '
        "<code>mlpipeline</code> and <code>ml_zoo</code>. Regenerate a run and "
        "refresh this page — the console reads whatever is on disk.</p>",
        stats(cards),
        _dashboard_insights(base, runs, zoo),
    ]

    recent = []
    for run in runs[:6]:
        recent.append(
            [
                link(run["name"], f"/pipeline/{run['name']}"),
                run["model"] or "—",
                _metric(run["accuracy"]),
                _metric(run["f1"]),
                _metric(run["roc_auc"]),
                _when(run["created_at"]),
            ]
        )
    if recent:
        parts.append(
            panel(
                "Recent pipeline runs",
                table(
                    ["Run", "Model", "Accuracy", "F1", "ROC-AUC", "Created"],
                    recent,
                    align=["l", "l", "r", "r", "r", "l"],
                ),
                meta=link("all runs →", "/pipeline"),
            )
        )
    else:
        parts.append(
            panel(
                "Pipeline runs",
                hint(
                    "No runs found. Generate one with: python -m mlpipeline train "
                    "--config configs/default.yaml"
                ),
                meta=link("open runs folder", "/artifacts/runs"),
            )
        )

    leaders = sorted(
        [c for c in classifiers if isinstance(c.get("accuracy"), (int, float))],
        key=lambda c: c["accuracy"],
        reverse=True,
    )[:5]
    if leaders:
        rows = [
            [
                (badge(c["algorithm"], "green") if c["algorithm"] == classification.get("best_model") else fmt(c["algorithm"])),
                _zoo_cell("accuracy", c.get("accuracy")),
                _zoo_cell("f1", c.get("f1")),
                _zoo_cell("roc_auc", c.get("roc_auc")),
            ]
            for c in leaders
        ]
        left = panel(
            "Zoo leaderboard",
            table(["Algorithm", "Accuracy", "F1", "ROC-AUC"], rows, align=["l", "r", "r", "r"]),
            meta=link("all algorithms →", "/zoo"),
        )
    else:
        left = panel(
            "Zoo leaderboard",
            hint("No zoo results yet. Generate them with: cd ml_zoo && python -m zoo"),
            meta=link("browse output", "/artifacts/ml_zoo/output"),
        )

    links = (
        '<div class="toolbar">'
        + str(btn("Pipeline runs", "/pipeline"))
        + str(btn("Leaderboard", "/leaderboard"))
        + str(btn("Compare runs", "/compare"))
        + str(btn("Model zoo", "/zoo"))
        + str(btn("Data explorer", "/data"))
        + str(btn("Zoo output", "/artifacts/ml_zoo/output"))
        + str(btn("Configs", "/artifacts/configs"))
        + "</div>"
        + hint("Commands: python -m mlpipeline train · cd ml_zoo && python -m zoo")
    )
    right = panel("Quick links", raw(links))
    parts.append(f'<div class="grid-2">{esc(left)}{esc(right)}</div>')
    return HTMLResponse(html_page("Dashboard", "dashboard", raw("".join(str(p) for p in parts))))


def _ranking_bars(entries, digits: int = 4, top: int = 12):
    entries = [(str(label), float(value)) for label, value in entries if isinstance(value, (int, float))]
    if not entries:
        return raw("")
    entries.sort(key=lambda item: item[1], reverse=True)
    entries = entries[:top]
    width, row_h, left, right = 640, 22, 170, 74
    height = len(entries) * row_h + 8
    peak = max(value for _, value in entries)
    span = max(peak, 1e-9)
    plot_w = width - left - right
    parts = [
        f'<svg class="zoo-chart" viewBox="0 0 {width} {height}" role="img" '
        'aria-label="Algorithm ranking">'
    ]
    for index, (label, value) in enumerate(entries):
        y = index * row_h + 3
        bar_w = max(1.0, plot_w * max(value, 0.0) / span)
        fill = "#2563eb" if index == 0 else "#93b4f5"
        name = label if len(label) <= 24 else label[:23] + "…"
        parts.append(
            f'<text x="{left - 8}" y="{y + 12}" text-anchor="end" font-size="11" '
            f'fill="#334155">{esc(name)}</text>'
        )
        parts.append(
            f'<rect x="{left}" y="{y}" width="{bar_w:.1f}" height="{row_h - 7}" '
            f'rx="3" fill="{fill}"></rect>'
        )
        parts.append(
            f'<text x="{left + bar_w + 6:.1f}" y="{y + 12}" font-size="10.5" '
            f'fill="#475569">{value:.{digits}f}</text>'
        )
    parts.append("</svg>")
    return raw("".join(parts))


def _zoo_page(base: Path) -> HTMLResponse:
    zoo = data.zoo_payload(base)
    parts = [
        '<h1 class="page-title">Model zoo</h1>',
        '<p class="page-sub">Every registered scikit-learn family, trained on the same '
        "split with one deterministic configuration. Numbers come from "
        "<code>ml_zoo/output/results.json</code>.</p>",
    ]

    if not zoo:
        parts.append(
            panel(
                "No results yet",
                hint("Run the benchmark first: cd ml_zoo && python -m zoo"),
                meta=link("browse output folder", "/artifacts/ml_zoo/output"),
            )
        )
        return HTMLResponse(html_page("Model Zoo", "zoo", raw("".join(str(p) for p in parts))))

    output_dir = base.joinpath(*ZOO_DIR)
    best_class = (zoo.get("classification") or {}).get("best_model")

    sections = [
        ("classification", "Classification", "breast_cancer · holdout accuracy / F1 / ROC-AUC"),
        ("regression", "Regression", "diabetes · holdout RMSE / MAE / R²"),
        ("clustering", "Clustering", "iris · silhouette and adjusted Rand index"),
    ]

    for key, title, subtitle in sections:
        section = zoo.get(key)
        if not section:
            continue
        results = [r for r in (section.get("results") or []) if isinstance(r, dict)]
        columns = section.get("columns") or (list(results[0]) if results else [])
        sort_column = {"classification": "accuracy", "regression": "r2", "clustering": "silhouette"}[key]
        numeric = [c for c in columns if c not in ("algorithm",)]
        if sort_column in columns:
            results.sort(key=lambda r: r.get(sort_column) if isinstance(r.get(sort_column), (int, float)) else -1e9, reverse=True)

        rows = []
        for item in results:
            row = []
            for column in columns:
                value = item.get(column)
                if column == "algorithm":
                    cell = fmt(value)
                    if key == "classification" and value == best_class:
                        cell = raw(f"{esc(value)} {badge('best', 'green')}")
                    row.append(cell)
                else:
                    row.append(_zoo_cell(column, value))
            rows.append(row)

        body = [
            table(
                [c.replace("_", " ") for c in columns],
                rows,
                align=["l"] + ["r"] * (len(columns) - 1),
            )
        ]
        ranking = _ranking_bars(
            [(item.get("algorithm"), item.get(sort_column)) for item in results],
            digits=4,
        )
        if ranking:
            body.append(raw(f'<div class="zoo-ranking">{ranking}</div>'))
        if key == "clustering" and section.get("pca_explained_variance_ratio"):
            var = section["pca_explained_variance_ratio"]
            total = sum(v for v in var if isinstance(v, (int, float)))
            body.append(hint(f"PCA (2 components) explains {total * 100:.1f}% of the variance."))

        plots = section.get("plots") or {}
        figures = []
        for caption, filename in plots.items():
            src = output_dir / filename
            if src.is_file():
                figures.append(
                    figure(f"/files/ml_zoo/output/{filename}", caption.replace("_", " "))
                )
        if figures:
            body.append(raw(f'<div class="shots">{"".join(str(f) for f in figures)}</div>'))

        meta = subtitle
        dataset_name = section.get("dataset")
        if dataset_name in _DATASETS:
            meta = link(f"{subtitle} · profile dataset →", f"/data?dataset={dataset_name}")
        parts.append(panel(title, raw("".join(str(b) for b in body)), meta=meta))

    report = output_dir / "report.md"
    if report.is_file():
        parts.append(
            panel(
                "Markdown report",
                raw(
                    '<div class="toolbar">'
                    + str(btn("Open report.md", "/artifacts/ml_zoo/output/report.md"))
                    + str(btn("results.json", "/artifacts/ml_zoo/output/results.json"))
                    + "</div>"
                    + str(hint("Full tables, method notes and reproduction commands."))
                ),
            )
        )
    return HTMLResponse(html_page("Model Zoo", "zoo", raw("".join(str(p) for p in parts))))


def _pipeline_page(base: Path) -> HTMLResponse:
    runs = data.list_runs(base)
    latest = runs[0]["name"] if runs else None
    parts = [
        '<h1 class="page-title">Pipeline runs</h1>',
        '<p class="page-sub">Tuned runs written by <code>mlpipeline train</code>. Each run '
        "stores its config snapshot, candidate scores, metrics, plots and model bundle.</p>",
    ]
    if not runs:
        parts.append(
            panel(
                "No runs yet",
                raw(
                    str(hint("Generate the first run with: python -m mlpipeline train --config configs/default.yaml"))
                    + '<div class="toolbar">'
                    + str(btn("Browse runs folder", "/artifacts/runs"))
                    + str(btn("Default config", "/artifacts/configs/default.yaml"))
                    + "</div>"
                ),
            )
        )
        return HTMLResponse(html_page("Pipeline Runs", "pipeline", raw("".join(str(p) for p in parts))))

    rows = []
    for run in runs:
        name = link(run["name"], f"/pipeline/{run['name']}")
        if run["name"] == latest:
            name = raw(f"{esc(name)} {badge('latest', 'blue')}")
        rows.append(
            [
                name,
                run["model"] or "—",
                _metric(run["accuracy"]),
                _metric(run["f1"]),
                _metric(run["roc_auc"]),
                fmt(run["n_test"]),
                fmt(run["n_candidates"]),
                f"{run['elapsed']:.1f}s" if isinstance(run["elapsed"], (int, float)) else "—",
                _when(run["created_at"]),
            ]
        )
    parts.append(
        panel(
            "All runs",
            table(
                ["Run", "Model", "Accuracy", "F1", "ROC-AUC", "Test rows", "Candidates", "Elapsed", "Created"],
                rows,
                align=["l", "l", "r", "r", "r", "r", "r", "r", "l"],
            ),
            meta=link(f"{len(runs)} run(s) · compare runs →", "/compare"),
        )
    )
    latest_dir = f"runs/{latest}"
    parts.append(
        panel(
            "Latest artifacts",
            raw(
                '<div class="toolbar">'
                + str(btn("model.joblib", f"/files/{latest_dir}/model.joblib"))
                + str(btn("metrics.json", f"/artifacts/{latest_dir}/metrics.json"))
                + str(btn("manifest.json", f"/artifacts/{latest_dir}/manifest.json"))
                + str(btn("config.yaml", f"/artifacts/{latest_dir}/config.yaml"))
                + "</div>"
                + str(hint("Serving command: python -m mlpipeline serve --model runs/LATEST"))
            ),
        )
    )
    return HTMLResponse(html_page("Pipeline Runs", "pipeline", raw("".join(str(p) for p in parts))))


_HEALTH_FILES = [
    "metrics.json",
    "manifest.json",
    "model.joblib",
    "config.yaml",
    "confusion_matrix.png",
    "roc_curve.png",
]

_LEADERBOARD_SORTS = {
    "accuracy": ("accuracy", True),
    "f1": ("f1", True),
    "roc_auc": ("roc_auc", True),
    "elapsed": ("elapsed", False),
    "created": ("created_at", True),
}


def _health(base: Path, run: dict) -> tuple[int, str, str]:
    run_dir = base / "runs" / run["name"]
    missing = [filename for filename in _HEALTH_FILES if not (run_dir / filename).is_file()]
    present = len(_HEALTH_FILES) - len(missing)
    total = len(_HEALTH_FILES)
    if present == total:
        kind = "green"
    elif present >= total // 2:
        kind = "amber"
    else:
        kind = "red"
    return present, kind, ", ".join(missing)


_LEADERBOARD_SCRIPT = r"""
(function () {
  "use strict";
  var node = document.getElementById("leaderboard-data");
  var btn = document.getElementById("leaderboard-export");
  if (!node || !btn) return;
  var payload;
  try { payload = JSON.parse(node.textContent); } catch (err) { return; }
  function cell(v) {
    if (v === null || v === undefined) return "";
    if (typeof v === "number") return isFinite(v) ? v : "";
    var s = String(v);
    return /[",\n]/.test(s) ? '"' + s.replace(/"/g, '""') + '"' : s;
  }
  btn.addEventListener("click", function () {
    var lines = [payload.columns.map(cell).join(",")];
    payload.rows.forEach(function (row) {
      lines.push(payload.columns.map(function (c) { return cell(row[c]); }).join(","));
    });
    var blob = new Blob([lines.join("\n") + "\n"], { type: "text/csv;charset=utf-8" });
    var url = URL.createObjectURL(blob);
    var a = document.createElement("a");
    a.href = url;
    a.download = payload.name;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    setTimeout(function () { URL.revokeObjectURL(url); }, 1000);
  });
})();
"""


def _leaderboard_page(base: Path, sort: str = "accuracy") -> HTMLResponse:
    runs = data.list_runs(base)
    if sort not in _LEADERBOARD_SORTS:
        sort = "accuracy"
    key, descending = _LEADERBOARD_SORTS[sort]

    parts = [
        '<h1 class="page-title">Run leaderboard</h1>',
        '<p class="page-sub">Every pipeline run ranked on one metric, with an artifact-health '
        "check and the best grid-search candidate across runs. Health counts the six files a "
        "complete run writes.</p>",
    ]
    if not runs:
        parts.append(
            panel(
                "No runs yet",
                raw(
                    str(hint("Train a run first: python -m mlpipeline train --config configs/default.yaml"))
                    + '<div class="toolbar">' + str(btn("Pipeline runs", "/pipeline")) + "</div>"
                ),
            )
        )
        return HTMLResponse(
            html_page("Leaderboard", "leaderboard", raw("".join(str(p) for p in parts)),
                      crumbs=[("Workbench", "/"), ("Leaderboard", None)])
        )

    def sort_link(label: str, name: str) -> Markup:
        if name == sort:
            return raw(badge(label, "blue"))
        return btn(label, f"/leaderboard?sort={name}")

    toolbar = (
        '<div class="toolbar">'
        + "".join(sort_link(label, name) for name, label in [
            ("accuracy", "Accuracy"),
            ("f1", "F1"),
            ("roc_auc", "ROC-AUC"),
            ("elapsed", "Fastest"),
            ("created", "Newest"),
        ])
        + '<button class="btn" type="button" id="leaderboard-export">Export CSV</button>'
        + "</div>"
    )

    ranked = []
    for run in runs:
        value = run["created_at"] if key == "created_at" else run.get(key)
        ranked.append((value, run))
    ranked.sort(
        key=lambda item: (item[0] if isinstance(item[0], (int, float)) else float("-inf")) if descending
        else (item[0] if isinstance(item[0], (int, float)) else float("inf")),
        reverse=descending,
    )
    if key == "created_at":
        ranked.sort(key=lambda item: item[1]["name"], reverse=True)

    score_label = {"accuracy": "Accuracy", "f1": "F1", "roc_auc": "ROC-AUC", "elapsed": "Elapsed", "created": "Created"}[sort]
    rows = []
    export_rows = []
    for index, (value, run) in enumerate(ranked, start=1):
        present, kind, missing = _health(base, run)
        health_cell = raw(
            f'{badge(f"{present}/{len(_HEALTH_FILES)}", kind)}'
            + (f'<span class="muted"> missing {esc(missing)}</span>' if missing else "")
        )
        metric_cell = _run_value_text(key, value)
        if key == "created_at":
            metric_cell = _when(run["created_at"])
        run_cell = link(run["name"], f"/pipeline/{run['name']}")
        if index == 1:
            run_cell = raw(f"{esc(run_cell)} {badge('top', 'green')}")
        rows.append(
            [
                fmt(index),
                run_cell,
                run["model"] or "—",
                metric_cell,
                _metric(run["accuracy"]),
                _metric(run["f1"]),
                _metric(run["roc_auc"]),
                f"{run['elapsed']:.2f}s" if isinstance(run["elapsed"], (int, float)) else "—",
                health_cell,
                _when(run["created_at"]),
            ]
        )
        export_rows.append(
            {
                "Rank": index,
                "Run": run["name"],
                "Model": run["model"] or "",
                score_label: metric_cell,
                "Accuracy": run["accuracy"],
                "F1": run["f1"],
                "ROC-AUC": run["roc_auc"],
                "Elapsed (s)": run["elapsed"],
                "Health": f"{present}/{len(_HEALTH_FILES)}",
                "Created": _when(run["created_at"]),
            }
        )

    export_columns = [
        "Rank", "Run", "Model", score_label, "Accuracy", "F1", "ROC-AUC", "Elapsed (s)", "Health", "Created",
    ]
    payload_json = json.dumps(
        {"name": "leaderboard.csv", "columns": export_columns, "rows": export_rows}
    ).replace("</", "<\\/")
    parts.append(
        panel(
            "Ranking",
            raw(
                toolbar
                + f'<script type="application/json" id="leaderboard-data">{payload_json}</script>'
                + f"<script>{_LEADERBOARD_SCRIPT}</script>"
            ),
        )
    )
    parts.append(
        panel(
            "All runs",
            table(
                ["#", "Run", "Model", score_label, "Accuracy", "F1", "ROC-AUC", "Elapsed", "Health", "Created"],
                rows,
                align=["r", "l", "l", "r", "r", "r", "r", "r", "l", "l"],
            ),
            meta=f"sorted by {sort.replace('_', ' ')} · {len(runs)} run(s)",
        )
    )

    best_by_model: dict[str, dict] = {}
    for run in runs:
        model = run["model"] or "—"
        score = run["accuracy"] if isinstance(run["accuracy"], (int, float)) else float("-inf")
        current = best_by_model.get(model)
        current_score = current["accuracy"] if current and isinstance(current["accuracy"], (int, float)) else float("-inf")
        if current is None or score > current_score:
            best_by_model[model] = run
    model_rows = [
        [
            fmt(model),
            link(run["name"], f"/pipeline/{run['name']}"),
            _metric(run["accuracy"]),
            _metric(run["f1"]),
            _metric(run["roc_auc"]),
        ]
        for model, run in sorted(
            best_by_model.items(),
            key=lambda item: item[1]["accuracy"] if isinstance(item[1]["accuracy"], (int, float)) else -1e9,
            reverse=True,
        )
    ]
    parts.append(
        panel(
            "Best run per model",
            table(["Model", "Best run", "Accuracy", "F1", "ROC-AUC"], model_rows, align=["l", "l", "r", "r", "r"]),
            meta="highest holdout accuracy for each selected model",
        )
    )

    candidate_rows = []
    for run in runs:
        manifest = data.load_run(base, run["name"])["manifest"]
        for model, info in (manifest.get("candidates") or {}).items():
            if isinstance(info, dict) and isinstance(info.get("best_cv_score"), (int, float)):
                candidate_rows.append((info["best_cv_score"], model, run["name"], info.get("cv_std")))
    candidate_rows.sort(reverse=True)
    parts.append(
        panel(
            "Best CV candidates",
            table(
                ["Model", "Best CV score", "CV std", "Run"],
                [
                    [fmt(model), _metric(score), _metric(std), link(name, f"/pipeline/{name}")]
                    for score, model, name, std in candidate_rows[:12]
                ],
                align=["l", "r", "r", "l"],
                empty="No candidate scores recorded in any run manifest.",
            ),
            meta="across all runs · top 12",
        )
    )
    parts.append(
        panel(
            "Open",
            raw(
                '<div class="toolbar">'
                + str(btn("Pipeline runs", "/pipeline"))
                + str(btn("Compare runs", "/compare"))
                + str(btn("Run report", "/pipeline/latest/report.md"))
                + "</div>"
            ),
        )
    )
    return HTMLResponse(
        html_page(
            "Leaderboard",
            "leaderboard",
            raw("".join(str(p) for p in parts)),
            crumbs=[("Workbench", "/"), ("Pipeline runs", "/pipeline"), ("Leaderboard", None)],
        )
    )


def _short_run(name: str) -> str:
    core = name[4:] if name.startswith("run_") else name
    if len(core) >= 13 and core[8] == "-":
        return f"{core[4:6]}-{core[6:8]} {core[9:11]}:{core[11:13]}"
    return core


def _importance_color(value: float, peak: float) -> str:
    ratio = 0.0 if peak <= 0 else max(0.0, min(1.0, value / peak))
    lo, hi = (239, 245, 255), (29, 78, 216)
    red, green, blue = (round(lo[i] + (hi[i] - lo[i]) * ratio) for i in range(3))
    return f"rgb({red},{green},{blue})"


def _importance_matrix_svg(columns, features) -> object:
    left, cell_w, top, row_h = 210, 76, 40, 24
    width = left + len(columns) * cell_w + 10
    height = top + len(features) * row_h + 6
    peak = max(
        (column[3].get(feature, 0.0) for column in columns for feature in features),
        default=0.0,
    )
    parts = [
        f'<svg class="fi-matrix" viewBox="0 0 {width} {height}" role="img" '
        'aria-label="Feature importance share across runs">'
    ]
    for index, (name, short, _imp, _norm) in enumerate(columns):
        x = left + index * cell_w + cell_w / 2
        parts.append(
            f'<text x="{x:.1f}" y="16" text-anchor="middle" font-size="10.5" fill="#334155">'
            f'{esc(short)}<title>{esc(name)}</title></text>'
        )
    for row_index, feature in enumerate(features):
        y = top + row_index * row_h
        label = feature if len(feature) <= 26 else feature[:25] + "…"
        parts.append(
            f'<text x="{left - 8}" y="{y + 16}" text-anchor="end" font-size="11" '
            f'fill="#334155">{esc(label)}</text>'
        )
        for col_index, (name, _short, _imp, norm) in enumerate(columns):
            value = norm.get(feature, 0.0)
            x = left + col_index * cell_w
            parts.append(
                f'<rect x="{x}" y="{y}" width="{cell_w - 4}" height="{row_h - 4}" rx="3" '
                f'fill="{_importance_color(value, peak)}">'
                f"<title>{esc(feature)} · {esc(name)}: {value * 100:.1f}% of run importance</title></rect>"
            )
            if value > 0:
                ink = "#ffffff" if peak > 0 and value / peak > 0.55 else "#334155"
                parts.append(
                    f'<text x="{x + (cell_w - 4) / 2:.1f}" y="{y + 14}" text-anchor="middle" '
                    f'font-size="10" fill="{ink}">{value * 100:.0f}%</text>'
                )
    parts.append("</svg>")
    return raw("".join(parts))


def _importances_page(base: Path) -> HTMLResponse:
    columns = []
    for run in data.list_runs(base)[:6]:
        imp = _importances_for(base / "runs" / run["name"])
        if not imp:
            continue
        total = sum(max(value, 0.0) for value in imp.values())
        norm = {feature: (max(value, 0.0) / total if total > 0 else 0.0) for feature, value in imp.items()}
        columns.append((run["name"], _short_run(run["name"]), imp, norm))

    parts = [
        '<h1 class="page-title">Feature importance across runs</h1>',
        '<p class="page-sub">Each run’s <code>feature_importances.csv</code> rescaled to its own '
        "total, so a retrain’s shifting drivers line up side by side. Cells are the share of a "
        "run’s total importance; darker is stronger.</p>",
    ]
    if not columns:
        parts.append(
            panel(
                "No feature importances",
                raw(
                    str(hint("Train a run that exports feature_importances.csv, then refresh."))
                    + '<div class="toolbar">'
                    + str(btn("Pipeline runs", "/pipeline"))
                    + str(btn("Run the pipeline", "/artifacts/configs/default.yaml"))
                    + "</div>"
                ),
            )
        )
        return HTMLResponse(
            html_page("Feature importances", "importances", raw("".join(str(p) for p in parts)),
                      crumbs=[("Workbench", "/"), ("Pipeline runs", "/pipeline"), ("Feature importances", None)])
        )

    ranked = sorted(
        {feature for column in columns for feature in column[3]},
        key=lambda feature: max(column[3].get(feature, 0.0) for column in columns),
        reverse=True,
    )[:20]
    parts.append(
        panel(
            "Importance heatmap",
            _importance_matrix_svg(columns, ranked),
            meta=f"{len(columns)} run(s) · top {len(ranked)} features by peak share",
        )
    )

    rows = []
    for feature in ranked:
        shares = [column[3].get(feature, 0.0) for column in columns]
        rows.append(
            [fmt(feature)]
            + [_metric(column[2].get(feature), 4) if feature in column[2] else "—" for column in columns]
            + [f"{sum(shares) / len(shares) * 100:.1f}%"]
        )
    parts.append(
        panel(
            "Raw importances",
            table(
                ["Feature"] + [column[0] for column in columns] + ["Mean share"],
                rows,
                align=["l"] + ["r"] * (len(columns) + 1),
            ),
            meta="values as written by each run · mean share across the runs shown",
        )
    )
    parts.append(
        panel(
            "Open",
            raw(
                '<div class="toolbar">'
                + str(btn("Compare two runs", "/compare"))
                + str(btn("Leaderboard", "/leaderboard"))
                + str(btn("Pipeline runs", "/pipeline"))
                + "</div>"
            ),
        )
    )
    return HTMLResponse(
        html_page("Feature importances", "importances", raw("".join(str(p) for p in parts)),
                  crumbs=[("Workbench", "/"), ("Pipeline runs", "/pipeline"), ("Feature importances", None)])
    )


_COMPARE_SPECS = [
    ("Accuracy", "accuracy", True, 4),
    ("F1 score", "f1", True, 4),
    ("Precision", "precision", True, 4),
    ("Recall", "recall", True, 4),
    ("ROC-AUC", "roc_auc", True, 4),
    ("Test rows", "n_test", None, 0),
    ("CV candidates", "candidates", None, 0),
    ("Training time", "elapsed", False, 2),
]


def _run_value(run: dict, key: str):
    if key == "candidates":
        return len(run["manifest"].get("candidates") or {})
    if key == "elapsed":
        return run["manifest"].get("elapsed_seconds")
    return run["metrics"].get(key)


def _run_value_text(key: str, value) -> str:
    if value is None:
        return "—"
    if key == "elapsed":
        return f"{value:.2f}s" if isinstance(value, (int, float)) else str(value)
    if key in ("n_test", "candidates"):
        return fmt(value)
    return _metric(value)


def _importances_for(run_dir: Path) -> dict[str, float]:
    path = run_dir / "feature_importances.csv"
    if not path.is_file():
        return {}
    preview = data.csv_preview(path, max_rows=300)
    if len(preview["headers"]) < 2:
        return {}
    out = {}
    for row in preview["rows"]:
        if len(row) < 2:
            continue
        try:
            out[str(row[0]).strip()] = float(row[1])
        except ValueError:
            continue
    return out


def _config_diff_panel(run_a: dict, run_b: dict, a: str, b: str):
    text_a, _ = data.read_text(run_a["dir"] / "config.yaml")
    text_b, _ = data.read_text(run_b["dir"] / "config.yaml")
    if not text_a and not text_b:
        return None
    diff = list(
        difflib.unified_diff(
            text_a.splitlines(), text_b.splitlines(), fromfile=a, tofile=b, lineterm="", n=3
        )
    )
    if not diff:
        return panel("Config differences", hint("Both runs use the same config.yaml."), meta="config.yaml")
    lines = []
    for line in diff:
        if line.startswith(("+++", "---")):
            kind = "meta"
        elif line.startswith("+"):
            kind = "add"
        elif line.startswith("-"):
            kind = "del"
        elif line.startswith("@@"):
            kind = "hunk"
        else:
            kind = "ctx"
        lines.append(f'<div class="diff-line {kind}">{esc(line) or "&nbsp;"}</div>')
    return panel(
        "Config differences",
        raw('<pre class="config-diff">' + "".join(lines) + "</pre>"),
        meta="config.yaml · unified diff (Run A → Run B)",
    )


def _compare_selection(base: Path, a: str | None, b: str | None):
    names = [run["name"] for run in data.list_runs(base)]
    if len(names) < 2:
        return None
    if b not in names:
        b = names[0]
    if a not in names or a == b:
        a = next(name for name in names if name != b)
    return names, a, b


def _compare_page(base: Path, a: str | None, b: str | None) -> HTMLResponse:
    runs = data.list_runs(base)
    names = [run["name"] for run in runs]
    header = [
        '<h1 class="page-title">Compare runs</h1>',
        '<p class="page-sub">Two pipeline runs side by side: holdout metrics, per-class F1 and '
        "grid-search candidates. Deltas are Run B minus Run A; green means Run B is better.</p>",
    ]
    selection = _compare_selection(base, a, b)
    if selection is None:
        parts = header + [
            panel(
                "Not enough runs",
                raw(
                    str(hint("Train at least two runs to compare: python -m mlpipeline train --config configs/default.yaml"))
                    + '<div class="toolbar">'
                    + str(btn("Pipeline runs", "/pipeline"))
                    + "</div>"
                ),
            )
        ]
        return HTMLResponse(html_page("Compare runs", "compare", raw("".join(str(p) for p in parts))))

    _, a, b = selection
    run_a = data.load_run(base, a)
    run_b = data.load_run(base, b)

    def options(selected: str) -> str:
        return "".join(
            f'<option value="{esc(name)}"{" selected" if name == selected else ""}>{esc(name)}</option>'
            for name in names
        )

    selector = (
        '<form class="compare-form" method="get" action="/compare">'
        f'<label>Run A<select name="a" class="bi-select" onchange="this.form.submit()">{options(a)}</select></label>'
        f'<label>Run B<select name="b" class="bi-select" onchange="this.form.submit()">{options(b)}</select></label>'
        '<noscript><button class="btn" type="submit">Compare</button></noscript>'
        "</form>"
    )

    rows = []
    b_better = a_better = ties = 0
    for label, key, higher, digits in _COMPARE_SPECS:
        va = _run_value(run_a, key)
        vb = _run_value(run_b, key)
        if higher is None:
            delta = raw("—")
        else:
            change = (vb - va) if isinstance(va, (int, float)) and isinstance(vb, (int, float)) else None
            delta = _delta_cell(change, digits, higher)
            if isinstance(change, (int, float)):
                if abs(change) < 10 ** (-(digits + 1)):
                    ties += 1
                elif (change > 0) == higher:
                    b_better += 1
                else:
                    a_better += 1
        rows.append([label, _run_value_text(key, va), _run_value_text(key, vb), delta])

    summary = f"Run B ahead on {b_better} · Run A ahead on {a_better} · tied on {ties}"
    parts = header + [selector]
    parts.append(
        panel(
            "Metric comparison",
            table(["Metric", a, b, "Δ (B − A)"], rows, align=["l", "r", "r", "r"]),
            meta=summary,
        )
    )

    per_a = {k: v for k, v in (run_a["metrics"].get("per_class") or {}).items() if isinstance(v, dict)}
    per_b = {k: v for k, v in (run_b["metrics"].get("per_class") or {}).items() if isinstance(v, dict)}
    class_labels = list(dict.fromkeys([*per_a.keys(), *per_b.keys()]))
    if class_labels:
        prows = []
        for label in class_labels:
            va = per_a.get(label, {}).get("f1-score")
            vb = per_b.get(label, {}).get("f1-score")
            change = (vb - va) if isinstance(va, (int, float)) and isinstance(vb, (int, float)) else None
            prows.append([fmt(label), _metric(va, 3), _metric(vb, 3), _delta_cell(change, 4, True)])
        parts.append(
            panel(
                "Per-class F1",
                table(["Class", a, b, "Δ (B − A)"], prows, align=["l", "r", "r", "r"]),
                meta="positive delta means Run B classifies better",
            )
        )

    cand_a = run_a["manifest"].get("candidates") or {}
    cand_b = run_b["manifest"].get("candidates") or {}

    def cv_score(bucket, model):
        info = bucket.get(model)
        if isinstance(info, dict):
            value = info.get("best_cv_score")
            return value if isinstance(value, (int, float)) else None
        return None

    models = sorted(set(cand_a) | set(cand_b))
    if models:
        models.sort(key=lambda model: max(cv_score(cand_a, model) or 0.0, cv_score(cand_b, model) or 0.0), reverse=True)
        crows = []
        for model in models:
            va = cv_score(cand_a, model)
            vb = cv_score(cand_b, model)
            change = (vb - va) if va is not None and vb is not None else None
            crows.append([fmt(model), _metric(va), _metric(vb), _delta_cell(change)])
        parts.append(
            panel(
                "Candidate CV scores",
                table(["Model", a, b, "Δ (B − A)"], crows, align=["l", "r", "r", "r"]),
                meta="best grid-search CV score per model",
            )
        )

    imp_a = _importances_for(run_a["dir"])
    imp_b = _importances_for(run_b["dir"])
    common = set(imp_a) & set(imp_b)
    if common:
        changes = sorted(
            ((feature, imp_a[feature], imp_b[feature], imp_b[feature] - imp_a[feature]) for feature in common),
            key=lambda item: abs(item[3]),
            reverse=True,
        )[:10]
        irows = [
            [fmt(feature), _metric(va), _metric(vb), _delta_cell(change)]
            for feature, va, vb, change in changes
        ]
        parts.append(
            panel(
                "Feature importance changes",
                table(["Feature", a, b, "Δ (B − A)"], irows, align=["l", "r", "r", "r"]),
                meta="top 10 by |Δ| · from feature_importances.csv",
            )
        )

    config_panel = _config_diff_panel(run_a, run_b, a, b)
    if config_panel is not None:
        parts.append(config_panel)

    parts.append(
        panel(
            "Open runs",
            raw(
                '<div class="toolbar">'
                + str(btn(f"{a} detail", f"/pipeline/{a}"))
                + str(btn(f"{b} detail", f"/pipeline/{b}"))
                + str(btn("Download comparison.md", f"/compare/report.md?a={a}&b={b}"))
                + str(btn("All runs", "/pipeline"))
                + "</div>"
            ),
        )
    )
    return HTMLResponse(
        html_page(
            "Compare runs",
            "compare",
            raw("".join(str(p) for p in parts)),
            crumbs=[("Workbench", "/"), ("Pipeline runs", "/pipeline"), ("Compare", None)],
        )
    )


def _md_signed(value, digits: int = 4) -> str:
    if isinstance(value, (int, float)) and math.isfinite(value):
        return f"{value:+.{digits}f}"
    return "—"


def _compare_report_markdown(base: Path, a: str, b: str) -> str:
    run_a = data.load_run(base, a)
    run_b = data.load_run(base, b)
    lines = [
        f"# Comparison: `{a}` → `{b}`",
        "",
        "Deltas are Run B minus Run A; positive is better for metrics marked higher-is-better.",
        "",
        "## Metric comparison",
        "",
        f"| Metric | {a} | {b} | Δ (B − A) |",
        "| --- | --- | --- | --- |",
    ]
    for label, key, higher, digits in _COMPARE_SPECS:
        va = _run_value(run_a, key)
        vb = _run_value(run_b, key)
        if higher is None:
            delta = "—"
        else:
            change = (vb - va) if isinstance(va, (int, float)) and isinstance(vb, (int, float)) else None
            delta = _md_signed(change, digits)
        lines.append(f"| {label} | {_run_value_text(key, va)} | {_run_value_text(key, vb)} | {delta} |")
    lines.append("")

    per_a = {k: v for k, v in (run_a["metrics"].get("per_class") or {}).items() if isinstance(v, dict)}
    per_b = {k: v for k, v in (run_b["metrics"].get("per_class") or {}).items() if isinstance(v, dict)}
    labels = list(dict.fromkeys([*per_a, *per_b]))
    if labels:
        lines += ["## Per-class F1", "", f"| Class | {a} | {b} | Δ (B − A) |", "| --- | --- | --- | --- |"]
        for label in labels:
            va = per_a.get(label, {}).get("f1-score")
            vb = per_b.get(label, {}).get("f1-score")
            change = (vb - va) if isinstance(va, (int, float)) and isinstance(vb, (int, float)) else None
            lines.append(f"| {_md_cell(label)} | {_metric(va, 3)} | {_metric(vb, 3)} | {_md_signed(change, 4)} |")
        lines.append("")

    cand_a = run_a["manifest"].get("candidates") or {}
    cand_b = run_b["manifest"].get("candidates") or {}

    def score(bucket, model):
        info = bucket.get(model)
        return info.get("best_cv_score") if isinstance(info, dict) else None

    models = sorted(set(cand_a) | set(cand_b), key=lambda m: max(score(cand_a, m) or 0.0, score(cand_b, m) or 0.0), reverse=True)
    if models:
        lines += ["## Candidate CV scores", "", f"| Model | {a} | {b} | Δ (B − A) |", "| --- | --- | --- | --- |"]
        for model in models:
            va = score(cand_a, model)
            vb = score(cand_b, model)
            change = (vb - va) if isinstance(va, (int, float)) and isinstance(vb, (int, float)) else None
            lines.append(f"| {_md_cell(model)} | {_metric(va)} | {_metric(vb)} | {_md_signed(change, 4)} |")
        lines.append("")

    imp_a = _importances_for(run_a["dir"])
    imp_b = _importances_for(run_b["dir"])
    common = set(imp_a) & set(imp_b)
    if common:
        changes = sorted(
            ((feature, imp_a[feature], imp_b[feature], imp_b[feature] - imp_a[feature]) for feature in common),
            key=lambda item: abs(item[3]),
            reverse=True,
        )[:10]
        lines += ["## Feature importance changes", "", f"| Feature | {a} | {b} | Δ (B − A) |", "| --- | --- | --- | --- |"]
        for feature, va, vb, change in changes:
            lines.append(f"| {_md_cell(feature)} | {_metric(va)} | {_metric(vb)} | {_md_signed(change, 4)} |")
        lines.append("")

    lines += [
        "## Reproduce",
        "",
        "```bash",
        "python -m mlpipeline train --config configs/default.yaml",
        "```",
        "",
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Prediction playground
# --------------------------------------------------------------------------- #

_MODEL_CACHE: dict[tuple[str, float], dict] = {}


def _model_runs(base: Path) -> list[str]:
    runs_dir = base / "runs"
    if not runs_dir.is_dir():
        return []
    return [
        run["name"]
        for run in data.list_runs(base)
        if (runs_dir / run["name"] / "model.joblib").is_file()
    ]


def _load_bundle(path: Path) -> dict:
    stamp = path.stat().st_mtime
    key = (str(path), stamp)
    cached = _MODEL_CACHE.get(key)
    if cached is not None:
        return cached
    import joblib

    bundle = joblib.load(path)
    _MODEL_CACHE.clear()
    _MODEL_CACHE[key] = bundle
    return bundle


def _bundle_meta(bundle: dict) -> str:
    bits = [str(bundle.get("model_name") or "model")]
    when = bundle.get("trained_at")
    if when:
        bits.append(_when(when))
    metrics = bundle.get("metrics") or {}
    if isinstance(metrics.get("accuracy"), (int, float)):
        bits.append(f"test accuracy {_metric(metrics['accuracy'])}")
    return " · ".join(bits)


_PLAYGROUND_SCRIPT = r"""
(function () {
  "use strict";
  var node = document.getElementById("pp-data");
  if (!node) return;
  var payload;
  try { payload = JSON.parse(node.textContent); } catch (err) { return; }
  var sampleBtn = document.getElementById("pp-sample");
  if (sampleBtn && payload.sample) {
    sampleBtn.addEventListener("click", function () {
      document.querySelectorAll(".feature-grid input[data-feature]").forEach(function (input) {
        var value = payload.sample[input.getAttribute("data-feature")];
        if (value !== undefined && value !== null) input.value = value;
      });
    });
  }
  var download = document.getElementById("pp-download");
  if (download && payload.prediction) {
    download.addEventListener("click", function () {
      var blob = new Blob([JSON.stringify(payload, null, 2) + "\n"], { type: "application/json" });
      var url = URL.createObjectURL(blob);
      var a = document.createElement("a");
      a.href = url;
      a.download = payload.run + "-prediction.json";
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      setTimeout(function () { URL.revokeObjectURL(url); }, 1000);
    });
  }
})();
"""


def _playground_page(
    base: Path,
    run_name: str | None = None,
    result: dict | None = None,
    error: str | None = None,
    values: dict | None = None,
    sensitivity: list[dict] | None = None,
) -> HTMLResponse:
    names = _model_runs(base)
    header = [
        '<h1 class="page-title">Prediction playground</h1>',
        '<p class="page-sub">Load a run’s saved <code>model.joblib</code> and score a single row '
        "in memory. Blank fields are filled by the pipeline’s imputer; nothing is written to disk.</p>",
    ]
    if not names:
        parts = header + [
            panel(
                "No saved model",
                raw(
                    str(hint("Train a pipeline run first: python -m mlpipeline train --config configs/default.yaml"))
                    + '<div class="toolbar">'
                    + str(btn("Pipeline runs", "/pipeline"))
                    + "</div>"
                ),
            )
        ]
        return HTMLResponse(
            html_page(
                "Playground",
                "playground",
                raw("".join(str(p) for p in parts)),
                crumbs=[("Workbench", "/"), ("Playground", None)],
            )
        )

    if run_name not in names:
        run_name = names[0]
    bundle = _load_bundle(base / "runs" / run_name / "model.joblib")
    feature_names = [str(f) for f in bundle.get("feature_names") or []]
    values = values or {}
    dataset_name = ((data.load_run(base, run_name)["manifest"].get("dataset") or {}).get("name"))
    medians = _dataset_medians(dataset_name)
    sample = {}
    for feature in feature_names:
        median = medians.get(_normalize_feature(feature))
        if isinstance(median, (int, float)) and math.isfinite(median):
            sample[feature] = round(float(median), 4)

    options = "".join(
        f'<option value="{esc(name)}"{" selected" if name == run_name else ""}>{esc(name)}</option>'
        for name in names
    )
    selector = (
        '<form class="compare-form" method="get" action="/playground">'
        f'<label>Run<select name="run" class="bi-select" onchange="this.form.submit()">{options}</select></label>'
        "<noscript><button class=\"btn\" type=\"submit\">Load</button></noscript>"
        "</form>"
    )

    fields = []
    for index, feature in enumerate(feature_names):
        current = values.get(feature, "")
        fields.append(
            '<label class="feature-field">'
            f"<span>{esc(feature)}</span>"
            f'<input name="f{index}" data-feature="{esc(feature)}" inputmode="decimal" autocomplete="off" '
            f'placeholder="blank = imputed" value="{esc(current)}">'
            "</label>"
        )
    sample_button = (
        '<button class="btn" type="button" id="pp-sample">Load dataset medians</button>'
        if sample
        else ""
    )
    form = (
        '<form method="post" action="/predict">'
        f'<input type="hidden" name="run" value="{esc(run_name)}">'
        f'<div class="feature-grid">{"".join(fields)}</div>'
        '<div class="toolbar" style="margin-top:16px">'
        '<button class="btn" type="submit">Predict</button>'
        + sample_button
        + '<button class="btn" type="reset">Clear</button>'
        "</div></form>"
    )

    parts = header + [selector]
    if error:
        parts.append(panel("Prediction", raw(f'<p class="hint" role="alert">{esc(error)}</p>')))
    if result:
        rows = "".join(
            '<div class="prob-row">'
            f'<span class="prob-name">{esc(item["class"])}</span>'
            '<span class="prob-track">'
            f'<span class="prob-fill" style="width:{item["probability"] * 100:.1f}%"></span></span>'
            f'<span class="prob-val">{item["probability"] * 100:.1f}%</span>'
            "</div>"
            for item in result["probabilities"]
        )
        body = (
            f'<div class="prediction-badge">{esc(result["label"])}</div>'
            + (f'<div class="prob-list">{rows}</div>' if rows else "")
            + str(hint(f"Raw model label: {result['prediction']} · scored in memory from {run_name}"))
            + '<div class="toolbar" style="margin-top:12px">'
            + '<button class="btn" type="button" id="pp-download">Download result JSON</button>'
            + "</div>"
        )
        parts.append(panel("Prediction", raw(body), meta=_bundle_meta(bundle)))
        if sensitivity:
            sens_rows = [
                [fmt(item["feature"]), _pp_cell(item["low"]), _pp_cell(item["high"])]
                for item in sensitivity
            ]
            parts.append(
                panel(
                    "Sensitivity",
                    raw(
                        table(["Feature", "−10%", "+10%"], sens_rows, align=["l", "r", "r"])
                        + str(
                            hint(
                                "Percentage-point change in the predicted class probability when the "
                                "feature moves by ±10%. Blank fields are skipped."
                            )
                        )
                    ),
                    meta="local, model-agnostic probe",
                )
            )
    parts.append(panel("Input features", raw(form), meta=f"{len(feature_names)} features · {_bundle_meta(bundle)}"))
    payload = {
        "run": run_name,
        "model": bundle.get("model_name"),
        "features": values,
        "sample": sample,
        "prediction": result,
        "sensitivity": sensitivity or [],
    }
    payload_json = json.dumps(payload).replace("</", "<\\/")
    parts.append(
        raw(
            f'<script type="application/json" id="pp-data">{payload_json}</script>'
            f"<script>{_PLAYGROUND_SCRIPT}</script>"
        )
    )
    return HTMLResponse(
        html_page(
            "Playground",
            "playground",
            raw("".join(str(p) for p in parts)),
            crumbs=[("Workbench", "/"), ("Playground", None)],
        )
    )


def _json_scalar(value):
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _predict_values(bundle: dict, typed: dict[str, float | None]) -> dict:
    import pandas as pd

    feature_names = [str(f) for f in bundle.get("feature_names") or []]
    frame = pd.DataFrame(
        [[typed.get(feature) for feature in feature_names]],
        columns=feature_names,
        dtype=float,
    )
    pipeline = bundle["pipeline"]
    prediction = pipeline.predict(frame)[0]
    classes = list(getattr(pipeline, "classes_", []))
    labels = [str(name) for name in (bundle.get("class_names") or [str(c) for c in classes])]
    probabilities = []
    if hasattr(pipeline, "predict_proba"):
        for index, value in enumerate(pipeline.predict_proba(frame)[0]):
            if index < len(labels):
                name = labels[index]
            elif index < len(classes):
                name = str(classes[index])
            else:
                name = str(index)
            probabilities.append({"class": name, "probability": float(value)})
    label = str(prediction)
    for klass, name in zip(classes, bundle.get("class_names") or []):
        if klass == prediction:
            label = str(name)
            break
    return {
        "label": label,
        "prediction": _json_scalar(prediction),
        "probabilities": probabilities,
    }


def _json_safe(value):
    value = _json_scalar(value)
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    return str(value)


def _sensitivity(bundle: dict, typed: dict[str, float | None]) -> list[dict]:
    baseline = _predict_values(bundle, typed)
    if not baseline["probabilities"]:
        return []
    label = baseline["label"]
    base_probability = next(
        (item["probability"] for item in baseline["probabilities"] if item["class"] == label), None
    )
    if base_probability is None:
        return []
    rows = []
    for feature, value in typed.items():
        if not isinstance(value, (int, float)):
            continue
        deltas = []
        for probe_value in (value * 0.9 if value else -1.0, value * 1.1 if value else 1.0):
            probe = dict(typed)
            probe[feature] = float(probe_value)
            result = _predict_values(bundle, probe)
            probability = next(
                (item["probability"] for item in result["probabilities"] if item["class"] == label), None
            )
            deltas.append((probability - base_probability) if probability is not None else 0.0)
        rows.append({"feature": feature, "low": deltas[0], "high": deltas[1]})
    rows.sort(key=lambda row: max(abs(row["low"]), abs(row["high"])), reverse=True)
    return rows[:6]


def _pp_cell(value: float):
    cls = "up" if value >= 0 else "down"
    return raw(f'<span class="delta {cls}">{value * 100:+.1f} pp</span>')


def _score_row(base: Path, run_name: str, form) -> HTMLResponse:
    names = _model_runs(base)
    if run_name not in names:
        return _playground_page(base, None, error="That run has no saved model bundle.")
    bundle = _load_bundle(base / "runs" / run_name / "model.joblib")
    feature_names = [str(f) for f in bundle.get("feature_names") or []]

    typed: dict[str, float | None] = {}
    provided: dict[str, str] = {}
    errors = []
    for index, feature in enumerate(feature_names):
        text = str(form.get(f"f{index}") or "").strip()
        provided[feature] = text
        if not text:
            typed[feature] = None
            continue
        try:
            typed[feature] = float(text)
        except ValueError:
            errors.append(f"“{feature}” expects a number, got “{text}”.")
    if errors:
        return _playground_page(base, run_name, error=" ".join(errors), values=provided)

    result = _predict_values(bundle, typed)
    sensitivity = _sensitivity(bundle, typed)
    return _playground_page(base, run_name, result=result, values=provided, sensitivity=sensitivity)


# --------------------------------------------------------------------------- #
# Batch scoring
# --------------------------------------------------------------------------- #

_BATCH_MAX_ROWS = 10_000
_BATCH_PREVIEW_ROWS = 15

_BATCH_SCRIPT = r"""
(function () {
  "use strict";
  var node = document.getElementById("batch-data");
  var btn = document.getElementById("batch-download");
  if (!node || !btn) return;
  var payload;
  try { payload = JSON.parse(node.textContent); } catch (err) { return; }
  function cell(v) {
    if (v === null || v === undefined) return "";
    if (typeof v === "number") return isFinite(v) ? v : "";
    var s = String(v);
    return /[",\n]/.test(s) ? '"' + s.replace(/"/g, '""') + '"' : s;
  }
  btn.addEventListener("click", function () {
    var lines = [payload.columns.map(cell).join(",")];
    payload.rows.forEach(function (row) {
      lines.push(payload.columns.map(function (c) { return cell(row[c]); }).join(","));
    });
    var blob = new Blob([lines.join("\n") + "\n"], { type: "text/csv;charset=utf-8" });
    var url = URL.createObjectURL(blob);
    var a = document.createElement("a");
    a.href = url;
    a.download = payload.name;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    setTimeout(function () { URL.revokeObjectURL(url); }, 1000);
  });
})();
"""


def _discover_csvs(base: Path, limit: int = 40) -> list[str]:
    hits: list[str] = []
    for dirpath, dirnames, filenames in os.walk(base):
        relative = Path(dirpath).relative_to(base)
        if len(relative.parts) >= 4:
            dirnames[:] = []
        dirnames[:] = sorted(d for d in dirnames if not data.is_hidden(d))
        for filename in sorted(filenames):
            if filename.lower().endswith((".csv", ".tsv")):
                hits.append(data.rel_path(base, Path(dirpath) / filename))
                if len(hits) >= limit:
                    return hits
    return hits


def _batch_cell(value) -> str:
    if value is None:
        return "—"
    if isinstance(value, float) and not math.isfinite(value):
        return "—"
    text = fmt(value, 4) if isinstance(value, float) else str(value)
    return text[:80]


def _score_csv(base: Path, run_name: str, csv_path: str) -> tuple[dict | None, str | None]:
    if run_name not in _model_runs(base):
        return None, "Pick a run with a saved model bundle."
    try:
        target = data.safe_target(base, csv_path)
    except ValueError:
        return None, "CSV path must stay inside the project root."
    if not csv_path.strip() or not target.is_file():
        return None, f"CSV not found: {csv_path.strip() or '(blank)'}"
    if target.suffix.lower() not in (".csv", ".tsv"):
        return None, "Only .csv and .tsv files can be scored."

    import pandas as pd

    bundle = _load_bundle(base / "runs" / run_name / "model.joblib")
    feature_names = [str(f) for f in bundle.get("feature_names") or []]
    try:
        frame = pd.read_csv(target, sep="\t" if target.suffix.lower() == ".tsv" else ",")
    except Exception as exc:  # malformed CSV is a user-input problem
        return None, f"Could not read CSV: {exc}"
    missing = [feature for feature in feature_names if feature not in frame.columns]
    if missing:
        shown = ", ".join(missing[:8])
        if len(missing) > 8:
            shown += f"… (+{len(missing) - 8} more)"
        return None, f"CSV is missing feature columns: {shown}"

    truncated = len(frame) > _BATCH_MAX_ROWS
    frame = frame.head(_BATCH_MAX_ROWS)
    pipeline = bundle["pipeline"]
    classes = list(getattr(pipeline, "classes_", []))
    labels = [str(name) for name in (bundle.get("class_names") or [str(c) for c in classes])]
    mapping = {klass: labels[i] if i < len(labels) else str(klass) for i, klass in enumerate(classes)}
    features = frame[feature_names]
    predictions = pipeline.predict(features)
    scored = frame.copy()
    scored["prediction"] = [mapping.get(value, value) for value in predictions]
    if hasattr(pipeline, "predict_proba"):
        scored["confidence"] = pipeline.predict_proba(features).max(axis=1)

    distribution: dict[str, int] = {}
    for value in scored["prediction"]:
        key = str(value)
        distribution[key] = distribution.get(key, 0) + 1
    dist_rows = sorted(distribution.items(), key=lambda item: item[1], reverse=True)

    originals = [column for column in frame.columns]
    preview_columns = originals[:10] + [c for c in ("prediction", "confidence") if c in scored.columns]
    preview = scored[preview_columns].head(_BATCH_PREVIEW_ROWS)
    records = [
        {str(key): _json_safe(value) for key, value in row.items()}
        for row in scored.to_dict(orient="records")
    ]
    result = {
        "path": data.rel_path(base, target),
        "rows": int(len(scored)),
        "truncated": truncated,
        "distribution": dist_rows,
        "mean_confidence": float(scored["confidence"].mean()) if "confidence" in scored.columns else None,
        "preview_columns": [str(c) for c in preview_columns],
        "preview": [[_batch_cell(v) for v in row] for row in preview.itertuples(index=False, name=None)],
        "model": bundle.get("model_name"),
        "payload": {
            "columns": [str(c) for c in scored.columns],
            "rows": records,
            "name": f"{target.stem}_predictions.csv",
        },
    }
    return result, None


def _batch_page(
    base: Path,
    run_name: str | None = None,
    csv_path: str = "",
    result: dict | None = None,
    error: str | None = None,
) -> HTMLResponse:
    names = _model_runs(base)
    header = [
        '<h1 class="page-title">Batch scoring</h1>',
        '<p class="page-sub">Score a CSV already on disk with a run’s saved model. Columns must match the '
        "bundle’s feature names; rows are scored in memory and nothing is written back.</p>",
    ]
    if not names:
        parts = header + [
            panel(
                "No saved model",
                raw(
                    str(hint("Train a pipeline run first: python -m mlpipeline train --config configs/default.yaml"))
                    + '<div class="toolbar">' + str(btn("Pipeline runs", "/pipeline")) + "</div>"
                ),
            )
        ]
        return HTMLResponse(
            html_page(
                "Batch scoring",
                "batch",
                raw("".join(str(p) for p in parts)),
                crumbs=[("Workbench", "/"), ("Batch scoring", None)],
            )
        )

    if run_name not in names:
        run_name = names[0]
    bundle = _load_bundle(base / "runs" / run_name / "model.joblib")
    feature_names = [str(f) for f in bundle.get("feature_names") or []]
    run_options = "".join(
        f'<option value="{esc(name)}"{" selected" if name == run_name else ""}>{esc(name)}</option>'
        for name in names
    )
    csv_options = "".join(f'<option value="{esc(path)}"></option>' for path in _discover_csvs(base))
    form = (
        '<form method="post" action="/batch-predict">'
        '<div class="compare-form" style="margin:0">'
        f'<label>Run<select name="run" class="bi-select">{run_options}</select></label>'
        '<label>CSV path<input class="bi-input" name="path" list="batch-csvs" '
        f'value="{esc(csv_path)}" placeholder="data/input.csv" style="min-width:300px"></label>'
        '<button class="btn" type="submit">Score CSV</button>'
        "</div>"
        f'<datalist id="batch-csvs">{csv_options}</datalist>'
        "</form>"
    )
    needs = ", ".join(feature_names[:6]) + ("…" if len(feature_names) > 6 else "")
    parts = header + [
        panel(
            "Score a CSV",
            raw(form + str(hint(f"Required columns: {needs} · max {fmt(_BATCH_MAX_ROWS)} rows per request."))),
            meta=f"{len(feature_names)} features · {_bundle_meta(bundle)}",
        )
    ]
    if error:
        parts.append(panel("Batch scoring", raw(f'<p class="hint" role="alert">{esc(error)}</p>')))

    if result:
        kpis = stats(
            [
                {"value": fmt(result["rows"]), "label": "Rows scored", "hint": result["path"]},
                {
                    "value": f"{result['mean_confidence'] * 100:.1f}%" if result["mean_confidence"] is not None else "—",
                    "label": "Mean confidence",
                },
                {"value": fmt(len(result["distribution"])), "label": "Predicted labels"},
                {"value": fmt(result["model"]), "label": "Model"},
            ]
        )
        dist_chart = _horizontal_bars(
            [(label, float(count)) for label, count in result["distribution"]], "batch-chart"
        )
        preview = table(
            result["preview_columns"],
            result["preview"],
            align=["l"] * len(result["preview_columns"]),
        )
        payload_json = (
            json.dumps(result["payload"], separators=(",", ":"))
            .replace("<", "\\u003c")
            .replace(">", "\\u003e")
            .replace("&", "\\u0026")
        )
        body = (
            kpis
            + str(dist_chart)
            + str(hint("Predicted-label distribution across the scored rows."))
            + '<div class="toolbar" style="margin-top:14px">'
            '<button type="button" id="batch-download" class="btn">Download predictions CSV</button>'
            "</div>"
            + str(hint(f"Preview of the first {min(result['rows'], _BATCH_PREVIEW_ROWS)} rows."))
            + str(preview)
            + (
                str(hint(f"Only the first {fmt(_BATCH_MAX_ROWS)} rows were scored; the rest were skipped."))
                if result["truncated"]
                else ""
            )
        )
        parts.append(
            panel(
                "Batch scoring",
                raw(body + f'<script type="application/json" id="batch-data">{payload_json}</script>' + f"<script>{_BATCH_SCRIPT}</script>"),
                meta=f"{result['rows']} rows · {result['model']}",
            )
        )
    return HTMLResponse(
        html_page(
            "Batch scoring",
            "batch",
            raw("".join(str(p) for p in parts)),
            crumbs=[("Workbench", "/"), ("Batch scoring", None)],
        )
    )


# --------------------------------------------------------------------------- #
# Global search
# --------------------------------------------------------------------------- #

_SEARCH_FILE_LIMIT = 80
_SEARCH_DEPTH = 4


def _search_files(base: Path, needle: str) -> tuple[list[str], bool]:
    hits: list[str] = []
    for dirpath, dirnames, filenames in os.walk(base):
        relative = Path(dirpath).relative_to(base)
        if len(relative.parts) >= _SEARCH_DEPTH:
            dirnames[:] = []
        dirnames[:] = sorted(d for d in dirnames if not data.is_hidden(d))
        for filename in sorted(filenames):
            if filename.startswith(".") or needle not in filename.lower():
                continue
            hits.append(data.rel_path(base, Path(dirpath) / filename))
            if len(hits) >= _SEARCH_FILE_LIMIT + 1:
                return hits[: _SEARCH_FILE_LIMIT], True
    return hits, False


def _search_page(base: Path, query: str) -> HTMLResponse:
    q = (query or "").strip()
    header = [
        '<h1 class="page-title">Search</h1>',
        '<p class="page-sub">One query across runs, trained models, zoo algorithms and files on disk.</p>',
        '<form class="compare-form" method="get" action="/search">'
        '<label>Query<input class="bi-input" type="search" name="q" '
        f'value="{esc(q)}" placeholder="run, model, algorithm or filename" autocomplete="off"></label>'
        '<button class="btn" type="submit">Search</button>'
        "</form>",
    ]
    if not q:
        parts = header + [
            panel(
                "Search the project",
                raw(
                    str(hint("Try a run id, a model name or a file name — e.g. logistic, run_2026, metrics.json."))
                    + '<div class="toolbar">'
                    + str(btn("Pipeline runs", "/pipeline"))
                    + str(btn("Model zoo", "/zoo"))
                    + str(btn("Artifacts", "/artifacts"))
                    + "</div>"
                ),
            )
        ]
        return HTMLResponse(
            html_page("Search", "search", raw("".join(str(p) for p in parts)), crumbs=[("Workbench", "/"), ("Search", None)])
        )

    needle = q.lower()

    runs = [
        run
        for run in data.list_runs(base)
        if needle in run["name"].lower()
        or needle in str(run.get("model") or "").lower()
        or needle in str(run.get("dataset") or "").lower()
    ]
    run_rows = [
        [
            link(run["name"], f"/pipeline/{run['name']}"),
            fmt(run["model"]),
            fmt(run["dataset"]),
            _metric(run["accuracy"]),
        ]
        for run in runs
    ]

    model_rows = []
    for run in data.list_runs(base):
        manifest = data.load_run(base, run["name"])["manifest"] if (base / "runs" / run["name"]).is_dir() else {}
        for model in (manifest.get("candidates") or {}):
            if needle in str(model).lower():
                score = (manifest.get("candidates") or {}).get(model) or {}
                model_rows.append(
                    [
                        fmt(model),
                        _metric(score.get("best_cv_score") if isinstance(score, dict) else None),
                        link(run["name"], f"/pipeline/{run['name']}"),
                    ]
                )

    zoo_rows = []
    zoo = data.zoo_payload(base) or {}
    for section in ("classification", "regression", "clustering"):
        for result in (zoo.get(section) or {}).get("results") or []:
            algorithm = result.get("algorithm") if isinstance(result, dict) else None
            if algorithm and needle in str(algorithm).lower():
                zoo_rows.append([fmt(algorithm), fmt(section), link("Model zoo", "/zoo")])

    file_hits, files_truncated = _search_files(base, needle)

    total = len(run_rows) + len(model_rows) + len(zoo_rows) + len(file_hits)
    parts = header
    if total == 0:
        parts.append(panel("No matches", hint(f"Nothing matches “{q}”. Try a shorter query.")))
        return HTMLResponse(
            html_page("Search", "search", raw("".join(str(p) for p in parts)), crumbs=[("Workbench", "/"), ("Search", None)])
        )

    parts.append(panel("Pipeline runs", table(["Run", "Model", "Dataset", "Accuracy"], run_rows, align=["l", "l", "l", "r"]), meta=f"{len(run_rows)} hit(s)"))
    parts.append(panel("Model candidates", table(["Model", "Best CV score", "Run"], model_rows, align=["l", "r", "l"]), meta=f"{len(model_rows)} hit(s)"))
    parts.append(panel("Zoo algorithms", table(["Algorithm", "Task", ""], zoo_rows, align=["l", "l", "l"]), meta=f"{len(zoo_rows)} hit(s)"))
    file_meta = f"{len(file_hits)} hit(s)"
    if files_truncated:
        file_meta += f" · capped at {_SEARCH_FILE_LIMIT}"
    file_rows = [[link(rel, f"/artifacts/{rel}")] for rel in file_hits]
    parts.append(panel("Files", table(["Path"], file_rows, align=["l"]), meta=file_meta))
    return HTMLResponse(
        html_page("Search", "search", raw("".join(str(p) for p in parts)), crumbs=[("Workbench", "/"), ("Search", None)])
    )


# --------------------------------------------------------------------------- #
# Data explorer
# --------------------------------------------------------------------------- #

_DATASETS = {
    "breast_cancer": ("classification", "load_breast_cancer", "malignant / benign"),
    "diabetes": ("regression", "load_diabetes", "disease progression (continuous)"),
    "iris": ("clustering", "load_iris", "three iris species"),
}

_SAMPLE_CACHE: dict[str, dict[str, float]] = {}


def _normalize_feature(name) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def _dataset_medians(dataset_name: str | None) -> dict[str, float]:
    if not dataset_name or dataset_name not in _DATASETS:
        return {}
    if dataset_name in _SAMPLE_CACHE:
        return _SAMPLE_CACHE[dataset_name]
    _, loader_name, _ = _DATASETS[dataset_name]
    try:
        import numpy as np
        from sklearn import datasets as sklearn_data

        bunch = getattr(sklearn_data, loader_name)()
        matrix = np.asarray(bunch.data, dtype=float)
        medians = np.nanmedian(matrix, axis=0)
    except Exception:
        return {}
    values = {
        _normalize_feature(column): float(median)
        for column, median in zip(bunch.feature_names, medians)
    }
    _SAMPLE_CACHE[dataset_name] = values
    return values


def _horizontal_bars(entries, class_name: str, left: int = 150) -> object:
    if not entries:
        return raw("")
    entries = entries[:12]
    total = sum(value for _, value in entries) or 1.0
    width, row_h, right = 640, 22, 96
    height = len(entries) * row_h + 8
    peak = max(value for _, value in entries) or 1.0
    plot_w = width - left - right
    parts = [
        f'<svg class="{class_name}" viewBox="0 0 {width} {height}" role="img">'
    ]
    for index, (label, value) in enumerate(entries):
        y = index * row_h + 3
        bar_w = max(1.0, plot_w * value / peak)
        name = label if len(label) <= 20 else label[:19] + "…"
        parts.append(
            f'<text x="{left - 8}" y="{y + 12}" text-anchor="end" font-size="11" '
            f'fill="#334155">{esc(name)}</text>'
        )
        parts.append(
            f'<rect x="{left}" y="{y}" width="{bar_w:.1f}" height="{row_h - 7}" '
            'rx="3" fill="#93b4f5"></rect>'
        )
        parts.append(
            f'<text x="{left + bar_w + 6:.1f}" y="{y + 12}" font-size="10.5" '
            f'fill="#475569">{value:,.0f} · {value / total * 100:.0f}%</text>'
        )
    parts.append("</svg>")
    return raw("".join(parts))


def _support_chart(per_class) -> object:
    entries = []
    for label, values in (per_class or {}).items():
        if not isinstance(values, dict) or label in ("accuracy", "macro avg", "weighted avg"):
            continue
        support = values.get("support")
        if isinstance(support, (int, float)) and math.isfinite(support):
            entries.append((str(label), float(support)))
    return _horizontal_bars(entries, "support-chart")


def _histogram_svg(values, bins: int = 12, width: int = 250, height: int = 78) -> object:
    values = [float(v) for v in values if isinstance(v, (int, float))]
    if not values:
        return raw("")
    lo, hi = min(values), max(values)
    if hi - lo < 1e-12:
        hi = lo + 1.0
    counts = [0] * bins
    for value in values:
        index = min(bins - 1, max(0, int((value - lo) / (hi - lo) * bins)))
        counts[index] += 1
    peak = max(counts) or 1
    pad = 6
    plot_w = width - 2 * pad
    plot_h = height - 2 * pad
    bar_w = plot_w / bins
    parts = ['<svg class="mini-hist" viewBox="0 0 %d %d" role="img" aria-label="distribution">' % (width, height)]
    for index, count in enumerate(counts):
        bar_h = (count / peak) * plot_h
        parts.append(
            f'<rect x="{pad + index * bar_w + 0.6:.1f}" y="{pad + plot_h - bar_h:.1f}" '
            f'width="{max(1.0, bar_w - 1.2):.1f}" height="{max(0.8, bar_h):.1f}" '
            'rx="1.5" fill="#93b4f5"></rect>'
        )
    parts.append(f'<text x="{pad}" y="{height - 1}" font-size="7.5" fill="#8a97ab">{lo:.3g}</text>')
    parts.append(
        f'<text x="{width - pad}" y="{height - 1}" text-anchor="end" font-size="7.5" '
        f'fill="#8a97ab">{hi:.3g}</text>'
    )
    parts.append("</svg>")
    return raw("".join(parts))


def _column_stats(columns) -> list[dict]:
    stats = []
    for values in columns:
        n = len(values) or 1
        mean = sum(values) / n
        variance = sum((value - mean) ** 2 for value in values) / n
        stats.append(
            {
                "mean": mean,
                "std": math.sqrt(variance),
                "min": min(values),
                "max": max(values),
                "var": variance,
            }
        )
    return stats


def _corr_matrix(columns) -> list[list[float]]:
    n = len(columns[0]) if columns else 0
    means = [sum(column) / n for column in columns]
    sds = [
        math.sqrt(sum((value - mean) ** 2 for value in column) / n) or 1.0
        for column, mean in zip(columns, means)
    ]
    matrix = []
    for i, left in enumerate(columns):
        row = []
        for j, right in enumerate(columns):
            if i == j:
                row.append(1.0)
                continue
            cov = sum((a - means[i]) * (b - means[j]) for a, b in zip(left, right))
            row.append(max(-1.0, min(1.0, cov / (n * sds[i] * sds[j]))))
        matrix.append(row)
    return matrix


def _corr_color(value: float) -> str:
    alpha = 0.08 + 0.82 * min(1.0, abs(value))
    return f"rgba(37,99,235,{alpha:.2f})" if value >= 0 else f"rgba(220,38,38,{alpha:.2f})"


def _heatmap_svg(names, matrix) -> object:
    if not names:
        return raw("")
    cell, left, top = 28, 150, 92
    width = left + cell * len(names) + 16
    height = top + cell * len(names) + 8
    parts = [
        f'<svg class="heatmap" viewBox="0 0 {width} {height}" role="img" '
        'aria-label="Correlation heatmap of the most variable features">'
    ]
    for index, name in enumerate(names):
        label = name if len(name) <= 22 else name[:21] + "…"
        y = top + index * cell + cell / 2 + 3
        parts.append(
            f'<text x="{left - 6}" y="{y}" text-anchor="end" font-size="9.5" '
            f'fill="#334155">{esc(label)}</text>'
        )
        x = left + index * cell + cell / 2
        parts.append(
            f'<text x="{x}" y="{top - 34}" font-size="9" fill="#334155" '
            f'text-anchor="start" transform="rotate(-55 {x} {top - 34})">{esc(label)}</text>'
        )
    for r, row in enumerate(matrix):
        for c, value in enumerate(row):
            x = left + c * cell
            y = top + r * cell
            parts.append(
                f'<rect x="{x}" y="{y}" width="{cell - 1}" height="{cell - 1}" rx="2" '
                f'fill="{_corr_color(value)}"><title>{esc(names[r])} × {esc(names[c])}: {value:+.3f}'
                "</title></rect>"
            )
    parts.append("</svg>")
    return raw("".join(parts))


def _target_correlations(feature_names, columns, target) -> list[tuple[str, float]]:
    n = len(target)
    target_mean = sum(target) / n
    target_ss = math.sqrt(sum((value - target_mean) ** 2 for value in target)) or 1.0
    entries = []
    for name, column in zip(feature_names, columns):
        mean = sum(column) / n
        ss = math.sqrt(sum((value - mean) ** 2 for value in column)) or 1.0
        cov = sum((a - mean) * (b - target_mean) for a, b in zip(column, target))
        entries.append((name, max(-1.0, min(1.0, cov / (ss * target_ss)))))
    entries.sort(key=lambda item: abs(item[1]), reverse=True)
    return entries[:10]


def _target_corr_svg(entries) -> object:
    if not entries:
        return raw("")
    width, row_h, left, right = 640, 22, 210, 140
    height = len(entries) * row_h + 8
    middle = left + (width - left - right) / 2
    half = (width - left - right) / 2
    parts = [
        f'<svg class="target-corr" viewBox="0 0 {width} {height}" role="img" '
        'aria-label="Feature correlation with the target">',
        f'<line x1="{middle:.1f}" y1="0" x2="{middle:.1f}" y2="{height}" stroke="#e3e8f1"></line>',
    ]
    for index, (name, value) in enumerate(entries):
        y = index * row_h + 5
        bar_w = abs(value) * half
        x = middle - bar_w if value < 0 else middle
        color = "#ef4444" if value < 0 else "#2563eb"
        label = name if len(name) <= 26 else name[:25] + "…"
        parts.append(
            f'<text x="{left - 8}" y="{y + 13}" text-anchor="end" font-size="11" '
            f'fill="#334155">{esc(label)}</text>'
        )
        parts.append(
            f'<rect x="{x:.1f}" y="{y}" width="{max(1.0, bar_w):.1f}" height="{row_h - 13}" '
            f'rx="3" fill="{color}" fill-opacity="0.85"></rect>'
        )
        text_x = middle + bar_w + 6 if value >= 0 else middle - bar_w - 6
        anchor = "start" if value >= 0 else "end"
        parts.append(
            f'<text x="{text_x:.1f}" y="{y + 12}" text-anchor="{anchor}" font-size="10.5" '
            f'fill="#475569">{value:+.3f}</text>'
        )
    parts.append("</svg>")
    return raw("".join(parts))


def _data_page(base: Path, name: str | None) -> HTMLResponse:
    if name not in _DATASETS:
        name = "breast_cancer"
    task, _, note = _DATASETS[name]
    header = [
        '<h1 class="page-title">Data explorer</h1>',
        '<p class="page-sub">Profile the bundled scikit-learn datasets the pipeline and zoo train on: '
        "target balance, feature statistics, distributions and a correlation heatmap. Everything is "
        "computed in memory from scikit-learn — no files are written.</p>",
    ]
    options = "".join(
        f'<option value="{esc(key)}"{" selected" if key == name else ""}>{esc(key)} · {esc(spec[0])}</option>'
        for key, spec in _DATASETS.items()
    )
    selector = (
        '<form class="compare-form" method="get" action="/data">'
        f'<label>Dataset<select name="dataset" class="bi-select" onchange="this.form.submit()">{options}</select></label>'
        '<noscript><button class="btn" type="submit">Load</button></noscript>'
        "</form>"
    )
    try:
        from sklearn import datasets as sklearn_datasets

        bunch = getattr(sklearn_datasets, _DATASETS[name][1])()
    except Exception as exc:  # pragma: no cover - import/environment failure
        parts = header + [panel("Dataset unavailable", hint(f"Could not load {name}: {exc}"))]
        return HTMLResponse(
            html_page("Data explorer", "data", raw("".join(str(p) for p in parts)), crumbs=[("Workbench", "/"), ("Data explorer", None)])
        )

    raw_rows = bunch.data.tolist() if hasattr(bunch.data, "tolist") else [list(r) for r in bunch.data]
    feature_names = [str(f) for f in bunch.feature_names]
    target = [float(value) for value in bunch.target]
    target_names = [str(t) for t in getattr(bunch, "target_names", [])]
    columns = [[row[i] for row in raw_rows] for i in range(len(feature_names))]
    stats_rows = _column_stats(columns)

    unique = sorted(set(target))
    cards = [
        {"value": fmt(len(raw_rows)), "label": "Rows"},
        {"value": fmt(len(feature_names)), "label": "Features"},
        {
            "value": fmt(len(unique)) if task != "regression" else f"{target and min(target):.3g}–{max(target):.3g}",
            "label": "Target levels" if task != "regression" else "Target range",
            "hint": task,
        },
        {"value": fmt(name), "label": "Dataset", "hint": note},
    ]

    if task == "regression":
        target_body = [
            _histogram_svg(target, bins=14, width=640, height=150),
            hint("Distribution of the continuous target across rows."),
        ]
        target_meta = "continuous target"
    else:
        counts = {}
        for value in target:
            counts[value] = counts.get(value, 0) + 1
        entries = []
        for index, value in enumerate(sorted(counts)):
            label = target_names[index] if index < len(target_names) else f"class {value:g}"
            entries.append((label, float(counts[value])))
        target_body = [
            _horizontal_bars(entries, "balance-chart"),
            hint("Rows per class — an imbalanced target changes which metrics matter."),
        ]
        target_meta = f"{len(entries)} classes"

    stat_table = [
        [fmt(feature_names[i]), _metric(stats["mean"]), _metric(stats["std"]), _metric(stats["min"], 3), _metric(stats["max"], 3)]
        for i, stats in enumerate(stats_rows)
    ]

    by_variance = sorted(range(len(feature_names)), key=lambda i: stats_rows[i]["var"], reverse=True)
    hist_figures = "".join(
        f'<figure class="shot"><figcaption>{esc(feature_names[i])}</figcaption>'
        f'{_histogram_svg(columns[i])}</figure>'
        for i in by_variance[:6]
    )
    top = by_variance[:10]
    heatmap = _heatmap_svg([feature_names[i] for i in top], _corr_matrix([columns[i] for i in top]))
    target_corr = _target_corr_svg(_target_correlations(feature_names, columns, target))

    parts = header + [
        selector,
        stats(cards),
        panel("Target", raw("".join(str(b) for b in target_body)), meta=target_meta),
        panel(
            "Feature summary",
            table(["Feature", "Mean", "Std", "Min", "Max"], stat_table, align=["l", "r", "r", "r", "r"]),
            meta=f"{len(feature_names)} features",
        ),
        panel(
            "Feature distributions",
            raw(f'<div class="shots">{hist_figures}</div>'),
            meta="six most variable features",
        ),
        panel(
            "Correlation heatmap",
            raw(
                str(heatmap)
                + str(hint("Top ten features by variance. Blue is positive, red is negative; hover a cell for the exact coefficient."))
            ),
            meta="Pearson r",
        ),
        panel(
            "Target correlation",
            raw(
                str(target_corr)
                + str(hint("Pearson r between each feature and the numeric target (classes encoded 0/1)."))
            ),
            meta="top ten by |r|",
        ),
    ]
    return HTMLResponse(
        html_page("Data explorer", "data", raw("".join(str(p) for p in parts)), crumbs=[("Workbench", "/"), ("Data explorer", None)])
    )


# --------------------------------------------------------------------------- #
# Run report
# --------------------------------------------------------------------------- #


def _md_cell(value) -> str:
    text = "—" if value is None else str(value)
    return text.replace("|", "\\|").replace("\n", " ")


def _run_report_markdown(base: Path, name: str) -> str:
    run = data.load_run(base, name)
    metrics = run["metrics"]
    manifest = run["manifest"]
    dataset = manifest.get("dataset") or {}
    elapsed = manifest.get("elapsed_seconds")

    lines = [f"# Run `{name}`", ""]
    lines.append(f"- **Model:** `{_md_cell(metrics.get('model') or manifest.get('selected_model'))}`")
    lines.append(f"- **Dataset:** `{_md_cell(dataset.get('name'))}` ({fmt(dataset.get('n_samples'))} rows, {fmt(dataset.get('n_features'))} features)")
    lines.append(f"- **Created:** {_md_cell(manifest.get('created_at'))}")
    lines.append(f"- **Training time:** {elapsed:.2f}s" if isinstance(elapsed, (int, float)) else "- **Training time:** —")
    lines.append(f"- **Held-out test rows:** {fmt(metrics.get('n_test'))}")
    lines.append("")

    lines += ["## Test metrics", "", "| Metric | Value |", "| --- | --- |"]
    for label, key in (("Accuracy", "accuracy"), ("F1", "f1"), ("Precision", "precision"), ("Recall", "recall"), ("ROC-AUC", "roc_auc")):
        lines.append(f"| {label} | {_md_cell(_metric(metrics.get(key)))} |")
    lines.append("")

    per_class = {k: v for k, v in (metrics.get("per_class") or {}).items() if isinstance(v, dict)}
    if per_class:
        lines += ["## Per-class report", "", "| Class | Precision | Recall | F1 | Support |", "| --- | --- | --- | --- | --- |"]
        for label, values in per_class.items():
            lines.append(
                "| {label} | {p} | {r} | {f} | {s} |".format(
                    label=_md_cell(label),
                    p=_md_cell(_metric(values.get("precision"), 3)),
                    r=_md_cell(_metric(values.get("recall"), 3)),
                    f=_md_cell(_metric(values.get("f1-score"), 3)),
                    s=_md_cell(fmt(values.get("support"))),
                )
            )
        lines.append("")

    candidates = manifest.get("candidates") or {}
    if candidates:
        lines += ["## Model selection (CV)", "", "| Model | Best CV score | CV std | Combos |", "| --- | --- | --- | --- |"]
        for model, info in sorted(candidates.items(), key=_cv_key, reverse=True):
            if not isinstance(info, dict):
                continue
            lines.append(
                f"| {_md_cell(model)} | {_md_cell(_metric(info.get('best_cv_score')))} | "
                f"{_md_cell(_metric(info.get('cv_std')))} | {_md_cell(fmt(info.get('n_candidates')))} |"
            )
        lines.append("")

    importances_path = run["dir"] / "feature_importances.csv"
    if importances_path.is_file():
        preview = data.csv_preview(importances_path, max_rows=15)
        if preview["headers"] and preview["rows"]:
            lines += ["## Feature importances", "", "| " + " | ".join(_md_cell(h) for h in preview["headers"]) + " |"]
            lines.append("| " + " | ".join("---" for _ in preview["headers"]) + " |")
            for row in preview["rows"]:
                lines.append("| " + " | ".join(_md_cell(cell) for cell in row) + " |")
            lines.append("")

    versions = manifest.get("versions") or {}
    if versions:
        lines += ["## Versions", "", "| Library | Version |", "| --- | --- |"]
        for library, version in versions.items():
            lines.append(f"| {_md_cell(library)} | {_md_cell(version)} |")
        lines.append("")

    lines += ["## Reproduce", "", "```bash", "python -m mlpipeline train --config configs/default.yaml", "```", ""]
    return "\n".join(lines)


def _model_card_markdown(base: Path, name: str) -> str:
    run = data.load_run(base, name)
    metrics = run["metrics"]
    manifest = run["manifest"]
    dataset = manifest.get("dataset") or {}
    bundle = None
    bundle_path = run["dir"] / "model.joblib"
    if bundle_path.is_file():
        try:
            bundle = _load_bundle(bundle_path)
        except Exception:
            bundle = None
    bundle = bundle or {}
    model_name = metrics.get("model") or manifest.get("selected_model") or bundle.get("model_name")
    elapsed = manifest.get("elapsed_seconds")

    lines = [f"# Model card: `{name}`", "", "## Overview", "", "| Field | Value |", "| --- | --- |"]
    overview = [
        ("Run", f"`{name}`"),
        ("Model", _md_cell(model_name)),
        ("Dataset", _md_cell(dataset.get("name"))),
        ("Created", _md_cell(manifest.get("created_at"))),
        ("Training time", f"{elapsed:.2f}s" if isinstance(elapsed, (int, float)) else "—"),
        ("Seed", fmt(manifest.get("seed"))),
        ("Held-out test rows", fmt(metrics.get("n_test"))),
    ]
    for label, value in overview:
        lines.append(f"| {label} | {value} |")
    lines += [
        "",
        "## Intended use",
        "",
        f"Tabular classification trained by `mlpipeline` for the `{_md_cell(dataset.get('name'))}` dataset. "
        "Use it for offline analysis and local scoring through the workbench playground; "
        "retrain on representative data before production use.",
        "",
        "## Test metrics",
        "",
        "| Metric | Value |",
        "| --- | --- |",
    ]
    for label, key in (
        ("Accuracy", "accuracy"),
        ("F1", "f1"),
        ("Precision", "precision"),
        ("Recall", "recall"),
        ("ROC-AUC", "roc_auc"),
    ):
        lines.append(f"| {label} | {_md_cell(_metric(metrics.get(key)))} |")
    lines.append("")

    per_class = {k: v for k, v in (metrics.get("per_class") or {}).items() if isinstance(v, dict)}
    if per_class:
        lines += ["## Per-class report", "", "| Class | Precision | Recall | F1 | Support |", "| --- | --- | --- | --- | --- |"]
        for label, info in per_class.items():
            lines.append(
                "| {label} | {p} | {r} | {f} | {s} |".format(
                    label=_md_cell(label),
                    p=_md_cell(_metric(info.get("precision"), 3)),
                    r=_md_cell(_metric(info.get("recall"), 3)),
                    f=_md_cell(_metric(info.get("f1-score"), 3)),
                    s=_md_cell(fmt(info.get("support"))),
                )
            )
        lines.append("")

    classes = bundle.get("class_names") or []
    features = [str(feature) for feature in bundle.get("feature_names") or []]
    if classes:
        lines += ["## Classes", "", ", ".join(f"`{_md_cell(c)}`" for c in classes), ""]
    if features:
        lines += [f"## Features ({len(features)})", "", "```", ", ".join(features), "```", ""]
    best_params = bundle.get("best_params") or {}
    if best_params:
        lines += ["## Best hyperparameters", "", "```json", json.dumps(best_params, indent=2), "```", ""]

    versions = manifest.get("versions") or {}
    if versions:
        lines += ["## Versions", "", "| Library | Version |", "| --- | --- |"]
        for library, version in versions.items():
            lines.append(f"| {_md_cell(library)} | {_md_cell(version)} |")
        lines.append("")

    lines += [
        "## Reproduce",
        "",
        "```bash",
        "python -m mlpipeline train --config configs/default.yaml",
        "```",
        "",
    ]
    return "\n".join(lines)


def _run_page(base: Path, name: str) -> HTMLResponse:
    run = data.load_run(base, name)
    run_dir = run["dir"]
    metrics = run["metrics"]
    manifest = run["manifest"]
    dataset = manifest.get("dataset") or {}
    candidates = manifest.get("candidates") or {}

    subtitle_bits = []
    if dataset.get("name"):
        subtitle_bits.append(f"dataset {dataset['name']}")
    if metrics.get("model") or manifest.get("selected_model"):
        subtitle_bits.append(f"model {metrics.get('model') or manifest.get('selected_model')}")
    if manifest.get("seed") is not None:
        subtitle_bits.append(f"seed {manifest['seed']}")

    header = [
        f'<h1 class="page-title">{esc(name)}</h1>',
        f'<p class="page-sub">{esc(" · ".join(subtitle_bits))}</p>',
    ]

    toolbar = ['<div class="toolbar">']
    for filename, label in [
        ("model.joblib", "model.joblib"),
        ("metrics.json", "metrics.json"),
        ("manifest.json", "manifest.json"),
        ("config.yaml", "config.yaml"),
    ]:
        if (run_dir / filename).is_file():
            toolbar.append(str(btn(label, f"/files/{data.rel_path(base, run_dir / filename)}")))
    toolbar.append(str(btn("Run report (Markdown)", f"/pipeline/{name}/report.md")))
    toolbar.append(str(btn("Model card (Markdown)", f"/pipeline/{name}/model-card.md")))
    toolbar.append(str(btn("Open run folder", f"/artifacts/runs/{name}")))
    toolbar.append("</div>")
    header.append("".join(toolbar))

    cards = [
        {"value": _metric(metrics.get("accuracy")), "label": "Accuracy"},
        {"value": _metric(metrics.get("f1")), "label": "F1 score"},
        {"value": _metric(metrics.get("precision")), "label": "Precision"},
        {"value": _metric(metrics.get("recall")), "label": "Recall"},
        {"value": _metric(metrics.get("roc_auc")), "label": "ROC-AUC"},
        {
            "value": f"{manifest['elapsed_seconds']:.1f}s" if isinstance(manifest.get("elapsed_seconds"), (int, float)) else "—",
            "label": "Training time",
        },
    ]
    header.append(str(stats(cards)))
    parts = header

    bundle_path = run_dir / "model.joblib"
    if bundle_path.is_file():
        try:
            bundle = _load_bundle(bundle_path)
        except Exception:  # a corrupt bundle should not break the run page
            bundle = None
        if bundle:
            best_params = bundle.get("best_params") or {}
            card_rows = [
                ["Model", fmt(bundle.get("model_name"))],
                ["Trained at", _when(bundle.get("trained_at"))],
                ["Features", fmt(len(bundle.get("feature_names") or []))],
                ["Classes", ", ".join(str(c) for c in bundle.get("class_names") or []) or "—"],
                ["Best params", ", ".join(f"{k}={v}" for k, v in sorted(best_params.items())) or "default"],
            ]
            parts.append(
                panel(
                    "Model card",
                    table(["Field", "Value"], card_rows, align=["l", "l"]),
                    meta=link("try it in the playground →", f"/playground?run={name}"),
                )
            )

    plots = []
    for filename, caption in [
        ("confusion_matrix.png", "Confusion matrix (test set)"),
        ("roc_curve.png", "ROC curve (test set)"),
    ]:
        target = run_dir / filename
        if target.is_file():
            plots.append(figure(f"/files/{data.rel_path(base, target)}", caption))
    if plots:
        parts.append(panel("Plots", raw(f'<div class="shots">{"".join(str(p) for p in plots)}</div>')))

    cand_rows = []
    for model_name, info in sorted(candidates.items(), key=_cv_key, reverse=True):
        if not isinstance(info, dict):
            continue
        params = info.get("best_params") or {}
        params_text = ", ".join(f"{k}={v}" for k, v in sorted(params.items())) or "default"
        cand_rows.append(
            [
                fmt(model_name),
                _metric(info.get("best_cv_score")),
                _metric(info.get("cv_std")),
                params_text,
                fmt(info.get("n_candidates")),
            ]
        )
    left = panel(
        "Model selection (CV)",
        table(
            ["Model", "Best CV score", "CV std", "Best params", "Combos"],
            cand_rows,
            align=["l", "r", "r", "l", "r"],
            empty="No candidate scores recorded.",
        ),
        meta="GridSearchCV on stratified folds",
    )

    per_class = metrics.get("per_class") or {}
    class_rows = []
    for label, values in per_class.items():
        if not isinstance(values, dict):
            continue
        class_rows.append(
            [
                fmt(label),
                _metric(values.get("precision"), 3),
                _metric(values.get("recall"), 3),
                _metric(values.get("f1-score"), 3),
                fmt(values.get("support")),
            ]
        )
    class_body = []
    support_chart = _support_chart(per_class)
    if support_chart:
        class_body.append(support_chart)
        class_body.append(hint("Class balance in the held-out test split (rows per class)."))
    class_body.append(
        table(
            ["Class", "Precision", "Recall", "F1", "Support"],
            class_rows,
            align=["l", "r", "r", "r", "r"],
            empty="No per-class breakdown recorded.",
        )
    )
    right = panel(
        "Per-class report",
        raw("".join(str(b) for b in class_body)),
        meta=f"{metrics.get('n_test', '—')} test rows · {metrics.get('n_classes', '—')} classes",
    )
    parts.append(f'<div class="grid-2">{esc(left)}{esc(right)}</div>')

    report_path = run_dir / "classification_report.txt"
    if report_path.is_file():
        text, _ = data.read_text(report_path)
        parts.append(panel("Classification report", pre(text), meta=link("raw file", f"/artifacts/{data.rel_path(base, report_path)}")))

    importances_path = run_dir / "feature_importances.csv"
    if importances_path.is_file():
        preview = data.csv_preview(importances_path, max_rows=40)
        rows = [[_csv_cell(cell) for cell in row] for row in preview["rows"]]
        shown_note = f"showing {preview['shown']} of {preview['total']} rows"
        if preview["capped"]:
            shown_note += " (scan capped)"
        body = []
        chart = _feature_chart(preview["rows"])
        if chart:
            body.append(chart)
            body.append(hint("Top features by importance. Full values in the table below."))
        body.append(table(preview["headers"], rows, align=["l"] + ["r"] * (len(preview["headers"]) - 1)))
        body.append(hint(shown_note))
        parts.append(
            panel(
                "Feature importances",
                raw("".join(str(b) for b in body)),
                meta=link("raw CSV", f"/artifacts/{data.rel_path(base, importances_path)}"),
            )
        )

    config_path = run_dir / "config.yaml"
    config_text = data.read_text(config_path)[0] if config_path.is_file() else "(config snapshot not found)"
    manifest_text = json.dumps(manifest, indent=2)[:120_000] if manifest else "(manifest not found)"
    left = panel("Config snapshot", pre(config_text), meta="config.yaml")
    right = panel("Manifest", pre(manifest_text), meta="provenance + library versions")
    parts.append(f'<div class="grid-2">{esc(left)}{esc(right)}</div>')

    return HTMLResponse(
        html_page(
            name,
            "pipeline",
            raw("".join(str(p) for p in parts)),
            crumbs=[("Workbench", "/"), ("Pipeline runs", "/pipeline"), (name, None)],
        )
    )


# --------------------------------------------------------------------------- #
# Artifact browser
# --------------------------------------------------------------------------- #


def _artifact_listing(base: Path, rel: str) -> HTMLResponse:
    try:
        target, entries = data.list_entries(base, rel)
    except ValueError:
        raise HTTPException(status_code=404, detail="Folder not found")

    parts = []
    title = "Project root" if not rel else rel.rsplit("/", 1)[-1]
    parts.append(f'<h1 class="page-title">{esc(title if rel else "Artifacts")}</h1>')
    parts.append(
        '<p class="page-sub">Browse every tracked folder: runs, plots, reports, source and '
        "configs. Click a file to preview CSV, JSON, Markdown and images inline.</p>"
    )

    rows = []
    if rel:
        parent = rel.rsplit("/", 1)[0] if "/" in rel else ""
        rows.append([raw(f'{_file_glyph({"is_dir": True, "ext": ""})}{link("..", f"/artifacts/{parent}")}'), "—", "—"])
    for entry in entries:
        name = raw(f'{_file_glyph(entry)}{link(entry["name"], f"/artifacts/{entry["rel"]}")}')
        size = "—" if entry["is_dir"] else human_size(entry["size"])
        rows.append([name, size, entry["mtime"].strftime("%Y-%m-%d %H:%M")])

    crumb_parts = [("Artifacts", "/artifacts")]
    if rel:
        segments = rel.split("/")
        acc = []
        for index, segment in enumerate(segments):
            acc.append(segment)
            path = "/".join(acc)
            crumb_parts.append((segment, None if index == len(segments) - 1 else f"/artifacts/{path}"))

    filter_bar = (
        '<div class="toolbar">'
        '<input id="listing-filter" class="bi-input" type="search" placeholder="Filter names…" '
        'aria-label="Filter names">'
        "</div>"
    )
    parts.append(
        panel(
            "Contents",
            raw(
                filter_bar
                + str(
                    table(
                        ["Name", "Size", "Modified"],
                        rows,
                        align=["l", "r", "l"],
                        empty="This folder is empty.",
                    )
                )
            ),
            meta=f"{len(entries)} item(s)",
        )
    )
    parts.append(
        raw(
            "<script>(function(){var box=document.getElementById('listing-filter');"
            "var body=document.querySelector('.panel table tbody');if(!box||!body)return;"
            "var rows=Array.prototype.slice.call(body.querySelectorAll('tr'));"
            "box.addEventListener('input',function(){var q=box.value.toLowerCase();"
            "rows.forEach(function(row){row.style.display=row.textContent.toLowerCase().indexOf(q)>=0?'':'none';});});"
            "})();</script>"
        )
    )
    if not rel:
        parts.append(
            panel(
                "Start here",
                raw(
                    '<div class="toolbar">'
                    + str(btn("Latest run", "/pipeline"))
                    + str(btn("Zoo output", "/artifacts/ml_zoo/output"))
                    + str(btn("Configs", "/artifacts/configs"))
                    + "</div>"
                    + str(hint("Paths are read-only and confined to the project root."))
                ),
            )
        )
    return HTMLResponse(
        html_page(title if rel else "Artifacts", "artifacts", raw("".join(str(p) for p in parts)), crumbs=crumb_parts)
    )


def _artifact_file(base: Path, rel: str) -> HTMLResponse:
    path = data.safe_target(base, rel)
    if not path.is_file():
        raise HTTPException(status_code=404, detail="File not found")
    info = path.stat()
    suffix = path.suffix.lower()
    file_url = f"/files/{data.rel_path(base, path)}"
    crumb_parts = [("Artifacts", "/artifacts")]
    segments = rel.split("/")
    acc = []
    for index, segment in enumerate(segments):
        acc.append(segment)
        crumb_parts.append((segment, None if index == len(segments) - 1 else f"/artifacts/{'/'.join(acc)}"))

    modified = datetime.fromtimestamp(info.st_mtime).strftime("%Y-%m-%d %H:%M")
    parts = [
        f'<h1 class="page-title">{esc(path.name)}</h1>',
        f'<p class="page-sub">{esc(human_size(info.st_size))} · {esc(modified)} · {esc(suffix or "no extension")}</p>',
        raw(
            '<div class="toolbar">'
            f'<a class="btn" href="{esc(file_url)}" download>Download</a>'
            "</div>"
        ),
    ]

    if suffix in IMAGE_EXTS:
        parts.append(panel("Preview", figure(file_url, path.name)))
    elif suffix in TABLE_EXTS:
        preview = data.csv_preview(path)
        if preview["headers"]:
            rows = [[_csv_cell(cell) for cell in row] for row in preview["rows"]]
            total_label = f"{preview['total']}+" if preview["capped"] else f"{preview['total']}"
            body = [
                table(
                    preview["headers"],
                    rows,
                    align=["l"] * len(preview["headers"]),
                ),
                hint(f"showing {preview['shown']} of {total_label} data rows"),
            ]
            if preview["capped"]:
                body.append(hint("row scan capped at 20,000 lines"))
            parts.append(panel("Table preview", raw("".join(str(b) for b in body))))
        else:
            parts.append(panel("Preview", hint("CSV file is empty.")))
    elif suffix == ".json":
        text = data.json_preview(path)
        parts.append(panel("JSON preview", pre(text)))
    elif suffix in TEXT_EXTS:
        text, total = data.read_text(path)
        if suffix in (".md", ".markdown"):
            body = raw(f'<div class="markdown">{render_markdown(text)}</div>')
            title = "Rendered Markdown"
        else:
            body = pre(text)
            title = "Text preview"
        meta = f"truncated · {human_size(total)} total" if total > len(text) else human_size(total)
        parts.append(panel(title, body, meta=meta))
    else:
        parts.append(
            panel(
                "No inline preview",
                hint("This file type is not previewable in the browser. Use the download button."),
            )
        )

    return HTMLResponse(html_page(path.name, "artifacts", raw("".join(str(p) for p in parts)), crumbs=crumb_parts))


def html_page(title: str, active: str, body, crumbs=None) -> str:
    from .html import page as layout

    return layout(title, active, body, crumbs)


# --------------------------------------------------------------------------- #
# App factory
# --------------------------------------------------------------------------- #


def create_app(root: Path | str | None = None) -> FastAPI:
    base = Path(root).resolve() if root is not None else PROJECT_ROOT
    app = FastAPI(title="ML Workbench", docs_url=None, redoc_url=None, openapi_url=None)
    app.state.root = base

    @app.exception_handler(404)
    async def not_found(_request, exc):  # noqa: ANN001
        detail = getattr(exc, "detail", "Not found")
        body = raw(
            '<h1 class="page-title">Not found</h1>'
            f'<p class="page-sub">{esc(detail)}</p>'
            '<div class="toolbar">'
            + str(btn("Dashboard", "/"))
            + str(btn("Pipeline runs", "/pipeline"))
            + str(btn("Artifacts", "/artifacts"))
            + "</div>"
        )
        return HTMLResponse(html_page("Not found", "dashboard", body), status_code=404)

    @app.get("/", response_class=HTMLResponse)
    def dashboard() -> HTMLResponse:
        return _dashboard(base)

    @app.get("/dashboard", response_class=HTMLResponse)
    def bi_dashboard() -> HTMLResponse:
        return _bi_page(base)

    @app.get("/api/dashboard")
    def bi_api() -> JSONResponse:
        return JSONResponse(_bi_payload(base))

    @app.get("/api/runs")
    def api_runs() -> JSONResponse:
        return JSONResponse({"runs": _clean(data.list_runs(base))})

    @app.get("/api/zoo")
    def api_zoo() -> JSONResponse:
        return JSONResponse(_clean(data.zoo_payload(base) or {}))

    @app.get("/api/runs/{run_name}")
    def api_run(run_name: str) -> JSONResponse:
        if not data.RUN_PATTERN.match(run_name) or not (base / "runs" / run_name).is_dir():
            raise HTTPException(status_code=404, detail=f"Run '{run_name}' does not exist")
        run = data.load_run(base, run_name)
        payload = {"name": run_name, "metrics": run["metrics"], "manifest": run["manifest"]}
        model_path = base / "runs" / run_name / "model.joblib"
        if model_path.is_file():
            try:
                bundle = _load_bundle(model_path)
                payload["model"] = {
                    "model_name": bundle.get("model_name"),
                    "feature_names": bundle.get("feature_names"),
                    "class_names": bundle.get("class_names"),
                    "best_params": bundle.get("best_params"),
                    "trained_at": bundle.get("trained_at"),
                }
            except Exception:  # a corrupt bundle should not break the JSON API
                payload["model"] = None
        return JSONResponse(_clean(payload))

    @app.post("/api/predict")
    async def api_predict(request: Request) -> JSONResponse:
        try:
            payload = await request.json()
        except ValueError:
            return JSONResponse({"error": "Body must be JSON."}, status_code=400)
        if not isinstance(payload, dict):
            return JSONResponse({"error": "Body must be a JSON object."}, status_code=400)
        run_name = str(payload.get("run") or "")
        if run_name not in _model_runs(base):
            raise HTTPException(status_code=404, detail=f"Run '{run_name}' has no saved model")
        bundle = _load_bundle(base / "runs" / run_name / "model.joblib")
        feature_names = [str(f) for f in bundle.get("feature_names") or []]
        raw_features = payload.get("features") or {}
        if not isinstance(raw_features, dict):
            return JSONResponse({"error": "features must be an object of feature → number"}, status_code=400)
        typed: dict[str, float | None] = {}
        errors = []
        for feature in feature_names:
            value = raw_features.get(feature)
            if value is None or value == "":
                typed[feature] = None
                continue
            try:
                typed[feature] = float(value)
            except (TypeError, ValueError):
                errors.append(f"{feature} must be numeric")
        if errors:
            return JSONResponse({"error": "; ".join(errors)}, status_code=400)
        result = _predict_values(bundle, typed)
        return JSONResponse(_clean({"run": run_name, "model": bundle.get("model_name"), **result}))

    @app.get("/zoo", response_class=HTMLResponse)
    def zoo() -> HTMLResponse:
        return _zoo_page(base)

    @app.get("/data", response_class=HTMLResponse)
    def data_explorer(dataset: str | None = None) -> HTMLResponse:
        return _data_page(base, dataset)

    @app.get("/pipeline", response_class=HTMLResponse)
    def pipeline() -> HTMLResponse:
        return _pipeline_page(base)

    @app.get("/leaderboard", response_class=HTMLResponse)
    def leaderboard(sort: str = "accuracy") -> HTMLResponse:
        return _leaderboard_page(base, sort)

    @app.get("/importances", response_class=HTMLResponse)
    def importances() -> HTMLResponse:
        return _importances_page(base)

    @app.get("/pipeline/latest")
    def pipeline_latest():
        name = data.latest_run_name(base)
        if not name:
            raise HTTPException(status_code=404, detail="No pipeline runs found")
        return RedirectResponse(url=f"/pipeline/{name}")

    @app.get("/compare", response_class=HTMLResponse)
    def compare(a: str | None = None, b: str | None = None) -> HTMLResponse:
        return _compare_page(base, a, b)

    @app.get("/compare/report.md")
    def compare_report(a: str | None = None, b: str | None = None):
        selection = _compare_selection(base, a, b)
        if selection is None:
            raise HTTPException(status_code=404, detail="Need at least two runs to compare")
        _, a, b = selection
        return Response(
            content=_compare_report_markdown(base, a, b),
            media_type="text/markdown; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{a}-vs-{b}.md"'},
        )

    @app.get("/playground", response_class=HTMLResponse)
    def playground(run: str | None = None) -> HTMLResponse:
        return _playground_page(base, run)

    @app.post("/predict", response_class=HTMLResponse)
    async def predict(request: Request) -> HTMLResponse:
        form = await request.form()
        return _score_row(base, str(form.get("run") or ""), form)

    @app.get("/batch", response_class=HTMLResponse)
    def batch(run: str | None = None) -> HTMLResponse:
        return _batch_page(base, run)

    @app.post("/batch-predict", response_class=HTMLResponse)
    async def batch_predict(request: Request) -> HTMLResponse:
        form = await request.form()
        run_name = str(form.get("run") or "")
        csv_path = str(form.get("path") or "").strip()
        result, error = _score_csv(base, run_name, csv_path)
        return _batch_page(base, run_name, csv_path=csv_path, result=result, error=error)

    @app.get("/search", response_class=HTMLResponse)
    def search(q: str = "") -> HTMLResponse:
        return _search_page(base, q)

    @app.get("/pipeline/{run_name}/report.md")
    def run_report(run_name: str):
        if not data.RUN_PATTERN.match(run_name) or not (base / "runs" / run_name).is_dir():
            raise HTTPException(status_code=404, detail=f"Run '{run_name}' does not exist")
        text = _run_report_markdown(base, run_name)
        return Response(
            content=text,
            media_type="text/markdown; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{run_name}-report.md"'},
        )

    @app.get("/pipeline/{run_name}/model-card.md")
    def run_model_card(run_name: str):
        if not data.RUN_PATTERN.match(run_name) or not (base / "runs" / run_name).is_dir():
            raise HTTPException(status_code=404, detail=f"Run '{run_name}' does not exist")
        text = _model_card_markdown(base, run_name)
        return Response(
            content=text,
            media_type="text/markdown; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{run_name}-model-card.md"'},
        )

    @app.get("/pipeline/{run_name}", response_class=HTMLResponse)
    def run_detail(run_name: str) -> HTMLResponse:
        if not data.RUN_PATTERN.match(run_name):
            raise HTTPException(status_code=404, detail=f"Unknown run '{run_name}'")
        if not (base / "runs" / run_name).is_dir():
            raise HTTPException(status_code=404, detail=f"Run '{run_name}' does not exist")
        return _run_page(base, run_name)

    @app.get("/artifacts", response_class=HTMLResponse)
    def artifacts_root() -> HTMLResponse:
        return _artifact_listing(base, "")

    @app.get("/artifacts/{rel:path}", response_class=HTMLResponse)
    def artifacts(rel: str) -> HTMLResponse:
        try:
            target = data.safe_target(base, rel)
        except ValueError:
            raise HTTPException(status_code=404, detail="Path not found")
        if not target.exists():
            raise HTTPException(status_code=404, detail="Path not found")
        if target.is_dir():
            return _artifact_listing(base, rel)
        return _artifact_file(base, rel)

    @app.get("/files/{rel:path}")
    def files(rel: str):
        try:
            target = data.safe_target(base, rel)
        except ValueError:
            raise HTTPException(status_code=404, detail="Path not found")
        if not target.is_file():
            raise HTTPException(status_code=404, detail="File not found")
        return FileResponse(target)

    @app.get("/favicon.ico")
    def favicon():
        return Response(status_code=204)

    return app
