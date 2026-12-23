"""HTML building blocks for the local workbench (no template engine)."""

from __future__ import annotations

import html as _html
import math


class Markup(str):
    """A pre-escaped HTML fragment; ``esc`` leaves it untouched."""

    def __html__(self) -> str:
        return str(self)


def raw(value) -> Markup:
    return Markup(str(value))


def esc(value) -> str:
    if isinstance(value, Markup):
        return str(value)
    if value is None:
        return "—"
    return _html.escape(str(value))


def fmt(value, digits: int = 4) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, int):
        return f"{value:,}"
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return "—"
        if value.is_integer() and abs(value) >= 2:
            return f"{int(value):,}"
        return f"{value:.{digits}f}"
    return str(value)


def human_size(num) -> str:
    if not isinstance(num, (int, float)):
        return "—"
    size = float(num)
    units = ["B", "KB", "MB", "GB", "TB"]
    unit = 0
    while size >= 1024 and unit < len(units) - 1:
        size /= 1024
        unit += 1
    if unit == 0:
        return f"{int(size)} B"
    return f"{size:.1f} {units[unit]}"


def badge(text, kind: str = "slate") -> Markup:
    return raw(f'<span class="badge {esc(kind)}">{esc(text)}</span>')


def link(text, href) -> Markup:
    return raw(f'<a href="{esc(href)}">{esc(text)}</a>')


def btn(text, href) -> Markup:
    return raw(f'<a class="btn" href="{esc(href)}">{esc(text)}</a>')


def table(headers, rows, align=None, empty: str = "Nothing here yet.") -> Markup:
    if not rows:
        return raw(f'<p class="empty">{esc(empty)}</p>')
    aligns = align or ["l"] * len(headers)
    if len(aligns) != len(headers):
        raise ValueError("align must match headers")
    head = "".join(
        f'<th class="{"num" if a == "r" else ""}">{esc(h)}</th>'
        for h, a in zip(headers, aligns)
    )
    body = []
    for row in rows:
        cells = "".join(
            f'<td class="{"num" if aligns[i] == "r" else ""}">{esc(cell)}</td>'
            for i, cell in enumerate(row)
        )
        body.append(f"<tr>{cells}</tr>")
    return raw(
        '<div class="table-wrap"><table><thead><tr>'
        f"{head}</tr></thead><tbody>{''.join(body)}</tbody></table></div>"
    )


def _sparkline(values) -> str:
    nums = [v for v in values if isinstance(v, (int, float)) and math.isfinite(v)]
    if len(nums) < 2:
        return ""
    width, height, pad = 100.0, 30.0, 4.0
    lo, hi = min(nums), max(nums)
    if hi - lo < 1e-12:
        lo, hi = lo - 0.5, hi + 0.5
    step = (width - 2 * pad) / (len(nums) - 1)
    points = []
    for index, value in enumerate(nums):
        x = pad + index * step
        y = height - pad - (value - lo) / (hi - lo) * (height - 2 * pad)
        points.append((x, y))
    line = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
    area = f"{pad:.1f},{height - pad:.1f} {line} {width - pad:.1f},{height - pad:.1f}"
    last_x, last_y = points[-1]
    return (
        f'<svg class="stat-spark" viewBox="0 0 {width:.0f} {height:.0f}" '
        'preserveAspectRatio="none" aria-hidden="true">'
        f'<polygon points="{area}" fill="#e8efff"></polygon>'
        f'<polyline points="{line}" fill="none" stroke="#2563eb" stroke-width="1.6" '
        'stroke-linejoin="round" stroke-linecap="round" vector-effect="non-scaling-stroke"></polyline>'
        f'<circle cx="{last_x:.1f}" cy="{last_y:.1f}" r="2" fill="#2563eb"></circle>'
        "</svg>"
    )


def stats(items) -> Markup:
    parts = []
    for item in items:
        inner = (
            f'<div class="stat-value">{esc(item["value"])}</div>'
            f'<div class="stat-label">{esc(item["label"])}</div>'
        )
        if item.get("spark"):
            inner += _sparkline(item["spark"])
        if item.get("hint"):
            inner += f'<div class="stat-hint">{esc(item["hint"])}</div>'
        if item.get("href"):
            parts.append(f'<a class="stat" href="{esc(item["href"])}">{inner}</a>')
        else:
            parts.append(f'<div class="stat">{inner}</div>')
    return raw(f'<div class="stats">{"".join(parts)}</div>')


def panel(title, body, meta="") -> Markup:
    return raw(
        f'<section class="panel"><div class="panel-head"><h2>{esc(title)}</h2>'
        f'<div class="panel-meta">{esc(meta)}</div></div>'
        f'<div class="panel-body">{esc(body)}</div></section>'
    )


def figure(src, caption=None) -> Markup:
    alt = esc(caption or "plot")
    return raw(
        '<figure class="shot"><a href="' + esc(src) + '" target="_blank">'
        f'<img src="{esc(src)}" alt="{alt}" loading="lazy"></a>'
        + (f"<figcaption>{esc(caption)}</figcaption>" if caption else "")
        + "</figure>"
    )


def pre(text, class_: str = "code") -> Markup:
    return raw(f'<pre class="{esc(class_)}">{esc(text)}</pre>')


def hint(text) -> Markup:
    return raw(f'<p class="hint">{esc(text)}</p>')


CSS = """
:root {
  --sidebar: #0e1729;
  --sidebar-2: #13213a;
  --bg: #f4f6fb;
  --ink: #172033;
  --muted: #66758c;
  --line: #e3e8f1;
  --accent: #2563eb;
  --accent-2: #1d4ed8;
  --accent-soft: #e8efff;
}
* { box-sizing: border-box; }
html, body { margin: 0; padding: 0; }
body {
  font: 14px/1.5 ui-sans-serif, system-ui, -apple-system, "Segoe UI", Roboto, Arial, sans-serif;
  background: var(--bg);
  color: var(--ink);
}
a { color: var(--accent); text-decoration: none; }
a:hover { text-decoration: underline; }
.sidebar {
  position: fixed; inset: 0 auto 0 0; width: 252px;
  background: linear-gradient(180deg, var(--sidebar) 0%, #0a1120 100%);
  color: #c8d4e6; display: flex; flex-direction: column; z-index: 10;
}
.brand { display: flex; gap: 10px; align-items: center; padding: 18px 18px 14px; }
.logo {
  width: 34px; height: 34px; border-radius: 9px; flex: none;
  background: linear-gradient(135deg, #3b82f6, #22d3ee);
  color: #051022; font-weight: 800; display: grid; place-items: center; font-size: 17px;
}
.brand strong { display: block; color: #fff; font-size: 14.5px; letter-spacing: .2px; }
.brand small { display: block; color: #7f93b3; font-size: 11px; }
.sidebar nav { padding: 4px 10px 14px; overflow-y: auto; flex: 1; }
.nav-label {
  padding: 14px 10px 6px; font-size: 10px; letter-spacing: .14em;
  text-transform: uppercase; color: #6b80a3;
}
.sidebar nav a {
  display: flex; align-items: center; gap: 8px;
  padding: 7px 10px; border-radius: 7px; color: #c8d4e6; font-size: 13px;
  border-left: 3px solid transparent;
}
.sidebar nav a:hover { background: rgba(255,255,255,.06); text-decoration: none; color: #fff; }
.sidebar nav a.active {
  background: linear-gradient(90deg, rgba(37,99,235,.34), rgba(37,99,235,.10));
  border-left-color: #60a5fa; color: #fff; font-weight: 600;
}
.sidebar nav a .glyph { width: 16px; text-align: center; opacity: .85; font-size: 12px; }
.foot {
  padding: 12px 18px; font-size: 11px; color: #6b80a3;
  border-top: 1px solid rgba(255,255,255,.07);
}
main { margin-left: 252px; min-height: 100vh; }
.topbar {
  position: sticky; top: 0; z-index: 5; display: flex; align-items: center;
  justify-content: space-between; gap: 16px; padding: 11px 26px;
  background: rgba(255,255,255,.92); backdrop-filter: blur(6px);
  border-bottom: 1px solid var(--line);
}
.crumbs { font-size: 12.5px; color: var(--muted); display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }
.crumbs .sep { color: #b6c1d4; }
.crumbs strong { color: var(--ink); font-weight: 600; }
.chip {
  font-size: 11px; color: #1e40af; background: var(--accent-soft);
  border: 1px solid #c7d7fe; padding: 3px 9px; border-radius: 999px; white-space: nowrap;
}
.wrap { max-width: 1180px; margin: 0 auto; padding: 26px; }
.page-title { margin: 0 0 4px; font-size: 22px; letter-spacing: -.2px; }
.page-sub { margin: 0 0 20px; color: var(--muted); font-size: 13.5px; max-width: 780px; }
.stats { display: grid; grid-template-columns: repeat(auto-fit, minmax(178px, 1fr)); gap: 13px; margin-bottom: 20px; }
.stat {
  display: block; background: #fff; border: 1px solid var(--line); border-radius: 11px;
  padding: 14px 16px; color: inherit;
}
a.stat:hover { text-decoration: none; border-color: #bcd0f5; box-shadow: 0 4px 14px rgba(37,99,235,.08); }
.stat-value { font-size: 23px; font-weight: 650; letter-spacing: -.4px; font-variant-numeric: tabular-nums; }
.stat-label { font-size: 11.5px; color: var(--muted); margin-top: 2px; }
.stat-hint { font-size: 11px; color: #8a97ab; margin-top: 6px; }
.stat-spark { display: block; width: 100%; height: 30px; margin-top: 9px; }
.panel {
  background: #fff; border: 1px solid var(--line); border-radius: 12px;
  margin-bottom: 20px; overflow: hidden;
}
.panel-head {
  display: flex; align-items: baseline; justify-content: space-between; gap: 12px;
  padding: 13px 18px; border-bottom: 1px solid var(--line); background: #fbfcfe;
}
.panel-head h2 { margin: 0; font-size: 14.5px; }
.panel-meta { font-size: 12px; color: var(--muted); }
.panel-body { padding: 16px 18px; }
.grid-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 0 20px; align-items: start; }
@media (max-width: 980px) { .grid-2 { grid-template-columns: 1fr; } }
.table-wrap { overflow-x: auto; margin: 0 -18px -16px; padding: 0 18px 16px; }
table { width: 100%; border-collapse: collapse; font-size: 13px; }
th {
  text-align: left; font-size: 10.5px; letter-spacing: .07em; text-transform: uppercase;
  color: var(--muted); font-weight: 600; padding: 7px 10px; border-bottom: 1px solid var(--line);
  background: #f8fafd; white-space: nowrap;
}
td { padding: 8px 10px; border-bottom: 1px solid #eef2f8; vertical-align: top; }
tbody tr:last-child td { border-bottom: 0; }
tbody tr:hover { background: #f8fbff; }
th.num, td.num { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
.mono, code { font-family: ui-monospace, "Cascadia Code", Consolas, "Liberation Mono", monospace; font-size: 12.5px; }
.badge {
  display: inline-block; padding: 1.5px 8px; border-radius: 999px;
  font-size: 10.5px; font-weight: 650; letter-spacing: .02em; white-space: nowrap;
  background: #eef2f8; color: #475569; border: 1px solid #e2e8f0;
}
.badge.green { background: #e7f8ef; color: #127a4b; border-color: #bdeed3; }
.badge.amber { background: #fff5e5; color: #b45309; border-color: #fde3b0; }
.badge.blue { background: #e9f0ff; color: #1d4ed8; border-color: #c9d9fe; }
.badge.red { background: #fdecec; color: #b91c1c; border-color: #f6caca; }
.btn {
  display: inline-block; padding: 6px 12px; border-radius: 7px; font-size: 12px;
  border: 1px solid #c9d9fe; background: var(--accent-soft); color: var(--accent-2); font-weight: 600;
}
.btn:hover { background: #dbe7ff; text-decoration: none; }
.empty {
  border: 1px dashed #cfd9e8; border-radius: 10px; padding: 16px 18px;
  color: var(--muted); background: #fbfcfe; margin: 0;
}
.hint { color: var(--muted); font-size: 12.5px; margin: 10px 0 0; }
.shots { display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 16px; }
.shot { margin: 0; }
.shot img {
  width: 100%; height: auto; display: block; border: 1px solid var(--line);
  border-radius: 9px; background: #fff;
}
.shot figcaption { font-size: 12px; color: var(--muted); margin-top: 6px; }
pre.code {
  margin: 0; background: #0f172a; color: #dbe5f3; border-radius: 10px;
  padding: 14px 16px; overflow: auto; font-size: 12px; line-height: 1.55;
  font-family: ui-monospace, "Cascadia Code", Consolas, "Liberation Mono", monospace;
  max-height: 540px;
}
pre.plain { background: #f8fafd; color: var(--ink); border: 1px solid var(--line); }
.toolbar { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; margin-bottom: 14px; }
.file-icon {
  display: inline-block; min-width: 38px; text-align: center; font-size: 9.5px;
  padding: 2px 4px; border-radius: 4px; background: #eef2f8; color: #52627a;
  border: 1px solid #e0e7f1; font-weight: 700; letter-spacing: .04em; margin-right: 7px;
  font-family: ui-monospace, Consolas, monospace;
}
.muted { color: var(--muted); }
.right { text-align: right; }
.bi-head { display: flex; justify-content: space-between; align-items: flex-start; gap: 16px; }
.bi-slicers {
  display: flex; flex-wrap: wrap; gap: 16px; align-items: flex-end;
  background: #fff; border: 1px solid var(--line); border-radius: 12px;
  padding: 12px 16px; margin: 0 0 18px;
}
.slicer { display: flex; flex-direction: column; gap: 5px; min-width: 0; }
.slicer-label {
  font-size: 10.5px; letter-spacing: .08em; text-transform: uppercase;
  color: var(--muted); font-weight: 650;
}
.seg { display: flex; gap: 2px; padding: 2px; background: #f1f5fb; border: 1px solid var(--line); border-radius: 8px; flex-wrap: wrap; }
.seg button {
  border: 0; background: transparent; padding: 5px 11px; border-radius: 6px;
  font: inherit; font-size: 12.5px; color: #475569; cursor: pointer;
}
.seg button:hover { background: #e6eefc; }
.seg button.on { background: #fff; color: var(--accent-2); font-weight: 650; box-shadow: 0 1px 3px rgba(15,23,42,.14); }
.bi-input, .bi-select {
  border: 1px solid #cfd9e8; border-radius: 8px; padding: 7px 10px;
  font: inherit; font-size: 12.5px; background: #fff; color: var(--ink); min-width: 150px;
}
.bi-input:focus, .bi-select:focus { outline: 2px solid #bfd4ff; border-color: #93b4f5; }
.bi-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; margin-bottom: 8px; }
.bi-card {
  background: #fff; border: 1px solid var(--line); border-radius: 12px;
  padding: 14px 16px 12px; box-shadow: 0 1px 2px rgba(15,23,42,.04); min-width: 0;
}
.bi-card.span2 { grid-column: span 2; }
.bi-card-head { display: flex; justify-content: space-between; align-items: flex-start; gap: 10px; margin-bottom: 8px; }
.bi-card-head h2 { margin: 0; font-size: 13.5px; }
.bi-card-head p { margin: 2px 0 0; font-size: 11.5px; color: var(--muted); }
.chart { width: 100%; }
.chart-svg { display: block; width: 100%; height: auto; overflow: visible; }
.chart-empty {
  border: 1px dashed #cfd9e8; border-radius: 9px; padding: 24px 18px;
  color: var(--muted); text-align: center; font-size: 12.5px;
}
.legend { display: flex; flex-wrap: wrap; gap: 10px; margin-top: 6px; font-size: 11.5px; color: #475569; }
.legend span { display: inline-flex; align-items: center; gap: 5px; }
.legend i { width: 9px; height: 9px; border-radius: 50%; display: inline-block; }
.bi-note { color: var(--muted); font-size: 11.5px; margin: 10px 0 0; }
.compare-form {
  display: flex; flex-wrap: wrap; gap: 16px; align-items: flex-end;
  background: #fff; border: 1px solid var(--line); border-radius: 12px;
  padding: 12px 16px; margin-bottom: 18px;
}
.compare-form label {
  display: flex; flex-direction: column; gap: 5px;
  font-size: 10.5px; letter-spacing: .08em; text-transform: uppercase;
  color: var(--muted); font-weight: 650;
}
.delta { font-variant-numeric: tabular-nums; font-weight: 650; }
.delta.up { color: #127a4b; }
.delta.down { color: #b91c1c; }
.delta.flat { color: var(--muted); font-weight: 500; }
.fi-chart { display: block; width: 100%; height: auto; margin-bottom: 12px; }
.zoo-chart { display: block; width: 100%; max-width: 680px; height: auto; margin: 14px 0 4px; }
.fi-matrix { display: block; width: 100%; max-width: 760px; height: auto; }
.config-diff {
  margin: 0; background: #fbfcfe; border: 1px solid var(--line); border-radius: 9px;
  padding: 10px 0; overflow-x: auto; font-size: 12px; line-height: 1.55;
  font-family: ui-monospace, "Cascadia Code", Consolas, monospace;
}
.diff-line { padding: 0 12px; white-space: pre; }
.diff-line.add { background: #e7f8ef; color: #127a4b; }
.diff-line.del { background: #fdecec; color: #b91c1c; }
.diff-line.hunk { background: #eef2f8; color: #475569; }
.diff-line.meta { color: #66758c; }
.insights { margin: 0; padding-left: 20px; font-size: 13px; }
.insights li { margin: 6px 0; }
.mini-hist, .balance-chart, .batch-chart { display: block; width: 100%; height: auto; }
.heatmap, .target-corr { display: block; width: 100%; max-width: 700px; height: auto; }
.markdown { font-size: 13.5px; line-height: 1.6; color: var(--ink); }
.markdown h1, .markdown h2, .markdown h3, .markdown h4 { margin: 18px 0 8px; line-height: 1.25; }
.markdown h1 { font-size: 21px; }
.markdown h2 { font-size: 17.5px; }
.markdown h3 { font-size: 15px; }
.markdown h4 { font-size: 14px; }
.markdown p { margin: 0 0 10px; }
.markdown ul, .markdown ol { margin: 0 0 10px; padding-left: 22px; }
.markdown li { margin: 2px 0; }
.markdown code { background: #eef2f8; padding: 1px 5px; border-radius: 4px; }
.markdown pre.code { margin: 10px 0; }
.markdown blockquote {
  border-left: 3px solid #c9d9fe; margin: 0 0 10px; padding: 2px 12px; color: var(--muted);
}
.markdown hr { border: 0; border-top: 1px solid var(--line); margin: 14px 0; }
.markdown .table-wrap { margin: 8px 0 12px; padding: 0; }
.topbar-search { margin-left: auto; }
.topbar-search input {
  border: 1px solid #cfd9e8; border-radius: 7px; padding: 5px 10px;
  font: inherit; font-size: 12.5px; width: 230px; background: #fff; color: var(--ink);
}
.topbar-search input:focus { outline: 2px solid #bfd4ff; border-color: #93b4f5; }
.feature-grid {
  display: grid; grid-template-columns: repeat(auto-fill, minmax(190px, 1fr));
  gap: 10px 14px;
}
.feature-field { display: flex; flex-direction: column; gap: 4px; }
.feature-field span {
  font-size: 10.5px; letter-spacing: .06em; text-transform: uppercase;
  color: var(--muted); font-weight: 650; overflow-wrap: anywhere;
}
.feature-field input {
  border: 1px solid #cfd9e8; border-radius: 7px; padding: 6px 9px;
  font: inherit; font-size: 12.5px; background: #fff; color: var(--ink); width: 100%;
}
.feature-field input:focus { outline: 2px solid #bfd4ff; border-color: #93b4f5; }
.prediction-badge {
  display: inline-block; padding: 8px 20px; border-radius: 999px;
  background: #e7f8ef; color: #127a4b; border: 1px solid #bdeed3;
  font-size: 20px; font-weight: 700; margin: 2px 0 14px;
}
.prob-list { display: flex; flex-direction: column; gap: 7px; max-width: 560px; }
.prob-row { display: flex; align-items: center; gap: 10px; font-size: 12.5px; }
.prob-name { width: 120px; color: #334155; font-weight: 600; overflow-wrap: anywhere; }
.prob-track { flex: 1; height: 10px; background: #eef2f8; border-radius: 999px; overflow: hidden; }
.prob-fill { display: block; height: 100%; background: linear-gradient(90deg, #60a5fa, #2563eb); border-radius: 999px; }
.prob-val { width: 58px; text-align: right; font-variant-numeric: tabular-nums; color: #475569; }
@media (max-width: 860px) { .topbar-search { display: none; } }
.bi-tip {
  position: fixed; top: 0; left: 0; z-index: 40; pointer-events: none;
  background: #0f172a; color: #e2e8f0; font-size: 11.5px; line-height: 1.35;
  padding: 6px 9px; border-radius: 7px; box-shadow: 0 8px 22px rgba(15,23,42,.3);
  max-width: 300px; white-space: pre-line;
}
.bi-tip[hidden] { display: none; }
.sel-chip { background: #fff7e6; border-color: #f3d59a; color: #92400e; }
.scorecard .table-wrap { margin: 0; padding: 0; }
.scorecard-table th { cursor: pointer; user-select: none; }
.scorecard-table th.sorted { color: var(--accent-2); }
.scorecard-table tbody tr { cursor: pointer; }
.scorecard-table tbody tr.sel { background: #e8efff; }
.scorecard-table tbody tr.dim { opacity: .45; }
.scorecard-table td.algo { font-weight: 600; }
@media (max-width: 1100px) {
  .bi-grid { grid-template-columns: 1fr; }
  .bi-card.span2 { grid-column: auto; }
}
@media (max-width: 860px) {
  .sidebar { position: static; width: auto; }
  .sidebar nav {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(138px, 1fr));
    gap: 6px; padding: 0 14px 14px; overflow: visible;
  }
  .nav-label { display: none; }
  .sidebar nav a { border-left: 0; padding: 8px 10px; background: rgba(255,255,255,.035); }
  .sidebar nav a.active { border-left: 0; box-shadow: inset 0 0 0 1px #60a5fa; }
  .brand { padding-bottom: 10px; }
  .foot { border-top: 0; padding-top: 0; }
  main { margin-left: 0; }
  .wrap { padding: 18px; }
}
"""

NAV = [
    ("Overview", None),
    ("Dashboard", ("/", "dashboard", "▦")),
    ("BI Dashboard", ("/dashboard", "bi", "▥")),
    ("Playground", ("/playground", "playground", "▶")),
    ("Batch scoring", ("/batch", "batch", "⇉")),
    ("Model Zoo", ("/zoo", "zoo", "◈")),
    ("Data explorer", ("/data", "data", "◫")),
    ("Pipeline Runs", ("/pipeline", "pipeline", "▤")),
    ("Leaderboard", ("/leaderboard", "leaderboard", "★")),
    ("Compare runs", ("/compare", "compare", "⇄")),
    ("Importances", ("/importances", "importances", "▩")),
    ("Search", ("/search", "search", "⌕")),
    ("Browse", None),
    ("Artifacts", ("/artifacts", "artifacts", "▤")),
    ("Zoo output", ("/artifacts/ml_zoo/output", "browse", "›")),
    ("Runs", ("/artifacts/runs", "browse", "›")),
    ("Configs", ("/artifacts/configs", "browse", "›")),
    ("mlpipeline", ("/artifacts/mlpipeline", "browse", "›")),
    ("ml_zoo", ("/artifacts/ml_zoo", "browse", "›")),
    ("Project root", ("/artifacts/README.md", "browse", "›")),
]


def _sidebar(active: str) -> str:
    out = []
    for label, target in NAV:
        if target is None:
            out.append(f'<div class="nav-label">{esc(label)}</div>')
            continue
        href, nav_key, glyph = target
        cls = ' class="active"' if nav_key == active else ""
        out.append(
            f'<a href="{esc(href)}"{cls}><span class="glyph">{glyph}</span>{esc(label)}</a>'
        )
    return "".join(out)


def _crumbs(crumbs) -> str:
    parts = []
    for label, href in crumbs:
        if href:
            parts.append(f'<a href="{esc(href)}">{esc(label)}</a>')
        else:
            parts.append(f"<strong>{esc(label)}</strong>")
    return '<span class="sep">/</span>'.join(parts)


def page(title: str, active: str, body, crumbs=None) -> str:
    return (
        "<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">"
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>{esc(title)} · ML Workbench</title>"
        f"<style>{CSS}</style></head><body>"
        '<aside class="sidebar">'
        '<div class="brand"><div class="logo">M</div>'
        "<div><strong>ML Workbench</strong><small>project explorer</small></div></div>"
        f"<nav>{_sidebar(active)}</nav>"
        '<div class="foot">localhost · read-only disk</div>'
        "</aside>"
        '<main><header class="topbar">'
        f'<div class="crumbs">{_crumbs(crumbs or [("Workbench", "/")])}</div>'
        '<form class="topbar-search" action="/search" method="get" role="search">'
        '<input type="search" name="q" placeholder="Search runs, models, files…" aria-label="Search">'
        "</form>"
        '<span class="chip">read-only disk</span>'
        "</header>"
        f'<div class="wrap">{esc(body)}</div></main>'
        "<script>document.addEventListener('keydown',function(e){"
        "if(e.key!=='/'||e.ctrlKey||e.metaKey||e.altKey)return;"
        "var t=document.activeElement&&document.activeElement.tagName;"
        "if(t==='INPUT'||t==='TEXTAREA'||t==='SELECT')return;"
        "var box=document.querySelector('.topbar-search input');"
        "if(box){e.preventDefault();box.focus();}});</script>"
        "</body></html>"
    )
