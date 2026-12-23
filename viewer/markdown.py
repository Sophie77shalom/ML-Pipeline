"""Minimal, escape-first Markdown renderer for artifact previews.

Everything is HTML-escaped before any markup is generated, and links are
restricted to http(s), mailto and relative targets, so untrusted files in
the project tree cannot inject markup or script.
"""

from __future__ import annotations

import html as _html
import re

from .html import Markup, raw

_HEADING = re.compile(r"^(#{1,6})\s+(.*)$")
_UL = re.compile(r"^\s*[-*+]\s+(.*)$")
_OL = re.compile(r"^\s*\d+[.)]\s+(.*)$")
_HR = re.compile(r"^\s*(\*\*\*|---|___)\s*$")
_FENCE = re.compile(r"^\s*```")
_TABLE_SEP = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)+\|?\s*$")
_LINK = re.compile(r"\[([^\]]+)\]\(([^)\s]+)\)")
_CODE_SPAN = re.compile(r"`([^`]+)`")
_BOLD = re.compile(r"\*\*([^*]+)\*\*")


def _safe_href(href: str) -> bool:
    value = _html.unescape(href).strip().lower()
    if value.startswith(("http://", "https://", "mailto:", "/", "#", "./", "../")):
        return True
    return ":" not in value and "\\" not in value


def _link(match: re.Match) -> str:
    label, href = match.group(1), match.group(2)
    if not _safe_href(href):
        return label
    return f'<a href="{href}" rel="noreferrer noopener">{label}</a>'


def _inline(text: str) -> str:
    text = _html.escape(text)
    text = _CODE_SPAN.sub(lambda m: f"<code>{m.group(1)}</code>", text)
    text = _BOLD.sub(r"<strong>\1</strong>", text)
    return _LINK.sub(_link, text)


def _split_row(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def _starts_block(lines: list[str], index: int) -> bool:
    stripped = lines[index].strip()
    if not stripped:
        return True
    if _FENCE.match(stripped) or _HEADING.match(stripped) or _HR.match(stripped):
        return True
    if _UL.match(lines[index]) or _OL.match(lines[index]):
        return True
    if stripped.startswith(">"):
        return True
    return "|" in stripped and index + 1 < len(lines) and bool(_TABLE_SEP.match(lines[index + 1]))


def render_markdown(text: str) -> Markup:
    lines = (text or "").replace("\r\n", "\n").replace("\r", "\n").split("\n")
    out: list[str] = []
    i = 0
    total = len(lines)
    while i < total:
        stripped = lines[i].strip()
        if not stripped:
            i += 1
            continue
        if _FENCE.match(stripped):
            i += 1
            code: list[str] = []
            while i < total and not _FENCE.match(lines[i].strip()):
                code.append(lines[i])
                i += 1
            i += 1
            out.append(f'<pre class="code plain"><code>{_html.escape(chr(10).join(code))}</code></pre>')
            continue
        heading = _HEADING.match(stripped)
        if heading:
            level = len(heading.group(1))
            out.append(f"<h{level}>{_inline(heading.group(2).strip())}</h{level}>")
            i += 1
            continue
        if _HR.match(stripped):
            out.append("<hr>")
            i += 1
            continue
        if stripped.startswith(">"):
            block: list[str] = []
            while i < total and lines[i].strip().startswith(">"):
                block.append(_inline(lines[i].strip().lstrip(">").strip()))
                i += 1
            out.append("<blockquote>" + " ".join(part for part in block if part) + "</blockquote>")
            continue
        if _UL.match(lines[i]):
            items = []
            while i < total and _UL.match(lines[i]):
                items.append(_inline(_UL.match(lines[i]).group(1).strip()))
                i += 1
            out.append("<ul>" + "".join(f"<li>{item}</li>" for item in items) + "</ul>")
            continue
        if _OL.match(lines[i]):
            items = []
            while i < total and _OL.match(lines[i]):
                items.append(_inline(_OL.match(lines[i]).group(1).strip()))
                i += 1
            out.append("<ol>" + "".join(f"<li>{item}</li>" for item in items) + "</ol>")
            continue
        if "|" in stripped and i + 1 < total and _TABLE_SEP.match(lines[i + 1]):
            headers = _split_row(lines[i])
            i += 2
            body_rows = []
            while i < total and lines[i].strip() and "|" in lines[i]:
                body_rows.append(_split_row(lines[i]))
                i += 1
            head = "".join(f"<th>{_inline(cell)}</th>" for cell in headers)
            body = "".join(
                "<tr>" + "".join(f"<td>{_inline(cell)}</td>" for cell in row) + "</tr>"
                for row in body_rows
            )
            out.append(
                '<div class="table-wrap"><table class="md-table"><thead><tr>'
                f"{head}</tr></thead><tbody>{body}</tbody></table></div>"
            )
            continue
        paragraph: list[str] = []
        while i < total and not _starts_block(lines, i):
            paragraph.append(lines[i].strip())
            i += 1
        out.append("<p>" + _inline(" ".join(paragraph)) + "</p>")
    return raw("".join(out))
