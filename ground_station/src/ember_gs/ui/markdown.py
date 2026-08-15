"""Tiny dependency-free Markdown -> HTML converter for the assistant panel.

Supports the subset the assistant actually emits: fenced code blocks, inline
code, bold, italic, headers (#..####), unordered and ordered lists. Everything
else passes through HTML-escaped. Output renders in a QTextBrowser/QLabel
rich-text context (Qt's HTML subset).
"""

from __future__ import annotations

import html
import re

_INLINE_CODE = re.compile(r"`([^`]+)`")
_BOLD = re.compile(r"\*\*(.+?)\*\*")
_ITALIC = re.compile(r"(?<!\*)\*([^*\n]+)\*(?!\*)")
_ULIST = re.compile(r"^\s*[-*]\s+(.*)$")
_OLIST = re.compile(r"^\s*(\d+)[.)]\s+(.*)$")
_HEADER = re.compile(r"^(#{1,4})\s+(.*)$")

_CODE_STYLE = ("font-family: 'JetBrains Mono','SF Mono',Menlo,monospace; "
               "font-size: 12px;")


def _inline(text: str) -> str:
    """Escape then apply inline markup (code first so its content is inert)."""
    out = html.escape(text, quote=False)
    out = _INLINE_CODE.sub(
        lambda m: f'<code style="{_CODE_STYLE}">{m.group(1)}</code>', out)
    out = _BOLD.sub(r"<b>\1</b>", out)
    out = _ITALIC.sub(r"<i>\1</i>", out)
    return out


def md_to_html(text: str) -> str:
    """Convert a Markdown fragment to Qt-renderable HTML."""
    lines = text.split("\n")
    parts: list[str] = []
    i = 0
    list_tag: str | None = None  # "ul" | "ol" currently open

    def close_list() -> None:
        nonlocal list_tag
        if list_tag:
            parts.append(f"</{list_tag}>")
            list_tag = None

    while i < len(lines):
        line = lines[i]

        if line.strip().startswith("```"):  # fenced code block
            close_list()
            i += 1
            code: list[str] = []
            while i < len(lines) and not lines[i].strip().startswith("```"):
                code.append(lines[i])
                i += 1
            i += 1  # skip closing fence (or run off the end mid-stream)
            body = html.escape("\n".join(code), quote=False)
            parts.append(
                f'<pre style="{_CODE_STYLE} background:#0B0E14; '
                f'padding:6px; margin:4px 0;">{body}</pre>')
            continue

        header = _HEADER.match(line)
        if header:
            close_list()
            level = min(len(header.group(1)) + 2, 5)  # h3..h5: keep sizes sane
            parts.append(f"<h{level}>{_inline(header.group(2))}</h{level}>")
            i += 1
            continue

        ulist = _ULIST.match(line)
        olist = _OLIST.match(line) if not ulist else None
        if ulist or olist:
            tag = "ul" if ulist else "ol"
            if list_tag != tag:
                close_list()
                parts.append(f'<{tag} style="margin:2px 0 2px 16px;">')
                list_tag = tag
            item = ulist.group(1) if ulist else olist.group(2)
            parts.append(f"<li>{_inline(item)}</li>")
            i += 1
            continue

        close_list()
        if line.strip():
            parts.append(f'<p style="margin:2px 0;">{_inline(line)}</p>')
        i += 1

    close_list()
    return "".join(parts)
