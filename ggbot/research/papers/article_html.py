"""Project MinerU HTML blocks onto GGbot's line-addressable article snapshot."""

from __future__ import annotations

import asyncio
import json
import os
import re
from html import escape
from pathlib import Path
from urllib.parse import unquote, urlsplit

from ..rag.processing_runtime import processing_python
from ..rag.structured import _run
from .article_markdown import _html_id, _html_to_markdown
from .evidence import TableMarkup

_WORKER = Path(__file__).resolve().parents[1] / "rag" / "structured_mineru" / "parse_html.py"


async def parse_article(markup, url, base, directory, research):
    """Only the isolated document worker needs MinerU and its DOM dependencies."""
    data = json.dumps({"markup": markup, "url": url}, ensure_ascii=False)
    (directory / "input.json").write_text(data, encoding="utf-8")
    async with asyncio.timeout(60):
        await _run(
            [processing_python(research), "-B", str(_WORKER), str(directory.resolve())],
            dict(os.environ, PYTHONDONTWRITEBYTECODE="1"),
            directory / "html.log",
        )
    result = json.loads((directory / "blocks.json").read_text(encoding="utf-8"))
    return project_article(result, url, base)


def _table(block):
    # Never use the Markdown table exported by MinerU. It can flatten merged
    # cells, add headers and lose the association with the original fragment.
    safe = TableMarkup()
    safe.feed(block["content"])
    safe.close()
    body = "".join(safe.output)
    if not body.startswith("<table>") or not body.endswith("</table>") or "<tr>" not in body:
        raise ValueError("Invalid MinerU table")
    start = f'<table{_html_id(block.get("anchor", ""))}>'
    if caption := block.get("caption"):
        start += f"<caption>{escape(caption)}</caption>"
    body = re.sub(r"[\r\n]+", " ", body[len("<table>"):])
    return start + body.replace("<tr>", "\n<tr>")


def _render(block, base):
    kind, content = block["type"], block["content"]
    caption = block.get("caption", "")
    if kind == "paragraph_title":
        return "#" * min(6, max(1, block["level"])) + " " + content
    if kind == "code":
        listing = _html_to_markdown(content, source_url=base)
        if not listing:
            raise ValueError("Empty code listing")
        return "\n\n".join(filter(None, [listing, caption]))
    if kind == "table":
        return _table(block)
    if kind == "image":
        # Reuse the downloader's lazy-image, alt text and fragment handling.
        image = _html_to_markdown(block["tag"], source_url=base)
        if not image:
            return caption
        parts = [f'<figure{_html_id(block["figure_id"])}>', image]
        if caption:
            parts.append(f"<figcaption>{caption}</figcaption>")
        return "\n\n".join([*parts, "</figure>"])
    if kind == "equation":
        return "$$\n" + content + "\n$$"
    if kind == "text" and content.startswith(r"\$\$") and content.endswith(r"\$\$"):
        return content.replace(r"\$", "$")
    return content


def project_article(result, url, base):
    """Record line ranges before resource localization, which only replaces URLs."""
    blocks = result["blocks"]
    heading = next((b for b in blocks if b["type"] == "doc_title"), None)
    title = result.get("title") or (heading and heading["content"])
    if not title:
        slug = Path(unquote(urlsplit(url).path)).stem.replace("-", " ").strip()
        title = slug or "Imported Web Article"
    parts = ["# " + " ".join(title.split()), f"Source: [{url}]({url})"]
    locations = []
    if heading:
        locations.append(dict(index=heading["index"], type="doc_title", start_line=1, end_line=1))
    line = 5
    for block in blocks:
        if block is heading:
            continue
        value = _render(block, base)
        text = "\n\n".join([value, *block.get("notes", [])]).strip()
        if not text:
            continue
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        end = line + text.count("\n")
        locations.append(dict(index=block["index"], type=block["type"], start_line=line, end_line=end))
        parts.append(text)
        line = end + 2
    if len(parts) == 2:
        raise ValueError("No article body in MinerU result")
    return "\n\n".join(parts) + "\n", {
        "backend": "mineru", "tier": "flash", "version": result["version"], "blocks": locations,
    }
