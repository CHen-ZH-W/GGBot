"""Save the publication source, parser input and referenced images together."""

from __future__ import annotations

import base64
import hashlib
import html
import json
import re
import tempfile
import uuid
from collections.abc import Awaitable, Callable
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote_to_bytes, urljoin

import httpx

from .article_assets import article_directory, image_format, image_references, replace_images
from .article_html import parse_article
from .article_markdown import _html_to_markdown_document

_MAX_IMAGE = 25 * 1024 * 1024
_MAX_IMAGES_BYTES = 128 * 1024 * 1024
_MAX_IMAGES = 128
Fetch = Callable[[str, int], Awaitable[httpx.Response]]


class _PageLinks(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.base = ""
        self.markdown = ""
        self.figure_depth = 0
        self.svg_depth = 0
        self.diagram_start = None
        self.diagrams = []

    def handle_starttag(self, tag, attrs):
        values = dict(attrs)
        if tag == "figure":
            self.figure_depth += 1
        if tag == "svg":
            if not self.svg_depth and self.figure_depth and values.get("aria-hidden") != "true":
                self.diagram_start = (self.getpos(), values.get("aria-label") or "")
            self.svg_depth += 1
        if tag == "base" and not self.base:
            self.base = values.get("href") or ""
        if tag == "link" and "alternate" in (values.get("rel") or "").lower().split():
            if (values.get("type") or "").split(";")[0].lower().strip() == "text/markdown":
                self.markdown = self.markdown or values.get("href") or ""

    def handle_endtag(self, tag):
        if tag == "figure":
            self.figure_depth = max(0, self.figure_depth - 1)
        if tag == "svg" and self.svg_depth:
            self.svg_depth -= 1
            if not self.svg_depth and self.diagram_start is not None:
                start, label = self.diagram_start
                self.diagrams.append((start, self.getpos(), label))
                self.diagram_start = None

    def with_figure_images(self, markup: str) -> str:
        if not self.diagrams:
            return markup
        offsets = [0, *(m.end() for m in re.finditer("\n", markup))]
        parts = []
        previous = 0
        for (row, col), (end_row, end_col), label in self.diagrams:
            start = offsets[row - 1] + col
            end = markup.index(">", offsets[end_row - 1] + end_col) + 1
            svg = markup[start:end]
            if not re.search(r"\sxmlns\s*=", svg[: svg.find(">")]):
                svg = re.sub(
                    r"<svg\b", '<svg xmlns="http://www.w3.org/2000/svg"', svg, count=1, flags=re.I
                )
            encoded = base64.b64encode(svg.encode()).decode("ascii")
            parts.extend(
                (
                    markup[previous:start],
                    f'<img alt="{html.escape(label)}" src="data:image/svg+xml;base64,{encoded}">',
                )
            )
            previous = end
        return "".join([*parts, markup[previous:]])


async def _save_images(
    markdown: str, base: str, directory: Path, fetch: Fetch
) -> tuple[str, list[dict]]:
    refs = image_references(markdown)
    destinations: dict[str, str] = {}
    records: dict[str, dict] = {}
    remaining = _MAX_IMAGES_BYTES
    for ref in refs:
        url = urljoin(base, ref.url)
        if url not in records:
            embedded = url.startswith("data:image/")
            record = {"url": "(embedded image)" if embedded else url}
            records[url] = record
            try:
                if len(records) > _MAX_IMAGES or remaining <= 0:
                    raise ValueError("Article image download budget exhausted")
                limit = min(_MAX_IMAGE, remaining)
                if embedded:
                    header, _, payload = url.partition(",")
                    if len(payload) > limit * 4:
                        raise ValueError("Embedded image exceeds byte limit")
                    content = unquote_to_bytes(payload)
                    if header.lower().endswith(";base64"):
                        content = base64.b64decode(content, validate=True)
                    if len(content) > limit:
                        raise ValueError("Embedded image exceeds byte limit")
                else:
                    response = await fetch(url, limit)
                    content = response.content
                    record["resolved_url"] = str(response.request.url)
                remaining -= len(content)
                extension, mime = image_format(content)
                relative = f"assets/{len(records):03d}.{extension}"
                (directory / "assets").mkdir(exist_ok=True)
                (directory / relative).write_bytes(content)
                record.update(path=relative, media_type=mime, bytes=len(content))
            except (ValueError, httpx.HTTPError) as exc:
                record["error"] = str(exc) or type(exc).__name__
        entry = records[url]
        if "path" in entry:
            destinations[ref.url] = entry["path"]
        elif not url.startswith("data:"):
            destinations[ref.url] = url
    return replace_images(markdown, refs, destinations), list(records.values())


async def save_article(
    response: httpx.Response,
    *,
    url: str,
    destination: Path,
    is_html: bool,
    fetch: Fetch,
    research=None,
) -> Path:
    resolved = str(response.request.url)
    final = destination / f"web-{uuid.uuid4().hex}"
    with tempfile.TemporaryDirectory(prefix=".download-", dir=destination) as scratch:
        # Publish the complete directory in one rename. Cancellation also cleans up staging.
        work = Path(scratch) / "article"
        work.mkdir()
        raw_name = "source.html" if is_html else "source.md"
        (work / raw_name).write_bytes(response.content)
        source = raw_name
        base = resolved
        warnings = []
        html_parse = None
        markdown = response.text
        if is_html:
            links = _PageLinks()
            links.feed(response.text)
            base = urljoin(resolved, links.base)
            alternate = links.markdown
            if not alternate:
                link = response.links.get("alternate", {})
                if link.get("type") == "text/markdown":
                    alternate = link.get("url", "")
            if alternate:
                try:
                    candidate = await fetch(urljoin(base, alternate), _MAX_IMAGE)
                    mime = candidate.headers.get("content-type", "").split(";")[0].strip().lower()
                    if (
                        mime not in {"text/markdown", "text/x-markdown", "text/plain"}
                        or not candidate.text.strip()
                        or candidate.text.lstrip().lower().startswith(("<!doctype html", "<html"))
                    ):
                        raise ValueError("Alternate did not return Markdown")
                except (ValueError, httpx.HTTPError) as exc:
                    warnings.append(
                        f"Markdown alternate unavailable: {str(exc) or type(exc).__name__}"
                    )
                else:
                    source = "source.md"
                    (work / source).write_bytes(candidate.content)
                    markdown = candidate.text
                    base = str(candidate.request.url)
            if source == raw_name:
                markup = links.with_figure_images(response.text)
                try:
                    markdown, html_parse = await parse_article(
                        markup, resolved, base, Path(scratch), research,
                    )
                except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
                    # The worker log may include untrusted data and local paths.
                    reason = type(exc).__name__
                    warnings.append(f"MinerU HTML unavailable ({reason}). Used the HTML fallback.")
                    html_parse = {"backend": "fallback", "reason": reason}
                    markdown = _html_to_markdown_document(
                        markup, source_url=resolved, base_url=base,
                    )
                parts = markdown.rstrip().split("\n\n", 2)
                if len(parts) < 3 or re.fullmatch(
                    r"(?:loading|加载中|正在加载|please enable javascript(?: to continue)?)[.。… ]*",
                    parts[-1].strip(), re.I,
                ):
                    raise ValueError("The downloaded HTML contains no extractable article body")
        if not markdown.strip():
            raise ValueError("The downloaded document is empty")
        markdown = markdown.replace("\r\n", "\n").replace("\r", "\n")
        document, assets = await _save_images(markdown, base, work, fetch)
        (work / "article.md").write_bytes(document.encode("utf-8"))
        manifest = {
            "url": url,
            "resolved_url": resolved,
            "source": raw_name,
            "text_source": source,
            "text_source_url": base if source == "source.md" else resolved,
            "document": "article.md",
            "assets": assets,
            "assets_complete": all("path" in item for item in assets),
            "warnings": warnings,
        }
        if html_parse is not None:
            manifest["html_parse"] = dict(
                html_parse,
                source_sha256=hashlib.sha256(response.content).hexdigest(),
                document_sha256=hashlib.sha256(document.encode("utf-8")).hexdigest(),
            )
        (work / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        work.rename(final)
    return final / "article.md"


def download_result(path: Path, workspace: Path, url: str) -> dict:
    relative = path.resolve().relative_to(workspace.resolve())
    result = {"source_url": url, "document_path": str(relative), "image_paths": []}
    if article_directory(path):
        manifest = json.loads((path.parent / "manifest.json").read_text(encoding="utf-8"))
        result.update(
            source_url=manifest["url"] or url,
            manifest_path=str(relative.parent / "manifest.json"),
            image_paths=[
                str(relative.parent / a["path"]) for a in manifest["assets"] if "path" in a
            ],
            assets_complete=manifest["assets_complete"],
            missing_images=[a for a in manifest["assets"] if "error" in a],
            warnings=manifest["warnings"],
        )
        if "html_parse" in manifest:
            result["html_parser"] = manifest["html_parse"]["backend"]
    return result
