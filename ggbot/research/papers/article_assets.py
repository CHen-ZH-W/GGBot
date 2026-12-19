"""Locate Markdown image uses without treating code samples as resources."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit
from xml.etree import ElementTree

from markdown_it import MarkdownIt
from markdown_it.rules_inline import html_inline, image


@dataclass(frozen=True)
class ImageReference:
    start: int
    end: int
    label: str
    url: str
    title: str

    def markdown(self, url: str) -> str:
        title = self.title.replace("\\", "\\\\").replace('"', '\\"')
        suffix = f' "{title}"' if title else ""
        return f"![{self.label}]({url}{suffix})"


class _ImageTag(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.attrs: dict[str, str | None] = {}

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "img":
            self.attrs = dict(attrs)


def image_references(text: str) -> list[ImageReference]:
    # MDX containers such as <Frame> can contain ordinary Markdown pictures.
    parser = MarkdownIt("commonmark").disable("html_block")
    validate_link = parser.validateLink
    parser.validateLink = lambda url: url.startswith("data:image/svg+xml;") or validate_link(url)
    env: dict = {}
    blocks: list = []
    parser.block.parse(text, parser, env, blocks)
    lines = text.splitlines(keepends=True)
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line))
    references: list[ImageReference] = []

    def record_image(state, silent):
        start = state.pos
        if not image(state, silent):
            return False
        if not silent and state.src is segment:
            token = state.tokens[-1]
            references.append(
                ImageReference(
                    offset + start,
                    offset + state.pos,
                    token.content,
                    token.attrs["src"],
                    token.attrs.get("title", ""),
                )
            )
        return True

    def record_html(state, silent):
        start = state.pos
        if not html_inline(state, silent):
            return False
        if (
            not silent
            and state.src is segment
            and re.match(r"<img\b", segment[start : state.pos], re.I)
        ):
            tag = _ImageTag()
            tag.feed(segment[start : state.pos])
            attrs = tag.attrs
            url = attrs.get("data-src") or attrs.get("src")
            if url:
                alt = (attrs.get("alt") or "").replace("[", "\\[").replace("]", "\\]")
                references.append(
                    ImageReference(
                        offset + start, offset + state.pos, alt, url, attrs.get("title") or ""
                    )
                )
        return True

    parser.inline.ruler.at("image", record_image)
    parser.inline.ruler.at("html_inline", record_html)
    for token in blocks:
        if token.type == "inline" and token.map:
            offset, end = (offsets[i] for i in token.map)
            segment = text[offset:end]
            parser.inline.parse(segment, parser, env, [])
    return references


def replace_images(text: str, refs: list[ImageReference], destinations: dict[str, str]) -> str:
    pieces = []
    offset = 0
    for ref in refs:
        if ref.url not in destinations:
            continue
        pieces.extend((text[offset : ref.start], ref.markdown(destinations[ref.url])))
        offset = ref.end
    return "".join([*pieces, text[offset:]])


def image_format(content: bytes) -> tuple[str, str]:
    if content.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png", "image/png"
    if content.startswith(b"\xff\xd8\xff"):
        return "jpg", "image/jpeg"
    if content.startswith((b"GIF87a", b"GIF89a")):
        return "gif", "image/gif"
    if content.startswith(b"RIFF") and content[8:12] == b"WEBP":
        return "webp", "image/webp"
    if content[4:12] in (b"ftypavif", b"ftypavis"):
        return "avif", "image/avif"
    if content.lstrip(b"\xef\xbb\xbf \n\r\t").startswith(b"<"):
        try:
            if ElementTree.fromstring(content).tag in {"svg", "{http://www.w3.org/2000/svg}svg"}:
                return "svg", "image/svg+xml"
        except ElementTree.ParseError:
            pass
    raise ValueError("Response is not a supported image")


def article_directory(source: Path) -> Path | None:
    parent = source.parent
    if source.name == "article.md" and re.fullmatch(r"web-[0-9a-f]{32}", parent.name):
        manifest = parent / "manifest.json"
        if manifest.is_file() and not manifest.is_symlink():
            return parent
    return None


def html_provenance(source: Path, digest: str) -> dict | None:
    """Use the capture's block map only while both source snapshots still match."""
    directory = article_directory(source)
    if directory is None:
        return None
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    info = manifest.get("html_parse")
    if (
        manifest.get("text_source") != "source.html"
        or not isinstance(info, dict)
        or info.get("document_sha256") != digest
        or info.get("backend") not in ("mineru", "fallback")
    ):
        return None
    raw = directory / "source.html"
    if raw.is_symlink() or not raw.is_file():
        return None
    with raw.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != info.get("source_sha256"):
            return None
    ranges = info.get("blocks", [])
    if not isinstance(ranges, list):
        return None
    previous = 0
    for item in ranges:
        if (
            not isinstance(item, dict)
            or not isinstance(item.get("type"), str)
            or not all(type(item.get(k)) is int for k in ("index", "start_line", "end_line"))
            or not previous < item["start_line"] <= item["end_line"]
        ):
            return None
        previous = item["end_line"]
    return {**info, "url": manifest.get("resolved_url", "")}


def local_article_images(source: Path) -> list[Path]:
    directory = article_directory(source)
    if directory is None:
        return []
    assets = directory / "assets"
    if not assets.is_dir() or assets.is_symlink():
        return []
    return sorted(
        p
        for p in assets.iterdir()
        if re.fullmatch(r"\d+\.(?:jpg|png|gif|webp|avif|svg)", p.name)
        and not p.is_symlink()
        and p.is_file()
    )


def markdown_image_files(source: Path) -> dict[str, Path]:
    """Resolve supplied images, keeping original Markdown destinations as keys."""
    bundle = article_directory(source)
    if bundle is not None:
        assets = {p.relative_to(bundle).as_posix(): p for p in local_article_images(source)}
        mapped = dict(assets)
        manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
        for entry in manifest.get("assets", []):
            if entry.get("reference") and entry.get("path") in assets:
                mapped[entry["reference"]] = assets[entry["path"]]
        return mapped

    # A single-file upload shares a directory with other papers. Only a user
    # supplied local source directory can provide companion image files.
    if source.parent.parts[-3:] == ("research", "papers", "files"):
        return {}
    supplied = {}
    for ref in image_references(source.read_text(encoding="utf-8", errors="replace")):
        try:
            url = urlsplit(ref.url)
            path = Path(unquote(url.path))
            if url.scheme or url.netloc or path.is_absolute() or ".." in path.parts:
                continue
            if path.suffix.lower() not in {".png", ".gif", ".jpg", ".jpeg", ".svg", ".avif", ".webp"}:
                continue
            candidate = source.parent.resolve() / path
            if candidate.resolve() != candidate or not candidate.is_file():
                continue
            image_format(candidate.read_bytes())
        except (OSError, ValueError, RuntimeError):
            continue
        supplied[ref.url] = candidate
    return supplied
