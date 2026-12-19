"""Static article parser. Executed by the document interpreter, without importing GGbot."""

from __future__ import annotations

import json
import re
import sys
import uuid
from pathlib import Path
from urllib.parse import quote

from docvortex.document.contracts import HtmlSourceContext
from lxml import html
from mineru.parser.mineru_parser import MinerUParser

_TABLE_ROLES = {
    "table": "table", "rowgroup": "tbody", "row": "tr", "cell": "td",
    "columnheader": "th", "rowheader": "th",
}


def _normalize_tables(root):
    for table in root.xpath('//*[@role="table" and not(self::table)]'):
        rows = table.xpath('.//*[@role="row"]')
        cells = './*[@role="cell" or @role="columnheader" or @role="rowheader"]'
        if not rows or not all(row.xpath(cells) for row in rows):
            continue
        for node in table.iter():
            role = node.get("role")
            if role in _TABLE_ROLES:
                node.tag = _TABLE_ROLES[role]
                for span in ("rowspan", "colspan"):
                    if value := node.get("aria-" + span):
                        node.set(span, value)


def _article_title(root):
    # Prefer the article's own heading over site branding. Attribute values
    # can contain ">", so reading the opening tag with a regex is lossy.
    for selector in ("//article//h1", "//main//h1", "//h1"):
        headings = root.xpath(selector)
        if len(headings) == 1:
            return " ".join(headings[0].text_content().split())
    return ""


def _isolate_article(root):
    # Only narrow the page when a single self-contained article is marked.
    # Keep head/base/styles for resolving links and visibility.
    candidates = root.xpath(
        '//*[@itemprop="articleBody" or '
        'contains(concat(" ", normalize-space(@class), " "), " blog-content ")]'
        '[.//h1 and .//p]'
    )
    if len(candidates) != 1 or candidates[0].tag in {"body", "html"}:
        return
    article = candidates[0]
    for widget in article.xpath(
        './/*[contains(concat(" ", normalize-space(@class), " "), " not-prose ")]'
        '[.//img and not(.//pre or .//table or .//figure)]'
    ):
        if all("avatar" in img.get("src", "") for img in widget.iter("img")):
            widget.drop_tree()
    # Retain the ancestor chain so inherited styles still apply.
    for parent in article.iterancestors():
        if parent.tag == "html":
            break
        for sibling in list(parent):
            if sibling is not article:
                parent.remove(sibling)
        parent.text = article.tail = None
        article = parent


def _prepare(root, prefix):
    """Bind DOM-only fields before selection. Never match by ordinal after pruning."""
    for node in root.xpath("//nav|//footer|//form|//button|//script|//template|//noscript"):
        node.drop_tree()
    _isolate_article(root)
    _normalize_tables(root)
    for panel in root.xpath('//*[@aria-hidden="true"][.//figure//img]'):
        if re.search(r"panel|slide|carousel", panel.get("class", ""), re.I):
            panel.attrib.pop("aria-hidden")
    # MinerU keeps heading and footnote anchors but may drop visual fragments.
    # Use per-run identifiers so two objects with the same URL remain distinct.
    links, images, tables, listings = {}, {}, {}, {}
    # Preserve the exact source, including highlight spans marked "comment"
    # and examples containing literal Markdown fences.
    for pre in root.xpath("//pre[not(ancestor::table)]"):
        key = f"{prefix}code{len(listings)}x"
        listings[key] = html.tostring(pre, encoding="unicode", with_tail=False)
        pre.text = key + (pre.text or "")
    for link in root.xpath('//a[starts-with(@href, "#")]'):
        key = f"https://{prefix}.invalid/link/{len(links)}"
        links[key] = "#" + quote(link.get("href")[1:], safe="-._~:/?&=%+@")
        link.set("href", key)
    for image in root.xpath("//img[not(ancestor::table)]"):
        key = f"https://{prefix}.invalid/image/{len(images)}"
        figure = next(image.iterancestors("figure"), None)
        images[key] = {
            "tag": html.tostring(image, encoding="unicode", with_tail=False),
            "figure_id": figure.get("id", "") if figure is not None else "",
        }
        image.set("src", key)
    for table in root.xpath("//table[@id]"):
        caption = table.find("caption")
        if caption is None:
            caption = html.Element("caption")
            table.insert(0, caption)
        key = f"{prefix}table{len(tables)}x"
        tables[key] = table.get("id")
        caption.text = key + " " + (caption.text or "")
    return links, images, tables, listings


def _body(block, kind):
    return next(c["content"] for c in block["content"] if c["type"] == kind + "_body")


def parse(markup: str, url: str, path: Path) -> dict:
    parser = html.HTMLParser(no_network=True, encoding="utf-8", recover=True)
    root = html.document_fromstring(markup.encode(), parser=parser)
    prefix = "gg" + uuid.uuid4().hex
    links, images, tables, listings = _prepare(root, prefix)
    path.write_bytes(html.tostring(root, encoding="utf-8", method="html"))
    # Do not grant untrusted web content a local resource directory.
    context = HtmlSourceContext(source_uri=url, transport_encoding="utf-8")
    result = MinerUParser(tier="flash", image_analysis=False).parse(path, source_context=context)
    middle = json.loads(result.to_json())
    rendered = result.structured_content()
    if middle["metadata"]["file_suffix"] != "html" or len(middle["pages"]) != 1:
        raise ValueError("Unexpected HTML document format")
    fragment = re.compile(r"https://" + prefix + r"\.invalid/link/\d+")
    label = re.compile(prefix + r"table\d+x")
    listing = re.compile(prefix + r"code\d+x")

    def restore(text):
        return fragment.sub(lambda match: links[match[0]], text)

    blocks = []
    for raw, view in zip(middle["pages"][0]["blocks"], rendered["pages"][0]["blocks"], strict=True):
        kind = raw["type"]
        if kind != view["type"]:
            raise ValueError("Inconsistent HTML block types")
        block = dict(index=raw["index"], type=kind, content=restore(view["content"]))
        if kind == "paragraph_title":
            block["level"] = raw.get("level", 2)
        if kind in {"image", "table", "code"}:
            caption = " ".join(restore(c["content"]) for c in view.get("captions", []))
            if kind == "image":
                block.update(images[view["image_source"]])
            elif kind == "table":
                # Preserve cell spans and header tags before Markdown rendering.
                block["content"] = _body(raw, kind)
                if marker := label.search(caption):
                    block["anchor"] = tables.pop(marker[0])
                    caption = label.sub("", caption).strip()
            else:
                if not (marker := listing.search(_body(raw, kind))):
                    raise ValueError("Could not locate the original code listing")
                block["content"] = listings[marker[0]]
            block["caption"] = caption
            block["notes"] = [restore(note["content"]) for note in view.get("footnotes", [])]
        blocks.append(block)
    if prefix in json.dumps(blocks) or tables:
        raise ValueError("Could not recover HTML references")
    return {
        "version": middle["metadata"]["producer"]["version"],
        "title": _article_title(root),
        "blocks": blocks,
    }


if __name__ == "__main__":
    directory = Path(sys.argv[1])
    data = json.loads((directory / "input.json").read_text(encoding="utf-8"))
    output = parse(data["markup"], data["url"], directory / "input.html")
    (directory / "blocks.json").write_text(json.dumps(output, ensure_ascii=False), encoding="utf-8")
