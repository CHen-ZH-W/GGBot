"""Parse Markdown into source-addressable passages, visual objects and explicit references."""

from __future__ import annotations

import base64
import hashlib
import json
import re
import shutil
from bisect import bisect_right
from collections import Counter, defaultdict
from html import escape
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, unquote_to_bytes

from markdown_it import MarkdownIt
from markdown_it.rules_block.table import escapedSplit
from markdown_it.rules_inline import autolink, html_inline, image, link
from markdown_it.rules_inline.backticks import backtick

from ggbot.research.papers import article_assets

# Offsets count Unicode code points in the UTF-8 decoded source. Lines are one-based
# and inclusive. A block ends before its last line terminator; internal CRLFs survive.
_NEWLINE = re.compile(r"\r\n|\r|\n")
_NUMBER = r"[A-Za-z]?\d+(?:[.-]\d+)*[a-z]?(?![A-Za-z0-9])"
_LABEL = re.compile(
    r"(?:(?<![A-Za-z0-9])(?P<en>fig(?:ure)?s?|tab(?:le)?s?)\.?[ \t]*|(?P<zh>[图表])[ \t]*)(?P<num>"
    + _NUMBER
    + r")",
    re.I,
)
_NEXT_NUMBER = re.compile(r"\s*(?:,\s*(?:and\b)?|and\b|、|和|与|及)\s*(" + _NUMBER + r")", re.I)
_ID = r"[\w:.-]+"
_ATTR = re.compile(r"\{#(" + _ID + r")(?:\s+[^{}]*)?\}")
_ANCHOR_TAG = re.compile(r"""<a\s+(?:id|name)\s*=\s*["']([^"']+)["']\s*>\s*</a>""", re.I)
_PANDOC_CAPTION = re.compile(r"^Table[：:]\s*(\S[\s\S]*)$", re.I)
_FIGCAPTION = re.compile(r"<figcaption\b[^>]*>(.*?)</figcaption\s*>", re.I | re.S)
_XREF = re.compile(
    r"(?<![\w@])@((?:fig|tbl|tab)[:-][\w.-]*[\w-])|\\(?:auto)?ref\{([^{}\s]+)\}", re.I
)
_MATH_INLINE = re.compile(r"(?<![\\$])\$(?![\s$])[^$\r\n]+?(?<![\s\\])\$(?!\d)|\\\([^\r\n]*?\\\)")
_CONTAINER = re.compile(r"^[ \t]*(?:>[ \t]*)*(?:(?:[-*+] |\d+[.)] )[ \t]*)?", re.M)
_VISUAL = {"table", "image"}
_CAPTION_NOUN = re.compile(
    r"(?:各组|各项|各类|不同|主要|系统架构|模型架构|实验结果|消融实验|评测结果|"
    r"性能对比|参数设置|数据集|模型结构|研究流程|总体架构|示意图|系统流程|方法对比)|"
    r"(?:architecture|overview|summary|comparison|results?|performance|ablation|"
    r"hyperparameters?|distribution|datasets?|benchmarks?|evaluation|breakdown|"
    r"statistics|experimental setup|system design|training parameters)\b",
    re.I | re.ASCII,
)
_PREDICATE = re.compile(
    r"显示|展示|说明了|表明|指出|列出|给出|提供了|可见|看出|体现|报告了|对比了|呈现|"
    r"\b(?:show|list|demonstrate|summari[sz]e|present|indicate|describe|provide|illustrate|"
    r"compare|report|suggest|contain|reveal)s?\b|\b(?:is|are|was|were|has|have|can)\b",
    re.I,
)


def _label(match):
    word = (match["en"] or match["zh"]).lower()
    kind = "table" if word.startswith("tab") or word == "表" else "figure"
    return kind + ":" + match["num"].lower()


def _caption_label(value):
    clean = value.strip().lstrip("*_").strip()
    match = _LABEL.match(clean)
    if not match:
        return None
    tail = clean[match.end() :].lstrip("*_")
    if re.match(r"\s*(?:$|[.:：。)）—–-])", tail):
        return _label(match)
    # Number plus whitespace is also a common caption style. Claim an adjacent
    # object only for a recognisable noun phrase, never a prose assertion.
    if tail[:1].isspace():
        noun = tail.strip()
        if _CAPTION_NOUN.match(noun) and not _PREDICATE.search(noun):
            return _label(match)
    return None


def _markup_free(value):
    return _ATTR.sub("", _ANCHOR_TAG.sub("", value)).lstrip("\ufeff").strip()


def _mask(text, ranges):
    pieces = []
    last = 0
    for start, end in sorted(ranges):
        if end <= last:
            continue
        pieces.extend((text[last:start], " " * (end - max(start, last))))
        last = end
    return "".join([*pieces, text[last:]])


def _embedded_image(url):
    header, separator, payload = url.partition(",")
    if not separator or not header.lower().startswith("data:image/"):
        return None
    try:
        content = unquote_to_bytes(payload)
        if header.lower().endswith(";base64"):
            content = base64.b64decode(content, validate=True)
        extension, _ = article_assets.image_format(content)
        return extension, content
    except ValueError:
        return None


class _Source:
    def __init__(self, text):
        self.text = text
        self.starts = [0, *(m.end() for m in _NEWLINE.finditer(text))]

    def line_range(self, lines):
        first, after = lines
        end = self.starts[after] if after < len(self.starts) else len(self.text)
        while end > self.starts[first] and self.text[end - 1] in "\r\n":
            end -= 1
        return self.starts[first], end

    def location(self, start, end):
        return dict(
            start_offset=start,
            end_offset=end,
            start_line=bisect_right(self.starts, start),
            end_line=bisect_right(self.starts, max(start, end - 1)),
        )

    def front_matter(self):
        first_end = self.starts[1] if len(self.starts) > 1 else len(self.text)
        if self.text[:first_end].lstrip("\ufeff").rstrip() != "---":
            return None
        lines = _NEWLINE.split(self.text)
        for end in range(1, len(lines)):
            if lines[end].rstrip() not in {"---", "..."}:
                continue
            # A thematic break followed by an ordinary Setext heading is also
            # valid Markdown. Recognize only mapping-like or empty front matter.
            values = lines[1:end]
            if not any(
                line.strip() and not line.lstrip().startswith("#") for line in values
            ) or any(re.match(r"\S.*?\s*:(?:\s|$)", line) for line in values):
                return self.line_range((0, end + 1))
            break
        return None


def _math_rule(state, start, end, silent):
    def line_at(n):
        return state.src[state.bMarks[n] + state.tShift[n] : state.eMarks[n]].strip()

    first = line_at(start)
    opener = "$$" if first.startswith("$$") else r"\[" if first.startswith(r"\[") else ""
    if not opener or state.sCount[start] - state.blkIndent >= 4:
        return False
    closer = "$$" if opener == "$$" else r"\]"
    stop = start
    if not first[len(opener) :].endswith(closer):
        for stop in range(start + 1, end):
            if line_at(stop).endswith(closer):
                break
        else:
            return False
    if not silent:
        token = state.push("display_math", "math", 0)
        token.map = [start, stop + 1]
        state.line = stop + 1
    return True


def _visual_container_rule(state, start, end, silent):
    """Bound standalone figures and tables by their closing tag, independently of blank lines."""
    first = state.src[state.bMarks[start] + state.tShift[start] : state.eMarks[start]]
    match = re.match(r"<(figure|table)(?:\s|>)", first, re.I)
    if state.sCount[start] - state.blkIndent >= 4 or not match:
        return False
    tag = match[1].lower()
    for stop in range(start, end):
        line = state.src[state.bMarks[stop] + state.tShift[stop] : state.eMarks[stop]]
        if stop > start and re.match(rf"<{tag}(?:\s|>)", line, re.I):
            return False
        if re.search(rf"</{tag}\s*>\s*$", line, re.I):
            if not silent:
                token = state.push("figure_container" if tag == "figure" else "html_block", tag, 0)
                token.map = [start, stop + 1]
                state.line = stop + 1
            return True
    return False


class _Tag(HTMLParser):
    def __init__(self):
        super().__init__()
        self.tag = None
        self.attrs = {}

    def handle_starttag(self, tag, attrs):
        if self.tag is None:
            self.tag = tag
            self.attrs = dict(attrs)


def _inline_events(raw, parser, env):
    """Record source syntax, including reference-style links resolved by the block parser."""
    events = []

    def wrapped(name, rule):
        def apply(state, silent):
            start, previous = state.pos, len(state.tokens)
            if not rule(state, silent):
                return False
            if silent or state.src is not raw:
                return True
            token = next(
                (t for t in state.tokens[previous:] if t.type in {"image", "link_open"}), None
            )
            data = {}
            if name == "image" and token:
                data = dict(
                    url=token.attrGet("src"), alt=token.content, title=token.attrGet("title") or ""
                )
            elif name == "link" and token:
                data = dict(href=token.attrGet("href") or "")
            elif name == "html_inline" and re.match(r"<img\b", raw[start : state.pos], re.I):
                tag = _Tag()
                tag.feed(raw[start : state.pos])
                data = dict(
                    url=tag.attrs.get("data-src") or tag.attrs.get("src"),
                    alt=tag.attrs.get("alt") or "",
                    title=tag.attrs.get("title") or "",
                    anchor=tag.attrs.get("id"),
                )
            events.append((start, state.pos, name, data))
            return True

        return apply

    for name, rule in (
        ("image", image),
        ("link", link),
        ("html_inline", html_inline),
        ("backticks", backtick),
        ("autolink", autolink),
    ):
        parser.inline.ruler.at(name, wrapped(name, rule))
    parser.inline.parse(raw, parser, env, [])
    return sorted(events)


def _plain_inline(token):
    return "".join(
        child.content if child.type not in {"softbreak", "hardbreak"} else " "
        for child in (token.children or [])
        if child.type in {"text", "code_inline", "image", "softbreak", "hardbreak"}
    )


class _HTMLTable(HTMLParser):
    """Read table cells and locate the original rows without evaluating markup."""

    def __init__(self, raw):
        super().__init__(convert_charrefs=True)
        self.raw = raw
        self.line_starts = [0, *(m.end() for m in re.finditer("\n", raw))]
        self.rows, self.ranges, self.headers = [], [], []
        self.row = self.cell = self.caption = None
        self.caption_text, self.anchor = "", ""
        self.caption_range = None
        self.skip = 0
        self.feed(raw)

    def char_offset(self):
        line, col = self.getpos()
        return self.line_starts[line - 1] + col

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag in {"script", "style"}:
            self.skip += 1
        if self.skip:
            return
        if tag == "table" and not self.anchor:
            self.anchor = attrs.get("id", "")
        if tag == "tr":
            self.row, self.head, self.row_start = [], True, self.char_offset()
        if tag in {"td", "th"} and self.row is not None:
            self.cell, self.head = [], self.head and tag == "th"
        if tag == "caption":
            self.caption, self.caption_start = [], self.char_offset()
        if tag == "br":
            self.handle_data(" ")

    def handle_data(self, data):
        if not self.skip:
            field = self.cell if self.cell is not None else self.caption
            if field is not None:
                field.append(data)

    def handle_endtag(self, tag):
        if tag in {"script", "style"}:
            self.skip = max(self.skip - 1, 0)
        elif not self.skip:
            if tag in {"td", "th"} and self.row is not None and self.cell is not None:
                self.row.append("".join(self.cell).strip())
                self.cell = None
            if tag == "tr" and self.row is not None:
                self.rows.append(self.row)
                self.headers.append(self.head)
                self.ranges.append((self.row_start, self.raw.index(">", self.char_offset()) + 1))
                self.row = None
            if tag == "caption" and self.caption is not None:
                self.caption_text = "".join(self.caption).strip()
                self.caption_range = (
                    self.caption_start,
                    self.raw.index(">", self.char_offset()) + 1,
                )
                self.caption = None


def _write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False) + "\n", encoding="utf-8")


def _bind_html_source(document, original):
    """Retain MinerU block identity without inventing a physical page for HTML."""
    info = article_assets.html_provenance(original, document["source"]["sha256"])
    if not info:
        return
    document["source"]["origin"] = dict(
        format="html", url=info["url"], sha256=info["source_sha256"],
    )
    document["run"]["html_parser"] = {
        k: info[k] for k in ("backend", "version", "tier", "reason") if k in info
    }
    # A list, figure group or multi-paragraph block can project to several
    # Markdown blocks. The generated Source link has no corresponding DOM block.
    ranges = info.get("blocks", [])
    starts = [r["start_line"] for r in ranges]
    for block in document["blocks"]:
        pos = bisect_right(starts, block["start_line"]) - 1
        if pos >= 0 and block["end_line"] <= ranges[pos]["end_line"]:
            item = ranges[pos]
            block["html_block"] = {"index": item["index"], "type": item["type"]}


def parse_markdown(source: Path, folder: Path, *, original: Path | None = None, captions=()):
    """Write document.json, tables/index.json and confined image/table assets to folder."""
    raw_bytes = source.read_bytes()
    text = raw_bytes.decode("utf-8", errors="replace")
    if not text.removeprefix("\ufeff").strip():
        raise ValueError("Cannot index an empty Markdown document")
    src = _Source(text)
    digest = hashlib.sha256(raw_bytes).hexdigest()
    original = original or source
    files = article_assets.markdown_image_files(original)
    descriptions = {
        str(Path(c["path"]).resolve()): c["caption"]
        for c in captions
        if isinstance(c, dict)
        and c.get("path")
        and c.get("caption")
        and not c["caption"].startswith(("[image caption failed:", "[missing image:"))
    }
    parser = MarkdownIt("commonmark").enable("table")
    parser.block.ruler.before(
        "html_block", "visual_container", _visual_container_rule, {"alt": ["paragraph"]}
    )
    parser.block.ruler.before("paragraph", "display_math", _math_rule, {"alt": ["paragraph"]})
    env = {}
    input_text = text.removeprefix("\ufeff")
    front = src.front_matter()
    if front:
        # Preserve line numbers while preventing YAML keys, comments and the
        # closing delimiter from creating passages or changing section scope.
        input_text = (
            _NEWLINE.sub("\n", re.sub(r"[^\r\n]+", "", text[: front[1]])) + text[front[1] :]
        )
    tokens = parser.parse(input_text, env)
    # The independent inline pass uses the original raw source for offsets, with the
    # same reference-definition environment as the normalized block pass.
    inline = MarkdownIt("commonmark")
    allowed_url = inline.validateLink
    inline.validateLink = lambda url: url.lower().startswith("data:image/") or allowed_url(url)
    blocks, tables, pending = [], [], []
    sections, copied = [], {}
    anchors = defaultdict(list)
    serial = 0

    def make(kind, start, end):
        nonlocal serial
        serial += 1
        item = dict(
            id=f"md-{digest[:10]}-b{serial:05d}",
            type=kind,
            plain_text=text[start:end],
            **src.location(start, end),
            section_path=[name for _, name in sections],
            source_pages=[],
        )
        blocks.append(item)
        return item

    def register(obj, names):
        for name in names:
            if name and obj["id"] not in anchors[name]:
                anchors[name].append(obj["id"])

    def set_caption(obj, caption, location):
        if caption:
            obj["caption_text"] = caption
            obj["source_fields"]["caption"] = [location]
            match = _LABEL.match(caption.strip().lstrip("*_").strip())
            if match:
                label = _label(match)
                old = obj.get("paper_label")
                if old and old != label:
                    anchors[old].remove(obj["id"])
                obj["paper_label"] = label
                register(obj, [label])

    def table(start, end, grid, ranges, nheaders, html, caption="", cap_range=None, anchor=""):
        obj = make("table", start, end)
        obj["headers_count"] = nheaders
        obj["source_fields"] = dict(
            headers=[src.location(*r) for r in ranges[:nheaders]],
            rows=[src.location(*r) for r in ranges[nheaders:]],
        )
        obj["table_html"] = f"tables/{obj['id']}.html"
        path = folder / obj["table_html"]
        path.parent.mkdir(exist_ok=True)
        path.write_text(html, encoding="utf-8")
        tables.append(dict(block_id=obj["id"], grid=grid))
        set_caption(obj, caption, src.location(*cap_range) if cap_range else None)
        register(obj, [anchor])
        return obj

    def image_object(start, end, data):
        obj = make("image", start, end)
        obj.update(original_url=data["url"], alt=data["alt"], title=data["title"], source_fields={})
        caption = data["alt"] or data["title"]
        location = src.location(start, end)
        if data["alt"] and text[start:end].startswith("![" + caption + "]"):
            location = src.location(start + 2, start + 2 + len(caption))
        set_caption(obj, caption, location)
        register(obj, [data.get("anchor")])
        path = files.get(data["url"])
        if path:
            if path not in copied:
                relative = f"assets/{len(copied) + 1:04d}{path.suffix.lower()}"
                (folder / "assets").mkdir(exist_ok=True)
                shutil.copyfile(path, folder / relative)
                copied[path] = relative
            obj["image_source"] = copied[path]
            description = descriptions.get(str(path.resolve()))
            if description:
                obj["analysis"] = dict(generated_description=description)
                obj["source_fields"]["rows"] = [None]
        elif data["url"].lower().startswith("data:image/"):
            key = data["url"]
            if key not in copied:
                decoded = _embedded_image(key)
                if decoded:
                    extension, content = decoded
                    relative = f"assets/{len(copied) + 1:04d}.{extension}"
                    (folder / "assets").mkdir(exist_ok=True)
                    (folder / relative).write_bytes(content)
                    copied[key] = relative
            if key in copied:
                obj["image_source"] = copied[key]
        return obj

    def paragraph(start, end, kind="text"):
        raw = text[start:end]
        math = [m.span() for m in _MATH_INLINE.finditer(raw)]
        events = [
            event
            for event in _inline_events(raw, inline, env)
            if not any(a <= event[0] < b for a, b in math)
        ]
        visuals = []
        for a, b, name, data in events:
            if data.get("url"):
                obj = image_object(start + a, start + b, data)
                # Pandoc's {#id} is attached to this image only when adjacent.
                attr = _ATTR.match(raw, b)
                register(obj, [attr[1]] if attr else [])
                visuals.append((a, b, obj))
        masked = _mask(raw, [(a, b) for a, b, _ in visuals])
        remainder = _CONTAINER.sub("", _markup_free(masked)).strip()
        # Images wrapped in a link, and groups of standalone images, have no prose owner.
        if visuals and not _plain_inline(parser.parseInline(remainder, env)[0]).strip():
            if len(visuals) == 1:
                register(
                    visuals[0][2],
                    [m[1] for pat in (_ATTR, _ANCHOR_TAG) for m in pat.finditer(masked)],
                )
            return
        if len(visuals) == 1 and len(remainder.splitlines()) == 1 and _caption_label(remainder):
            offset = raw.find(remainder)
            a, b, obj = visuals[0]
            gap = raw[b:offset] if b <= offset else raw[offset + len(remainder) : a]
            if offset >= 0 and _NEWLINE.search(gap):
                set_caption(
                    obj,
                    remainder,
                    src.location(start + offset, start + offset + len(remainder)),
                )
                return
        owner = make(kind, start, end)
        for _, _, obj in visuals:
            obj["parent_block"] = owner["id"]
        masks = [(a, b) for a, b, _, _ in events]
        masks.extend(math)
        # Named links take precedence over numbers in their labels or URLs.
        for a, b, name, data in events:
            href = data.get("href", "")
            if name == "link" and href.startswith("#") and len(href) > 1:
                pending.append((owner, a, b, unquote(href[1:]), None))
        for a, b, obj in visuals:
            direct_end = b
            if obj["original_url"].lower().startswith("data:image/"):
                uri = re.search(r"""data:image/[^\s"'()<>]+""", raw[a:b], re.I)
                if uri:
                    owner.setdefault("excluded_ranges", []).append(
                        dict(
                            start=a + uri.start(),
                            end=a + uri.end(),
                            reason="embedded_image_payload",
                        )
                    )
                    direct_end = a + uri.start()
                    use = re.search(r"\]\(\s*<?$", raw[a:direct_end])
                    if use:
                        direct_end = a + use.start() + 1
            pending.append((owner, a, direct_end, obj.get("paper_label", obj["id"]), obj["id"]))
        eligible = _mask(raw, masks)
        for match in _LABEL.finditer(eligible):
            labels = [_label(match)]
            pos = match.end()
            if (match["en"] or "").lower().endswith("s") or match["zh"]:
                while following := _NEXT_NUMBER.match(eligible, pos):
                    if match["zh"] and "," in following[0]:
                        break
                    labels.append(labels[0].split(":")[0] + ":" + following[1].lower())
                    pos = following.end()
            for label in labels:
                pending.append((owner, match.start(), pos, label, None))
        for match in _XREF.finditer(eligible):
            pending.append((owner, *match.span(), match[1] or match[2], None))

    i = 0
    while i < len(tokens):
        token = tokens[i]
        i += 1
        if token.type not in {
            "heading_open",
            "paragraph_open",
            "fence",
            "code_block",
            "figure_container",
            "table_open",
            "html_block",
            "display_math",
            "hr",
        }:
            continue
        start, end = src.line_range(token.map)
        raw = text[start:end]
        if token.type == "heading_open":
            level = int(token.tag[1:])
            name = _plain_inline(tokens[i]) or tokens[i].content
            while sections and sections[-1][0] >= level:
                sections.pop()
            sections.append((level, name))
            obj = make("doc_title" if level == 1 and not blocks else "paragraph_title", start, end)
            obj.update(heading_level=level, heading=name)
        elif token.type in {"fence", "code_block", "display_math"}:
            make("equation" if token.type == "display_math" else "code", start, end)
        elif token.type == "figure_container":
            tag = _Tag()
            tag.feed(raw)
            caption = _FIGCAPTION.search(raw)
            figures = []
            for a, b, _, data in _inline_events(raw, inline, env):
                if data.get("url") and not (caption and caption.start() <= a < caption.end()):
                    obj = image_object(start + a, start + b, data)
                    obj["container_range"] = src.location(start, end)
                    figures.append(obj)
                    register(obj, [tag.attrs.get("id")])
                    attr = _ATTR.match(raw, b)
                    register(obj, [attr[1]] if attr else [])
                    if caption:
                        value = _plain_inline(
                            parser.parseInline(caption[1].strip(), env)[0]
                        ).strip()
                        set_caption(
                            obj,
                            value,
                            src.location(start + caption.start(1), start + caption.end(1)),
                        )
            if not figures:
                # Unrecognised visuals still have source-addressable text.
                paragraph(start, end)
        elif token.type == "table_open":
            rows, ranges = [], []
            while tokens[i].type != "table_close":
                part = tokens[i]
                if part.type == "tr_open":
                    rows.append([])
                    ranges.append(src.line_range(part.map))
                elif part.type == "inline":
                    rows[-1].append(_plain_inline(part))
                i += 1
            html = ["<table>"]
            for n, row in enumerate(rows):
                # Markdown-It truncates ragged rows at the declared header width.
                # Retain trailing cells for recovery from imperfect source tables.
                lo, hi = ranges[n]
                cells = escapedSplit(_CONTAINER.sub("", text[lo:hi].lstrip("\ufeff")).strip())
                if cells and cells[0] == "":
                    cells.pop(0)
                if cells and cells[-1] == "":
                    cells.pop()
                row.extend(
                    _plain_inline(parser.parseInline(cell.strip(), env)[0])
                    for cell in cells[len(row) :]
                )
                tag = "td" if n else "th"
                html.append(
                    "<tr>" + "".join(f"<{tag}>{escape(cell)}</{tag}>" for cell in row) + "</tr>"
                )
            obj = table(start, end, rows, ranges, 1, "".join(html) + "</table>")
            header = text[ranges[0][0] : ranges[0][1]]
            if "<a " in header.lower():
                for a, _, rule, _ in _inline_events(header, inline, env):
                    anchor = _ANCHOR_TAG.match(header, a)
                    if rule == "html_inline" and anchor:
                        register(obj, [anchor[1]])
            for lo, hi in ranges:
                if "![" not in text[lo:hi] and "<img" not in text[lo:hi].lower():
                    continue
                for a, b, _, data in _inline_events(text[lo:hi], inline, env):
                    if data.get("url"):
                        embedded = image_object(lo + a, lo + b, data)
                        obj.setdefault("embedded_images", []).append(embedded["id"])
                        embedded["parent_table"] = obj["id"]
        elif token.type == "html_block" and re.fullmatch(
            r"\s*<table\b[^>]*>.*?</table>\s*", raw, re.I | re.S
        ):
            from ggbot.research.papers.evidence import TableMarkup

            parsed = _HTMLTable(raw)
            safe = TableMarkup()
            safe.feed(raw)
            count = next(
                (n for n, head in enumerate(parsed.headers) if not head), len(parsed.headers)
            )
            cap = tuple(start + v for v in parsed.caption_range) if parsed.caption_range else None
            table(
                start,
                end,
                parsed.rows,
                [(start + a, start + b) for a, b in parsed.ranges],
                count,
                "".join(safe.output),
                parsed.caption_text,
                cap,
                parsed.anchor,
            )
        elif token.type == "hr":
            continue
        elif token.type == "html_block" and re.match(
            r"\s*(?:<(?:script|style|pre|textarea)\b|<!--)", raw, re.I
        ):
            make("code", start, end)
        else:
            paragraph(start, end)

    # A separate markup-only anchor or explicit caption can describe an adjacent
    # standalone visual. With two eligible neighbours there is no unique ownership.
    blocks.sort(key=lambda item: (item["start_offset"], -item["end_offset"]))
    top_level = [b for b in blocks if not b.get("parent_block") and not b.get("parent_table")]
    drop = set()
    for i, item in enumerate(top_level):
        if item["type"] != "text":
            continue
        raw = item["plain_text"]
        cap = _markup_free(raw)
        pandoc = _PANDOC_CAPTION.match(cap)
        if pandoc:
            cap = pandoc[1]
        label = _caption_label(cap)
        names = [m[1] for pattern in (_ATTR, _ANCHOR_TAG) for m in pattern.finditer(raw)]
        if not label and not pandoc and (not names or cap):
            continue
        neighbours = []
        for j in (i - 1, i + 1):
            if j < 0 or j >= len(top_level):
                continue
            obj = top_level[j]
            if (
                obj["type"] not in _VISUAL
                or (pandoc and obj["type"] != "table")
                or (label and label.startswith("table:") != (obj["type"] == "table"))
            ):
                continue
            left, right = (obj, item) if j < i else (item, obj)
            if (
                left["end_offset"] <= right["start_offset"]
                and not text[left["end_offset"] : right["start_offset"]].strip()
            ):
                neighbours.append(obj)
        if pandoc and len(neighbours) > 1 and names:
            neighbours = [obj for obj in neighbours if all(obj["id"] in anchors[n] for n in names)]
        if len(neighbours) == 1:
            obj = neighbours[0]
            if label or pandoc:
                after_prefix = raw.find(":") + 1 if pandoc else 0
                offset = raw.find(cap, after_prefix)
                if offset >= 0:
                    absolute = item["start_offset"] + offset
                    location = src.location(absolute, absolute + len(cap))
                else:
                    location = src.location(item["start_offset"], item["end_offset"])
                set_caption(obj, cap, location)
            register(obj, names)
            drop.add(item["id"])
    blocks = [item for item in blocks if item["id"] not in drop]
    references = []
    for owner, a, b, key, direct in pending:
        if owner["id"] in drop:
            continue
        choices = [direct] if direct else anchors.get(key, [])
        status = "resolved" if len(choices) == 1 else "ambiguous" if choices else "unresolved"
        ref = dict(
            paragraph_id=owner["id"],
            target_label=key,
            mention=owner["plain_text"][a:b],
            start=a,
            end=b,
            offset_field="blocks.plain_text",
            status=status,
            target_ids=list(choices) if len(choices) == 1 else [],
        )
        if len(choices) > 1:
            ref["candidate_ids"] = list(choices)
        references.append(ref)
    references.sort(key=lambda r: (r["paragraph_id"], r["start"], r["end"]))
    summary = dict(
        pages=0,
        blocks=len(blocks),
        block_counts=dict(Counter(b["type"] for b in blocks)),
        tables=len(tables),
        references=len(references),
        resolved_references=sum(r["status"] == "resolved" for r in references),
        ambiguous_references=sum(r["status"] == "ambiguous" for r in references),
    )
    document = dict(
        schema="research-markdown/v1",
        source=dict(format="markdown", sha256=digest, filename=original.name, pages=0),
        run=dict(status="complete"),
        pages=[],
        blocks=blocks,
        elements=[{"id": b["id"], "type": b["type"]} for b in blocks],
        references=references,
        summary=summary,
    )
    if front:
        document["source"]["front_matter"] = dict(
            plain_text=text[: front[1]], **src.location(*front)
        )
    _bind_html_source(document, original)
    _write_json(folder / "tables" / "index.json", tables)
    _write_json(folder / "document.json", document)
    return document
