"""Convert downloaded HTML articles into structured Markdown."""

from __future__ import annotations

import html
import re
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import quote, unquote, urljoin, urlparse

from .evidence import TableMarkup


def _html_to_markdown_document(html_text: str, *, source_url: str, base_url: str | None = None) -> str:
    title = _html_document_title(html_text)
    text = _html_to_markdown(html_text, source_url=base_url or source_url)
    if title:
        title_line = f"# {title.strip()}"
        text = _remove_duplicate_markdown_title(text, title)
    else:
        path_title = Path(unquote(urlparse(source_url).path)).stem.replace("-", " ").strip()
        title_line = f"# {path_title or 'Imported Web Article'}"
    parts = [title_line, f"Source: [{source_url}]({source_url})"]
    if text:
        parts.append(text)
    return "\n\n".join(parts).strip() + "\n"


def _html_document_title(html_text: str) -> str:
    for pattern in (
        r"<h1[^>]*>([\s\S]*?)</h1>",
        r"<title[^>]*>([\s\S]*?)</title>",
    ):
        match = re.search(pattern, html_text, flags=re.I)
        if match:
            title = _html_inline_text(match.group(1))
            if title:
                return title
    return ""


def _html_inline_text(html_text: str) -> str:
    text = re.sub(r"<!--.*?-->", "", html_text, flags=re.S)
    text = re.sub(r"<br\b[^>]*>", " ", text, flags=re.I)
    text = re.sub(r"<[^>]+>", "", text)
    text = re.sub(r"\s+", " ", text)
    return _normalise_markdown_text(html.unescape(text)).strip()


class _HTMLRootProbe(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.roots: set[str] = set()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() in {"article", "main", "body"}:
            self.roots.add(tag.lower())


class _HTMLMarkdownRenderer(HTMLParser):
    _VOID_TAGS = {
        "area",
        "base",
        "br",
        "col",
        "embed",
        "hr",
        "img",
        "input",
        "link",
        "meta",
        "param",
        "source",
        "track",
        "wbr",
    }
    _SKIP_TAGS = {
        "script",
        "style",
        "noscript",
        "svg",
        "canvas",
        "head",
        "template",
        "nav",
        "footer",
        "aside",
        "form",
        "button",
        "select",
        "textarea",
    }
    _NOISE_TOKENS = {
        "advertisement",
        "breadcrumbs",
        "cookie",
        "comments",
        "newsletter",
        "related",
        "share",
        "sharing",
        "sidebar",
        "social",
    }

    def __init__(self, *, source_url: str, root_tag: str | None) -> None:
        super().__init__(convert_charrefs=True)
        self.source_url = source_url
        self.root_tag = root_tag
        self.parts: list[str] = []
        self.active = root_tag is None
        self.root_seen = False
        self.root_depth = 0
        self.skip_depth = 0
        self.heading_depth = 0
        self.list_stack: list[dict[str, int | str]] = []
        self.link_stack: list[str] = []
        self.pre_buffer: list[str] | None = None
        self.pre_language = ""
        self.blockquote_starts: list[int] = []
        self.figure_starts: list[int] = []
        self.table_rows: list[list[tuple[str, bool]]] | None = None
        self.table_row: list[tuple[str, bool]] | None = None
        self.table_cell: list[str] | None = None
        self.table_cell_header = False
        self.table_markup: TableMarkup | None = None
        self.table_id = ""
        self.table_caption: list[str] = []
        self.in_caption = False
        self.complex_table = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        attributes = {key.lower(): value or "" for key, value in attrs}
        if not self.active:
            if not self.root_seen and tag == self.root_tag:
                self.active = True
                self.root_seen = True
                self.root_depth = 1
            return
        if self.root_tag and tag == self.root_tag:
            self.root_depth += 1

        if self.skip_depth:
            if tag not in self._VOID_TAGS:
                self.skip_depth += 1
            return
        if self._is_noise_element(tag, attributes):
            if tag not in self._VOID_TAGS:
                self.skip_depth = 1
            return
        if self.pre_buffer is not None:
            if tag == "br":
                self.pre_buffer.append("\n")
            elif tag == "code" and not self.pre_language:
                self.pre_language = self._code_language(attributes)
            return
        if self.table_rows is not None:
            self.table_markup.handle_starttag(tag, attrs)
            if tag == "table" or (tag in {"td", "th"} and any(
                attributes.get(attr, "1") not in {"", "1"} for attr in ("rowspan", "colspan")
            )):
                self.complex_table = True
            self._start_table_tag(tag)
            return

        if tag in {"h1", "h2", "h3", "h4", "h5", "h6"}:
            self._block_break()
            self.parts.append("#" * int(tag[1]) + " ")
            self.heading_depth += 1
        elif tag == "figure":
            self._block_break()
            self.figure_starts.append(len(self.parts))
            self.parts.append(f"<figure{_html_id(attributes.get('id', ''))}>")
            self._block_break()
        elif tag in {"p", "div", "section", "details"}:
            if not self.heading_depth:
                self._block_break()
        elif tag == "br":
            if self.heading_depth:
                self._space()
            else:
                self._line_break()
        elif tag == "hr":
            self._block_break()
            self.parts.append("---")
            self._block_break()
        elif tag in {"ul", "ol"}:
            if self.list_stack:
                self._line_break()
            else:
                self._block_break()
            start = int(attributes.get("start", "1")) if attributes.get("start", "").isdigit() else 1
            self.list_stack.append({"tag": tag, "index": start})
        elif tag == "li":
            self._line_break()
            depth = max(len(self.list_stack) - 1, 0)
            current = self.list_stack[-1] if self.list_stack else {"tag": "ul", "index": 1}
            if current["tag"] == "ol":
                prefix = f"{current['index']}. "
                current["index"] = int(current["index"]) + 1
            else:
                prefix = "- "
            self.parts.append("  " * depth + prefix)
        elif tag == "blockquote":
            self._block_break()
            self.blockquote_starts.append(len(self.parts))
        elif tag == "pre":
            self._block_break()
            self.pre_buffer = []
            self.pre_language = self._code_language(attributes)
        elif tag == "code":
            self.parts.append("`")
        elif tag in {"strong", "b"}:
            self.parts.append("**")
        elif tag in {"em", "i"}:
            self.parts.append("*")
        elif tag in {"del", "s", "strike"}:
            self.parts.append("~~")
        elif tag == "a":
            value = attributes.get("href", "").strip()
            href = ("#" + quote(value[1:], safe="-._~:/?&=%+@")
                    if value.startswith("#") else _normalise_article_url(value, self.source_url))
            self.link_stack.append(href)
            if href:
                self.parts.append("[")
        elif tag == "img":
            src = (
                attributes.get("data-src", "")
                or attributes.get("data-original", "")
                or attributes.get("src", "")
            )
            srcset = attributes.get("data-srcset") or attributes.get("srcset")
            if srcset and (not src or src.startswith("data:")):
                candidates = [item.strip().split() for item in srcset.split(",") if item.strip()]
                if candidates:
                    src = candidates[-1][0]
            if not src.startswith("data:image/"):
                src = _normalise_article_url(src, self.source_url)
            if src:
                alt = _escape_markdown_label(attributes.get("alt", "").strip())
                anchor = attributes.get("id", "")
                if anchor and not _PANDOC_ID.fullmatch(anchor):
                    self.parts.append(f"<a{_html_id(anchor)}></a>")
                self.parts.append(f"![{alt}]({src})")
                if anchor and _PANDOC_ID.fullmatch(anchor):
                    self.parts.append("{#" + anchor + "}")
        elif tag == "table":
            self._block_break()
            self.table_rows = []
            self.table_markup = TableMarkup()
            self.table_markup.handle_starttag(tag, attrs)
            self.table_id = attributes.get("id", "")
            self.table_caption = []
            self.complex_table = self.in_caption = False
        elif tag == "summary":
            self._block_break()
            self.parts.append("**")
        elif tag == "dt":
            self._block_break()
            self.parts.append("**")
        elif tag == "dd":
            self._line_break()
            self.parts.append(": ")
        elif tag == "figcaption":
            self._block_break()
            self.parts.append("<figcaption>\n\n*")

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.handle_starttag(tag, attrs)
        if tag.lower() not in self._VOID_TAGS:
            self.handle_endtag(tag)

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if not self.active:
            return
        if self.skip_depth:
            if tag not in self._VOID_TAGS:
                self.skip_depth -= 1
            return
        if self.pre_buffer is not None:
            if tag == "pre":
                self._finish_pre()
            return
        if self.table_rows is not None:
            self.table_markup.handle_endtag(tag)
            if tag == "table" and self.table_markup.depth:
                return
            self._end_table_tag(tag)
            return

        if tag in {"h1", "h2", "h3", "h4", "h5", "h6"}:
            self.heading_depth = max(self.heading_depth - 1, 0)
            self._block_break()
        elif tag == "figure" and self.figure_starts:
            start = self.figure_starts.pop()
            if "".join(self.parts[start + 1:]).strip():
                self._block_break()
                self.parts.append("</figure>")
            else:
                del self.parts[start:]
            self._block_break()
        elif tag in {"p", "div", "section", "details"}:
            if not self.heading_depth:
                self._block_break()
        elif tag == "li":
            self._line_break()
        elif tag in {"ul", "ol"}:
            if self.list_stack:
                self.list_stack.pop()
            if self.list_stack:
                self._line_break()
            else:
                self._block_break()
        elif tag == "blockquote":
            self._finish_blockquote()
        elif tag == "code":
            self.parts.append("`")
        elif tag in {"strong", "b"}:
            self.parts.append("**")
        elif tag in {"em", "i"}:
            self.parts.append("*")
        elif tag in {"del", "s", "strike"}:
            self.parts.append("~~")
        elif tag == "a":
            href = self.link_stack.pop() if self.link_stack else ""
            if href:
                self.parts.append(f"]({href})")
        elif tag in {"summary", "dt"}:
            self.parts.append("**")
            self._block_break()
        elif tag == "dd":
            self._block_break()
        elif tag == "figcaption":
            self.parts.append("*\n\n</figcaption>")
            self._block_break()

        if self.root_tag and tag == self.root_tag:
            self.root_depth -= 1
            if self.root_depth <= 0:
                self.active = False

    def handle_data(self, data: str) -> None:
        if not self.active or self.skip_depth:
            return
        if self.pre_buffer is not None:
            self.pre_buffer.append(data)
            return
        data = _normalise_markdown_text(data)
        if self.table_rows is not None:
            # Keep raw structural markup on a single Markdown HTML block when
            # rowspan/colspan require HTML. Whitespace in cells remains readable.
            self.table_markup.handle_data(re.sub(r"\s+", " ", data))
            if self.table_cell is not None:
                self.table_cell.append(data)
            elif self.in_caption:
                self.table_caption.append(data)
            return
        self._append_text(data)

    def markdown(self) -> str:
        if self.pre_buffer is not None:
            self._finish_pre()
        if self.table_rows is not None:
            self._finish_table()
        return _normalise_generated_markdown("".join(self.parts))

    def _is_noise_element(self, tag: str, attrs: dict[str, str]) -> bool:
        if tag in self._SKIP_TAGS:
            return True
        role = attrs.get("role", "").casefold()
        if role in {"banner", "complementary", "contentinfo", "navigation"}:
            return True
        labels = f"{attrs.get('id', '')} {attrs.get('class', '')}".casefold()
        return any(token in labels for token in self._NOISE_TOKENS)

    def _append_text(self, value: str) -> None:
        collapsed = re.sub(r"\s+", " ", value)
        if not collapsed:
            return
        leading_space = collapsed[0].isspace()
        trailing_space = collapsed[-1].isspace()
        text = collapsed.strip()
        if leading_space:
            self._space()
        if text:
            self.parts.append(text)
        if trailing_space:
            self._space()

    def _space(self) -> None:
        if self.parts and not self.parts[-1].endswith((" ", "\n")):
            self.parts.append(" ")

    def _line_break(self) -> None:
        if not self.parts:
            return
        current = "".join(self.parts)
        trailing_newlines = len(current) - len(current.rstrip("\n"))
        if trailing_newlines < 1:
            self.parts.append("\n")

    def _block_break(self) -> None:
        if not self.parts:
            return
        current = "".join(self.parts)
        trailing_newlines = len(current) - len(current.rstrip("\n"))
        if trailing_newlines < 2:
            self.parts.append("\n" * (2 - trailing_newlines))

    def _code_language(self, attrs: dict[str, str]) -> str:
        explicit = attrs.get("data-language", "").strip()
        if explicit:
            return explicit
        for label in attrs.get("class", "").split():
            match = re.match(r"^(?:language-|lang-)([A-Za-z0-9_+#.-]+)$", label)
            if match:
                return match.group(1)
        return ""

    def _finish_pre(self) -> None:
        code = "".join(self.pre_buffer or []).strip("\n")
        language = re.sub(r"[^A-Za-z0-9_+#.-]", "", self.pre_language)
        self.pre_buffer = None
        self.pre_language = ""
        longest = max((len(run) for run in re.findall(r"`+", code)), default=0)
        fence = "`" * max(3, longest + 1)
        self.parts.append(f"{fence}{language}\n{code}\n{fence}")
        self._block_break()

    def _finish_blockquote(self) -> None:
        if not self.blockquote_starts:
            return
        start = self.blockquote_starts.pop()
        content = _normalise_generated_markdown("".join(self.parts[start:])).strip()
        del self.parts[start:]
        if content:
            self.parts.append(
                "\n".join("> " + line if line else ">" for line in content.splitlines())
            )
        self._block_break()

    def _start_table_tag(self, tag: str) -> None:
        if tag == "caption":
            self.in_caption = True
        elif tag == "tr":
            self.table_row = []
        elif tag in {"th", "td"}:
            self.table_cell = []
            self.table_cell_header = tag == "th"
        elif tag == "br" and self.table_cell is not None:
            self.table_cell.append("\n")

    def _end_table_tag(self, tag: str) -> None:
        if tag == "caption":
            self.in_caption = False
        elif tag in {"th", "td"} and self.table_cell is not None:
            text = re.sub(r"\s+", " ", "".join(self.table_cell)).strip()
            if self.table_row is None:
                self.table_row = []
            self.table_row.append((text, self.table_cell_header))
            self.table_cell = None
            self.table_cell_header = False
        elif tag == "tr" and self.table_row is not None:
            if any(cell[0] for cell in self.table_row):
                self.table_rows.append(self.table_row)
            self.table_row = None
        elif tag == "table":
            self._finish_table()

    def _finish_table(self) -> None:
        rows = self.table_rows or []
        self.table_rows = None
        markup = self.table_markup
        self.table_markup = None
        if self.complex_table:
            raw = "".join(markup.output)
            self.parts.append(raw.replace("<table>", f"<table{_html_id(self.table_id)}>", 1))
            self._block_break()
            return
        if not rows:
            return
        caption = re.sub(r"\s+", " ", "".join(self.table_caption)).strip()
        if caption:
            suffix = ""
            if self.table_id:
                suffix = (" {#" + self.table_id + "}" if _PANDOC_ID.fullmatch(self.table_id)
                          else f" <a{_html_id(self.table_id)}></a>")
            self.parts.append("Table: " + caption + suffix)
            self._block_break()
        width = max(len(row) for row in rows)
        padded = [row + [("", False)] * (width - len(row)) for row in rows]
        first_is_header = any(is_header for _, is_header in padded[0])
        if first_is_header:
            header = padded[0]
            body = padded[1:]
        else:
            header = [("", True)] * width
            body = padded
        if self.table_id:
            # The anchor belongs to this table even when another table or figure
            # is immediately adjacent. An empty anchor adds no header-cell text.
            header = list(header)
            text, is_header = header[0]
            header[0] = (text + f"<a{_html_id(self.table_id)}></a>", is_header)
        self.parts.append(_markdown_table_row(header))
        self.parts.append("\n")
        self.parts.append("| " + " | ".join("---" for _ in range(width)) + " |")
        for row in body:
            self.parts.append("\n")
            self.parts.append(_markdown_table_row(row))
        self._block_break()


def _html_to_markdown(html_text: str, *, source_url: str) -> str:
    probe = _HTMLRootProbe()
    probe.feed(html_text)
    root_tag = next((tag for tag in ("main", "article", "body") if tag in probe.roots), None)
    renderer = _HTMLMarkdownRenderer(source_url=source_url, root_tag=root_tag)
    renderer.feed(html_text)
    renderer.close()
    return renderer.markdown()


def _remove_duplicate_markdown_title(markdown: str, title: str) -> str:
    lines = markdown.lstrip().splitlines()
    if not lines:
        return ""
    for index, line in enumerate(lines[:20]):
        match = re.match(r"^#{1,6}\s+(.+?)\s*$", line)
        if match and _normalise_title_for_match(match.group(1)) == _normalise_title_for_match(title):
            del lines[index]
            return _normalise_generated_markdown("\n".join(lines))
    return markdown


def _normalise_title_for_match(value: str) -> str:
    value = re.sub(r"[*_`~]", "", value)
    return re.sub(r"\s+", " ", value).strip().casefold()


def _normalise_article_url(value: str, source_url: str) -> str:
    value = html.unescape(value.strip())
    if not value or value.casefold().startswith(("javascript:", "mailto:", "tel:")):
        return ""
    resolved = urljoin(source_url, value)
    if urlparse(resolved).scheme not in {"http", "https"}:
        return ""
    return resolved


def _escape_markdown_label(value: str) -> str:
    return value.replace("\\", "\\\\").replace("[", "\\[").replace("]", "\\]")


_PANDOC_ID = re.compile(r"[\w:.-]+")


def _html_id(value: str) -> str:
    return f' id="{html.escape(value, quote=True)}"' if value else ""


def _markdown_table_row(row: list[tuple[str, bool]]) -> str:
    cells = [text.replace("|", "\\|").replace("\n", "<br>") for text, _ in row]
    return "| " + " | ".join(cells) + " |"


def _normalise_generated_markdown(value: str) -> str:
    lines = value.replace("\r\n", "\n").replace("\r", "\n").splitlines()
    result: list[str] = []
    blank = False
    fence = ""
    for line in lines:
        if fence:
            result.append(line)
            if line.rstrip() == fence:
                fence = ""
            continue
        opening = re.match(r"^(`{3,})", line)
        if opening:
            fence = opening[1]
            result.append(line)
            blank = False
            continue
        clean = line.rstrip()
        if re.fullmatch(r"#{1,6}", clean):
            continue
        if not clean:
            if result and not blank:
                result.append("")
            blank = True
            continue
        result.append(clean)
        blank = False
    return "\n".join(result).strip()


def _normalise_markdown_text(text: str) -> str:
    return text.replace("\u200b", "").replace("\xa0", " ")
