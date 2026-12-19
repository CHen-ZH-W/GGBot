"""Read the linked figure/table projection of the currently indexed paper."""
from __future__ import annotations

import json
import re
from functools import cached_property
from html import escape
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import quote, urlsplit

ID = re.compile(r"[\w.-]{1,160}", re.ASCII)
IMAGE_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp",
               ".gif": "image/gif", ".avif": "image/avif", ".svg": "image/svg+xml"}
TABLE_TAGS = {"table", "caption", "thead", "tbody", "tfoot", "tr", "th", "td", "sup", "sub", "br"}

def valid_id(value):
    return isinstance(value, str) and value not in {".", ".."} and ID.fullmatch(value) is not None

def has_retrieval_evidence(metadata):
    return bool(metadata.get("objects") or metadata.get("colpali_pages") or metadata.get("source_format") == "markdown")

def source_link(location):
    return f"[Markdown lines {location['start_line']}–{location['end_line']}]({location['url']})"

def paper_citation(ctx, paper, paper_id, excerpt, *, chunk_id="", metadata=None, page=None,
                  source=None, label=""):
    metadata = metadata or {}
    url = ""
    location = label or str(metadata.get("section") or "")
    if source:
        url = source["url"]
        location = " · ".join(filter(None, [location, f"lines {source['start_line']}–{source['end_line']}"]))
    elif paper and paper.pdf_path:
        url = f"/api/research/papers/{quote(paper_id, safe='')}/file"
        if page and Path(paper.pdf_path).suffix.lower() == ".pdf":
            url += f"#page={page}"
    else:
        url = (paper.source_url if paper else "") or str(metadata.get("source_url") or "")
    if page:
        location = " · ".join(filter(None, [location, f"p. {page}"]))
    return ctx.cite(paper_id=paper_id, chunk_id=chunk_id, title=str(
        (paper.title if paper else "") or metadata.get("document_title") or metadata.get("title") or paper_id
    ), location=location, excerpt=excerpt, url=url)

def confined_file(root, relative):
    if not isinstance(relative, str) or not relative or Path(relative).is_absolute():
        return None
    try:
        dest = (root / relative).resolve()
        if dest.is_relative_to(root) and dest.is_file():
            return dest
    except (OSError, RuntimeError, ValueError):
        pass
    return None

class TableMarkup(HTMLParser):
    """Serialize only table structure and escaped text. External resources have no representation."""
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.output = []
        self.depth = 0
        self.skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in {"script", "style"}:
            self.skip += 1
        if self.skip or tag not in TABLE_TAGS:
            return
        if tag == "table":
            self.depth += 1
        if self.depth:
            spans = "".join(f' {k}="{int(v)}"' for k, v in attrs
                            if tag in {"td", "th"} and k in {"rowspan", "colspan"}
                            and v and re.fullmatch(r"[1-9][0-9]{0,2}", v))
            self.output.append(f"<{tag}{spans}>")

    def handle_endtag(self, tag):
        if tag in {"script", "style"}:
            self.skip = max(0, self.skip - 1)
        elif self.depth and not self.skip and tag in TABLE_TAGS and tag != "br":
            self.output.append(f"</{tag}>")
            if tag == "table":
                self.depth -= 1

    def handle_data(self, data):
        if self.depth and not self.skip:
            self.output.append(escape(data))

class PaperEvidence:
    def __init__(self, store, paper_id, root, index, relative, source_sha, source_name):
        self.store = store
        self.id = paper_id
        self.root = root
        self.index = index
        self.relative = relative
        self.source_sha = source_sha
        self.source_name = source_name
        self.version = root.parent.name
        self.snapshot = confined_file(root, "source.md")
        self.objects_by_page = {}
        for oid, obj in index.items():
            if not valid_id(oid) or not isinstance(obj, dict):
                continue
            for page in obj.get("pages") or []:
                if type(page) is int and page > 0:
                    self.objects_by_page.setdefault(page, []).append(oid)

    @classmethod
    def current(cls, rag, paper):
        if rag is None or paper is None or not valid_id(paper.paper_id):
            return None
        get_doc = getattr(getattr(rag, "store", None), "get_document_summary", None)
        if not callable(get_doc):
            return None
        doc = get_doc(paper.paper_id, collection=paper.collection)
        relative = getattr(doc, "metadata", {}).get("multimodal_artifact")
        if not isinstance(relative, str) or not relative:
            return None
        from ggbot.research.rag.processing_runtime import artifact_path
        try:
            from ggbot.research.papers.ingest import paper_index_source_path
            expected = paper_index_source_path(paper)
            if expected and doc.source_path:
                source = (rag.workspace / expected).resolve()
                if source != (rag.workspace / doc.source_path).resolve() or not source.is_file():
                    return None
            version_root = artifact_path(rag.workspace, paper.paper_id, relative)
            root = (version_root / "structured").resolve()
            if not root.is_relative_to(version_root):
                return None
            path = confined_file(root, "objects.json")
            if path is None:
                return None
            index = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError, RuntimeError):
            return None
        source_sha = doc.metadata.get("source_sha256") or getattr(doc, "source_hash", "")
        return cls(rag.store, paper.paper_id, root, index, relative, source_sha,
                   Path(doc.source_path or "").name) if isinstance(index, dict) else None

    def asset(self, oid, index):
        obj = self.index.get(oid)
        paths = obj.get("assets") if isinstance(obj, dict) else None
        if not isinstance(paths, list) or not 0 <= index < len(paths):
            return None
        file = confined_file(self.root, paths[index])
        if not file:
            return None
        if file.suffix.lower() in IMAGE_TYPES:
            return file, IMAGE_TYPES[file.suffix.lower()]
        if file.suffix.lower() in {".html", ".htm"} and obj.get("type") == "table":
            return file, "text/html"
        return None

    def line_url(self, start, end=None):
        base = f"/api/research/papers/{quote(self.id, safe='')}/source-lines?start={start}"
        if end is not None:
            base += f"&end={end}"
        return f"{base}&v={self.version}#L{start}"

    def location(self, metadata):
        if (not self.snapshot or metadata.get("multimodal_artifact", self.relative) != self.relative
                or metadata.get("source_sha256", self.source_sha) != self.source_sha):
            return None
        first, last = metadata.get("start_line"), metadata.get("end_line")
        lo, hi = metadata.get("start_offset"), metadata.get("end_offset")
        if (not all(type(i) is int for i in (first, last, lo, hi)) or not 1 <= first <= last or not 0 <= lo <= hi):
            return None
        return dict(format="markdown", filename=self.source_name, version=self.version,
                    start_line=first, end_line=last, start_offset=lo, end_offset=hi,
                    source_sha256=self.source_sha, url=self.line_url(first, last))

    @cached_property
    def source_lines(self):
        from ggbot.research.rag.processing_runtime import read_markdown_snapshot

        if self.snapshot is None:
            raise ValueError("This paper has no indexed Markdown source.")
        source = read_markdown_snapshot(self.snapshot, self.source_sha)
        # The parser counts LF, CR and CRLF; Unicode separators remain source characters.
        return re.split(r"\r\n|\r|\n", source)

    def line_range(self, start, end):
        total = len(self.source_lines)
        if end is None:
            end = min(total, start + 39)
        if not 1 <= start <= end <= total:
            raise IndexError(f"Line range must be within 1–{total}.")
        return end

    def paragraphs(self, oid, limit=None):
        result = []
        for cid in self.index[oid].get("paragraph_chunk_ids", []):
            chunk = self.store.get_chunk(cid)
            if not chunk or chunk.document_id != self.id:
                continue
            meta = chunk.metadata
            if (meta.get("kind") != "body" or oid not in meta.get("objects", [])
                    or meta.get("multimodal_artifact", self.relative) != self.relative):
                continue
            paragraph = dict(chunk_id=cid, pages=meta.get("pages", []),
                             section=meta.get("section", ""), text=chunk.text)
            if location := self.location(meta):
                paragraph["source_location"] = location
            result.append(paragraph)
            if limit and len(result) >= limit:
                break
        return result

    def object(self, oid, *, full=False):
        if not valid_id(oid):
            return None
        obj = self.index.get(oid)
        if not isinstance(obj, dict):
            return None
        url = f"/api/research/papers/{quote(self.id, safe='')}/objects/{quote(oid, safe='')}"
        version = f"?v={quote(self.version, safe='')}"
        assets = []
        for i in range(len(obj.get("assets") or [])):
            pair = self.asset(oid, i)
            if pair:
                assets.append(dict(type=pair[1], url=f"{url}/assets/{i}{version}"))
        pages = [p for p in obj.get("pages", []) if type(p) is int and p > 0]
        caption = str(obj.get("caption") or "")
        headers = [str(t) for t in obj.get("headers", [])]
        rows = [str(t) for t in obj.get("rows", [])]
        summary = "\n".join(filter(None, (caption, *headers, *rows)))
        result = dict(id=oid, label=obj.get("label") or ("Unnumbered table" if obj.get("type") == "table" else "Unnumbered figure"), type=obj.get("type"), pages=pages,
                      caption=caption, text=summary if full else summary[:900], url=url + version, assets=assets)
        if location := self.location(obj):
            result["source_location"] = location
            original_url = obj.get("original_url")
            if isinstance(original_url, str) and re.match(r"^https?://[^\s<>]+$", original_url, re.I):
                try:
                    if urlsplit(original_url).hostname:
                        result["original_url"] = original_url
                except ValueError:
                    pass
        if full:
            result.update(headers=headers, rows=rows, paragraphs=self.paragraphs(oid))
        return result

    def visual_origins(self, metadata):
        if (metadata.get("multimodal_artifact", self.relative) != self.relative or not self.source_sha
                or metadata.get("source_sha256") != self.source_sha):
            return
        for hit in metadata.get("colpali_pages") or []:
            if (isinstance(hit, dict) and type(hit.get("page")) is int
                    and isinstance(hit.get("score"), (int, float))
                    and hit.get("source_sha256") == metadata["source_sha256"]):
                yield hit

    def top_page_references(self, hit_metadata, primary_metadata, budget):
        """Give the best visual page in one query a bounded excerpt in the document tool output."""
        best = None
        for metadata in hit_metadata:
            for hit in self.visual_origins(metadata):
                page = hit["page"]
                if self.objects_by_page.get(page) and (best is None or
                        (hit["score"], -page) > (best["score"], -best["page"])):
                    best = hit
        if best is None:
            return []
        page = best["page"]
        # The caller emits confirmed paragraph edges and directly indexed objects
        # with their original relationship (including reverse paragraph evidence).
        direct_ids = {oid for md in primary_metadata if md.get("kind") in {"body", "object"}
                      and md.get("multimodal_artifact", self.relative) == self.relative
                      for oid in md.get("objects") or []}
        references = []
        for oid in self.objects_by_page[page]:
            if oid in direct_ids:
                continue
            obj = self.object(oid)
            ref = format_reference({**obj, "relation": "on_page", "matched_pages": [page]}, min(budget, 700))
            if not ref:
                break
            references.append((oid, ref))
            budget -= len(ref)
        return references

    def linked(self, metadata):
        if metadata.get("multimodal_artifact", self.relative) != self.relative:
            return []
        ids = metadata.get("objects")
        if not isinstance(ids, list):
            ids = []
        relation = {"body": "explicit_reference", "object": "indexed_object", "page": "on_page"}.get(
            metadata.get("kind"), "standalone")
        relations = dict.fromkeys((oid for oid in ids if valid_id(oid)), relation)
        matched_pages = {}
        for hit in self.visual_origins(metadata):
            page = hit["page"]
            for oid in self.objects_by_page.get(page, []):
                relations.setdefault(oid, "on_page")
                matched_pages.setdefault(oid, {})[page] = None
        results = []
        for oid, relation in relations.items():
            obj = self.object(oid)
            if obj:
                obj["relation"] = relation
                if oid in matched_pages:
                    obj["matched_pages"] = list(matched_pages[oid])
                if relation == "indexed_object":
                    obj["paragraphs"] = self.paragraphs(oid, limit=1)
                results.append(obj)
        return results

def format_reference(obj, budget):
    pages = ", ".join(str(p) for p in obj["pages"])
    # A table's HTML retains merged cells and is directly readable by text clients.
    link = next((a["url"] for a in obj["assets"] if a["type"] == "text/html"),
                next((a["url"] for a in obj["assets"]), obj["url"]))
    detail = [obj["text"]]
    for passage in obj.get("paragraphs", []):
        detail.append(f"Referenced by {passage['chunk_id']}: {passage['text']}")
    label = ""
    if obj.get("relation") == "on_page":
        matched = ", ".join(map(str, obj.get("matched_pages") or obj["pages"]))
        label = f"On PDF page {matched} (page match): "
    if location := obj.get("source_location"):
        heading = f"[{obj['label']}]({link}) · {source_link(location)} (object_id={obj['id']})"
    elif pages:
        heading = f"{label}[{obj['label']}, PDF p. {pages}]({link}) (object_id={obj['id']})"
    else:
        heading = f"[{obj['label']}]({link}) (object_id={obj['id']})"
    if len(heading) > budget:
        return ""
    return (heading + "\n" + "\n".join(detail))[:budget]
