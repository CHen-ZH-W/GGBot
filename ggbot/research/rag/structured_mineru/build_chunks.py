"""Build token-bounded passages and source-linked visual objects from MinerU output."""

from __future__ import annotations

import argparse
from bisect import bisect_right
import hashlib
import json
import re
from functools import lru_cache
from pathlib import Path

if __package__:
    from .inline_objects import append_inline_objects, locate_markdown_fields
else:  # The isolated worker is also invoked directly by its file path.
    from inline_objects import append_inline_objects, locate_markdown_fields

VISUAL = {"image", "chart", "figure_group", "table"}
IGNORE = {"header", "footer", "page_number"}
HEADINGS = {"doc_title", "paragraph_title", "title"}
SENTENCE_BREAK = re.compile(r"(?<=[.!?。！？])(?:\s+|(?=[^\x00-\x7f]))|\n+")
NEWLINE = re.compile(r"\r\n|\r|\n")
SOURCE_COORDINATES = ("start_offset", "end_offset", "start_line", "end_line")


def join(parts):
    return "\n".join(part for part in parts if part and part.strip())


def indexable_intervals(block, markdown):
    """Skip embedded payloads without altering positions in the source block."""
    size = len(block["plain_text"])
    start = 0
    for excluded in sorted(block.get("excluded_ranges", []) if markdown else [], key=lambda r: r["start"]):
        lo, hi = excluded["start"], excluded["end"]
        if not (0 <= lo < hi <= size):
            raise ValueError(f"Invalid excluded source range for {block['id']}")
        if start < lo:
            yield start, lo
        start = max(start, hi)
    if start < size:
        yield start, size


def load_tokenizer(path, cache):
    from tokenizers import Tokenizer

    if path:
        source = Path(path).expanduser()
        if source.is_dir():
            source = source / "tokenizer.json"
    else:
        from huggingface_hub import hf_hub_download

        source = hf_hub_download("BAAI/bge-m3", "tokenizer.json", cache_dir=cache)
    tokenizer = Tokenizer.from_file(str(source))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    return tokenizer


def project(block, grids, folder, *, markdown=False):
    children = block.get("children", [])
    headers, values = [], []
    if block["type"] == "table":
        grid = grids.get(block["id"], [])
        if grid:
            count = 1
            if markdown:
                count = block.get("headers_count", 1)
                if not 0 <= count <= len(grid):
                    raise ValueError(f"Invalid Markdown header count in {block['id']}")
            else:
                while count < min(3, len(grid)) and not any(
                    re.search(r"\d[.,]?\d", v) for v in grid[count][1:]
                ):
                    count += 1
            lines = [" | ".join(row) for row in grid]
            headers, values = lines[:count], lines[count:]
        elif block.get("plain_text"):
            values = [block["plain_text"]]
    else:
        values = [
            child.get("analysis", {}).get("generated_description", "")
            for child in children or [block]
        ]
    assets = []
    for item in [block, *children]:
        for key in ("image_source", "table_html"):
            name = item.get(key)
            if name:
                candidate = (folder / name).resolve()
                if (
                    Path(name).is_absolute()
                    or not candidate.is_relative_to(folder.resolve())
                    or not candidate.is_file()
                ):
                    raise ValueError(f'Invalid {key} for {item["id"]}: {name}')
                if name not in assets:
                    assets.append(name)
    obj = dict(
        id=block["id"],
        type=block["type"],
        label=block.get("paper_label"),
        caption=block.get("caption_text", ""),
        headers=headers,
        rows=list(filter(None, values)),
        pages=[] if markdown else (block.get("source_pages") or [block["page"]]),
        bbox=block.get("bbox"),
        assets=assets,
        children=[c["id"] for c in children],
        paragraphs=[],
        chunk_ids=[],
        inline_chunk_ids=[],
        paragraph_chunk_ids=[],
        page_chunk_ids=[],
    )
    if markdown:
        obj.update(
            {key: block[key] for key in SOURCE_COORDINATES},
            section_path=list(block.get("section_path", [])),
            source_fields=block.get("source_fields", {}),
            document_chunk_ids=[],
        )
        for key in ("original_url", "alt", "title"):
            if block.get(key):
                obj[key] = block[key]
    return obj


def normalize_references(document, blocks, objects):
    """Keep the original ambiguous candidates for audit, and publish only unique links."""
    for block in blocks.values():
        block["visual_links"] = []
        block["paragraph_links"] = []
    for ref in document["references"]:
        targets = ref.get("target_ids", [])
        if len(targets) > 1:
            ref.update(status="ambiguous", candidate_ids=targets, target_ids=[])
            continue
        owner = blocks.get(ref["paragraph_id"])
        if (
            ref.get("status") != "resolved"
            or len(targets) != 1
            or targets[0] not in objects
            or owner is None
        ):
            continue
        if owner["plain_text"][ref["start"] : ref["end"]] != ref["mention"]:
            raise ValueError(f'Reference offsets disagree with {owner["id"]}')
        owner["visual_links"].append(ref)
        target = blocks[targets[0]]
        if owner["id"] not in target["paragraph_links"]:
            target["paragraph_links"].append(owner["id"])
            objects[targets[0]]["paragraphs"].append(owner["id"])
    document["summary"]["resolved_references"] = sum(
        r.get("status") == "resolved" for r in document["references"]
    )
    document["summary"]["ambiguous_references"] = sum(
        r.get("status") == "ambiguous" for r in document["references"]
    )


def build(folder, document_id, tokenizer, size, overlap):
    if size < 32 or not 0 <= overlap < size:
        raise ValueError(
            "structured_chunk_tokens must be >= 32 and 0 <= structured_overlap_tokens < structured_chunk_tokens"
        )
    document = json.loads((folder / "document.json").read_text())
    markdown = document["source"].get("format") == "markdown"
    if document["run"]["status"] != "complete":
        raise ValueError("MinerU output is incomplete")
    blocks = {b["id"]: b for b in document["blocks"]}
    if len(blocks) != len(document["blocks"]):
        raise ValueError("Duplicate MinerU block IDs")
    if markdown:
        for block in blocks.values():
            if block["end_offset"] - block["start_offset"] != len(block["plain_text"]):
                raise ValueError(f"Markdown source range disagrees with block {block['id']}")
    grids = {
        t["block_id"]: t["grid"] for t in json.loads((folder / "tables/index.json").read_text())
    }
    objects = {key: project(b, grids, folder, markdown=markdown)
               for key, b in blocks.items() if b["type"] in VISUAL}
    normalize_references(document, blocks, objects)
    source_hash = document["source"]["sha256"]
    records = []

    @lru_cache(maxsize=None)
    def line_starts(block_id):
        return [m.end() for m in NEWLINE.finditer(blocks[block_id]["plain_text"])]

    def source_range(block, lo, hi):
        # Offsets are Unicode code points, ends exclusive. A newline belongs to
        # the preceding line; CRLF is one terminator of two source characters.
        ends = line_starts(block["id"])
        return dict(start_offset=block["start_offset"] + lo, end_offset=block["start_offset"] + hi,
                    start_line=block["start_line"] + bisect_right(ends, lo),
                    end_line=block["start_line"] + bisect_right(ends, max(lo, hi - 1)))

    @lru_cache(maxsize=4096)
    def offsets(text):
        return tokenizer.encode(text, add_special_tokens=False).offsets

    def count(text):
        return len(offsets(text))

    def clip(text, limit):
        encoded = offsets(text)
        return text if len(encoded) <= limit else text[: encoded[limit - 1][1]] if limit else ""

    def ranges(text, capacity, references=(), *, preserve_lines=False):
        # Encoding every remaining suffix of a long code listing would retain
        # quadratic-sized offset arrays. Index its source positions once instead.
        token_ends = [end for _, end in offsets(text)] if markdown else None
        start = 0
        while start < len(text):
            while not markdown and start < len(text) and text[start].isspace():
                start += 1
            if start == len(text):
                break
            if token_ends is None:
                remaining = text[start:]
                if count(remaining) <= capacity:
                    yield start, len(text)
                    break
                hard_end = start + len(clip(remaining, capacity))
            else:
                last = bisect_right(token_ends, start) + capacity
                hard_end = token_ends[last - 1] if last < len(token_ends) else len(text)
                remaining = text[start:hard_end]
                # Context-dependent tokenization can change at a new left boundary.
                hard_end = start + len(clip(remaining, capacity))
                if hard_end == len(text):
                    yield start, hard_end
                    break
            # Move a token cut before a citation. The period in "Fig. 8"
            # must not be used as a sentence boundary either.
            cut = min(
                (ref["start"] for ref in references if start < ref["start"] < hard_end < ref["end"]),
                default=hard_end,
            )
            limit = cut - start
            boundary = NEWLINE if preserve_lines else SENTENCE_BREAK
            ends = []
            for match in boundary.finditer(remaining, 0, limit):
                split = match.end() if preserve_lines else match.start()
                if split >= max(1, limit // 3) and not any(
                    ref["start"] < start + split < ref["end"] for ref in references
                ):
                    ends.append(split)
            end = start + (ends[-1] if ends else limit)
            if markdown and end > start + 1 and text[end-1:end+1] == "\r\n":
                end -= 1
            if end <= start:
                raise ValueError("Tokenizer did not advance within the chunk budget")
            yield start, end
            start = end

    def add(text, section, kind, pages, linked, spans):
        if not text.strip() or count(text) > size:
            raise ValueError("Invalid structured chunk size")
        cid = f"{document_id}_{len(records):04d}_{hashlib.sha256(text.encode()).hexdigest()[:8]}"
        pages = sorted(set(pages))
        linked = list(dict.fromkeys(linked))
        record = dict(
            chunk_id=cid,
            document_id=document_id,
            text=text,
            metadata=dict(
                kind=kind,
                section=section,
                section_path=[section] if section else [],
                pages=pages,
                page=pages[0] if pages else None,
                objects=linked,
                spans=list(spans),
                source_ref=document_id,
                source_sha256=source_hash,
                chunk_index=len(records),
            ),
        )
        records.append(record)
        reverse_field = {"body": "paragraph_chunk_ids", "page": "page_chunk_ids",
                         "document": "document_chunk_ids"}[kind]
        for obj in linked:
            objects[obj][reverse_field].append(cid)
        return record

    def part(span):
        return blocks[span["block"]]["plain_text"][span["lo"] : span["hi"]]

    def carry(spans):
        if not overlap:
            return []
        last = dict(spans[-1], carry=True)
        fragment = part(last)
        if count(fragment) > overlap:
            stop = next(
                (
                    m.end()
                    for m in SENTENCE_BREAK.finditer(fragment)
                    if m.end() < len(fragment) and count(fragment[m.end() :]) <= overlap
                ),
                None,
            )
            if stop is None:
                return []
            last["lo"] += stop
        return [last]

    def section_chunks(title, sequence, heading):
        # Reserve room for content even when a smaller budget is requested.
        field_limit = min(48, (size - 5) // 4)
        prefix = clip(heading["plain_text"] if markdown and heading else title, field_limit)
        budget = size - count(prefix) - 5
        spans = []

        def render(group):
            if markdown:
                return "\n".join(([prefix] if prefix else []) + [part(s) for s in group])
            return join([prefix, *(part(s).strip() for s in group)])

        def emit(group):
            pages, linked, complete = [], [], []
            for span in group:
                b = blocks[span["block"]]
                if not markdown:
                    pages.extend(b.get("source_pages") or [b["page"]])
                for ref in b["visual_links"]:
                    if span["lo"] <= ref["start"] < span["hi"]:
                        oid = ref["target_ids"][0]
                        if ref["end"] <= span["hi"]:
                            linked.append(oid)
                            complete.append(oid)
                        elif not span["carry"]:
                            # Preserve ownership when even the citation itself exceeds
                            # the hard capacity; only complete mentions can add text.
                            linked.append(oid)
            text, inline_ids, inline_spans = append_inline_objects(
                render(group), dict.fromkeys(complete), objects, size, count, clip,
            )
            record = add(text, title, "body", pages, linked, group)
            meta = record["metadata"]
            meta.update(inline_objects=inline_ids, inline_spans=inline_spans)
            if markdown:
                cursor = len(prefix)
                mapped = []
                for span in group:
                    block = blocks[span["block"]]
                    raw = part(span)
                    if cursor:
                        cursor += 1
                    mapped.append(dict(span, **source_range(block, span["lo"], span["hi"]),
                                       chunk_lo=cursor, chunk_hi=cursor + len(raw)))
                    cursor += len(raw)
                meta.update(spans=mapped, section_path=list(blocks[group[0]["block"]]["section_path"]),
                            start_line=mapped[0]["start_line"], end_line=mapped[-1]["end_line"],
                            start_offset=mapped[0]["start_offset"], end_offset=mapped[-1]["end_offset"])
                if prefix and heading:
                    meta["heading_span"] = dict(block=heading["id"], **source_range(heading, 0, len(prefix)),
                                                chunk_lo=0, chunk_hi=len(prefix))
                locate_markdown_fields(inline_spans, objects, blocks, source_range)
            for oid in inline_ids:
                objects[oid]["inline_chunk_ids"].append(record["chunk_id"])

        def block_spans(block):
            for start, end in indexable_intervals(block, markdown):
                raw = block["plain_text"][start:end]
                if not raw.strip():
                    continue
                if markdown and count(join([prefix, raw])) <= size:
                    yield dict(block=block["id"], lo=start, hi=end, carry=False)
                    continue
                refs = block["visual_links"]
                if start or end < len(block["plain_text"]):
                    refs = [dict(r, start=r["start"]-start, end=r["end"]-start) for r in refs
                            if start <= r["start"] < r["end"] <= end]
                for lo, hi in ranges(raw, budget, refs,
                                     preserve_lines=markdown and block["type"] in {"code", "equation"}):
                    yield dict(block=block["id"], lo=start+lo, hi=start+hi, carry=False)

        for b in sequence:
            for span in block_spans(b):
                if spans and count(render([*spans, span])) > size:
                    emit(spans)
                    spans = carry(spans)
                    if spans and count(render([*spans, span])) > size:
                        spans = []
                spans.append(span)
        if spans:
            emit(spans)

    section, sequence, heading = "", [], None
    for b in blocks.values():
        if b["type"] in HEADINGS and b.get("plain_text", "").strip():
            section_chunks(section, sequence, heading)
            path = b.get("section_path") if markdown else None
            section, sequence, heading = (path[-1] if path else b["plain_text"].strip()), [], b
        elif b["type"] not in VISUAL | IGNORE and b.get("plain_text", "").strip():
            sequence.append(b)
    section_chunks(section, sequence, heading)
    page_count = document["source"]["pages"]
    if page_count < 1 and not markdown:
        raise ValueError("MinerU produced an empty document")
    mapped = {page for record in records for page in record["metadata"]["pages"]}
    title = next(
        (
            b["plain_text"]
            for b in blocks.values()
            if b["type"] == "doc_title" and b.get("plain_text", "").strip()
        ),
        "",
    )
    title = title or document["source"].get("filename") or document_id
    if markdown:
        first_heading = next((b for b in blocks.values() if b["type"] in HEADINGS), None)
        if first_heading and first_heading.get("section_path"):
            title = first_heading["section_path"][-1]
        if not records:
            locator = add(clip(title, size), "", "document", [], list(objects), [])
            meta = locator["metadata"]
            meta.update(locator_only=True, section_path=first_heading["section_path"] if first_heading else [])
            if first_heading:
                meta.update({k: first_heading[k] for k in SOURCE_COORDINATES})
            elif objects:
                first, last = next(iter(objects.values())), list(objects.values())[-1]
                meta.update(start_offset=first["start_offset"], end_offset=last["end_offset"],
                            start_line=first["start_line"], end_line=last["end_line"])
        for record in records:
            meta = record["metadata"]
            path = " > ".join(meta["section_path"])
            citation = f"{title} § {path}" if path and path != title else title
            if "start_line" in meta:
                citation += f" [lines {meta['start_line']}–{meta['end_line']}]"
            meta.update(format="markdown", source_format="markdown", citation=citation)
    preflight = {r["page"]: r["characters"] for r in document["run"].get("page_text_preflight", [])}
    fallbacks = []
    for page in range(1, page_count + 1):
        if page in mapped:
            continue
        from PIL import Image

        name = f"pages/page-{page:02d}.jpg"
        with Image.open(folder / name) as image:
            image.verify()
        page_objects = [oid for oid, obj in objects.items() if page in obj["pages"]]
        suffix = f"Page {page}"
        locator = join([clip(title, size - count(suffix) - 5), suffix])
        record = add(locator, "", "page", [page], page_objects, [])
        record["metadata"].update(locator_only=True, page_image=name)
        fallbacks.append(
            dict(
                page=page,
                reason="no_indexable_content_on_page",
                native_characters=preflight.get(page),
                objects=page_objects,
                chunk_id=record["chunk_id"],
                page_image=name,
            )
        )
    document["summary"]["locator_only_pages"] = fallbacks
    document["document_id"] = document_id
    for name, value in [
        ("document", document),
        ("objects", objects),
        ("references", document["references"]),
        ("summary", document["summary"]),
    ]:
        (folder / f"{name}.json").write_text(
            json.dumps(value, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    with (folder / "chunks.jsonl").open("w", encoding="utf-8") as out:
        for record in records:
            out.write(json.dumps(record, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("doc_id")
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--overlap", type=int)
    parser.add_argument("--tokenizer")
    parser.add_argument("--cache")
    args = parser.parse_args()
    build(
        args.folder,
        args.doc_id,
        load_tokenizer(args.tokenizer, args.cache),
        args.size,
        args.overlap if args.overlap is not None else (128 if args.size > 128 else 32),
    )
