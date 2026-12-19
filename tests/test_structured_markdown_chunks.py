"""Source locations and packing invariants for the shared structured chunker."""

import hashlib
import json
import re
from types import SimpleNamespace

import pytest

from ggbot.research.rag.structured_mineru.build_chunks import build


class Words:
    def encode(self, text, *, add_special_tokens):
        return SimpleNamespace(offsets=[m.span() for m in re.finditer(r"\S+", text)])


def location(source, text):
    start = source.index(text)
    end = start + len(text)
    breaks = [m.end() for m in re.finditer(r"\r\n|\r|\n", source)]
    return dict(start_offset=start, end_offset=end,
                start_line=1 + sum(pos <= start for pos in breaks),
                end_line=1 + sum(pos < end for pos in breaks))


def block(source, key, kind, text, path, **fields):
    return dict(id=key, type=kind, plain_text=text, section_path=path,
                **location(source, text), **fields)


def run(folder, source, blocks, *, references=(), tables=(), size=64, overlap=8):
    (folder / "tables").mkdir()
    (folder / "tables/index.json").write_text(json.dumps(tables))
    document = dict(source={"format":"markdown", "filename":"paper.md", "pages":0,
                            "sha256":hashlib.sha256(source.encode()).hexdigest()},
                    run={"status":"complete"}, blocks=blocks, references=references, summary={})
    (folder / "document.json").write_text(json.dumps(document))
    build(folder, "paper", Words(), size, overlap)
    chunks = [json.loads(line) for line in (folder / "chunks.jsonl").read_text().splitlines()]
    return chunks, json.loads((folder / "objects.json").read_text())


def test_source_spans_and_visual_fields_on_nested_markdown(tmp_path):
    top, sub = "\ufeff# Result", "## 分类"
    paragraph = "See Table 1.\r\n  Café 与猫。"
    caption = "Table 1. Results by class."
    head, data = "| Label | Color |", "| Control | Blue |"
    table = "\r\n".join((caption, head, "|:--|:--|", data))
    image = "![unlinked](https://example.org/photo.png)"
    source = "\r\n\r\n".join((top, sub, paragraph, table, image))
    path = ["Result", "分类"]
    blocks = [
        block(source, "H", "doc_title", top, path[:1]), block(source, "S", "paragraph_title", sub, path),
        block(source, "P", "text", paragraph, path),
        block(source, "T", "table", table, path, caption_text=caption, headers_count=1, paper_label="table:1",
              source_fields={"caption":[location(source, caption)], "headers":[location(source, head)],
                             "rows":[location(source, data)]}),
        block(source, "F", "image", image, path, caption_text="unlinked", original_url="https://example.org/photo.png"),
    ]
    refs = [dict(paragraph_id="P", status="resolved", target_ids=["T"], start=4, end=11, mention="Table 1")]
    chunks, objects = run(tmp_path, source, blocks, references=refs,
                          tables=[{"block_id":"T", "grid":[["Label","Color"], ["Control","Blue"]]}])
    (chunk,) = chunks
    m = chunk["metadata"]
    assert m["kind"] == "body" and m["source_format"] == "markdown"
    assert m["section"] == "分类" and m["section_path"] == path
    assert m["pages"] == [] and m["page"] is None
    assert "分类" in m["citation"] and str(m["end_line"]) in m["citation"]
    assert m["objects"] == m["inline_objects"] == ["T"]
    assert objects["T"]["headers"] == ["Label | Color"] and objects["T"]["rows"] == ["Control | Blue"]
    for oid, raw in (("T", table), ("F", image)):
        obj = objects[oid]
        assert obj["section_path"] == path and obj["pages"] == []
        assert source[obj["start_offset"]:obj["end_offset"]] == raw
        assert obj["start_line"] == location(source, raw)["start_line"]
    assert objects["F"]["original_url"] == "https://example.org/photo.png"
    assert not objects["F"]["paragraph_chunk_ids"] and "unlinked" not in chunk["text"]
    for coords, raw in ((m["heading_span"], sub), (m["spans"][0], paragraph)):
        assert chunk["text"][coords["chunk_lo"]:coords["chunk_hi"]] == raw
        assert source[coords["start_offset"]:coords["end_offset"]] == raw
    for span in m["inline_spans"]:
        provenance = span["source_range"]
        raw = source[provenance["start_offset"]:provenance["end_offset"]]
        value = chunk["text"][span["lo"]:span["hi"]]
        if span["field"] == "caption":
            assert provenance["precision"] == "exact" and raw == value == caption
        else:
            assert provenance["precision"] == "field" and raw.strip("| ").strip() == value


def test_long_fences_and_equations_keep_every_source_character(tmp_path):
    code = "```python\r\n" + "\r\n".join("    print('行', 123)  # keep indentation" for _ in range(25)) + "\r\n```"
    formula = "$$\r\n" + "\r\n".join(r"  a_i \times b_j + c_k \leq \alpha" for _ in range(25)) + "\r\n$$"
    source = "# Tests\r\n\r\n" + code + "\r\n\r\n" + formula
    path = ["Tests"]
    blocks = [block(source, "H", "doc_title", "# Tests", path),
              block(source, "C", "code", code, path), block(source, "E", "equation", formula, path)]
    chunks, _ = run(tmp_path, source, blocks, size=32, overlap=4)
    for key, original in [("C", code), ("E", formula)]:
        recovered = []
        for chunk in chunks:
            assert len(chunk["text"].split()) <= 32
            for s in chunk["metadata"]["spans"]:
                if s["block"] != key:
                    continue
                text = chunk["text"][s["chunk_lo"]:s["chunk_hi"]]
                assert text == source[s["start_offset"]:s["end_offset"]] == original[s["lo"]:s["hi"]]
                assert s["start_line"] == source[:s["start_offset"]].count("\n") + 1
                assert s["end_line"] == source[:s["end_offset"]-1].count("\n") + 1
                if not s["carry"]:
                    recovered.append(text)
        assert len(recovered) > 1 and "".join(recovered) == original


def test_embedded_image_payload_does_not_consume_chunk_budget(tmp_path):
    payload = "data:image/png;base64," + "ABCD" * 1000
    raw = "Before ![study](" + payload + ") after the study."
    start = raw.index(payload)
    parent = block(raw, "P", "text", raw, [],
                   excluded_ranges=[dict(start=start, end=start + len(payload), reason="embedded_image_payload")])
    chunks, _ = run(tmp_path, raw, [parent], size=32, overlap=4)
    (chunk,) = chunks
    assert "Before ![study](" in chunk["text"] and ") after the study." in chunk["text"]
    assert "base64" not in chunk["text"] and "ABCD" not in chunk["text"]
    for span in chunk["metadata"]["spans"]:
        assert raw[span["start_offset"]:span["end_offset"]] == chunk["text"][span["chunk_lo"]:span["chunk_hi"]]


@pytest.mark.parametrize("has_heading,has_image", [(True, False), (False, True), (True, True)])
def test_markdown_with_only_titles_or_objects_has_a_document_locator(tmp_path, has_heading, has_image):
    title, image = "# Findings", "![an unmapped image](fig.png)"
    source = "\n".join(t for t,present in ((title,has_heading),(image,has_image)) if present)
    blocks = []
    if has_heading:
        blocks.append(block(source,"H","doc_title",title,["Findings"]))
    if has_image:
        blocks.append(block(source,"F","image",image,[],caption_text="an unmapped image"))
    (record,), objects = run(tmp_path, source, blocks)
    m = record["metadata"]
    assert m["kind"] == "document" and m["locator_only"] and m["pages"] == []
    assert record["text"] == ("Findings" if has_heading else "paper.md")
    assert m["objects"] == list(objects) and not m["spans"]
    if has_image:
        assert objects["F"]["document_chunk_ids"] == [record["chunk_id"]]
        assert not objects["F"]["paragraph_chunk_ids"] and not objects["F"]["page_chunk_ids"]
