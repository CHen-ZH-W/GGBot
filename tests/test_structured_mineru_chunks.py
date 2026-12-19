"""Source span, ambiguity and asset contracts of the MinerU document worker."""

import json
import re
from types import SimpleNamespace

import pytest

from ggbot.research.rag.structured_mineru.build_chunks import build


class Words:
    def encode(self, text, *, add_special_tokens):
        return SimpleNamespace(offsets=[m.span() for m in re.finditer(r"\S+", text)])


def fixture_document(folder):
    (folder / "tables").mkdir()
    (folder / "tables/index.json").write_text(
        json.dumps([{"block_id": "T", "grid": [["header A", "header B"], ["cat", "10.0"]]}])
    )
    (folder / "tables/T.html").write_text("<table><tr><td>10.0</td></tr></table>")
    text = (
        "Compare Table 1, Figure 1 and Fig. 2. After this sentence comes the evidence about anomalies. "
        + "original text " * 40
    )

    def reference(label, targets):
        start = text.index(label)
        return dict(
            paragraph_id="P",
            target_ids=targets,
            start=start,
            end=start + len(label),
            mention=label,
            status="resolved",
        )

    references = [
        reference("Table 1", ["T"]),
        reference("Figure 1", ["F", "F2"]),
        reference("Fig. 2", ["F3"]),
    ]
    blocks = [
        dict(id="H", type="paragraph_title", plain_text="Results", page=1),
        dict(
            id="P",
            type="text",
            plain_text=text,
            page=1,
            source_pages=[1, 2],
            visual_links=references,
        ),
        dict(
            id="T",
            type="table",
            plain_text="data",
            caption_text="Table 1. Average scores by category.",
            paper_label="table:1",
            table_html="tables/T.html",
            page=2,
        ),
        dict(id="F", type="image", caption_text="Figure 1 first", page=1),
        dict(id="F2", type="image", caption_text="Figure 1 later", page=2),
        dict(
            id="F3",
            type="image",
            paper_label="figure:2",
            page=2,
            caption_text="Fig. 2. Distribution of scores.",
            analysis={"generated_description": "Dark points mark the anomaly."},
        ),
        dict(id="U", type="image", page=1, caption_text="Unreferenced calibration plot."),
    ]
    document = dict(
        source=dict(sha256="a" * 64, pages=2),
        run=dict(status="complete"),
        references=references,
        blocks=blocks,
        summary={},
    )
    (folder / "document.json").write_text(json.dumps(document))
    return text


def read_chunks(folder):
    return [json.loads(s) for s in (folder / "chunks.jsonl").read_text().splitlines()]


def check_inline_sources(chunk, objects):
    meta = chunk["metadata"]
    assert list(dict.fromkeys(s["object"] for s in meta["inline_spans"])) == meta["inline_objects"]
    for span in meta["inline_spans"]:
        obj = objects[span["object"]]
        field = obj[span["field"]]
        source = field[span["index"]] if isinstance(field, list) else field
        assert span["object"] in meta["objects"] and span["pages"] == obj["pages"]
        assert 0 <= span["source_lo"] < span["source_hi"] <= len(source)
        assert (
            chunk["text"][span["lo"] : span["hi"]] == source[span["source_lo"] : span["source_hi"]]
        )


@pytest.mark.parametrize(("size", "overlap"), [(32, 4), (512, 128)])
def test_source_spans_and_unique_edges_survive_chunking(tmp_path, size, overlap):
    original = fixture_document(tmp_path)
    build(tmp_path, "study", Words(), size, overlap)
    document = json.loads((tmp_path / "document.json").read_text())
    objects = json.loads((tmp_path / "objects.json").read_text())
    chunks = read_chunks(tmp_path)
    assert all(
        len(Words().encode(c["text"], add_special_tokens=False).offsets) <= size for c in chunks
    )
    assert all(c["chunk_id"].startswith("study_") and c["document_id"] == "study" for c in chunks)
    assert (
        document["references"][1]["status"] == "ambiguous"
        and not document["references"][1]["target_ids"]
    )
    assert document["references"][1]["candidate_ids"] == ["F", "F2"]
    assert objects["T"]["paragraphs"] == ["P"] and len(objects["T"]["paragraph_chunk_ids"]) == 1
    assert not objects["F"]["paragraphs"] and not objects["F2"]["paragraphs"]
    assert objects["T"]["headers"] == ["header A | header B"] and objects["T"]["rows"] == [
        "cat | 10.0"
    ]
    assert all(c["metadata"]["kind"] == "body" for c in chunks)
    assert all(not obj["paragraph_chunk_ids"] for obj in (objects["F"], objects["F2"]))
    assert objects["U"]["caption"] == "Unreferenced calibration plot."
    assert not objects["U"]["paragraphs"] and not objects["U"]["inline_chunk_ids"]
    assert (tmp_path / objects["T"]["assets"][0]).read_text().startswith("<table>")
    assert objects["F3"]["paragraphs"] == ["P"]
    for chunk in chunks:
        m = chunk["metadata"]
        assert m["source_sha256"] == document["source"]["sha256"]
        assert m["pages"] == [1, 2]
        for part in m["spans"]:
            assert original[part["lo"] : part["hi"]].strip() in chunk["text"]
        assert set(m["objects"]) <= {"T", "F3"}
        assert "Figure 1 first" not in chunk["text"] and "Figure 1 later" not in chunk["text"]
        assert objects["U"]["caption"] not in chunk["text"]
        check_inline_sources(chunk, objects)
    if size == 512:
        (body,) = chunks
        assert body["text"].startswith("Results\n" + original.strip())
        assert body["metadata"]["inline_objects"] == ["T", "F3"]
        for value in (
            objects["T"]["caption"],
            *objects["T"]["headers"],
            *objects["T"]["rows"],
            objects["F3"]["caption"],
            *objects["F3"]["rows"],
        ):
            assert value in body["text"]
        for oid in ("T", "F3"):
            assert objects[oid]["inline_chunk_ids"] == [body["chunk_id"]]


def test_rejects_asset_outside_the_artifact_directory(tmp_path):
    fixture_document(tmp_path)
    doc = json.loads((tmp_path / "document.json").read_text())
    doc["blocks"][2]["table_html"] = "../external.html"
    (tmp_path / "document.json").write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="Invalid table_html"):
        build(tmp_path, "paper", Words(), 256, 32)


@pytest.mark.parametrize("caption", ["", "Fig. 8. Unreferenced saliency map."])
def test_unmapped_visual_page_gets_a_locator_without_a_fabricated_caption(tmp_path, caption):
    from PIL import Image

    fixture_document(tmp_path)
    path = tmp_path / "document.json"
    document = json.loads(path.read_text())
    document["source"].update(pages=3, filename="Original.pdf")
    document["run"]["page_text_preflight"] = [{"page": 3, "characters": 0}]
    document["blocks"].append(dict(id="opaque", type="image", page=3, caption_text=caption))
    path.write_text(json.dumps(document))
    (tmp_path / "pages").mkdir()
    Image.new("RGB", (100, 100), "white").save(tmp_path / "pages/page-03.jpg")
    build(tmp_path, "paper", Words(), 32, 4)
    records = [json.loads(s) for s in (tmp_path / "chunks.jsonl").read_text().splitlines()]
    (fallback,) = [r for r in records if r["metadata"]["kind"] == "page"]
    assert fallback["text"] == "Original.pdf\nPage 3"
    assert fallback["metadata"]["pages"] == [3] and fallback["metadata"]["objects"] == ["opaque"]
    assert fallback["metadata"]["locator_only"] and not fallback["metadata"]["spans"]
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["locator_only_pages"][0]["native_characters"] == 0
    obj = json.loads((tmp_path / "objects.json").read_text())["opaque"]
    assert obj["page_chunk_ids"] == [fallback["chunk_id"]] and obj["paragraph_chunk_ids"] == []
    assert obj["caption"] == caption
    assert not any(r["metadata"]["kind"] == "object" for r in records)
    assert all("Unreferenced saliency map" not in r["text"] for r in records)


def test_export_accepts_omitted_middle_blocks_for_empty_page(tmp_path, monkeypatch):
    pytest.importorskip("bs4")
    pytest.importorskip("markdown_it")
    from ggbot.research.rag.structured_mineru import export_selected_result as exporter

    for folder in ["audit", "tables"]:
        (tmp_path / folder).mkdir()
    inputs = {
        "middle_json.json": {"pages": [{"page_idx": 0}]},
        "structured_content.json": {"pages": [{"page_idx": 0, "blocks": []}]},
        "run.json": {"source_sha256": "c" * 64, "source_page_count": 1},
        "audit/regions.json": [],
    }
    for name, value in inputs.items():
        (tmp_path / name).write_text(json.dumps(value))
    monkeypatch.setattr(exporter, "assemble_document_blocks", lambda middle, blocks: blocks)
    result = exporter.export_result(tmp_path)
    assert result["pages"] == [{"page_idx": 0}]
    assert result["summary"]["blocks"] == 0


def write_input(folder, blocks, references=(), tables=()):
    (folder / "tables").mkdir()
    (folder / "tables/index.json").write_text(json.dumps(tables))
    (folder / "document.json").write_text(
        json.dumps(
            {
                "run": {"status": "complete"},
                "source": {"sha256": "c" * 64, "pages": 1},
                "blocks": blocks,
                "references": references,
                "summary": {},
            }
        )
    )


def test_512_128_packs_whole_paragraphs_and_carries_only_native_text_within_a_section(tmp_path):
    def block(key, text, kind="text"):
        return dict(id=key, type=kind, plain_text=text, page=1)

    intro = " ".join(f"intro{i}" for i in range(325))
    shared = "See Fig. 2. " + " ".join(f"shared{i}" for i in range(97))
    following = " ".join(f"result{i}" for i in range(175))
    formula = r"\mathcal{L} = \lambda_1 L_t + \lambda_2 L_{full}"
    caption = "Fig. 2. Error distribution across detectors."
    write_input(
        tmp_path,
        [
            block("H1", "Measurements", "paragraph_title"),
            block("P1", intro),
            block("P2", shared),
            block("P3", following),
            dict(id="F", type="chart", caption_text=caption, page=1),
            block("H2", "Objective", "paragraph_title"),
            block("Q", formula, "equation"),
        ],
        references=[
            dict(
                paragraph_id="P2",
                status="resolved",
                target_ids=["F"],
                start=shared.index("Fig. 2"),
                end=shared.index("Fig. 2") + len("Fig. 2"),
                mention="Fig. 2",
            )
        ],
    )
    build(tmp_path, "p", Words(), 512, 128)

    first, second, third = read_chunks(tmp_path)
    assert [r["metadata"]["section"] for r in (first, second, third)] == [
        "Measurements",
        "Measurements",
        "Objective",
    ]
    assert first["text"].startswith(f"Measurements\n{intro}\n{shared}")
    assert second["text"].startswith(f"Measurements\n{shared}\n{following}")
    assert third["text"] == "Objective\n" + formula
    assert [r["text"].count(caption) for r in (first, second, third)] == [1, 1, 0]
    bodies = {"P1": intro, "P2": shared, "P3": following, "Q": formula}
    for row, layout in [
        (first, [("P1", False), ("P2", False)]),
        (second, [("P2", True), ("P3", False)]),
        (third, [("Q", False)]),
    ]:
        spans = row["metadata"]["spans"]
        assert [(s["block"], s["carry"]) for s in spans] == layout
        assert all((s["lo"], s["hi"]) == (0, len(bodies[s["block"]])) for s in spans)
        assert sum(len(bodies[s["block"]].split()) for s in spans if s["carry"]) <= 128
        assert len(row["text"].split()) <= 512


@pytest.mark.parametrize("size,overlap", [(32, 4), (512, 128)])
def test_large_table_is_available_in_full_even_if_only_some_rows_or_no_text_fit(
    tmp_path, size, overlap
):
    p1 = " ".join(f"background{i}" for i in range(15))
    p2 = "See Table 1 " + " ".join(f"result{i}" for i in range(14))
    rows = [[f"trial-{i:03}", f"{i}.125"] for i in range(275)]
    grid = [["Experiment group", "Mean score"], *rows]
    table = dict(
        id="T",
        type="table",
        page=1,
        caption_text="Table 1. Results by experiment.",
        paper_label="table:1",
        table_html="tables/T.html",
    )
    write_input(
        tmp_path,
        [
            dict(id="A", type="text", plain_text=p1, page=1),
            dict(id="B", type="text", plain_text=p2, page=1),
            table,
        ],
        references=[
            dict(
                paragraph_id="B",
                status="resolved",
                target_ids=["T"],
                start=4,
                end=11,
                mention="Table 1",
            )
        ],
        tables=[{"block_id": "T", "grid": grid}],
    )
    html = (
        "<table>"
        + "".join("<tr><td>" + "</td><td>".join(row) + "</td></tr>" for row in grid)
        + "</table>"
    )
    (tmp_path / "tables/T.html").write_text(html)
    build(tmp_path, "p", Words(), size, overlap)

    (record,) = read_chunks(tmp_path)
    objects = json.loads((tmp_path / "objects.json").read_text())
    obj, meta = objects["T"], record["metadata"]
    assert record["text"].startswith(p1 + "\n" + p2)
    assert meta["kind"] == "body" and meta["objects"] == ["T"]
    assert obj["paragraphs"] == ["B"] and obj["paragraph_chunk_ids"] == [record["chunk_id"]]
    assert obj["rows"] == [" | ".join(r) for r in rows]
    assert (tmp_path / obj["assets"][0]).read_text() == html
    assert len(record["text"].split()) <= size
    check_inline_sources(record, objects)
    if size == 32:
        assert record["text"] == p1 + "\n" + p2
        assert (
            not meta["inline_spans"] and not meta["inline_objects"] and not obj["inline_chunk_ids"]
        )
    else:
        projected = [s for s in meta["inline_spans"] if s["field"] == "rows"]
        assert 0 < len(projected) < len(rows)
        assert any(s["field"] == "headers" for s in meta["inline_spans"])
        assert record["chunk_id"] in obj["inline_chunk_ids"]
        for span in projected:
            assert span["mode"] == "whole"
            assert record["text"][span["lo"] : span["hi"]] == obj["rows"][span["index"]]


@pytest.mark.parametrize(
    ("size", "overlap", "leading_words"),
    [
        (256, 32, 230),
        (256, 32, 249),
        (512, 128, 505),
    ],
)
def test_resolved_abbreviated_figure_reference_survives_long_paragraph_split(
    tmp_path, size, overlap, leading_words
):
    # The period in “Fig. 8” is inside the reference, even when a sentence-aware
    # splitter encounters it near the end of a chunk.
    text = "detail " * leading_words + "see Fig. 8 for the reported results " + "evidence " * 80
    start = text.index("Fig. 8")
    paragraph = dict(id="P", type="text", page=1, plain_text=text)
    figure = dict(id="F", type="image", page=1, caption_text="Fig. 8. Results")
    document = dict(
        source=dict(sha256="a" * 64, pages=1),
        run=dict(status="complete"),
        blocks=[paragraph, figure],
        summary={},
        references=[
            dict(
                paragraph_id="P",
                target_ids=["F"],
                status="resolved",
                mention="Fig. 8",
                start=start,
                end=start + len("Fig. 8"),
            )
        ],
    )
    (tmp_path / "document.json").write_text(json.dumps(document))
    (tmp_path / "tables").mkdir()
    (tmp_path / "tables/index.json").write_text("[]")

    tokenizer = Words()
    build(tmp_path, "study", tokenizer, size, overlap)
    chunks = [json.loads(line) for line in (tmp_path / "chunks.jsonl").read_text().splitlines()]
    body = [c for c in chunks if c["metadata"]["kind"] == "body"]
    assert len(body) > 1
    assert all(
        len(tokenizer.encode(c["text"], add_special_tokens=False).offsets) <= size for c in body
    )
    # Every original word and symbol is present once among the non-overlap spans.
    cursor = 0
    for chunk in body:
        for span in chunk["metadata"]["spans"]:
            if span["carry"]:
                continue
            assert cursor <= span["lo"] < span["hi"] and not text[cursor : span["lo"]].strip()
            assert text[span["lo"] : span["hi"]].strip() in chunk["text"]
            cursor = span["hi"]
    assert not text[cursor:].strip()
    linked = [c["chunk_id"] for c in body if "F" in c["metadata"]["objects"]]
    assert linked, "A unique source reference must still lead from a body chunk to its figure"
    assert all("Fig. 8" in c["text"] for c in body if c["chunk_id"] in linked)
    objects = json.loads((tmp_path / "objects.json").read_text())
    assert objects["F"]["paragraph_chunk_ids"] == linked
