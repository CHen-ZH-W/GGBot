import hashlib
import json
from pathlib import Path

import pytest

from ggbot.research.rag.structured_markdown import parse_markdown


def parse(folder: Path, text: str, **kwargs):
    source = folder / "source.md"
    source.write_bytes(text.encode())
    result = folder / "parsed"
    result.mkdir()
    doc = parse_markdown(source, result, **kwargs)
    assert json.loads((result / "document.json").read_text()) == doc
    assert doc["source"]["sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    assert doc["source"]["format"] == "markdown" and doc["source"]["pages"] == 0
    assert doc["run"]["status"] == "complete"
    by_id = {b["id"]: b for b in doc["blocks"]}
    assert len(by_id) == len(doc["blocks"])
    for item in doc["blocks"]:
        assert text[item["start_offset"] : item["end_offset"]] == item["plain_text"]
    for ref in doc["references"]:
        owner = by_id[ref["paragraph_id"]]
        assert owner["plain_text"][ref["start"] : ref["end"]] == ref["mention"]
        assert all(by_id[target]["type"] in ("image", "table") for target in ref["target_ids"])
    return doc, result


@pytest.mark.parametrize("eol", ["\n", "\r\n", "\r"])
def test_source_positions_and_sections(tmp_path, eol):
    text = eol.join(
        [
            "\ufeff# 🔬 Reproducibility",
            "",
            "概览 *emphasis* 😀。",
            "",
            "Results",
            "-------",
            "",
            "> - 第一行",
            ">   第二行",
            "",
            "```python",
            "print('Figure 3')",
            "```",
            "",
            "$$",
            r"x = \frac{1}{2}",
            "$$",
            "",
            "![Figure 3: Curve](plot.png)",
            "",
        ]
    )
    doc, _ = parse(tmp_path, text)
    blocks = doc["blocks"]
    assert [b["type"] for b in blocks] == [
        "doc_title",
        "text",
        "paragraph_title",
        "text",
        "code",
        "equation",
        "image",
    ]
    assert blocks[0]["plain_text"].startswith("\ufeff#")
    assert blocks[2]["section_path"] == ["🔬 Reproducibility", "Results"]
    assert blocks[3]["plain_text"] == f"> - 第一行{eol}>   第二行"
    assert (blocks[3]["start_line"], blocks[3]["end_line"]) == (8, 9)
    assert blocks[4]["plain_text"].startswith("```python")
    assert doc["references"] == []


def test_image_body_edges_and_true_anchors(tmp_path):
    text = (
        "参见图1、表 2 和 [测量结果][results]。Inline ![small][pic]; "
        "`Figure 1`, $x_{Table 2}$ and [elsewhere](https://example.org/Figure1).\n\n"
        "<a id='fig:diagram'></a>\n![图1 流程](missing.png)\n\n"
        "Table 2: 测量 {#scores}\n\n"
        "| Model | Metric |\n| --- | --- |\n| A | 0.95 |\n\n"
        "Standalone [diagram](#fig:diagram) & @fig:diagram.\n\n"
        "[results]: #scores\n[pic]: https://example.org/small.png\n"
    )
    doc, _ = parse(tmp_path, text)
    objs = {b["id"]: b for b in doc["blocks"] if b["type"] in {"image", "table"}}
    edges = [(r["mention"], objs[r["target_ids"][0]].get("paper_label")) for r in doc["references"]]
    assert edges == [
        ("图1", "figure:1"),
        ("表 2", "table:2"),
        ("[测量结果][results]", "table:2"),
        ("![small][pic]", None),
        ("[diagram](#fig:diagram)", "figure:1"),
        ("@fig:diagram", "figure:1"),
    ]
    table = next(b for b in objs.values() if b["type"] == "table")
    cap = table["source_fields"]["caption"][0]
    assert text[cap["start_offset"] : cap["end_offset"]] == "Table 2: 测量"
    assert "image_source" not in next(b for b in objs.values() if b.get("alt") == "small")
    assert sum(b["type"] == "text" for b in doc["blocks"]) == 2


def test_unreferenced_ambiguous_code_and_broken_images(tmp_path):
    text = (
        "See Fig. 1 and Table 8. `![ignored](ghost.jpg)` plus "
        "$![math](ignored.png)$ and broken ![no](.\n\n"
        "![Figure 1: X](a.png)\n\n"
        "![Figure 1: Y](b.png)\n\n"
        "![Unnumbered](c.png)\n\n"
        "```md\nTable 8 and ![Fake](z.png)\n```\n"
    )
    doc, _ = parse(tmp_path, text)
    assert [(r["mention"], r["status"], r["target_ids"]) for r in doc["references"]] == [
        ("Fig. 1", "ambiguous", []),
        ("Table 8", "unresolved", []),
    ]
    assert len(doc["references"][0]["candidate_ids"]) == 2
    assert sum(b["type"] == "image" for b in doc["blocks"]) == 3


def test_original_table_rows_cells_and_assets(tmp_path):
    text = (
        r"| Method | Value |"
        + "\r\n| --- | --- |\r\n"
        + r"| a\|b | **0.010** | trailing |"
        + "\r\n"
        + "| long | <script> |\r\n"
    )
    doc, folder = parse(tmp_path, text)
    (table,) = doc["blocks"]
    grid = json.loads((folder / "tables/index.json").read_text())[0]["grid"]
    assert grid == [["Method", "Value"], ["a|b", "0.010", "trailing"], ["long", ""]]
    assert table["headers_count"] == 1
    (header,) = table["source_fields"]["headers"]
    assert text[header["start_offset"] : header["end_offset"]] == "| Method | Value |"
    row = table["source_fields"]["rows"][0]
    assert text[row["start_offset"] : row["end_offset"]] == r"| a\|b | **0.010** | trailing |"
    html = (folder / table["table_html"]).read_text()
    assert "<td>0.010</td>" in html and "<script>" not in html


def test_html_table_caption_and_safe_cells(tmp_path):
    text = (
        "参阅[实验表](#analysis)。\n\n"
        '<table id="analysis"><caption>表1：结果</caption>\n'
        '<tr><th colspan="2">A</th></tr>\n'
        "<tr><td>名</td><td>3<script>alert(1)</script></td></tr></table>\n"
        "<table><tr><td>Second table</td></tr></table>\n"
    )
    doc, folder = parse(tmp_path, text)
    table, second = [b for b in doc["blocks"] if b["type"] == "table"]
    assert "Second table" in second["plain_text"]
    assert table["caption_text"] == "表1：结果"
    assert doc["references"][0]["target_ids"] == [table["id"]]
    assert json.loads((folder / "tables/index.json").read_text())[0]["grid"] == [["A"], ["名", "3"]]
    html = (folder / table["table_html"]).read_text()
    assert 'colspan="2"' in html and "alert" not in html and "script" not in html


def test_only_registered_assets_and_exact_caption_path(tmp_path):
    # Versioned article bundle simulates the managed source supplied by ingest.
    managed = tmp_path / ("web-" + "0" * 32)
    (managed / "assets").mkdir(parents=True)
    accepted = managed / "assets/001.png"
    accepted.write_bytes(b"\x89PNG\r\n\x1a\nfixture")
    original = managed / "article.md"
    text = "![one](assets/001.png)\n\n![two](../001.png)\n\n![three](https://example.org/img.png)\n"
    original.write_text(text)
    (managed / "manifest.json").write_text('{"assets":[]}')
    doc, folder = parse(
        tmp_path,
        text,
        original=original,
        captions=[
            {"path": str(accepted), "caption": "The axis is measured in ms."},
            {"path": str(tmp_path / "001.png"), "caption": "Incorrect image."},
        ],
    )
    first, second, third = doc["blocks"]
    assert doc["source"]["filename"] == "article.md"
    assert (folder / first["image_source"]).read_bytes() == accepted.read_bytes()
    assert first["analysis"]["generated_description"] == "The axis is measured in ms."
    assert "image_source" not in second and "image_source" not in third
    assert second["original_url"] == "../001.png"
    assert third["original_url"].startswith("https://")
    assert "analysis" not in second and "analysis" not in third


@pytest.mark.parametrize("text", ["", "  \r\n\t", "\ufeff\t\r"])
def test_empty_document_is_rejected(tmp_path, text):
    with pytest.raises(ValueError, match="empty Markdown"):
        parse(tmp_path, text)


def test_front_matter_and_unclosed_math_keep_source_ranges(tmp_path):
    text = (
        "\ufeff---\r\ntitle: Figure 1\r\nkeywords: [a, b]\r\n---\r\n\r\n"
        "# Paper\r\n\r\n$$\r\nx = 2\r\n\r\n## Results\r\n\r\n本文。"
    )
    doc, _ = parse(tmp_path, text)
    front = doc["source"]["front_matter"]
    assert text[front["start_offset"] : front["end_offset"]] == front["plain_text"]
    assert (front["start_line"], front["end_line"]) == (1, 4)
    assert doc["blocks"][0]["section_path"] == ["Paper"]
    assert doc["blocks"][1]["plain_text"] == "$$\r\nx = 2"
    assert (doc["blocks"][1]["start_line"], doc["blocks"][1]["end_line"]) == (8, 9)
    assert doc["blocks"][-1]["section_path"] == ["Paper", "Results"]
    assert doc["references"] == []


@pytest.mark.parametrize(
    ("caption", "body"),
    [
        ("表 1 各组数据", "表 1 显示了三组的精确率。"),
        ("Table 1 Results by group", "Table 1 shows the study population."),
    ],
)
def test_untagged_nominal_caption_and_adjacent_prose(tmp_path, caption, body):
    text = f"{caption}\n\n| Group | N |\n| --- | --- |\n| A | 20 |\n\n{body}\n"
    doc, _ = parse(tmp_path, text)
    table, prose = doc["blocks"]
    assert table["caption_text"] == caption and table["paper_label"] == "table:1"
    assert prose["plain_text"] == body
    assert doc["references"][0]["target_ids"] == [table["id"]]


def test_explicit_captions_without_numbers_and_ambiguity(tmp_path):
    text = (
        "[Chart](#curve) / [Data](#measurements)\n\n"
        '<figure id="curve">\n\n![Short alt](assets/001.png)\n\n'
        "<figcaption>\n\n*Detailed overview of validation.*\n\n</figcaption>\n\n</figure>\n\n"
        "Table: Observed speeds {#measurements}\n\n| X | Time |\n| --- | --- |\n| A | 0.9 |\n\n"
        "Table 2 might need revision.\n"
    )
    doc, _ = parse(tmp_path, text)
    body, image, table, last = doc["blocks"]
    assert body["type"] == "text"
    assert (
        image["caption_text"] == "Detailed overview of validation." and image["alt"] == "Short alt"
    )
    assert table["caption_text"] == "Observed speeds"
    assert [r["target_ids"] for r in doc["references"]] == [[image["id"]], [table["id"]], []]
    assert last["plain_text"] == "Table 2 might need revision."


def test_data_uri_is_an_asset_and_large_payload_has_no_text_owner(tmp_path):
    import base64

    pixels = b"\x89PNG\r\n\x1a\n" + b"x" * 5000
    payload = "data:image/png;base64," + base64.b64encode(pixels).decode()
    text = (
        f"图 1 是结果。\n\n![图 1: Results]({payload})\n\n"
        f"Another inline ![view]({payload}) supports the same conclusion.\n\n"
        "![broken](data:image/png;base64,broken)\n"
    )
    doc, folder = parse(tmp_path, text)
    intro, standalone, inline, inline_image, broken = doc["blocks"]
    assert intro["type"] == "text" and standalone["type"] == "image"
    assert standalone["image_source"] == inline_image["image_source"]
    assert (folder / standalone["image_source"]).read_bytes() == pixels
    assert "image_source" not in broken
    assert doc["references"][0]["target_ids"] == [standalone["id"]]
    assert doc["references"][1]["mention"] == "![view]"
    assert doc["references"][1]["target_ids"] == [inline_image["id"]]
    (omitted,) = inline["excluded_ranges"]
    assert inline["plain_text"][omitted["start"] : omitted["end"]] == payload


def test_adjacent_tables_anchor_disambiguates_caption(tmp_path):
    text = (
        "See [second](#b), and Tables 1 and 2.\n\n"
        "Table: Table 1: First {#a}\n\n"
        '| <a id="a"></a> Setting | Value |\n| --- | --- |\n| Old | 33 |\n\n'
        "Table: Table 2: Second {#b}\n\n"
        '| <a id="b"></a> Setting | Value |\n| --- | --- |\n| New | 41 |\n'
    )
    doc, _ = parse(tmp_path, text)
    _, first, second = doc["blocks"]
    assert first["caption_text"] == "Table 1: First"
    assert second["caption_text"] == "Table 2: Second"
    assert [r["target_ids"] for r in doc["references"]] == [
        [second["id"]],
        [first["id"]],
        [second["id"]],
    ]
    assert [r["mention"] for r in doc["references"]] == [
        "[second](#b)",
        "Tables 1 and 2",
        "Tables 1 and 2",
    ]
