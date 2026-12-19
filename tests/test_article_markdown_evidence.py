"""Exercise the public article capture representation through its Markdown parser."""

import json

from ggbot.research.papers.article_markdown import _html_to_markdown_document
from ggbot.research.rag.structured_markdown import parse_markdown


def convert(tmp_path, article):
    markdown = _html_to_markdown_document(
        "<html><body><article><h1>Measured results</h1>" + article + "</article></body></html>",
        source_url="https://example.org/lab/report", base_url="https://example.org/media/",
    )
    source = tmp_path / "article.md"
    source.write_text(markdown)
    dest = tmp_path / "parsed"
    dest.mkdir()
    document = parse_markdown(source, dest)
    return markdown, dest, document


def test_web_article_fragments_figcaptions_and_simple_table_survive_conversion(tmp_path):
    markdown, dest, doc = convert(tmp_path, """
        <p>Compare <a href="#diagram">pipeline</a> and <a href="#photo">frame</a>
        against the <a href="#readings">readings</a>. See <a href="appendix">external note</a>.</p>
        <figure id="diagram"><img id="photo" src="lab.png" alt="apparatus">
        <figcaption>Independent calibration run.</figcaption></figure>
        <table id="readings"><caption>Measured voltages</caption>
        <tr><th>Material</th><th>Voltage</th></tr><tr><td>Copper</td><td>1.25 V</td></tr></table>
    """)
    assert "[pipeline](#diagram)" in markdown and "[frame](#photo)" in markdown
    assert "[external note](https://example.org/media/appendix)" in markdown
    assert '| Material<a id="readings"></a> | Voltage |' in markdown and "| Copper | 1.25 V |" in markdown
    objects = {b["type"]: b for b in doc["blocks"] if b["type"] in {"image","table"}}
    image, table = objects["image"], objects["table"]
    assert image["original_url"] == "https://example.org/media/lab.png"
    assert image["alt"] == "apparatus" and image["caption_text"] == "Independent calibration run."
    assert table["caption_text"] == "Measured voltages"
    assert json.loads((dest / "tables/index.json").read_text())[0]["grid"] == [
        ["Material","Voltage"], ["Copper","1.25 V"],
    ]
    by_fragment = {r["target_label"]:r for r in doc["references"]}
    for key, obj in (("diagram",image), ("photo",image), ("readings",table)):
        assert by_fragment[key]["status"] == "resolved" and by_fragment[key]["target_ids"] == [obj["id"]]


def test_spanned_table_keeps_semantic_html_and_complete_cells(tmp_path):
    markdown, dest, doc = convert(tmp_path, """
        <p>Read the <a href="#rates">rate breakdown</a>.</p>
        <table id="rates" class="data" onclick="bad()"><caption>Rates by cohort</caption>
          <thead><tr><th rowspan="2">Cohort</th><th colspan="2">Rate</th></tr>
          <tr><th>Low</th><th>High</th></tr></thead>
          <tbody><tr><td rowspan="2">Control</td><td>1.25</td><td>2.50</td></tr>
          <tr><td>1.75</td><td>3.50</td></tr></tbody></table>
    """)
    assert '<table id="rates">' in markdown and "onclick" not in markdown
    (table,) = [b for b in doc["blocks"] if b["type"] == "table"]
    assert table["caption_text"] == "Rates by cohort" and table["headers_count"] == 2
    asset = (dest / table["table_html"]).read_text()
    assert '<th colspan="2">Rate</th>' in asset and '<td rowspan="2">Control</td>' in asset
    assert "<td>1.75</td><td>3.50</td>" in asset
    (reference,) = [r for r in doc["references"] if r["target_label"] == "rates"]
    assert reference["status"] == "resolved" and reference["target_ids"] == [table["id"]]


def test_duplicate_visual_fragment_keeps_candidates_without_choosing_one(tmp_path):
    _, _, doc = convert(tmp_path, """
        <p>Inspect the <a href="#duplicate">run</a> and <a href="#unknown">missing source</a>.</p>
        <figure id="duplicate"><img src="first.png" alt="First run"></figure>
        <figure id="duplicate"><img src="second.png" alt="Second run"></figure>
    """)
    images = {b["id"] for b in doc["blocks"] if b["type"] == "image"}
    references = {r["target_label"]: r for r in doc["references"]}
    duplicate = references["duplicate"]
    assert len(images) == 2 and duplicate["status"] == "ambiguous"
    assert set(duplicate["candidate_ids"]) == images and not duplicate["target_ids"]
    assert references["unknown"]["status"] == "unresolved" and not references["unknown"]["target_ids"]


def test_adjacent_simple_tables_keep_their_respective_fragment_and_caption(tmp_path):
    html = '<p>See <a href="#first">one</a> and <a href="#second">two</a>.</p>'
    for key, value in (("first","low"),("second","high")):
        html += (f'<table id="{key}"><caption>Statistics for {value}</caption>'
                 f'<tr><th>Level</th></tr><tr><td>{value}</td></tr></table>')
    md, _, doc = convert(tmp_path, html)
    assert md.count("| --- |") == 2
    objects = {b["id"]:b for b in doc["blocks"] if b["type"] == "table"}
    refs = {r["target_label"]:r for r in doc["references"]}
    for key, expected in (("first","low"),("second","high")):
        assert refs[key]["status"] == "resolved"
        obj = objects[refs[key]["target_ids"][0]]
        assert obj["caption_text"] == "Statistics for " + expected
