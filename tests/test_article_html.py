"""MinerU HTML capture, source binding, and offline publication."""

import hashlib
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from ggbot.config import ToolConfig
from ggbot.research.papers import article_html, sources
from ggbot.research.papers.article_download import download_result
from ggbot.research.papers.ingest import ingest_paper
from ggbot.research.papers.store import PaperStore
from ggbot.research.rag.client import RAGClient
from ggbot.research.rag.processing_runtime import processing_python
from ggbot.research.rag.structured_markdown import parse_markdown
from ggbot.tools.base import ToolContext
from ggbot.tools.loader import load_builtin_tools
from tests.test_article_download import SITE, SVG, mock_site

BLOG = """<html><head><title>Site title</title><base href="/media/"></head><body>
<nav>Menu noise</nav><header><h1>Lab home</h1></header>
<article class="blog-content"><h1 class="[&>a]:hidden">Cache study</h1><h2>Results</h2>
<div class="not-prose"><img src="/avatars/author.png"></div>
<p>See <a href="#rates">the measurements</a>, <a href="#flow">the flow</a>
and <a href="#chart">the chart</a>. Read <a href="notes">more</a>.</p>
<div role="table" id="rates">
<div role="row"><div role="columnheader">Method</div><div role="columnheader">Latency</div></div>
<div role="row"><div role="cell">ZephyrCache</div><div role="cell">37.8 ms</div></div>
</div>
<div class="carousel-panel" aria-hidden="true"><figure id="flow">
<img id="chart" src="placeholder.jpg" data-src="chart.svg" alt="plot">
<figcaption>Cache pipeline</figcaption></figure></div>
<pre><code class="language-python"><span class="hljs-comment"># keep this</span>
if x &lt; 3:
    return x</code></pre>
<table id="grouped"><caption>Grouped values</caption>
<tr><th rowspan="2">Name</th><th colspan="2">Score</th></tr>
<tr><th>A</th><th>B</th></tr><tr><td>Test</td><td>2</td><td>3</td></tr></table>
<math display="block"><mrow><mi>v</mi><mo>=</mo><msup><mi>t</mi><mn>2</mn></msup></mrow></math>
<p>$$x+y$$</p><p>End of report.</p></article><footer>Footer noise</footer></body></html>"""


def _pages():
    return {
        "/report": (200, {"content-type": "text/html"}, BLOG),
        "/media/chart.svg": (200, {"content-type": "image/svg+xml"}, SVG),
        "/avatars/author.png": (200, {"content-type": "image/svg+xml"}, SVG),
    }


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _require_mineru():
    probe = subprocess.run(
        [processing_python(None), "-B", "-c",
         "from importlib.util import find_spec; raise SystemExit(find_spec('mineru') is None)"],
        check=False,
    )
    if probe.returncode:
        pytest.skip("Install the optional document worker to exercise the real HTML parser")


def test_projection_preserves_rows_and_sanitizes_table_without_worker(tmp_path):
    url = SITE + "/latency-report"
    table = {
        "index": 1, "type": "table", "anchor": "rates", "caption": "Latency",
        "content": (
            '<table onclick="bad()"><tr><th>Value</th></tr>'
            '<tr><td>1.5<script>ignored()</script></td></tr></table>'
        ),
    }
    result = {"version": "fixture", "blocks": [
        {"index": 0, "type": "text", "content": "Use [these results](#rates)."}, table,
    ]}
    text, info = article_html.project_article(result, url, url)
    assert text.startswith("# latency report\n") and "onclick" not in text and "ignored" not in text
    source = tmp_path / "capture.md"
    source.write_text(text)
    document = parse_markdown(source, tmp_path)
    (ref,) = document["references"]
    assert ref["status"] == "resolved"
    block = next(b for b in document["blocks"] if b["type"] == "table")
    assert ref["target_ids"] == [block["id"]]
    assert info["blocks"][-1]["start_line"] == block["start_line"]
    assert _read(tmp_path / "tables/index.json")[0]["grid"] == [["Value"], ["1.5"]]


@pytest.mark.asyncio
async def test_loading_shell_cannot_be_published_as_an_article(tmp_path, monkeypatch):
    page = "<html><h1>Demo</h1><p>Loading...</p><script>renderArticle()</script></html>"
    mock_site(monkeypatch, {"/app": (200, {"content-type": "text/html"}, page)})
    research = SimpleNamespace(document_processing_python=str(tmp_path / "missing-python"))
    with pytest.raises(ValueError, match="no extractable article body"):
        await sources.download_paper_source(SITE + "/app", tmp_path, research=research)
    assert not list(tmp_path.iterdir())


@pytest.mark.asyncio
async def test_mineru_capture_to_offline_structured_evidence(tmp_path, monkeypatch):
    _require_mineru()
    requests = mock_site(monkeypatch, _pages())
    download = await sources.download_paper_source(SITE + "/report", tmp_path / "downloads")
    info = download_result(download, tmp_path, SITE + "/report")
    assert info["html_parser"] == "mineru" and not info["warnings"]
    assert requests == ["/report", "/media/chart.svg"]
    assert (download.parent / "source.html").read_text() == BLOG
    text = download.read_text()
    assert text.startswith("# Cache study\n\nSource: ")
    assert "Menu noise" not in text and "Footer noise" not in text and ".invalid/" not in text
    assert "[more](https://public.test/media/notes)" in text
    assert "assets/001.svg" in text and "# keep this\nif x < 3:\n    return x" in text

    library = tmp_path / "library"
    store = PaperStore(library)
    rag = RAGClient(workspace=library)
    result = await ingest_paper(
        title="", store=store, rag_client=rag, workspace=library, source_path=download,
    )
    assert result.rag["indexed"]
    paper_id = result.paper.paper_id
    saved = Path(result.paper.pdf_path)
    assert saved != download and (saved.parent / "source.html").read_bytes() == BLOG.encode()

    def no_worker(*args, **kwargs):
        raise AssertionError("Offline reindex must reuse the capture")

    monkeypatch.setattr(article_html, "_run", no_worker)
    assert (await rag.reindex_document(paper_id))["indexed"]
    doc = rag.store.get_document_summary(paper_id)
    assert not doc.metadata["colpali_indexed"]
    root = library / doc.metadata["multimodal_artifact"] / "structured"
    document = _read(root / "document.json")
    assert document["run"]["html_parser"]["backend"] == "mineru"
    assert document["source"]["origin"] == {
        "format": "html", "url": SITE + "/report", "sha256": hashlib.sha256(BLOG.encode()).hexdigest(),
    }
    assert document["source"]["pages"] == 0 and document["pages"] == []
    assert (root / "source.md").read_text() == text
    assert not (root / "pages").exists()
    blocks = document["blocks"]
    assert sum(b["type"] == "equation" for b in blocks) == 2
    for block in blocks:
        assert text[block["start_offset"]:block["end_offset"]] == block["plain_text"]
        if not block["plain_text"].startswith("Source:"):
            assert "html_block" in block
    first, second = [b for b in blocks if b["type"] == "table"]
    assert _read(root / "tables/index.json")[0]["grid"] == [
        ["Method", "Latency"], ["ZephyrCache", "37.8 ms"],
    ]
    assert second["headers_count"] == 2 and second["caption_text"] == "Grouped values"
    assert 'colspan="2"' in (root / second["table_html"]).read_text()
    row = first["source_fields"]["rows"][0]
    assert "37.8 ms" in text[row["start_offset"]:row["end_offset"]]
    (image,) = [b for b in blocks if b["type"] == "image"]
    assert image["caption_text"] == "Cache pipeline"
    assert (root / image["image_source"]).read_bytes() == SVG
    refs = {r["target_label"]: r["target_ids"] for r in _read(root / "references.json")}
    assert refs["rates"] == [first["id"]] and refs["flow"] == refs["chart"] == [image["id"]]
    objects = _read(root / "objects.json")
    assert objects[first["id"]]["inline_chunk_ids"]
    assert any("37.8 ms" in c.text for c in rag.store.get_document_chunks(paper_id))
    assert requests == ["/report", "/media/chart.svg"]


@pytest.mark.asyncio
async def test_configured_worker_failure_is_visible_and_never_relabels_edits(tmp_path, monkeypatch):
    mock_site(monkeypatch, _pages())
    research = SimpleNamespace(document_processing_python=str(tmp_path / "missing-python"))
    (tool,) = load_builtin_tools(ToolConfig(enabled=["web_download"]), research=research)
    result = await tool.execute({"url": SITE + "/report"}, ToolContext(tmp_path))
    assert not result.is_error, result.output
    info = json.loads(result.output)
    assert info["html_parser"] == "fallback" and "FileNotFoundError" in info["warnings"][0]
    source = tmp_path / info["document_path"]
    assert "End of report." in source.read_text()
    assert not list(source.parent.glob("input.*"))
    for name in ("fallback", "replaced", "edited"):
        (tmp_path / name).mkdir()
    doc = parse_markdown(source, tmp_path / "fallback")
    assert doc["run"]["html_parser"]["backend"] == "fallback"
    raw = source.parent / "source.html"
    raw.write_text("a replacement")
    assert "origin" not in parse_markdown(source, tmp_path / "replaced")["source"]
    raw.write_text(BLOG)
    source.write_text("# Revised\n\nEdited manually.\n")
    edited = parse_markdown(source, tmp_path / "edited")
    assert "origin" not in edited["source"] and "html_parser" not in edited["run"]


@pytest.mark.asyncio
async def test_alternate_markdown_bypasses_html_worker(tmp_path, monkeypatch):
    page = '<link rel="alternate" type="text/markdown" href="paper.md">' + BLOG
    mock_site(monkeypatch, {
        "/report": (200, {"content-type": "text/html"}, page),
        "/media/paper.md": (200, {"content-type": "text/markdown"}, "# Native\n\nSource text."),
    })
    monkeypatch.setattr(article_html, "_run", lambda *args: pytest.fail("Unexpected HTML worker"))
    source = await sources.download_paper_source(SITE + "/report", tmp_path)
    manifest = _read(source.parent / "manifest.json")
    assert manifest["text_source"] == "source.md" and "html_parse" not in manifest
    assert source.read_text() == "# Native\n\nSource text."
