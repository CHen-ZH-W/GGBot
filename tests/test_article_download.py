"""Article downloads go from the registered tool to the offline reader and index."""

import json
from pathlib import Path

import httpx
import pytest

from ggbot.bus.events import ToolCall
from ggbot.config import ToolConfig
from ggbot.research.papers import sources
from ggbot.research.papers.article_download import download_result
from ggbot.research.papers.ingest import replace_paper_source
from ggbot.research.papers.ingest_tools import PaperIngestTool
from ggbot.tools.base import ToolContext
from ggbot.tools.loader import load_builtin_tools
from ggbot.tools.registry import ToolRegistry
from tests.research_api_fixtures import _app

SITE = "https://public.test"
SVG = b'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 10 10"><path d="M0 0h10"/></svg>'


def mock_site(monkeypatch, pages):
    requests = []
    client_type = httpx.AsyncClient

    def handle(request):
        requests.append(request.url.path)
        status, headers, content = pages[request.url.path]
        return httpx.Response(status, headers=headers, content=content)

    def client(**kwargs):
        kwargs.setdefault("transport", httpx.MockTransport(handle))
        return client_type(**kwargs)

    monkeypatch.setattr(
        sources, "_is_blocked_host", lambda url: httpx.URL(url).host != "public.test"
    )
    monkeypatch.setattr(sources.httpx, "AsyncClient", client)
    return requests


@pytest.mark.asyncio
async def test_web_download_alternate_parser_handoff_and_offline_asset(tmp_path, monkeypatch):
    page = '<head><link rel="alternate" type="text/markdown" href="doc.md"></head>'
    md = (
        "# Example\n\n"
        + "long article line\n" * 650
        + "\n````markdown\n## Example heading\n![fake](/fake.png)\n```\n````\n\n"
        '<Frame>\n  ![diagram][ref]\n</Frame>\n\n[ref]: <../fig(1).svg> "Label"\n\n'
        "Same picture ![again](../fig\\(1\\).svg).\n\n## Last section\n\nFinal paragraph.\n"
    )
    requests = mock_site(
        monkeypatch,
        {
            "/entry": (302, {"location": "/docs/article"}, b""),
            "/docs/article": (200, {"content-type": "text/html"}, page),
            "/docs/doc.md": (200, {"content-type": "text/markdown"}, md),
            "/fig(1).svg": (200, {"content-type": "image/svg+xml"}, SVG),
        },
    )
    registry = ToolRegistry()
    registry.register_many(load_builtin_tools(ToolConfig(enabled=["web"])))
    ctx = ToolContext(tmp_path)
    call = ToolCall(id="download", name="web_download", arguments={"url": SITE + "/entry"})
    assert (
        await registry.execute(call, ToolContext(tmp_path, mutation_scope="read_only"))
    ).is_error
    assert not requests
    result = await registry.execute(call, ctx)
    assert not result.is_error, result.output
    info = json.loads(result.output)
    document = tmp_path / info["document_path"]
    text = document.read_text()
    assert text.endswith("Final paragraph.\n") and text.count("long article line") == 650
    assert text.count("](assets/001.svg") == 2 and "![fake](/fake.png)" in text
    assert (document.parent / "source.md").read_bytes() == md.encode()
    assert (document.parent / "source.html").read_text() == page
    assert info["assets_complete"] and len(info["image_paths"]) == 1
    assert requests == ["/entry", "/docs/article", "/docs/doc.md", "/fig(1).svg"]

    app, gateway = _app(tmp_path)
    tool = PaperIngestTool(gateway._paper_store, gateway._rag_client)
    imported = await tool.execute(
        {"pdf_path": info["document_path"], "source_url": info["source_url"]}, ctx
    )
    assert not imported.is_error and "Images saved: 1/1" in imported.output
    paper = gateway._paper_store.list()[0]
    indexed = gateway._rag_client.store.get_document_summary(paper.paper_id)
    assert indexed.metadata["article_images"] == ["assets/001.svg"]
    chunks = gateway._rag_client.store.get_document_chunks(paper.paper_id)
    assert all(chunk.metadata.get("section") != "Example heading" for chunk in chunks)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://testserver"
    ) as api:
        root = f"/api/research/papers/{paper.paper_id}"
        content = (await api.get(root + "/content")).json()["content"]
        asset = root + f"/article-assets/{document.parent.name}/001.svg"
        assert asset in content
        response = await api.get(asset)
        assert response.content == SVG and response.headers["content-type"] == "image/svg+xml"
        assert (await api.get(asset.replace("001.svg", "source.html"))).status_code == 404
        assert (await api.delete(root)).json()["file_deleted"]
        assert not document.parent.exists()
    assert len(requests) == 4


@pytest.mark.asyncio
async def test_html_capture_preserves_structure_and_reports_missing_assets(tmp_path, monkeypatch):
    page = """<html><head><base href="/media/"><link rel="alternate" type="text/markdown" href="/bad"></head>
    <body><main><article><h1><strong>Tool<!-- -->: </strong><span>Example</span></h1>
    <h2>Arguments</h2><pre><code class="language-md">example
```
```
</code></pre><figure><img data-src="chart.svg" alt="chart"><figcaption>Caption</figcaption></figure>
    <figure><svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1 1"><path d="M0 0"/></svg></figure>
    <svg aria-hidden="true"></svg><img src="missing.png" alt="missing"><img src="/redirect" alt="blocked">
    <h2>End</h2><p>Ending.</p></article></main><footer>noise</footer></body></html>"""
    requests = mock_site(
        monkeypatch,
        {
            "/post": (200, {"content-type": "text/html"}, page),
            "/bad": (200, {"content-type": "text/html"}, "<html>fallback</html>"),
            "/media/chart.svg": (200, {"content-type": "image/svg+xml"}, SVG),
            "/media/missing.png": (
                200,
                {"content-type": "image/png"},
                b"<html>not an image</html>",
            ),
            "/redirect": (302, {"location": "http://127.0.0.1/private"}, b""),
        },
    )
    source = await sources.download_paper_source(SITE + "/post", tmp_path)
    info = download_result(source, tmp_path, SITE + "/post")
    text = source.read_text()
    assert text.count("# Tool: Example") == 1 and "# **Tool" not in text
    assert "Source: [" + SITE + "/post]" in text and "````md\nexample\n```\n```\n````" in text
    assert "Caption" in text and "## End\n\nEnding." in text and "noise" not in text
    assert not info["assets_complete"] and info["warnings"]
    assert len(info["missing_images"]) == 2 and len(info["image_paths"]) == 2
    assert "/private" not in requests and not list(tmp_path.glob(".download-*"))
    assert "<path" in (tmp_path / info["image_paths"][1]).read_text()


@pytest.mark.asyncio
async def test_empty_html_does_not_publish_a_successful_capture(tmp_path: Path, monkeypatch):
    mock_site(
        monkeypatch,
        {
            "/app": (
                200,
                {"content-type": "text/html"},
                "<html><title>Loading</title><body></body></html>",
            )
        },
    )
    with pytest.raises(ValueError, match="no extractable article body"):
        await sources.download_paper_source(SITE + "/app", tmp_path)
    assert not list(tmp_path.iterdir())


@pytest.mark.asyncio
async def test_paper_url_import_duplicate_and_replacement_manage_the_whole_capture(
    tmp_path, monkeypatch
):
    article = (
        '<article><h1>Web source</h1><p>DOI: 10.1234/archive</p>'
        '<p>See diagram.</p><img src="/chart.svg"></article>'
    )
    mock_site(
        monkeypatch,
        {
            "/article": (200, {"content-type": "text/html"}, article),
            "/alias": (200, {"content-type": "text/html"}, article),
            "/chart.svg": (200, {"content-type": "image/svg+xml"}, SVG),
            "/new.md": (200, {"content-type": "text/markdown"}, "# Revised\n\nNew source text."),
        },
    )
    _, gateway = _app(tmp_path)
    store, rag = gateway._paper_store, gateway._rag_client
    importer = PaperIngestTool(store, rag)
    ctx = ToolContext(tmp_path)
    first = await importer.execute({"source_url": SITE + "/article"}, ctx)
    (paper,) = store.list()
    first_dir = Path(paper.pdf_path).parent
    assert "Images saved: 1/1" in first.output and (first_dir / "assets/001.svg").is_file()
    duplicate = await importer.execute({"source_url": SITE + "/alias"}, ctx)
    assert "Duplicate skipped" in duplicate.output
    assert list(first_dir.parent.glob("web-*")) == [first_dir]
    replaced = await replace_paper_source(
        store=store,
        rag_client=rag,
        paper_id=paper.paper_id,
        source_url=SITE + "/new.md",
        workspace=tmp_path,
    )
    assert replaced.old_file_deleted and not first_dir.exists()
    assert Path(replaced.paper.pdf_path).is_file()
    assert "article_images" not in rag.store.get_document_summary(paper.paper_id).metadata
