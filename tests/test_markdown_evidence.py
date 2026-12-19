"""Markdown evidence round-trip through native indexing, search, source and agent tools."""

import asyncio
import hashlib
import re
from types import SimpleNamespace
from urllib.parse import urlsplit

import httpx

from ggbot.research.papers import Paper
from ggbot.research.papers.library_tools import PaperSearchTool
from ggbot.research.papers.read_tool import PaperReadTool
from ggbot.research.rag import structured
from ggbot.tools.base import ToolContext
from tests.research_api_fixtures import _app


def test_retrieve_markdown_objects_and_versioned_source_lines(tmp_path, monkeypatch):
    # This regression tests provenance and safe delivery independently of offline model caches.
    class Words:
        def encode(self, text, *, add_special_tokens):
            return SimpleNamespace(offsets=[match.span() for match in re.finditer(r"\S+", text)])

    monkeypatch.setattr(structured, "_markdown_tokenizer", lambda *_: Words())
    app, gateway = _app(tmp_path)
    rag, store = gateway._rag_client, gateway._paper_store
    paper_id = "markdown-source"
    source = tmp_path / "research" / "papers" / "files" / "article.md"
    source.parent.mkdir(parents=True, exist_ok=True)
    md = "\r\n".join((
        "# Study", "", "Fluorescence follows Table 1. 结果见下。", "",
        "Table 1. Intensity", "", "| Sample | Signal |", "| --- | --- |", "| Mean | 8.5 |", "",
        "![Only a diagram](https://example.org/diagram.png)", "",
        "No table here: <script>alert(1)</script> for inspection.", "",
        "$$E=mc^2$$", "",
    ))
    source.write_bytes(md.encode())
    store.create_collection("test")
    store.add(Paper(paper_id=paper_id, title="Study", collection="test", pdf_path=str(source)))
    ctx = ToolContext(workspace=tmp_path, channel="cli", session_key="cli:md")
    read = PaperReadTool(store,rag)
    search = PaperSearchTool(store,rag)
    base = "/api/research/papers/" + paper_id

    async def exercise():
        doc = await rag.ingest_path(source, collection="test", document_id=paper_id)
        assert doc.metadata["source_sha256"] == hashlib.sha256(md.encode()).hexdigest()
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as http:
            content = (await http.get(base + "/content")).json()
            assert content["has_structured_evidence"] and content["source_lines_url"]
            hits = (await http.get("/api/research/search", params={"query":"fluorescence"})).json()["results"]
            hit = next(r for r in hits if r["document_id"] == paper_id and "Fluorescence" in r["text"])
            location = hit["source_location"]
            assert location["start_line"] <= 3 <= location["end_line"] and not hit["metadata"]["pages"]
            assert "Fluorescence" in md[location["start_offset"]:location["end_offset"]]
            assert (await http.get(location["url"])).status_code == 200
            assert (await http.get("/api/research/search", params={"query":"fluorescence","debug":True})).json()["results"][0]["source_location"]
            listing = (await http.get(base + "/evidence")).json()
            objects = {obj["type"]:obj for entry in listing["items"] for obj in entry["objects"]}
            table, image = objects["table"],objects["image"]
            assert table["relation"] == "explicit_reference" and image["relation"] == "standalone"
            assert table["source_location"]["start_line"] <= 7 <= table["source_location"]["end_line"]
            assert image["original_url"] == "https://example.org/diagram.png"
            assert image["pages"] == [] and image["source_location"]["start_line"] == 11
            table_detail = (await http.get(table["url"])).json()
            assert table_detail["paragraphs"][0]["source_location"] == location
            assert "8.5" in (await http.get(table["assets"][0]["url"])).text
            assert (await http.get(base + "/evidence", params={"source_page":1})).status_code == 422

            for tool,args in ((read,{"query":"fluorescence","paper_id":paper_id}), (search,{"query":"fluorescence"})):
                result = await tool.execute(args,ctx)
                assert not result.is_error and location["url"] in result.output and "PDF p." not in result.output
            args = {"paper_id":paper_id,"object_id":table["id"]}
            result = await read.execute(args,ctx)
            assert "8.5" in result.output and table["source_location"]["url"] in result.output
            assert "PDF pages" not in result.output
            first = await read.execute({"paper_id":paper_id,"list_objects":True,"top_k":1},ctx)
            second = await read.execute({"paper_id":paper_id,"list_objects":True,"top_k":1,"cursor":1},ctx)
            assert "next_cursor=1" in first.output and image["id"] in second.output
            assert (await read.execute({"paper_id":paper_id,"source_page":1},ctx)).is_error
            selected = await read.execute({"paper_id":paper_id,"start_line":7,"end_line":9},ctx)
            assert "| Sample | Signal |" in selected.output and "| Mean | 8.5 |" in selected.output
            assert "$$E=mc^2$$" in (await read.execute({"paper_id":paper_id,"start_line":15,"end_line":15},ctx)).output

            source_url = urlsplit(content["source_lines_url"]).path
            guard = {"v":listing["version"],"start":13,"end":13}
            response = await http.get(source_url, params=guard)
            assert '<div id="L13" class="selected">' in response.text
            assert "&lt;script&gt;" in response.text and "<script>" not in response.text
            assert "sandbox" in response.headers["content-security-policy"]
            assert (await http.get(source_url,params={"start":0})).status_code == 416
            assert (await http.get(source_url,params={**guard,"v":"1"*32})).status_code == 404

            source.write_text("Changed original", encoding="utf-8")
            assert "&lt;script&gt;" in (await http.get(source_url,params=guard)).text
            snapshot = tmp_path / doc.metadata["multimodal_artifact"] / "structured/source.md"
            snapshot.write_text("Tampered indexed snapshot", encoding="utf-8")
            assert (await http.get(source_url,params=guard)).status_code == 404
            assert (await read.execute({"paper_id":paper_id,"start_line":1},ctx)).is_error

    asyncio.run(exercise())
