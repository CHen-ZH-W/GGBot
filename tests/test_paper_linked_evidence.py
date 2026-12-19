"""Public retrieval, reader and agent contracts for linked original evidence."""
import asyncio
import json
from pathlib import Path

import httpx

from ggbot.research.papers import Paper
from ggbot.research.papers.library_tools import PaperSearchTool
from ggbot.research.papers.read_tool import PaperReadTool
from ggbot.research.rag.processing_runtime import artifact_parent
from ggbot.tools.base import ToolContext
from tests.research_api_fixtures import _app


def test_read_linked_evidence_from_body_and_open_original_table(tmp_path: Path):
    app, gateway = _app(tmp_path)
    paper_id = "paper-table-test"
    source = tmp_path / "paper.md"
    source.write_text("The fluorescence readings are compared in Table 2.")
    gateway._paper_store.create_collection("test")
    paper = gateway._paper_store.add(Paper(paper_id=paper_id, title="Fluorescence", pdf_path=str(source), collection="test"))
    rag = gateway._rag_client
    version = artifact_parent(tmp_path, paper_id) / ("a" * 32)
    relative = str(version.relative_to(tmp_path))
    base = version / "structured"
    base.mkdir(parents=True)
    (base / "table.html").write_text('<table class="layout"><tr><td colspan="2">Average</td></tr></table>')
    (base / "objects.json").write_text(json.dumps({
        "p02-b3": {"type": "table", "label": "table:2", "pages": [2],
                   "caption": "Fluorescence intensity", "headers": ["Sample | Signal"],
                   "rows": ["Average | 8.5"], "assets": ["table.html", "missing.png"]},
        "p04-b4": {"type": "image", "label": "figure:2", "pages": [4], "caption": "Other object",
                   "assets": ["missing.png"], "headers": [], "rows": []},
    }))
    rag.store.ingest_text(source.read_text(), collection=paper.collection, document_id=paper_id,
                          source_path=str(source), metadata={"multimodal_artifact": relative})
    chunk = rag.store.get_document_chunks(paper_id)[0]
    rag.store.update_chunks({chunk.chunk_id: {"metadata": {"kind": "body", "objects": ["p02-b3"],
                                                           "pages": [1], "page": 1}}})
    manifest = json.loads((base / "objects.json").read_text())
    manifest["p02-b3"]["paragraph_chunk_ids"] = [chunk.chunk_id]
    (base / "objects.json").write_text(json.dumps(manifest))
    ctx = ToolContext(workspace=tmp_path, channel="cli", session_key="cli:test")

    async def exercise():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as http:
            base_url = "/api/research/papers/" + paper_id
            reader = (await http.get(base_url + "/content")).json()
            assert reader["has_structured_evidence"]
            listing = (await http.get(base_url + "/evidence", params={"limit": 1})).json()
            entry = listing["items"][0]
            assert entry["pages"] == [1] and entry["text"] == chunk.text
            assert len(entry["objects"]) == 1
            obj = entry["objects"][0]
            assert obj["pages"] == [2] and obj["id"] == "p02-b3"
            assert "Average | 8.5" in obj["text"]
            assert len(obj["assets"]) == 1
            full = (await http.get(obj["url"])).json()
            assert full["rows"] == ["Average | 8.5"]
            assert full["paragraphs"][0]["chunk_id"] == chunk.chunk_id
            assert obj["relation"] == "explicit_reference"
            response = await http.get(obj["assets"][0]["url"])
            assert response.status_code == 200
            assert response.text == '<table><tr><td colspan="2">Average</td></tr></table>'
            assert "sandbox" in response.headers["Content-Security-Policy"]
            assert (await http.get(base_url + "/objects/p02-b3?v=" + "b" * 32)).status_code == 404
            orphan = (await http.get(base_url + "/evidence?offset=1")).json()["items"][0]
            assert orphan["chunk_id"] is None and orphan["objects"][0]["assets"] == []
            for debug in (False, True):
                data = (await http.get("/api/research/search", params={"query": "fluorescence", "debug": debug})).json()
                assert data["results"][0]["linked_objects"] == [obj]
            tool = PaperReadTool(gateway._paper_store, rag)
            for t, params in [(tool, {"paper_id": paper_id, "query": "fluorescence"}),
                              (PaperSearchTool(gateway._paper_store, rag), {"query": "fluorescence"}),
                              (tool, {"paper_id": paper_id, "object_id": "p02-b3"})]:
                result = await t.execute(params, ctx)
                assert not result.is_error and "Average | 8.5" in result.output
                assert obj["assets"][0]["url"] in result.output
            rag.store.update_document_metadata(paper_id, metadata={"multimodal_artifact": "outside"})
            assert (await http.get(obj["url"])).status_code == 404

    asyncio.run(exercise())


def test_physical_page_delivers_unreferenced_objects_without_creating_paragraph_links(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from ggbot.research.papers.evidence import PaperEvidence
    from ggbot.research.rag import colpali
    from ggbot.research.rag.client import SearchResult
    from tests.vector_fakes import FakeVectorIndex, StaticEmbeddingProvider

    app, gateway = _app(tmp_path)
    rag = gateway._rag_client
    rag.research = SimpleNamespace(colpali_enabled=True)
    rag.vector_store_provider = "chroma"
    rag.vector_index = FakeVectorIndex()
    rag.embedding_provider = StaticEmbeddingProvider()
    paper_id = "unreferenced-figure"
    source = tmp_path / "paper.md"
    source.write_text("The paper evaluates anomaly localization using color maps.")
    gateway._paper_store.create_collection("test")
    paper = gateway._paper_store.add(Paper(paper_id=paper_id, title="Anomaly",
                                           collection="test", pdf_path=str(source)))
    version = artifact_parent(tmp_path, paper_id) / ("b" * 32)
    (version / "visual").mkdir(parents=True)
    (version / "visual/index.json").write_text("{}")
    base = version / "structured"
    base.mkdir()
    (base / "figure.png").write_bytes(b"test source asset")
    (base / "objects.json").write_text(json.dumps({
        "fig": {"type":"image","label":"figure:3","pages":[4],"caption":"Blue is the large distance.",
                "assets":["figure.png"]},
        "table": {"type":"table","label":"table:1","pages":[4, 5],"caption":"Two-page table"},
        "other": {"type":"image","label":"figure:1","pages":[2],"caption":"Off-page figure"},
    }))
    revision = str(version.relative_to(tmp_path))
    asyncio.run(rag.ingest_text(source.read_text(), document_id=paper_id,
                                source_path=str(source), collection=paper.collection))
    rag.store.update_document_metadata(paper_id, metadata={
        "source_sha256":"f" * 64, "multimodal_artifact":revision,
        "kind":"body", "page":4, "pages":[4], "objects":[],
    })

    async def visual(config, query, docs):
        assert [d["doc_id"] for d in docs] == [paper_id]
        return {"hits":[{"doc_id":paper_id,"page":4,"score":21.0}], "errors":[]}

    monkeypatch.setattr(colpali, "search_pages", visual)
    ctx = ToolContext(workspace=tmp_path, channel="cli", session_key="cli:test")
    read = PaperReadTool(gateway._paper_store, rag)
    base_url = f"/api/research/papers/{paper_id}"

    async def exercise():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as http:
            for debug in (False, True):
                res = (await http.get("/api/research/search", params={"query":"anomaly", "debug":debug})).json()
                hit, = res["results"]
                assert hit["metadata"]["objects"] == []
                assert hit["metadata"]["colpali_pages"][0]["objects"] == []
                objects = hit["linked_objects"]
                assert [(o["id"],o["relation"],o["matched_pages"]) for o in objects] == [
                    ("fig","on_page",[4]), ("table","on_page",[4])]
            asset_url = objects[0]["assets"][0]["url"]
            assert (await http.get(asset_url)).content == b"test source asset"
            assert (await http.get(objects[0]["url"])).json()["paragraphs"] == []
            for tool, args in (
                (PaperSearchTool(gateway._paper_store, rag), {"query":"anomaly"}),
                (read, {"paper_id":paper_id, "query":"anomaly"}),
            ):
                output = (await tool.execute(args,ctx)).output
                assert asset_url in output and "Blue is the large distance." in output
                assert "On PDF page 4 (page match)" in output and "Off-page figure" not in output
            first = await read.execute({"paper_id":paper_id,"source_page":4,"top_k":1},ctx)
            assert asset_url in first.output and "next_cursor=1" in first.output
            second = await read.execute({"paper_id":paper_id,"source_page":4,"top_k":1,"cursor":1},ctx)
            assert "object_id=table" in second.output and asset_url not in second.output
            assert (await read.execute({"paper_id":paper_id,"source_page":0},ctx)).is_error
            assert (await read.execute({"paper_id":paper_id,"source_page":4,"query":"anomaly"},ctx)).is_error
            evidence_url = base_url + "/evidence"
            entries = (await http.get(evidence_url,params={"source_page":4,"limit":1})).json()
            assert entries["total"] == 2 and entries["next_offset"] == 1
            entry, = entries["items"]
            assert entry["chunk_id"] is None and entry["pages"] == [4]
            assert entry["objects"][0]["relation"] == "on_page"
            listing = (await http.get(evidence_url, params={"source_page":5,"v":version.name})).json()
            assert [entry["objects"][0]["id"] for entry in listing["items"]] == ["table"]
            assert (await http.get(evidence_url,params={"source_page":0})).status_code == 422
            assert (await http.get(evidence_url,params={"source_page":4,"v":"a"*32})).status_code == 404
            assert (await http.get(evidence_url,params={"source_page":3})).json()["total"] == 0

        # Only confirmed edges belong to a paragraph. A shared object across two
        # retrieved physical pages appears once, and other-page objects remain absent.
        evidence = PaperEvidence.current(rag, paper)
        meta = hit["metadata"]
        origin, = meta["colpali_pages"]
        cross_page = {**meta, "pages":[2], "objects":["other"], "colpali_pages":[origin, {**origin,"page":5}]}
        refs = evidence.linked(cross_page)
        assert [(r["id"], r["relation"], r.get("matched_pages")) for r in refs] == [
            ("other","explicit_reference",None), ("fig","on_page",[4]), ("table","on_page",[4,5])]
        assert evidence.linked({**meta,"colpali_pages":[{**origin,"source_sha256":"stale"}]}) == []
        assert evidence.linked({**meta,"multimodal_artifact":"stale"}) == []
        legacy = {key:value for key,value in meta.items() if key != "multimodal_artifact"}
        assert [r["id"] for r in evidence.linked(legacy)] == ["fig", "table"]
        assert evidence.linked({**legacy,"source_sha256":"stale",
                                "colpali_pages":[{**origin,"source_sha256":"stale"}]}) == []
        assert evidence.linked({**meta,"colpali_pages":[]}) == []
        assert not rag.store.get_chunk(hit["chunk_id"]).metadata.get("colpali_pages")

        # The best text passage is on p2, but the actual highest-scoring visual
        # page is p4. Only one representative text chunk fits in either tool.
        async def reordered(*args, **kwargs):
            return [
                SearchResult("text-first", paper_id, "The paper evaluates maps.", 1.0, page=2,
                             metadata={**meta, "pages":[2], "colpali_pages":[{**origin, "page":2, "score":10.0}]}),
                SearchResult("visual-first", paper_id, "Physical page anchor.", 0.9, page=4,
                             metadata=meta),
            ]

        monkeypatch.setattr(rag, "search", reordered)
        for tool, args in (
            (PaperSearchTool(gateway._paper_store, rag), {"query":"anomaly"}),
            (read, {"paper_id":paper_id, "query":"anomaly", "top_k":1, "include_neighbors":False}),
        ):
            output = (await tool.execute(args,ctx)).output
            assert output.index("Blue is the large distance.") < output.index("Off-page figure")
            assert output.count(asset_url) == 1

    asyncio.run(exercise())
