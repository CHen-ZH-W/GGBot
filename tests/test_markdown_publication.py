from pathlib import Path

import pytest

from ggbot.research.papers.article_assets import markdown_image_files
from ggbot.research.papers.ingest import ingest_paper
from ggbot.research.papers.store import PaperStore
from ggbot.research.rag.client import RAGClient
from ggbot.research.rag.colpali import active_indexes


@pytest.mark.asyncio
async def test_local_markdown_keeps_source_and_only_supplied_images(tmp_path):
    source_dir = tmp_path / "inputs"
    source_dir.mkdir()
    svg = b'<svg xmlns="http://www.w3.org/2000/svg"><circle r="1"/></svg>'
    picture = source_dir / "my plot.svg"
    picture.write_bytes(svg)
    outside = tmp_path / "other.svg"
    outside.write_bytes(svg)
    (source_dir / "alias.svg").symlink_to(outside)
    source = source_dir / "note.markdown"
    raw = ("# Test\r\n\r\nSee Figure 1.\r\n\r\n![Figure 1: Plot](my%20plot.svg)\r\n\r\n"
           "![Other](../other.svg)\r\n\r\n![Other](alias.svg)\r\n").encode()
    source.write_bytes(raw)
    library = tmp_path / "library"
    rag = RAGClient(workspace=library)
    store = PaperStore(library)
    result = await ingest_paper(title="", store=store, rag_client=rag, workspace=library, source_path=source)
    assert result.rag["indexed"]
    saved = Path(result.paper.pdf_path)
    assert saved.read_bytes() == raw
    archived = markdown_image_files(saved)
    assert archived["my%20plot.svg"].read_bytes() == svg
    assert "alias.svg" not in archived and "../other.svg" not in archived
    picture.unlink()
    assert (await rag.reindex_document(result.paper.paper_id))["indexed"]
    doc = rag.store.get_document_summary(result.paper.paper_id)
    assert doc.metadata["source_format"] == "markdown"
    assert active_indexes(library, [doc]) == ([], [])
    assert await rag.get_document_text(doc.doc_id) == raw.decode()


@pytest.mark.asyncio
async def test_reindex_existing_character_chunks_into_structured_markdown(tmp_path):
    source = tmp_path / "old.md"
    source.write_text("# Heading\n\nA paragraph refers to Table 1.\n\nTable 1: Mean\n\n| Name | Value |\n| --- | --- |\n| X | 23 |")
    rag = RAGClient(workspace=tmp_path)
    rag.store.ingest_path(source, document_id="old")
    assert "source_format" not in rag.store.get_document_summary("old").metadata
    assert (await rag.reindex_document("old"))["indexed"]
    (chunk,) = rag.store.get_document_chunks("old")
    assert chunk.metadata["start_line"] == 3 and chunk.metadata["end_line"] == 3
    assert chunk.metadata["inline_objects"] == chunk.metadata["objects"] and len(chunk.metadata["objects"]) == 1
    assert await rag.get_document_text("old") == source.read_text()
