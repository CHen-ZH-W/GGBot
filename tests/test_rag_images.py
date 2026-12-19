"""PDF extraction and image captions in retrieval."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from ggbot.research.pdf import extract_pdf
from ggbot.research.rag.client import RAGClient


def test_pdf_extraction_adds_image_placeholders_and_metadata(tmp_path: Path, monkeypatch):
    class FakePage:
        def extract_text(self) -> str:
            return "PDF text with an architecture diagram."

    class FakePdfReader:
        metadata = {"/Title": "Visual RAG Paper"}
        is_encrypted = False
        pages = [FakePage()]

        def __init__(self, path: str) -> None:
            self.path = path

    class FakeFitzPage:
        def get_images(self, full: bool = True):
            return [(7,)]

    class FakeFitzDoc:
        def __len__(self) -> int:
            return 1

        def __getitem__(self, index: int) -> FakeFitzPage:
            return FakeFitzPage()

        def extract_image(self, xref: int) -> dict[str, Any]:
            return {"image": b"fake-image", "ext": "png", "width": 640, "height": 480}

        def close(self) -> None:
            pass

    monkeypatch.setitem(sys.modules, "pypdf", SimpleNamespace(PdfReader=FakePdfReader))
    monkeypatch.setitem(sys.modules, "fitz", SimpleNamespace(open=lambda path: FakeFitzDoc()))
    source = tmp_path / "visual.pdf"
    source.write_bytes(b"%PDF-1.4 fake")

    extracted = extract_pdf(source, image_storage_dir=tmp_path / "images")

    assert extracted.title == "Visual RAG Paper"
    assert "[IMAGE:" in extracted.text
    assert extracted.images
    assert extracted.images[0]["page"] == 1
    assert extracted.images[0]["position"]["width"] == 640
    assert Path(extracted.images[0]["path"]).is_file()


def test_rag_client_skips_pdf_images_by_default(tmp_path: Path, monkeypatch):
    class FakePage:
        def extract_text(self) -> str:
            return "PDF text with an architecture diagram."

    class FakePdfReader:
        metadata = {"/Title": "Visual RAG Paper"}
        is_encrypted = False
        pages = [FakePage()]

        def __init__(self, path: str) -> None:
            self.path = path

    class RaisingFitz:
        @staticmethod
        def open(path: str):
            raise AssertionError("fitz should not be used when multimodal is disabled")

    monkeypatch.setitem(sys.modules, "pypdf", SimpleNamespace(PdfReader=FakePdfReader))
    monkeypatch.setitem(sys.modules, "fitz", RaisingFitz)
    source = tmp_path / "visual.pdf"
    source.write_bytes(b"%PDF-1.4 fake")
    client = RAGClient(workspace=tmp_path, embedding_provider=None)

    async def _run():
        doc = await client.ingest_path(source, document_id="visual")
        return client.store.get_document_chunks(doc.doc_id)

    chunks = asyncio.run(_run())

    assert chunks
    assert all("[IMAGE:" not in chunk.text for chunk in chunks)
    assert all("images" not in chunk.metadata for chunk in chunks)


def test_rag_client_captions_only_referenced_chunk_images(tmp_path: Path):
    image_path = tmp_path / "diagram.png"
    image_path.write_bytes(b"not-a-real-png-but-enough-for-data-url")

    class FakeProvider:
        async def chat(self, messages, tools=None, model=None, temperature=0.0, max_tokens=500):
            return SimpleNamespace(content="Architecture diagram showing hybrid retrieval.")

    client = RAGClient(workspace=tmp_path, embedding_provider=None)
    client.multimodal_enabled = True
    client._gateway = SimpleNamespace(
        agent_loop=SimpleNamespace(provider=FakeProvider())
    )

    async def _run():
        doc = await client.ingest_text(
            "The method is summarized here.\n\n[IMAGE: img_1]",
            document_id="visual-paper",
            collection="papers",
            metadata={
                "images": [
                    {"id": "img_1", "path": str(image_path), "page": 2},
                    {"id": "unused", "path": str(image_path), "page": 3},
                ]
            },
        )
        return client.store.get_document_chunks(doc.doc_id, collection="papers")

    chunks = asyncio.run(_run())
    visual_chunk = next(chunk for chunk in chunks if "img_1" in chunk.text)

    assert "Description: Architecture diagram showing hybrid retrieval." in visual_chunk.text
    assert visual_chunk.metadata["image_refs"] == ["img_1"]
    assert visual_chunk.metadata["images"][0]["id"] == "img_1"
    assert visual_chunk.metadata["page"] == 2
    assert visual_chunk.metadata["image_captions"] == [
        {"id": "img_1", "caption": "Architecture diagram showing hybrid retrieval."}
    ]


class FakeProvider:
    async def chat(self, messages: list[Any], **kwargs: Any):
        return type("Response", (), {"content": "Diagram showing a retrieval pipeline with image captioning."})()


def test_rag_client_stitches_image_captions_into_chunks(tmp_path: Path):
    image = tmp_path / "figure.png"
    image.write_bytes(b"not-a-real-png-but-enough-for-data-url")
    gateway = type(
        "Gateway",
        (),
        {
            "agent_loop": type(
                "Loop",
                (),
                {
                    "config": type(
                        "Config",
                        (),
                        {
                            "workspace_path": tmp_path,
                            "research": SimpleNamespace(multimodal_enabled=True),
                        },
                    )(),
                    "provider": FakeProvider(),
                },
            )()
        },
    )()
    client = RAGClient(gateway=gateway, workspace=tmp_path)
    client.multimodal_enabled = True
    client.embedding_provider = None

    async def _run():
        await client.ingest_text(
            "Base paper text.",
            document_id="multimodal",
            image_paths=[image],
        )
        return await client.search("image captioning retrieval pipeline")

    hits = asyncio.run(_run())

    assert hits
    assert "image captioning" in hits[0].text.lower()
