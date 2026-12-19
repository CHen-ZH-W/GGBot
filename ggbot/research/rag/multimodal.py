"""Build and atomically publish a complete structured document revision."""
from __future__ import annotations

import asyncio
import hashlib
import shutil
import tempfile
import uuid
from pathlib import Path

from .chunks import LocalDocument
from .processing_runtime import artifact_parent, artifact_path, finish_before_cleanup


def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def discard_artifact(workspace, doc):
    if doc and (relative := doc.metadata.get("multimodal_artifact")):
        path = artifact_path(workspace, doc.doc_id, relative)
        if path.is_dir():
            shutil.rmtree(path)


async def embed_chunks(index, chunks):
    from .embeddings import LocalHashEmbeddingProvider

    provider = index.embedding_provider or LocalHashEmbeddingProvider(index.store.embedding_dimensions)
    if not chunks:
        raise ValueError("The source did not produce searchable chunks")
    dimension = None
    for start in range(0, len(chunks), 64):
        batch = chunks[start:start + 64]
        vectors = await provider.embed_texts([c.text for c in batch])
        if len(vectors) != len(batch) or any(not v for v in vectors):
            raise RuntimeError("Missing one or more chunk embeddings")
        dimension = dimension or len(vectors[0])
        for chunk, vector in zip(batch, vectors, strict=True):
            if len(vector) != dimension:
                raise RuntimeError("Inconsistent chunk embedding dimensions")
            chunk.embedding = vector


def publish(index, doc, chunks, expected, staged=None):
    """Serialize the commit across clients; restore the derived index on write failure."""
    store = index.store
    with store.transaction():
        old = store.get_document_summary(doc.doc_id)
        if (old.to_dict() if old else None) != expected:
            raise RuntimeError("Document changed during indexing; retry the import")
        store.validate_document_chunks(doc, chunks)
        old_chunks = store.get_document_chunks(doc.doc_id) if old else []
        if staged is not None:
            if file_sha256(Path(doc.source_path)) != doc.source_hash:
                raise RuntimeError("Source file changed during document processing")
            staged.rename(artifact_path(index.workspace, doc.doc_id, doc.metadata["multimodal_artifact"]))
        vector = index.vector_index
        try:
            if vector is not None:
                if old is not None:
                    vector.delete_document(doc.doc_id)
                for start in range(0, len(chunks), 128):
                    vector.upsert_chunks(chunks[start:start + 128])
            store.replace_document_chunks(doc, chunks)
        except Exception:
            # An AtomicFileSet journal can already have committed. Re-open the
            # authority after recovery before deciding which revision to restore.
            store.reload()
            active = store.get_document_summary(doc.doc_id)
            if active is None or active.to_dict() != doc.to_dict():
                try:
                    if vector is not None:
                        vector.delete_document(doc.doc_id)
                        for start in range(0, len(old_chunks), 128):
                            vector.upsert_chunks(old_chunks[start:start + 128])
                finally:
                    if staged is not None:
                        discard_artifact(index.workspace, doc)
                raise
        if old and old.metadata.get("multimodal_artifact") != doc.metadata.get("multimodal_artifact"):
            discard_artifact(index.workspace, old)
        index._record_vector_status({
            "operation": "upsert", "doc_id": doc.doc_id, "collection": doc.collection,
            "status": "indexed" if vector is not None else "disabled",
            "indexed": vector is not None, "chunk_count": len(chunks),
        })
    return doc


async def index_document(index, source, doc_id, title, collection, metadata, captions):
    from .colpali import build_page_index
    from .structured import prepare_structured_markdown, prepare_structured_pdf

    old = index.store.get_document_summary(doc_id)
    expected = old.to_dict() if old else None
    parent = artifact_parent(index.workspace, doc_id)
    revision = uuid.uuid4().hex
    relative = (parent / revision).relative_to(index.workspace.resolve()).as_posix()
    # Validate the owner path before creating directories or placing any input.
    artifact_path(index.workspace, doc_id, relative)
    parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".prepare-", dir=parent) as tmp:
        work = Path(tmp)
        input_dir = work / "input"
        input_dir.mkdir()
        snapshot = input_dir / source.name
        await finish_before_cleanup(asyncio.to_thread(shutil.copyfile, source, snapshot))
        digest = await asyncio.to_thread(file_sha256, snapshot)
        staged = work / "revision"
        staged.mkdir()
        structured = staged / "structured"
        pdf = source.suffix.lower() == ".pdf"
        has_pages = pdf and bool(getattr(index.research, "colpali_enabled", True))
        async def prepare_text():
            if pdf:
                chunks = await prepare_structured_pdf(snapshot, structured, doc_id, index.research)
            else:
                chunks = await finish_before_cleanup(asyncio.to_thread(
                    prepare_structured_markdown, snapshot, source, structured, doc_id, index.research, captions,
                ))
            await embed_chunks(index, chunks)
            return chunks

        # TaskGroup joins both branches on failure before the temporary files go away.
        try:
            async with asyncio.TaskGroup() as group:
                text = group.create_task(prepare_text())
                if has_pages:
                    group.create_task(build_page_index(snapshot, staged / "visual", doc_id, index.research))
        except ExceptionGroup as exc:
            kind = "PDF" if pdf else "Markdown"
            raise RuntimeError(f"{kind} indexing failed: " + "; ".join(str(e) for e in exc.exceptions)) from exc
        chunks = text.result()
        actual_title = title or source.stem
        doc = LocalDocument(
            doc_id=doc_id,
            title=actual_title,
            source_path=str(source),
            collection=collection,
            content_hash=file_sha256(structured / "document.json"),
            source_hash=digest,
            metadata={
                **metadata,
                "source_path": str(source),
                "doc_type": source.suffix.lower()[1:],
                "doc_hash": digest,
                "source_sha256": digest,
                **({"pdf_backend": "mineru"} if pdf else {"source_format": "markdown"}),
                "multimodal_artifact": relative,
                "colpali_indexed": has_pages,
            },
        )
        for i, chunk in enumerate(chunks):
            chunk.collection = collection
            chunk.metadata = {
                **doc.metadata, **chunk.metadata, "source_path": doc.source_path,
                "source_ref": doc_id, "title": actual_title, "collection": collection,
                "chunk_index": i, "multimodal_artifact": relative,
            }
        # All work under the commit lock is synchronous, including rollback.
        return publish(index, doc, chunks, expected, staged)
