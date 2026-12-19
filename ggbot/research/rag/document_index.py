"""Manage indexed documents, embeddings and derived vector collections."""

from __future__ import annotations

import asyncio
import copy
import logging
import math
import re
import tempfile
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from ggbot.research.papers.article_assets import local_article_images, markdown_image_files
from ggbot.research.rag.embeddings import EmbeddingProvider, create_embedding_provider
from ggbot.research.rag.local import LocalChunk, LocalDocument, LocalRAGStore
from ggbot.research.rag.multimodal import discard_artifact, embed_chunks, file_sha256, publish
from ggbot.research.rag.processing_runtime import artifact_path, read_markdown_snapshot
from ggbot.research.rag.query import QueryProcessor
from ggbot.research.rag.vector import ChromaVectorIndex
from ggbot.research.rag.vision import VisionCaptioner

_ARTIFACT_METADATA = {"multimodal_artifact", "source_sha256", "colpali_indexed", "pdf_backend", "source_format"}


def _input_metadata(metadata: dict[str, Any] | None) -> dict[str, Any]:
    return {key: value for key, value in (metadata or {}).items() if key not in _ARTIFACT_METADATA}


def _clear_pdf_metadata(metadata: dict[str, Any]) -> None:
    metadata.pop("doc_hash", None)
    metadata.pop("pdf_index_parser", None)
    if metadata.get("text_parse_method") == "mineru":
        metadata.pop("text_parse_method")


@dataclass
class DocumentSummary:
    """Summary of a document in the local knowledge base."""

    doc_id: str
    title: str = ""
    summary: str = ""
    tags: list[str] = field(default_factory=list)
    source_path: str = ""
    chunk_count: int = 0
    collection: str = "default"


class DocumentIndex:
    """Manage indexed documents, embeddings and derived vector collections."""

    def __init__(
        self,
        gateway: Any = None,
        workspace: Path | None = None,
        embedding_provider: EmbeddingProvider | None = None,
        vector_index: Any = None,
    ) -> None:
        self._gateway = gateway
        config = getattr(getattr(gateway, "agent_loop", None), "config", None)
        if workspace is None:
            workspace = getattr(config, "workspace_path", None)
        self.workspace = workspace or Path.home() / ".ggbot" / "workspace"
        research = getattr(config, "research", None)
        self.research = research
        dimensions = getattr(research, "embedding_dimensions", 384) if research else 384
        chunk_size = getattr(research, "chunk_size", 1000) if research else 1000
        chunk_overlap = getattr(research, "chunk_overlap", 200) if research else 200
        self.retrieval_mode = getattr(research, "retrieval_mode", "hybrid") if research else "hybrid"
        self.rerank_method = getattr(research, "rerank_method", "none") if research else "none"
        self.rerank_top_k = getattr(research, "rerank_top_k", 20) if research else 20
        self.multimodal_enabled = getattr(research, "multimodal_enabled", False) if research else False
        self.image_caption_model = getattr(research, "image_caption_model", None) if research else None
        self.store = LocalRAGStore(
            self.workspace,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            embedding_dimensions=dimensions,
            extract_images=self.multimodal_enabled,
        )
        self.embedding_provider = embedding_provider or (
            create_embedding_provider(config) if config is not None else None
        )
        vector_provider = getattr(research, "vector_store_provider", "local_jsonl") if research else "local_jsonl"
        vector_path = getattr(research, "vector_store_path", None) if research else None
        self.vector_store_provider = vector_provider
        self.vector_index = vector_index
        if self.vector_index is None and vector_provider == "chroma":
            self.vector_index = ChromaVectorIndex(self.workspace, persist_path=vector_path)
        self.query_processor = QueryProcessor()
        self._last_vector_status: dict[str, Any] = {}

    @property
    def last_vector_status(self) -> dict[str, Any]:
        return dict(self._last_vector_status)

    async def ingest_path(
        self,
        path: str | Path,
        *,
        collection: str = "default",
        document_id: str | None = None,
        title: str | None = None,
        metadata: dict[str, Any] | None = None,
        image_paths: list[str | Path] | None = None,
    ) -> LocalDocument:
        source = (self.workspace / Path(path).expanduser()).resolve()
        enriched_metadata = _input_metadata(metadata)
        captions = await self._source_image_captions(source, enriched_metadata, image_paths or [])
        if self.uses_structured_document(source):
            from .multimodal import index_document
            if document_id is None:
                digest = await asyncio.to_thread(file_sha256, source)
                document_id = self.store._document_id(str(source), digest)
            if source.suffix.lower() != ".pdf":
                _clear_pdf_metadata(enriched_metadata)
            return await index_document(self, source, document_id, title, collection, enriched_metadata, captions)
        previous = self.store.get_document_summary(document_id) if document_id else None
        if previous and previous.metadata.get("multimodal_artifact"):
            expected = previous.to_dict()
            _clear_pdf_metadata(enriched_metadata)
            doc, chunks = self.store.prepare_path(
                source, collection=collection, document_id=document_id, title=title,
                metadata=enriched_metadata, appended_text=self._format_image_captions(captions),
            )
            await embed_chunks(self, chunks)
            return publish(self, doc, chunks, expected)
        doc = self.store.ingest_path(
            path,
            collection=collection,
            document_id=document_id,
            title=title,
            metadata=enriched_metadata,
            appended_text=self._format_image_captions(captions),
        )
        await self._caption_document_images(doc.doc_id, collection=collection)
        await self._embed_document_chunks(doc.doc_id, collection=collection)
        self._require_ingest_vector_sync(doc.doc_id, collection=collection)
        return doc

    def uses_structured_pdf(self, path: Path) -> bool:
        return path.suffix.lower() == ".pdf" and getattr(self.research, "pdf_parser", "legacy") == "mineru"

    def uses_structured_document(self, path: Path) -> bool:
        return path.suffix.lower() in {".md", ".markdown"} or self.uses_structured_pdf(path)

    async def ingest_text(
        self,
        text: str,
        *,
        collection: str = "default",
        document_id: str | None = None,
        title: str = "",
        source_path: str = "",
        metadata: dict[str, Any] | None = None,
        image_paths: list[str | Path] | None = None,
    ) -> LocalDocument:
        metadata = _input_metadata(metadata)
        captions = await self._caption_images(image_paths or [])
        if captions:
            text = (text.rstrip() + "\n\n" + self._format_image_captions(captions)).strip()
            metadata = {**(metadata or {}), "image_captions": captions}
        previous = self.store.get_document_summary(document_id) if document_id else None
        if previous and previous.metadata.get("multimodal_artifact"):
            expected = previous.to_dict()
            _clear_pdf_metadata(metadata)
            doc, chunks = self.store.prepare_text(
                text, collection=collection, document_id=document_id,
                title=title, source_path=source_path, metadata=metadata,
            )
            await embed_chunks(self, chunks)
            return publish(self, doc, chunks, expected)
        doc = self.store.ingest_text(
            text,
            collection=collection,
            document_id=document_id,
            title=title,
            source_path=source_path,
            metadata=metadata,
        )
        await self._caption_document_images(doc.doc_id, collection=collection)
        await self._embed_document_chunks(doc.doc_id, collection=collection)
        self._require_ingest_vector_sync(doc.doc_id, collection=collection)
        return doc

    async def list_collections(self, include_stats: bool = False) -> list[dict[str, Any]]:
        return self.store.list_collections(include_stats=include_stats)

    async def stats(self, collection: str | None = None) -> dict[str, Any]:
        from .structured import _chunk_limits

        stats = self.store.stats(collection=collection)
        stats["structured_chunk_tokens"], stats["structured_overlap_tokens"] = _chunk_limits(self.research)
        stats["retrieval_mode"] = self.retrieval_mode
        stats["rerank_method"] = self.rerank_method
        stats["multimodal_enabled"] = self.multimodal_enabled
        stats["pdf_parser"] = getattr(self.research, "pdf_parser", "legacy")
        stats["colpali_enabled"] = bool(getattr(self.research, "colpali_enabled", False))
        stats["embedding_provider"] = type(self.embedding_provider).__name__ if self.embedding_provider else "none"
        stats["vector_store_provider"] = self.vector_store_provider
        vector_store = self.vector_index.status if self.vector_index is not None else {
            "provider": "local_jsonl",
            "available": True,
            "path": stats.get("storage", {}).get("chunks", ""),
        }
        if self._last_vector_status:
            vector_store = dict(vector_store)
            vector_store["last_operation"] = dict(self._last_vector_status)
        if self.vector_index is not None and hasattr(self.vector_index, "health_check"):
            vector_store = dict(vector_store)
            vector_store["health"] = self.vector_index.health_check(
                self.store.list_chunks(collection=collection),
                collection=collection,
            )
        stats["vector_store"] = vector_store
        return stats

    async def reindex_document(
        self,
        doc_id: str,
        collection: str | None = None,
        *,
        source_path: str | Path | None = None,
        title: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        doc = self.store.get_document_summary(doc_id, collection=collection)
        if doc is None and source_path is None:
            return {"doc_id": doc_id, "indexed": False, "error": "document not found"}
        effective_source_path = str(source_path or getattr(doc, "source_path", "") or "")
        if not effective_source_path:
            return {"doc_id": doc_id, "indexed": False, "error": "document has no source_path"}
        source = Path(effective_source_path).expanduser()
        if not source.is_absolute():
            source = (self.workspace / source).resolve()
        if not source.exists():
            return {"doc_id": doc_id, "indexed": False, "error": f"source file not found: {source}"}
        effective_collection = (
            collection
            if collection is not None
            else str(getattr(doc, "collection", "") or "")
        )
        effective_metadata = dict(getattr(doc, "metadata", {}) or {})
        if metadata:
            effective_metadata.update(metadata)
        if self.uses_structured_document(source) or effective_metadata.get("multimodal_artifact"):
            try:
                reindexed = await self.ingest_path(
                    source, collection=effective_collection, document_id=doc_id,
                    title=title or getattr(doc, "title", "") or doc_id, metadata=effective_metadata,
                )
            except Exception as exc:
                return {"doc_id": doc_id, "indexed": False, "error": str(exc)}
            return {
                "doc_id": doc_id, "indexed": True, "collection": reindexed.collection,
                "source_path": reindexed.source_path, "vector_operation": self.last_vector_status,
                "chunk_count": len(self.store.get_document_chunks(doc_id)),
                "health": self._vector_health(collection=reindexed.collection),
            }
        try:
            captions = await self._source_image_captions(source, effective_metadata, [])
            reindexed, chunks = self.store.prepare_path(
                source,
                collection=effective_collection,
                document_id=doc_id,
                title=title or str(getattr(doc, "title", "") or doc_id),
                metadata=effective_metadata,
                appended_text=self._format_image_captions(captions),
            )
            await embed_chunks(self, chunks)
            publish(self, reindexed, chunks, doc.to_dict() if doc else None)
        except Exception as exc:
            return {
                "doc_id": doc_id,
                "indexed": False,
                "error": f"content or embedding rebuild failed: {type(exc).__name__}: {exc}",
            }
        upsert_status = self.last_vector_status
        health = (
            self._vector_health(collection=reindexed.collection)
            if self.vector_store_provider == "chroma"
            else None
        )
        if health is not None and not health.get("healthy"):
            return {
                "doc_id": reindexed.doc_id,
                "indexed": False,
                "error": f"vector health check failed after reindex: {health}",
                "vector_operation": upsert_status,
                "health": health,
            }
        summary = await self.get_document_summary(reindexed.doc_id, collection=reindexed.collection)
        return {
            "doc_id": reindexed.doc_id,
            "indexed": True,
            "collection": reindexed.collection,
            "chunk_count": summary.chunk_count if summary is not None else 0,
            "source_path": reindexed.source_path,
            "vector_operation": upsert_status,
            "health": health,
        }

    async def rebuild_vector_index(
        self,
        *,
        collection: str | None = None,
        refresh_embeddings: bool = False,
        papers: list[Any] | None = None,
    ) -> dict[str, Any]:
        """Build a private catalogue of repairs, then publish one validated snapshot."""
        with tempfile.TemporaryDirectory(prefix="ggbot-rebuild-") as tmp:
            # Keep parser settings and the permanent artifact root. Each new
            # revision has its own UUID and is invisible until the JSONL swap.
            stage = copy.copy(self)
            stage.vector_index = None
            stage.vector_store_provider = "local_jsonl"
            stage.store = LocalRAGStore(
                Path(tmp), chunk_size=self.store.chunk_size, chunk_overlap=self.store.chunk_overlap,
                embedding_dimensions=self.store.embedding_dimensions, extract_images=self.store.extract_images,
            )
            with self.store.transaction():
                revision = self.store.snapshot_revision()
                original = self.store.list_documents()
                previous_chunks = self.store.list_chunks()
            try:
                return await self._rebuild_snapshot(
                    stage, revision, original, previous_chunks, collection, refresh_embeddings, papers,
                )
            finally:
                # Cancellation or a failed swap must keep all live revisions.
                with self.store.transaction():
                    old_documents = {doc.doc_id: doc for doc in original}
                    for doc in stage.store.list_documents():
                        current = self.store.get_document_summary(doc.doc_id)
                        previous = old_documents.get(doc.doc_id)
                        active = current.metadata.get("multimodal_artifact") if current else None
                        for candidate in (previous, doc):
                            if (candidate and candidate.metadata.get("multimodal_artifact")
                                    and candidate.metadata["multimodal_artifact"] != active):
                                try:
                                    discard_artifact(self.workspace, candidate)
                                except (ValueError, OSError):
                                    logging.getLogger(__name__).warning(
                                        "Cannot clean inactive revision for %s", doc.doc_id, exc_info=True,
                                    )

    async def _rebuild_snapshot(
        self, stage: DocumentIndex, revision: tuple, original: list[LocalDocument],
        previous_chunks: list[LocalChunk], collection: str | None, refresh_embeddings: bool,
        papers: list[Any] | None,
    ) -> dict[str, Any]:
        scoped = [p for p in papers or [] if collection is None or p.collection == collection]
        can_recover = callable(getattr(self.vector_index, "rebuild", None))
        recovery = await self._recover_missing_paper_documents(
            scoped, stage=stage if can_recover and (not refresh_embeddings or self.embedding_provider is not None) else None,
            check_catalog=papers is not None, collection=collection,
        )
        repairs = {doc.doc_id: doc for doc in stage.store.list_documents()}
        catalog = [doc for doc in original if doc.doc_id not in repairs] + list(repairs.values())
        documents = [doc for doc in catalog if collection is None or doc.collection == collection]
        all_chunks = [c for c in previous_chunks if c.document_id not in repairs] + stage.store.list_chunks()
        chunks = [c for c in all_chunks if collection is None or c.collection == collection]
        operation = {
            "operation": "rebuild",
            "collection": collection,
            "document_count": len(documents),
            "chunk_count": len(chunks),
        }
        if recovery["failed"]:
            status = self._record_vector_status({
                **operation,
                "status": "failed",
                "rebuilt": False,
                "error": (
                    "paper-library recovery failed before Chroma replacement: "
                    + "; ".join(item["error"] for item in recovery["failures"][:10])
                ),
            })
            output = self._rebuild_result(status, documents)
            output["recovery"] = recovery
            return output
        if not can_recover:
            status = self._record_vector_status({
                **operation,
                "status": "failed",
                "rebuilt": False,
                "error": "configured vector index does not support safe rebuild",
            })
            output = self._rebuild_result(status, documents)
            output["recovery"] = recovery
            return output
        embeddings: dict[str, list[float]] = {}
        if refresh_embeddings:
            if self.embedding_provider is None:
                status = self._record_vector_status({
                    **operation,
                    "status": "failed",
                    "rebuilt": False,
                    "error": "embedding provider is not available",
                })
                output = self._rebuild_result(status, documents)
                output["recovery"] = recovery
                return output
            try:
                for start in range(0, len(chunks), 64):
                    batch = chunks[start:start + 64]
                    vectors = await self.embedding_provider.embed_texts(
                        [chunk.text for chunk in batch]
                    )
                    if len(vectors) != len(batch) or any(not vector for vector in vectors):
                        raise RuntimeError(
                            f"embedding provider returned {len(vectors)} vectors "
                            f"for {len(batch)} chunks"
                        )
                    embeddings.update({
                        chunk.chunk_id: vector
                        for chunk, vector in zip(batch, vectors)
                    })
                dimensions = {len(vector) for vector in embeddings.values()}
                if len(dimensions) > 1 or any(not math.isfinite(x) for v in embeddings.values() for x in v):
                    raise ValueError("inconsistent or non-finite embeddings")
            except Exception as exc:
                status = self._record_vector_status({
                    **operation,
                    "status": "failed",
                    "rebuilt": False,
                    "error": f"embedding refresh failed: {type(exc).__name__}: {exc}",
                })
                output = self._rebuild_result(status, documents)
                output["recovery"] = recovery
                return output
        try:
            # Hold the store lock only during synchronous publication. There
            # are no awaits inside this section. A concurrent ingest invalidates
            # an embedding batch instead of being lost in the collection swap.
            with self.store.transaction():
                if self.store.snapshot_revision() != revision:
                    raise RuntimeError("documents changed during rebuild; retry with a fresh snapshot")
                candidates = [replace(chunk, embedding=embeddings[chunk.chunk_id])
                              if chunk.chunk_id in embeddings else chunk for chunk in all_chunks]
                for doc in repairs.values():
                    if file_sha256(Path(doc.source_path)) != doc.metadata.get("source_revision"):
                        raise RuntimeError(f"{doc.doc_id}: source changed during rebuild")
                self.store.validate_snapshot(catalog, candidates)
                result = self.vector_index.rebuild(candidates, collection=collection)
                if result.get("rebuilt") is False or (result.get("health") or {}).get("healthy") is False:
                    raise RuntimeError(result.get("error") or "vector rebuild validation failed")
                if repairs or embeddings:
                    try:
                        self.store.replace_snapshot(catalog, candidates)
                    except Exception:
                        # Recover a pending JSONL journal before choosing the
                        # authoritative revision for the derived index.
                        self.store.reload()
                        self.vector_index.rebuild(self.store.list_chunks(), collection=collection)
                        raise
        except Exception as exc:
            status = self._record_vector_status({
                **operation,
                "status": "failed",
                "rebuilt": False,
                "error": f"vector rebuild failed: {type(exc).__name__}: {exc}",
            })
            output = self._rebuild_result(status, documents)
            output["recovery"] = recovery
            return output
        status = self._record_vector_status({
            **operation,
            "status": "rebuilt",
            "rebuilt": True,
            "removed_collections": result.get("removed_collections", []),
            "promoted_collections": result.get("promoted_collections", []),
        })
        output = self._rebuild_result(status, documents)
        output["health"] = result.get("health")
        output["removed_collections"] = result.get("removed_collections", [])
        output["promoted_collections"] = result.get("promoted_collections", [])
        output["rebuild_strategy"] = result.get("rebuild_strategy", "collection_swap")
        output["cleanup_warning"] = result.get("cleanup_warning", "")
        output["recovery"] = recovery
        return output

    async def cleanup_redundant_vector_collections(
        self,
        *,
        dry_run: bool = True,
    ) -> dict[str, Any]:
        """Clean unused derived Chroma collections without rebuilding vectors."""
        operation = {
            "operation": "cleanup_redundant_collections",
            "dry_run": dry_run,
        }
        if self.vector_index is None or not hasattr(
            self.vector_index,
            "cleanup_redundant_collections",
        ):
            return {
                **operation,
                "cleaned": False,
                "error": "configured vector index does not support redundant cleanup",
            }
        try:
            result = self.vector_index.cleanup_redundant_collections(
                self.store.list_chunks(),
                dry_run=dry_run,
            )
        except Exception as exc:
            status = self._record_vector_status({
                **operation,
                "status": "failed",
                "cleaned": False,
                "error": f"{type(exc).__name__}: {exc}",
            })
            return dict(status)
        if result.get("error"):
            status = self._record_vector_status({
                **operation,
                "status": "refused",
                "cleaned": False,
                "error": result["error"],
            })
            return {**result, **status}
        if dry_run:
            return {
                **result,
                **operation,
                "status": "planned",
            }
        status = self._record_vector_status({
            **operation,
            "status": "cleaned",
            "cleaned": True,
            "removed_collections": result.get("removed_collections", []),
        })
        return {**result, **status}

    async def _recover_missing_paper_documents(
        self,
        papers: list[Any],
        *,
        stage: DocumentIndex | None,
        check_catalog: bool = False,
        collection: str | None = None,
    ) -> dict[str, Any]:
        """Recover PaperStore entries missing from LocalRAGStore before rebuild."""
        recovered: list[str] = []
        recovered_items: list[dict[str, Any]] = []
        already_indexed: list[str] = []
        skipped_without_source: list[str] = []
        failures: list[dict[str, str]] = []
        pending = []
        if check_catalog:
            known = {p.paper_id for p in papers}
            for doc in self.store.list_documents(collection=collection):
                if doc.metadata.get("paper_id") and doc.doc_id not in known:
                    failures.append({
                        "paper_id": doc.doc_id,
                        "error": f"{doc.doc_id}: index entry has no matching library paper",
                    })
        for paper in papers:
            paper_id = str(getattr(paper, "paper_id", "") or "").strip()
            if not paper_id:
                continue
            current_document = self.store.get_document_summary(paper_id)
            if collection is not None and current_document and current_document.collection != collection:
                failures.append({
                    "paper_id": paper_id,
                    "error": f"{paper_id}: collection changed, run a full rebuild to reconcile both collections",
                })
                continue
            extra = dict(getattr(paper, "extra", {}) or {})
            original = str(getattr(paper, "pdf_path", "") or "")
            candidates = [original] if self.uses_structured_document(Path(original)) else [
                str(extra.get("parsed_text_path", "") or ""), original,
            ]
            recorded_sources = [item for item in candidates if item]
            resolved_sources = []
            for item in recorded_sources:
                source = Path(item).expanduser()
                if not source.is_absolute():
                    source = self.workspace / source
                resolved_sources.append(source)
            existing_source = next(
                (source for source in resolved_sources if source.is_file()),
                None,
            )
            if current_document is not None and existing_source is not None:
                current_source = Path(str(current_document.source_path or "")).expanduser()
                if not current_source.is_absolute():
                    current_source = self.workspace / current_source
                try:
                    sources_match = current_source.resolve() == existing_source.resolve()
                except OSError:
                    sources_match = current_source == existing_source
                if sources_match and current_document.collection == paper.collection:
                    try:
                        revision = file_sha256(existing_source)
                    except OSError as exc:
                        failures.append({"paper_id": paper_id, "error": str(exc)})
                        continue
                    expected = current_document.metadata.get("source_revision")
                    if not expected and current_document.metadata.get("multimodal_artifact"):
                        expected = current_document.source_hash
                    intact = bool(self.store.get_document_chunks(paper_id, collection=paper.collection))
                    if not expected:
                        # Legacy records used the normalized text or PDF hash.
                        try:
                            text, metadata = self.store._extract_source(existing_source)
                            intact = intact and self.store._source_hash(text, metadata) == self.store._expected_source_hash(current_document)
                        except (ValueError, OSError) as exc:
                            failures.append({"paper_id": paper_id, "error": str(exc)})
                            continue
                    if (intact and (not expected or expected == revision)
                            and not extra.get("rag_status", {}).get("needs_rebuild")):
                        already_indexed.append(paper_id)
                        continue
            elif current_document is not None and not recorded_sources:
                already_indexed.append(paper_id)
                continue
            if existing_source is None:
                if recorded_sources:
                    failures.append({
                        "paper_id": paper_id,
                        "error": f"{paper_id}: recorded source file is missing",
                    })
                else:
                    skipped_without_source.append(paper_id)
                continue
            pending.append((paper, paper_id, existing_source, extra))

        # Preflight the full catalogue before changing any live document.
        if failures or stage is None:
            pending.clear()
        for paper, paper_id, existing_source, extra in pending:
            try:
                revision = file_sha256(existing_source)
                extra["source_revision"] = revision
                ingest_args = dict(
                    collection=str(getattr(paper, "collection", "") or ""),
                    document_id=paper_id,
                    title=str(getattr(paper, "title", "") or paper_id),
                    metadata={
                        "paper_id": paper_id,
                        "authors": list(getattr(paper, "authors", []) or []),
                        "venue": str(getattr(paper, "venue", "") or ""),
                        "year": getattr(paper, "year", None),
                        "arxiv_id": getattr(paper, "arxiv_id", None),
                        "doi": getattr(paper, "doi", None),
                        "tags": list(getattr(paper, "tags", []) or []),
                        "source_url": str(getattr(paper, "source_url", "") or ""),
                        "collection_id": str(getattr(paper, "collection_id", "") or ""),
                        **extra,
                    },
                )
                if self.uses_structured_document(existing_source):
                    document = await stage.ingest_path(existing_source, **ingest_args)
                else:
                    document, chunks = stage.store.prepare_path(existing_source, **ingest_args)
                    await embed_chunks(stage, chunks)
                    publish(stage, document, chunks, None)
                recovered.append(paper_id)
                recovered_items.append({
                    "paper_id": paper_id,
                    "source_revision": revision,
                    "chunk_count": len(
                        stage.store.get_document_chunks(
                            document.doc_id,
                            collection=document.collection,
                        )
                    ),
                })
            except Exception as exc:
                failures.append({
                    "paper_id": paper_id,
                    "error": f"{paper_id}: {type(exc).__name__}: {exc}",
                })
        return {
            "recovered": len(recovered),
            "recovered_paper_ids": recovered,
            "recovered_items": recovered_items,
            "already_indexed": len(already_indexed),
            "skipped_without_source": len(skipped_without_source),
            "skipped_paper_ids": skipped_without_source,
            "failed": len(failures),
            "failures": failures,
        }

    async def get_document_summary(
        self,
        doc_id: str,
        collection: str | None = None,
    ) -> DocumentSummary | None:
        doc = self.store.get_document_summary(doc_id, collection=collection)
        if doc is None:
            return None
        chunks = self.store.get_document_chunks(doc.doc_id, collection=collection)
        preview = chunks[0].text[:800] if chunks else ""
        tags = doc.metadata.get("tags", [])
        if not isinstance(tags, list):
            tags = []
        return DocumentSummary(
            doc_id=doc.doc_id,
            title=doc.title,
            summary=doc.metadata.get("summary", "") or preview,
            tags=tags,
            source_path=doc.source_path,
            chunk_count=len(chunks),
            collection=doc.collection,
        )

    async def get_document_chunks(
        self,
        doc_id: str,
        collection: str | None = None,
    ) -> list[LocalChunk]:
        """Return ordered authoritative chunks for bounded neighbor expansion."""
        return self.store.get_document_chunks(doc_id, collection=collection)

    async def remove_document(self, doc_id: str, collection: str | None = None) -> bool:
        # Document IDs are globally unique in LocalRAGStore, so deleting from all
        # vector collections also cleans stale entries left behind by prior moves.
        with self.store.transaction():
            doc = self.store.get_document_summary(doc_id, collection=collection)
            if doc is None and collection is not None:
                return False
            status = self._delete_document_from_vector_index(doc_id, collection=None)
            if status["status"] == "failed":
                raise RuntimeError(status["error"])
            if doc is None:
                return False
            try:
                removed = self.store.remove_document(doc_id, collection=collection)
            except Exception:
                self.store.reload()
                if self.store.get_document_summary(doc_id):
                    self._sync_document_to_vector_index(doc_id, collection=doc.collection)
                    raise
                removed = True
            if removed:
                discard_artifact(self.workspace, doc)
            return removed

    async def update_document_metadata(
        self,
        doc_id: str,
        *,
        collection: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> bool:
        with self.store.transaction():
            old_doc = self.store.get_document_summary(doc_id)
            old_collection = old_doc.collection if old_doc is not None else None
            updated = self.store.update_document_metadata(
                doc_id, collection=collection, metadata=_input_metadata(metadata),
            )
            if updated:
                doc = self.store.get_document_summary(doc_id)
                if doc is not None:
                    if collection is not None and old_collection != doc.collection:
                        deleted = self._delete_document_from_vector_index(doc_id, collection=old_collection)
                        if deleted["status"] == "failed":
                            raise RuntimeError(deleted["error"])
                    synced = self._sync_document_to_vector_index(doc_id, collection=doc.collection)
                    if synced["status"] in {"failed", "skipped"}:
                        raise RuntimeError(synced["error"])
            return updated

    async def get_document_text(
        self,
        doc_id: str,
        collection: str | None = None,
        max_chars: int = 50000,
    ) -> str:
        with self.store.transaction():
            doc = self.store.get_document_summary(doc_id, collection=collection)
            if doc and doc.metadata.get("source_format") == "markdown":
                root = artifact_path(self.workspace, doc_id, doc.metadata["multimodal_artifact"])
                text = read_markdown_snapshot(root / "structured/source.md", doc.source_hash)
            else:
                chunks = self.store.get_document_chunks(doc_id, collection=collection)
                text = "\n\n".join(chunk.text for chunk in chunks)
        if max_chars > 0 and len(text) > max_chars:
            return text[:max_chars] + f"\n\n... ({len(text) - max_chars} more chars)"
        return text

    async def _embed_document_chunks(self, doc_id: str, *, collection: str) -> None:
        if self.embedding_provider is None:
            return
        chunks = self.store.get_document_chunks(doc_id, collection=collection)
        if not chunks:
            return
        vectors = await self.embedding_provider.embed_texts([chunk.text for chunk in chunks])
        if len(vectors) != len(chunks) or any(not vector for vector in vectors):
            raise RuntimeError("Embedding provider must return one non-empty vector per chunk")
        if len({len(vector) for vector in vectors}) != 1:
            raise RuntimeError("Embedding provider returned inconsistent vector dimensions")
        self.store.update_chunk_embeddings({
            chunk.chunk_id: vector
            for chunk, vector in zip(chunks, vectors)
            if vector
        })

    async def _caption_document_images(self, doc_id: str, *, collection: str) -> None:
        provider = self._vision_provider()
        if provider is None:
            return
        chunks = self.store.get_document_chunks(doc_id, collection=collection)
        image_lookup: dict[str, str] = {}
        for chunk in chunks:
            for image in chunk.metadata.get("images", []) or []:
                if not isinstance(image, dict):
                    continue
                image_id = str(image.get("id", "")).strip()
                image_path = str(image.get("path", "")).strip()
                if image_id and image_path and Path(image_path).expanduser().exists():
                    image_lookup.setdefault(image_id, image_path)
        referenced = {
            image_id
            for chunk in chunks
            for image_id in self._image_refs(chunk.text)
            if image_id in image_lookup
        }
        if not referenced:
            return
        captioner = VisionCaptioner(provider, model=self.image_caption_model)
        ordered_ids = sorted(referenced)
        captions = await captioner.caption_paths([image_lookup[image_id] for image_id in ordered_ids])
        caption_by_id = {
            image_id: str(item.get("caption", "")).strip()
            for image_id, item in zip(ordered_ids, captions)
            if str(item.get("caption", "")).strip()
        }
        if not caption_by_id:
            return
        updates: dict[str, dict[str, Any]] = {}
        for chunk in chunks:
            refs = [image_id for image_id in self._image_refs(chunk.text) if image_id in caption_by_id]
            if not refs:
                continue
            new_text = chunk.text
            image_captions = list(chunk.metadata.get("image_captions", []) or [])
            known = {
                str(item.get("id", ""))
                for item in image_captions
                if isinstance(item, dict)
            }
            for image_id in refs:
                caption = caption_by_id[image_id]
                placeholder = f"[IMAGE: {image_id}]"
                replacement = f"{placeholder}\n(Description: {caption})"
                if replacement not in new_text:
                    new_text = new_text.replace(placeholder, replacement)
                if image_id not in known:
                    image_captions.append({"id": image_id, "caption": caption})
            updates[chunk.chunk_id] = {
                "text": new_text,
                "metadata": {"image_captions": image_captions},
            }
        if updates:
            self.store.update_chunks(updates)

    def _require_ingest_vector_sync(self, doc_id: str, *, collection: str) -> None:
        status = self._sync_document_to_vector_index(doc_id, collection=collection)
        if (self.vector_index is not None or self.vector_store_provider == "chroma") and not status.get("indexed"):
            raise RuntimeError(
                "Document text was stored, but the configured vector index failed: "
                + str(status.get("error") or status.get("status"))
            )

    def _sync_document_to_vector_index(self, doc_id: str, *, collection: str) -> dict[str, Any]:
        operation = {
            "operation": "upsert",
            "doc_id": doc_id,
            "collection": collection,
        }
        if self.vector_index is None:
            return self._record_vector_status({
                **operation,
                "status": "disabled",
                "indexed": False,
            })
        chunks = self.store.get_document_chunks(doc_id, collection=collection)
        if not chunks:
            return self._record_vector_status({
                **operation,
                "status": "skipped",
                "indexed": False,
                "error": "document has no chunks",
            })
        try:
            self.vector_index.upsert_chunks(chunks)
        except Exception as exc:
            return self._record_vector_status({
                **operation,
                "status": "failed",
                "indexed": False,
                "error": str(exc),
            })
        return self._record_vector_status({
            **operation,
            "status": "indexed",
            "indexed": True,
            "chunk_count": len(chunks),
        })

    def _delete_document_from_vector_index(
        self,
        doc_id: str,
        *,
        collection: str | None = None,
    ) -> dict[str, Any]:
        operation = {
            "operation": "delete",
            "doc_id": doc_id,
            "collection": collection,
        }
        if self.vector_index is None:
            return self._record_vector_status({
                **operation,
                "status": "disabled",
                "deleted": False,
            })
        try:
            self.vector_index.delete_document(doc_id, collection=collection)
        except Exception as exc:
            return self._record_vector_status({
                **operation,
                "status": "failed",
                "deleted": False,
                "error": str(exc),
            })
        return self._record_vector_status({
            **operation,
            "status": "deleted",
            "deleted": True,
        })

    def _record_vector_status(self, status: dict[str, Any]) -> dict[str, Any]:
        self._last_vector_status = {
            key: value
            for key, value in status.items()
            if value is not None
        }
        return dict(self._last_vector_status)

    def _vector_health(self, *, collection: str | None) -> dict[str, Any] | None:
        if self.vector_index is None or not hasattr(self.vector_index, "health_check"):
            return None
        return self.vector_index.health_check(
            self.store.list_chunks(collection=collection),
            collection=collection,
        )

    @staticmethod
    def _rebuild_result(
        status: dict[str, Any],
        documents: list[LocalDocument],
    ) -> dict[str, Any]:
        rebuilt = bool(status.get("rebuilt"))
        return {
            "rebuilt": rebuilt,
            "collection": status.get("collection"),
            "count": len(documents),
            "indexed": len(documents) if rebuilt else 0,
            "failed": 0 if rebuilt else len(documents),
            "document_count": len(documents),
            "chunk_count": status.get("chunk_count", 0),
            "error": status.get("error", ""),
            "vector_operation": status,
        }

    async def _caption_images(self, image_paths: list[str | Path]) -> list[dict[str, str]]:
        provider = self._vision_provider()
        if not image_paths or provider is None:
            return []
        return await VisionCaptioner(provider, model=self.image_caption_model).caption_paths(image_paths)

    async def _source_image_captions(self, source: Path, metadata: dict, image_paths: list) -> list[dict]:
        metadata.pop("article_images", None)
        metadata.pop("image_captions", None)
        assets = local_article_images(source)
        if assets:
            metadata["article_images"] = [str(p.relative_to(source.parent)) for p in assets]
        elif self.multimodal_enabled and source.suffix.lower() in {".md", ".markdown"}:
            assets = list(markdown_image_files(source).values())
        raster = [str(p) for p in assets if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".gif", ".webp"}]
        captions = await self._caption_images(list(dict.fromkeys([*image_paths, *raster])))
        if captions:
            metadata["image_captions"] = captions
        return captions

    def _vision_provider(self) -> Any | None:
        if not self.multimodal_enabled:
            return None
        try:
            return self._gateway.agent_loop.provider
        except AttributeError:
            return None

    @staticmethod
    def _image_refs(text: str) -> list[str]:
        return [match.strip() for match in re.findall(r"\[IMAGE:\s*([^\]]+)\]", text)]

    @staticmethod
    def _format_image_captions(captions: list[dict[str, str]]) -> str:
        if not captions:
            return ""
        lines = ["\n<image_captions>"]
        for item in captions:
            lines.append(f"<image path=\"{item.get('path', '')}\">")
            lines.append(item.get("caption", ""))
            lines.append("</image>")
        lines.append("</image_captions>")
        return "\n".join(lines)
