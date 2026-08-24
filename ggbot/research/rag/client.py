"""RAG client for ggbot's embedded local knowledge base."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ggbot.bus.events import AgentMessage, MessageRole
from ggbot.research.rag.embeddings import EmbeddingProvider, create_embedding_provider
from ggbot.research.rag.local import LocalDocument, LocalRAGStore, LocalSearchHit
from ggbot.research.rag.query import ProcessedQuery, QueryProcessor
from ggbot.research.rag.vector import ChromaVectorIndex
from ggbot.research.rag.vision import VisionCaptioner


def _metadata_equals(actual: Any, expected: Any) -> bool:
    return str(actual or "").casefold() == str(expected or "").casefold()


def _metadata_list_intersects(actual: Any, expected: Any) -> bool:
    if isinstance(expected, str):
        expected_values = [item.strip() for item in expected.split(",") if item.strip()]
    else:
        expected_values = [str(item).strip() for item in (expected or []) if str(item).strip()]
    if isinstance(actual, str):
        actual_values = [item.strip() for item in actual.split(",") if item.strip()]
    elif isinstance(actual, list):
        actual_values = [str(item).strip() for item in actual if str(item).strip()]
    else:
        actual_values = []
    return bool({item.casefold() for item in actual_values}.intersection(
        item.casefold() for item in expected_values
    ))


@dataclass
class SearchResult:
    """A single RAG search result."""

    chunk_id: str
    document_id: str
    text: str
    score: float
    page: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    bm25_score: float = 0.0
    dense_score: float = 0.0
    rrf_score: float = 0.0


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


class RAGClient:
    """Self-contained local RAG client.

    This client keeps the high-level paper-search API but uses ggbot's own
    JSONL-backed local store so a copied ggbot checkout can ingest and search
    papers without launching any separate retrieval process.
    """

    def __init__(
        self,
        gateway: Any = None,
        workspace: Path | None = None,
        embedding_provider: EmbeddingProvider | None = None,
        vector_index: Any = None,
    ) -> None:
        self._gateway = gateway
        config = None
        if workspace is None and gateway is not None:
            try:
                config = gateway.agent_loop.config
                workspace = config.workspace_path
            except AttributeError:
                workspace = None
        self.workspace = workspace or Path.home() / ".ggbot" / "workspace"
        research = getattr(config, "research", None)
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
        captions = await self._caption_images(image_paths or [])
        enriched_metadata = dict(metadata or {})
        if captions:
            enriched_metadata["image_captions"] = captions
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
        self._sync_document_to_vector_index(doc.doc_id, collection=collection)
        return doc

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
        captions = await self._caption_images(image_paths or [])
        if captions:
            text = (text.rstrip() + "\n\n" + self._format_image_captions(captions)).strip()
            metadata = {**(metadata or {}), "image_captions": captions}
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
        self._sync_document_to_vector_index(doc.doc_id, collection=collection)
        return doc

    async def search(
        self,
        query: str,
        top_k: int = 5,
        collection: str | None = None,
        mode: str | None = None,
        filters: dict[str, Any] | None = None,
        document_id: str | None = None,
    ) -> list[SearchResult]:
        processed = self.query_processor.process(query)
        if filters:
            processed.filters.update({k: v for k, v in filters.items() if v not in (None, "", [])})
        effective_collection = (
            collection
            if collection is not None
            else processed.filters.get("collection")
        )
        search_query = processed.search_query or query
        query_embedding = None
        if self.embedding_provider is not None:
            query_embedding = await self.embedding_provider.embed_query(search_query)
        candidate_k = max(top_k, self.rerank_top_k if self.rerank_method != "none" else top_k)
        retrieval_mode = (mode or self.retrieval_mode).lower()
        self._require_configured_vector_store(
            retrieval_mode,
            query_embedding=query_embedding,
        )
        hits = self._search_store(
            search_query,
            top_k=candidate_k,
            collection=effective_collection,
            document_id=document_id,
            query_embedding=query_embedding,
            mode=retrieval_mode,
        )
        hits = self._apply_metadata_filters(hits, processed)
        hits = await self._rerank(search_query, hits, top_k=top_k)
        return [
            SearchResult(
                chunk_id=hit.chunk_id,
                document_id=hit.document_id,
                text=hit.text,
                score=hit.score,
                page=hit.metadata.get("page"),
                metadata=hit.metadata,
                bm25_score=hit.bm25_score,
                dense_score=hit.dense_score,
                rrf_score=hit.rrf_score,
            )
            for hit in hits
        ]

    async def explain_search(
        self,
        query: str,
        top_k: int = 5,
        collection: str | None = None,
        mode: str | None = None,
        filters: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        processed = self.query_processor.process(query)
        if filters:
            processed.filters.update({k: v for k, v in filters.items() if v not in (None, "", [])})
        results = await self.search(
            query,
            top_k=top_k,
            collection=collection,
            mode=mode,
            filters=filters,
        )
        return {
            "query": {
                "original": processed.original_query,
                "search_query": processed.search_query,
                "keywords": processed.keywords,
                "filters": processed.filters,
                "collection": (
                    collection
                    if collection is not None
                    else processed.filters.get("collection")
                ),
            },
            "retrieval": {
                "mode": mode or self.retrieval_mode,
                "rerank_method": self.rerank_method,
                "top_k": top_k,
                "vector_store_provider": self.vector_store_provider,
            },
            "results": [result.__dict__ for result in results],
        }

    async def list_collections(self, include_stats: bool = False) -> list[dict[str, Any]]:
        return self.store.list_collections(include_stats=include_stats)

    async def stats(self, collection: str | None = None) -> dict[str, Any]:
        stats = self.store.stats(collection=collection)
        stats["retrieval_mode"] = self.retrieval_mode
        stats["rerank_method"] = self.rerank_method
        stats["multimodal_enabled"] = self.multimodal_enabled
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
        try:
            reindexed = self.store.ingest_path(
                source,
                collection=effective_collection,
                document_id=doc_id,
                title=title or str(getattr(doc, "title", "") or doc_id),
                metadata=effective_metadata,
            )
            await self._embed_document_chunks(reindexed.doc_id, collection=reindexed.collection)
        except Exception as exc:
            return {
                "doc_id": doc_id,
                "indexed": False,
                "error": f"content or embedding rebuild failed: {type(exc).__name__}: {exc}",
            }
        delete_status = self._delete_document_from_vector_index(
            reindexed.doc_id,
            collection=None,
        )
        if delete_status.get("status") == "failed":
            return {
                "doc_id": reindexed.doc_id,
                "indexed": False,
                "error": delete_status.get("error", "vector delete failed"),
                "vector_operation": delete_status,
            }
        upsert_status = self._sync_document_to_vector_index(
            reindexed.doc_id,
            collection=reindexed.collection,
        )
        if self.vector_store_provider == "chroma" and not upsert_status.get("indexed"):
            return {
                "doc_id": reindexed.doc_id,
                "indexed": False,
                "error": upsert_status.get("error", "vector upsert failed"),
                "vector_operation": upsert_status,
            }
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

    async def reindex_all(self, collection: str | None = None) -> dict[str, Any]:
        return await self.rebuild_vector_index(collection=collection, refresh_embeddings=False)

    async def rebuild_vector_index(
        self,
        *,
        collection: str | None = None,
        refresh_embeddings: bool = False,
        papers: list[Any] | None = None,
    ) -> dict[str, Any]:
        """Safely replace collection/all Chroma data from local RAG chunks."""
        recovery = await self._recover_missing_paper_documents(papers or [])
        documents = self.store.list_documents(collection=collection)
        chunks = self.store.list_chunks(collection=collection)
        all_chunks = self.store.list_chunks()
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
        if self.vector_index is None or not hasattr(self.vector_index, "rebuild"):
            status = self._record_vector_status({
                **operation,
                "status": "failed",
                "rebuilt": False,
                "error": "configured vector index does not support safe rebuild",
            })
            output = self._rebuild_result(status, documents)
            output["recovery"] = recovery
            return output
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
                embeddings: dict[str, list[float]] = {}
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
                self.store.update_chunk_embeddings(embeddings)
                chunks = self.store.list_chunks(collection=collection)
                all_chunks = self.store.list_chunks()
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
            result = self.vector_index.rebuild(all_chunks, collection=collection)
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
    ) -> dict[str, Any]:
        """Recover PaperStore entries missing from LocalRAGStore before rebuild."""
        recovered: list[str] = []
        recovered_items: list[dict[str, Any]] = []
        already_indexed: list[str] = []
        skipped_without_source: list[str] = []
        failures: list[dict[str, str]] = []
        for paper in papers:
            paper_id = str(getattr(paper, "paper_id", "") or "").strip()
            if not paper_id:
                continue
            current_document = self.store.get_document_summary(paper_id)
            extra = dict(getattr(paper, "extra", {}) or {})
            candidates = [
                str(extra.get("parsed_text_path", "") or ""),
                str(getattr(paper, "pdf_path", "") or ""),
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
                if sources_match:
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
            try:
                document = self.store.ingest_path(
                    existing_source,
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
                await self._embed_document_chunks(
                    document.doc_id,
                    collection=document.collection,
                )
                recovered.append(paper_id)
                recovered_items.append({
                    "paper_id": paper_id,
                    "chunk_count": len(
                        self.store.get_document_chunks(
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

    async def evaluate(
        self,
        cases: list[dict[str, Any]],
        *,
        top_k: int = 10,
        collection: str | None = None,
    ) -> dict[str, Any]:
        query_results: list[dict[str, Any]] = []
        reciprocal_ranks: list[float] = []
        hits = 0
        for case in cases:
            query = str(case.get("query", ""))
            expected_docs = {str(item) for item in case.get("expected_document_ids", [])}
            expected_chunks = {str(item) for item in case.get("expected_chunk_ids", [])}
            results = await self.search(query, top_k=top_k, collection=collection)
            rank = 0
            for index, result in enumerate(results, 1):
                if result.document_id in expected_docs or result.chunk_id in expected_chunks:
                    rank = index
                    break
            hit = rank > 0
            hits += int(hit)
            reciprocal_ranks.append(1.0 / rank if rank else 0.0)
            query_results.append({
                "query": query,
                "hit": hit,
                "rank": rank,
                "retrieved_document_ids": [result.document_id for result in results],
                "retrieved_chunk_ids": [result.chunk_id for result in results],
            })
        total = len(cases)
        return {
            "query_count": total,
            "recall_at_k": (hits / total) if total else 0.0,
            "mrr": (sum(reciprocal_ranks) / total) if total else 0.0,
            "top_k": top_k,
            "results": query_results,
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
        self._delete_document_from_vector_index(doc_id, collection=None)
        return self.store.remove_document(doc_id, collection=collection)

    async def update_document_metadata(
        self,
        doc_id: str,
        *,
        collection: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> bool:
        old_doc = self.store.get_document_summary(doc_id)
        old_collection = old_doc.collection if old_doc is not None else None
        updated = self.store.update_document_metadata(
            doc_id,
            collection=collection,
            metadata=metadata,
        )
        if updated:
            doc = self.store.get_document_summary(doc_id)
            if doc is not None:
                if collection is not None and old_collection != doc.collection:
                    self._delete_document_from_vector_index(doc_id, collection=old_collection)
                self._sync_document_to_vector_index(doc_id, collection=doc.collection)
        return updated

    async def get_document_text(
        self,
        doc_id: str,
        collection: str | None = None,
        max_chars: int = 50000,
    ) -> str:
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

    def _search_store(
        self,
        query: str,
        *,
        top_k: int,
        collection: str | None,
        document_id: str | None,
        query_embedding: list[float] | None,
        mode: str,
    ) -> list[LocalSearchHit]:
        if mode == "bm25":
            return self.store.bm25_search(
                query,
                top_k=top_k,
                collection=collection,
                document_id=document_id,
            )
        if self.vector_store_provider == "chroma" and mode == "dense":
            return self._vector_dense_search(
                query_embedding or [],
                top_k=top_k,
                collection=collection,
                document_id=document_id,
            )
        if self.vector_store_provider == "chroma" and mode == "hybrid":
            return self._vector_hybrid_search(
                query,
                query_embedding or [],
                top_k=top_k,
                collection=collection,
                document_id=document_id,
            )
        if mode == "dense" and self._can_use_vector_index(query_embedding):
            return self._vector_dense_search(
                query_embedding or [],
                top_k=top_k,
                collection=collection,
                document_id=document_id,
            )
        if mode == "hybrid" and self._can_use_vector_index(query_embedding):
            return self._vector_hybrid_search(
                query,
                query_embedding or [],
                top_k=top_k,
                collection=collection,
                document_id=document_id,
            )
        return self.store.search(
            query,
            top_k=top_k,
            collection=collection,
            document_id=document_id,
            query_embedding=query_embedding,
            mode=mode,
        )

    def _require_configured_vector_store(
        self,
        mode: str,
        *,
        query_embedding: list[float] | None,
    ) -> None:
        """Reject unavailable configured retrieval instead of changing modes."""
        if mode not in {"dense", "hybrid"}:
            return
        if self.vector_store_provider != "chroma":
            return
        if self.embedding_provider is None or not query_embedding:
            raise RuntimeError(
                f"RAG retrieval mode '{mode}' requires a query embedding; "
                "automatic BM25/local fallback is disabled"
            )
        if self.vector_index is None:
            raise RuntimeError(
                f"RAG retrieval mode '{mode}' requires Chroma; "
                "automatic BM25/local fallback is disabled"
            )
        try:
            available = bool(self.vector_index.available)
        except Exception as exc:
            raise RuntimeError(
                f"Chroma availability check failed: {type(exc).__name__}: {exc}; "
                "automatic fallback is disabled"
            ) from exc
        if not available:
            status = getattr(self.vector_index, "status", {})
            raise RuntimeError(
                f"Chroma is unavailable: {status}; automatic fallback is disabled"
            )

    def _can_use_vector_index(self, query_embedding: list[float] | None) -> bool:
        if self.vector_index is None or not query_embedding:
            return False
        try:
            return bool(self.vector_index.available)
        except Exception:
            return False

    def _vector_dense_search(
        self,
        query_embedding: list[float],
        *,
        top_k: int,
        collection: str | None,
        document_id: str | None = None,
    ) -> list[LocalSearchHit]:
        if document_id is not None:
            document_chunks = self.store.get_document_chunks(
                document_id,
                collection=collection,
            )
            if not document_chunks:
                return []
            top_k = min(top_k, len(document_chunks))
        collections = [collection] if collection is not None else [
            item["name"] for item in self.store.list_collections(include_stats=False)
        ]
        collections = [
            item
            for item in collections
            if item is not None and self.store.count_chunks(collection=item) > 0
        ]
        if not collections:
            return []
        search_kwargs: dict[str, Any] = {
            "top_k": top_k,
            "collections": collections,
        }
        if document_id is not None:
            search_kwargs["document_id"] = document_id
        vector_hits = self.vector_index.search(query_embedding, **search_kwargs)
        hits: list[LocalSearchHit] = []
        seen_chunk_ids: set[str] = set()
        for vector_hit in vector_hits:
            if vector_hit.chunk_id in seen_chunk_ids:
                continue
            chunk = self.store.get_chunk(vector_hit.chunk_id)
            if chunk is None:
                continue
            if collection is not None and chunk.collection != collection:
                continue
            if document_id is not None and chunk.document_id != document_id:
                continue
            seen_chunk_ids.add(vector_hit.chunk_id)
            hits.append(LocalSearchHit(
                chunk_id=chunk.chunk_id,
                document_id=chunk.document_id,
                text=chunk.text,
                score=vector_hit.score,
                metadata=chunk.metadata,
                dense_score=vector_hit.score,
            ))
        return hits[:top_k]

    def _vector_hybrid_search(
        self,
        query: str,
        query_embedding: list[float],
        *,
        top_k: int,
        collection: str | None,
        document_id: str | None = None,
        rrf_k: int = 60,
    ) -> list[LocalSearchHit]:
        bm25_hits = self.store.bm25_search(
            query,
            top_k=max(top_k * 4, 20),
            collection=collection,
            document_id=document_id,
        )
        dense_hits = self._vector_dense_search(
            query_embedding,
            top_k=max(top_k * 4, 20),
            collection=collection,
            document_id=document_id,
        )
        fused: dict[str, dict[str, float]] = {}
        for rank, hit in enumerate(bm25_hits, 1):
            item = fused.setdefault(hit.chunk_id, {"rrf": 0.0, "bm25": 0.0, "dense": 0.0})
            item["rrf"] += 1.0 / (rrf_k + rank)
            item["bm25"] = hit.bm25_score
        for rank, hit in enumerate(dense_hits, 1):
            item = fused.setdefault(hit.chunk_id, {"rrf": 0.0, "bm25": 0.0, "dense": 0.0})
            item["rrf"] += 1.0 / (rrf_k + rank)
            item["dense"] = hit.dense_score
        ranked = sorted(fused.items(), key=lambda item: (-item[1]["rrf"], item[0]))[:top_k]
        hits: list[LocalSearchHit] = []
        for chunk_id, scores in ranked:
            chunk = self.store.get_chunk(chunk_id)
            if chunk is None:
                continue
            hits.append(LocalSearchHit(
                chunk_id=chunk.chunk_id,
                document_id=chunk.document_id,
                text=chunk.text,
                score=scores["rrf"],
                metadata=chunk.metadata,
                bm25_score=scores["bm25"],
                dense_score=scores["dense"],
                rrf_score=scores["rrf"],
            ))
        return hits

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

    @staticmethod
    def _apply_metadata_filters(hits: list[Any], processed: ProcessedQuery) -> list[Any]:
        tags = processed.filters.get("tags") or []
        doc_type = processed.filters.get("doc_type")
        source_path = processed.filters.get("source_path")
        source_type = processed.filters.get("source_type")
        evidence_type = processed.filters.get("evidence_type")
        authority_level = processed.filters.get("authority_level")
        organization = processed.filters.get("organization")
        topic_tags = processed.filters.get("topic_tags") or []
        tech_stack = processed.filters.get("tech_stack") or []
        implementation_status = processed.filters.get("implementation_status")
        version = processed.filters.get("version")
        if not any([
            tags,
            doc_type,
            source_path,
            source_type,
            evidence_type,
            authority_level,
            organization,
            topic_tags,
            tech_stack,
            implementation_status,
            version,
        ]):
            return hits
        filtered = []
        for hit in hits:
            metadata = hit.metadata or {}
            if tags:
                if not _metadata_list_intersects(metadata.get("tags", []), tags):
                    continue
            if doc_type and metadata.get("doc_type") != doc_type:
                continue
            if source_path and source_path not in str(metadata.get("source_path", "")):
                continue
            if source_type and not _metadata_equals(metadata.get("source_type"), source_type):
                continue
            if evidence_type and not _metadata_equals(metadata.get("evidence_type"), evidence_type):
                continue
            if authority_level and not _metadata_equals(metadata.get("authority_level"), authority_level):
                continue
            if organization and organization.casefold() not in str(metadata.get("organization", "")).casefold():
                continue
            if topic_tags and not _metadata_list_intersects(metadata.get("topic_tags", []), topic_tags):
                continue
            if tech_stack and not _metadata_list_intersects(metadata.get("tech_stack", []), tech_stack):
                continue
            if implementation_status and not _metadata_equals(
                metadata.get("implementation_status"),
                implementation_status,
            ):
                continue
            if version and version.casefold() not in str(metadata.get("version", "")).casefold():
                continue
            filtered.append(hit)
        return filtered

    async def _rerank(self, query: str, hits: list[Any], *, top_k: int) -> list[Any]:
        method = self.rerank_method.lower()
        if method == "llm":
            ranked_ids = await self._llm_rerank(query, hits)
            if ranked_ids:
                by_id = {hit.chunk_id: hit for hit in hits}
                ordered = [by_id[cid] for cid in ranked_ids if cid in by_id]
                ordered.extend(hit for hit in hits if hit.chunk_id not in ranked_ids)
                return ordered[:top_k]
        if method == "cross_encoder":
            reranked = self._cross_encoder_rerank(query, hits)
            if reranked:
                return reranked[:top_k]
        return hits[:top_k]

    async def _llm_rerank(self, query: str, hits: list[Any]) -> list[str]:
        provider = None
        try:
            provider = self._gateway.agent_loop.provider
        except AttributeError:
            return []
        choices = "\n".join(
            f"{i}. id={hit.chunk_id}\n{hit.text[:700]}"
            for i, hit in enumerate(hits[: self.rerank_top_k], 1)
        )
        messages = [
            AgentMessage(
                role=MessageRole.SYSTEM,
                content=(
                    "You are a retrieval reranker. Return only chunk IDs, one per line, "
                    "ordered from most relevant to least relevant."
                ),
            ),
            AgentMessage(role=MessageRole.USER, content=f"Query: {query}\n\nCandidates:\n{choices}"),
        ]
        try:
            response = await provider.chat(messages, tools=None, temperature=0.0, max_tokens=512)
        except Exception:
            return []
        raw = response.content or ""
        valid = {hit.chunk_id for hit in hits}
        ordered: list[str] = []
        for line in raw.splitlines():
            chunk_id = line.strip().strip("-*` ")
            if chunk_id in valid and chunk_id not in ordered:
                ordered.append(chunk_id)
        return ordered

    def _cross_encoder_rerank(self, query: str, hits: list[Any]) -> list[Any]:
        try:
            from sentence_transformers import CrossEncoder  # type: ignore[import-not-found]
        except ImportError:
            return []
        try:
            model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
            pairs = [(query, hit.text) for hit in hits[: self.rerank_top_k]]
            scores = model.predict(pairs)
        except Exception:
            return []
        reranked = list(hits[: self.rerank_top_k])
        for hit, score in zip(reranked, scores):
            hit.score = float(score)
        reranked.sort(key=lambda hit: (-hit.score, hit.chunk_id))
        reranked.extend(hits[self.rerank_top_k:])
        return reranked

    async def _caption_images(self, image_paths: list[str | Path]) -> list[dict[str, str]]:
        provider = self._vision_provider()
        if not image_paths or provider is None:
            return []
        return await VisionCaptioner(provider, model=self.image_caption_model).caption_paths(image_paths)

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
