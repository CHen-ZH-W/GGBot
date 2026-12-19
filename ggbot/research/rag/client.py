"""RAG client for ggbot's embedded local knowledge base."""

from __future__ import annotations

import asyncio
import logging
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from typing import Any

from ggbot.bus.events import AgentMessage, MessageRole
from ggbot.research.rag.local import LocalSearchHit
from ggbot.research.rag.query import ProcessedQuery

from . import colpali
from .document_index import DocumentIndex, DocumentSummary
from .embeddings import DEFAULT_RERANKER_MODEL, model_source

_visual_status = ContextVar("ggbot_colpali_query", default=None)
_log = logging.getLogger(__name__)

__all__ = [
    "DocumentSummary",
    "RAGClient",
    "SearchResult",
]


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


class RAGClient(DocumentIndex):
    """Self-contained local RAG client.

    This client keeps the high-level paper-search API but uses ggbot's own
    JSONL-backed local store so a copied ggbot checkout can ingest and search
    papers without launching any separate retrieval process.
    """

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
        retrieval_mode = (mode or self.retrieval_mode).lower()
        candidate_k = max(top_k, self.rerank_top_k if self.rerank_method != "none" else top_k)
        metadata_filtered = any(key != "collection" for key in processed.filters)
        _visual_status.set(None)
        research = getattr(self, "research", None)
        docs = []
        if retrieval_mode == "hybrid" and research is not None and getattr(research, "colpali_enabled", True):
            docs = self.store.list_documents(collection=effective_collection)
            docs = [d for d in docs if document_id is None or d.doc_id == document_id]
            docs = self._apply_metadata_filters(docs, processed)
        if retrieval_mode == "hybrid" and (self.embedding_provider is not None or metadata_filtered):
            hits = await self._parallel_hybrid_search(
                search_query, candidate_k, effective_collection, document_id, processed,
                docs if self.embedding_provider is not None else [],
            )
        else:
            query_embedding = None
            if retrieval_mode != "bm25" and self.embedding_provider is not None:
                query_embedding = await self.embedding_provider.embed_query(search_query)
            self._require_configured_vector_store(retrieval_mode, query_embedding=query_embedding)
            scope_k = candidate_k
            if metadata_filtered:
                scope_k = max(scope_k, self.store.count_chunks(collection=effective_collection))
            hits = self._search_store(
                search_query,
                top_k=scope_k,
                collection=effective_collection,
                document_id=document_id,
                query_embedding=query_embedding,
                mode=retrieval_mode,
            )
        hits = self._apply_metadata_filters(hits, processed)[:candidate_k]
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

    async def _parallel_hybrid_search(self, query, limit, collection, document_id, processed, docs):
        indexes, errors = colpali.active_indexes(self.workspace, docs)
        has_visual = bool(indexes or errors)
        text_k = max(limit, 30) if has_visual else limit
        branch_k = max(20, text_k * 4)
        # Native BM25 holds the JSONL store lock during scoring. Capture the Chroma scope
        # before dispatch, so its ANN lookup can run while that lock is held.
        if any(k != "collection" for k in processed.filters):
            # Native branches accept a collection/document filter. For other metadata
            # filters retain every candidate until those filters have been applied.
            branch_k = max(branch_k, self.store.count_chunks(collection=collection))
        dense_k = branch_k
        collections = None
        if self.vector_index is not None:
            if has_visual:
                collections = sorted({d.collection for d in docs})
            else:
                collections, dense_k = self._dense_scope(collection, document_id, branch_k)

        async def dense():
            vector = await self.embedding_provider.embed_query(query) if self.embedding_provider is not None else None
            self._require_configured_vector_store("hybrid", query_embedding=vector)
            if self._can_use_vector_index(vector):
                hits = await asyncio.to_thread(
                    self._vector_dense_search,
                    vector,
                    top_k=dense_k,
                    collection=collection,
                    document_id=document_id,
                    scoped_collections=collections,
                )
            else:
                hits = await asyncio.to_thread(
                    self.store.dense_search,
                    query,
                    query_embedding=vector,
                    top_k=branch_k,
                    collection=collection,
                    document_id=document_id,
                )
            return vector, hits

        sparse_search = asyncio.to_thread(
            self.store.bm25_search, query, top_k=branch_k, collection=collection, document_id=document_id
        )
        if not has_visual:
            sparse, (_, dense_hits) = await asyncio.gather(sparse_search, dense())
            branch_limit = max(20, limit * 4)
            return self._fuse_text_hits(
                self._apply_metadata_filters(sparse, processed)[:branch_limit],
                self._apply_metadata_filters(dense_hits, processed)[:branch_limit], limit,
            )
        sparse, (vector, dense_hits), pages = await asyncio.gather(
            sparse_search, dense(), colpali.search_pages(self.research, query, indexes)
        )
        allowed = {d.doc_id for d in docs}

        def filtered(hits):
            return self._apply_metadata_filters([h for h in hits if h.document_id in allowed], processed)

        visual, mapping_errors = [], []
        if pages["hits"]:
            visual, mapping_errors = await asyncio.to_thread(
                colpali.rank_page_chunks,
                self.store,
                indexes,
                pages["hits"],
                vector,
                collection,
                filtered,
            )
        errors = [*errors, *pages["errors"], *mapping_errors]
        _visual_status.set(
            dict(
                indexed_documents=len(indexes),
                retrieved_pages=len(pages["hits"]),
                mapped_chunks=len(visual),
                errors=errors,
            )
        )
        if errors:
            _log.warning("ColPali retrieval: %s", errors)
        sparse = filtered(sparse)
        dense_hits = filtered(dense_hits)
        branch_limit = text_k * 4 if visual else max(20, limit * 4)
        text = self._fuse_text_hits(sparse[:branch_limit], dense_hits[:branch_limit], text_k)
        hits = colpali.fuse_hits(text, visual, limit)
        if errors:
            hits = [replace(h, metadata={**h.metadata, "colpali_errors": errors}) for h in hits]
        return hits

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
                **({"colpali": _visual_status.get()} if _visual_status.get() is not None else {}),
            },
            "results": [result.__dict__ for result in results],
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
        recalls: list[float] = []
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
            matched_docs = expected_docs.intersection(result.document_id for result in results)
            matched_chunks = expected_chunks.intersection(result.chunk_id for result in results)
            relevant_count = len(expected_docs) + len(expected_chunks)
            retrieved_relevant_count = len(matched_docs) + len(matched_chunks)
            recall = retrieved_relevant_count / relevant_count if relevant_count else 0.0
            recalls.append(recall)
            reciprocal_ranks.append(1.0 / rank if rank else 0.0)
            query_results.append({
                "query": query,
                "hit": hit,
                "rank": rank,
                "recall_at_k": recall,
                "relevant_count": relevant_count,
                "retrieved_relevant_count": retrieved_relevant_count,
                "retrieved_document_ids": [result.document_id for result in results],
                "retrieved_chunk_ids": [result.chunk_id for result in results],
            })
        total = len(cases)
        return {
            "query_count": total,
            "recall_at_k": (sum(recalls) / total) if total else 0.0,
            "hit_rate_at_k": (hits / total) if total else 0.0,
            "mrr": (sum(reciprocal_ranks) / total) if total else 0.0,
            "top_k": top_k,
            "results": query_results,
        }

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

    def _dense_scope(self, collection, document_id, top_k):
        if document_id is not None:
            document_chunks = self.store.get_document_chunks(
                document_id,
                collection=collection,
            )
            if not document_chunks:
                return [], 0
            top_k = min(top_k, len(document_chunks))
        collections = [collection] if collection is not None else [
            item["name"] for item in self.store.list_collections(include_stats=False)
        ]
        collections = [
            item
            for item in collections
            if item is not None and self.store.count_chunks(collection=item) > 0
        ]
        return collections, top_k

    def _vector_dense_search(
        self,
        query_embedding: list[float],
        *,
        top_k: int,
        collection: str | None,
        document_id: str | None = None,
        scoped_collections: list[str] | None = None,
    ) -> list[LocalSearchHit]:
        collections = scoped_collections
        if collections is None:
            collections, top_k = self._dense_scope(collection, document_id, top_k)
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
        chunks = self.store.get_chunks_by_id([hit.chunk_id for hit in vector_hits])
        for vector_hit in vector_hits:
            if vector_hit.chunk_id in seen_chunk_ids:
                continue
            chunk = chunks.get(vector_hit.chunk_id)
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
        return self._fuse_text_hits(bm25_hits, dense_hits, top_k, rrf_k)

    @staticmethod
    def _fuse_text_hits(bm25_hits, dense_hits, top_k, rrf_k=60):
        scores = {}
        hits = {}
        dense_scores = {h.chunk_id: h.dense_score for h in dense_hits}
        sparse_scores = {h.chunk_id: h.bm25_score for h in bm25_hits}
        for group in (bm25_hits, dense_hits):
            for rank, hit in enumerate(group, 1):
                hits.setdefault(hit.chunk_id, hit)
                scores[hit.chunk_id] = scores.get(hit.chunk_id, 0.0) + 1.0 / (rrf_k + rank)
        ids = sorted(scores, key=lambda i: (-scores[i], i))[:top_k]
        return [
            replace(
                hits[i],
                score=scores[i],
                rrf_score=scores[i],
                bm25_score=sparse_scores.get(i, 0.0),
                dense_score=dense_scores.get(i, 0.0),
            )
            for i in ids
        ]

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
            model = CrossEncoder(model_source(DEFAULT_RERANKER_MODEL))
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
