"""Register retrieval endpoints."""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, HTTPException

from ggbot.research.papers.evidence import PaperEvidence, has_retrieval_evidence

from .paper_support import _body_list, _paper_extra_matches_filters


def register_retrieval(app: FastAPI, gateway: Any) -> None:
    paper_store = getattr(gateway, "_paper_store", None)
    rag_client = getattr(gateway, "_rag_client", None)

    # ------------------------------------------------------------------
    # GET /api/research/search
    # ------------------------------------------------------------------
    @app.get("/api/research/search")
    async def search_papers(
        query: str = "",
        top_k: int = 10,
        collection: str | None = None,
        debug: bool = False,
        source_type: str | None = None,
        evidence_type: str | None = None,
        authority_level: str | None = None,
        organization: str | None = None,
        topic_tags: str | None = None,
        tech_stack: str | None = None,
    ):
        if paper_store is None:
            return {"results": [], "count": 0}
        filters = {
            "source_type": source_type,
            "evidence_type": evidence_type,
            "authority_level": authority_level,
            "organization": organization,
            "topic_tags": _body_list(topic_tags or ""),
            "tech_stack": _body_list(tech_stack or ""),
        }
        filters = {key: value for key, value in filters.items() if value not in (None, "", [])}
        if rag_client is not None and query.strip():
            catalogs = {}
            def with_evidence(row):
                meta = row.get("metadata") or {}
                if not has_retrieval_evidence(meta):
                    return row
                doc = row["document_id"]
                if doc not in catalogs:
                    catalogs[doc] = PaperEvidence.current(rag_client, paper_store.get(doc))
                catalog = catalogs[doc]
                location = catalog.location(meta) if catalog else None
                return {**row, "linked_objects": catalog.linked(meta) if catalog else [],
                        **({"source_location": location} if location else {})}

            if debug:
                explained = await rag_client.explain_search(
                    query=query,
                    top_k=top_k,
                    collection=collection,
                    filters=filters,
                )
                return {
                    "results": [with_evidence(row) for row in explained["results"]],
                    "count": len(explained["results"]),
                    "source": "local_rag",
                    "debug": {
                        "query": explained["query"],
                        "retrieval": explained["retrieval"],
                    },
                }
            rag_results = await rag_client.search(
                query=query,
                top_k=top_k,
                collection=collection,
                filters=filters,
            )
            if rag_results:
                return {
                    "results": [
                        with_evidence({
                            "chunk_id": r.chunk_id,
                            "document_id": r.document_id,
                            "text": r.text,
                            "score": r.score,
                            "bm25_score": r.bm25_score,
                            "dense_score": r.dense_score,
                            "rrf_score": r.rrf_score,
                            "metadata": r.metadata,
                        })
                        for r in rag_results
                    ],
                    "count": len(rag_results),
                    "source": "local_rag",
                }
        # Local search via tag/title matching
        papers = paper_store.list(collection=collection)
        if filters:
            papers = [
                paper for paper in papers
                if _paper_extra_matches_filters(paper.extra, filters)
            ]
        results = []
        query_lower = query.lower()
        for p in papers:
            score = 0
            if query_lower in p.title.lower():
                score += 10
            if query_lower in p.notes_summary.lower():
                score += 5
            for tag in p.tags:
                if query_lower in tag.lower():
                    score += 3
            if score > 0:
                results.append({**p.to_dict(), "score": score})
        results.sort(key=lambda x: x["score"], reverse=True)
        results = results[:top_k]
        return {"results": results, "count": len(results), "source": "paper_metadata"}

    # ------------------------------------------------------------------
    # GET /api/research/rag/collections
    # ------------------------------------------------------------------
    @app.get("/api/research/rag/collections")
    async def list_rag_collections(include_stats: bool = True):
        if rag_client is None:
            return {"collections": [], "count": 0}
        collections = await rag_client.list_collections(include_stats=include_stats)
        return {"collections": collections, "count": len(collections)}

    # ------------------------------------------------------------------
    # GET /api/research/rag/status
    # ------------------------------------------------------------------
    @app.get("/api/research/rag/status")
    async def rag_status(collection: str | None = None):
        if rag_client is None:
            raise HTTPException(status_code=503, detail="RAG client not available")
        return await rag_client.stats(collection=collection)

    # ------------------------------------------------------------------
    # POST /api/research/rag/cleanup
    # ------------------------------------------------------------------
    @app.post("/api/research/rag/cleanup")
    async def rag_cleanup(body: dict[str, Any]):
        if rag_client is None:
            raise HTTPException(status_code=503, detail="RAG client not available")
        dry_run = bool(body.get("dry_run", True))
        if not dry_run and body.get("confirm_cleanup") is not True:
            raise HTTPException(
                status_code=409,
                detail="confirm_cleanup=true is required to remove redundant collections",
            )
        result = await rag_client.cleanup_redundant_vector_collections(dry_run=dry_run)
        if result.get("error"):
            raise HTTPException(status_code=409, detail=result["error"])
        return result

    # ------------------------------------------------------------------
    # POST /api/research/rag/reindex
    # ------------------------------------------------------------------
    @app.post("/api/research/rag/reindex")
    async def rag_reindex(body: dict[str, Any]):
        from ggbot.research.papers.ingest import mark_indexed, reindex_paper

        if paper_store is None:
            raise HTTPException(status_code=503, detail="Paper store not available")
        if rag_client is None:
            raise HTTPException(status_code=503, detail="RAG client not available")
        collection = body.get("collection") or None
        if body.get("all") is True:
            if collection is None and body.get("confirm_full_rebuild") is not True:
                raise HTTPException(
                    status_code=409,
                    detail=(
                        "confirm_full_rebuild=true is required for a full-library rebuild"
                    ),
                )
            result = await rag_client.rebuild_vector_index(
                collection=collection,
                refresh_embeddings=body.get("refresh_embeddings") is True,
                papers=paper_store.list(collection=collection),
            )
            if not result.get("rebuilt"):
                raise HTTPException(status_code=500, detail=result.get("error", "rebuild failed"))
            for item in (result.get("recovery") or {}).get("recovered_items", []):
                mark_indexed(paper_store, item["paper_id"], item)
            return result
        paper_id = str(body.get("paper_id", "")).strip()
        if not paper_id:
            raise HTTPException(status_code=400, detail="paper_id is required unless all=true")
        paper = paper_store.get(paper_id)
        if paper is None:
            raise HTTPException(status_code=404, detail=f"Paper '{paper_id}' not found")
        result = await reindex_paper(paper_store, rag_client, paper, collection)
        if not result.get("indexed"):
            raise HTTPException(status_code=400, detail=result.get("error", "reindex failed"))
        return result

    # ------------------------------------------------------------------
    # POST /api/research/rag/evaluate
    # ------------------------------------------------------------------
    @app.post("/api/research/rag/evaluate")
    async def rag_evaluate(body: dict[str, Any]):
        if rag_client is None:
            raise HTTPException(status_code=503, detail="RAG client not available")
        cases = body.get("cases", [])
        if not isinstance(cases, list):
            raise HTTPException(status_code=400, detail="cases must be a list")
        return await rag_client.evaluate(
            cases,
            top_k=int(body.get("top_k", 10)),
            collection=body.get("collection") or None,
        )
