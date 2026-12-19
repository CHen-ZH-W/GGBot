"""Register papers endpoints."""

from __future__ import annotations

import logging
import mimetypes
import re
from html import escape
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse

from ggbot.research.papers.article_assets import article_directory, image_references, local_article_images, markdown_image_files, replace_images
from ggbot.research.papers.evidence import PaperEvidence, TableMarkup, valid_id

from .paper_support import (
    _delete_library_file,
    _evidence_update_from_body,
    _http_source_path,
    _read_markdown_library_file,
    _research_workspace,
    _resolve_research_source_path,
    _same_research_source,
)

logger = logging.getLogger(__name__)


def register_papers(app: FastAPI, gateway: Any) -> None:
    paper_store = getattr(gateway, "_paper_store", None)
    rag_client = getattr(gateway, "_rag_client", None)
    memory_store = getattr(gateway, "_research_memory_store", None)

    def mark_sync_failure(paper_id: str) -> None:
        # The user's catalogue edit is authoritative. Keep it and flag the
        # derived index for explicit repair, even across process restarts.
        paper_store.update_metadata(paper_id, extra={"rag_status": {
            "indexed": False, "indexing": False, "status": "failed", "needs_rebuild": True,
            "error": "Metadata changed but index synchronization failed. Rebuild the index.",
        }})

    # ------------------------------------------------------------------
    # GET /api/research/papers
    # ------------------------------------------------------------------
    @app.get("/api/research/papers")
    async def list_papers(
        collection: str | None = None,
        collection_id: str | None = None,
        include_descendants: bool = True,
        status: str | None = None,
        tag: str | None = None,
        limit: int | None = None,
        offset: int = 0,
        sort_by: str = "year",
        sort_direction: str = "desc",
    ):
        if paper_store is None:
            return {"papers": [], "count": 0}
        papers = paper_store.list(
            collection=collection,
            collection_id=collection_id,
            include_descendants=include_descendants,
            status=status,
            tag=tag,
        )
        count = len(papers)
        if limit is not None:
            if not 1 <= limit <= 100 or offset < 0 or sort_by not in {"title", "year", "authors"} or sort_direction not in {"asc", "desc"}:
                raise HTTPException(status_code=400, detail="Invalid pagination or sort parameters")

            def value(paper: Any) -> Any:
                if sort_by == "year":
                    return paper.year or None
                text = ", ".join(paper.authors) if sort_by == "authors" else paper.title
                if not text.strip():
                    return None
                return tuple((0, int(part)) if part.isdigit() else (1, part.casefold()) for part in re.split(r"(\d+)", text))

            present = [paper for paper in papers if value(paper) is not None]
            missing = [paper for paper in papers if value(paper) is None]
            present.sort(key=value, reverse=sort_direction == "desc")
            papers = (present + missing)[offset:offset + limit]
        return {
            "papers": [p.to_dict() for p in papers],
            "count": count,
        }

    # ------------------------------------------------------------------
    # GET /api/research/papers/collections
    # ------------------------------------------------------------------
    @app.get("/api/research/papers/collections")
    async def list_paper_collections():
        if paper_store is None:
            return {"collections": [], "count": 0}
        collections = paper_store.list_collections()
        return {"collections": collections, "count": len(collections)}

    # ------------------------------------------------------------------
    # POST /api/research/papers/collections
    # ------------------------------------------------------------------
    @app.post("/api/research/papers/collections")
    async def create_paper_collection(body: dict[str, Any]):
        if paper_store is None:
            raise HTTPException(status_code=503, detail="Paper store not available")
        name = str(body.get("name", "")).strip()
        if not name:
            raise HTTPException(status_code=400, detail="name is required")
        parent_id = body.get("parent_id")
        if parent_id is not None:
            parent_id = str(parent_id).strip() or None
        try:
            collection = paper_store.create_collection(name, parent_id=parent_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return collection

    # ------------------------------------------------------------------
    # PATCH /api/research/papers/collections/{collection_id}
    # ------------------------------------------------------------------
    @app.patch("/api/research/papers/collections/{collection_id}")
    async def update_paper_collection(collection_id: str, body: dict[str, Any]):
        if paper_store is None:
            raise HTTPException(status_code=503, detail="Paper store not available")
        if paper_store.get_collection(collection_id) is None:
            raise HTTPException(status_code=404, detail="Collection not found")
        old_locations = {
            paper.paper_id: paper.collection
            for paper in paper_store.papers_in_collection(collection_id)
        }
        kwargs: dict[str, Any] = {}
        if "name" in body:
            kwargs["name"] = str(body.get("name", ""))
        if "parent_id" in body:
            raw_parent = body.get("parent_id")
            kwargs["parent_id"] = str(raw_parent).strip() if raw_parent else None
        try:
            collection = paper_store.update_collection(collection_id, **kwargs)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        rag_updated = 0
        failed = []
        if rag_client is not None:
            for paper in paper_store.papers_in_collection(collection_id):
                if old_locations.get(paper.paper_id) == paper.collection:
                    continue
                try:
                    updated = await rag_client.update_document_metadata(
                        paper.paper_id,
                        collection=paper.collection,
                        metadata={"collection_id": paper.collection_id},
                    )
                    rag_updated += int(bool(updated))
                except Exception:
                    logger.exception("Failed to sync renamed collection for paper %s", paper.paper_id)
                    mark_sync_failure(paper.paper_id)
                    failed.append(paper.paper_id)
        return {**collection, "rag_updated": rag_updated, "rag_failed_ids": failed}

    # ------------------------------------------------------------------
    # DELETE /api/research/papers/collections/{collection_id}
    # ------------------------------------------------------------------
    @app.delete("/api/research/papers/collections/{collection_id}")
    async def delete_paper_collection(collection_id: str):
        if paper_store is None:
            raise HTTPException(status_code=503, detail="Paper store not available")
        if paper_store.get_collection(collection_id) is None:
            raise HTTPException(status_code=404, detail="Collection not found")
        affected_papers = list(paper_store.papers_in_collection(collection_id))
        try:
            result = paper_store.delete_collection(collection_id)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        rag_updated = 0
        failed = []
        if rag_client is not None:
            for paper in affected_papers:
                try:
                    updated = await rag_client.update_document_metadata(
                        paper.paper_id,
                        collection="",
                        metadata={"collection_id": ""},
                    )
                    rag_updated += int(bool(updated))
                except Exception:
                    logger.exception("Failed to sync deleted collection for paper %s", paper.paper_id)
                    mark_sync_failure(paper.paper_id)
                    failed.append(paper.paper_id)
        return {
            "collection_id": collection_id,
            "deleted": True,
            **result,
            "rag_updated": rag_updated,
            "rag_failed_ids": failed,
        }

    # ------------------------------------------------------------------
    # PATCH /api/research/papers/{paper_id}
    # ------------------------------------------------------------------
    @app.patch("/api/research/papers/{paper_id}")
    async def update_paper(paper_id: str, body: dict[str, Any]):
        if paper_store is None:
            raise HTTPException(status_code=503, detail="Paper store not available")
        current = paper_store.get(paper_id)
        if current is None:
            raise HTTPException(status_code=404, detail=f"Paper '{paper_id}' not found")

        collection = None
        collection_id = None
        if "collection" in body:
            collection = str(body.get("collection", "")).strip()
        if "collection_id" in body:
            collection_id = str(body.get("collection_id", "")).strip()
            if collection_id and paper_store.get_collection(collection_id) is None:
                raise HTTPException(status_code=400, detail="collection not found")

        tags = None
        if "tags" in body:
            raw_tags = body.get("tags")
            if not isinstance(raw_tags, list):
                raise HTTPException(status_code=400, detail="tags must be a list")
            tags = [str(tag).strip() for tag in raw_tags if str(tag).strip()]

        update_authors = "authors" in body
        authors = None
        if update_authors:
            raw_authors = body.get("authors")
            if not isinstance(raw_authors, list):
                raise HTTPException(status_code=400, detail="authors must be a list")
            authors = [str(author).strip() for author in raw_authors if str(author).strip()]

        update_year = "year" in body
        year = None
        if update_year:
            raw_year = body.get("year")
            if raw_year is not None:
                if isinstance(raw_year, bool) or not isinstance(raw_year, int):
                    raise HTTPException(
                        status_code=400,
                        detail="year must be a four-digit integer or null",
                    )
                if raw_year < 1000 or raw_year > 9999:
                    raise HTTPException(
                        status_code=400,
                        detail="year must be a four-digit integer or null",
                    )
                year = raw_year

        extra = _evidence_update_from_body(body, current.extra)
        extra_remove: set[str] = set()
        if update_year:
            extra = dict(extra or {})
            if year is None:
                extra["year_status"] = "needs_review"
                extra_remove.add("year_source")
            else:
                extra["year_source"] = "manual"
                extra_remove.add("year_status")

        old_collection = current.collection
        try:
            paper = paper_store.update_metadata(
                paper_id,
                collection=collection,
                collection_id=collection_id,
                tags=tags,
                authors=authors,
                update_authors=update_authors,
                year=year,
                update_year=update_year,
                extra=extra,
                extra_remove=extra_remove,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if paper is None:
            raise HTTPException(status_code=404, detail=f"Paper '{paper_id}' not found")

        rag_updated = False
        if rag_client is not None:
            try:
                rag_updated = await rag_client.update_document_metadata(
                    paper.paper_id,
                    collection=paper.collection if collection is not None or collection_id is not None else None,
                    metadata={
                        **({"tags": paper.tags} if tags is not None else {}),
                        **({"authors": paper.authors} if update_authors else {}),
                        **({
                            "year": paper.year,
                            "year_source": paper.extra.get("year_source"),
                            "year_status": paper.extra.get("year_status"),
                        } if update_year else {}),
                        **({"collection_id": paper.collection_id} if collection is not None or collection_id is not None else {}),
                        **(extra or {}),
                    } or None,
                )
            except Exception:
                logger.exception(
                    "Failed to sync RAG metadata for paper %s from collection %s",
                    paper_id,
                    old_collection,
                )
                mark_sync_failure(paper_id)
                paper = paper_store.get(paper_id) or paper
        return {**paper.to_dict(), "rag_updated": rag_updated}

    # ------------------------------------------------------------------
    # POST /api/research/papers/{paper_id}/source
    # ------------------------------------------------------------------
    @app.post("/api/research/papers/{paper_id}/source")
    async def replace_paper_source_route(paper_id: str, body: dict[str, Any]):
        if paper_store is None:
            raise HTTPException(status_code=503, detail="Paper store not available")
        if rag_client is None:
            raise HTTPException(status_code=503, detail="RAG client not available")
        source_path = _http_source_path(body.get("pdf_path") or body.get("source_path"), _research_workspace(gateway))
        source_url = body.get("source_url") if "source_url" in body else None
        if not source_path and not str(source_url or "").strip():
            raise HTTPException(status_code=400, detail="pdf_path or source_url is required")
        from ggbot.research.papers.ingest import replace_paper_source

        try:
            result = await replace_paper_source(
                store=paper_store,
                rag_client=rag_client,
                paper_id=paper_id,
                source_path=source_path,
                source_url=(str(source_url).strip() if source_url is not None else None),
                workspace=_research_workspace(gateway),
            )
        except (OSError, ValueError) as exc:
            status_code = 404 if str(exc).startswith("paper not found:") else 400
            raise HTTPException(status_code=status_code, detail=str(exc)) from exc
        return {
            **result.paper.to_dict(),
            "rag": result.rag,
            "previous_source_path": result.previous_source_path,
            "old_file_deleted": result.old_file_deleted,
        }

    # ------------------------------------------------------------------
    # GET /api/research/papers/{paper_id}/content
    # ------------------------------------------------------------------
    @app.get("/api/research/papers/{paper_id}/content")
    async def get_paper_content(paper_id: str):
        if paper_store is None:
            raise HTTPException(status_code=503, detail="Paper store not available")
        paper = paper_store.get(paper_id)
        if paper is None:
            raise HTTPException(status_code=404, detail=f"Paper '{paper_id}' not found")
        from ggbot.research.papers.ingest import paper_index_source_path

        workspace = _research_workspace(gateway)
        _http_source_path(paper.pdf_path, workspace)
        text = _read_markdown_library_file(paper.pdf_path, workspace)
        chunk_count = 0
        indexed_source_path = ""
        expected_index_source = paper_index_source_path(paper)
        display_source = _resolve_research_source_path(paper.pdf_path, workspace)
        display_source_exists = bool(display_source and display_source.is_file())
        content_state = "available"
        if rag_client is not None:
            try:
                summary = await rag_client.get_document_summary(paper.paper_id, collection=paper.collection)
                if summary is not None:
                    chunk_count = summary.chunk_count
                    indexed_source_path = str(summary.source_path or "")
                if paper.pdf_path and not display_source_exists:
                    content_state = "missing_source"
                elif summary is None:
                    content_state = "not_indexed"
                elif expected_index_source and not _same_research_source(
                    expected_index_source,
                    indexed_source_path,
                    workspace,
                ):
                    content_state = "out_of_sync"
                elif not expected_index_source:
                    content_state = "rag_only"
                else:
                    content_state = "indexed"
                if not text and content_state in {"indexed", "rag_only"}:
                    text = await rag_client.get_document_text(paper.paper_id, collection=paper.collection)
            except Exception:
                if not text:
                    text = ""
                content_state = "unavailable"
        elif paper.pdf_path and not display_source_exists:
            content_state = "missing_source"
        if not text and paper.pdf_path:
            if content_state not in {"out_of_sync", "missing_source"}:
                try:
                    from ggbot.research.papers.ingest import extract_paper_text

                    text = extract_paper_text(paper.pdf_path)
                except Exception:
                    text = ""
        file_url = ""
        if paper.pdf_path and display_source_exists:
            try:
                stat = display_source.stat() if display_source is not None else None
                version = f"{stat.st_mtime_ns}-{stat.st_size}" if stat is not None else ""
            except OSError:
                version = ""
            file_url = f"/api/research/papers/{paper.paper_id}/file"
            if version:
                file_url += f"?v={version}"
        if display_source and article_directory(display_source):
            asset_base = f"/api/research/papers/{paper_id}/article-assets/{display_source.parent.name}"
            urls = {ref: f"{asset_base}/{p.name}" for ref, p in markdown_image_files(display_source).items()}
            if urls:
                text = replace_images(text, image_references(text), urls)
        evidence = PaperEvidence.current(rag_client, paper) if content_state in {"indexed", "rag_only"} else None
        return {
            "paper": paper.to_dict(),
            "content": text,
            "chunk_count": chunk_count,
            "has_structured_evidence": bool(evidence),
            "source_lines_url": evidence.line_url(1) if evidence and evidence.snapshot else None,
            "content_state": content_state,
            "source_path": paper.pdf_path,
            "indexed_source_path": indexed_source_path,
            "file_url": file_url,
            "file_type": Path(paper.pdf_path).suffix.lower().lstrip(".") if paper.pdf_path else "",
        }

    @app.get("/api/research/papers/{paper_id}/article-assets/{version}/{name}")
    async def get_article_asset(paper_id: str, version: str, name: str):
        paper = paper_store.get(paper_id) if paper_store and valid_id(paper_id) else None
        if paper and paper.pdf_path:
            workspace = _research_workspace(gateway)
            source = Path(_http_source_path(paper.pdf_path, workspace))
            library = (workspace / "research" / "papers" / "files").resolve()
            if source.parent.parent == library and source.parent.name == version:
                for asset in local_article_images(source):
                    if asset.name == name:
                        return FileResponse(asset, media_type=mimetypes.guess_type(name)[0], headers={
                            "X-Content-Type-Options": "nosniff",
                            "Content-Security-Policy": "sandbox; default-src 'none'; style-src 'unsafe-inline'",
                        })
        raise HTTPException(404, "Article image not found")

    def current_evidence(paper_id, version):
        if not valid_id(paper_id):
            raise HTTPException(404, "Paper not found")
        paper = paper_store.get(paper_id) if paper_store else None
        evidence = PaperEvidence.current(rag_client, paper)
        if evidence is None or version is not None and version != evidence.version:
            raise HTTPException(404, "Paper evidence is unavailable")
        return paper, evidence

    @app.get("/api/research/papers/{paper_id}/source-lines", response_class=HTMLResponse)
    async def markdown_source_lines(paper_id: str, start: int = 1, end: int | None = None, v: str | None = None):
        paper, evidence = current_evidence(paper_id, v)
        try:
            end = evidence.line_range(start, end)
        except IndexError as exc:
            raise HTTPException(416, str(exc)) from exc
        except (OSError, ValueError) as exc:
            raise HTTPException(404, "Markdown source unavailable") from exc
        lines = evidence.source_lines
        first, last = max(1, start - 3), min(len(lines), min(end, start + 119) + 3)
        title = escape(paper.title or paper.paper_id)
        body = []
        for number in range(first, last + 1):
            style = ' class="selected"' if start <= number <= end else ""
            body.append(f'<div id="L{number}"{style}><a href="#L{number}">{number}</a>'
                        f'<code>{escape(lines[number - 1])}</code></div>')
        links = []
        if first > 1:
            links.append((evidence.line_url(max(1, first - 40), first - 1), "Previous lines"))
        if end > start + 119:
            links.append((evidence.line_url(start + 120, end), "Continue selected lines"))
        elif last < len(lines):
            links.append((evidence.line_url(last + 1), "Next lines"))
        nav = " · ".join(f'<a href="{escape(url)}">{label}</a>' for url, label in links)
        html = (f'<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" '
                f'content="width=device-width,initial-scale=1"><title>{title} · Markdown source</title>'
                '<style>body{font:1rem system-ui,sans-serif;margin:1.5rem}h1{font-size:1.25rem}'
                'main{margin:1rem 0}main div{display:flex;align-items:baseline;padding:.18rem .3rem}'
                'main a{flex:0 0 3.2rem;font:small monospace;color:#48536b}code{white-space:pre-wrap;'
                'overflow-wrap:anywhere;min-width:0}.selected{background:#fff0b7}</style>'
                f'<h1>{title}</h1><p>Markdown source · lines {start}–{end} of {len(lines)}</p>'
                f'<main>{"".join(body)}</main><nav>{nav}</nav></html>')
        return HTMLResponse(html, headers={"X-Content-Type-Options": "nosniff",
                "Content-Security-Policy": "sandbox; default-src 'none'; style-src 'unsafe-inline'"})

    @app.get("/api/research/papers/{paper_id}/evidence")
    async def linked_evidence(
        paper_id: str, offset: int = 0, limit: int = 12, v: str | None = None, source_page: int | None = None
    ):
        if offset < 0 or not 1 <= limit <= 50:
            raise HTTPException(422, "Offset must be non-negative and limit must be 1–50")
        paper, evidence = current_evidence(paper_id, v)
        if source_page is not None:
            if evidence.snapshot:
                raise HTTPException(422, "Use a Markdown source line range for this document")
            if source_page < 1:
                raise HTTPException(422, "source_page must be a positive physical PDF page number")
            entries = [(None, [oid]) for oid in evidence.objects_by_page.get(source_page, [])]
        else:
            chunks = await rag_client.get_document_chunks(paper_id, collection=paper.collection)
            body = [c for c in chunks if c.metadata.get("kind") == "body" and c.metadata.get("objects")]
            linked = {oid for c in body for oid in c.metadata["objects"]}
            entries = [(c, c.metadata["objects"]) for c in body]
            entries.extend((None, [oid]) for oid in evidence.index if oid not in linked)
        result = []
        for chunk, ids in entries[offset:offset + limit]:
            meta = chunk.metadata if chunk else {"objects": ids, "kind": "page" if source_page else "standalone"}
            refs = evidence.linked(meta)
            if refs:
                location = evidence.location(meta)
                result.append({"chunk_id": chunk.chunk_id if chunk else None,
                               "text": chunk.text if chunk else "",
                               "pages": [source_page] if source_page else meta.get("pages", []),
                               "section": chunk.metadata.get("section", "") if chunk else "",
                               **({"source_location": location} if location else {}),
                               "objects": refs})
        return {"items": result, "total": len(entries), "version": evidence.version,
                "next_offset": offset + limit if offset + limit < len(entries) else None}

    @app.get("/api/research/papers/{paper_id}/objects/{object_id}")
    async def paper_object(paper_id: str, object_id: str, v: str | None = None):
        _, evidence = current_evidence(paper_id, v)
        obj = evidence.object(object_id, full=True)
        if obj is None:
            raise HTTPException(404, "Paper object not found")
        return obj

    @app.get("/api/research/papers/{paper_id}/objects/{object_id}/assets/{index}")
    async def paper_object_asset(paper_id: str, object_id: str, index: int, v: str | None = None):
        _, evidence = current_evidence(paper_id, v)
        pair = evidence.asset(object_id, index) if valid_id(object_id) else None
        if pair is None:
            raise HTTPException(404, "Paper asset not found")
        path, media_type = pair
        headers = {"X-Content-Type-Options": "nosniff", "Content-Security-Policy": "default-src 'none'; sandbox"}
        if media_type == "text/html":
            table = TableMarkup()
            table.feed(path.read_text(encoding="utf-8", errors="replace"))
            table.close()
            return HTMLResponse("".join(table.output), headers=headers)
        return FileResponse(path, media_type=media_type, headers=headers)

    # ------------------------------------------------------------------
    # GET /api/research/papers/{paper_id}/file
    # ------------------------------------------------------------------
    @app.get("/api/research/papers/{paper_id}/file")
    async def get_paper_file(paper_id: str):
        if paper_store is None:
            raise HTTPException(status_code=503, detail="Paper store not available")
        paper = paper_store.get(paper_id)
        if paper is None:
            raise HTTPException(status_code=404, detail=f"Paper '{paper_id}' not found")
        if not paper.pdf_path:
            raise HTTPException(status_code=404, detail="Paper file not available")
        path = Path(_http_source_path(paper.pdf_path, _research_workspace(gateway)) or "")
        if not path.exists() or not path.is_file():
            raise HTTPException(status_code=404, detail="Paper file not found")
        suffix = path.suffix.lower()
        media_type = "application/pdf" if suffix == ".pdf" else "text/markdown"
        return FileResponse(
            path,
            media_type=media_type,
            filename=path.name,
            content_disposition_type="inline",
        )

    # ------------------------------------------------------------------
    # GET /api/research/papers/{paper_id}
    # ------------------------------------------------------------------
    @app.get("/api/research/papers/{paper_id}")
    async def get_paper(paper_id: str):
        if paper_store is None:
            raise HTTPException(status_code=503, detail="Paper store not available")
        paper = paper_store.get(paper_id)
        if paper is None:
            raise HTTPException(status_code=404, detail=f"Paper '{paper_id}' not found")
        return paper.to_dict()

    # ------------------------------------------------------------------
    # DELETE /api/research/papers/{paper_id}
    # ------------------------------------------------------------------
    @app.delete("/api/research/papers/{paper_id}")
    async def delete_paper(paper_id: str):
        if paper_store is None:
            raise HTTPException(status_code=503, detail="Paper store not available")
        paper = paper_store.get(paper_id)
        if paper is None:
            raise HTTPException(status_code=404, detail=f"Paper '{paper_id}' not found")
        if paper.extra.get("rag_status", {}).get("indexing"):
            raise HTTPException(status_code=409, detail="Paper is being indexed. Retry after indexing.")
        if rag_client is None and paper.extra.get("rag_status", {}).get("indexed"):
            raise HTTPException(status_code=503, detail="Index is unavailable. Paper retained.")
        rag_deleted = False
        if rag_client is not None:
            try:
                # Document IDs are unique across collections, including after a move.
                rag_deleted = await rag_client.remove_document(paper.paper_id, collection=None)
            except Exception as exc:
                raise HTTPException(status_code=503, detail="Index removal failed. Paper retained for retry.") from exc
        workspace = _research_workspace(gateway)
        deleted = paper_store.remove(paper_id)

        def discard_unshared(path: str) -> bool:
            if not deleted or not path or paper_store.uses_source(Path(path)):
                return False
            return _delete_library_file(path, workspace)

        file_deleted = discard_unshared(paper.pdf_path)
        parsed_file_deleted = discard_unshared(str(paper.extra.get("parsed_text_path", "")))
        return {
            "paper_id": paper_id,
            "deleted": deleted,
            "rag_deleted": rag_deleted,
            "file_deleted": file_deleted,
            "parsed_file_deleted": parsed_file_deleted,
        }

    # ------------------------------------------------------------------
    # PATCH /api/research/papers/{paper_id}/status
    # ------------------------------------------------------------------
    @app.patch("/api/research/papers/{paper_id}/status")
    async def update_paper_status(paper_id: str, body: dict[str, Any]):
        if paper_store is None:
            raise HTTPException(status_code=503, detail="Paper store not available")
        status = body.get("status", "")
        if status not in ("unread", "skimming", "read", "important", "archived"):
            raise HTTPException(status_code=400, detail=f"Invalid status: {status}")
        from ggbot.research.papers import ReadingStatus
        paper = paper_store.update_status(paper_id, ReadingStatus(status))
        if paper is None:
            raise HTTPException(status_code=404, detail=f"Paper '{paper_id}' not found")
        # Reading status remains paper-library metadata only. A ``read_paper``
        # long-term memory must come from substantive conversation or notes,
        # not from toggling this presentation/workflow field.
        return paper.to_dict()

    # ------------------------------------------------------------------
    # POST /api/research/papers/{paper_id}/notes
    # ------------------------------------------------------------------
    @app.post("/api/research/papers/{paper_id}/notes")
    async def add_paper_note(paper_id: str, body: dict[str, Any]):
        if paper_store is None:
            raise HTTPException(status_code=503, detail="Paper store not available")
        note = body.get("note", "").strip()
        if not note:
            raise HTTPException(status_code=400, detail="note is required")
        paper = paper_store.add_note(paper_id, note)
        if paper is None:
            raise HTTPException(status_code=404, detail=f"Paper '{paper_id}' not found")
        if memory_store is not None:
            try:
                memory_store.sediment_paper_note(paper, note)
            except Exception:
                pass
        return paper.to_dict()
