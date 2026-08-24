"""Research API route registration.

Registers paper management, watcher, and workflow routes on the
Gateway's HTTP channels. All routes read/write through the ggbot
runtime state rather than a standalone backend.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import uuid
from datetime import UTC, datetime
from typing import Any

from pathlib import Path

from fastapi import File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

logger = logging.getLogger(__name__)


def _rag_metadata_from_paper_extra(extra: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in extra.items()
        if key not in {"rag_status", "source_kind"}
    }


def _paper_batch_service(
    *,
    gateway: Any,
    paper_store: Any,
    rag_client: Any,
    memory_store: Any,
) -> Any:
    service = getattr(gateway, "_paper_batch_ingest_service", None)
    if service is not None:
        return service
    from ggbot.research.papers.batch import PaperBatchIngestService

    research = getattr(getattr(getattr(gateway, "agent_loop", None), "config", None), "research", None)
    service = PaperBatchIngestService(
        workspace=_research_workspace(gateway),
        paper_store=paper_store,
        rag_client=rag_client,
        memory_store=memory_store,
        metadata_enricher=getattr(gateway, "_paper_metadata_enricher", None),
        prepare_concurrency=getattr(research, "paper_batch_prepare_concurrency", 4),
        metadata_concurrency=getattr(research, "paper_batch_metadata_concurrency", 1),
        index_concurrency=getattr(research, "paper_batch_index_concurrency", 1),
    )
    gateway._paper_batch_ingest_service = service
    return service


async def _index_imported_paper_background(
    *,
    paper_store: Any,
    rag_client: Any,
    memory_store: Any,
    paper: Any,
    batch_service: Any = None,
) -> None:
    try:
        if batch_service is not None and hasattr(batch_service, "index_paper"):
            await batch_service.index_paper(paper)
        else:
            from ggbot.research.papers.ingest import index_paper_for_rag

            await index_paper_for_rag(
                store=paper_store,
                rag_client=rag_client,
                paper=paper,
                source_path=paper.pdf_path,
                parsed_text_path=str(paper.extra.get("parsed_text_path", "")),
                evidence_metadata=_rag_metadata_from_paper_extra(paper.extra),
                memory_store=memory_store,
            )
    except Exception as exc:
        logger.exception("Background RAG indexing failed for paper %s", getattr(paper, "paper_id", ""))
        try:
            paper_store.update_metadata(
                paper.paper_id,
                extra={
                    "rag_status": {
                        "indexed": False,
                        "indexing": False,
                        "status": "failed",
                        "error": str(exc),
                    }
                },
            )
        except Exception:
            logger.exception("Failed to persist background RAG failure for paper %s", getattr(paper, "paper_id", ""))


def _research_workspace(gateway: Any) -> Path:
    try:
        return gateway.agent_loop.config.workspace_path
    except AttributeError:
        paper_store = getattr(gateway, "_paper_store", None)
        paper_dir = getattr(paper_store, "_dir", None)
        if paper_dir is not None:
            return Path(paper_dir).parents[1]
    return Path.home() / ".ggbot" / "workspace"


def _delete_library_file(path: str, workspace: Path) -> bool:
    if not path:
        return False
    try:
        target = Path(path).expanduser().resolve()
        library_dir = (workspace / "research" / "papers" / "files").resolve()
        target.relative_to(library_dir)
    except (OSError, ValueError):
        return False
    if not target.exists() or not target.is_file():
        return False
    try:
        target.unlink()
        return True
    except OSError:
        logger.warning("Failed to delete paper file: %s", target)
        return False


def _safe_upload_stem(filename: str) -> str:
    stem = Path(filename or "paper").stem
    safe = "".join(
        char if char.isascii() and (char.isalnum() or char in {"-", "_"}) else "-"
        for char in stem
    ).strip("-_")
    while "--" in safe:
        safe = safe.replace("--", "-")
    return (safe or "paper")[:80]


async def _stage_paper_upload(upload: UploadFile, dest_dir: Path, suffix: str) -> dict[str, Any]:
    filename = upload.filename or "paper"
    safe_stem = _safe_upload_stem(filename)
    dest = dest_dir / f"upload-{uuid.uuid4().hex[:12]}-{safe_stem}{suffix}"
    content = await upload.read()
    dest.write_bytes(content)
    return {
        "source_path": str(dest),
        "source_filename": filename,
    }


def _cleanup_staged_paper_items(items: list[dict[str, Any]]) -> None:
    for item in items:
        path = Path(str(item.get("source_path", "")))
        with contextlib.suppress(OSError):
            if path.exists() and path.is_file():
                path.unlink()


def _read_markdown_library_file(path: str, workspace: Path) -> str:
    """Read an imported Markdown paper from the managed library."""
    if not path:
        return ""
    try:
        target = Path(path).expanduser().resolve()
        library_dir = (workspace / "research" / "papers" / "files").resolve()
        target.relative_to(library_dir)
    except (OSError, ValueError):
        return ""
    if target.suffix.lower() not in {".md", ".markdown"}:
        return ""
    try:
        return target.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        try:
            return target.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return ""
    except OSError:
        return ""


def _resolve_research_source_path(path: str, workspace: Path) -> Path | None:
    if not str(path or "").strip():
        return None
    source = Path(path).expanduser()
    if not source.is_absolute():
        source = workspace / source
    try:
        return source.resolve()
    except OSError:
        return source


def _same_research_source(left: str, right: str, workspace: Path) -> bool:
    left_path = _resolve_research_source_path(left, workspace)
    right_path = _resolve_research_source_path(right, workspace)
    return left_path is not None and right_path is not None and left_path == right_path


def _watch_item_to_dict(item: Any, status: str = "new") -> dict[str, Any]:
    return {
        "item_id": item.item_id,
        "title": item.title,
        "url": item.url,
        "authors": item.authors,
        "abstract": item.abstract,
        "source": item.source,
        "published_at": item.published_at,
        "doi": item.doi,
        "arxiv_id": item.arxiv_id,
        "extra": item.extra,
        "status": status,
    }


def _collection_path_from_request(
    paper_store: Any,
    *,
    collection: str = "",
    collection_id: str = "",
) -> str:
    """Resolve a stable collection id to the legacy path accepted by ingestion."""
    clean_id = collection_id.strip()
    clean_collection = collection.strip()
    if not clean_id and not clean_collection:
        return ""
    node = (
        paper_store.get_collection(clean_id)
        if clean_id
        else paper_store.find_collection(clean_collection)
    )
    if node is None:
        raise HTTPException(
            status_code=400,
            detail="collection not found; choose an existing collection_id or leave it empty",
        )
    return paper_store.collection_path(node.collection_id)


def _body_list(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    if isinstance(value, str):
        return [item.strip() for item in value.split(",") if item.strip()]
    return []


def _evidence_update_from_body(body: dict[str, Any], current_extra: dict[str, Any]) -> dict[str, Any] | None:
    evidence_keys = {
        "source_type",
        "evidence_type",
        "authority_level",
        "organization",
        "version",
        "published_at",
        "implementation_status",
        "topic_tags",
        "tech_stack",
    }
    if not evidence_keys.intersection(body):
        return None
    from ggbot.research.papers.ingest import _normalise_evidence_metadata

    return _normalise_evidence_metadata(
        source_type=str(body.get("source_type", current_extra.get("source_type", "paper"))),
        evidence_type=str(body.get("evidence_type", current_extra.get("evidence_type", ""))),
        authority_level=str(body.get("authority_level", current_extra.get("authority_level", ""))),
        organization=str(body.get("organization", current_extra.get("organization", ""))),
        version=str(body.get("version", current_extra.get("version", ""))),
        published_at=str(body.get("published_at", current_extra.get("published_at", ""))),
        implementation_status=str(body.get(
            "implementation_status",
            current_extra.get("implementation_status", ""),
        )),
        topic_tags=_body_list(body.get("topic_tags", current_extra.get("topic_tags", []))),
        tech_stack=_body_list(body.get("tech_stack", current_extra.get("tech_stack", []))),
    )


def _paper_extra_matches_filters(extra: dict[str, Any], filters: dict[str, Any]) -> bool:
    for key, expected in filters.items():
        actual = extra.get(key)
        if isinstance(expected, list):
            actual_values = actual if isinstance(actual, list) else []
            if not {str(item).casefold() for item in actual_values}.intersection(
                str(item).casefold() for item in expected
            ):
                return False
        elif key == "organization":
            if str(expected).casefold() not in str(actual or "").casefold():
                return False
        elif str(actual or "").casefold() != str(expected).casefold():
            return False
    return True


def register_routes(gateway: Any) -> None:
    """Register research routes on the gateway's HTTP channel(s).

    Finds the HTTP channel (webui) and attaches FastAPI routes for
    paper CRUD, search, and watcher/workflow operations.
    """
    http_channel = None
    for ch in gateway.channels.values():
        if ch.name == "webui":
            http_channel = ch
            break

    if http_channel is None:
        logger.debug("No webui channel found; skipping research API registration")
        return

    # Get the FastAPI app
    app = getattr(http_channel, "app", None)
    if app is None:
        logger.debug("HTTP channel has no FastAPI app; skipping research API registration")
        return

    if getattr(app.state, "ggbot_research_routes_registered", False):
        logger.debug("Research API routes already registered; skipping")
        return
    app.state.ggbot_research_routes_registered = True

    # Paper store — cached on gateway by register_research_runtime
    paper_store = getattr(gateway, "_paper_store", None)
    rag_client = getattr(gateway, "_rag_client", None)
    memory_store = getattr(gateway, "_research_memory_store", None)
    watcher_store = getattr(gateway, "_watcher_store", None)
    watcher_sources = getattr(gateway, "_watcher_sources", [])
    watcher_workspace = getattr(gateway, "_watcher_workspace", None)
    workflow_workspace = getattr(gateway, "_workflow_workspace", None)
    workflow_service = getattr(gateway, "_deepresearch_service", None)
    background_run_manager = getattr(gateway, "_background_run_manager", None)
    if workflow_service is None and workflow_workspace is not None:
        try:
            from ggbot.research.workflows import DeepResearchAgentTeam, DeepResearchService

            agent_team = getattr(gateway, "_deepresearch_agent_team", None)
            agent_loop = getattr(gateway, "agent_loop", None)
            if agent_team is None and agent_loop is not None:
                provider = getattr(agent_loop, "provider", None)
                tool_registry = getattr(agent_loop, "tool_registry", None)
                if provider is not None and tool_registry is not None:
                    agent_team = DeepResearchAgentTeam(
                        workspace=workflow_workspace,
                        provider=provider,
                        base_registry=tool_registry,
                        workspace_path=_research_workspace(gateway),
                    )
                    gateway._deepresearch_agent_team = agent_team
            workflow_service = DeepResearchService(
                workflow_workspace,
                publisher=getattr(gateway, "publish", None),
                agent_team=agent_team,
            )
            gateway._deepresearch_service = workflow_service
        except Exception:
            logger.exception("Failed to initialise Deep Research service")

    # ------------------------------------------------------------------
    # GET /api/research/background-runs
    # ------------------------------------------------------------------
    @app.get("/api/research/background-runs")
    async def list_background_runs(kind: str = "", limit: int = 100):
        if background_run_manager is None:
            return {"runs": [], "count": 0}
        runs = background_run_manager.list_runs(
            kind=kind.strip(),
            limit=max(1, min(500, int(limit))),
        )
        return {"runs": runs, "count": len(runs)}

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
        return {
            "papers": [p.to_dict() for p in papers],
            "count": len(papers),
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
        return {**collection, "rag_updated": rag_updated}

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
        return {
            "collection_id": collection_id,
            "deleted": True,
            **result,
            "rag_updated": rag_updated,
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
        source_path = body.get("pdf_path") or body.get("source_path")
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
        return {
            "paper": paper.to_dict(),
            "content": text,
            "chunk_count": chunk_count,
            "content_state": content_state,
            "source_path": paper.pdf_path,
            "indexed_source_path": indexed_source_path,
            "file_url": file_url,
            "file_type": Path(paper.pdf_path).suffix.lower().lstrip(".") if paper.pdf_path else "",
        }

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
        path = Path(paper.pdf_path)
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
        rag_deleted = False
        if rag_client is not None:
            try:
                rag_deleted = await rag_client.remove_document(paper.paper_id, collection=paper.collection)
            except Exception:
                rag_deleted = False
        workspace = _research_workspace(gateway)
        file_deleted = _delete_library_file(paper.pdf_path, workspace)
        parsed_file_deleted = _delete_library_file(str(paper.extra.get("parsed_text_path", "")), workspace)
        deleted = paper_store.remove(paper_id)
        return {
            "paper_id": paper_id,
            "deleted": deleted,
            "rag_deleted": rag_deleted,
            "file_deleted": file_deleted,
            "parsed_file_deleted": parsed_file_deleted,
        }

    # ------------------------------------------------------------------
    # POST /api/research/papers/ingest
    # ------------------------------------------------------------------
    @app.post("/api/research/papers/ingest")
    async def ingest_paper(body: dict[str, Any]):
        if paper_store is None:
            raise HTTPException(status_code=503, detail="Paper store not available")
        workspace = _research_workspace(gateway)
        try:
            from ggbot.research.papers.ingest import ingest_paper as ingest_shared

            result = await ingest_shared(
                store=paper_store,
                rag_client=rag_client,
                title=str(body.get("title", "")),
                authors=body.get("authors", []),
                venue=str(body.get("venue", "")),
                year=body.get("year"),
                arxiv_id=body.get("arxiv_id"),
                doi=body.get("doi"),
                source_path=body.get("pdf_path") or body.get("source_path"),
                source_url=str(body.get("source_url", "")),
                source_filename=str(body.get("source_filename", "")),
                collection=_collection_path_from_request(
                    paper_store,
                    collection=str(body.get("collection", "")),
                    collection_id=str(body.get("collection_id", "")),
                ),
                tags=body.get("tags"),
                source_type=str(body.get("source_type", "")),
                evidence_type=str(body.get("evidence_type", "")),
                authority_level=str(body.get("authority_level", "")),
                organization=str(body.get("organization", "")),
                version=str(body.get("version", "")),
                published_at=str(body.get("published_at", "")),
                implementation_status=str(body.get("implementation_status", "")),
                topic_tags=body.get("topic_tags", []),
                tech_stack=body.get("tech_stack", []),
                image_paths=body.get("image_paths", []),
                workspace=workspace,
                memory_store=memory_store,
                metadata_enricher=getattr(gateway, "_paper_metadata_enricher", None),
            )
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {**result.paper.to_dict(), "rag": result.rag}

    # ------------------------------------------------------------------
    # POST /api/research/papers/import
    # ------------------------------------------------------------------
    @app.post("/api/research/papers/import")
    async def import_paper_file(
        file: UploadFile = File(...),
        title: str = Form(default=""),
        authors: str = Form(default=""),
        venue: str = Form(default=""),
        year: int | None = Form(default=None),
        arxiv_id: str = Form(default=""),
        doi: str = Form(default=""),
        source_url: str = Form(default=""),
        collection: str = Form(default=""),
        collection_id: str = Form(default=""),
        tags: str = Form(default=""),
        source_type: str = Form(default=""),
        evidence_type: str = Form(default=""),
        authority_level: str = Form(default=""),
        organization: str = Form(default=""),
        version: str = Form(default=""),
        published_at: str = Form(default=""),
        implementation_status: str = Form(default=""),
        topic_tags: str = Form(default=""),
        tech_stack: str = Form(default=""),
        rag_background: bool = Form(default=False),
    ):
        if paper_store is None:
            raise HTTPException(status_code=503, detail="Paper store not available")
        filename = file.filename or "paper"
        suffix = Path(filename).suffix.lower()
        from ggbot.research.papers.ingest import ALLOWED_PAPER_EXTENSIONS, ingest_paper as ingest_shared

        if suffix not in ALLOWED_PAPER_EXTENSIONS:
            raise HTTPException(status_code=400, detail="Only PDF and Markdown files can be imported")
        workspace = _research_workspace(gateway)
        dest_dir = workspace / "research" / "papers" / "files"
        dest_dir.mkdir(parents=True, exist_ok=True)

        safe_stem = _safe_upload_stem(filename)
        dest = dest_dir / f"upload-{uuid.uuid4().hex[:12]}-{safe_stem}{suffix}"
        content = await file.read()
        dest.write_bytes(content)
        clean_title = title.strip()
        author_list = [item.strip() for item in authors.split(",") if item.strip()]
        tag_list = [item.strip() for item in tags.split(",") if item.strip()]
        topic_tag_list = [item.strip() for item in topic_tags.split(",") if item.strip()]
        tech_stack_list = [item.strip() for item in tech_stack.split(",") if item.strip()]
        try:
            result = await ingest_shared(
                store=paper_store,
                rag_client=rag_client,
                title=clean_title,
                authors=author_list,
                venue=venue,
                year=year,
                arxiv_id=arxiv_id or None,
                doi=doi or None,
                source_path=dest,
                source_url=source_url,
                source_filename=filename,
                collection=_collection_path_from_request(
                    paper_store,
                    collection=collection,
                    collection_id=collection_id,
                ),
                tags=tag_list,
                source_type=source_type,
                evidence_type=evidence_type,
                authority_level=authority_level,
                organization=organization,
                version=version,
                published_at=published_at,
                implementation_status=implementation_status,
                topic_tags=topic_tag_list,
                tech_stack=tech_stack_list,
                workspace=workspace,
                memory_store=memory_store,
                metadata_enricher=getattr(gateway, "_paper_metadata_enricher", None),
                index_rag=not rag_background,
            )
        except (FileNotFoundError, ValueError) as exc:
            _cleanup_staged_paper_items([{"source_path": str(dest)}])
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if rag_background and not result.duplicate and result.rag.get("indexing"):
            batch_service = _paper_batch_service(
                gateway=gateway,
                paper_store=paper_store,
                rag_client=rag_client,
                memory_store=memory_store,
            )
            asyncio.create_task(
                _index_imported_paper_background(
                    paper_store=paper_store,
                    rag_client=rag_client,
                    memory_store=memory_store,
                    paper=result.paper,
                    batch_service=batch_service,
                )
            )
        return {**result.paper.to_dict(), "rag": result.rag, "filename": filename, "size": len(content)}

    # ------------------------------------------------------------------
    # POST /api/research/papers/import/batch
    # ------------------------------------------------------------------
    @app.post("/api/research/papers/import/batch")
    async def import_paper_file_batch(
        files: list[UploadFile] = File(...),
        title: str = Form(default=""),
        authors: str = Form(default=""),
        venue: str = Form(default=""),
        year: int | None = Form(default=None),
        arxiv_id: str = Form(default=""),
        doi: str = Form(default=""),
        source_url: str = Form(default=""),
        collection: str = Form(default=""),
        collection_id: str = Form(default=""),
        tags: str = Form(default=""),
        source_type: str = Form(default=""),
        evidence_type: str = Form(default=""),
        authority_level: str = Form(default=""),
        organization: str = Form(default=""),
        version: str = Form(default=""),
        published_at: str = Form(default=""),
        implementation_status: str = Form(default=""),
        topic_tags: str = Form(default=""),
        tech_stack: str = Form(default=""),
        metadata_model: bool = Form(default=True),
        metadata_preview_chars: int = Form(default=2500),
        pdf_text_correction: bool = Form(default=False),
    ):
        if paper_store is None:
            raise HTTPException(status_code=503, detail="Paper store not available")
        if not files:
            raise HTTPException(status_code=400, detail="at least one paper file is required")
        from ggbot.research.papers.ingest import ALLOWED_PAPER_EXTENSIONS

        workspace = _research_workspace(gateway)
        dest_dir = workspace / "research" / "papers" / "files"
        dest_dir.mkdir(parents=True, exist_ok=True)

        upload_specs: list[tuple[UploadFile, str]] = []
        for upload in files:
            filename = upload.filename or "paper"
            suffix = Path(filename).suffix.lower()
            if suffix not in ALLOWED_PAPER_EXTENSIONS:
                raise HTTPException(status_code=400, detail=f"Only PDF and Markdown files can be imported: {filename}")
            upload_specs.append((upload, suffix))
        items: list[dict[str, Any]] = []
        for upload, suffix in upload_specs:
            try:
                item = await _stage_paper_upload(upload, dest_dir, suffix)
            except Exception as exc:
                _cleanup_staged_paper_items(items)
                raise HTTPException(status_code=400, detail=f"Failed to stage paper upload: {exc}") from exc
            items.append(item)
        if len(items) == 1:
            items[0].update({
                "title": title.strip(),
                "authors": [item.strip() for item in authors.split(",") if item.strip()],
                "venue": venue,
                "year": year,
                "arxiv_id": arxiv_id or None,
                "doi": doi or None,
                "source_url": source_url,
            })

        try:
            resolved_collection = _collection_path_from_request(
                paper_store,
                collection=collection,
                collection_id=collection_id,
            )
            service = _paper_batch_service(
                gateway=gateway,
                paper_store=paper_store,
                rag_client=rag_client,
                memory_store=memory_store,
            )
            job = service.create_batch(
                items,
                options={
                    "collection": resolved_collection,
                    "tags": [item.strip() for item in tags.split(",") if item.strip()],
                    "source_type": source_type,
                    "evidence_type": evidence_type,
                    "authority_level": authority_level,
                    "organization": organization,
                    "version": version,
                    "published_at": published_at,
                    "implementation_status": implementation_status,
                    "topic_tags": [item.strip() for item in topic_tags.split(",") if item.strip()],
                    "tech_stack": [item.strip() for item in tech_stack.split(",") if item.strip()],
                    "metadata_model": metadata_model,
                    "metadata_preview_chars": metadata_preview_chars,
                    "pdf_text_correction": pdf_text_correction,
                    "index_rag": True,
                },
                start=True,
            )
            await asyncio.sleep(0)
        except ValueError as exc:
            _cleanup_staged_paper_items(items)
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return job

    # ------------------------------------------------------------------
    # GET /api/research/papers/import/batches
    # ------------------------------------------------------------------
    @app.get("/api/research/papers/import/batches")
    async def list_paper_import_batches(limit: int = 20):
        if paper_store is None:
            raise HTTPException(status_code=503, detail="Paper store not available")
        service = _paper_batch_service(
            gateway=gateway,
            paper_store=paper_store,
            rag_client=rag_client,
            memory_store=memory_store,
        )
        return {"batches": service.list_recent(limit=limit)}

    # ------------------------------------------------------------------
    # GET /api/research/papers/import/batches/{batch_id}
    # ------------------------------------------------------------------
    @app.get("/api/research/papers/import/batches/{batch_id}")
    async def get_paper_import_batch(batch_id: str):
        if paper_store is None:
            raise HTTPException(status_code=503, detail="Paper store not available")
        service = _paper_batch_service(
            gateway=gateway,
            paper_store=paper_store,
            rag_client=rag_client,
            memory_store=memory_store,
        )
        job = service.get_status(batch_id)
        if job is None:
            raise HTTPException(status_code=404, detail="paper import batch not found")
        return job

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
            if debug:
                explained = await rag_client.explain_search(
                    query=query,
                    top_k=top_k,
                    collection=collection,
                    filters=filters,
                )
                return {
                    "results": explained["results"],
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
                        {
                            "chunk_id": r.chunk_id,
                            "document_id": r.document_id,
                            "text": r.text,
                            "score": r.score,
                            "bm25_score": r.bm25_score,
                            "dense_score": r.dense_score,
                            "rrf_score": r.rrf_score,
                            "metadata": r.metadata,
                        }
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
                refresh_embeddings=bool(body.get("refresh_embeddings", False)),
                papers=paper_store.list(collection=collection),
            )
            if not result.get("rebuilt"):
                raise HTTPException(status_code=500, detail=result.get("error", "rebuild failed"))
            for item in (result.get("recovery") or {}).get("recovered_items", []):
                paper_store.update_metadata(
                    item["paper_id"],
                    extra={
                        "rag_status": {
                            "indexed": True,
                            "indexing": False,
                            "status": "indexed",
                            "doc_id": item["paper_id"],
                            "chunk_count": item.get("chunk_count", 0),
                        },
                    },
                )
            return result
        paper_id = str(body.get("paper_id", "")).strip()
        if not paper_id:
            raise HTTPException(status_code=400, detail="paper_id is required unless all=true")
        paper = paper_store.get(paper_id)
        if paper is None:
            raise HTTPException(status_code=404, detail=f"Paper '{paper_id}' not found")
        from ggbot.research.papers.ingest import paper_index_source_path, paper_rag_metadata

        result = await rag_client.reindex_document(
            paper_id,
            collection=paper.collection if collection is None else collection,
            source_path=paper_index_source_path(paper),
            title=paper.title,
            metadata=paper_rag_metadata(paper),
        )
        if not result.get("indexed"):
            raise HTTPException(status_code=400, detail=result.get("error", "reindex failed"))
        paper_store.update_metadata(
            paper_id,
            extra={
                "rag_status": {
                    "indexed": True,
                    "indexing": False,
                    "status": "indexed",
                    "doc_id": paper_id,
                    "chunk_count": result.get("chunk_count", 0),
                }
            },
        )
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

    # ------------------------------------------------------------------
    # GET /api/research/watcher/sources
    # ------------------------------------------------------------------
    @app.get("/api/research/watcher/sources")
    async def list_watcher_sources():
        return {
            "sources": [
                {
                    "name": source.name,
                    "type": type(source).__name__,
                }
                for source in watcher_sources
            ],
            "count": len(watcher_sources),
        }

    # ------------------------------------------------------------------
    # Watcher dashboard: monitor tasks, daily work, reports
    # ------------------------------------------------------------------
    @app.get("/api/research/watcher/dashboard")
    async def watcher_dashboard(date: str = ""):
        dashboard_timezone = (
            getattr(watcher_workspace, "default_timezone", "local")
            if watcher_workspace is not None
            else "local"
        )
        daily_date = date.strip() or (
            watcher_workspace.today()
            if watcher_workspace is not None
            else datetime.now(UTC).date().isoformat()
        )
        if watcher_workspace is None:
            return {
                "date": daily_date,
                "timezone": dashboard_timezone,
                "monitor_tasks": [],
                "daily_tasks": [],
                "reports": [],
                "report_schedules": [],
                "runs": [],
                "background_runs": [],
            }
        return {
            "date": daily_date,
            "timezone": dashboard_timezone,
            "monitor_tasks": watcher_workspace.list_monitor_tasks(),
            "daily_tasks": watcher_workspace.list_daily_tasks(daily_date),
            "reports": watcher_workspace.list_reports(),
            "report_schedules": watcher_workspace.list_report_schedules(),
            "runs": watcher_workspace.list_runs(limit=20),
            "background_runs": (
                background_run_manager.list_runs(kind="watcher_", limit=50)
                if background_run_manager is not None
                else []
            ),
        }

    @app.post("/api/research/watcher/tasks")
    async def create_watcher_task(body: dict[str, Any]):
        if watcher_workspace is None:
            raise HTTPException(status_code=503, detail="Watcher workspace not available")
        try:
            return watcher_workspace.create_monitor_task(body)
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.patch("/api/research/watcher/tasks/{task_id}")
    async def update_watcher_task(task_id: str, body: dict[str, Any]):
        if watcher_workspace is None:
            raise HTTPException(status_code=503, detail="Watcher workspace not available")
        try:
            return watcher_workspace.update_monitor_task(task_id, body)
        except (TypeError, ValueError) as exc:
            status = 404 if "not found" in str(exc) else 400
            raise HTTPException(status_code=status, detail=str(exc)) from exc

    @app.delete("/api/research/watcher/tasks/{task_id}")
    async def delete_watcher_task(task_id: str):
        if watcher_workspace is None:
            raise HTTPException(status_code=503, detail="Watcher workspace not available")
        if not watcher_workspace.delete_monitor_task(task_id):
            raise HTTPException(status_code=404, detail="monitor task not found")
        return {"task_id": task_id, "deleted": True}

    @app.post("/api/research/watcher/tasks/{task_id}/run")
    async def run_watcher_task(task_id: str):
        if watcher_workspace is None:
            raise HTTPException(status_code=503, detail="Watcher workspace not available")
        task = watcher_workspace.get_monitor_task(task_id)
        if task is None:
            raise HTTPException(status_code=404, detail="monitor task not found")
        from ggbot.bus.events import InboundMessage
        from ggbot.research.watcher.workspace import watcher_background_metadata

        inbound = InboundMessage(
            text=watcher_workspace.monitor_prompt(task),
            channel="webui",
            chat_id=f"watcher-{task_id}",
            metadata=watcher_background_metadata(
                watcher_task_id=task_id,
                manual_run=True,
            ),
        )
        await gateway.publish(inbound)
        return {
            "task_id": task_id,
            "queued": True,
            "execution_id": inbound.metadata.get("background_execution_id", ""),
        }

    @app.post("/api/research/watcher/daily-tasks")
    async def create_daily_task(body: dict[str, Any]):
        if watcher_workspace is None:
            raise HTTPException(status_code=503, detail="Watcher workspace not available")
        try:
            return watcher_workspace.create_daily_task(body)
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.patch("/api/research/watcher/daily-tasks/{task_id}")
    async def update_daily_task(task_id: str, body: dict[str, Any]):
        if watcher_workspace is None:
            raise HTTPException(status_code=503, detail="Watcher workspace not available")
        try:
            return watcher_workspace.update_daily_task(task_id, body)
        except (TypeError, ValueError) as exc:
            status = 404 if "not found" in str(exc) else 400
            raise HTTPException(status_code=status, detail=str(exc)) from exc

    @app.delete("/api/research/watcher/daily-tasks/{task_id}")
    async def delete_daily_task(task_id: str):
        if watcher_workspace is None:
            raise HTTPException(status_code=503, detail="Watcher workspace not available")
        if not watcher_workspace.delete_daily_task(task_id):
            raise HTTPException(status_code=404, detail="daily task not found")
        return {"task_id": task_id, "deleted": True}

    @app.post("/api/research/watcher/report-schedules")
    async def configure_report_schedule(body: dict[str, Any]):
        if watcher_workspace is None:
            raise HTTPException(status_code=503, detail="Watcher workspace not available")
        try:
            return watcher_workspace.configure_report_schedule(body)
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/research/watcher/reports/generate")
    async def generate_watcher_report(body: dict[str, Any]):
        if watcher_workspace is None:
            raise HTTPException(status_code=503, detail="Watcher workspace not available")
        report_type = str(body.get("report_type", "daily"))
        if report_type not in {"daily", "weekly", "monthly"}:
            raise HTTPException(status_code=400, detail="invalid report_type")
        from ggbot.bus.events import InboundMessage
        from ggbot.research.watcher.workspace import watcher_background_metadata

        schedule = watcher_workspace.get_report_schedule(report_type) or {"report_type": report_type}
        scheduled_run_at = datetime.now(UTC).isoformat()
        prompt = watcher_workspace.report_prompt(schedule).replace(
            "{{cron_scheduled_run_at}}",
            scheduled_run_at,
        )
        inbound = InboundMessage(
            text=prompt,
            channel="webui",
            chat_id=f"watcher-report-{report_type}",
            metadata=watcher_background_metadata(
                watcher_report_type=report_type,
                manual_run=True,
                scheduled_run_at=scheduled_run_at,
            ),
        )
        await gateway.publish(inbound)
        return {
            "report_type": report_type,
            "queued": True,
            "execution_id": inbound.metadata.get("background_execution_id", ""),
        }

    @app.delete("/api/research/watcher/reports/{report_id}")
    async def delete_watcher_report(report_id: str):
        if watcher_workspace is None:
            raise HTTPException(status_code=503, detail="Watcher workspace not available")
        if not watcher_workspace.delete_report(report_id):
            raise HTTPException(status_code=404, detail="report not found")
        return {"report_id": report_id, "deleted": True}

    # ------------------------------------------------------------------
    # GET /api/research/watcher/items
    # ------------------------------------------------------------------
    @app.get("/api/research/watcher/items")
    async def list_watcher_items(status: str | None = None):
        if watcher_store is None:
            return {"items": [], "count": 0}
        items = watcher_store.get_items(status=status)
        return {
            "items": [
                _watch_item_to_dict(item, watcher_store.get_status(item.item_id))
                for item in items
            ],
            "count": len(items),
        }

    # ------------------------------------------------------------------
    # POST /api/research/watcher/items/{item_id}/accept
    # ------------------------------------------------------------------
    @app.post("/api/research/watcher/items/{item_id}/accept")
    async def accept_watcher_item(item_id: str):
        if watcher_store is None:
            raise HTTPException(status_code=503, detail="Watcher store not available")
        if not watcher_store.accept(item_id):
            raise HTTPException(status_code=404, detail=f"Watcher item '{item_id}' not found")
        return {"item_id": item_id, "status": watcher_store.get_status(item_id)}

    # ------------------------------------------------------------------
    # POST /api/research/watcher/items/{item_id}/dismiss
    # ------------------------------------------------------------------
    @app.post("/api/research/watcher/items/{item_id}/dismiss")
    async def dismiss_watcher_item(item_id: str, body: dict[str, Any] | None = None):
        if watcher_store is None:
            raise HTTPException(status_code=503, detail="Watcher store not available")
        reason = (body or {}).get("reason", "")
        if not watcher_store.dismiss(item_id, str(reason)):
            raise HTTPException(status_code=404, detail=f"Watcher item '{item_id}' not found")
        return {"item_id": item_id, "status": watcher_store.get_status(item_id)}

    # ------------------------------------------------------------------
    # POST /api/research/watcher/items/{item_id}/ingest
    # ------------------------------------------------------------------
    @app.post("/api/research/watcher/items/{item_id}/ingest")
    async def ingest_watcher_item(item_id: str, body: dict[str, Any] | None = None):
        if watcher_store is None:
            raise HTTPException(status_code=503, detail="Watcher store not available")
        payload = body or {}
        collection_id = str(payload.get("collection_id", "")).strip()
        collection = _collection_path_from_request(
            paper_store,
            collection=str(payload.get("collection", "")),
            collection_id=collection_id,
        )
        if not watcher_store.ingest(item_id, collection, collection_id):
            raise HTTPException(status_code=404, detail=f"Watcher item '{item_id}' not found")
        return {
            "item_id": item_id,
            "status": watcher_store.get_status(item_id),
            "collection": collection,
            "collection_id": collection_id,
        }

    # ------------------------------------------------------------------
    # Workflows: Deep Research harness
    # ------------------------------------------------------------------
    @app.get("/api/research/workflows")
    async def workflows_dashboard():
        if workflow_workspace is None:
            return {"templates": [], "runs": []}
        return workflow_workspace.dashboard()

    @app.post("/api/research/workflows/deepresearch/runs")
    async def create_deepresearch_run(body: dict[str, Any]):
        if workflow_workspace is None:
            raise HTTPException(status_code=503, detail="Workflow workspace not available")
        queued = bool(body.get("autostart", True))
        payload = dict(body)
        collection_id = str(payload.get("collection_id", "")).strip()
        if collection_id:
            if paper_store is None:
                raise HTTPException(status_code=503, detail="Paper store not available")
            payload["collection"] = _collection_path_from_request(
                paper_store,
                collection=str(payload.get("collection", "")),
                collection_id=collection_id,
            )
            payload["collection_id"] = collection_id
        try:
            if workflow_service is not None:
                return await workflow_service.create_run(payload, autostart=queued)
            run = workflow_workspace.create_run(payload)
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        if queued:
            await _queue_deepresearch_run(run["run_id"])
        return {
            "run": workflow_workspace.get_run(run["run_id"]),
            "queued": queued,
        }

    @app.get("/api/research/workflows/deepresearch/runs/{run_id}")
    async def get_deepresearch_run(run_id: str):
        if workflow_workspace is None:
            raise HTTPException(status_code=503, detail="Workflow workspace not available")
        run = workflow_workspace.get_run(run_id)
        if run is None:
            raise HTTPException(status_code=404, detail="deep research run not found")
        return run

    @app.get("/api/research/workflows/deepresearch/runs/{run_id}/scheduler")
    async def get_deepresearch_scheduler(run_id: str):
        if workflow_workspace is None:
            raise HTTPException(status_code=503, detail="Workflow workspace not available")
        try:
            return workflow_workspace.scheduler_snapshot(run_id)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/research/workflows/deepresearch/runs/{run_id}/start")
    async def start_deepresearch_run(run_id: str):
        if workflow_workspace is None:
            raise HTTPException(status_code=503, detail="Workflow workspace not available")
        if workflow_workspace.get_run(run_id) is None:
            raise HTTPException(status_code=404, detail="deep research run not found")
        try:
            await _queue_deepresearch_run(run_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"run": workflow_workspace.get_run(run_id), "queued": True}

    @app.post("/api/research/workflows/deepresearch/runs/{run_id}/deterministic")
    async def run_deepresearch_deterministic(
        run_id: str,
        body: dict[str, Any] | None = None,
    ):
        if workflow_workspace is None or workflow_service is None:
            raise HTTPException(status_code=503, detail="Deep Research service not available")
        if workflow_workspace.get_run(run_id) is None:
            raise HTTPException(status_code=404, detail="deep research run not found")
        options = body or {}
        try:
            return await workflow_service.run_deterministic(
                run_id,
                max_task_waves=int(options.get("max_task_waves", 20)),
                max_verification_rounds=options.get("max_verification_rounds"),
                finish_report=bool(options.get("finish_report", True)),
                write_memory=bool(options.get("write_memory", True)),
                use_agent_team=bool(options.get("use_agent_team", False)),
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.delete("/api/research/workflows/deepresearch/runs/{run_id}")
    async def delete_deepresearch_run(run_id: str):
        if workflow_workspace is None:
            raise HTTPException(status_code=503, detail="Workflow workspace not available")
        if not workflow_workspace.delete_run(run_id):
            raise HTTPException(status_code=404, detail="deep research run not found")
        return {"run_id": run_id, "deleted": True}

    async def _queue_deepresearch_run(run_id: str) -> None:
        if workflow_service is not None:
            await workflow_service.queue_agent_run(run_id)
            return

        from ggbot.bus.events import InboundMessage
        from ggbot.research.workflows import deepresearch_background_metadata

        await gateway.publish(InboundMessage(
            text=workflow_workspace.start_prompt(run_id),
            channel="webui",
            chat_id=f"deepresearch-{run_id}",
            metadata=deepresearch_background_metadata(
                deepresearch_run_id=run_id,
                manual_run=True,
            ),
        ))

    logger.info("Research API routes registered (%d endpoints)", 37)
