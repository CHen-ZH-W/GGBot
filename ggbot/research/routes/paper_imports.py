"""Register paper imports endpoints."""

from __future__ import annotations

import asyncio
import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile

from ggbot.channels.uploads import save_upload

from .paper_support import (
    _cleanup_staged_paper_items,
    _collection_path_from_request,
    _http_source_path,
    _index_imported_paper_background,
    _paper_batch_service,
    _research_workspace,
    _safe_upload_stem,
    _stage_paper_upload,
)


def register_paper_imports(app: FastAPI, gateway: Any) -> None:
    paper_store = getattr(gateway, "_paper_store", None)
    rag_client = getattr(gateway, "_rag_client", None)
    memory_store = getattr(gateway, "_research_memory_store", None)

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
                source_path=_http_source_path(body.get("pdf_path") or body.get("source_path"), workspace),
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
        from ggbot.research.papers.ingest import ALLOWED_PAPER_EXTENSIONS
        from ggbot.research.papers.ingest import ingest_paper as ingest_shared

        if suffix not in ALLOWED_PAPER_EXTENSIONS:
            raise HTTPException(status_code=400, detail="Only PDF and Markdown files can be imported")
        workspace = _research_workspace(gateway)
        dest_dir = workspace / "research" / "papers" / "files"
        dest_dir.mkdir(parents=True, exist_ok=True)

        safe_stem = _safe_upload_stem(filename)
        dest = dest_dir / f"upload-{uuid.uuid4().hex[:12]}-{safe_stem}{suffix}"
        upload_size = await save_upload(file, dest)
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
        return {**result.paper.to_dict(), "rag": result.rag, "filename": filename, "size": upload_size}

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
        if len(files) > 100:
            raise HTTPException(status_code=400, detail="At most 100 papers can be imported per batch")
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
                if isinstance(exc, HTTPException):
                    raise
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
