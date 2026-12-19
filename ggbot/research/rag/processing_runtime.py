"""Locate the document worker runtime and its immutable, per-document artifacts."""
from __future__ import annotations

import asyncio
import hashlib
import importlib.util
import os
import re
import shutil
import sys
from pathlib import Path
from typing import Any


async def finish_before_cleanup(awaitable):
    """Join a staging writer before its caller removes the temporary directory."""
    task = asyncio.create_task(awaitable)
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        while not task.done():
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                continue
            except Exception:
                break
        if not task.cancelled():
            task.exception()
        raise


def processing_python(research: Any) -> str:
    configured = getattr(research, "document_processing_python", None)
    if configured:
        executable = shutil.which(str(Path(configured).expanduser()))
        if not executable:
            raise FileNotFoundError(f"document_processing_python is not executable: {configured}")
        return executable
    if importlib.util.find_spec("docvortex") is not None:
        return sys.executable
    python = "python.exe" if os.name == "nt" else "bin/python"
    prefix = Path(sys.prefix)
    candidates = [
        prefix.parent / "doc-processing", prefix / "envs" / "doc-processing",
        Path.home() / ".conda/envs/doc-processing",
    ]
    for candidate in candidates:
        executable = candidate / python
        if executable.is_file():
            return str(executable)
    return sys.executable


def artifact_parent(workspace: Path, doc_id: str) -> Path:
    owner = hashlib.sha256(doc_id.encode("utf-8")).hexdigest()
    return workspace.resolve() / "research" / "rag" / "multimodal" / owner


def artifact_path(workspace: Path, doc_id: str, relative: str) -> Path:
    """Only accept a published revision belonging to this document."""
    root = workspace.resolve()
    path = root / relative
    if (not relative or Path(relative).is_absolute()
            or path.parent != artifact_parent(root, doc_id)
            or not re.fullmatch("[0-9a-f]{32}", path.name)
            or path.resolve() != path):
        raise ValueError("Invalid multimodal artifact location")
    return path


def read_markdown_snapshot(path: Path, digest: str) -> str:
    if path.resolve() != path:
        raise ValueError("Invalid indexed Markdown snapshot location")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("The indexed Markdown source failed its integrity check.")
    return raw.decode("utf-8", errors="replace")
