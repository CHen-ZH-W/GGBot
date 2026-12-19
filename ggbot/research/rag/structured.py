"""Prepare a PDF in an isolated MinerU process before publishing its source and index."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import shutil
import signal
from functools import lru_cache
from pathlib import Path
from typing import Any

from ggbot import config as app_config

from .chunks import LocalChunk

_WORKER = Path(__file__).with_name("structured_mineru")
_PROJECT = Path(__file__).resolve().parents[3]


def _vulkan_wrapper(research: Any) -> Path | None:
    explicit = getattr(research, "mineru_vulkan_wrapper", None)
    if explicit:
        path = Path(explicit).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"MinerU Vulkan wrapper not found: {path}")
        return path
    # Source checkouts may share the locally provisioned Vulkan loader. Installed
    # wheels run against the system Vulkan implementation by default.
    local = _PROJECT.parent / "reference/doc-processing/mineru-components"
    if (local / ".runtime/vulkan/loader/libvulkan.so.1").is_file():
        script = local / "scripts/with_vulkan.sh"
        if script.is_file():
            return script
    return None


def _tokenizer_source(research: Any) -> tuple[str | None, str | None]:
    explicit = getattr(research, "structured_tokenizer_path", None)
    if explicit:
        return str(Path(explicit).expanduser().resolve()), None
    model = Path(getattr(research, "embedding_model", "") or "").expanduser()
    if "bge-m3" in str(model).lower() and (model / "tokenizer.json").is_file():
        return str((model / "tokenizer.json").resolve()), None
    configured_cache = getattr(research, "embedding_cache_path", None)
    configured = Path(configured_cache).expanduser() if configured_cache else None
    if configured:
        repo = configured / "models--BAAI--bge-m3"
        ref = repo / "refs/main"
        if ref.is_file():
            revision = ref.read_text(encoding="utf-8").strip()
            source = repo / "snapshots" / revision / "tokenizer.json"
            if source.is_file():
                return str(source.resolve()), None
    source = app_config.DEFAULT_MODELS_DIR / "bge-m3" / "tokenizer.json"
    if source.is_file():
        return str(source.resolve()), None
    return None, str(configured.resolve()) if configured else None


def _chunk_limits(research):
    size = int(getattr(research, "structured_chunk_tokens", 512))
    overlap = int(getattr(research, "structured_overlap_tokens", 128 if size > 128 else 32))
    if size < 32 or not 0 <= overlap < size:
        raise ValueError(
            "structured_chunk_tokens must be >= 32 and 0 <= structured_overlap_tokens < structured_chunk_tokens"
        )
    return size, overlap


@lru_cache(maxsize=2)
def _markdown_tokenizer(path, cache):
    from .structured_mineru.build_chunks import load_tokenizer

    return load_tokenizer(path, cache)


def prepare_structured_markdown(snapshot, original, dest, doc_id, research, captions):
    from .structured_markdown import parse_markdown
    from .structured_mineru.build_chunks import build

    dest.mkdir()
    parse_markdown(snapshot, dest, original=original, captions=captions)
    tokenizer = _markdown_tokenizer(*_tokenizer_source(research))
    build(dest, doc_id, tokenizer, *_chunk_limits(research))
    chunks = _load_chunks(dest, snapshot, doc_id)
    snapshot.rename(dest / "source.md")
    return chunks


async def _run(args: list[str], env: dict[str, str], log: Path) -> None:
    with log.open("wb") as stream:
        proc = await asyncio.create_subprocess_exec(
            *args,
            stdout=stream,
            stderr=asyncio.subprocess.STDOUT,
            env=env,
            start_new_session=os.name == "posix",
        )
        try:
            code = await proc.wait()
        except asyncio.CancelledError:
            if os.name == "posix":
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            elif proc.returncode is None:
                proc.kill()
            await proc.wait()
            raise
    if code:
        with log.open("rb") as stream:
            stream.seek(max(0, log.stat().st_size - 2400))
            detail = stream.read().decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"{Path(args[0]).name} document worker exited {code}: {detail}")


def _load_chunks(stage: Path, source: Path, document_id: str) -> list[LocalChunk]:
    data = json.loads((stage / "document.json").read_text(encoding="utf-8"))
    with source.open("rb") as stream:
        source_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    if data["source"]["sha256"] != source_hash or data["document_id"] != document_id:
        raise ValueError("Structured output does not match the source being indexed")
    with (stage / "chunks.jsonl").open(encoding="utf-8") as stream:
        chunks = [LocalChunk.from_dict(json.loads(line)) for line in stream if line.strip()]
    return chunks


async def prepare_structured_pdf(
    source: Path, dest: Path, doc_id: str, research: Any
) -> list[LocalChunk]:
    """Write document.json, objects.json, chunks.jsonl and relative page/visual assets.

    ``dest`` must be new or empty. The caller owns its lifecycle and publishes
    the entire directory only after this function returns successfully.
    """
    from .processing_runtime import processing_python

    source, dest = Path(source).resolve(), Path(dest).resolve()
    if source.suffix.lower() != ".pdf" or not source.is_file():
        raise ValueError(f"Expected a readable PDF: {source}")
    size, overlap = _chunk_limits(research)
    tokenizer_path, cache = _tokenizer_source(research)
    dest.mkdir(parents=True, exist_ok=True)
    if any(dest.iterdir()):
        raise ValueError("MinerU destination must be empty")
    stage = dest / "worker-output"
    python = str(processing_python(research))
    custom = getattr(research, "mineru_pipeline_path", None)
    pipeline = (
        Path(custom).expanduser().resolve() if custom else _WORKER / "run_selected_pipeline.py"
    )
    if not pipeline.is_file():
        raise FileNotFoundError(f"MinerU pipeline not found: {pipeline}")
    device = getattr(research, "mineru_device", "auto")
    if device == "auto":
        device = (
            "gpu"
            if (
                Path("/dev/nvidiactl").exists()
                or os.environ.get("MINERU_LLAMA_CPP_BACKEND") == "vulkan"
                or getattr(research, "mineru_vulkan_wrapper", None)
            )
            else "cpu"
        )
    if device not in {"gpu", "cpu"}:
        raise ValueError("mineru_device must be auto, gpu or cpu")
    env = dict(
        os.environ,
        MINERU_LLAMA_CPP_BACKEND="vulkan" if device == "gpu" else "cpu",
        PYTHONDONTWRITEBYTECODE="1",
    )
    wrapper = _vulkan_wrapper(research) if device == "gpu" else None
    prefix = [shutil.which("bash") or "bash", str(wrapper)] if wrapper else []
    await _run(
        [
            *prefix,
            python,
            "-u",
            "-B",
            str(pipeline),
            "--pdf",
            str(source),
            "--output",
            str(stage),
            "--device",
            device,
        ],
        env,
        dest / "mineru.log",
    )
    await _run(
        [
            python,
            "-B",
            str(_WORKER / "build_chunks.py"),
            "--size",
            str(size),
            "--overlap",
            str(overlap),
            *(["--tokenizer", tokenizer_path] if tokenizer_path else []),
            *(["--cache", cache] if cache else []),
            "--",
            str(stage),
            doc_id,
        ],
        env,
        dest / "chunking.log",
    )
    chunks = await asyncio.to_thread(_load_chunks, stage, source, doc_id)
    for part in stage.iterdir():
        part.rename(dest / part.name)
    stage.rmdir()
    return chunks
