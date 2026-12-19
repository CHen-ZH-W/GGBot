"""ColPali page storage, inference process and page-to-chunk retrieval."""

from __future__ import annotations

import asyncio
import atexit
import json
import os
import subprocess
import threading
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from queue import Empty, Queue
from typing import Any

from .local import LocalSearchHit
from .processing_runtime import artifact_path

MODEL = "vidore/colpali-v1.3-hf"
REVISION = "133a9eb02947310513f52f8f0d39d622e0eab8dc"


class _Worker:
    """A serial, restartable inference stream shared by clients using one interpreter."""

    def __init__(self, python: str):
        self.python = python
        self.lock = threading.Lock()
        self.process = None
        self.responses = None

    def stop(self):
        process = self.process
        self.process = None
        if process is not None:
            if process.poll() is None:
                process.terminate()
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            process.stdin.close()
            process.stdout.close()

    def start(self):
        self.stop()
        env = {**os.environ, "PYTHONIOENCODING": "utf-8", "TOKENIZERS_PARALLELISM": "false"}
        process = subprocess.Popen(
            [self.python, "-B", "-u", str(Path(__file__).with_name("colpali_worker.py"))],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            env=env,
            encoding="utf-8",
            bufsize=1,
        )
        responses = Queue()

        def read():
            try:
                for line in process.stdout:
                    responses.put(line)
            finally:
                responses.put(None)

        threading.Thread(target=read, daemon=True, name="colpali-output").start()
        self.process = process
        self.responses = responses

    def call(self, request):
        with self.lock:
            if self.process is None or self.process.poll() is not None:
                self.start()
            try:
                self.process.stdin.write(json.dumps(request, ensure_ascii=False) + "\n")
                self.process.stdin.flush()
                line = self.responses.get(timeout=3600 if request["action"] == "build" else 180)
                if line is None:
                    raise RuntimeError("ColPali worker exited before returning a result")
                value = json.loads(line)
            except (OSError, Empty, ValueError, RuntimeError) as e:
                self.stop()
                raise RuntimeError(f"ColPali worker communication failed: {type(e).__name__} {e}") from e
            if "error" in value:
                raise RuntimeError(value["error"])
            return value["data"]


_workers: dict[str, _Worker] = {}
_workers_lock = threading.Lock()


@atexit.register
def close_workers():
    for worker in list(_workers.values()):
        worker.stop()


async def _call(research, **request):
    from .processing_runtime import processing_python

    python = str(processing_python(research))
    with _workers_lock:
        worker = _workers.setdefault(python, _Worker(python))
    spec = dict(
        model=getattr(research, "colpali_model", MODEL),
        revision=getattr(research, "colpali_revision", REVISION),
        device=getattr(research, "colpali_device", "auto"),
    )
    return await asyncio.to_thread(worker.call, {**request, "spec": spec})


async def build_page_index(source: Path, dest: Path, doc_id: str, research: Any):
    """Publish a verified one-based page index in the caller's staging directory."""
    from .processing_runtime import finish_before_cleanup

    return await finish_before_cleanup(
        _call(research, action="build", source=str(source.resolve()), dest=str(dest.resolve()), doc_id=doc_id)
    )


def active_indexes(workspace, documents):
    base = workspace.resolve()
    requests = []
    errors = []
    for doc in documents:
        artifact = doc.metadata.get("multimodal_artifact")
        if not artifact or doc.metadata.get("colpali_indexed") is False:
            continue
        try:
            root = artifact_path(base, doc.doc_id, artifact)
            for relative in ("visual", "visual/index.json", "structured/objects.json"):
                if (root / relative).resolve() != root / relative:
                    raise ValueError("Linked path in active ColPali artifact")
        except (TypeError, OSError, ValueError) as e:
            errors.append(dict(doc_id=doc.doc_id, error=str(e)))
            continue
        sha = doc.metadata.get("source_sha256") or doc.source_hash
        if not root.is_relative_to(base) or root == base or not sha:
            errors.append(dict(doc_id=doc.doc_id, error="Invalid active artifact path or source hash"))
            continue
        if not (root / "visual" / "index.json").is_file():
            errors.append(dict(doc_id=doc.doc_id, error="Active artifact has no ColPali index"))
            continue
        requests.append(dict(doc_id=doc.doc_id, sha=sha, path=str(root / "visual"), artifact=artifact))
    return requests, errors


async def search_pages(research, query, docs):
    if not docs:
        return {"hits": [], "errors": []}
    try:
        return await _call(research, action="search", query=query, docs=docs, top_k=10)
    except (OSError, RuntimeError, ValueError) as e:
        return {"hits": [], "errors": [{"error": str(e)}]}


def rank_page_chunks(store, indexes, hits, embedding, collection, apply_filters):
    """Each selected page votes for up to two chunks, including explicit cross-page links."""
    docs = {d["doc_id"]: d for d in indexes}
    by_doc = defaultdict(list)
    for hit in hits:
        by_doc[hit["doc_id"]].append(hit)
    pools = defaultdict(list)
    errors = []
    for doc_id, pages in by_doc.items():
        doc = docs[doc_id]
        try:
            objects = json.loads(
                (Path(doc["path"]).parent / "structured" / "objects.json").read_text(encoding="utf8")
            )
            if not isinstance(objects, dict) or not all(
                isinstance(obj, dict) and isinstance(obj.get("pages"), list) for obj in objects.values()
            ):
                raise ValueError("Invalid structured object catalog")
        except (OSError, ValueError) as e:
            errors.append(dict(doc_id=doc_id, error=f"Could not load linked objects: {e}"))
            objects = {}
        # A concurrent reindex may have switched active source or chunk version since page selection.
        current = store.get_document_summary(doc_id, collection=collection)
        if not current or current.metadata.get("multimodal_artifact") != doc["artifact"]:
            continue
        for chunk in apply_filters(store.get_document_chunks(doc_id, collection=collection)):
            md = chunk.metadata
            if (
                md.get("source_sha256") != doc["sha"]
                or md.get("multimodal_artifact", doc["artifact"]) != doc["artifact"]
            ):
                continue
            source_pages = set(md.get("pages", []))
            linked = defaultdict(list)
            for oid in md.get("objects", []):
                for page in objects.get(oid, {}).get("pages", []):
                    linked[page].append(oid)
            matching = [p for p in pages if p["page"] in source_pages or p["page"] in linked]
            if not matching or len(chunk.embedding) != len(embedding):
                continue
            similarity = store._cosine_similarity(embedding, chunk.embedding)
            for page in matching:
                p = page["page"]
                origin = dict(page=p, score=page["score"], objects=linked[p], source_sha256=doc["sha"])
                pools[(doc_id, p)].append((similarity, chunk, origin))
    ordered = {}
    for page in hits:
        pool = pools[(page["doc_id"], page["page"])]
        for _, chunk, origin in sorted(pool, key=lambda item: (-item[0], item[1].chunk_id))[:2]:
            if chunk.chunk_id not in ordered:
                ordered[chunk.chunk_id] = LocalSearchHit(
                    chunk.chunk_id,
                    chunk.document_id,
                    chunk.text,
                    0,
                    metadata={**chunk.metadata, "colpali_pages": []},
                )
            ordered[chunk.chunk_id].metadata["colpali_pages"].append(origin)
    return list(ordered.values()), errors


def fuse_hits(text, visual, limit):
    if not visual:
        return text[:limit]
    scores = defaultdict(float)
    candidates = {}
    for group in (text, visual):
        for rank, hit in enumerate(group, 1):
            scores[hit.chunk_id] += 1 / (60 + rank)
            item = candidates.setdefault(hit.chunk_id, hit)
            if hit.metadata.get("colpali_pages") and item is not hit:
                candidates[hit.chunk_id] = replace(
                    item, metadata={**item.metadata, "colpali_pages": hit.metadata["colpali_pages"]}
                )
    ids = sorted(scores, key=lambda key: (-scores[key], key))[:limit]
    return [replace(candidates[key], score=scores[key], rrf_score=scores[key]) for key in ids]
