"""Standalone local RAG store for ggbot.

This module adapts the useful parts of the external Modular RAG project for
ggbot's embedded runtime: deterministic document/chunk IDs, source metadata,
recursive-ish text chunking, JSONL persistence, BM25 sparse retrieval, dense
embedding retrieval, and RRF hybrid fusion. It intentionally avoids requiring
MCP or a separate vector database so ggbot can run as a self-contained
assistant while still allowing stronger embedding providers to be configured.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from functools import wraps
from pathlib import Path
from typing import Any

from ggbot.research.papers import without_legacy_paper_fields
from ggbot.research.pdf import extract_pdf
from ggbot.research.rag.chunks import DocumentChunker, LocalChunk, LocalDocument
from ggbot.research.storage import AtomicFileSet, StoreLock

__all__ = [
    "LocalChunk",
    "LocalDocument",
    "LocalRAGStore",
    "LocalSearchHit",
]


def _synchronized(method):
    @wraps(method)
    def wrapped(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)
    return wrapped


@dataclass
class LocalSearchHit:
    chunk_id: str
    document_id: str
    text: str
    score: float
    metadata: dict[str, Any] = field(default_factory=dict)
    bm25_score: float = 0.0
    dense_score: float = 0.0
    rrf_score: float = 0.0


class LocalRAGStore:
    """JSONL-backed local RAG store with hybrid retrieval."""

    _TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]")
    _TEXT_EXTENSIONS = {
        ".txt",
        ".md",
        ".markdown",
        ".rst",
        ".py",
        ".js",
        ".ts",
        ".tsx",
        ".jsx",
        ".json",
        ".yaml",
        ".yml",
        ".toml",
        ".csv",
        ".html",
        ".css",
    }

    def __init__(
        self,
        workspace: Path,
        *,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        k1: float = 1.5,
        b: float = 0.75,
        embedding_dimensions: int = 384,
        extract_images: bool = False,
    ) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be non-negative and smaller than chunk_size")
        self.workspace = workspace
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.k1 = k1
        self.b = b
        self.embedding_dimensions = embedding_dimensions
        self.extract_images = extract_images
        self._dir = workspace / "research" / "rag"
        self._dir.mkdir(parents=True, exist_ok=True)
        self._documents_path = self._dir / "documents.jsonl"
        self._chunks_path = self._dir / "chunks.jsonl"
        self._documents: dict[str, LocalDocument] = {}
        self._chunks: dict[str, LocalChunk] = {}
        self._files = AtomicFileSet(self._dir, ("documents.jsonl", "chunks.jsonl"))
        self._signature = None
        self._lock = StoreLock(self._dir / ".store.lock", self._refresh_locked)
        with self._lock:
            self._load()

    def transaction(self) -> StoreLock:
        """Serialize publication of a document and its derived indexes with store readers."""
        return self._lock

    @_synchronized
    def reload(self) -> None:
        self._files.recover()
        self._load()

    @_synchronized
    def ingest_path(
        self,
        path: str | Path,
        *,
        collection: str = "default",
        document_id: str | None = None,
        title: str | None = None,
        metadata: dict[str, Any] | None = None,
        appended_text: str = "",
    ) -> LocalDocument:
        doc, chunks = self.prepare_path(
            path, collection=collection, document_id=document_id, title=title,
            metadata=metadata, appended_text=appended_text,
        )
        self.replace_document_chunks(doc, chunks)
        return doc

    def prepare_path(
        self, path: str | Path, *, collection: str, document_id: str | None,
        title: str | None, metadata: dict[str, Any] | None, appended_text: str = "",
    ) -> tuple[LocalDocument, list[LocalChunk]]:
        source = Path(path).expanduser()
        if not source.is_absolute():
            source = (self.workspace / source).resolve()
        if not source.exists():
            raise FileNotFoundError(f"RAG source file not found: {source}")
        extracted_text, extracted_metadata = self._extract_source(source)
        text = (extracted_text.rstrip() + "\n\n" + appended_text.strip()).strip()
        if not text.strip():
            raise ValueError(f"RAG source file has no extractable text: {source}")
        content_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
        source_hash = self._source_hash(extracted_text, extracted_metadata)
        doc_id = document_id or self._document_id(str(source), content_hash)
        doc_title = title or source.stem
        doc_metadata = dict(metadata or {})
        doc_metadata.update({
            "source_path": str(source),
            "doc_type": source.suffix.lower().lstrip(".") or "text",
            **extracted_metadata,
        })
        doc = LocalDocument(
            doc_id=doc_id,
            collection=collection,
            title=doc_title,
            source_path=str(source),
            content_hash=content_hash,
            source_hash=source_hash,
            metadata=doc_metadata,
        )
        return doc, self._chunk_document(doc, text)

    def ingest_text(
        self,
        text: str,
        *,
        collection: str = "default",
        document_id: str | None = None,
        title: str = "",
        source_path: str = "",
        content_hash: str | None = None,
        source_hash: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> LocalDocument:
        with self._lock:
            doc, chunks = self.prepare_text(
                text, collection=collection, document_id=document_id, title=title,
                source_path=source_path, content_hash=content_hash, source_hash=source_hash,
                metadata=metadata,
            )
            self.replace_document_chunks(doc, chunks)
            return doc

    def prepare_text(
        self, text: str, *, collection: str, document_id: str | None, title: str,
        source_path: str, metadata: dict[str, Any] | None,
        content_hash: str | None = None, source_hash: str | None = None,
    ) -> tuple[LocalDocument, list[LocalChunk]]:
        if not text.strip():
            raise ValueError("Cannot ingest empty text into RAG")
        actual_hash = content_hash or hashlib.sha256(text.encode("utf-8")).hexdigest()
        doc_id = document_id or self._document_id(source_path or title or "document", actual_hash)
        doc = LocalDocument(
            doc_id=doc_id, title=title or doc_id, source_path=source_path, collection=collection,
            content_hash=actual_hash, source_hash=source_hash or "", metadata=dict(metadata or {}),
        )
        return doc, self._chunk_document(doc, text)

    @_synchronized
    def validate_document_chunks(self, doc: LocalDocument, chunks: list[LocalChunk]) -> None:
        ids = {c.chunk_id for c in chunks}
        if (len(ids) != len(chunks)
                or any(c.document_id != doc.doc_id or c.collection != doc.collection for c in chunks)
                or any(k in self._chunks and self._chunks[k].document_id != doc.doc_id for k in ids)):
            raise ValueError("Chunk IDs, document or collection do not match the document")

    @staticmethod
    def validate_snapshot(documents: list[LocalDocument], chunks: list[LocalChunk]) -> None:
        owners = {doc.doc_id: doc.collection for doc in documents}
        if (len(owners) != len(documents) or len({c.chunk_id for c in chunks}) != len(chunks)
                or any(owners.get(c.document_id) != c.collection for c in chunks)):
            raise ValueError("Duplicate or unowned records in index snapshot")

    @_synchronized
    def replace_snapshot(self, documents: list[LocalDocument], chunks: list[LocalChunk]) -> None:
        """Commit recovered documents and refreshed embeddings in a single journal."""
        self.validate_snapshot(documents, chunks)
        self._documents = {doc.doc_id: doc for doc in documents}
        self._chunks = {chunk.chunk_id: chunk for chunk in chunks}
        self._save()

    @_synchronized
    def replace_document_chunks(self, doc: LocalDocument, chunks: list[LocalChunk]) -> None:
        self.validate_document_chunks(doc, chunks)
        self._documents[doc.doc_id] = doc
        self._chunks = {k: c for k, c in self._chunks.items() if c.document_id != doc.doc_id}
        self._chunks.update((c.chunk_id, c) for c in chunks)
        self._save()

    @_synchronized
    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        collection: str | None = None,
        document_id: str | None = None,
        query_embedding: list[float] | None = None,
        mode: str = "hybrid",
        rrf_k: int = 60,
    ) -> list[LocalSearchHit]:
        """Search chunks using BM25, dense vector search, or RRF hybrid fusion."""
        mode = mode.lower()
        if mode == "bm25":
            return self.bm25_search(
                query,
                top_k=top_k,
                collection=collection,
                document_id=document_id,
            )
        if mode == "dense":
            return self.dense_search(
                query,
                top_k=top_k,
                collection=collection,
                document_id=document_id,
                query_embedding=query_embedding,
            )
        return self.hybrid_search(
            query,
            top_k=top_k,
            collection=collection,
            document_id=document_id,
            query_embedding=query_embedding,
            rrf_k=rrf_k,
        )

    @_synchronized
    def bm25_search(
        self,
        query: str,
        *,
        top_k: int = 5,
        collection: str | None = None,
        document_id: str | None = None,
    ) -> list[LocalSearchHit]:
        query_terms = self._tokenize(query)
        if not query_terms:
            return []

        chunks = self._select_chunks(collection, document_id=document_id)
        if not chunks:
            return []

        tokenized = {chunk.chunk_id: self._tokenize(chunk.text) for chunk in chunks}
        doc_freq: Counter[str] = Counter()
        for terms in tokenized.values():
            doc_freq.update(set(terms))

        avg_doc_length = sum(len(terms) for terms in tokenized.values()) / len(chunks)
        scores: dict[str, float] = {}
        total_docs = len(chunks)
        for term in query_terms:
            df = doc_freq.get(term, 0)
            if df == 0:
                continue
            idf = math.log((total_docs - df + 0.5) / (df + 0.5) + 1.0)
            for chunk in chunks:
                terms = tokenized[chunk.chunk_id]
                tf = terms.count(term)
                if tf == 0:
                    continue
                doc_length = len(terms) or 1
                numerator = tf * (self.k1 + 1)
                denominator = tf + self.k1 * (1 - self.b + self.b * (doc_length / avg_doc_length))
                scores[chunk.chunk_id] = scores.get(chunk.chunk_id, 0.0) + idf * numerator / denominator

        ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:top_k]
        return [
            LocalSearchHit(
                chunk_id=chunk_id,
                document_id=self._chunks[chunk_id].document_id,
                text=self._chunks[chunk_id].text,
                score=score,
                metadata=self._chunks[chunk_id].metadata,
                bm25_score=score,
            )
            for chunk_id, score in ranked
        ]

    @_synchronized
    def dense_search(
        self,
        query: str,
        *,
        top_k: int = 5,
        collection: str | None = None,
        document_id: str | None = None,
        query_embedding: list[float] | None = None,
    ) -> list[LocalSearchHit]:
        chunks = self._select_chunks(collection, document_id=document_id)
        if not chunks:
            return []
        q_embedding = query_embedding or self.local_embedding(query, dimensions=self.embedding_dimensions)
        scores: list[tuple[str, float]] = []
        for chunk in chunks:
            if not chunk.embedding or len(chunk.embedding) != len(q_embedding):
                continue
            score = self._cosine_similarity(q_embedding, chunk.embedding)
            if score > 0:
                scores.append((chunk.chunk_id, score))
        ranked = sorted(scores, key=lambda item: (-item[1], item[0]))[:top_k]
        return [
            LocalSearchHit(
                chunk_id=chunk_id,
                document_id=self._chunks[chunk_id].document_id,
                text=self._chunks[chunk_id].text,
                score=score,
                metadata=self._chunks[chunk_id].metadata,
                dense_score=score,
            )
            for chunk_id, score in ranked
        ]

    @_synchronized
    def hybrid_search(
        self,
        query: str,
        *,
        top_k: int = 5,
        collection: str | None = None,
        document_id: str | None = None,
        query_embedding: list[float] | None = None,
        rrf_k: int = 60,
    ) -> list[LocalSearchHit]:
        bm25_hits = self.bm25_search(
            query,
            top_k=max(top_k * 4, 20),
            collection=collection,
            document_id=document_id,
        )
        dense_hits = self.dense_search(
            query,
            top_k=max(top_k * 4, 20),
            collection=collection,
            document_id=document_id,
            query_embedding=query_embedding,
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
        return [
            LocalSearchHit(
                chunk_id=chunk_id,
                document_id=self._chunks[chunk_id].document_id,
                text=self._chunks[chunk_id].text,
                score=scores["rrf"],
                metadata=self._chunks[chunk_id].metadata,
                bm25_score=scores["bm25"],
                dense_score=scores["dense"],
                rrf_score=scores["rrf"],
            )
            for chunk_id, scores in ranked
        ]

    def update_chunk_embeddings(self, embeddings: dict[str, list[float]]) -> None:
        with self._lock:
            try:
                for key, vector in embeddings.items():
                    if key in self._chunks:
                        self._chunks[key].embedding = vector
                self._save()
            except BaseException:
                self.reload()
                raise

    def update_chunks(
        self,
        updates: dict[str, dict[str, Any]],
        *,
        refresh_local_embeddings: bool = True,
    ) -> None:
        with self._lock:
            for chunk_id, update in updates.items():
                chunk = self._chunks.get(chunk_id)
                if chunk is None:
                    continue
                if "text" in update:
                    chunk.text = str(update["text"])
                    if refresh_local_embeddings:
                        chunk.embedding = self.local_embedding(
                            chunk.text,
                            dimensions=self.embedding_dimensions,
                        )
                metadata = update.get("metadata")
                if isinstance(metadata, dict):
                    chunk.metadata.update(without_legacy_paper_fields(metadata))
            self._save()

    @_synchronized
    def list_collections(self, include_stats: bool = False) -> list[dict[str, Any]]:
        collections: dict[str, dict[str, Any]] = {}
        for doc in self._documents.values():
            item = collections.setdefault(
                doc.collection,
                {"name": doc.collection, "document_count": 0, "chunk_count": 0},
            )
            item["document_count"] += 1
        for chunk in self._chunks.values():
            item = collections.setdefault(
                chunk.collection,
                {"name": chunk.collection, "document_count": 0, "chunk_count": 0},
            )
            item["chunk_count"] += 1
        values = sorted(collections.values(), key=lambda item: item["name"])
        if include_stats:
            return values
        return [{"name": item["name"]} for item in values]

    @_synchronized
    def list_documents(self, collection: str | None = None) -> list[LocalDocument]:
        """List indexed documents, optionally restricted to one collection."""
        docs = [
            doc
            for doc in self._documents.values()
            if collection is None or doc.collection == collection
        ]
        return sorted(docs, key=lambda item: (item.collection, item.title, item.doc_id))

    @_synchronized
    def stats(self, collection: str | None = None) -> dict[str, Any]:
        """Return index health and coverage statistics."""
        docs = self.list_documents(collection=collection)
        chunks = self._select_chunks(collection)
        embedded = [chunk for chunk in chunks if chunk.embedding]
        missing_sources: list[dict[str, str]] = []
        stale_sources: list[dict[str, str]] = []
        for doc in docs:
            if not doc.source_path:
                continue
            source = Path(doc.source_path).expanduser()
            if not source.exists():
                missing_sources.append({"doc_id": doc.doc_id, "source_path": str(source)})
                continue
            try:
                if doc.metadata.get("multimodal_artifact"):
                    with source.open("rb") as stream:
                        current_hash = hashlib.file_digest(stream, "sha256").hexdigest()
                else:
                    current_text, current_metadata = self._extract_source(source)
                    current_hash = self._source_hash(current_text, current_metadata)
            except Exception:
                continue
            expected_hash = self._expected_source_hash(doc)
            if expected_hash and current_hash != expected_hash:
                stale_sources.append({"doc_id": doc.doc_id, "source_path": str(source)})
        return {
            "document_count": len(docs),
            "chunk_count": len(chunks),
            "embedded_chunk_count": len(embedded),
            "embedding_coverage": (len(embedded) / len(chunks)) if chunks else 0.0,
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "collections": self.list_collections(include_stats=True),
            "missing_sources": missing_sources,
            "stale_sources": stale_sources,
            "storage": {
                "documents": str(self._documents_path),
                "chunks": str(self._chunks_path),
            },
        }

    @_synchronized
    def get_document_summary(
        self,
        doc_id: str,
        *,
        collection: str | None = None,
    ) -> LocalDocument | None:
        doc = self._documents.get(doc_id)
        if doc is None:
            return None
        if collection is not None and doc.collection != collection:
            return None
        return doc

    @_synchronized
    def get_document_chunks(
        self,
        doc_id: str,
        *,
        collection: str | None = None,
    ) -> list[LocalChunk]:
        chunks = [
            chunk
            for chunk in self._chunks.values()
            if chunk.document_id == doc_id and (collection is None or chunk.collection == collection)
        ]
        return sorted(chunks, key=lambda c: int(c.metadata.get("chunk_index", 0)))

    @_synchronized
    def get_chunk(self, chunk_id: str) -> LocalChunk | None:
        return self._chunks.get(chunk_id)

    @_synchronized
    def get_chunks_by_id(self, chunk_ids: list[str]) -> dict[str, LocalChunk]:
        return {key: self._chunks[key] for key in chunk_ids if key in self._chunks}

    def remove_document(self, doc_id: str, *, collection: str | None = None) -> bool:
        with self._lock:
            doc = self._documents.get(doc_id)
            if doc is None:
                return False
            if collection is not None and doc.collection != collection:
                return False
            chunks = [
                chunk
                for chunk in self._chunks.values()
                if chunk.document_id == doc_id and (collection is None or chunk.collection == collection)
            ]
            del self._documents[doc_id]
            self._chunks = {
                chunk_id: chunk
                for chunk_id, chunk in self._chunks.items()
                if not (chunk.document_id == doc_id and (collection is None or chunk.collection == collection))
            }
            self._save()
            self._delete_owned_image_files(doc, chunks)
            return True

    def _delete_owned_image_files(self, doc: LocalDocument, chunks: list[LocalChunk]) -> None:
        image_root = (self._dir / "images").resolve()
        image_paths: set[Path] = set()
        for metadata in [doc.metadata, *(chunk.metadata for chunk in chunks)]:
            images = metadata.get("images", []) if isinstance(metadata, dict) else []
            if not isinstance(images, list):
                continue
            for image in images:
                if not isinstance(image, dict):
                    continue
                raw_path = str(image.get("path") or "").strip()
                if not raw_path:
                    continue
                try:
                    target = Path(raw_path).expanduser().resolve()
                    target.relative_to(image_root)
                except (OSError, ValueError):
                    continue
                image_paths.add(target)
        for target in image_paths:
            try:
                if target.exists() and target.is_file():
                    target.unlink()
                parent = target.parent
                if parent != image_root and parent.exists() and not any(parent.iterdir()):
                    parent.rmdir()
            except OSError:
                continue

    def update_document_metadata(
        self,
        doc_id: str,
        *,
        collection: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> bool:
        with self._lock:
            doc = self._documents.get(doc_id)
            if doc is None:
                return False
            if collection is not None:
                doc.collection = collection
            if metadata:
                metadata = without_legacy_paper_fields(metadata)
                for key, value in metadata.items():
                    if value is None:
                        doc.metadata.pop(key, None)
                    else:
                        doc.metadata[key] = value
            for chunk in self._chunks.values():
                if chunk.document_id != doc_id:
                    continue
                if collection is not None:
                    chunk.collection = collection
                    chunk.metadata["collection"] = collection
                if metadata:
                    for key, value in metadata.items():
                        if value is None:
                            chunk.metadata.pop(key, None)
                        else:
                            chunk.metadata[key] = value
            self._save()
            return True

    @_synchronized
    def count_chunks(self, collection: str | None = None) -> int:
        return sum(1 for chunk in self._chunks.values() if collection is None or chunk.collection == collection)

    @_synchronized
    def list_chunks(self, collection: str | None = None) -> list[LocalChunk]:
        """Return persisted chunks for health checks and derived-index rebuilds."""
        return sorted(
            self._select_chunks(collection),
            key=lambda item: (item.collection, item.document_id, item.chunk_id),
        )

    def _chunk_document(self, document: LocalDocument, text: str) -> list[LocalChunk]:
        chunker = DocumentChunker(
            self.chunk_size, self.chunk_overlap, self.embedding_dimensions, self.local_embedding,
        )
        return chunker.split(document, text)


    def _extract_source(self, path: Path) -> tuple[str, dict[str, Any]]:
        suffix = path.suffix.lower()
        if suffix == ".pdf":
            extracted = extract_pdf(
                path,
                image_storage_dir=self._dir / "images" if self.extract_images else None,
                extract_images=self.extract_images,
            )
            metadata: dict[str, Any] = {
                "pdf_extraction_backend": extracted.extraction_backend,
                "doc_hash": extracted.doc_hash,
            }
            if extracted.images:
                metadata["images"] = extracted.images
                metadata["image_count"] = len(extracted.images)
            return extracted.text, metadata
        if suffix in self._TEXT_EXTENSIONS or not suffix:
            return path.read_text(encoding="utf-8", errors="replace"), {}
        return path.read_text(encoding="utf-8", errors="replace"), {}

    def _extract_pdf_text(self, path: Path) -> str:
        return extract_pdf(path).text

    @staticmethod
    def _source_hash(text: str, metadata: dict[str, Any]) -> str:
        """Fingerprint source state independently from text appended at ingest."""
        doc_hash = str(metadata.get("doc_hash") or "").strip()
        if doc_hash:
            return doc_hash
        normalized = text.strip()
        return hashlib.sha256(normalized.encode("utf-8")).hexdigest()

    @staticmethod
    def _expected_source_hash(doc: LocalDocument) -> str:
        if doc.source_hash:
            return doc.source_hash
        # Legacy PDF records already persist the binary file hash in metadata.
        doc_hash = str(doc.metadata.get("doc_hash") or "").strip()
        if doc_hash:
            return doc_hash
        # Legacy text records used the normalized indexed text as content_hash.
        return doc.content_hash


    def snapshot_revision(self) -> tuple:
        """Change token for rechecking a snapshot after an asynchronous computation."""
        with self._lock:
            return self._file_signature()

    def _file_signature(self):
        return tuple(
            (path.stat().st_mtime_ns, path.stat().st_size) if path.exists() else None
            for path in (self._documents_path, self._chunks_path)
        )

    def _refresh_locked(self) -> None:
        self._files.recover()
        if self._signature != self._file_signature():
            self._load()

    def _load(self) -> None:
        self._documents = {}
        self._chunks = {}
        if self._documents_path.exists():
            for data in self._read_jsonl(self._documents_path):
                doc = LocalDocument.from_dict(data)
                if doc.doc_id:
                    self._documents[doc.doc_id] = doc
        if self._chunks_path.exists():
            for data in self._read_jsonl(self._chunks_path):
                chunk = LocalChunk.from_dict(data)
                if chunk.chunk_id:
                    self._chunks[chunk.chunk_id] = chunk
        self._signature = self._file_signature()

    def _save(self) -> None:
        with self._lock:
            try:
                self._files.write({
                    "documents.jsonl": "".join(
                        json.dumps(doc.to_dict(), ensure_ascii=False) + "\n"
                        for doc in sorted(self._documents.values(), key=lambda item: item.doc_id)
                    ),
                    "chunks.jsonl": "".join(
                        json.dumps(chunk.to_dict(), ensure_ascii=False) + "\n"
                        for chunk in sorted(self._chunks.values(), key=lambda item: item.chunk_id)
                    ),
                })
                self._signature = self._file_signature()
            except BaseException:
                self._signature = None
                self._documents = {}
                self._chunks = {}
                raise

    @staticmethod
    def _read_jsonl(path: Path) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        return rows

    @classmethod
    def _tokenize(cls, text: str) -> list[str]:
        return [token.lower() for token in cls._TOKEN_RE.findall(text)]

    def _select_chunks(
        self,
        collection: str | None = None,
        *,
        document_id: str | None = None,
    ) -> list[LocalChunk]:
        return [
            chunk
            for chunk in self._chunks.values()
            if (collection is None or chunk.collection == collection)
            and (document_id is None or chunk.document_id == document_id)
        ]

    @classmethod
    def local_embedding(cls, text: str, *, dimensions: int = 384) -> list[float]:
        """Deterministic local embedding used when no model is configured.

        This is not a replacement for a real semantic embedding model; it is a
        hashing-vector fallback so hybrid retrieval remains operational offline.
        """
        vector = [0.0] * dimensions
        for token in cls._tokenize(text):
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "big") % dimensions
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[index] += sign
        norm = math.sqrt(sum(v * v for v in vector)) or 1.0
        return [v / norm for v in vector]

    @staticmethod
    def _cosine_similarity(a: list[float], b: list[float]) -> float:
        if len(a) != len(b) or not a:
            return 0.0
        dot = sum(x * y for x, y in zip(a, b))
        norm_a = math.sqrt(sum(x * x for x in a)) or 1.0
        norm_b = math.sqrt(sum(y * y for y in b)) or 1.0
        return dot / (norm_a * norm_b)

    @staticmethod
    def _document_id(seed: str, content_hash: str) -> str:
        raw = f"{seed}:{content_hash}".encode("utf-8")
        return "doc_" + hashlib.sha256(raw).hexdigest()[:16]
