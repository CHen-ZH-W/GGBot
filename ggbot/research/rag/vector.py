"""Vector-store adapters for ggbot local RAG."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ggbot.research.rag.local import LocalChunk


@dataclass
class VectorSearchHit:
    """A dense vector hit returned by an external vector store."""

    chunk_id: str
    score: float
    metadata: dict[str, Any] = field(default_factory=dict)


class ChromaVectorIndex:
    """ChromaDB-backed vector index for ggbot RAG chunks."""

    def __init__(
        self,
        workspace: Path,
        *,
        persist_path: str | Path | None = None,
        collection_prefix: str = "ggbot_rag",
    ) -> None:
        self.workspace = workspace
        self.persist_path = Path(persist_path).expanduser() if persist_path else (
            workspace / "research" / "rag" / "chroma"
        )
        if not self.persist_path.is_absolute():
            self.persist_path = (workspace / self.persist_path).resolve()
        self.collection_prefix = collection_prefix
        self._client: Any = None
        self._import_error: str = ""

    @property
    def provider(self) -> str:
        return "chroma"

    @property
    def available(self) -> bool:
        try:
            self._ensure_client()
            return True
        except Exception as exc:
            self._import_error = str(exc)
            return False

    @property
    def status(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "available": self.available,
            "path": str(self.persist_path),
            "error": self._import_error,
        }

    def upsert_chunks(self, chunks: list[LocalChunk]) -> None:
        if not chunks:
            return
        client = self._ensure_client()
        grouped: dict[str, list[LocalChunk]] = {}
        for chunk in chunks:
            if chunk.embedding:
                grouped.setdefault(chunk.collection, []).append(chunk)
        for collection_name, collection_chunks in grouped.items():
            collection = client.get_or_create_collection(
                name=self._chroma_collection_name(collection_name),
                metadata={"ggbot_collection": collection_name},
            )
            collection.upsert(
                ids=[chunk.chunk_id for chunk in collection_chunks],
                embeddings=[chunk.embedding for chunk in collection_chunks],
                documents=[chunk.text for chunk in collection_chunks],
                metadatas=[
                    self._metadata_for_chroma({
                        **chunk.metadata,
                        "collection": chunk.collection,
                        "document_id": chunk.document_id,
                    })
                    for chunk in collection_chunks
                ],
            )

    def search(
        self,
        query_embedding: list[float],
        *,
        top_k: int,
        collections: list[str],
    ) -> list[VectorSearchHit]:
        if not query_embedding or top_k <= 0:
            return []
        client = self._ensure_client()
        hits: list[VectorSearchHit] = []
        for raw_collection in collections:
            try:
                collection = client.get_collection(
                    name=self._chroma_collection_name(raw_collection),
                )
            except Exception:
                continue
            result = collection.query(
                query_embeddings=[query_embedding],
                n_results=top_k,
                include=["metadatas", "distances"],
            )
            ids = (result.get("ids") or [[]])[0]
            distances = (result.get("distances") or [[]])[0]
            metadatas = (result.get("metadatas") or [[]])[0]
            for chunk_id, distance, metadata in zip(ids, distances, metadatas):
                score = 1.0 / (1.0 + float(distance))
                hits.append(VectorSearchHit(
                    chunk_id=str(chunk_id),
                    score=score,
                    metadata=dict(metadata or {}),
                ))
        hits.sort(key=lambda item: (-item.score, item.chunk_id))
        return hits[:top_k]

    def delete_document(self, doc_id: str, *, collection: str | None = None) -> None:
        client = self._ensure_client()
        collections = [collection] if collection is not None else [
            item.name.removeprefix(f"{self.collection_prefix}_")
            for item in client.list_collections()
            if item.name.startswith(f"{self.collection_prefix}_")
        ]
        for raw_collection in collections:
            if raw_collection is None:
                continue
            try:
                chroma_collection = client.get_collection(
                    name=self._chroma_collection_name(raw_collection),
                )
                chroma_collection.delete(where={"document_id": doc_id})
            except Exception:
                continue

    def _ensure_client(self) -> Any:
        if self._client is not None:
            return self._client
        try:
            import chromadb  # type: ignore[import-not-found]
            from chromadb.config import Settings as ChromaSettings  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "chromadb is not installed. Install ggbot with the rag extra or "
                "add chromadb to the environment."
            ) from exc
        self.persist_path.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(
            path=str(self.persist_path),
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        return self._client

    def _chroma_collection_name(self, collection: str) -> str:
        clean = re.sub(r"[^A-Za-z0-9_-]+", "_", collection.strip() or "default")
        clean = clean.strip("_") or "default"
        name = f"{self.collection_prefix}_{clean}"
        if len(name) < 3:
            name = f"{name}_collection"
        return name[:63]

    @staticmethod
    def _metadata_for_chroma(metadata: dict[str, Any]) -> dict[str, Any]:
        output: dict[str, Any] = {}
        for key, value in metadata.items():
            if value is None or isinstance(value, str | int | float | bool):
                output[key] = value
            elif isinstance(value, list | dict):
                output[key] = json.dumps(value, ensure_ascii=False)
            else:
                output[key] = str(value)
        return output
