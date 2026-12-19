"""In-memory vector index doubles for indexing and recovery tests."""

from __future__ import annotations

from typing import Any

from ggbot.research.rag.embeddings import EmbeddingProvider
from ggbot.research.rag.vector import VectorSearchHit


class StaticEmbeddingProvider(EmbeddingProvider):
    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0] for _ in texts]


class FakeVectorIndex:
    provider = "chroma"

    def __init__(self) -> None:
        self.upserted: list[Any] = []
        self.deleted: list[tuple[str, str | None]] = []
        self.searched_collections: list[list[str]] = []
        self.searched_document_ids: list[str | None] = []

    @property
    def available(self) -> bool:
        return True

    @property
    def status(self) -> dict[str, Any]:
        return {"provider": "chroma", "available": True, "path": "fake"}

    def upsert_chunks(self, chunks: list[Any]) -> None:
        self.upserted.extend(chunks)

    def search(
        self,
        query_embedding: list[float],
        *,
        top_k: int,
        collections: list[str],
        document_id: str | None = None,
    ):
        self.searched_collections.append(list(collections))
        self.searched_document_ids.append(document_id)
        return [
            VectorSearchHit(chunk_id=chunk.chunk_id, score=0.99, metadata=chunk.metadata)
            for chunk in self.upserted
            if chunk.collection in collections
            and (document_id is None or chunk.document_id == document_id)
        ][:top_k]

    def delete_document(self, doc_id: str, *, collection: str | None = None) -> None:
        self.deleted.append((doc_id, collection))


class LeakyVectorIndex(FakeVectorIndex):
    def search(self, query_embedding: list[float], *, top_k: int, collections: list[str]):
        self.searched_collections.append(list(collections))
        return [
            VectorSearchHit(chunk_id=chunk.chunk_id, score=0.99, metadata=chunk.metadata)
            for chunk in self.upserted
        ][:top_k]


class UpsertFailingVectorIndex(FakeVectorIndex):
    def upsert_chunks(self, chunks: list[Any]) -> None:
        raise RuntimeError("chroma upsert failed")


class DeleteFailingVectorIndex(FakeVectorIndex):
    def delete_document(self, doc_id: str, *, collection: str | None = None) -> None:
        raise RuntimeError("chroma delete failed")


class SearchFailingVectorIndex(FakeVectorIndex):
    def search(self, query_embedding: list[float], *, top_k: int, collections: list[str]):
        raise RuntimeError("hnsw segment unreadable")


class RebuildableVectorIndex(FakeVectorIndex):
    def __init__(self) -> None:
        super().__init__()
        self.rebuild_calls: list[dict[str, Any]] = []

    def health_check(self, chunks: list[Any], *, collection: str | None = None):
        selected = [
            chunk for chunk in chunks
            if collection is None or chunk.collection == collection
        ]
        return {
            "healthy": True,
            "probe_performed": True,
            "collections": [],
            "chunk_count": len(selected),
            "redundant_collections": [],
        }

    def rebuild(self, chunks: list[Any], *, collection: str | None = None):
        selected = [
            chunk for chunk in chunks
            if collection is None or chunk.collection == collection
        ]
        self.rebuild_calls.append({"collection": collection, "chunks": list(selected)})
        return {
            "rebuilt": True,
            "removed_collections": ["ggbot_rag_legacy"],
            "promoted_collections": ["ggbot_rag_rebuilt"],
            "health": self.health_check(selected, collection=collection),
        }


class FakeChromaCollection:
    def __init__(self, client: FakeChromaClient, name: str, metadata: dict[str, Any] | None = None):
        self.client = client
        self.name = name
        self.metadata = metadata or {}
        self.rows: dict[str, dict[str, Any]] = {}
        self.query_error = ""

    def upsert(self, *, ids, embeddings, documents, metadatas):
        for chunk_id, embedding, document, metadata in zip(ids, embeddings, documents, metadatas):
            self.rows[str(chunk_id)] = {
                "embedding": embedding,
                "document": document,
                "metadata": metadata,
            }

    def count(self):
        return len(self.rows)

    def query(self, **kwargs):
        if self.query_error:
            raise RuntimeError(self.query_error)
        where = kwargs.get("where") or {}
        rows = [
            (chunk_id, row)
            for chunk_id, row in self.rows.items()
            if all(row["metadata"].get(key) == value for key, value in where.items())
        ]
        ids = [chunk_id for chunk_id, _ in rows[:int(kwargs.get("n_results", 1))]]
        return {
            "ids": [ids],
            "distances": [[0.0] * len(ids)],
            "metadatas": [[self.rows[item]["metadata"] for item in ids]],
        }

    def delete(self, *, where):
        document_id = where.get("document_id")
        self.rows = {
            key: value
            for key, value in self.rows.items()
            if value["metadata"].get("document_id") != document_id
        }

    def modify(self, *, name, metadata):
        self.client.collections.pop(self.name)
        self.name = name
        self.metadata = metadata
        self.client.collections[name] = self


class FakeChromaClient:
    def __init__(self):
        self.collections: dict[str, FakeChromaCollection] = {}

    def create_collection(self, *, name, metadata=None):
        if name in self.collections:
            raise RuntimeError(f"collection {name} already exists")
        collection = FakeChromaCollection(self, name, metadata)
        self.collections[name] = collection
        return collection

    def get_or_create_collection(self, *, name, metadata=None):
        return self.collections.get(name) or self.create_collection(name=name, metadata=metadata)

    def get_collection(self, *, name):
        if name not in self.collections:
            raise RuntimeError(f"collection {name} not found")
        return self.collections[name]

    def list_collections(self, limit=None, offset=None):
        values = list(self.collections.values())
        start = int(offset or 0)
        if limit is None:
            return values[start:]
        return values[start:start + int(limit)]

    def delete_collection(self, *, name):
        if name not in self.collections:
            raise RuntimeError(f"collection {name} not found")
        self.collections.pop(name)
