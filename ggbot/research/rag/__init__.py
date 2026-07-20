"""Embedded local RAG for ggbot research workflows."""

from ggbot.research.rag.client import DocumentSummary, RAGClient, SearchResult
from ggbot.research.rag.embeddings import (
    EmbeddingProvider,
    LocalHashEmbeddingProvider,
    OpenAICompatibleEmbeddingProvider,
    SentenceTransformersEmbeddingProvider,
)
from ggbot.research.rag.local import LocalDocument, LocalRAGStore, LocalSearchHit
from ggbot.research.rag.query import ProcessedQuery, QueryProcessor
from ggbot.research.rag.vector import ChromaVectorIndex, VectorSearchHit
from ggbot.research.rag.vision import VisionCaptioner

__all__ = [
    "ChromaVectorIndex",
    "DocumentSummary",
    "EmbeddingProvider",
    "LocalDocument",
    "LocalHashEmbeddingProvider",
    "LocalRAGStore",
    "LocalSearchHit",
    "OpenAICompatibleEmbeddingProvider",
    "ProcessedQuery",
    "QueryProcessor",
    "RAGClient",
    "SearchResult",
    "SentenceTransformersEmbeddingProvider",
    "VectorSearchHit",
    "VisionCaptioner",
]
