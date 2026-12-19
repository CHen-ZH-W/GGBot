"""Embedding providers for ggbot local RAG."""

from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from pathlib import Path
from threading import Lock
from typing import Any

import httpx

from ggbot import config as app_config
from ggbot.research.rag.local import LocalRAGStore

DEFAULT_BGE_M3_MODEL = "BAAI/bge-m3"
SUPPORTED_BGE_M3_PROVIDERS = {"bge_m3", "bge-m3", "sentence_transformers"}
SUPPORTED_LOCAL_HASH_PROVIDERS = {"local", "local_hash", "local-hash", "hash"}
DEFAULT_OPENAI_EMBEDDING_MODEL = "text-embedding-3-small"
DEFAULT_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def model_source(model: str, cache_folder: str | None = None) -> str:
    """Prefer complete local model files unless a model or cache was explicitly selected."""
    if cache_folder:
        return model
    if model == DEFAULT_BGE_M3_MODEL:
        directory = app_config.DEFAULT_MODELS_DIR / "bge-m3"
        required = ("config.json", "tokenizer.json", "modules.json", "1_Pooling/config.json")
    elif model == DEFAULT_RERANKER_MODEL:
        directory = app_config.DEFAULT_MODELS_DIR / "reranker"
        required = ("config.json", "tokenizer.json", "tokenizer_config.json")
    else:
        return model
    if all((directory / name).is_file() for name in required) and any(
        (directory / name).is_file() for name in ("model.safetensors", "pytorch_model.bin")
    ):
        return str(directory)
    return model


class EmbeddingProvider(ABC):
    @abstractmethod
    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Return one embedding vector per input text."""

    async def embed_query(self, text: str) -> list[float]:
        vectors = await self.embed_texts([text])
        return vectors[0] if vectors else []


class LocalHashEmbeddingProvider(EmbeddingProvider):
    """Offline hashing-vector fallback."""

    def __init__(self, dimensions: int = 384) -> None:
        self.dimensions = dimensions

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [
            LocalRAGStore.local_embedding(text, dimensions=self.dimensions)
            for text in texts
        ]


class OpenAICompatibleEmbeddingProvider(EmbeddingProvider):
    """OpenAI-compatible /v1/embeddings provider."""

    def __init__(
        self,
        *,
        api_key: str | None,
        model: str,
        base_url: str = "https://api.openai.com/v1",
        timeout: int = 60,
        batch_size: int = 64,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.batch_size = batch_size

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        async with httpx.AsyncClient(timeout=httpx.Timeout(self.timeout)) as client:
            for start in range(0, len(texts), self.batch_size):
                batch = texts[start:start + self.batch_size]
                response = await client.post(
                    f"{self.base_url}/embeddings",
                    headers=headers,
                    json={"model": self.model, "input": batch},
                )
                response.raise_for_status()
                data = response.json().get("data", [])
                data.sort(key=lambda item: item.get("index", 0))
                vectors.extend(item.get("embedding", []) for item in data)
        return vectors


class SentenceTransformersEmbeddingProvider(EmbeddingProvider):
    """Local sentence-transformers embedding provider."""

    def __init__(
        self,
        *,
        model: str = DEFAULT_BGE_M3_MODEL,
        cache_folder: str | None = None,
        batch_size: int = 32,
        normalize_embeddings: bool = True,
    ) -> None:
        self.model_name = model
        self.cache_folder = cache_folder
        self.batch_size = batch_size
        self.normalize_embeddings = normalize_embeddings
        self._model: Any = None
        self._model_lock = Lock()

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return await asyncio.to_thread(self._embed_sync, texts)

    def _embed_sync(self, texts: list[str]) -> list[list[float]]:
        # Index jobs and queries share a model and its tokenizer on this device.
        with self._model_lock:
            return self._encode(texts)

    def _encode(self, texts: list[str]) -> list[list[float]]:
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer  # type: ignore[import-not-found]
            except ImportError as exc:
                raise RuntimeError(
                    "sentence-transformers is required for BGE-M3 embeddings. "
                    "Install ggbot with: pip install -e \".[rag]\""
                ) from exc
            kwargs: dict[str, Any] = {}
            if self.cache_folder:
                kwargs["cache_folder"] = self.cache_folder
            self._model = SentenceTransformer(model_source(self.model_name, self.cache_folder), **kwargs)
        vectors = self._model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=self.normalize_embeddings,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return vectors.tolist()


def create_embedding_provider(config: Any) -> EmbeddingProvider:
    research = getattr(config, "research", None)
    provider = getattr(research, "embedding_provider", "local_hash") if research else "local_hash"
    provider = (provider or "local_hash").lower()
    if provider in SUPPORTED_LOCAL_HASH_PROVIDERS:
        dimensions = getattr(research, "embedding_dimensions", 384) if research else 384
        return LocalHashEmbeddingProvider(dimensions=dimensions)
    if provider in {"openai", "openai_compatible", "openai-compatible"}:
        model = getattr(research, "embedding_model", None) if research else None
        if not model or model == DEFAULT_BGE_M3_MODEL:
            model = DEFAULT_OPENAI_EMBEDDING_MODEL
        return OpenAICompatibleEmbeddingProvider(
            api_key=getattr(research, "embedding_api_key", None),
            model=model,
            base_url=getattr(research, "embedding_base_url", None) or "https://api.openai.com/v1",
            timeout=getattr(research, "embedding_timeout", 60),
        )
    if provider not in SUPPORTED_BGE_M3_PROVIDERS:
        raise ValueError(
            "Unsupported ggbot RAG embedding provider. "
            "Use 'bge_m3', 'local_hash', or an OpenAI-compatible provider."
        )
    model = getattr(research, "embedding_model", None) if research else None
    return SentenceTransformersEmbeddingProvider(
        model=model or DEFAULT_BGE_M3_MODEL,
        cache_folder=_resolve_embedding_cache_path(config),
    )


def _resolve_embedding_cache_path(config: Any) -> str | None:
    research = getattr(config, "research", None)
    raw_path = getattr(research, "embedding_cache_path", None) if research else None
    if not raw_path:
        return None

    path = Path(raw_path).expanduser()
    if path.is_absolute():
        return str(path)

    try:
        workspace = config.workspace_path
    except Exception:
        return str(path.resolve())
    return str((workspace / path).resolve())
