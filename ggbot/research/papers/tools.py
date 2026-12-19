"""Paper tools — ggbot Tool implementations for the research assistant."""

from __future__ import annotations

from typing import Any

from ggbot.research.papers.batch import PaperBatchIngestService
from ggbot.research.papers.store import PaperStore
from ggbot.tools.base import Tool

from .index_tools import (
    PaperRAGMaintainTool,
    PaperRAGStatusTool,
)
from .ingest_tools import (
    PaperBatchStatusTool,
    PaperIngestTool,
    PaperReplaceSourceTool,
)
from .library_tools import (
    PaperCiteTool,
    PaperListTool,
    PaperSearchTool,
)
from .read_tool import PaperReadTool


def create_paper_tools(
    store: PaperStore,
    rag_client: Any = None,
    memory_store: Any = None,
    metadata_enricher: Any = None,
    batch_service: PaperBatchIngestService | None = None,
) -> list[Tool]:
    """Create all paper tools bound to the given store and RAG client."""
    return [
        PaperSearchTool(store, rag_client),
        PaperListTool(store),
        PaperReadTool(store, rag_client),
        PaperCiteTool(store),
        PaperIngestTool(store, rag_client, memory_store, metadata_enricher, batch_service),
        PaperReplaceSourceTool(store, rag_client),
        PaperBatchStatusTool(store, rag_client, memory_store, metadata_enricher, batch_service),
        PaperRAGStatusTool(rag_client, store),
        PaperRAGMaintainTool(store, rag_client),
    ]
