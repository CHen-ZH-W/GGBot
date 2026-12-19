"""Offline source fixtures backed by the real local RAG store."""

from ggbot.research.rag.client import RAGClient


def seed_source(workspace, source_id: str, text: str):
    if workspace.rag_client is None:
        workspace.rag_client = RAGClient(workspace=workspace.workspace)
    return workspace.rag_client.store.ingest_text(text, document_id=source_id, collection="papers")
