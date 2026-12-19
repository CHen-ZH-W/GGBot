"""In-process research gateway fixtures."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ggbot.channels.http_channel import HTTPChannel
from ggbot.cron import CronManager
from ggbot.research.api import register_routes
from ggbot.research.memory import ResearchMemoryStore
from ggbot.research.papers.store import PaperStore
from ggbot.research.rag.client import RAGClient
from ggbot.research.watcher.store import WatcherStore
from ggbot.research.watcher.workspace import WatcherWorkspace
from ggbot.research.workflows import DeepResearchWorkspace


class DummySource:
    @property
    def name(self) -> str:
        return "dummy"


class DummyGateway:
    def __init__(self, workspace: Path) -> None:
        self.channels: dict[str, Any] = {}
        self._paper_store = PaperStore(workspace)
        self._rag_client = RAGClient(workspace=workspace)
        self._research_memory_store = ResearchMemoryStore(workspace)
        self._watcher_store = WatcherStore(workspace, paper_store=self._paper_store, rag_client=self._rag_client)
        self._watcher_sources = [DummySource()]
        self.cron_manager = CronManager(workspace)
        self._watcher_workspace = WatcherWorkspace(
            workspace,
            cron_manager=self.cron_manager,
            paper_store=self._paper_store,
            memory_store=self._research_memory_store,
        )
        self._workflow_workspace = DeepResearchWorkspace(
            workspace,
            memory_store=self._research_memory_store,
            rag_client=self._rag_client,
        )
        self.published: list[Any] = []

    async def publish(self, inbound: Any) -> None:
        self.published.append(inbound)


def _app(tmp_path: Path) -> tuple[Any, DummyGateway]:
    channel = HTTPChannel(config={"allowed_hosts": ["testserver"], "host": "127.0.0.1", "port": 18080})
    gateway = DummyGateway(tmp_path)
    gateway.channels[channel.name] = channel
    register_routes(gateway)
    channel._gateway = gateway
    return channel.app, gateway
