"""Watcher tools — ggbot Tool implementations for research monitoring.

Exposes tools for fetching from sources, creating digests, and
providing user feedback (accept / dismiss / ingest).
"""

from __future__ import annotations

import logging
from typing import Any

from ggbot.bus.events import ToolResult
from ggbot.research.watcher.dedup import WatcherDedup
from ggbot.research.watcher.digest import DigestGenerator
from ggbot.research.watcher.scorer import RelevanceScorer
from ggbot.research.watcher.sources import WatchSource, WatchItem
from ggbot.research.watcher.store import WatcherStore
from ggbot.tools.base import Tool, ToolContext

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# watcher_fetch
# ---------------------------------------------------------------------------


class WatcherFetchTool(Tool):
    """Fetch new research items from configured sources."""

    def __init__(
        self,
        sources: list[WatchSource],
        store: WatcherStore,
        dedup: WatcherDedup,
        scorer: RelevanceScorer,
        digest_gen: DigestGenerator,
    ) -> None:
        self._sources = sources
        self._store = store
        self._dedup = dedup
        self._scorer = scorer
        self._digest_gen = digest_gen

    @property
    def name(self) -> str:
        return "watcher_fetch"

    @property
    def description(self) -> str:
        return (
            "Fetch new research papers from all configured watcher sources "
            "(arXiv, RSS feeds, GitHub releases).  Results are deduplicated, "
            "scored against your research profile, and a daily digest is generated."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "source_id": {
                    "type": "string",
                    "description": "Fetch from a specific source by name, or omit for all.",
                },
            },
        }

    @property
    def read_only(self) -> bool:
        return False

    async def execute(self, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
        source_id = arguments.get("source_id") or None
        targets = self._sources
        if not targets:
            return ToolResult(
                tool_call_id="", name=self.name,
                output=(
                    "No watcher sources configured. Add explicit watcher_sources to "
                    "research/profile/profile.yaml or create monitor tasks through conversation."
                ),
            )
        if source_id:
            targets = [s for s in self._sources if s.name == source_id]
            if not targets:
                return ToolResult(
                    tool_call_id="", name=self.name,
                    output=f"Source '{source_id}' not found. Available: {', '.join(s.name for s in self._sources)}",
                    is_error=True,
                )

        all_items: list[WatchItem] = []
        for source in targets:
            try:
                items = await source.fetch()
                all_items.extend(items)
            except Exception:
                logger.exception("Source %s fetch error", source.name)

        if not all_items:
            return ToolResult(
                tool_call_id="", name=self.name,
                output="No new items found from any source.",
            )

        # Deduplicate
        new_items = self._dedup.deduplicate(all_items)
        dedup_count = len(all_items) - len(new_items)

        # Mark new items as seen
        self._dedup.mark_many_seen(new_items)

        # Add to store
        added = self._store.add_items(new_items)

        # Score and generate digest
        scored = self._scorer.score_many(new_items)
        digest_path = self._digest_gen.save(scored)

        lines = [
            f"# Watcher Fetch Results",
            f"",
            f"- **Total fetched**: {len(all_items)}",
            f"- **Duplicates removed**: {dedup_count}",
            f"- **New items**: {added}",
            f"- **Digest saved**: {digest_path}",
            f"",
        ]
        for item, score, reason in scored[:5]:
            lines.append(f"- [{score:.2f}] {item.title[:80]} — {reason}")

        return ToolResult(
            tool_call_id="", name=self.name,
            output="\n".join(lines),
        )


# ---------------------------------------------------------------------------
# watcher_list_sources
# ---------------------------------------------------------------------------


class WatcherListSourcesTool(Tool):
    """List configured watcher sources."""

    def __init__(self, sources: list[WatchSource]) -> None:
        self._sources = sources

    @property
    def name(self) -> str:
        return "watcher_list_sources"

    @property
    def description(self) -> str:
        return "List all configured research watcher data sources."

    @property
    def parameters(self) -> dict[str, Any]:
        return {"type": "object", "properties": {}}

    @property
    def read_only(self) -> bool:
        return True

    async def execute(self, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
        lines = ["# Watcher Sources", ""]
        for s in self._sources:
            lines.append(f"- **{s.name}** ({type(s).__name__})")
        return ToolResult(
            tool_call_id="", name=self.name,
            output="\n".join(lines),
        )


# ---------------------------------------------------------------------------
# watcher_create_digest
# ---------------------------------------------------------------------------


class WatcherCreateDigestTool(Tool):
    """Generate a daily digest from watcher items."""

    def __init__(self, store: WatcherStore, scorer: RelevanceScorer, digest_gen: DigestGenerator) -> None:
        self._store = store
        self._scorer = scorer
        self._digest_gen = digest_gen

    @property
    def name(self) -> str:
        return "watcher_create_digest"

    @property
    def description(self) -> str:
        return "Generate a daily research digest from watcher items."

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "date": {
                    "type": "string",
                    "description": "Date in YYYY-MM-DD format. Defaults to today.",
                },
            },
        }

    @property
    def read_only(self) -> bool:
        return True

    async def execute(self, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
        date_str = arguments.get("date") or None
        # Get new items only
        items = self._store.get_items(status="new")
        if not items:
            return ToolResult(
                tool_call_id="", name=self.name,
                output="No watcher items available for digest.",
            )

        scored = self._scorer.score_many(items)
        path = self._digest_gen.save(scored, date_str)

        return ToolResult(
            tool_call_id="", name=self.name,
            output=f"Digest generated: {path}\n\n{self._digest_gen.generate(scored, date_str)[:1000]}",
        )


# ---------------------------------------------------------------------------
# watcher_accept / dismiss / ingest
# ---------------------------------------------------------------------------


class WatcherAcceptTool(Tool):
    """Accept a watcher item."""

    def __init__(self, store: WatcherStore) -> None:
        self._store = store

    @property
    def name(self) -> str:
        return "watcher_accept"

    @property
    def description(self) -> str:
        return "Accept a watcher item as relevant."

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "item_id": {"type": "string", "description": "The item ID to accept."},
            },
            "required": ["item_id"],
        }

    @property
    def read_only(self) -> bool:
        return False

    async def execute(self, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
        item_id = str(arguments.get("item_id", ""))
        if self._store.accept(item_id):
            return ToolResult(tool_call_id="", name=self.name, output=f"Accepted: {item_id}")
        return ToolResult(tool_call_id="", name=self.name, output=f"Item not found: {item_id}", is_error=True)


class WatcherDismissTool(Tool):
    """Dismiss a watcher item."""

    def __init__(self, store: WatcherStore) -> None:
        self._store = store

    @property
    def name(self) -> str:
        return "watcher_dismiss"

    @property
    def description(self) -> str:
        return "Dismiss a watcher item as not relevant."

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "item_id": {"type": "string", "description": "The item ID to dismiss."},
                "reason": {"type": "string", "description": "Optional reason for dismissal."},
            },
            "required": ["item_id"],
        }

    @property
    def read_only(self) -> bool:
        return False

    async def execute(self, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
        item_id = str(arguments.get("item_id", ""))
        reason = str(arguments.get("reason", ""))
        if self._store.dismiss(item_id, reason):
            return ToolResult(tool_call_id="", name=self.name, output=f"Dismissed: {item_id}")
        return ToolResult(tool_call_id="", name=self.name, output=f"Item not found: {item_id}", is_error=True)


class WatcherIngestTool(Tool):
    """Ingest a watcher item into the paper library."""

    def __init__(self, store: WatcherStore) -> None:
        self._store = store

    @property
    def name(self) -> str:
        return "watcher_ingest"

    @property
    def description(self) -> str:
        return (
            "Ingest a watcher item into the local paper library. Call "
            "paper_collection_list first and select an existing collection_id only "
            "for a clear match; otherwise leave it unclassified."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "item_id": {"type": "string", "description": "The item ID to ingest."},
                "collection_id": {
                    "type": "string",
                    "description": "Optional stable ID of an existing collection.",
                },
            },
            "required": ["item_id"],
        }

    @property
    def read_only(self) -> bool:
        return False

    async def execute(self, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
        item_id = str(arguments.get("item_id", ""))
        collection = str(arguments.get("collection", ""))
        collection_id = str(arguments.get("collection_id", ""))
        if self._store.ingest(item_id, collection, collection_id):
            label = collection_id or collection or "Unclassified"
            return ToolResult(tool_call_id="", name=self.name, output=f"Ingested: {item_id} → collection '{label}'")
        return ToolResult(
            tool_call_id="",
            name=self.name,
            output=(
                f"Unable to ingest {item_id}. The item may not exist, or the selected "
                "collection is not an existing collection_id."
            ),
            is_error=True,
        )


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def create_watcher_tools(
    sources: list[WatchSource],
    store: WatcherStore,
    dedup: WatcherDedup,
    scorer: RelevanceScorer,
    digest_gen: DigestGenerator,
) -> list[Tool]:
    """Create all watcher tools."""
    return [
        WatcherFetchTool(sources, store, dedup, scorer, digest_gen),
        WatcherListSourcesTool(sources),
        WatcherCreateDigestTool(store, scorer, digest_gen),
        WatcherAcceptTool(store),
        WatcherDismissTool(store),
        WatcherIngestTool(store),
    ]
