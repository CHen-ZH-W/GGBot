"""Watcher tools — ggbot Tool implementations for research monitoring.

Exposes tools for fetching from sources, creating digests, and
providing user feedback (accept / dismiss / ingest).
"""

from __future__ import annotations

import logging
from datetime import UTC, date, datetime
from typing import Any

from ggbot.bus.events import ToolResult
from ggbot.research.watcher.dedup import WatcherDedup
from ggbot.research.watcher.digest import DigestGenerator
from ggbot.research.watcher.scorer import RelevanceScorer
from ggbot.research.watcher.sources import WatchItem, WatchSource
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
        failures: list[str] = []
        for source in targets:
            try:
                items = await source.fetch()
                all_items.extend(items)
            except Exception as exc:
                logger.exception("Source %s fetch error", source.name)
                failures.append(f"{source.name}: {type(exc).__name__}: {exc}")

        if len(failures) == len(targets):
            return ToolResult(
                tool_call_id="", name=self.name, is_error=True,
                output="All watcher sources failed; no successful check was completed.\n" + "\n".join(failures),
            )

        if not all_items:
            return ToolResult(
                tool_call_id="", name=self.name,
                output=("No new items found from successfully checked sources."
                        + ("\nFailed sources:\n" + "\n".join(failures) if failures else "")),
            )

        day = datetime.now(UTC).date().isoformat()
        with self._dedup.batch(all_items) as new_items:
            dedup_count = len(all_items) - len(new_items)
            added = self._store.add_items(new_items, discovered_on=day)
            digest_path, scored = self._digest_gen.update(self._store, self._scorer, day)

        lines = [
            "# Watcher Fetch Results",
            "",
            f"- **Total fetched**: {len(all_items)}",
            f"- **Duplicates removed**: {dedup_count}",
            f"- **New items**: {added}",
            f"- **Digest saved**: {digest_path}",
            "",
        ]
        if failures:
            lines.extend(["## Failed sources", *failures, ""])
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
        return False

    async def execute(self, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
        try:
            day = date.fromisoformat(arguments["date"]) if arguments.get("date") else datetime.now(UTC).date()
        except (TypeError, ValueError):
            return ToolResult(tool_call_id="", name=self.name, output="Use a date in YYYY-MM-DD format.", is_error=True)
        path, _ = self._digest_gen.update(self._store, self._scorer, day.isoformat())

        return ToolResult(
            tool_call_id="", name=self.name,
            output=f"Digest generated: {path}\n\n{path.read_text(encoding='utf-8')[:1000]}",
        )


# ---------------------------------------------------------------------------
# Review and ingest
# ---------------------------------------------------------------------------


class WatcherReviewTool(Tool):
    name = "watcher_review"
    description = "Accept or dismiss a discovery. A reason is optional for dismissal. Use watcher_ingest to import it."
    parameters = {
        "type": "object",
        "properties": {
            "item_id": {"type": "string", "minLength": 1},
            "action": {"type": "string", "enum": ["accept", "dismiss"]},
            "reason": {"type": "string"},
        },
        "required": ["item_id", "action"],
        "additionalProperties": False,
        "if": {"required": ["reason"]},
        "then": {"properties": {"action": {"const": "dismiss"}}},
    }

    def __init__(self, store: WatcherStore) -> None:
        self._store = store

    async def execute(self, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
        item_id = arguments["item_id"]
        action = arguments["action"]
        try:
            ok = self._store.review(item_id, action, arguments.get("reason", ""))
        except ValueError as exc:
            return ToolResult("", self.name, str(exc), is_error=True)
        if not ok:
            return ToolResult("", self.name, f"Item not found: {item_id}", is_error=True)
        status = "Accepted" if action == "accept" else "Dismissed"
        return ToolResult("", self.name, f"{status}: {item_id}")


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
            "Save a watcher item to the paper library and import its full text when a source URL is available. "
            "Returns the paper ID, source status, and whether indexing succeeded. Call "
            "paper_list(scope=collections) first and select an existing collection_id only "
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
        result = await self._store.ingest_source(item_id, collection, collection_id)
        if result is not None:
            detail = (f"{item_id}: {result['status']}, paper_id={result['paper_id']}, "
                      f"indexed={result['indexed']}")
            if result.get("error"):
                detail += f"\nSource or indexing error: {result['error']}"
            return ToolResult(tool_call_id="", name=self.name, output=detail, is_error=bool(result.get("error")))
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
        WatcherReviewTool(store),
        WatcherIngestTool(store),
    ]
