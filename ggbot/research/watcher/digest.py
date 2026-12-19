"""Daily digest generator for research watcher.

Produces a Markdown digest of the day's research findings, grouped by
relevance tier.
"""

from __future__ import annotations

from datetime import date, datetime, timezone
from pathlib import Path

from ggbot.research.storage import StoreLock, atomic_write
from ggbot.research.watcher.scorer import RelevanceScorer
from ggbot.research.watcher.sources import WatchItem
from ggbot.research.watcher.store import WatcherStore


class DigestGenerator:
    """Generate and persist daily research digests."""

    def __init__(self, workspace: Path) -> None:
        self._dir = workspace / "research" / "watcher" / "digests"
        self._dir.mkdir(parents=True, exist_ok=True)
        self._lock = StoreLock(self._dir / ".digest.lock", lambda: None)

    def update(self, store: WatcherStore, scorer: RelevanceScorer, day: str):
        day = date.fromisoformat(day).isoformat()
        path = self._dir / f"{day}.md"
        with self._lock:
            previous = path.read_text(encoding="utf-8") if path.exists() else ""
            items = store.digest_items(day, previous)
            scored = scorer.score_many(items)
            if scored or not previous:
                self.save(scored, day)
            return path, scored

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate(
        self,
        items: list[tuple[WatchItem, float, str]],
        date_str: str | None = None,
    ) -> str:
        """Build a Markdown digest from scored items.

        Parameters
        ----------
        items : list of (WatchItem, score, reason)
            Pre-scored items, preferably sorted by descending score.
        date_str : str or None
            Date string (YYYY-MM-DD).  Defaults to today (UTC).
        """
        date_str = date_str or datetime.now(timezone.utc).strftime("%Y-%m-%d")

        high = [(it, s, r) for it, s, r in items if s >= 0.7]
        med = [(it, s, r) for it, s, r in items if 0.4 <= s < 0.7]
        low = [(it, s, r) for it, s, r in items if s < 0.4]

        lines: list[str] = [f"# Research Digest — {date_str}", ""]

        lines.append(f"**Total**: {len(items)} items | "
                     f"🔥 High: {len(high)} | "
                     f"⭐ Medium: {len(med)} | "
                     f"💤 Low: {len(low)}")
        lines.append("")

        if high:
            lines.append("## 🔥 High Relevance")
            lines.append("")
            for item, score, reason in high:
                lines.extend(self._format_item(item, score, reason))
                lines.append("")

        if med:
            lines.append("## ⭐ Medium Relevance")
            lines.append("")
            for item, score, reason in med:
                lines.extend(self._format_item(item, score, reason))
                lines.append("")

        if low:
            lines.append("## 💤 Low Relevance")
            lines.append("")
            for item, score, reason in low:
                lines.extend(self._format_item(item, score, reason))
                lines.append("")

        return "\n".join(lines)

    def save(
        self,
        items: list[tuple[WatchItem, float, str]],
        date_str: str | None = None,
    ) -> Path:
        """Generate digest and write to disk.

        Returns the path to the saved digest file.
        """
        date_str = date.fromisoformat(date_str).isoformat() if date_str else datetime.now(timezone.utc).date().isoformat()
        content = self.generate(items, date_str)
        path = self._dir / f"{date_str}.md"
        atomic_write(path, content)
        return path

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _format_item(item: WatchItem, score: float, reason: str) -> list[str]:
        authors = ", ".join(item.authors[:5])
        if len(item.authors) > 5:
            authors += f" et al. ({len(item.authors)} total)"

        lines = [
            f"### {item.title}",
            f"- **Score**: {score:.2f} — {reason}",
            f"- **Source**: {item.source}",
            f"- **URL**: {item.url}",
            f"- **Authors**: {authors or 'Unknown'}",
        ]
        if item.abstract:
            abstract = item.abstract[:400]
            if len(item.abstract) > 400:
                abstract += "..."
            lines.append(f"- **Abstract**: {abstract}")
        return lines
