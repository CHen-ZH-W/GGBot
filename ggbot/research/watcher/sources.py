"""Watcher data source adapters.

Each source implements :class:`WatchSource` to fetch new research items
from a remote API or feed.  Results are normalised into :class:`WatchItem`
dataclass instances.
"""

from __future__ import annotations

import logging
import xml.etree.ElementTree as ET
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# WatchItem
# ---------------------------------------------------------------------------


@dataclass
class WatchItem:
    """A single item discovered by a research watcher source."""

    item_id: str
    title: str
    url: str = ""
    authors: list[str] = field(default_factory=list)
    abstract: str = ""
    source: str = ""
    published_at: str = ""
    doi: str | None = None
    arxiv_id: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# WatchSource ABC
# ---------------------------------------------------------------------------


class WatchSource(ABC):
    """Abstract base for a research data source."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable source identifier."""

    @abstractmethod
    async def fetch(self) -> list[WatchItem]:
        """Fetch new items from this source."""


# ---------------------------------------------------------------------------
# ArxivSource
# ---------------------------------------------------------------------------


class ArxivSource(WatchSource):
    """Fetch papers from the arXiv API (Atom XML)."""

    API_URL = "http://export.arxiv.org/api/query"

    def __init__(
        self,
        categories: list[str] | None = None,
        keywords: list[str] | None = None,
        max_results: int = 20,
    ) -> None:
        self.categories = categories or ["cs.AI", "cs.CL", "cs.LG"]
        self.keywords = keywords or []
        self.max_results = max_results

    @property
    def name(self) -> str:
        cats = "+".join(self.categories[:2])
        return f"arxiv:{cats}"

    def _build_query(self) -> str:
        parts: list[str] = []
        if self.categories:
            cat_q = " OR ".join(f"cat:{c}" for c in self.categories)
            parts.append(f"({cat_q})")
        if self.keywords:
            kw_q = " OR ".join(f"all:{kw}" for kw in self.keywords)
            parts.append(f"({kw_q})")
        return " AND ".join(parts) if parts else "cat:cs.AI"

    async def fetch(self) -> list[WatchItem]:
        import httpx  # noqa: F811

        query = self._build_query()
        params = {
            "search_query": query,
            "start": 0,
            "max_results": self.max_results,
            "sortBy": "submittedDate",
            "sortOrder": "descending",
        }
        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                resp = await client.get(self.API_URL, params=params)
                resp.raise_for_status()
        except Exception:
            logger.exception("ArxivSource fetch failed for %s", self.name)
            raise

        return self._parse(resp.text)

    def _parse(self, xml_text: str) -> list[WatchItem]:
        ns = {
            "atom": "http://www.w3.org/2005/Atom",
            "arxiv": "http://arxiv.org/schemas/atom",
        }
        try:
            root = ET.fromstring(xml_text)
        except ET.ParseError as exc:
            raise ValueError(f"Invalid arXiv feed for {self.name}") from exc

        items: list[WatchItem] = []
        for entry in root.findall("atom:entry", ns):
            title_el = entry.find("atom:title", ns)
            title = title_el.text.strip() if title_el is not None and title_el.text else ""

            id_el = entry.find("atom:id", ns)
            raw_id = id_el.text.strip() if id_el is not None and id_el.text else ""
            # arXiv id URLs look like http://arxiv.org/abs/2101.12345v1
            arxiv_id = raw_id.rsplit("/", 1)[-1].split("v")[0] if "/" in raw_id else raw_id

            summary_el = entry.find("atom:summary", ns)
            abstract = summary_el.text.strip() if summary_el is not None and summary_el.text else ""

            published_el = entry.find("atom:published", ns)
            published = published_el.text.strip() if published_el is not None and published_el.text else ""

            link_el = entry.find("atom:link[@title='pdf']", ns)
            url = link_el.get("href") if link_el is not None else ""
            url = url or raw_id.replace("/abs/", "/pdf/", 1)

            authors: list[str] = []
            for author_el in entry.findall("atom:author", ns):
                name_el = author_el.find("atom:name", ns)
                if name_el is not None and name_el.text:
                    authors.append(name_el.text.strip())

            doi = None
            for link in entry.findall("atom:link", ns):
                href = link.get("href", "")
                if "doi.org" in href:
                    doi = href.rsplit("doi.org/", 1)[-1] if "doi.org/" in href else None

            items.append(WatchItem(
                item_id=f"arxiv:{arxiv_id}",
                title=title,
                url=url,
                authors=authors,
                abstract=abstract,
                source=self.name,
                published_at=published,
                arxiv_id=arxiv_id,
                doi=doi,
            ))

        logger.info("ArxivSource %s fetched %d items", self.name, len(items))
        return items


# ---------------------------------------------------------------------------
# RSSSource
# ---------------------------------------------------------------------------


class RSSSource(WatchSource):
    """Fetch items from an RSS / Atom feed."""

    def __init__(self, name: str, feed_url: str, max_items: int = 20) -> None:
        self._name = name
        self.feed_url = feed_url
        self.max_items = max_items

    @property
    def name(self) -> str:
        return self._name

    async def fetch(self) -> list[WatchItem]:
        try:
            import feedparser  # type: ignore[import-untyped]
        except ImportError as exc:
            raise RuntimeError("feedparser is required for RSS watcher sources") from exc

        import httpx

        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                resp = await client.get(self.feed_url)
                resp.raise_for_status()
        except Exception:
            logger.exception("RSSSource %s fetch failed", self.name)
            raise

        feed = feedparser.parse(resp.text)
        if feed.get("bozo") and not feed.entries:
            raise ValueError(f"Invalid RSS feed for {self.name}")
        items: list[WatchItem] = []
        for entry in feed.entries[: self.max_items]:
            item_id = entry.get("id", entry.get("link", ""))
            items.append(WatchItem(
                item_id=f"rss:{item_id}",
                title=entry.get("title", ""),
                url=entry.get("link", ""),
                authors=[a.get("name", "") for a in entry.get("authors", [])],
                abstract=entry.get("summary", ""),
                source=self.name,
                published_at=entry.get("published", ""),
            ))

        logger.info("RSSSource %s fetched %d items", self.name, len(items))
        return items


# ---------------------------------------------------------------------------
# GitHubSource
# ---------------------------------------------------------------------------


class GitHubSource(WatchSource):
    """Fetch releases from a GitHub repository."""

    API_URL = "https://api.github.com/repos"

    def __init__(self, name: str, owner: str, repo: str, max_items: int = 10) -> None:
        self._name = name
        self.owner = owner
        self.repo = repo
        self.max_items = max_items

    @property
    def name(self) -> str:
        return self._name

    async def fetch(self) -> list[WatchItem]:
        import httpx

        url = f"{self.API_URL}/{self.owner}/{self.repo}/releases?per_page={self.max_items}"
        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                resp = await client.get(
                    url,
                    headers={"Accept": "application/vnd.github.v3+json"},
                )
                resp.raise_for_status()
                data = resp.json()
        except Exception:
            logger.exception("GitHubSource %s fetch failed", self.name)
            raise

        items: list[WatchItem] = []
        for release in data:
            items.append(WatchItem(
                item_id=f"github:{self.owner}/{self.repo}:{release.get('id', '')}",
                title=release.get("name") or release.get("tag_name", ""),
                url=release.get("html_url", ""),
                abstract=release.get("body", "")[:500] if release.get("body") else "",
                source=self.name,
                published_at=release.get("published_at", ""),
            ))

        logger.info("GitHubSource %s fetched %d items", self.name, len(items))
        return items


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def create_default_sources(profile: Any = None) -> list[WatchSource]:
    """Create explicitly configured watcher sources.

    The runtime no longer creates arXiv/RSS defaults by itself.  Users can
    opt in through ``research/profile/profile.yaml`` using ``watcher_sources``.
    """
    sources: list[WatchSource] = []
    specs = getattr(profile, "watcher_sources", []) if profile is not None else []
    for spec in specs or []:
        if not isinstance(spec, dict):
            continue
        kind = str(spec.get("type", "")).strip().lower()
        try:
            if kind == "arxiv":
                keywords = _str_list(spec.get("keywords"))
                if not keywords and profile is not None:
                    keywords = list(getattr(profile, "keywords", [])[:5])
                sources.append(ArxivSource(
                    categories=_str_list(spec.get("categories")) or ["cs.AI", "cs.CL", "cs.LG"],
                    keywords=keywords,
                    max_results=_int_value(spec.get("max_results"), 20),
                ))
            elif kind == "rss":
                feed_url = str(spec.get("feed_url", "")).strip()
                if not feed_url:
                    logger.warning("Skipping RSS watcher source without feed_url")
                    continue
                sources.append(RSSSource(
                    name=str(spec.get("name", "")).strip() or f"rss:{feed_url}",
                    feed_url=feed_url,
                    max_items=_int_value(spec.get("max_items"), 20),
                ))
            elif kind == "github":
                owner = str(spec.get("owner", "")).strip()
                repo = str(spec.get("repo", "")).strip()
                if not owner or not repo:
                    logger.warning("Skipping GitHub watcher source without owner/repo")
                    continue
                sources.append(GitHubSource(
                    name=str(spec.get("name", "")).strip() or f"github:{owner}/{repo}",
                    owner=owner,
                    repo=repo,
                    max_items=_int_value(spec.get("max_items"), 10),
                ))
            elif kind:
                logger.warning("Unknown watcher source type: %s", kind)
        except (TypeError, ValueError):
            logger.exception("Invalid watcher source config: %s", spec)
    return sources


def _str_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item).strip() for item in value if str(item).strip()]


def _int_value(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default
