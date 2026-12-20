"""Paper store — JSONL-backed paper metadata CRUD.

Papers are persisted to ``workspace/research/papers/papers.jsonl``
with one JSON object per line.  Only metadata lives here; full-text
chunks stay in the RAG knowledge base.
"""

from __future__ import annotations

import json
import logging
import re
import uuid
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from ggbot.research.papers import Paper, ReadingStatus, without_legacy_paper_fields
from ggbot.research.storage import AtomicFileSet, StoreLock, synchronized as _synchronized

logger = logging.getLogger(__name__)

_PAPERS_FILE = "papers.jsonl"
_COLLECTIONS_FILE = "collections.jsonl"


@dataclass
class PaperCollection:
    """Stable node in the user-managed paper directory tree."""

    collection_id: str
    name: str
    parent_id: str | None = None
    created_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    updated_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PaperCollection":
        return cls(
            collection_id=str(data.get("collection_id", "")),
            name=str(data.get("name", "")).strip(),
            parent_id=str(data["parent_id"]) if data.get("parent_id") else None,
            created_at=str(data.get("created_at", "")) or datetime.now(UTC).isoformat(),
            updated_at=str(data.get("updated_at", "")) or datetime.now(UTC).isoformat(),
        )


@dataclass(frozen=True)
class PaperDuplicateMatch:
    """An existing paper together with the identifier that matched it."""

    paper: Paper
    matched_by: str


class PaperStore:
    """CRUD store for paper metadata backed by a JSONL file."""

    def __init__(self, workspace: Path) -> None:
        self._dir = workspace / "research" / "papers"
        self._dir.mkdir(parents=True, exist_ok=True)
        self._path = self._dir / _PAPERS_FILE
        self._collections_path = self._dir / _COLLECTIONS_FILE
        self._papers: dict[str, Paper] = {}
        self._collections: dict[str, PaperCollection] = {}
        self._files = AtomicFileSet(self._dir, (_PAPERS_FILE, _COLLECTIONS_FILE))
        self._papers_signature: tuple[int, int] | None = None
        self._collections_signature: tuple[int, int] | None = None
        self._lock = StoreLock(self._dir / ".store.lock", self._refresh_locked)
        with self._lock:
            self._load()
            self._load_collections()
            self._migrate_collections()

    # ------------------------------------------------------------------
    # CRUD
    # ------------------------------------------------------------------

    def add(self, paper: Paper) -> Paper:
        """Insert or update a paper (keyed by paper_id)."""
        with self._lock:
            self._reload_papers_if_changed_locked()
            if paper.collection_id or paper.collection.strip():
                collection = self.resolve_collection(
                    collection_id=paper.collection_id,
                    collection=paper.collection,
                )
                if collection is None:
                    raise ValueError("collection not found")
                paper.collection_id = collection.collection_id
                paper.collection = self.collection_path(collection.collection_id)
            else:
                paper.collection_id = ""
                paper.collection = ""
            self._papers[paper.paper_id] = paper
            self._save()
            return paper

    @_synchronized
    def admit_import(
        self, paper: Paper, *, matched_title: str = "", previous_match: PaperDuplicateMatch | None = None
    ) -> tuple[Paper, str]:
        """Admit an import, attaching its first source to an existing catalogue entry."""
        match = self.find_duplicate_match(
            arxiv_id=paper.arxiv_id, doi=paper.doi, source_url=paper.source_url,
            title=matched_title or paper.title,
        )
        if match is None and previous_match is not None and previous_match.matched_by != "title":
            current = self.get(previous_match.paper.paper_id)
            if current is not None:
                match = PaperDuplicateMatch(current, previous_match.matched_by)
        if paper.pdf_path and (match is None or (match.matched_by == "title" and not match.paper.pdf_path)):
            title = self._normalise_title(matched_title or paper.title)
            candidates = [entry for entry in self._papers.values()
                          if not entry.pdf_path and self._normalise_title(entry.title) == title]
            match = None
            if len(candidates) == 1:
                candidate = candidates[0]
                identifiers = ((self._normalise_doi, candidate.doi, paper.doi),
                               (self._normalise_arxiv_id, candidate.arxiv_id, paper.arxiv_id),
                               (self._normalise_url, candidate.source_url, paper.source_url))
                if all(not (old and new) or normalise(old) == normalise(new)
                       for normalise, old, new in identifiers):
                    match = PaperDuplicateMatch(candidate, "title")
        if match is None:
            return self.add(paper), ""
        existing = match.paper
        if existing.pdf_path or not paper.pdf_path:
            return existing, match.matched_by
        source_fields = {"source_kind", "rag_status", "source_filename", "parsed_text_path", "original_pdf_path",
                         "pdf_index_parser", "text_parse_method", "text_parse_model_error"}
        extra = {**paper.extra, **{key: value for key, value in existing.extra.items()
                                  if key not in source_fields and value not in (None, "", [])}}
        upgraded = replace(
            existing, pdf_path=paper.pdf_path, authors=existing.authors or paper.authors,
            venue=existing.venue or paper.venue, year=existing.year or paper.year,
            arxiv_id=existing.arxiv_id or paper.arxiv_id, doi=existing.doi or paper.doi,
            source_url=existing.source_url or paper.source_url,
            collection_id=existing.collection_id or paper.collection_id,
            collection=existing.collection or paper.collection,
            tags=list(dict.fromkeys([*existing.tags, *paper.tags])),
            extra=extra, updated_at=datetime.now(UTC).isoformat(),
        )
        return self.add(upgraded), ""

    def get(self, paper_id: str) -> Paper | None:
        with self._lock:
            self._reload_papers_if_changed_locked()
            return self._papers.get(paper_id)

    @_synchronized
    def uses_source(self, path: Path) -> bool:
        target = path.resolve()
        return any(Path(source).resolve() == target for paper in self._papers.values()
                   for source in (paper.pdf_path, paper.extra.get("parsed_text_path")) if source)

    def find_duplicate(
        self,
        *,
        arxiv_id: str | None = None,
        doi: str | None = None,
        source_url: str = "",
        title: str = "",
    ) -> Paper | None:
        """Find an existing paper while preserving the historical return type."""
        match = self.find_duplicate_match(
            arxiv_id=arxiv_id,
            doi=doi,
            source_url=source_url,
            title=title,
        )
        return match.paper if match is not None else None

    def find_duplicate_match(
        self,
        *,
        arxiv_id: str | None = None,
        doi: str | None = None,
        source_url: str = "",
        title: str = "",
    ) -> PaperDuplicateMatch | None:
        """Find an existing paper and report which normalised field matched."""
        clean_arxiv = self._normalise_arxiv_id(arxiv_id)
        clean_doi = self._normalise_doi(doi)
        clean_url = self._normalise_url(source_url)
        clean_title = self._normalise_title(title)
        with self._lock:
            self._reload_papers_if_changed_locked()
            for paper in self._papers.values():
                if clean_doi and self._normalise_doi(paper.doi) == clean_doi:
                    return PaperDuplicateMatch(paper=paper, matched_by="doi")
                if clean_arxiv and self._normalise_arxiv_id(paper.arxiv_id) == clean_arxiv:
                    return PaperDuplicateMatch(paper=paper, matched_by="arxiv_id")
                if clean_url and self._normalise_url(paper.source_url) == clean_url:
                    return PaperDuplicateMatch(paper=paper, matched_by="source_url")
            if clean_title and not (clean_doi or clean_arxiv or clean_url):
                for paper in self._papers.values():
                    if self._normalise_title(paper.title) == clean_title:
                        return PaperDuplicateMatch(paper=paper, matched_by="title")
        return None

    def list(
        self,
        collection: str | None = None,
        collection_id: str | None = None,
        include_descendants: bool = False,
        status: str | None = None,
        tag: str | None = None,
    ) -> list[Paper]:
        """Return papers matching optional filters."""
        with self._lock:
            self._reload_papers_if_changed_locked()
            allowed_collection_ids: set[str] | None = None
            if collection_id:
                if collection_id not in self._collections:
                    return []
                allowed_collection_ids = (
                    self.descendant_ids(collection_id, include_self=True)
                    if include_descendants
                    else {collection_id}
                )
            elif collection is not None:
                node = self.find_collection(collection)
                if node is not None:
                    allowed_collection_ids = (
                        self.descendant_ids(node.collection_id, include_self=True)
                        if include_descendants
                        else {node.collection_id}
                    )
            result: list[Paper] = []
            for p in self._papers.values():
                if allowed_collection_ids is not None and p.collection_id not in allowed_collection_ids:
                    continue
                if allowed_collection_ids is None and collection is not None and p.collection != collection:
                    continue
                if status is not None and p.reading_status.value != status:
                    continue
                if tag is not None and tag not in p.tags:
                    continue
                result.append(p)
            return sorted(result, key=lambda x: x.updated_at, reverse=True)

    def list_collections(self) -> list[dict[str, Any]]:
        """Return a flat, tree-aware collection list with direct and recursive counts."""
        with self._lock:
            self._reload_papers_if_changed_locked()
            direct_counts = {collection_id: 0 for collection_id in self._collections}
            for paper in self._papers.values():
                direct_counts[paper.collection_id] = direct_counts.get(paper.collection_id, 0) + 1
            result: list[dict[str, Any]] = []
            for node in self._collections.values():
                subtree = self.descendant_ids(node.collection_id, include_self=True)
                result.append({
                    "collection_id": node.collection_id,
                    "name": node.name,
                    "parent_id": node.parent_id,
                    "path": self.collection_path(node.collection_id),
                    "paper_count": direct_counts.get(node.collection_id, 0),
                    "total_paper_count": sum(direct_counts.get(item, 0) for item in subtree),
                })
            return sorted(result, key=lambda item: (item["path"].casefold(), item["collection_id"]))

    def create_collection(self, name: str, parent_id: str | None = None) -> dict[str, Any]:
        """Create a directory below ``parent_id`` or return its existing sibling."""
        with self._lock:
            self._reload_papers_if_changed_locked()
            collection = name.strip()
            if not collection:
                raise ValueError("collection name is required")
            if "/" in collection:
                raise ValueError("collection name cannot contain '/'")
            if parent_id is not None and parent_id not in self._collections:
                raise ValueError("parent collection not found")
            existing = self._find_sibling(collection, parent_id)
            if existing is None:
                node = PaperCollection(
                    collection_id=f"col_{uuid.uuid4().hex[:12]}",
                    name=collection,
                    parent_id=parent_id,
                )
                self._collections[node.collection_id] = node
                self._save()
            else:
                node = existing
            return self.collection_dict(node.collection_id)

    @_synchronized
    def get_collection(self, collection_id: str) -> PaperCollection | None:
        return self._collections.get(collection_id)

    @_synchronized
    def find_collection(self, value: str) -> PaperCollection | None:
        """Resolve a collection by stable id, full path, or unique root name."""
        if value in self._collections:
            return self._collections[value]
        matches = [
            node for node in self._collections.values()
            if self.collection_path(node.collection_id) == value
        ]
        if len(matches) == 1:
            return matches[0]
        roots = [
            node for node in self._collections.values()
            if node.parent_id is None and node.name == value
        ]
        return roots[0] if len(roots) == 1 else None

    def resolve_collection(
        self,
        *,
        collection_id: str = "",
        collection: str = "",
    ) -> PaperCollection | None:
        """Resolve an existing collection without creating one as a side effect."""
        clean_id = collection_id.strip()
        clean_collection = collection.strip()
        if not clean_id and not clean_collection:
            return None
        node = self.get_collection(clean_id) if clean_id else self.find_collection(clean_collection)
        if node is None:
            raise ValueError(
                "collection not found; choose an existing collection_id or leave it empty"
            )
        return node

    @_synchronized
    def collection_dict(self, collection_id: str) -> dict[str, Any]:
        node = self._collections.get(collection_id)
        if node is None:
            raise ValueError("collection not found")
        direct = sum(1 for paper in self._papers.values() if paper.collection_id == collection_id)
        subtree = self.descendant_ids(collection_id, include_self=True)
        total = sum(1 for paper in self._papers.values() if paper.collection_id in subtree)
        return {
            "collection_id": node.collection_id,
            "name": node.name,
            "parent_id": node.parent_id,
            "path": self.collection_path(collection_id),
            "paper_count": direct,
            "total_paper_count": total,
        }

    @_synchronized
    def collection_path(self, collection_id: str) -> str:
        node = self._collections.get(collection_id)
        if node is None:
            return ""
        names: list[str] = []
        seen: set[str] = set()
        while node is not None and node.collection_id not in seen:
            seen.add(node.collection_id)
            names.append(node.name)
            node = self._collections.get(node.parent_id) if node.parent_id else None
        return "/".join(reversed(names))

    @_synchronized
    def descendant_ids(self, collection_id: str, *, include_self: bool = False) -> set[str]:
        result = {collection_id} if include_self else set()
        pending = [collection_id]
        while pending:
            parent_id = pending.pop()
            children = [
                node.collection_id
                for node in self._collections.values()
                if node.parent_id == parent_id and node.collection_id not in result
            ]
            result.update(children)
            pending.extend(children)
        return result

    def update_collection(
        self,
        collection_id: str,
        *,
        name: str | None = None,
        parent_id: str | None | object = ...,
    ) -> dict[str, Any]:
        with self._lock:
            self._reload_papers_if_changed_locked()
            node = self._collections.get(collection_id)
            if node is None:
                raise ValueError("collection not found")
            next_name = node.name if name is None else name.strip()
            if not next_name:
                raise ValueError("collection name is required")
            if "/" in next_name:
                raise ValueError("collection name cannot contain '/'")
            next_parent = node.parent_id if parent_id is ... else parent_id
            if next_parent == collection_id:
                raise ValueError("collection cannot be its own parent")
            if next_parent is not None and next_parent not in self._collections:
                raise ValueError("parent collection not found")
            if next_parent in self.descendant_ids(collection_id):
                raise ValueError("collection cannot be moved into its descendant")
            sibling = self._find_sibling(next_name, next_parent)
            if sibling is not None and sibling.collection_id != collection_id:
                raise ValueError("a collection with this name already exists here")
            node.name = next_name
            node.parent_id = next_parent
            node.updated_at = datetime.now(UTC).isoformat()
            self._refresh_paper_collection_paths(collection_id)
            self._save()
            return self.collection_dict(collection_id)

    def delete_collection(self, collection_id: str) -> dict[str, int]:
        """Remove a collection subtree and keep its papers in the library."""
        with self._lock:
            self._reload_papers_if_changed_locked()
            if collection_id not in self._collections:
                raise ValueError("collection not found")
            removed_ids = self.descendant_ids(collection_id, include_self=True)
            moved_papers = 0
            for paper in self._papers.values():
                if paper.collection_id in removed_ids:
                    paper.collection_id = ""
                    paper.collection = ""
                    paper.updated_at = datetime.now(UTC).isoformat()
                    moved_papers += 1
            for removed_id in removed_ids:
                self._collections.pop(removed_id, None)
            self._save()
            return {
                "collection_count": len(removed_ids),
                "paper_count": moved_papers,
            }

    def update_status(self, paper_id: str, status: ReadingStatus) -> Paper | None:
        with self._lock:
            self._reload_papers_if_changed_locked()
            p = self._papers.get(paper_id)
            if p is None:
                return None
            p.reading_status = status
            self._save()
            return p

    def update_metadata(
        self,
        paper_id: str,
        *,
        collection: str | None = None,
        collection_id: str | None = None,
        tags: list[str] | None = None,
        authors: list[str] | None = None,
        update_authors: bool = False,
        year: int | None = None,
        update_year: bool = False,
        extra: dict[str, Any] | None = None,
        extra_remove: set[str] | None = None,
    ) -> Paper | None:
        """Update user-managed library metadata for a paper."""
        with self._lock:
            self._reload_papers_if_changed_locked()
            paper = self._papers.get(paper_id)
            if paper is None or paper.extra.get("collection_marker"):
                return None
            if collection is not None or collection_id is not None:
                if (collection_id or "").strip() or (collection or "").strip():
                    target = self.resolve_collection(
                        collection_id=collection_id or "",
                        collection=collection or "",
                    )
                    if target is None:
                        raise ValueError("collection not found")
                    paper.collection_id = target.collection_id
                    paper.collection = self.collection_path(target.collection_id)
                else:
                    paper.collection_id = ""
                    paper.collection = ""
            if tags is not None:
                paper.tags = list(dict.fromkeys(tag.strip() for tag in tags if tag.strip()))
            if update_authors:
                paper.authors = list(dict.fromkeys(
                    author.strip() for author in (authors or []) if author.strip()
                ))
            if update_year:
                paper.year = year
            for key in extra_remove or set():
                paper.extra.pop(key, None)
            if extra:
                paper.extra.update(without_legacy_paper_fields(extra))
            paper.updated_at = datetime.now(UTC).isoformat()
            self._save()
            return paper

    def update_source(
        self,
        paper_id: str,
        *,
        pdf_path: str,
        source_url: str | None = None,
        extra: dict[str, Any] | None = None,
        extra_remove: set[str] | None = None,
    ) -> Paper | None:
        """Update a paper's managed source through the live store."""
        with self._lock:
            self._reload_papers_if_changed_locked()
            paper = self._papers.get(paper_id)
            if paper is None or paper.extra.get("collection_marker"):
                return None
            paper.pdf_path = str(pdf_path).strip()
            if source_url is not None:
                paper.source_url = str(source_url).strip()
            for key in extra_remove or set():
                paper.extra.pop(key, None)
            if extra:
                paper.extra.update(without_legacy_paper_fields(extra))
            paper.updated_at = datetime.now(UTC).isoformat()
            self._save()
            return paper

    def add_note(self, paper_id: str, note: str) -> Paper | None:
        with self._lock:
            self._reload_papers_if_changed_locked()
            p = self._papers.get(paper_id)
            if p is None:
                return None
            existing = p.notes_summary
            p.notes_summary = (existing + "\n\n" + note).strip()
            self._save()
            return p

    def remove(self, paper_id: str) -> bool:
        with self._lock:
            self._reload_papers_if_changed_locked()
            if paper_id in self._papers:
                del self._papers[paper_id]
                self._save()
                return True
            return False

    def count(self) -> int:
        with self._lock:
            self._reload_papers_if_changed_locked()
            return len(self._papers)

    def papers_in_collection(self, collection_id: str, *, include_descendants: bool = True) -> list[Paper]:
        return self.list(
            collection_id=collection_id,
            include_descendants=include_descendants,
        )

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def _load(self) -> None:
        snapshot = self._read_papers_snapshot(strict=False)
        if snapshot is not None:
            self._papers = snapshot
        self._papers_signature = self._file_signature(self._path)

    def _refresh_locked(self) -> None:
        self._files.recover()
        self._reload_papers_if_changed_locked()
        signature = self._file_signature(self._collections_path)
        if signature != self._collections_signature:
            self._load_collections()

    def refresh(self) -> bool:
        """Reload externally modified paper metadata without restarting ggbot."""
        with self._lock:
            return self._reload_papers_if_changed_locked()

    def _reload_papers_if_changed_locked(self) -> bool:
        signature = self._file_signature(self._path)
        if signature == self._papers_signature:
            return False
        snapshot = self._read_papers_snapshot(strict=True)
        stable_signature = self._file_signature(self._path)
        if snapshot is None or stable_signature != signature:
            logger.warning("Paper store changed while it was being read; keeping live state")
            return False
        self._papers = snapshot
        self._papers_signature = stable_signature
        logger.info("Reloaded %d paper record(s) after external metadata change", len(snapshot))
        return True

    def _read_papers_snapshot(self, *, strict: bool) -> dict[str, Paper] | None:
        if not self._path.exists():
            return {}
        papers: dict[str, Paper] = {}
        try:
            with open(self._path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        paper = Paper.from_dict(json.loads(line))
                    except Exception:
                        logger.warning("Skipping invalid paper line: %s", line[:80])
                        if strict:
                            return None
                        continue
                    papers[paper.paper_id] = paper
        except OSError:
            logger.exception("Failed to load paper store")
            return None
        return papers

    @staticmethod
    def _file_signature(path: Path) -> tuple[int, int] | None:
        try:
            stat = path.stat()
        except OSError:
            return None
        return stat.st_mtime_ns, stat.st_size

    def _load_collections(self) -> None:
        self._collections = {}
        if not self._collections_path.exists():
            self._collections_signature = None
            return
        try:
            with open(self._collections_path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        node = PaperCollection.from_dict(json.loads(line))
                        if node.collection_id and node.name:
                            self._collections[node.collection_id] = node
                    except Exception:
                        logger.warning("Skipping invalid collection line: %s", line[:80])
        except OSError:
            logger.exception("Failed to load paper collections")
            raise
        self._collections_signature = self._file_signature(self._collections_path)

    def _migrate_collections(self) -> None:
        changed = False
        legacy_markers = [
            paper_id
            for paper_id, paper in self._papers.items()
            if paper.extra.get("collection_marker")
        ]
        legacy_names = {
            paper.collection
            for paper in self._papers.values()
            if paper.collection and not paper.extra.get("collection_marker")
        }
        legacy_names.update(
            self._papers[paper_id].collection
            for paper_id in legacy_markers
            if self._papers[paper_id].collection
        )
        for name in sorted(legacy_names):
            if self.find_collection(name) is None:
                node = PaperCollection(
                    collection_id=self._legacy_collection_id(name),
                    name=name,
                )
                self._collections[node.collection_id] = node
                changed = True
        for paper_id in legacy_markers:
            del self._papers[paper_id]
            changed = True
        for paper in self._papers.values():
            node = self._collections.get(paper.collection_id) if paper.collection_id else None
            if node is None:
                node = self.find_collection(paper.collection)
            if node is None:
                if paper.collection:
                    node = self._resolve_or_create_collection(collection=paper.collection)
                else:
                    if paper.collection_id or paper.collection:
                        paper.collection_id = ""
                        paper.collection = ""
                        changed = True
                    continue
            path = self.collection_path(node.collection_id)
            if paper.collection_id != node.collection_id or paper.collection != path:
                paper.collection_id = node.collection_id
                paper.collection = path
                changed = True
        if changed:
            self._save()

    def _resolve_or_create_collection(
        self,
        *,
        collection_id: str = "",
        collection: str = "",
    ) -> PaperCollection:
        if collection_id:
            node = self._collections.get(collection_id)
            if node is None:
                raise ValueError("collection not found")
            return node
        clean_collection = collection.strip()
        if not clean_collection:
            raise ValueError("collection name is required")
        node = self.find_collection(clean_collection)
        if node is not None:
            return node
        created = self.create_collection(clean_collection)
        return self._collections[created["collection_id"]]

    def _find_sibling(self, name: str, parent_id: str | None) -> PaperCollection | None:
        folded = name.casefold()
        return next(
            (
                node for node in self._collections.values()
                if node.parent_id == parent_id and node.name.casefold() == folded
            ),
            None,
        )

    def _refresh_paper_collection_paths(self, collection_id: str) -> None:
        affected = self.descendant_ids(collection_id, include_self=True)
        for paper in self._papers.values():
            if paper.collection_id in affected:
                paper.collection = self.collection_path(paper.collection_id)

    @staticmethod
    def _normalise_doi(value: str | None) -> str:
        clean = str(value or "").strip().casefold()
        clean = re.sub(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", "", clean)
        return clean.rstrip(" .")

    @staticmethod
    def _normalise_arxiv_id(value: str | None) -> str:
        clean = str(value or "").strip().casefold()
        clean = re.sub(r"^https?://arxiv\.org/(?:abs|pdf)/", "", clean)
        clean = clean.removesuffix(".pdf")
        return re.sub(r"v\d+$", "", clean)

    @staticmethod
    def _normalise_url(value: str) -> str:
        clean = str(value or "").strip()
        if not clean:
            return ""
        try:
            parsed = urlsplit(clean)
        except ValueError:
            return clean.casefold().rstrip("/")
        host = (parsed.hostname or "").casefold()
        port = parsed.port
        netloc = host
        if port and not ((parsed.scheme == "http" and port == 80) or (parsed.scheme == "https" and port == 443)):
            netloc = f"{host}:{port}"
        path = parsed.path.rstrip("/") or "/"
        query = urlencode(sorted(parse_qsl(parsed.query, keep_blank_values=True)))
        return urlunsplit((parsed.scheme.casefold(), netloc, path, query, ""))

    @staticmethod
    def _normalise_title(value: str) -> str:
        clean = re.sub(r"[^\w\s]", " ", str(value or "").casefold())
        return re.sub(r"\s+", " ", clean).strip()

    @staticmethod
    def _legacy_collection_id(name: str) -> str:
        return f"col_{uuid.uuid5(uuid.NAMESPACE_URL, f'ggbot:paper-collection:{name}').hex[:12]}"

    def _save(self) -> None:
        with self._lock:
            try:
                self._files.write({
                    _PAPERS_FILE: "".join(
                        json.dumps(paper.to_dict(), ensure_ascii=False) + "\n"
                        for paper in self._papers.values()
                    ),
                    _COLLECTIONS_FILE: "".join(
                        json.dumps(node.to_dict(), ensure_ascii=False) + "\n"
                        for node in self._collections.values()
                    ),
                })
                self._papers_signature = self._file_signature(self._path)
                self._collections_signature = self._file_signature(self._collections_path)
            except BaseException:
                # The next transaction reloads either the previous snapshot or
                # the durable committed journal; never serve an uncommitted edit.
                self._papers_signature = None
                self._collections_signature = None
                self._papers = {}
                self._collections = {}
                raise
