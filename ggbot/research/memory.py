"""Layered research memory stores.

This module keeps research-specific long-term memory and shared evidence
separate from session transcripts, research profile metadata, and paper RAG.
"""

from __future__ import annotations

import json
import re
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ggbot.research.storage import StoreLock, atomic_write


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


class ResearchMemoryStore:
    """Persistent research memory plus a shared evidence pool."""

    MEMORY_KINDS = {
        "direction",
        "research_profile",
        "read_paper",
        "experiment_plan",
        "experiment_result",
        "stage_conclusion",
        "verified_knowledge",
        "research_hypothesis",
        "preference",
        "decision",
        "open_question",
    }
    MEMORY_STATUS = {
        "open",
        "verified",
        "tentative",
        "contradicted",
        "outdated",
        "superseded",
    }
    EVIDENCE_KINDS = {
        "citation",
        "quote",
        "paper_metadata",
        "agent_observation",
        "intermediate_result",
        "conflict",
        "claim",
    }

    def __init__(self, workspace: Path) -> None:
        self.workspace = Path(workspace)
        self._memory_dir = self.workspace / "research" / "memory"
        self._evidence_dir = self.workspace / "research" / "evidence"
        self._memory_dir.mkdir(parents=True, exist_ok=True)
        self._evidence_dir.mkdir(parents=True, exist_ok=True)
        self.papers = None
        self.rag_store = None
        self._memory_path = self._memory_dir / "memory.jsonl"
        self._evidence_path = self._evidence_dir / "evidence.jsonl"
        self._lock = StoreLock(self._memory_dir / ".memory.lock", lambda: None)

    def record_memory(self, data: dict[str, Any]) -> dict[str, Any]:
        return self._record(data, evidence=False)[0]

    def record_evidence(self, data: dict[str, Any]) -> dict[str, Any]:
        return self._record(data, evidence=True)[0]

    def record_workflow_entry(
        self, data: dict[str, Any], *, evidence: bool,
    ) -> tuple[dict[str, Any], bool]:
        """Report whether a workflow write changed the store, under its deduplication lock."""
        if data.get("status") != "verified":
            return self._record(data, evidence=evidence)
        proofs = data.get("source_proofs", [])
        refs = _str_list(data.get("source_refs"))
        if (data.get("kind") != ("claim" if evidence else "verified_knowledge")
                or not all(any(ref.startswith(prefix) for ref in refs)
                           for prefix in ("run:", "claim:", "evidence:"))
                or not self._proofs_current(proofs)):
            raise ValueError("Verified research requires a current source-bound verification")
        return self._record(data, evidence=evidence, proofs=proofs)

    def _record(self, data: dict[str, Any], *, evidence: bool,
                proofs: list[dict[str, str]] | None = None) -> tuple[dict[str, Any], bool]:
        kind = str(data.get("kind", "")).strip() or ("agent_observation" if evidence else "stage_conclusion")
        kinds = self.EVIDENCE_KINDS if evidence else self.MEMORY_KINDS
        if kind not in kinds:
            raise ValueError(f"kind must be one of: {', '.join(sorted(kinds))}")
        if kind == "paper_metadata":
            raise ValueError("Look up paper metadata in the paper library")
        content = str(data.get("content", "")).strip()
        if not content:
            raise ValueError("content is required")
        refs = _str_list(data.get("source_refs"))
        tags = _str_list(data.get("tags"))
        if proofs:
            status = "verified"
        elif evidence:
            status = str(data.get("status", "open")).strip() or "open"
            if status in {"verified", "library"}:
                status = "tentative"
        else:
            status = self._memory_status(data.get("status"), kind, refs)
        path = self._evidence_path if evidence else self._memory_path
        key = "evidence" if evidence else "memory"
        task = str(data.get("task_id", "")).strip() if evidence else ""
        origin = "verified_workflow" if proofs else str(data.get("origin", "")).strip()
        versions = self._paper_versions(refs)
        with self._lock:
            existing = self._find_duplicate(path, kind=kind, content=content, task_id=task,
                                            proofs=proofs, versions=versions)
            if existing is not None:
                updated = dict(existing)
                updated["source_refs"] = list(dict.fromkeys([*existing.get("source_refs", []), *refs]))
                updated["tags"] = list(dict.fromkeys([*existing.get("tags", []), *tags]))
                if versions:
                    updated["paper_versions"] = {**existing.get("paper_versions", {}), **versions}
                if updated != existing:
                    self._replace_entry(path, updated)
                return updated, updated != existing
            entry = {
                f"{key}_id": _id(key), "kind": kind, "content": content, "tags": tags,
                "source_refs": refs, "status": status,
                "confidence": _confidence(data.get("confidence", "medium")),
                "importance": _importance(data.get("importance", "medium")),
                "origin": origin, "session_key": str(data.get("session_key", "")).strip(),
                "related_memory_ids": self._related_memory_ids(content, tags),
                "created_at": _now(),
            }
            if evidence:
                entry.update(task_id=task, agent_id=str(data.get("agent_id", "")).strip())
            if versions:
                entry["paper_versions"] = versions
            if proofs:
                entry["source_proofs"] = proofs
            self._append_jsonl(path, entry)
            return entry, True

    def retire_memory(self, memory_id: str, *, reason: str = "outdated") -> dict[str, Any]:
        """Withdraw a note from active use while preserving its audit trail."""
        if reason not in {"outdated", "superseded", "contradicted"}:
            raise ValueError("Invalid retirement reason")
        with self._lock:
            for item in self._load_jsonl(self._memory_path):
                if item.get("memory_id") == memory_id:
                    if item.get("status") != reason:
                        item.update(status=reason, updated_at=_now())
                        self._replace_entry(self._memory_path, item)
                    return item
        raise ValueError("Unknown memory id")

    def _catalog(self):
        if self.papers is None and (self.workspace / "research/papers/papers.jsonl").is_file():
            from ggbot.research.papers.store import PaperStore
            self.papers = PaperStore(self.workspace)
        return self.papers

    def _paper_versions(self, refs: list[str]) -> dict[str, str]:
        ids = {ref[6:].split("#", 1)[0] for ref in refs if ref.startswith("paper:")}
        if not ids or self._catalog() is None:
            return {}
        return {pid: str(paper.extra.get("source_revision", "legacy"))
                for pid in ids if (paper := self.papers.get(pid)) is not None}

    def _proofs_current(self, proofs: list[dict[str, str]]) -> bool:
        if not isinstance(proofs, list) or not proofs or not all(isinstance(p, dict) for p in proofs):
            return False
        from ggbot.research.workflows.grounding import text_digest
        if self.rag_store is None:
            from ggbot.research.rag.local import LocalRAGStore
            self.rag_store = LocalRAGStore(self.workspace)
        chunks = self.rag_store.get_chunks_by_id([str(p.get("chunk_id", "")) for p in proofs])
        return all((chunk := chunks.get(proof.get("chunk_id"))) is not None
                   and chunk.document_id == proof.get("document_id")
                   and text_digest(chunk.text) == proof.get("source_sha256")
                   for proof in proofs)

    def _active(self, path: Path) -> list[dict[str, Any]]:
        # Never expose legacy paper snapshots as current evidence. An explicit
        # catalogue lookup below always renders the live records.
        active = []
        for item in self._load_jsonl(path):
            if item.get("kind") == "paper_metadata" or item.get("status") in {
                "contradicted", "outdated", "superseded", "retracted", "dropped",
            }:
                continue
            if item.get("status") == "verified" and not self._proofs_current(item.get("source_proofs", [])):
                continue
            refs = _str_list(item.get("source_refs"))
            if any(ref.startswith("paper:") for ref in refs) and self._catalog() is not None:
                versions = self._paper_versions(refs)
                expected = item.get("paper_versions", {})
                refs = [ref for ref in refs if not ref.startswith("paper:") or
                        versions.get(pid := ref[6:].split("#", 1)[0]) == expected.get(pid, "legacy")]
                if not any(ref.startswith("paper:") for ref in refs):
                    continue
                item["source_refs"] = refs
            active.append(item)
        return active

    def lookup(
        self, *, evidence: bool, query: str | None = None, kinds: set[str] | None = None,
        tag: str | None = None, task_id: str | None = None, limit: int = 20,
    ) -> list[dict[str, Any]]:
        """Filter active entries before ranking, keeping the two stores and their scopes distinct."""
        if (evidence and tag) or (not evidence and task_id):
            raise ValueError("Use tag for memory and task_id for evidence")
        path = self._evidence_path if evidence else self._memory_path
        items = [] if evidence and kinds == {"paper_metadata"} else self._active(path)
        if evidence and kinds and "paper_metadata" in kinds and not task_id:
            catalog = self._catalog()
            if catalog is not None:
                papers = catalog.list()
                if query is None:
                    papers = papers[:max(1, limit)]
                items.extend(self.paper_metadata(paper, paper.extra.get("rag_status")) for paper in papers)
        items = [
            item for item in items
            if (not kinds or item.get("kind") in kinds)
            and (not tag or tag in item.get("tags", []))
            and (not task_id or item.get("task_id") == task_id)
        ]
        if query is not None:
            return _rank_items(items, query, limit=limit)
        return sorted(items, key=lambda item: item.get("created_at", ""), reverse=True)[:max(1, limit)]

    def list_memory(
        self, *, kind: str | None = None, tag: str | None = None, limit: int = 20,
    ) -> list[dict[str, Any]]:
        return self.lookup(evidence=False, kinds={kind} if kind else None, tag=tag, limit=limit)

    def search_memory(
        self, query: str, *, kinds: set[str] | None = None, tag: str | None = None, limit: int = 8,
    ) -> list[dict[str, Any]]:
        return self.lookup(evidence=False, query=query, kinds=kinds, tag=tag, limit=limit)

    def list_evidence(
        self, *, kind: str | None = None, task_id: str | None = None, limit: int = 20,
    ) -> list[dict[str, Any]]:
        return self.lookup(evidence=True, kinds={kind} if kind else None, task_id=task_id, limit=limit)

    def search_evidence(
        self, query: str, *, kinds: set[str] | None = None, task_id: str | None = None, limit: int = 8,
    ) -> list[dict[str, Any]]:
        return self.lookup(evidence=True, query=query, kinds=kinds, task_id=task_id, limit=limit)

    def to_prompt_block(self, *, query: str = "", limit: int = 3) -> str:
        """Only short, relevant hints belong in chat. Read primary evidence on demand."""
        if not _search_tokens(query):
            return ""
        items = self.search_memory(query, limit=limit)
        if not items:
            return ""
        lines = ["Prior research notes. Recheck claims against the original sources."]
        for item in items:
            refs = ", ".join(_str_list(item.get("source_refs"))[:3])
            lines.append(f"- {item['memory_id']} [{item['kind']}/{item.get('status', 'open')}] "
                         f"{_excerpt(item.get('content'), 320)} ({refs[:200]})")
        return "\n".join(lines)

    def sediment_report(self, report: dict[str, Any]) -> dict[str, Any] | None:
        content = str(report.get("content", "")).strip()
        if not content or _empty_report(content):
            return None
        report_type = str(report.get("report_type", "report"))
        period = f"{report.get('period_start', '')} to {report.get('period_end', '')}".strip()
        summary = _excerpt(content, 1200)
        return self.record_memory({
            "kind": "stage_conclusion",
            "content": (
                f"{report_type} research report ({period}) saved as "
                f"'{report.get('title', '')}'. Key content: {summary}"
            ),
            "tags": ["report", report_type],
            "source_refs": [f"report:{report.get('report_id', '')}"],
            "confidence": "medium",
        })

    @staticmethod
    def paper_metadata(paper: Any, rag: dict[str, Any] | None = None) -> dict[str, Any]:
        refs = [f"paper:{paper.paper_id}"]
        if getattr(paper, "doi", ""):
            refs.append(f"doi:{paper.doi}")
        if getattr(paper, "arxiv_id", ""):
            refs.append(f"arxiv:{paper.arxiv_id}")
        if getattr(paper, "source_url", ""):
            refs.append(str(paper.source_url))
        authors = ", ".join(getattr(paper, "authors", []) or [])
        meta = [
            f"Paper added to library: {paper.title}",
            f"Authors: {authors or 'unknown'}",
            f"Venue/year: {getattr(paper, 'venue', '') or 'unknown'} {getattr(paper, 'year', '') or ''}".strip(),
            f"Collection: {getattr(paper, 'collection', '')}",
        ]
        if rag and rag.get("indexed"):
            meta.append(f"RAG indexed with {rag.get('chunk_count', 0)} chunk(s).")
        return {
            "evidence_id": f"paper:{paper.paper_id}",
            "kind": "paper_metadata",
            "content": " | ".join(item for item in meta if item),
            "source_refs": refs,
            "status": "library",
            "confidence": "high",
        }

    def sediment_paper_note(self, paper: Any, note: str) -> dict[str, Any] | None:
        clean_note = str(note).strip()
        if not clean_note:
            return None
        return self.record_memory({
            "kind": "read_paper",
            "content": f"Note on paper '{paper.title}': {_excerpt(clean_note, 900)}",
            "tags": list(getattr(paper, "tags", []) or []),
            "source_refs": [f"paper:{paper.paper_id}"],
            "confidence": "medium",
        })

    @classmethod
    def _memory_status(cls, value: Any, kind: str, refs: list[str]) -> str:
        status = str(value or "").strip()
        if status in {"contradicted", "outdated", "superseded"}:
            return status
        if status == "verified" or kind in {
            "stage_conclusion", "verified_knowledge", "experiment_result", "research_hypothesis",
        }:
            return "tentative"
        return status if status in cls.MEMORY_STATUS else "open"

    def _related_memory_ids(self, content: str, tags: list[str]) -> list[str]:
        candidates = self._active(self._memory_path)
        target_tokens = _search_tokens(" ".join([content, *tags]))
        ranked: list[tuple[int, str]] = []
        for item in candidates[-100:]:
            memory_id = str(item.get("memory_id", "")).strip()
            if not memory_id:
                continue
            item_tokens = _search_tokens(
                " ".join([
                    str(item.get("content", "")),
                    *_str_list(item.get("tags")),
                ])
            )
            overlap = len(target_tokens & item_tokens)
            if overlap >= 2 or set(tags) & set(_str_list(item.get("tags"))):
                ranked.append((overlap, memory_id))
        ranked.sort(key=lambda pair: pair[0], reverse=True)
        return [memory_id for _score, memory_id in ranked[:4]]

    def _find_duplicate(
        self,
        path: Path,
        *,
        kind: str,
        content: str,
        task_id: str,
        proofs: list[dict[str, str]] | None,
        versions: dict[str, str],
    ) -> dict[str, Any] | None:
        normalised = _normalise_content(content)
        for item in reversed(self._active(path)):
            if (
                item.get("kind") == kind
                and item.get("task_id", "") == task_id
                and item.get("source_proofs") == proofs
                and all(item.get("paper_versions", {}).get(pid, rev) == rev for pid, rev in versions.items())
                and _normalise_content(item.get("content", "")) == normalised
            ):
                return item
        return None

    def _replace_entry(self, path: Path, updated: dict[str, Any]) -> None:
        key = "memory_id" if path == self._memory_path else "evidence_id"
        lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
        for i, line in enumerate(lines):
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict) and row.get(key) == updated[key]:
                lines[i] = json.dumps(updated, ensure_ascii=False) + "\n"
                atomic_write(path, "".join(lines))
                return
        raise ValueError("Memory entry disappeared during update")

    def _append_jsonl(self, path: Path, item: dict[str, Any]) -> None:
        with self._lock:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(item, ensure_ascii=False) + "\n")

    def _load_jsonl(self, path: Path) -> list[dict[str, Any]]:
        with self._lock:
            if not path.exists():
                return []
            items: list[dict[str, Any]] = []
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(item, dict):
                    if item.get("status") == "verified" and not item.get("source_proofs"):
                        item["status"] = "tentative"
                    items.append(item)
            return items


def _str_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [item.strip() for item in value if isinstance(item, str) and item.strip()]


def _confidence(value: Any) -> str:
    confidence = str(value).strip().lower()
    return confidence if confidence in {"low", "medium", "high"} else "medium"


def _importance(value: Any) -> str:
    importance = str(value).strip().lower()
    return importance if importance in {"low", "medium", "high"} else "medium"


def _normalise_content(value: Any) -> str:
    return " ".join(str(value).casefold().split())


def _search_tokens(value: Any) -> set[str]:
    text = str(value).casefold()
    tokens = set(re.findall(r"[a-z0-9][a-z0-9_.+-]{1,}|[\u4e00-\u9fff]+", text))
    for run in re.findall(r"[\u4e00-\u9fff]{2,}", text):
        tokens.update(run[index:index + 2] for index in range(len(run) - 1))
    return {token.strip(".-_") for token in tokens if len(token.strip(".-_")) >= 2} - {
        "the", "of", "in", "on", "and", "for", "to", "is", "it", "as", "with", "what", "how",
        "请问", "帮我", "一下", "这个", "那个", "可以", "怎么", "我们", "什么", "继续",
    }


def _rank_items(
    items: list[dict[str, Any]],
    query: str,
    *,
    limit: int,
) -> list[dict[str, Any]]:
    if not items:
        return []
    query_tokens = _search_tokens(query)
    if not query_tokens:
        return []
    importance_score = {"low": 0.0, "medium": 0.15, "high": 0.35}
    scored: list[tuple[float, str, dict[str, Any]]] = []
    for item in items:
        haystack = " ".join([
            str(item.get("content", "")),
            str(item.get("kind", "")),
            *_str_list(item.get("tags")),
            *_str_list(item.get("source_refs")),
        ])
        item_tokens = _search_tokens(haystack)
        overlap = len(query_tokens & item_tokens)
        if not overlap:
            continue
        score = overlap / max(1, len(query_tokens))
        score += importance_score.get(str(item.get("importance", "medium")), 0.15)
        if str(item.get("status", "")) in {"verified", "library"}:
            score += 0.1
        scored.append((score, str(item.get("created_at", "")), item))
    scored.sort(key=lambda row: (row[0], row[1]), reverse=True)
    return [item for _, _, item in scored[:max(1, limit)]]


def _excerpt(text: Any, max_chars: int) -> str:
    clean = " ".join(str(text).split())
    if len(clean) <= max_chars:
        return clean
    return clean[: max(0, max_chars - 1)].rstrip() + "..."


def _empty_report(content: str) -> bool:
    markers = [
        "本周期暂无可总结记录",
        "暂无可总结",
        "没有记录到研究任务",
        "无实质性科研活动记录",
    ]
    return any(marker in content for marker in markers)
