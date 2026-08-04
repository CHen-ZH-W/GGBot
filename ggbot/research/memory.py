"""Layered research memory stores.

This module keeps research-specific long-term memory and shared evidence
separate from session transcripts, research profile metadata, and paper RAG.
"""

from __future__ import annotations

import json
import re
import threading
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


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
        self._memory_path = self._memory_dir / "memory.jsonl"
        self._evidence_path = self._evidence_dir / "evidence.jsonl"
        self._lock = threading.RLock()

    def record_memory(self, data: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            return self._record_memory_unlocked(data)

    def _record_memory_unlocked(self, data: dict[str, Any]) -> dict[str, Any]:
        kind = str(data.get("kind", "")).strip() or "stage_conclusion"
        if kind not in self.MEMORY_KINDS:
            raise ValueError(f"kind must be one of: {', '.join(sorted(self.MEMORY_KINDS))}")
        content = str(data.get("content", "")).strip()
        if not content:
            raise ValueError("content is required")
        existing = self._find_duplicate(
            self._memory_path,
            kind=kind,
            content=content,
        )
        if existing is not None:
            return existing
        tags = _str_list(data.get("tags"))
        source_refs = _str_list(data.get("source_refs"))
        entry = {
            "memory_id": _id("memory"),
            "kind": kind,
            "content": content,
            "tags": tags,
            "source_refs": source_refs,
            "status": self._memory_status(data.get("status"), kind),
            "confidence": _confidence(data.get("confidence", "medium")),
            "importance": _importance(data.get("importance", "medium")),
            "origin": str(data.get("origin", "")).strip(),
            "session_key": str(data.get("session_key", "")).strip(),
            "related_memory_ids": self._related_memory_ids(content, tags),
            "created_at": _now(),
        }
        self._append_jsonl(self._memory_path, entry)
        return entry

    def list_memory(
        self,
        *,
        kind: str | None = None,
        tag: str | None = None,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        items = self._load_jsonl(self._memory_path)
        if kind:
            items = [item for item in items if item.get("kind") == kind]
        if tag:
            items = [item for item in items if tag in item.get("tags", [])]
        return sorted(items, key=lambda item: item.get("created_at", ""), reverse=True)[: max(1, limit)]

    def search_memory(
        self,
        query: str,
        *,
        kinds: set[str] | None = None,
        limit: int = 8,
    ) -> list[dict[str, Any]]:
        """Retrieve relevant long-term memories without changing JSONL format."""
        items = self._load_jsonl(self._memory_path)
        if kinds:
            items = [item for item in items if item.get("kind") in kinds]
        return _rank_items(items, query, limit=limit)

    def record_evidence(self, data: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            return self._record_evidence_unlocked(data)

    def _record_evidence_unlocked(self, data: dict[str, Any]) -> dict[str, Any]:
        kind = str(data.get("kind", "")).strip() or "agent_observation"
        if kind not in self.EVIDENCE_KINDS:
            raise ValueError(f"kind must be one of: {', '.join(sorted(self.EVIDENCE_KINDS))}")
        content = str(data.get("content", "")).strip()
        if not content:
            raise ValueError("content is required")
        existing = self._find_duplicate(
            self._evidence_path,
            kind=kind,
            content=content,
        )
        if existing is not None:
            return existing
        tags = _str_list(data.get("tags"))
        entry = {
            "evidence_id": _id("evidence"),
            "kind": kind,
            "content": content,
            "source_refs": _str_list(data.get("source_refs")),
            "agent_id": str(data.get("agent_id", "")).strip(),
            "task_id": str(data.get("task_id", "")).strip(),
            "status": str(data.get("status", "open")).strip() or "open",
            "confidence": _confidence(data.get("confidence", "medium")),
            "importance": _importance(data.get("importance", "medium")),
            "tags": tags,
            "origin": str(data.get("origin", "")).strip(),
            "session_key": str(data.get("session_key", "")).strip(),
            "related_memory_ids": self._related_memory_ids(content, tags),
            "created_at": _now(),
        }
        self._append_jsonl(self._evidence_path, entry)
        return entry

    def list_evidence(
        self,
        *,
        kind: str | None = None,
        task_id: str | None = None,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        items = self._load_jsonl(self._evidence_path)
        if kind:
            items = [item for item in items if item.get("kind") == kind]
        if task_id:
            items = [item for item in items if item.get("task_id") == task_id]
        return sorted(items, key=lambda item: item.get("created_at", ""), reverse=True)[: max(1, limit)]

    def search_evidence(
        self,
        query: str,
        *,
        kinds: set[str] | None = None,
        limit: int = 8,
    ) -> list[dict[str, Any]]:
        """Retrieve shared evidence relevant to a conversation or team task."""
        items = self._load_jsonl(self._evidence_path)
        if kinds:
            items = [item for item in items if item.get("kind") in kinds]
        return _rank_items(items, query, limit=limit)

    def to_prompt_block(self, *, query: str = "", limit: int = 8) -> str:
        memory = self.search_memory(query, limit=limit) if query else self.list_memory(limit=limit)
        evidence = self.search_evidence(query, limit=limit) if query else self.list_evidence(limit=limit)
        lines = [
            '<research_memory_layers metadata_only="true">',
            "长期研究画像：profile 是可更新的当前研究身份；Memory 保存跨会话可复用的研究方向、论文讨论、实验计划和阶段性结论。",
            "会话上下文：当前 session 的消息和 session_summary 负责短期连续性；会话结束后只提取明确、稳定、可复用的候选进入长期层。",
            "论文库/RAG：论文原文、chunk、引用和可检索知识，必须通过 paper/RAG 工具引用。",
            "共享证据池：多 Agent 或长任务中的中间产物、引用片段、冲突信息和待验证 claim。",
            "已读论文语义：read_paper 表示会话中对具体论文有实质讨论或形成理解，不由 reading_status 字段推断。",
            "写入原则：只有用户明确确认、工具结果支持、或任务产物需要跨任务复用时，才写长期记忆或证据池；不要把运行时元数据、默认模板或未验证猜测写入长期记忆。",
        ]
        if memory:
            lines.append("<relevant_research_memory>")
            for item in memory:
                tags = ",".join(item.get("tags", []))
                status = item.get("status", "")
                lines.append(f"- [{item.get('kind')}/{status}] {item.get('content')} (tags={tags})")
            lines.append("</relevant_research_memory>")
        if evidence:
            lines.append("<relevant_shared_evidence>")
            for item in evidence:
                refs = ",".join(item.get("source_refs", []))
                lines.append(f"- [{item.get('kind')}/{item.get('status')}] {item.get('content')} (refs={refs})")
            lines.append("</relevant_shared_evidence>")
        lines.append("</research_memory_layers>")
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

    def sediment_paper_ingest(self, paper: Any, rag: dict[str, Any] | None = None) -> dict[str, Any]:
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
        return self.record_evidence({
            "kind": "paper_metadata",
            "content": " | ".join(item for item in meta if item),
            "source_refs": refs,
            "status": "library",
            "confidence": "high",
        })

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

    def sediment_paper_status(self, paper: Any, status: str) -> dict[str, Any] | None:
        """Legacy-compatible helper; reading status is not an automatic trigger.

        The API intentionally no longer calls this method. It remains available
        for older integrations and a possible future explicit opt-in policy.
        """
        clean_status = str(status)
        if clean_status not in {"read", "important"}:
            return None
        note = _excerpt(getattr(paper, "notes_summary", ""), 700)
        suffix = f" Notes: {note}" if note else ""
        return self.record_memory({
            "kind": "read_paper",
            "content": f"Paper marked {clean_status}: '{paper.title}'.{suffix}",
            "tags": list(getattr(paper, "tags", []) or []),
            "source_refs": [f"paper:{paper.paper_id}"],
            "confidence": "medium",
        })

    @classmethod
    def _memory_status(cls, value: Any, kind: str) -> str:
        status = str(value or "").strip()
        if status in cls.MEMORY_STATUS:
            return status
        if kind in {"verified_knowledge", "stage_conclusion", "read_paper"}:
            return "verified"
        if kind == "research_hypothesis":
            return "tentative"
        return "open"

    def _related_memory_ids(self, content: str, tags: list[str]) -> list[str]:
        candidates = self._load_jsonl(self._memory_path)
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
    ) -> dict[str, Any] | None:
        normalised = _normalise_content(content)
        for item in reversed(self._load_jsonl(path)):
            if (
                item.get("kind") == kind
                and _normalise_content(item.get("content", "")) == normalised
            ):
                return item
        return None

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
                    items.append(item)
            return items


def _str_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item).strip() for item in value if str(item).strip()]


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
    return tokens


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
        return sorted(
            items,
            key=lambda item: item.get("created_at", ""),
            reverse=True,
        )[: max(1, limit)]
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
        score = overlap / max(1, len(query_tokens))
        score += importance_score.get(str(item.get("importance", "medium")), 0.15)
        if str(item.get("status", "")) in {"verified", "library"}:
            score += 0.1
        scored.append((score, str(item.get("created_at", "")), item))
    scored.sort(key=lambda row: (row[0], row[1]), reverse=True)
    relevant = [item for score, _created_at, item in scored if score > 0.15]
    if not relevant:
        relevant = [item for _score, _created_at, item in scored]
    return relevant[: max(1, limit)]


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
