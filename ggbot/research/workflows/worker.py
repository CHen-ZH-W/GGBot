"""Research workers for Deep Research DAG tasks."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from ggbot.research.workflows.scheduler import SchedulerContext, TaskResult


class PaperEvidenceCandidate(BaseModel):
    """A paper-library retrieval hit with source-location metadata intact."""

    model_config = ConfigDict(extra="allow")

    source_id: str = ""
    chunk_id: str = ""
    source_type: str = "paper"
    title: str = ""
    url: str = ""
    page: int | None = None
    section: str = ""
    table: str = ""
    figure: str = ""
    citation: str = ""
    text_span: str
    retrieval_score: float | None = None
    bm25_score: float | None = None
    dense_score: float | None = None
    rrf_score: float | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    def to_evidence_item(self, *, task_id: str) -> "EvidenceItem":
        return EvidenceItem(
            task_id=task_id,
            source_id=self.source_id,
            chunk_id=self.chunk_id,
            source_type=self.source_type,
            title=self.title,
            url=self.url,
            page=self.page,
            section=self.section,
            table=self.table,
            figure=self.figure,
            citation=self.citation,
            evidence_span=self.text_span,
            relation="support",
            retrieval_score=self.retrieval_score,
            bm25_score=self.bm25_score,
            dense_score=self.dense_score,
            rrf_score=self.rrf_score,
            metadata=self.metadata,
        )


class EvidenceItem(BaseModel):
    """A task-scoped evidence item ready for the Claim-Evidence store."""

    model_config = ConfigDict(extra="allow")

    task_id: str = ""
    claim_id: str = ""
    source_id: str = ""
    chunk_id: str = ""
    source_type: str = "paper"
    title: str = ""
    url: str = ""
    page: int | None = None
    section: str = ""
    table: str = ""
    figure: str = ""
    citation: str = ""
    evidence_span: str
    relation: str = "support"
    retrieval_score: float | None = None
    bm25_score: float | None = None
    dense_score: float | None = None
    rrf_score: float | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json", exclude_none=True)


class ClaimCandidate(BaseModel):
    """A possible claim that still requires explicit verification."""

    model_config = ConfigDict(extra="allow")

    task_id: str = ""
    statement: str
    claim_type: str = "reported_fact"
    evidence_ids: list[str] = Field(default_factory=list)
    confidence: str = "low"
    status: str = "open"
    issues: list[str] = Field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json", exclude_none=True)


class EvidencePackage(BaseModel):
    """The only artifact a Research Worker is allowed to produce."""

    model_config = ConfigDict(extra="allow")

    task_id: str
    query: str
    source_priority: list[str] = Field(default_factory=list)
    evidence: list[EvidenceItem] = Field(default_factory=list)
    claims: list[ClaimCandidate] = Field(default_factory=list)
    unresolved_questions: list[str] = Field(default_factory=list)
    notes: str = ""
    tool_calls: int = 1
    search_calls: int = 0
    full_reads: int = 0

    def to_task_result(self, *, status: str, summary: str) -> TaskResult:
        return TaskResult(
            task_id=self.task_id,
            status=status,
            summary=summary,
            notes=self.notes,
            evidence=[item.as_dict() for item in self.evidence],
            claims=[item.as_dict() for item in self.claims],
            unresolved_questions=list(self.unresolved_questions),
            tool_calls=self.tool_calls,
            search_calls=self.search_calls,
            full_reads=self.full_reads,
        )


class PaperRAGResearchWorker:
    """Run a DAG task against the local paper-library RAG first."""

    def __init__(self, rag_client: Any, *, retrieval_mode: str | None = None) -> None:
        self.rag_client = rag_client
        self.retrieval_mode = retrieval_mode

    async def run_task(
        self,
        task: dict[str, Any],
        run: dict[str, Any],
        context: SchedulerContext,
    ) -> TaskResult:
        task_id = str(task.get("task_id", "")).strip()
        question = str(task.get("question", "")).strip()
        source_priority = _str_list(task.get("source_priority")) or [
            "paper_library_rag",
            "academic_search",
            "web_search",
        ]
        if self.rag_client is None:
            return EvidencePackage(
                task_id=task_id,
                query=question,
                source_priority=source_priority,
                unresolved_questions=[question],
                notes="No local paper RAG client is registered for this workflow run.",
                tool_calls=0, search_calls=0,
            ).to_task_result(
                status="blocked",
                summary="Local paper RAG is unavailable; no evidence package was produced.",
            )

        top_k = _bounded_int(
            context.budget.get("max_search_calls_per_task", 5),
            default=5,
            minimum=1,
            maximum=10,
        )
        collection = str(run.get("collection", "")).strip() or None
        context.charge_tools(1)
        results = await self.rag_client.search(
            question,
            top_k=top_k,
            collection=collection,
            mode=self.retrieval_mode,
        )
        candidates = [
            _candidate_from_search_result(result)
            for result in results
            if str(getattr(result, "text", "")).strip()
        ]
        evidence = [
            candidate.to_evidence_item(task_id=task_id)
            for candidate in candidates
        ]
        if not evidence:
            return EvidencePackage(
                task_id=task_id,
                query=question,
                source_priority=source_priority,
                unresolved_questions=[question],
                notes=(
                    "Local paper-library RAG returned no traceable evidence. "
                    "Academic or web fallback is still required before writing factual claims."
                ),
                search_calls=1,
            ).to_task_result(
                status="blocked",
                summary="No local paper-library evidence was found for this task.",
            )

        package = EvidencePackage(
            task_id=task_id,
            query=question,
            source_priority=source_priority,
            evidence=evidence,
            claims=[],
            notes="Worker produced evidence candidates only; claim extraction is left to verification.",
            search_calls=1,
        )
        return package.to_task_result(
            status="completed",
            summary=f"Collected {len(evidence)} local paper-library evidence candidate(s).",
        )


def _candidate_from_search_result(result: Any) -> PaperEvidenceCandidate:
    metadata = dict(getattr(result, "metadata", {}) or {})
    section = str(metadata.get("section", "")).strip() or _section_path(metadata.get("section_path"))
    image = _first_image(metadata.get("images"))
    return PaperEvidenceCandidate(
        source_id=str(metadata.get("source_ref") or getattr(result, "document_id", "")).strip(),
        chunk_id=str(getattr(result, "chunk_id", "")).strip(),
        source_type=str(metadata.get("source_type", "paper")).strip() or "paper",
        title=str(metadata.get("title", "")).strip(),
        url=str(metadata.get("source_url") or metadata.get("url") or "").strip(),
        page=_optional_int(getattr(result, "page", None) or metadata.get("page")),
        section=section,
        table=str(metadata.get("table", "")).strip(),
        figure=str(metadata.get("figure") or image.get("id", "")).strip(),
        citation=str(metadata.get("citation", "")).strip(),
        text_span=_excerpt(getattr(result, "text", ""), 1600),
        retrieval_score=_optional_float(getattr(result, "score", None)),
        bm25_score=_optional_float(getattr(result, "bm25_score", None)),
        dense_score=_optional_float(getattr(result, "dense_score", None)),
        rrf_score=_optional_float(getattr(result, "rrf_score", None)),
        metadata=metadata,
    )


def _str_list(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    if isinstance(value, str):
        return [item.strip() for item in value.split(",") if item.strip()]
    return []


def _bounded_int(value: Any, *, default: int, minimum: int, maximum: int) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        parsed = default
    return max(minimum, min(maximum, parsed))


def _optional_int(value: Any) -> int | None:
    if value in (None, ""):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _optional_float(value: Any) -> float | None:
    if value in (None, ""):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _section_path(value: Any) -> str:
    if isinstance(value, list):
        return " > ".join(str(item).strip() for item in value if str(item).strip())
    return str(value or "").strip()


def _first_image(value: Any) -> dict[str, Any]:
    if isinstance(value, list):
        for item in value:
            if isinstance(item, dict):
                return item
    return {}


def _excerpt(text: Any, max_chars: int) -> str:
    clean = " ".join(str(text).split())
    if len(clean) <= max_chars:
        return clean
    return clean[: max(0, max_chars - 1)].rstrip() + "..."
