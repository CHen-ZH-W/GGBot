"""Verified memory writeback for Deep Research workflows."""

from __future__ import annotations

from typing import Any

from ggbot.research.workflows.reporting import writer_claim_pool


class VerifiedMemoryWriter:
    """Write verified Deep Research outputs into the layered research memory store."""

    def __init__(self, memory_store: Any) -> None:
        self.memory_store = memory_store

    def write_from_run(
        self,
        run: dict[str, Any],
        *,
        include_hypotheses: bool = True,
        include_open_questions: bool = True,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        entries = self.plan_from_run(
            run,
            include_hypotheses=include_hypotheses,
            include_open_questions=include_open_questions,
        )
        if dry_run:
            return {
                "run_id": run.get("run_id", ""),
                "dry_run": True,
                "planned_memory": entries["memory"],
                "planned_evidence": entries["evidence"],
                "written_memory": [],
                "written_evidence": [],
                "skipped": entries["skipped"],
            }

        written_memory = []
        written_evidence = []
        skipped = list(entries["skipped"])
        for item in entries["memory"]:
            if self._memory_exists(item):
                skipped.append({"reason": "duplicate_memory", "source_refs": item.get("source_refs", [])})
                continue
            written_memory.append(self.memory_store.record_memory(item))
        for item in entries["evidence"]:
            if self._evidence_exists(item):
                skipped.append({"reason": "duplicate_evidence", "source_refs": item.get("source_refs", [])})
                continue
            written_evidence.append(self.memory_store.record_evidence(item))
        return {
            "run_id": run.get("run_id", ""),
            "dry_run": False,
            "planned_memory": entries["memory"],
            "planned_evidence": entries["evidence"],
            "written_memory": written_memory,
            "written_evidence": written_evidence,
            "skipped": skipped,
        }

    def plan_from_run(
        self,
        run: dict[str, Any],
        *,
        include_hypotheses: bool = True,
        include_open_questions: bool = True,
    ) -> dict[str, Any]:
        pool = writer_claim_pool(run)
        evidence_by_id = {
            str(evidence.get("evidence_id", "")): evidence
            for evidence in pool.get("evidence", [])
            if str(evidence.get("evidence_id", "")).strip()
        }
        memory_entries: list[dict[str, Any]] = []
        evidence_entries: list[dict[str, Any]] = []
        skipped: list[dict[str, Any]] = []

        for claim in pool.get("usable_claims", []):
            claim_type = str(claim.get("claim_type", ""))
            status = str(claim.get("status", ""))
            if status == "supported" and claim_type in {"reported_fact", "comparative_synthesis"}:
                refs = _claim_refs(run, claim, evidence_by_id)
                memory_entries.append({
                    "kind": "verified_knowledge",
                    "content": str(claim.get("statement", "")).strip(),
                    "tags": ["deepresearch", claim_type],
                    "source_refs": refs,
                    "status": "verified",
                    "confidence": "high",
                })
                evidence_entries.append({
                    "kind": "claim",
                    "content": str(claim.get("statement", "")).strip(),
                    "source_refs": refs,
                    "task_id": str(run.get("run_id", "")),
                    "status": "verified",
                    "confidence": "high",
                })
            elif claim_type == "experiment_recommendation":
                memory_entries.append({
                    "kind": "experiment_plan",
                    "content": str(claim.get("statement", "")).strip(),
                    "tags": ["deepresearch", "experiment_recommendation"],
                    "source_refs": _claim_refs(run, claim, evidence_by_id),
                    "status": "tentative",
                    "confidence": "medium",
                })
            else:
                skipped.append({
                    "reason": "not_verified_knowledge",
                    "claim_id": claim.get("claim_id", ""),
                    "claim_type": claim_type,
                    "status": status,
                })

        if include_hypotheses:
            for claim in pool.get("tentative_hypotheses", []):
                memory_entries.append({
                    "kind": "research_hypothesis",
                    "content": str(claim.get("statement", "")).strip(),
                    "tags": ["deepresearch", "hypothesis"],
                    "source_refs": _claim_refs(run, claim, evidence_by_id),
                    "status": "tentative",
                    "confidence": "medium",
                })

        if include_open_questions:
            for question in _open_questions(run, pool):
                memory_entries.append({
                    "kind": "open_question",
                    "content": question,
                    "tags": ["deepresearch", "open_question"],
                    "source_refs": [f"run:{run.get('run_id', '')}"],
                    "status": "open",
                    "confidence": "medium",
                })
            for dispute in pool.get("unresolved_disputes", []):
                evidence_entries.append({
                    "kind": "conflict",
                    "content": _dispute_summary(dispute),
                    "source_refs": [
                        f"run:{run.get('run_id', '')}",
                        f"claim:{dispute.get('claim_id', '')}",
                    ],
                    "task_id": str(run.get("run_id", "")),
                    "status": str(dispute.get("status", "open")),
                    "confidence": "medium",
                })

        return {
            "memory": _dedupe_entries(memory_entries),
            "evidence": _dedupe_entries(evidence_entries),
            "skipped": skipped,
        }

    def _memory_exists(self, item: dict[str, Any]) -> bool:
        refs = set(_str_list(item.get("source_refs")))
        for memory in self.memory_store.list_memory(limit=200):
            if str(memory.get("kind", "")) != str(item.get("kind", "")):
                continue
            if str(memory.get("content", "")) == str(item.get("content", "")):
                return True
            if refs and refs == set(_str_list(memory.get("source_refs"))):
                return True
        return False

    def _evidence_exists(self, item: dict[str, Any]) -> bool:
        refs = set(_str_list(item.get("source_refs")))
        for evidence in self.memory_store.list_evidence(limit=200):
            if str(evidence.get("kind", "")) != str(item.get("kind", "")):
                continue
            if str(evidence.get("content", "")) == str(item.get("content", "")):
                return True
            if refs and refs == set(_str_list(evidence.get("source_refs"))):
                return True
        return False


def _claim_refs(
    run: dict[str, Any],
    claim: dict[str, Any],
    evidence_by_id: dict[str, dict[str, Any]],
) -> list[str]:
    refs = [f"run:{run.get('run_id', '')}", f"claim:{claim.get('claim_id', '')}"]
    for evidence_id in _str_list(claim.get("evidence_ids")):
        refs.append(f"evidence:{evidence_id}")
        evidence = evidence_by_id.get(evidence_id)
        if evidence is not None:
            source_id = str(evidence.get("source_id", "")).strip()
            if source_id:
                refs.append(f"source:{source_id}")
            url = str(evidence.get("url", "")).strip()
            if url:
                refs.append(url)
    return _unique(refs)


def _open_questions(run: dict[str, Any], pool: dict[str, Any]) -> list[str]:
    questions = _str_list(run.get("unresolved_questions"))
    for dispute in pool.get("unresolved_disputes", []):
        issues = "；".join(_str_list(dispute.get("issues")))
        questions.append(f"{dispute.get('claim_id', '')}: {issues or dispute.get('status', '')}")
    return _unique(questions)


def _dispute_summary(dispute: dict[str, Any]) -> str:
    issues = "；".join(_str_list(dispute.get("issues"))) or "unresolved dispute"
    return (
        f"Deep Research claim {dispute.get('claim_id', '')} remains "
        f"{dispute.get('status', '')}: {issues}"
    )


def _dedupe_entries(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[tuple[str, str, tuple[str, ...]]] = set()
    output: list[dict[str, Any]] = []
    for entry in entries:
        key = (
            str(entry.get("kind", "")),
            str(entry.get("content", "")),
            tuple(_str_list(entry.get("source_refs"))),
        )
        if key not in seen:
            seen.add(key)
            output.append(entry)
    return output


def _str_list(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    if isinstance(value, str):
        return [item.strip() for item in value.split(",") if item.strip()]
    return []


def _unique(values: list[str]) -> list[str]:
    seen: set[str] = set()
    output: list[str] = []
    for value in values:
        clean = str(value).strip()
        if clean and clean not in seen:
            seen.add(clean)
            output.append(clean)
    return output
