"""Report writing and citation rendering for Deep Research workflows."""

from __future__ import annotations

from typing import Any

REPORT_SECTIONS = [
    "研究问题与范围",
    "核心结论",
    "技术路线与代表工作",
    "方法对比",
    "证据冲突与争议",
    "尚未解决的问题",
    "研究假设与实验建议",
    "参考来源",
]


class CitationRenderer:
    """Render compact traceable citation markers from evidence records."""

    def marker(self, claim: dict[str, Any]) -> str:
        evidence_ids = _str_list(claim.get("evidence_ids"))
        evidence_part = ", ".join(evidence_ids) if evidence_ids else "none"
        return f"claim_id={claim.get('claim_id', '')}; evidence_id={evidence_part}"

    def source_label(self, evidence: dict[str, Any]) -> str:
        parts = [
            str(evidence.get("title", "")).strip() or str(evidence.get("source_id", "")).strip(),
            str(evidence.get("citation", "")).strip(),
            _location(evidence),
            str(evidence.get("url", "")).strip(),
        ]
        return " | ".join(part for part in parts if part)

    def reference_line(self, evidence: dict[str, Any]) -> str:
        evidence_id = str(evidence.get("evidence_id", "")).strip()
        source = self.source_label(evidence)
        source_id = str(evidence.get("source_id", "")).strip()
        return f"- {evidence_id}: {source} (source_id={source_id})"


class ReportWriter:
    """Deterministic Chinese Markdown writer over the verified claim pool."""

    def __init__(self, citation_renderer: CitationRenderer | None = None) -> None:
        self.citations = citation_renderer or CitationRenderer()

    def draft(self, run: dict[str, Any]) -> dict[str, Any]:
        pool = writer_claim_pool(run)
        report = self.write_markdown(run, pool)
        return {
            "run_id": run.get("run_id", ""),
            "summary": _summary(pool),
            "final_report": report,
            "used_claim_ids": [
                claim["claim_id"]
                for claim in [*pool["usable_claims"], *pool["tentative_hypotheses"]]
            ],
            "used_evidence_ids": [
                evidence["evidence_id"]
                for evidence in pool["evidence"]
                if evidence.get("evidence_id")
            ],
            "unresolved_questions": _unresolved_questions(run, pool),
            "next_actions": _next_actions(pool),
            "claim_pool": pool,
        }

    def write_markdown(self, run: dict[str, Any], pool: dict[str, Any]) -> str:
        lines: list[str] = ["# Deep Research Report", ""]
        lines.extend(self._scope_section(run))
        lines.extend(self._core_findings(pool))
        lines.extend(self._technical_routes(pool))
        lines.extend(self._method_comparison(pool))
        lines.extend(self._disputes(pool))
        lines.extend(self._open_questions(run, pool))
        lines.extend(self._hypotheses(pool))
        lines.extend(self._references(pool))
        return "\n".join(lines).rstrip() + "\n"

    def _scope_section(self, run: dict[str, Any]) -> list[str]:
        brief = run.get("research_brief", {}) if isinstance(run.get("research_brief"), dict) else {}
        scope = _str_list(brief.get("research_scope")) or _str_list(run.get("constraints"))
        lines = ["## 1. 研究问题与范围", ""]
        lines.append(f"- 研究问题：{run.get('objective', '')}")
        if scope:
            lines.append("- 研究范围：" + "；".join(scope))
        collection = str(run.get("collection", "")).strip()
        if collection:
            lines.append(f"- 论文库范围：{collection}")
        lines.append("")
        return lines

    def _core_findings(self, pool: dict[str, Any]) -> list[str]:
        lines = ["## 2. 核心结论", ""]
        claims = [
            claim for claim in pool["usable_claims"]
            if claim.get("claim_type") in {"reported_fact", "experiment_recommendation"}
        ]
        if not claims:
            lines.append("- 当前没有通过核验的事实性核心结论。")
        for claim in claims:
            lines.append(f"- {claim['statement']}（{self.citations.marker(claim)}）")
        lines.append("")
        return lines

    def _technical_routes(self, pool: dict[str, Any]) -> list[str]:
        lines = ["## 3. 技术路线与代表工作", ""]
        facts = [
            claim for claim in pool["usable_claims"]
            if claim.get("claim_type") == "reported_fact"
        ]
        if not facts:
            lines.append("- 当前验证池中没有足够的一手证据来总结代表工作。")
        for claim in facts:
            lines.append(f"- {claim['statement']}（{self.citations.marker(claim)}）")
        lines.append("")
        return lines

    def _method_comparison(self, pool: dict[str, Any]) -> list[str]:
        lines = ["## 4. 方法对比", ""]
        comparisons = [
            claim for claim in pool["usable_claims"]
            if claim.get("claim_type") == "comparative_synthesis"
        ]
        if not comparisons:
            lines.append("- 当前没有通过核验的跨方法比较结论；不做跨论文强比较。")
        for claim in comparisons:
            lines.append(f"- {claim['statement']}（{self.citations.marker(claim)}）")
        lines.append("")
        return lines

    def _disputes(self, pool: dict[str, Any]) -> list[str]:
        lines = ["## 5. 证据冲突与争议", ""]
        disputes = pool["unresolved_disputes"]
        if not disputes:
            lines.append("- 当前没有记录为 contradicted、insufficient_evidence 或 invalid_comparison 的争议项。")
        for dispute in disputes:
            issue_text = "；".join(_str_list(dispute.get("issues"))) or "未记录具体 issue"
            lines.append(
                f"- {dispute['claim_id']}：status={dispute['status']}；claim_type={dispute['claim_type']}；issues={issue_text}"
            )
        lines.append("")
        return lines

    def _open_questions(self, run: dict[str, Any], pool: dict[str, Any]) -> list[str]:
        lines = ["## 6. 尚未解决的问题", ""]
        questions = _unresolved_questions(run, pool)
        if not questions:
            lines.append("- 当前没有额外未解决问题。")
        for question in questions:
            lines.append(f"- {question}")
        lines.append("")
        return lines

    def _hypotheses(self, pool: dict[str, Any]) -> list[str]:
        lines = ["## 7. 研究假设与实验建议", ""]
        hypotheses = pool["tentative_hypotheses"]
        recommendations = [
            claim for claim in pool["usable_claims"]
            if claim.get("claim_type") == "experiment_recommendation"
        ]
        if not hypotheses and not recommendations:
            lines.append("- 当前没有通过核验的研究假设或实验建议。")
        for claim in hypotheses:
            lines.append(f"- {claim['statement']}（{self.citations.marker(claim)}）")
        for claim in recommendations:
            lines.append(f"- {claim['statement']}（{self.citations.marker(claim)}）")
        lines.append("")
        return lines

    def _references(self, pool: dict[str, Any]) -> list[str]:
        lines = ["## 8. 参考来源", ""]
        if not pool["evidence"]:
            lines.append("- 当前报告没有可引用证据。")
        for evidence in pool["evidence"]:
            lines.append(self.citations.reference_line(evidence))
        lines.append("")
        return lines


def writer_claim_pool(run: dict[str, Any]) -> dict[str, Any]:
    from ggbot.research.workflows.grounding import evidence_is_grounded, has_current_verification

    evidence_by_id = {
        str(item.get("evidence_id", "")): item
        for item in run.get("evidence", [])
        if str(item.get("evidence_id", "")).strip()
    }
    latest_verification: dict[str, dict[str, Any]] = {}
    for verification in run.get("verifications", []):
        latest_verification[str(verification.get("claim_id", ""))] = verification

    usable_claims: list[dict[str, Any]] = []
    tentative_hypotheses: list[dict[str, Any]] = []
    disputes: list[dict[str, Any]] = []
    used_evidence_ids: set[str] = set()
    for claim in run.get("claims", []):
        claim_id = str(claim.get("claim_id", ""))
        claim_type = str(claim.get("claim_type", "reported_fact"))
        status = str(claim.get("status", "open"))
        verification = latest_verification.get(claim_id, {})
        accepted_ids = _str_list(verification.get("accepted_evidence_ids"))
        verified = has_current_verification(claim, verification, evidence_by_id)
        if (verified and claim_type != "research_hypothesis"
                and status in {"supported", "partially_supported"}):
            used_evidence_ids.update(accepted_ids)
            usable_claims.append({
                "claim_id": claim_id,
                "statement": str(verification.get("revised_claim") or claim.get("statement", "")).strip(),
                "claim_type": claim_type,
                "status": status,
                "evidence_ids": accepted_ids,
                "verification_method": verification.get("verification_method"),
            })
        elif claim_type == "research_hypothesis" and status not in {"contradicted", "dropped"}:
            accepted_ids = [eid for eid in claim.get("evidence_ids", [])
                            if evidence_is_grounded(evidence_by_id.get(eid, {}))]
            used_evidence_ids.update(accepted_ids)
            statement = str(claim.get("revised_claim") or claim.get("statement", "")).strip()
            if "尚待实验验证" not in statement and "待验证" not in statement:
                statement = "尚待实验验证：" + statement
            tentative_hypotheses.append({
                "claim_id": claim_id,
                "statement": statement,
                "claim_type": claim_type,
                "status": status,
                "evidence_ids": accepted_ids,
            })
        else:
            disputes.append({
                "claim_id": claim_id,
                "status": status if status not in {"supported", "partially_supported", "open"} else "insufficient_evidence",
                "claim_type": claim_type,
                "issues": _str_list(verification.get("issues")) or ["missing_current_verification: valid source-bound verification is required"],
                "repair_queries": _str_list(verification.get("repair_queries")),
            })

    return {
        "run_id": run.get("run_id", ""),
        "usable_claims": usable_claims,
        "tentative_hypotheses": tentative_hypotheses,
        "unresolved_disputes": disputes,
        "evidence": [
            evidence_by_id[evidence_id]
            for evidence_id in sorted(used_evidence_ids)
            if evidence_id in evidence_by_id
        ],
    }


def _summary(pool: dict[str, Any]) -> str:
    return (
        f"{len(pool['usable_claims'])} verified claim(s), "
        f"{len(pool['tentative_hypotheses'])} tentative hypothesis item(s), "
        f"{len(pool['unresolved_disputes'])} unresolved dispute item(s)."
    )


def _next_actions(pool: dict[str, Any]) -> list[str]:
    actions: list[str] = []
    for dispute in pool["unresolved_disputes"]:
        issue = _first_issue_label(dispute)
        if issue:
            actions.append(f"补检 {dispute['claim_id']}: {issue}")
    return actions


def _unresolved_questions(run: dict[str, Any], pool: dict[str, Any]) -> list[str]:
    questions = [
        _safe_open_question(question)
        for question in _str_list(run.get("unresolved_questions"))
    ]
    for dispute in pool["unresolved_disputes"]:
        issue_text = "；".join(_str_list(dispute.get("issues"))) or dispute.get("status", "")
        questions.append(f"{dispute['claim_id']}: {issue_text}")
    return _unique(questions)


def _first_issue_label(dispute: dict[str, Any]) -> str:
    issues = _str_list(dispute.get("issues"))
    if issues:
        return issues[0].split(":", 1)[0].strip() or str(dispute.get("status", "")).strip()
    return str(dispute.get("status", "")).strip()


def _safe_open_question(question: str) -> str:
    clean = str(question).strip()
    if not clean:
        return ""
    marker = "补检 claim "
    if marker not in clean:
        return clean
    prefix, _, rest = clean.partition(marker)
    claim_id = rest.split(":", 1)[0].strip()
    if claim_id:
        return f"{prefix}{marker}{claim_id}: 仍缺少可追踪证据或独立补检结果。"
    return prefix.rstrip(": ") + ": 仍缺少可追踪证据或独立补检结果。"


def _location(evidence: dict[str, Any]) -> str:
    parts = []
    for key, label in (("page", "page"), ("section", "section"), ("table", "table"), ("figure", "figure")):
        value = str(evidence.get(key, "")).strip()
        if value:
            parts.append(f"{label}={value}")
    return ", ".join(parts)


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
