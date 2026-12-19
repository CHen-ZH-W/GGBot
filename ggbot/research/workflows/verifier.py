"""Claim-Evidence verification for Deep Research workflows."""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from ggbot.research.workflows.grounding import evidence_is_grounded, normalize_text


class VerificationIssue(BaseModel):
    """A deterministic verification issue for one claim."""

    model_config = ConfigDict(extra="allow")

    issue_type: str
    description: str
    severity: str = "medium"
    evidence_ids: list[str] = Field(default_factory=list)
    repair_query: str = ""

    def as_text(self) -> str:
        return f"{self.issue_type}: {self.description}"


class RedTeamIssue(BaseModel):
    """A concrete adversarial check target for high-risk claims."""

    model_config = ConfigDict(extra="allow")

    claim_id: str
    attack_type: str
    description: str
    severity: str = "medium"
    target_evidence_ids: list[str] = Field(default_factory=list)
    suggested_queries: list[str] = Field(default_factory=list)


class BlueRepairDecision(BaseModel):
    """A constrained repair action after Red critique."""

    model_config = ConfigDict(extra="allow")

    claim_id: str
    action: str
    revised_claim: str | None = None
    follow_up_queries: list[str] = Field(default_factory=list)
    reason: str = ""


class VerificationResult(BaseModel):
    """Stored result of deterministic and Red-Blue claim verification."""

    model_config = ConfigDict(extra="allow")

    claim_id: str
    status: str
    accepted_evidence_ids: list[str] = Field(default_factory=list)
    issues: list[str] = Field(default_factory=list)
    revised_claim: str = ""
    repair_queries: list[str] = Field(default_factory=list)
    risk_score: int = 0
    red_team_issues: list[RedTeamIssue] = Field(default_factory=list)
    blue_repair_decisions: list[BlueRepairDecision] = Field(default_factory=list)
    verification_method: str = "rules"

    def as_record(self) -> dict[str, Any]:
        data = self.model_dump(mode="json", exclude_none=True)
        data["red_team_issues"] = [
            issue.model_dump(mode="json", exclude_none=True)
            for issue in self.red_team_issues
        ]
        data["blue_repair_decisions"] = [
            decision.model_dump(mode="json", exclude_none=True)
            for decision in self.blue_repair_decisions
        ]
        return data


class ClaimEvidenceVerifier:
    """Deterministic verifier for claim-source traceability and comparison safety."""

    HIGH_RISK_THRESHOLD = 3

    def verify_run(
        self,
        run: dict[str, Any],
        *,
        claim_ids: list[str] | None = None,
        include_red_blue: bool = True,
    ) -> list[VerificationResult]:
        selected = set(claim_ids or [])
        claims = [
            claim for claim in run.get("claims", [])
            if not selected or str(claim.get("claim_id", "")) in selected
        ]
        evidence_by_id = {
            str(item.get("evidence_id", "")): item
            for item in run.get("evidence", [])
            if str(item.get("evidence_id", "")).strip()
        }
        return [
            self.verify_claim(claim, evidence_by_id, include_red_blue=include_red_blue)
            for claim in claims
        ]

    def verify_claim(
        self,
        claim: dict[str, Any],
        evidence_by_id: dict[str, dict[str, Any]],
        *,
        include_red_blue: bool = True,
    ) -> VerificationResult:
        claim_id = str(claim.get("claim_id", "")).strip()
        linked_evidence = _linked_evidence(claim, evidence_by_id)
        issues = self._rule_check(claim, linked_evidence)
        risk_score = self._risk_score(claim, linked_evidence, issues)
        status = self._status_for(claim, linked_evidence, issues)
        method = "rules"
        if status == "supported":
            statement = normalize_text(claim.get("statement"))
            if statement and any(
                statement == normalize_text(item.get("evidence_span"))
                and item.get("source_validation", {}).get("complete_sentence") is True
                for item in linked_evidence if evidence_is_grounded(item)
            ):
                method = "extractive"
            else:
                status = "partially_supported"
                issues.append(VerificationIssue(
                    issue_type="needs_semantic_review",
                    description="Source spans are grounded, but support for this interpretation needs independent review.",
                    severity="medium",
                    repair_query=_repair_query(str(claim.get("statement", ""))),
                ))
        accepted = [
            str(item.get("evidence_id", ""))
            for item in linked_evidence
            if _evidence_traceable(item) and str(item.get("relation", "support")) != "contradict"
        ]
        revised_claim = self._revised_claim(claim, issues, status)
        repair_queries = _unique([
            issue.repair_query for issue in issues if issue.repair_query
        ])
        red_issues: list[RedTeamIssue] = []
        blue_decisions: list[BlueRepairDecision] = []
        if include_red_blue and risk_score >= self.HIGH_RISK_THRESHOLD:
            red_issues = self._red_team(claim, linked_evidence, issues, repair_queries)
            blue_decisions = self._blue_repair(claim, issues, red_issues, revised_claim)
            for decision in blue_decisions:
                repair_queries.extend(decision.follow_up_queries)
            repair_queries = _unique(repair_queries)

        return VerificationResult(
            claim_id=claim_id,
            status=status,
            accepted_evidence_ids=accepted if status in {"supported", "partially_supported"} else [],
            issues=[issue.as_text() for issue in issues],
            revised_claim=revised_claim,
            repair_queries=repair_queries,
            risk_score=risk_score,
            red_team_issues=red_issues,
            blue_repair_decisions=blue_decisions,
            verification_method=method,
        )

    def _rule_check(
        self,
        claim: dict[str, Any],
        linked_evidence: list[dict[str, Any]],
    ) -> list[VerificationIssue]:
        claim_id = str(claim.get("claim_id", "")).strip()
        statement = str(claim.get("statement", "")).strip()
        claim_type = str(claim.get("claim_type", "reported_fact"))
        issues: list[VerificationIssue] = []
        if not linked_evidence:
            issues.append(VerificationIssue(
                issue_type="missing_evidence",
                description="Claim has no linked evidence span.",
                severity="high",
                repair_query=_repair_query(statement),
            ))
            return issues

        for evidence in linked_evidence:
            evidence_id = str(evidence.get("evidence_id", "")).strip()
            if not str(evidence.get("evidence_span", "")).strip():
                issues.append(VerificationIssue(
                    issue_type="missing_evidence_span",
                    description="Linked evidence is missing the exact supporting span.",
                    severity="high",
                    evidence_ids=[evidence_id],
                    repair_query=_repair_query(statement),
                ))
            if not _evidence_traceable(evidence):
                issues.append(VerificationIssue(
                    issue_type="untraceable_citation",
                    description="Evidence span has not been matched to stored source text.",
                    severity="high",
                    evidence_ids=[evidence_id],
                    repair_query=_repair_query(statement),
                ))
            if _looks_like_link_only(evidence.get("evidence_span", "")):
                issues.append(VerificationIssue(
                    issue_type="link_only_citation",
                    description="Evidence is only a link or citation marker, not a usable source span.",
                    severity="high",
                    evidence_ids=[evidence_id],
                    repair_query=_repair_query(statement),
                ))
            if not any(str(evidence.get(key, "")).strip() for key in ("page", "section", "table", "figure", "citation")):
                issues.append(VerificationIssue(
                    issue_type="weak_location_metadata",
                    description="Evidence lacks page, section, table, figure, or citation metadata.",
                    severity="low",
                    evidence_ids=[evidence_id],
                ))

        if claim_type == "reported_fact" and not any(
            str(evidence.get("source_type", "")).strip() == "paper"
            for evidence in linked_evidence
        ):
            issues.append(VerificationIssue(
                issue_type="missing_primary_source",
                description="Reported fact lacks primary paper evidence.",
                severity="high",
                repair_query=_repair_query(statement),
            ))

        source_ids = [
            str(evidence.get("source_id") or evidence.get("url") or "").strip()
            for evidence in linked_evidence
            if str(evidence.get("source_id") or evidence.get("url") or "").strip()
        ]
        if len(source_ids) > 1 and len(set(source_ids)) == 1:
            issues.append(VerificationIssue(
                issue_type="duplicate_source",
                description="Claim is linked to multiple snippets from the same source only.",
                severity="low",
                evidence_ids=[str(item.get("evidence_id", "")) for item in linked_evidence],
            ))

        if claim_type == "comparative_synthesis":
            issues.extend(self._comparison_issues(claim_id, statement, linked_evidence))
        if claim_type == "research_hypothesis" and not _is_tentative(statement):
            issues.append(VerificationIssue(
                issue_type="hypothesis_not_marked_tentative",
                description="Research hypothesis is not explicitly marked as tentative or awaiting validation.",
                severity="medium",
            ))
        if claim_type == "experiment_recommendation" and not _has_experiment_context(statement, linked_evidence):
            issues.append(VerificationIssue(
                issue_type="missing_experiment_context",
                description="Experiment recommendation lacks evidence, constraints, compute, or prior-result context.",
                severity="medium",
                repair_query=_repair_query(statement),
            ))

        if any(str(item.get("relation", "")) == "contradict" for item in linked_evidence):
            issues.append(VerificationIssue(
                issue_type="contradictory_evidence",
                description="At least one linked evidence item contradicts the claim.",
                severity="high",
                evidence_ids=[
                    str(item.get("evidence_id", "")) for item in linked_evidence
                    if str(item.get("relation", "")) == "contradict"
                ],
                repair_query=_repair_query(statement),
            ))

        return issues

    def _comparison_issues(
        self,
        claim_id: str,
        statement: str,
        linked_evidence: list[dict[str, Any]],
    ) -> list[VerificationIssue]:
        text = " ".join([statement, *[str(item.get("evidence_span", "")) for item in linked_evidence]])
        source_ids = {
            str(item.get("source_id") or item.get("url") or "").strip()
            for item in linked_evidence
            if str(item.get("source_id") or item.get("url") or "").strip()
        }
        issues: list[VerificationIssue] = []
        if len(source_ids) < 2:
            issues.append(VerificationIssue(
                issue_type="single_source_comparison",
                description="Comparative synthesis needs evidence from both sides or explicit caveats.",
                severity="high",
                repair_query=_repair_query(statement),
            ))
        checks = {
            "missing_task_context": r"\b(task|benchmark|setting|场景|任务|基准)\b",
            "missing_dataset_context": r"\b(data|dataset|corpus|数据|数据集)\b",
            "missing_metric_context": r"\b(metric|score|accuracy|recall|latency|指标|准确率|召回|延迟)\b",
            "missing_budget_or_version_context": r"\b(budget|compute|gpu|version|revision|算力|预算|版本)\b",
        }
        for issue_type, pattern in checks.items():
            if not re.search(pattern, text, flags=re.IGNORECASE):
                issues.append(VerificationIssue(
                    issue_type=issue_type,
                    description="Comparative claim does not state comparable task/data/metric/budget/version context.",
                    severity="medium",
                    repair_query=_repair_query(statement),
                ))
        return issues

    def _risk_score(
        self,
        claim: dict[str, Any],
        linked_evidence: list[dict[str, Any]],
        issues: list[VerificationIssue],
    ) -> int:
        statement = str(claim.get("statement", ""))
        claim_type = str(claim.get("claim_type", "reported_fact"))
        score = 0
        if claim_type == "comparative_synthesis":
            score += 3
        if any(issue.issue_type == "contradictory_evidence" for issue in issues):
            score += 3
        if any(issue.issue_type in {"missing_primary_source", "untraceable_citation", "missing_evidence"} for issue in issues):
            score += 3
        source_ids = {
            str(item.get("source_id") or item.get("url") or "").strip()
            for item in linked_evidence
            if str(item.get("source_id") or item.get("url") or "").strip()
        }
        if len(source_ids) == 1:
            score += 2
        if claim_type in {"research_hypothesis", "experiment_recommendation"}:
            score += 2
        if re.search(r"(首次|最佳|显著|普遍|always|never|best|first|significant|outperform)", statement, re.IGNORECASE):
            score += 2
        if claim_type == "comparative_synthesis" and re.search(r"\d+(\.\d+)?\s*%|\b\d+(\.\d+)?\b", statement):
            score += 3
        if any(str(item.get("source_type", "")) not in {"paper", "user_experiment"} for item in linked_evidence):
            score += 2
        return score

    def _status_for(
        self,
        claim: dict[str, Any],
        linked_evidence: list[dict[str, Any]],
        issues: list[VerificationIssue],
    ) -> str:
        claim_type = str(claim.get("claim_type", "reported_fact"))
        issue_types = {issue.issue_type for issue in issues}
        if "missing_evidence" in issue_types or "missing_evidence_span" in issue_types:
            return "insufficient_evidence"
        if "link_only_citation" in issue_types or "untraceable_citation" in issue_types:
            return "insufficient_evidence"
        if "contradictory_evidence" in issue_types:
            supports = any(str(item.get("relation", "support")) == "support" for item in linked_evidence)
            return "partially_supported" if supports else "contradicted"
        if claim_type == "comparative_synthesis" and issue_types.intersection({
            "single_source_comparison",
            "missing_task_context",
            "missing_dataset_context",
            "missing_metric_context",
            "missing_budget_or_version_context",
        }):
            return "invalid_comparison"
        if "missing_primary_source" in issue_types:
            return "insufficient_evidence"
        if claim_type == "research_hypothesis":
            return "partially_supported"
        if claim_type == "experiment_recommendation" and issues:
            return "partially_supported"
        severe = [issue for issue in issues if issue.severity in {"high", "medium"}]
        return "partially_supported" if severe else "supported"

    def _revised_claim(
        self,
        claim: dict[str, Any],
        issues: list[VerificationIssue],
        status: str,
    ) -> str:
        statement = str(claim.get("statement", "")).strip()
        claim_type = str(claim.get("claim_type", "reported_fact"))
        issue_types = {issue.issue_type for issue in issues}
        if claim_type == "research_hypothesis" and not _is_tentative(statement):
            return "尚待实验验证：" + statement
        if status == "invalid_comparison":
            return "在当前证据口径下仅能作为不可直接比较的观察：" + statement
        if "contradictory_evidence" in issue_types:
            return "存在相反证据，需缩小为条件性结论：" + statement
        if status == "partially_supported" and issues:
            return "在已链接证据范围内：" + statement
        return ""

    def _red_team(
        self,
        claim: dict[str, Any],
        linked_evidence: list[dict[str, Any]],
        issues: list[VerificationIssue],
        repair_queries: list[str],
    ) -> list[RedTeamIssue]:
        claim_id = str(claim.get("claim_id", "")).strip()
        statement = str(claim.get("statement", "")).strip()
        evidence_ids = [
            str(item.get("evidence_id", "")) for item in linked_evidence
            if str(item.get("evidence_id", "")).strip()
        ]
        red_issues: list[RedTeamIssue] = []
        for issue in issues:
            if issue.issue_type in {"weak_location_metadata", "duplicate_source"}:
                continue
            red_issues.append(RedTeamIssue(
                claim_id=claim_id,
                attack_type=issue.issue_type,
                description=f"Check whether the claim overreaches: {issue.description}",
                severity=issue.severity,
                target_evidence_ids=issue.evidence_ids or evidence_ids,
                suggested_queries=_unique([issue.repair_query, *repair_queries, _repair_query(statement)]),
            ))
        if not red_issues and len({str(item.get("source_id") or item.get("url") or "") for item in linked_evidence}) <= 1:
            red_issues.append(RedTeamIssue(
                claim_id=claim_id,
                attack_type="single_source_overreach",
                description="Find counter-evidence or independent confirmation beyond the single linked source.",
                severity="medium",
                target_evidence_ids=evidence_ids,
                suggested_queries=[_repair_query(statement)],
            ))
        return red_issues

    def _blue_repair(
        self,
        claim: dict[str, Any],
        issues: list[VerificationIssue],
        red_issues: list[RedTeamIssue],
        revised_claim: str,
    ) -> list[BlueRepairDecision]:
        claim_id = str(claim.get("claim_id", "")).strip()
        statement = str(claim.get("statement", "")).strip()
        issue_types = {issue.issue_type for issue in issues}
        followups = _unique([
            query
            for issue in red_issues
            for query in issue.suggested_queries
            if query
        ])
        if issue_types.intersection({"missing_evidence", "missing_primary_source", "untraceable_citation", "missing_evidence_span"}):
            return [BlueRepairDecision(
                claim_id=claim_id,
                action="ADD_EVIDENCE",
                follow_up_queries=followups or [_repair_query(statement)],
                reason="Claim needs traceable primary evidence before it can be used.",
            )]
        if "contradictory_evidence" in issue_types:
            return [BlueRepairDecision(
                claim_id=claim_id,
                action="NARROW_CLAIM",
                revised_claim=revised_claim,
                follow_up_queries=followups,
                reason="Contradictory evidence requires a narrower conditional claim.",
            )]
        if any(issue.startswith("missing_") or issue == "single_source_comparison" for issue in issue_types):
            return [BlueRepairDecision(
                claim_id=claim_id,
                action="NARROW_CLAIM",
                revised_claim=revised_claim or ("在当前证据范围内：" + statement),
                follow_up_queries=followups,
                reason="Comparison or recommendation lacks enough context for a strong claim.",
            )]
        if str(claim.get("claim_type", "")) == "research_hypothesis":
            return [BlueRepairDecision(
                claim_id=claim_id,
                action="LOWER_CONFIDENCE",
                revised_claim=revised_claim or ("尚待实验验证：" + statement),
                reason="Research hypotheses must remain tentative.",
            )]
        if red_issues:
            return [BlueRepairDecision(
                claim_id=claim_id,
                action="ADD_EVIDENCE",
                follow_up_queries=followups,
                reason="High-risk claim needs independent confirmation.",
            )]
        return []


def _linked_evidence(
    claim: dict[str, Any],
    evidence_by_id: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    linked: list[dict[str, Any]] = []
    for evidence_id in claim.get("evidence_ids", []) or []:
        evidence = evidence_by_id.get(str(evidence_id))
        if evidence is not None:
            linked.append(evidence)
    return linked


def _evidence_traceable(evidence: dict[str, Any]) -> bool:
    return evidence_is_grounded(evidence)


def _looks_like_link_only(value: Any) -> bool:
    text = str(value or "").strip()
    if not text:
        return False
    if len(text) > 120:
        return False
    return bool(re.fullmatch(r"(https?://\S+|\[[^\]]+\]|\([^)]+\)|doi:\S+)", text, re.IGNORECASE))


def _is_tentative(statement: str) -> bool:
    return bool(re.search(r"(可能|假设|待验证|尚待|tentative|hypothesis|may|might|could)", statement, re.IGNORECASE))


def _has_experiment_context(statement: str, evidence: list[dict[str, Any]]) -> bool:
    text = " ".join([statement, *[str(item.get("evidence_span", "")) for item in evidence]])
    return bool(re.search(r"(实验|消融|compute|gpu|budget|算力|约束|失败|prior|ablation|constraint)", text, re.IGNORECASE))


def _repair_query(statement: str) -> str:
    clean = " ".join(str(statement).split())
    return clean[:180]


def _unique(values: list[str]) -> list[str]:
    seen: set[str] = set()
    output: list[str] = []
    for value in values:
        clean = str(value or "").strip()
        if clean and clean not in seen:
            seen.add(clean)
            output.append(clean)
    return output
