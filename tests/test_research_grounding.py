"""Research status must follow source-bound verification, not caller flags."""

import asyncio
import copy
import json
from types import SimpleNamespace

import pytest

from ggbot.research.workflows import DeepResearchWorkspace, VerifiedMemoryWriter, writer_claim_pool
from tests.research_helpers import seed_source


def prepared(tmp_path, *, statement="The method uses two retrieval stages.", source=None):
    workspace = DeepResearchWorkspace(tmp_path)
    source = source or "The method uses two retrieval stages."
    seed_source(workspace, "paper-1", source)
    run = workspace.create_run({"objective": "Check grounded claims"})
    evidence = workspace.record_evidence(run["run_id"], {
        "source_id": "paper-1", "source_type": "paper", "section": "Method",
        "evidence_span": source,
    })
    claim = workspace.record_claim(run["run_id"], {
        "statement": statement, "status": "supported", "evidence_ids": [evidence["evidence_id"]],
    })
    return workspace, run["run_id"], claim, evidence


def test_supported_flag_without_verification_cannot_enter_report_or_memory(tmp_path):
    workspace, run_id, claim, evidence = prepared(tmp_path)
    assert claim["status"] == "open"
    run = workspace.get_run(run_id)
    # Also block legacy persisted records with a self-reported status.
    run["claims"][0]["status"] = "supported"
    assert writer_claim_pool(run)["usable_claims"] == []
    plan = VerifiedMemoryWriter(None).plan_from_run(run)
    assert not any(item["kind"] == "verified_knowledge" for item in plan["memory"])


def test_forged_source_validation_and_unknown_sources_are_not_trusted(tmp_path):
    workspace, run_id, _, real = prepared(tmp_path)
    fake = workspace.record_evidence(run_id, {
        "source_id": "nonexistent", "section": "Method", "evidence_span": "Fictional method works.",
        "source_validation": real["source_validation"],
    })
    claim = workspace.record_claim(run_id, {
        "statement": "Fictional method works.", "evidence_ids": [fake["evidence_id"]],
    })
    record = workspace.record_verification(run_id, {
        "claim_id": claim["claim_id"], "status": "supported",
        "accepted_evidence_ids": [fake["evidence_id"]], "verification_method": "model_entailment",
    })
    assert fake["source_validation"]["verified"] is False
    assert record["status"] == "insufficient_evidence"
    assert not record["accepted_evidence_ids"]


def test_unrelated_span_and_paraphrase_need_semantic_review(tmp_path):
    workspace, run_id, claim, _ = prepared(tmp_path, statement="The method is always accurate.")
    record = asyncio.run(workspace.verify_claim(run_id, claim["claim_id"]))
    assert record["status"] == "partially_supported"
    assert any("needs_semantic_review" in issue for issue in record["issues"])
    assert writer_claim_pool(workspace.get_run(run_id))["usable_claims"] == []
    plan = VerifiedMemoryWriter(None).plan_from_run(workspace.get_run(run_id))
    assert not any(item["kind"] == "verified_knowledge" for item in plan["memory"])


def test_full_source_quote_can_be_verified_without_model_and_changes_invalidate_it(tmp_path):
    workspace, run_id, claim, _ = prepared(tmp_path)
    record = asyncio.run(workspace.verify_claim(run_id, claim["claim_id"]))
    assert record["status"] == "supported"
    assert record["verification_method"] == "extractive"
    original = workspace.get_run(run_id)
    assert len(writer_claim_pool(original)["usable_claims"]) == 1
    modified = copy.deepcopy(original)
    modified["claims"][0]["statement"] = "A new, unreviewed statement."
    assert writer_claim_pool(modified)["usable_claims"] == []
    modified = copy.deepcopy(original)
    modified["evidence"][0]["evidence_span"] = "Altered evidence."
    assert writer_claim_pool(modified)["usable_claims"] == []
    original["claims"][0]["revised_claim"] = "An injected revision."
    assert writer_claim_pool(original)["usable_claims"][0]["statement"] == claim["statement"]


def test_quote_cannot_remove_negation_to_pass_extractive_verification(tmp_path):
    workspace, run_id, _, _ = prepared(tmp_path, source="No evidence shows the method is effective.")
    evidence = workspace.record_evidence(run_id, {
        "source_id": "paper-1", "section": "Results", "evidence_span": "the method is effective.",
    })
    claim = workspace.record_claim(run_id, {
        "statement": "the method is effective.", "evidence_ids": [evidence["evidence_id"]],
    })
    record = asyncio.run(workspace.verify_claim(run_id, claim["claim_id"]))
    assert record["status"] != "supported"


def test_chunk_boundary_is_not_treated_as_a_sentence_boundary(tmp_path):
    workspace, run_id, _, _ = prepared(tmp_path)
    rag = workspace.rag_client.store
    rag.chunk_size = 45
    rag.chunk_overlap = 0
    seed_source(workspace, "paper-1", "We cannot conclude that " + "the method is effective. " * 8)
    chunks = rag.get_document_chunks("paper-1")
    assert len(chunks) > 1
    chunk = chunks[1]
    evidence = workspace.record_evidence(run_id, {
        "source_id": "paper-1", "chunk_id": chunk.chunk_id, "section": "Results",
        "evidence_span": chunk.text,
    })
    assert evidence["source_validation"]["verified"] is True
    assert evidence["source_validation"]["complete_sentence"] is False
    assert chunks[0].text in evidence["source_validation"]["review_context"]


@pytest.mark.parametrize("outcome", ["supported", "contradicted", "insufficient_evidence", "malformed"])
def test_independent_model_review_is_validated_and_fail_closed(tmp_path, outcome):
    workspace, run_id, claim, evidence = prepared(tmp_path, statement="Retrieval happens in two stages.")

    class Reviewer:
        async def chat(self, messages, **kwargs):
            payload = json.loads(messages[-1].content)
            assert payload["evidence"][0]["source_context"] == "The method uses two retrieval stages."
            assert kwargs["tools"] is None
            if outcome == "malformed":
                return SimpleNamespace(content='{"status":"supported","accepted_evidence_ids":["fake"]}')
            return SimpleNamespace(content=json.dumps({
                "status": outcome, "reason": "Reviewed against source context.",
                "accepted_evidence_ids": [evidence["evidence_id"]] if outcome == "supported" else [],
            }))

    workspace.verification_provider = Reviewer()
    record = asyncio.run(workspace.verify_claim(run_id, claim["claim_id"]))
    assert record["status"] == ("partially_supported" if outcome == "malformed" else outcome)
    if outcome == "supported":
        assert record["verification_method"] == "model_entailment"
        assert record["repair_queries"] == []
        assert writer_claim_pool(workspace.get_run(run_id))["usable_claims"]
    else:
        assert writer_claim_pool(workspace.get_run(run_id))["usable_claims"] == []


def test_semantic_review_cannot_publish_after_source_changes(tmp_path):
    workspace, run_id, claim, evidence = prepared(tmp_path, statement="Retrieval happens in two stages.")

    class Reviewer:
        async def chat(self, messages, **kwargs):
            seed_source(workspace, "paper-1", "This source has been replaced.")
            return SimpleNamespace(content=json.dumps({
                "status": "supported", "reason": "old source", "accepted_evidence_ids": [evidence["evidence_id"]],
            }))

    workspace.verification_provider = Reviewer()
    with pytest.raises(ValueError, match="changed during semantic review"):
        asyncio.run(workspace.verify_claim(run_id, claim["claim_id"]))


def test_verification_rejects_unknown_claims_and_evidence(tmp_path):
    workspace, run_id, claim, _ = prepared(tmp_path)
    with pytest.raises(ValueError, match="unknown claim"):
        workspace.record_verification(run_id, {"claim_id": "missing", "status": "supported"})
    with pytest.raises(ValueError, match="unknown evidence"):
        workspace.record_verification(run_id, {
            "claim_id": claim["claim_id"], "status": "supported", "accepted_evidence_ids": ["missing"],
        })


def test_finish_cannot_publish_freeform_claims_as_verified_report(tmp_path):
    workspace, run_id, claim, _ = prepared(tmp_path)
    workspace.save_plan(run_id, {"tasks": [{"task_id": "T1", "question": "Check the source passage."}]})
    workspace.update_task(run_id, {"task_id": "T1", "status": "completed"})
    asyncio.run(workspace.verify_claim(run_id, claim["claim_id"]))
    finished = workspace.finish_run(run_id, {
        "status": "completed", "final_report": "An unsupported invention is definitely true.",
        "summary": "An unsupported invention is definitely true.",
    })
    assert "unsupported invention" not in finished["final_report"]
    assert "unsupported invention" not in finished["summary"]
    assert claim["statement"] in finished["final_report"]
    assert any(item["kind"] == "draft" for item in finished["artifacts"])


def test_semantic_context_keeps_quote_and_adjacent_qualifiers_when_cropped():
    from ggbot.research.workflows.grounding import semantic_review_evidence

    quote = "the method works under this condition."
    evidence = {
        "evidence_id": "e1", "evidence_span": quote,
        "source_validation": {"review_context": "intro " * 4000 + "only in simulation: " + quote + " tail" * 4000},
    }
    payload = semantic_review_evidence(evidence)
    assert payload["context_truncated"] is True
    assert len(payload["source_context"]) == 16000
    assert "only in simulation: " + quote in payload["source_context"]
    evidence["evidence_span"] = "x" * 6001
    with pytest.raises(ValueError, match="complete quote"):
        semantic_review_evidence(evidence)
