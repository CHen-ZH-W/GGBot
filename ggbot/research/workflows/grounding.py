"""Source provenance and immutable input binding for research verification.

These checks establish what was quoted and reviewed. They do not certify that
a source, or a model's interpretation of it, is factually correct.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from typing import Any


def normalize_text(value: Any) -> str:
    return " ".join(unicodedata.normalize("NFKC", str(value or "")).split()).casefold()


def text_digest(value: Any) -> str:
    return hashlib.sha256(normalize_text(value).encode("utf-8")).hexdigest()


def source_validation(evidence: dict[str, Any], rag_client: Any) -> dict[str, Any]:
    """Resolve a quote against locally stored source text, never caller flags."""
    store = getattr(rag_client, "store", None)
    span = normalize_text(evidence.get("evidence_span"))
    if store is None or not span:
        return {"verified": False, "reason": "source_text_unavailable"}
    source_id = str(evidence.get("source_id", ""))
    chunk_id = str(evidence.get("chunk_id", ""))
    try:
        if chunk_id:
            chunk = store.get_chunk(chunk_id)
            chunks = [chunk] if chunk is not None else []
        else:
            chunks = store.get_document_chunks(source_id)
        for chunk in chunks:
            metadata = getattr(chunk, "metadata", {}) or {}
            known_ids = {chunk.document_id, str(metadata.get("source_ref", ""))}
            if source_id not in known_ids or not source_id:
                continue
            if span in normalize_text(chunk.text):
                source_text = normalize_text(chunk.text)
                start = source_text.find(span)
                before = source_text[:start].rstrip()
                after = source_text[start + len(span):].lstrip()
                siblings = store.get_document_chunks(chunk.document_id, collection=chunk.collection)
                position = next((i for i, item in enumerate(siblings) if item.chunk_id == chunk.chunk_id), -1)
                context = [item.text for item in siblings[max(0, position - 1):position + 2]] if position >= 0 else [chunk.text]
                return {
                    "verified": True,
                    "method": "local_source_span",
                    "document_id": chunk.document_id,
                    "chunk_id": chunk.chunk_id,
                    "source_sha256": text_digest(chunk.text),
                    "span_sha256": text_digest(span),
                    "source_text": str(chunk.text),
                    "review_context": "\n\n".join(context),
                    "complete_sentence": (
                        ((not before and metadata.get("chunk_index") == 0 and metadata.get("start_offset") == 0)
                         or (bool(before) and before[-1] in ".!?。！？"))
                        and (span[-1] in ".!?。！？" or (bool(after) and after[0] in ".!?。！？"))
                    ),
                }
    except (OSError, ValueError, AttributeError):
        return {"verified": False, "reason": "source_lookup_failed"}
    return {"verified": False, "reason": "source_or_span_not_found"}


def evidence_is_grounded(evidence: dict[str, Any]) -> bool:
    proof = evidence.get("source_validation") or {}
    return bool(
        proof.get("verified") is True
        and proof.get("method") == "local_source_span"
        and proof.get("document_id")
        and proof.get("chunk_id")
        and re.fullmatch(r"[0-9a-f]{64}", str(proof.get("source_sha256", "")))
        and proof.get("source_sha256") == text_digest(proof.get("source_text"))
        and proof.get("span_sha256") == text_digest(evidence.get("evidence_span"))
        and normalize_text(evidence.get("evidence_span"))
    )


def semantic_review_evidence(evidence: dict[str, Any]) -> dict[str, Any]:
    """Keep the entire quote and its surrounding context inside review limits."""
    quote = " ".join(unicodedata.normalize("NFKC", str(evidence.get("evidence_span", ""))).split())
    context = " ".join(unicodedata.normalize("NFKC", evidence["source_validation"]["review_context"]).split())
    if not quote or len(quote) > 6000 or quote.casefold() not in context.casefold():
        raise ValueError("Evidence cannot be reviewed without its complete quote")
    limit = 16000
    position = context.casefold().find(quote.casefold())
    start = max(0, min(position - (limit - len(quote)) // 2, len(context) - limit))
    excerpt = context[start:start + limit]
    if quote.casefold() not in excerpt.casefold():
        raise ValueError("Evidence cannot be reviewed without its complete quote")
    return {
        "evidence_id": evidence["evidence_id"],
        "text": quote,
        "source_context": excerpt,
        "context_truncated": len(context) > limit,
    }


def verification_fingerprint(claim: dict[str, Any], evidence_by_id: dict[str, Any]) -> str:
    evidence_ids = sorted(set(str(x) for x in claim.get("evidence_ids", [])))
    payload = {
        "claim_id": claim.get("claim_id"),
        "statement": claim.get("statement"),
        "claim_type": claim.get("claim_type"),
        "evidence": [evidence_by_id.get(eid, {"missing_id": eid}) for eid in evidence_ids],
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def has_current_verification(
    claim: dict[str, Any], verification: dict[str, Any], evidence_by_id: dict[str, Any],
) -> bool:
    accepted = verification.get("accepted_evidence_ids") or []
    return bool(
        verification.get("input_fingerprint") == verification_fingerprint(claim, evidence_by_id)
        and verification.get("status") == claim.get("status")
        and verification.get("verification_method") in {"extractive", "model_entailment"}
        and accepted
        and set(accepted).issubset(set(claim.get("evidence_ids", [])))
        and all(evidence_is_grounded(evidence_by_id.get(eid, {})) for eid in accepted)
    )
