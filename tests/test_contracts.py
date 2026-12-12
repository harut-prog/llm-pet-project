"""Тесты контрактов реранка."""

import pytest
from pydantic import ValidationError

from llmproject.contracts import RerankCandidate, RerankRequest, RerankResponse


def _req(**kwargs) -> RerankRequest:
    base = {
        "query": "what is golgi",
        "candidates": [
            RerankCandidate(passage_id="p1", text="golgi body"),
            RerankCandidate(passage_id="p2", text="cars"),
        ],
    }
    base.update(kwargs)
    return RerankRequest(**base)


def test_request_accepts_valid_payload():
    req = _req()
    assert req.candidate_ids == ["p1", "p2"]
    assert req.k is None


def test_request_rejects_single_candidate():
    with pytest.raises(ValidationError):
        RerankRequest(query="q", candidates=[{"passage_id": "p1", "text": "t"}])


def test_request_rejects_duplicate_ids():
    with pytest.raises(ValidationError):
        _req(candidates=[
            {"passage_id": "p1", "text": "a"},
            {"passage_id": "p1", "text": "b"},
        ])


def test_request_rejects_empty_text():
    with pytest.raises(ValidationError):
        _req(candidates=[
            {"passage_id": "p1", "text": "  "},
            {"passage_id": "p2", "text": "b"},
        ])


def test_request_rejects_extra_fields():
    with pytest.raises(ValidationError):
        _req(unexpected=1)


def test_request_rejects_non_positive_k():
    with pytest.raises(ValidationError):
        _req(k=0)


def test_response_defaults():
    resp = RerankResponse(ordered_ids=["p2", "p1"], fallback_used=True, latency_ms=12.5)
    assert resp.request_id is not None
    assert resp.repaired is False
    assert resp.reranker_version is None
