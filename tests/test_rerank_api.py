"""Тесты эндпоинта /v1/rerank (без внешних сервисов: LLM и события замоканы)."""

from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from llmproject import api, events


class _FakeLLM:
    def __init__(self, content=None, exc=None):
        self.content = content
        self.exc = exc

    def invoke(self, prompt):  # noqa: ARG002
        if self.exc:
            raise self.exc
        return SimpleNamespace(content=self.content)


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(events, "log_rerank", lambda *a, **k: None)
    # без `with`: не запускаем lifespan (каталог из S3 / fallback из MLflow эндпоинту не нужны)
    return TestClient(api.app)


def _payload(n=4):
    return {
        "query": "what does the golgi apparatus do",
        "candidates": [{"passage_id": f"p{i}", "text": f"passage {i} about topic"} for i in range(1, n + 1)],
    }


def test_rerank_reorders_by_model_permutation(client, monkeypatch):
    monkeypatch.setattr(api, "_llm", _FakeLLM("3,1,4,2"))
    r = client.post("/v1/rerank", json=_payload())
    assert r.status_code == 200
    body = r.json()
    assert body["ordered_ids"] == ["p3", "p1", "p4", "p2"]
    assert body["fallback_used"] is False
    assert body["repaired"] is False
    assert body["reranker_version"]


def test_rerank_repairs_partial_answer(client, monkeypatch):
    monkeypatch.setattr(api, "_llm", _FakeLLM("2,1"))
    r = client.post("/v1/rerank", json=_payload())
    body = r.json()
    assert body["ordered_ids"] == ["p2", "p1", "p3", "p4"]
    assert body["repaired"] is True
    assert body["fallback_used"] is False


def test_rerank_falls_back_when_llm_fails(client, monkeypatch):
    monkeypatch.setattr(api, "_llm", _FakeLLM(exc=RuntimeError("vllm down")))
    r = client.post("/v1/rerank", json=_payload())
    assert r.status_code == 200
    body = r.json()
    assert body["ordered_ids"] == ["p1", "p2", "p3", "p4"]
    assert body["fallback_used"] is True
    assert body["fallback_reason"] == "llm_unavailable"
    assert body["reranker_version"] is None


def test_rerank_falls_back_on_garbage(client, monkeypatch):
    monkeypatch.setattr(api, "_llm", _FakeLLM("no numbers here"))
    body = client.post("/v1/rerank", json=_payload()).json()
    assert body["fallback_used"] is True
    assert body["ordered_ids"] == ["p1", "p2", "p3", "p4"]


def test_rerank_k_slices_result(client, monkeypatch):
    monkeypatch.setattr(api, "_llm", _FakeLLM("4,3,2,1"))
    payload = _payload()
    payload["k"] = 2
    body = client.post("/v1/rerank", json=payload).json()
    assert body["ordered_ids"] == ["p4", "p3"]


def test_rerank_rejects_single_candidate(client):
    r = client.post("/v1/rerank", json={"query": "q", "candidates": [{"passage_id": "p1", "text": "t"}]})
    assert r.status_code == 422


def test_rerank_rejects_duplicate_ids(client):
    r = client.post("/v1/rerank", json={
        "query": "q",
        "candidates": [{"passage_id": "p1", "text": "a"}, {"passage_id": "p1", "text": "b"}],
    })
    assert r.status_code == 422
