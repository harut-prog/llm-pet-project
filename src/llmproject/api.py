"""FastAPI-сервис реранкера пассажей: POST /v1/rerank.

Вход — вопрос `query` и кандидаты в порядке ретривера (BM25). LLM переставляет первые
`RERANK_TOP`, хвост сохраняет, при недоступной LLM возвращает входной порядок.
Метрики — Prometheus, события — ClickHouse, трассы — Langfuse.
"""
import logging
import os
import time
from contextlib import nullcontext
from uuid import uuid4

from fastapi import FastAPI, Response
from langchain_openai import ChatOpenAI
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

from llmproject import events
from llmproject.contracts import RerankRequest, RerankResponse
from llmproject.prompt_format import build_rerank_prompt, parse_partial, parse_permutation

logger = logging.getLogger(__name__)

VLLM_BASE_URL = os.getenv("VLLM_BASE_URL", "http://127.0.0.1:18000/v1")
VLLM_MODEL = os.getenv("VLLM_MODEL", "base")
LLM_TIMEOUT_S = float(os.getenv("LLM_TIMEOUT_S", "8"))
RERANK_TOP = int(os.getenv("RERANK_TOP", "20"))

_llm = ChatOpenAI(
    base_url=VLLM_BASE_URL,
    api_key="local",
    model=VLLM_MODEL,
    temperature=0,
    timeout=LLM_TIMEOUT_S,
    max_retries=0,
)

_langfuse = None
if os.getenv("LANGFUSE_HOST") and os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"):
    try:
        from langfuse import get_client

        _langfuse = get_client()
    except Exception:  # noqa: BLE001
        _langfuse = None

REQUEST_COUNT = Counter("rerank_requests_total", "Запросы /v1/rerank", ["fallback"])
REQUEST_DURATION = Histogram("rerank_duration_seconds", "Задержка /v1/rerank")


def _litellm_usage(msg) -> dict:
    usage = getattr(msg, "usage_metadata", None) or {}
    return {"input_tokens": int(usage.get("input_tokens", 0) or 0),
            "output_tokens": int(usage.get("output_tokens", 0) or 0)}


def _rerank_span(request_id, req):
    """Спан Langfuse на весь запрос: trace_id = request_id."""
    if _langfuse is None:
        return nullcontext(None)
    from langfuse.types import TraceContext

    return _langfuse.start_as_current_observation(
        trace_context=TraceContext(trace_id=request_id.hex),
        name="rerank",
        as_type="span",
        input={"query": req.query, "n_candidates": len(req.candidates),
               "candidates": [c.passage_id for c in req.candidates[:RERANK_TOP]]},
    )


def _rerank_core(query: str, candidates: list):
    """Возвращает (ordered_ids, reranker_version, fallback_used, fallback_reason, repaired, usage).

    Переставляется только голова shortlist (RERANK_TOP), хвост идёт как пришёл —
    ровно та схема, на которой мерились pilot/holdout/DL19.
    """
    head = candidates[:RERANK_TOP]
    tail = candidates[RERANK_TOP:]
    original = [c.passage_id for c in candidates]
    prompt = build_rerank_prompt(query, [(c.passage_id, c.text) for c in head])
    k = len(head)
    try:
        msg = _llm.invoke(prompt)
        out = msg.content or ""
        idxs = parse_permutation(out, k)
        repaired = False
        if idxs is None:
            idxs, _kept = parse_partial(out, k)
            if not idxs:
                raise ValueError("в ответе нет валидных номеров")
            repaired = True
        ordered_head = [head[j - 1].passage_id for j in idxs]
        return (ordered_head + [c.passage_id for c in tail], VLLM_MODEL, False, None, repaired,
                _litellm_usage(msg))
    except Exception:  # noqa: BLE001
        return original, None, True, "llm_unavailable", False, {}


app = FastAPI(title="passage-reranker")


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "llm_base_url": VLLM_BASE_URL,
        "model": VLLM_MODEL,
        "rerank_top": RERANK_TOP,
        "langfuse_enabled": _langfuse is not None,
    }


@app.get("/metrics")
def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/v1/rerank", response_model=RerankResponse)
def rerank(req: RerankRequest) -> RerankResponse:
    request_id = uuid4()
    t0 = time.time()
    with _rerank_span(request_id, req) as span:
        ordered, version, fallback_used, fallback_reason, repaired, usage = _rerank_core(
            req.query, req.candidates
        )
        latency_ms = (time.time() - t0) * 1000
        if req.k:
            ordered = ordered[: req.k]
        REQUEST_COUNT.labels(fallback="true" if fallback_used else "false").inc()
        REQUEST_DURATION.observe(latency_ms / 1000.0)
        events.log_rerank(str(request_id), len(ordered), fallback_used, int(latency_ms))
        if span is not None and _langfuse is not None:
            try:
                span.update(output={
                    "ordered_ids": ordered,
                    "reranker_version": version,
                    "fallback_used": fallback_used,
                    "repaired": repaired,
                    "latency_ms": round(latency_ms, 1),
                })
                _langfuse.create_score(name="latency_ms", value=latency_ms, trace_id=request_id.hex)
                _langfuse.create_score(name="fallback", value=1.0 if fallback_used else 0.0,
                                       trace_id=request_id.hex)
                _langfuse.create_score(name="repaired", value=1.0 if repaired else 0.0,
                                       trace_id=request_id.hex)
                if usage:
                    _langfuse.create_score(name="input_tokens", value=usage["input_tokens"],
                                           trace_id=request_id.hex)
                    _langfuse.create_score(name="output_tokens", value=usage["output_tokens"],
                                           trace_id=request_id.hex)
            except Exception:  # noqa: BLE001
                pass
    if _langfuse is not None:
        try:
            _langfuse.flush()
        except Exception:  # noqa: BLE001
            pass
    return RerankResponse(
        request_id=request_id,
        ordered_ids=ordered,
        reranker_version=version,
        fallback_used=fallback_used,
        fallback_reason=fallback_reason,
        repaired=repaired,
        latency_ms=latency_ms,
    )
