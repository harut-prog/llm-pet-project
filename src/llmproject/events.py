"""События рекомендаций в ClickHouse (best-effort; выключено без CLICKHOUSE_URL).

SPEC: события в ClickHouse `event_id`/`event_time`/`request_id`; показ ≠ ответ API —
здесь логируется только факт ответа API (выдача), а сам показ пишет downstream-слой.
"""
import json
import os
import uuid
from datetime import UTC, datetime

import requests

_TABLE = os.getenv("CLICKHOUSE_EVENTS_TABLE", "rerank_events")


def _conf() -> tuple[str, str, str] | None:
    url = os.getenv("CLICKHOUSE_URL", "")
    if not url:
        return None
    return url, os.getenv("CLICKHOUSE_USER", "langfuse"), os.getenv("CLICKHOUSE_PASSWORD", "")


def init() -> bool:
    """Создаёт таблицу (идемпотентно). Ложь — события недоступны, но API работает дальше."""
    conf = _conf()
    if conf is None:
        return False
    url, user, password = conf
    ddl = (
        f"CREATE TABLE IF NOT EXISTS {_TABLE} ("
        "event_id UUID, event_time DateTime, request_id UUID, "
        "n_items UInt16, fallback_used UInt8, latency_ms UInt32"
        ") ENGINE = MergeTree ORDER BY event_time"
    )
    try:
        return requests.post(url, params={"query": ddl}, auth=(user, password), timeout=5).status_code == 200
    except Exception:
        return False


def log_rerank(request_id: str, n_items: int, fallback_used: bool, latency_ms: int) -> None:
    conf = _conf()
    if conf is None:
        return
    url, user, password = conf
    event = {
        "event_id": str(uuid.uuid4()),
        "event_time": datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S"),
        "request_id": request_id,
        "n_items": n_items,
        "fallback_used": int(fallback_used),
        "latency_ms": latency_ms,
    }
    try:
        requests.post(
            url,
            params={"query": f"INSERT INTO {_TABLE} FORMAT JSONEachRow"},
            data=json.dumps(event),
            auth=(user, password),
            timeout=5,
        )
    except Exception:
        pass
