# LLMProject — passage reranking

Ранжирование пассажей LLM-реранкером: на вход приходит вопрос `query` и список кандидатов,
на выход — их порядок по релевантности. Ретривер (BM25) отдаёт top-20, LLM переставляет
только их, остальные сохраняют порядок BM25. 

Данные: MS MARCO passage (dev для разработки, TREC DL 2019 для финального замера).
Кандидаты и baseline строятся собственным BM25 (`k1=0.82`, `b=0.68`) по коллекции
8 841 823 пассажей; официального Anserini-run в пайплайне нет.

## Результаты (замороженный zero-shot протокол)

Qwen3-8B zero-shot, перестановка top-20, парное сравнение с BM25 по запросам, bootstrap 95%.
Это **три разных протокола**, а не три замера одного и того же:

| протокол | набор | запросов | правило починки ответа | метрика | BM25 | LLM, полный путь | Δ | 95% CI |
|---|---|---|---|---|---|---|---|---|
| A. pilot | MS MARCO dev, qid 1–300 | 300 | нет: невалидный ответ → fallback | бинарная NDCG@10 | 0.229094 | 0.2598 | +0.0307 | [+0.0073, +0.0551] |
| B. holdout | MS MARCO dev, qid 301–600 | 300 | зафиксировано до прогона (`--repair-partial`) | бинарная NDCG@10 | 0.246892 | 0.2797 | +0.0329 | [+0.0018, +0.0628] |
| C. DL19 | TREC DL 2019 | 43 | то же, что в B | graded NDCG@10, `gain = 2^rel − 1` | 0.419780 | 0.539653 | +0.1199 | [+0.0734, +0.1691] |

Как это читать:

- **A и B — разные протоколы.** В A правило починки ещё не было зафиксировано, поэтому неполные
  ответы уходили в fallback; в B правило зафиксировано заранее и применено к новым запросам.
  B — независимая проверка после фиксации, а не «повторение» A. Близость дельт (+0.031 и +0.033)
  **не является подтверждением** — совпадение величин само по себе ничего не доказывает.
- **C нельзя сравнивать с A/B**: другой набор запросов (43 против 300) и другая метрика (graded
  против бинарной). Δ = +0.12 говорит о величине эффекта на плотных NIST-оценках, а не о «росте
  в четыре раза» относительно dev.
- «Полный путь» = при невалидном ответе или таймауте 8 с подставляется BM25-порядок.

**Принятый режим:** при доступном GPU API использует zero-shot Qwen3-8B (`base`) для первых 20 кандидатов. При ошибке, непригодном ответе или таймауте возвращает порядок BM25; без GPU все запросы идут через fallback. Результат DL19 выше — ретроспективная офлайн-приёмка текущего протокола. DL19 больше не используется для выбора модели, промпта или парсера.


## API: `POST /v1/rerank`

```
запрос:
{
  "query": "what does the golgi apparatus do",
  "candidates": [                       // В ПОРЯДКЕ BM25, обязательное требование
    {"passage_id": "p1", "text": "..."},
    {"passage_id": "p2", "text": "..."}
  ],
  "k": 10                               // необязательно: сколько вернуть
}

ответ:
{
  "request_id": "…",
  "ordered_ids": ["p3", "p1", "p2", …],
  "reranker_version": "base",      // null, если сработал fallback
  "fallback_used": false,
  "fallback_reason": null,              // "llm_unavailable" при fallback
  "repaired": false,                    // true, если неполный ответ достроен парсером
  "latency_ms": 116.0
}
```

**Порядок входа.** API **не считает BM25** и не восстанавливает порядок: вызывающий код обязан
передать `candidates` уже отсортированными ретривером. Эндпоинт переставляет первые
`RERANK_TOP` (по умолчанию 20), хвост сохраняет как пришёл, а при недоступности LLM возвращает
входной порядок целиком (`fallback_used=true`). Это ровно офлайн-протокол, поэтому офлайн-метрики
переносимы на сервис.

**Ответы.** `ok` — валидная перестановка; `repaired` — неполный ответ достроен по правилу парсера
и считается пригодным; `fallback_used=true` — LLM недоступна или ответ непригоден.
`422` — меньше двух кандидатов или повтор `passage_id`; `503` для этого маршрута не используется.

### Подключение LLM (sidecar)

vLLM работает на арендованном GPU-сервере, наружу не публикуется. Для этой задачи нужна
**базовая модель без адаптера** — обученного LoRA под passage reranking нет, все измеренные
числа получены на `base`. Запуск на GPU-сервере:

```bash
source ~/llm-work/env.sh          # BASE_REVISION из env.sh
bash scripts/serve-base.sh        # --served-model-name base, max-model-len 4096
```

В под API порт пробрасывается SSH-sidecar'ом (`platform/ssh-sidecar.yaml`):
`VLLM_BASE_URL=http://127.0.0.1:18000/v1`, `VLLM_MODEL=base` — имя должно совпадать
с `--served-model-name`, иначе vLLM ответит 404 на запрос модели.

Sidecar **самовосстанавливается и отзывает доступ сам**: конфигурация (ключ, `GPU_HOST`/`GPU_USER`/`GPU_PORT`,
`known_hosts`) читается из смонтированных секретов и ConfigMap, а не из env (значения env не обновляются
без пересоздания пода). Замеренная семантика:

- появились ключ/env/`known_hosts` → тоннель поднимается сам, **~30–90 с**, рестарт пода не нужен;
- удалён любой из них → живая SSH-сессия рвётся, **~5 с** (после обновления тома kubelet):
  доступ отзывается сразу, а не «при следующем переподключении»;
- ускорить подхват или отзыв можно рестартом пода.

Ключ хоста закреплён: `StrictHostKeyChecking=yes`, `known_hosts` из ConfigMap `gpu-known-hosts`.

Без живого sidecar (или без GPU-сервера) маршрут **не падает**: возвращает входной BM25-порядок
с `fallback_used=true`, `fallback_reason=llm_unavailable`. Так же ведёт себя любой таймаут > 8 с.

### Текущий статус

- `/v1/rerank` проверен в кластере через `api.localhost`: fallback, мок и реальный vLLM через SSH-sidecar (`base`, `fallback_used=false`), трассы видны в Langfuse. GPU-инстанс после проверки удалён.
- Для LLM-пути нужен доступный GPU-сервер и настроенный SSH-sidecar; без него API возвращает входной BM25-порядок с `fallback_used=true`.
- `msmarco_pipeline` на образе `llmops-spark:corpus-stats` завершился в Airflow со статусом `success` за 7 минут 35 секунд; MLflow воспроизвёл pilot 0.229094, holdout 0.246892 и DL19 graded 0.419780.

## Структура

Рабочий каталог — `C:/LLMProject`.

- `src/llmproject/` — пакет:
  - `api.py` — FastAPI: `/v1/rerank`, `/health`, `/metrics`;
  - `contracts.py` — Pydantic-контракты запроса/ответа;
  - `prompt_format.py` — единый промпт (один текст для экспорта, оценки и API) и парсеры
    (`parse_permutation`, `parse_partial`);
  - `msmarco_bm25.py` — BM25-кандидаты top-K, baseline/oracle/graded, режим S3 + MLflow;
  - `msmarco_corpus_stats.py` — Spark-расчёт статистик полной коллекции для BM25;
  - `llm_eval.py` — оценка LLM (подвыборка, воркеры, таймаут в запросе, graded/binary, дампы);
  - `metrics.py` — NDCG (бинарный и graded), MRR; `bootstrap.py` — парный bootstrap-CI;
  - `events.py` — события в ClickHouse.
- `dags/` — `msmarco_pipeline.py` (Spark-статистики → три BM25-пода → derived в S3 + метрики в MLflow), `spark_smoke.py`.
- `platform/` — манифесты (api, ssh-sidecar, s3, mlflow, airflow, clickhouse…),
  Dockerfile'ы (`api`, `sshsidecar`, `spark`, `mlflow`), `up.sh`.
- `scripts/` — CLI: `msmarco_fetch_s3.py` (забрать файлы из `s3://dvc`),
  `msmarco_paired_eval.py`, `msmarco_identity_dump.py`;
  GPU: `serve-base.sh` (zero-shot vLLM), `serve-bootstrap.sh`.
- `tests/` — контракты, метрики, парсеры промпта, bootstrap, `/v1/rerank`, платформа, интеграционные.

| Скрипт | Назначение |
|---|---|
| `serve-bootstrap.sh` | Подготовка окружения vLLM на GPU-сервере |
| `serve-base.sh` | Запуск базовой Qwen3-8B как `base` |
| `msmarco_fetch_s3.py` | Скачивание выбранных артефактов из S3 для локальной оценки |
| `msmarco_identity_dump.py` | Дамп порядка BM25 для сравнения и fallback |
| `msmarco_paired_eval.py` | Парная оценка LLM против BM25 с bootstrap-интервалом |

## Данные в S3 (`s3://dvc`)

| префикс | что внутри |
|---|---|
| `msmarco/raw/` | `top1000.dev.tar.gz`, `collectionandqueries.tar.gz`, `dl19-top1000.tsv.gz`, qrels (dev.small, dev, dl19) |
| `msmarco/derived/` | `{pilot,holdout,dl19}-short20.jsonl` — запросы, промпты, кандидаты BM25, метки |
| `msmarco/results/` | дампы прогонов: `preds-{holdout,dl19}-{zeroshot,identity}.jsonl`, `preds-zeroshot-pilot.jsonl` |

## Стенд

kind `llm-recs`, namespace `llmops`; мониторинг — `monitoring`, ingress — `traefik`.

| Сервис | Образ / версия chart |
|---|---|
| PostgreSQL | `postgres:17.2-alpine` |
| RustFS | `rustfs/rustfs:1.0.7` |
| ClickHouse | `clickhouse/clickhouse-server:26.9-alpine` |
| MLflow | `llmops-mlflow:dev`, база `ghcr.io/mlflow/mlflow:v3.18.0` |
| Airflow | `apache/airflow:3.3.2`, standalone + PostgreSQL |
| Spark | `llmops-spark:corpus-stats`, расчёт статистик корпуса в `msmarco_pipeline` (`local[2]` в Kubernetes-поде) |
| Langfuse | chart `2.3.0` |
| Monitoring | kube-prometheus-stack chart `91.5.2` |
| Traefik | chart `41.6.0` |

## Запуск

```bash
uv sync --frozen --all-groups     # базовые + airflow
bash platform/up.sh               # кластер, инфраструктура, DAG
```

Обновление API после изменения кода:

```bash
docker build -f platform/Dockerfile.api -t llmops-api:dev .
ARCH=$(docker version --format '{{.Server.Arch}}')
docker save --platform "linux/$ARCH" llmops-api:dev -o /tmp/api.tar
kind load image-archive /tmp/api.tar --name llm-recs
kubectl apply -f platform/api.yaml
kubectl -n llmops rollout status deployment/api
```

Обновление DAG:

```bash
kubectl -n llmops create configmap airflow-dags --from-file=dags/ \
  --dry-run=client -o yaml | kubectl apply -f -
kubectl -n llmops exec deployment/airflow -- airflow dags list-import-errors
```

### Офлайн-прогон (CPU + vLLM)

Ниже — воспроизводимый путь целиком: файлы скачиваются из S3, identity-дамп baseline строится
локально, затем идёт оценка и парное сравнение. Пример на DL19 (graded); для dev-наборов
замените ключ на `msmarco/derived/holdout-short20.jsonl` и флаг на `--metric binary`.

```bash
WORK="${TMPDIR:-/tmp}/msmarco-eval"; mkdir -p "$WORK"

# 1) запросы с кандидатами BM25 top-20 (+ qrels/оценки внутри файла)
uv run python scripts/msmarco_fetch_s3.py --dest "$WORK" \
  msmarco/derived/dl19-short20.jsonl

# 2) identity-дамп baseline: порядок ретривера как fallback и как точка сравнения
uv run python scripts/msmarco_identity_dump.py \
  --src "$WORK/dl19-short20.jsonl" \
  --dst "$WORK/preds-dl19-identity.jsonl"

# 3) прогон LLM. vLLM должен отдавать модель с именем "base" (scripts/serve-base.sh),
#    локально — через туннель к 127.0.0.1:18000
uv run python -m llmproject.llm_eval "$WORK/dl19-short20.jsonl" \
  --base-url http://127.0.0.1:18000/v1 --model base \
  --workers 6 --timeout-s 8 --repair-partial --dump-ranks \
  --out "$WORK/preds-dl19-zeroshot.jsonl" \
  --fallback-dump "$WORK/preds-dl19-identity.jsonl"

# 4) парная разница с baseline и bootstrap-CI
uv run python scripts/msmarco_paired_eval.py \
  "$WORK/preds-dl19-zeroshot.jsonl" "$WORK/preds-dl19-identity.jsonl" \
  --metric graded --timeout-s 8
```

Готовые дампы прошлых прогонов лежат в `s3://dvc/msmarco/results/` — их можно забрать тем же
`msmarco_fetch_s3.py` и сразу перейти к шагу 4.

## Проверки

```bash
uv run ruff check .
uv run pytest                      # unit
uv run pytest --integrations -m integrations   # нужен поднятый kind
```

`tests/test_rerank_api.py` проверяет контракт `/v1/rerank`: перестановку, починку неполного ответа,
fallback при недоступной LLM, мусорный ответ, срез по `k`, 422 на дубликаты и короткий список.
Интеграционные тесты используют только `kind-llm-recs`.

## Расчёт статистик корпуса в Spark

`msmarco_pipeline` сначала запускает `spark_corpus_stats`: Spark проходит 8 841 823 пассажа, вычисляет `n_docs`, `avgdl` и `df` терминов запросов и сохраняет их вместе с ETag исходного архива в `s3://dvc/msmarco/derived/bm25-corpus-stats.json`. Затем параллельно выполняются `bm25_pilot`, `bm25_holdout` и `bm25_dl19`. Каждая CPU-задача сверяет ETag, берёт статистики из S3 и строит свой shortlist. Локальный запуск BM25 без статистик сохраняет прежний способ проверки результата. `platform/up.sh` собирает и загружает в kind оба нужных образа: `llmops-spark:corpus-stats` и `llmops-api:dev`.

Spark-этап и `bm25_pilot` проверены одноразовыми подами в kind: 8 841 823 документа, `avgdl=57.850637`, pilot NDCG@10 = 0.229094. Обновлённые образы и DAG ещё нужно развёрнуть в Airflow; в текущей среде Docker API недоступен.
