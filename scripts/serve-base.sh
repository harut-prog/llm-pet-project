#!/usr/bin/env bash
# vLLM для zero-shot реранка: только базовая модель, без LoRA-адаптера.
# Адаптера под passage reranking нет — измеренный результат получен на base.
# Запуск на GPU-сервере: bash scripts/serve-base.sh
# Внутри кластера доступен через SSH-sidecar как http://127.0.0.1:18000/v1
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
BASE_MODEL="${BASE_MODEL:-Qwen/Qwen3-8B}"
: "${BASE_REVISION:?укажи BASE_REVISION (commit) в env.sh}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-4096}"   # 20 пассажей ≈ 1.7k токенов промпта + ответ
SERVED_NAME="${SERVED_NAME:-base}"

cd "$HOME/llm-work/envs/serve"
exec uv run --frozen vllm serve "$BASE_MODEL" \
  --revision "$BASE_REVISION" --tokenizer-revision "$BASE_REVISION" \
  --served-model-name "$SERVED_NAME" \
  --max-model-len "$MAX_MODEL_LEN" --gpu-memory-utilization 0.85 \
  --host 127.0.0.1 --port 8000
