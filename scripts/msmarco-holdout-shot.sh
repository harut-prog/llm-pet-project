#!/usr/bin/env bash
# Zero-shot Qwen3-8B на holdout dev (301-600). Протокол зафиксирован ДО прогона:
#   - промпт из файла (не меняем), temperature 0, max_tokens 2048
#   - парсер: --repair-partial (правило из prompt_format.parse_partial)
#   - предел ожидания ответа 8 с, 6 воркеров
#   - fallback = BM25 identity (dump готов заранее)
set -uo pipefail
export PATH="$HOME/.local/bin:$PATH"
MIRROR="https://mirrors.aliyun.com/pypi/simple/"
export UV_DEFAULT_INDEX="$MIRROR"
export HF_HOME="$HOME/.cache/huggingface"

if ! command -v pip3 >/dev/null 2>&1; then
  # apt может держать unattended-upgrades: ждём освобождения блокировки до 5 минут
  n=0
  while [ "$n" -lt 60 ]; do
    if ! fuser /var/lib/dpkg/lock-frontend >/dev/null 2>&1; then break; fi
    echo "ждём dpkg lock ($n)"
    sleep 5
    n=$((n + 1))
  done
  apt-get update -y >/dev/null 2>&1 || true
  DEBIAN_FRONTEND=noninteractive apt-get install -y python3-pip \
    || (sleep 20 && DEBIAN_FRONTEND=noninteractive apt-get install -y python3-pip) || true
fi
command -v uv >/dev/null 2>&1 || pip3 install --user --break-system-packages uv -i "$MIRROR"
uv --version || { echo UV_FAIL; exit 1; }

mkdir -p "$HOME/llm-work/envs"
cd "$HOME/llm-work/envs" || exit 1
[ -d serve ] || uv init --bare --python 3.12 serve
cd serve || exit 1
uv add vllm hf_transfer 2>&1 | tail -2
uv sync --frozen 2>&1 | tail -1 || true

export HF_HUB_ENABLE_HF_TRANSFER=1
uv run --frozen python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-8B')" \
  || { echo MODEL_FAIL; exit 1; }
REV=$(uv run --frozen python -c "from huggingface_hub import HfApi; print(HfApi().model_info('Qwen/Qwen3-8B').sha)")
echo "MODEL-OK $REV"

nohup uv run --frozen vllm serve Qwen/Qwen3-8B --revision "$REV" --tokenizer-revision "$REV" \
  --served-model-name base --max-model-len 4096 --gpu-memory-utilization 0.85 \
  --host 127.0.0.1 --port 8000 > "$HOME/llm-work/serve.log" 2>&1 &
n=0
while [ "$n" -lt 90 ]; do
  curl -sf http://127.0.0.1:8000/v1/models > /dev/null 2>&1 && break
  sleep 10
  n=$((n + 1))
done
curl -sf http://127.0.0.1:8000/v1/models > /dev/null 2>&1 || { echo VLLM_FAIL; tail -c 900 "$HOME/llm-work/serve.log"; exit 1; }
echo VLLM-READY

PY="$HOME/llm-work/envs/serve/.venv/bin/python"
cd /root || exit 1
PYTHONPATH=/root $PY -m llmproject.llm_eval /root/holdout-short20.jsonl \
  --base-url http://127.0.0.1:8000/v1 --model base --workers 6 \
  --timeout-s 8 --repair-partial --dump-ranks --out /root/preds-holdout-zeroshot.jsonl \
  --fallback-dump /root/preds-holdout-identity.jsonl 2>&1 | tail -20

echo HOLDOUT-SHOT-DONE
