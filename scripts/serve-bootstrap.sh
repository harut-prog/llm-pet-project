#!/usr/bin/env bash
# Урезанный bootstrap для оценки уже обученного адаптера: только vLLM, без train-окружения.
# Запуск: bash /root/serve-bootstrap.sh
set -uo pipefail
BASE_MODEL="Qwen/Qwen3-8B"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
PIP_INDEX="${PIP_INDEX:-https://mirrors.aliyun.com/pypi/simple/}"
export UV_DEFAULT_INDEX="${UV_DEFAULT_INDEX:-$PIP_INDEX}"
export PATH="$HOME/.local/bin:$PATH"

echo "== uv =="
if ! command -v pip3 >/dev/null 2>&1; then
  apt-get update -y >/dev/null 2>&1 || true
  DEBIAN_FRONTEND=noninteractive apt-get install -y python3-pip \
    || (sleep 25 && DEBIAN_FRONTEND=noninteractive apt-get install -y python3-pip) || true
fi
command -v uv >/dev/null 2>&1 || pip3 install --user --break-system-packages uv -i "$PIP_INDEX"
uv --version

echo "== окружение serving =="
mkdir -p "$HOME/llm-work/envs"
cd "$HOME/llm-work/envs" || exit 1
[ -d serve ] || uv init --bare --python 3.12 serve
cd serve || exit 1
uv add vllm hf_transfer
uv sync --frozen || true

echo "== модель =="
export HF_HUB_ENABLE_HF_TRANSFER=1
uv run --frozen python - <<'PY'
from huggingface_hub import HfApi, snapshot_download
print("commit:", HfApi().model_info("Qwen/Qwen3-8B").sha)
snapshot_download("Qwen/Qwen3-8B")
print("downloaded")
PY

REV=$(uv run --frozen python -c "from huggingface_hub import HfApi; print(HfApi().model_info('Qwen/Qwen3-8B').sha)")
cat > "$HOME/llm-work/env.sh" <<EOF
export BASE_MODEL="$BASE_MODEL"
export BASE_REVISION="$REV"
export MAX_LENGTH="8192"
export UV_DEFAULT_INDEX="$PIP_INDEX"
EOF
touch "$HOME/llm-work/SERVE_OK"
echo "READY $REV"
