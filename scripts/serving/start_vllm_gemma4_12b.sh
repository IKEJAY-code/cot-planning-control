#!/usr/bin/env bash
# Serve Gemma4-12B (native BF16, Gemma4UnifiedForConditionalGeneration) via vLLM.
# --reasoning-parser gemma4 routes <|channel>thought...<channel|> into reasoning_content.
set -euo pipefail

export CUDA_DEVICE_ORDER="${CUDA_DEVICE_ORDER:-PCI_BUS_ID}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

MODEL_PATH="${MODEL_PATH:-google/gemma-4-12b-it}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8001}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-gemma-4-12b-it}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"
EXTRA_VLLM_ARGS="${EXTRA_VLLM_ARGS:-}"

exec vllm serve "${MODEL_PATH}" \
  --served-model-name "${SERVED_MODEL_NAME}" \
  --host "${HOST}" \
  --port "${PORT}" \
  --max-model-len "${MAX_MODEL_LEN}" \
  --trust-remote-code \
  --reasoning-parser gemma4 \
  ${EXTRA_VLLM_ARGS}
