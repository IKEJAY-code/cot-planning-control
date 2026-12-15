#!/usr/bin/env bash
# Serve Qwen3-14B (native BF16) via vLLM OpenAI-compatible API.
set -euo pipefail

export CUDA_DEVICE_ORDER="${CUDA_DEVICE_ORDER:-PCI_BUS_ID}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

MODEL_PATH="${MODEL_PATH:-Qwen/Qwen3-14B}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-qwen3-14b}"
EXTRA_VLLM_ARGS="${EXTRA_VLLM_ARGS:-}"

exec vllm serve "${MODEL_PATH}" \
  --served-model-name "${SERVED_MODEL_NAME}" \
  --host "${HOST}" \
  --port "${PORT}" \
  ${EXTRA_VLLM_ARGS}
