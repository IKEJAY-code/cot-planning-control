#!/usr/bin/env bash
# Serve Qwen3.5-35B-A3B (native BF16 MoE) for the No-CoT condition via vLLM.
# --default-chat-template-kwargs disables thinking at the server level to avoid
# vLLM issue #35574 (where per-request enable_thinking=false is ignored).
set -euo pipefail

export CUDA_DEVICE_ORDER="${CUDA_DEVICE_ORDER:-PCI_BUS_ID}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"

MODEL_PATH="${MODEL_PATH:-Qwen/Qwen3.5-35B-A3B}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8005}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-qwen3.5-35b-a3b}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"
TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-2}"
EXTRA_VLLM_ARGS="${EXTRA_VLLM_ARGS:-}"

exec vllm serve "${MODEL_PATH}" \
  --served-model-name "${SERVED_MODEL_NAME}" \
  --host "${HOST}" \
  --port "${PORT}" \
  --tensor-parallel-size "${TENSOR_PARALLEL_SIZE}" \
  --max-model-len "${MAX_MODEL_LEN}" \
  --reasoning-parser qwen3 \
  --default-chat-template-kwargs '{"enable_thinking": false}' \
  ${EXTRA_VLLM_ARGS}
