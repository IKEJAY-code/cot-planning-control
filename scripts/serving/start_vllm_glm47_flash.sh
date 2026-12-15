#!/usr/bin/env bash
# Serve GLM-4.7-Flash (native BF16, Glm4MoeLiteForCausalLM 30B-A3B MoE) via vLLM.
# --reasoning-parser glm45 separates <think>...</think> into reasoning_content.
set -euo pipefail

export CUDA_DEVICE_ORDER="${CUDA_DEVICE_ORDER:-PCI_BUS_ID}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"

MODEL_PATH="${MODEL_PATH:-zai-org/GLM-4.7-Flash}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8002}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-glm-4.7-flash}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"
TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-2}"
EXTRA_VLLM_ARGS="${EXTRA_VLLM_ARGS:-}"

exec vllm serve "${MODEL_PATH}" \
  --served-model-name "${SERVED_MODEL_NAME}" \
  --host "${HOST}" \
  --port "${PORT}" \
  --max-model-len "${MAX_MODEL_LEN}" \
  --tensor-parallel-size "${TENSOR_PARALLEL_SIZE}" \
  --reasoning-parser glm45 \
  ${EXTRA_VLLM_ARGS}
