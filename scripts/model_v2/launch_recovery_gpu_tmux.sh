#!/usr/bin/env bash
set -euo pipefail

PHASE=${1:?Usage: launch_recovery_gpu_tmux.sh <state|delta> <gpu_csv> [full|smoke]}
GPU_CSV=${2:?Provide physical GPU IDs, for example 2,4,5,6,7}
PROFILE=${3:-full}

if [[ "${PHASE}" != "state" && "${PHASE}" != "delta" ]]; then
  echo "Phase must be state or delta" >&2
  exit 2
fi
if [[ "${PROFILE}" != "full" && "${PROFILE}" != "smoke" ]]; then
  echo "Profile must be full or smoke" >&2
  exit 2
fi
if [[ -z "${ARTIFACT_ROOT:-}" ]]; then
  echo "ARTIFACT_ROOT must be set" >&2
  exit 2
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CONFIG=${REPO_ROOT}/configs/model_v2_recovery_issue6.yaml
SESSION=model_v2_recovery_${PROFILE}_${PHASE}
IFS=',' read -r -a GPUS <<< "${GPU_CSV}"
SHARD_COUNT=${#GPUS[@]}

if tmux has-session -t "${SESSION}" 2>/dev/null; then
  echo "tmux session already exists: ${SESSION}" >&2
  exit 2
fi

JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES='' \
  uv run --no-sync python -m reversal_llm.model_v2.recovery \
  prepare "${CONFIG}" --profile "${PROFILE}"

for SHARD_INDEX in "${!GPUS[@]}"; do
  GPU=${GPUS[${SHARD_INDEX}]}
  WINDOW=gpu${GPU}
  COMMAND="cd '${REPO_ROOT}' && \
export ARTIFACT_ROOT='${ARTIFACT_ROOT}' && \
export CUDA_DEVICE_ORDER=PCI_BUS_ID && \
export CUDA_VISIBLE_DEVICES='${GPU}' && \
export XLA_PYTHON_CLIENT_PREALLOCATE=false && \
uv run --no-sync python -m reversal_llm.model_v2.recovery run '${CONFIG}' \
--phase '${PHASE}' --profile '${PROFILE}' --shard-index '${SHARD_INDEX}' \
--shard-count '${SHARD_COUNT}'; exec bash"
  if [[ "${SHARD_INDEX}" -eq 0 ]]; then
    tmux new-session -d -s "${SESSION}" -n "${WINDOW}" "bash -lc \"${COMMAND}\""
  else
    tmux new-window -t "${SESSION}" -n "${WINDOW}" "bash -lc \"${COMMAND}\""
  fi
done

echo "Started ${SESSION} across physical GPUs ${GPU_CSV}."
echo "Attach with: tmux attach -t ${SESSION}"
