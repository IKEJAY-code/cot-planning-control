#!/usr/bin/env bash
# Launch the frozen v5 175-layer planning-representation probe run across GPUs.
set -euo pipefail

: "${ARTIFACT_ROOT:?Set ARTIFACT_ROOT to the external project artifact root}"
: "${PLANNING_REPRESENTATION_RUN_ID:?Set PLANNING_REPRESENTATION_RUN_ID to a versioned run ID}"

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-4,5,6,7}"
export PLANNING_REPRESENTATION_NUMERIC_THREADS="${PLANNING_REPRESENTATION_NUMERIC_THREADS:-14}"
export OMP_NUM_THREADS="${PLANNING_REPRESENTATION_NUMERIC_THREADS}"
export MKL_NUM_THREADS="${PLANNING_REPRESENTATION_NUMERIC_THREADS}"
export OPENBLAS_NUM_THREADS="${PLANNING_REPRESENTATION_NUMERIC_THREADS}"
export NUMEXPR_NUM_THREADS="${PLANNING_REPRESENTATION_NUMERIC_THREADS}"

exec uv run model-v2-planning-representation launch \
  configs/model_v2_planning_representation_v5_gpu4567.yaml \
  --gpus "${CUDA_VISIBLE_DEVICES}" \
  --run-id "${PLANNING_REPRESENTATION_RUN_ID}"
