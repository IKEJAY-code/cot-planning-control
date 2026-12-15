# Project record

## Scope

This repository studies how chain-of-thought changes first-stage choice policy
in a two-step task. The current evidence stack contains behavioural Daw
contrasts, a Mixture-of-Agents HMM, fixed-parameter sensitivity analyses and
choice-controlled activation probes.

## Baseline snapshot

The imported baseline is the code and current manuscript state from the legacy
`reversal-llm-qwen3` workspace on 2026-08-30.

The legacy workspace is not a valid Git history and contains approximately
1.6 TB of checkpoints, neuroimaging data, activations, raw outputs and scratch
work. It is retained as read-only provenance during migration. This repository
contains only the sanitized, reviewable portion.

## Current scientific framing

The current claim is deliberately limited: CoT increases reward-sensitive and
planning-like behavioural signatures, while fitted policy regimes and linear
decoding do not support MBr as the dominant computation. The MoA-HMM states are
behavioural policy regimes, not direct measurements of internal cognitive
states.

See `docs/claims/CLAIMS.md` for claim status and evidence boundaries.

## Models and conditions

Primary model families in the current baseline:

- Qwen3-14B;
- Gemma4-12B;
- GLM-4.7-Flash;
- Qwen3.5-35B-A3B.

Each primary experiment uses independently generated CoT and NoCoT sessions.
Exact checkpoint/backend details must be entered in experiment ledgers before
new results are frozen.

## Large artifact boundary

Raw JSONL, fitted arrays, checkpoints, activations and neuroimaging data remain
outside Git. New analyses must reference them through
`artifacts/manifests/<artifact-id>.yaml` and record checksums. A local absolute
path is never the artifact identity.

The immutable model-revision inputs are registered as `baseline-v1` and
resolved locally through `ARTIFACT_ROOT`. See ADR 0002 and
`artifacts/manifests/baseline-v1.yaml`.

## Next milestone

The next milestone is `model-v2`: specify, implement and validate a major model
revision without overwriting the paper baseline. The revision begins with a
design document supplied through its GitHub issue and worktree.
