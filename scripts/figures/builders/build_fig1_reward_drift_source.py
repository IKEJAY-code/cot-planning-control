"""Build the compact Figure 1 reward-drift source tables.

Issue #28.  The reward schedule is an environment quantity, not an LLM
quantity.  A single matched schedule is therefore generated once and mapped
to the four equal-status model panels without duplicating numerical values.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from reversal_llm.two_step_env import TwoStepEnv


MODEL_SPECS = (
    (
        "qwen3_14b",
        "Qwen3-14B",
        "#3274A1",
        "configs/two_step_devaluation_qwen3_14b_cot_drift_aware_50s.yaml",
    ),
    (
        "gemma4_12b",
        "Gemma4-12B",
        "#E1812C",
        "configs/two_step_devaluation_gemma4_12b_cot_50s.yaml",
    ),
    (
        "glm47_flash",
        "GLM-4.7-Flash",
        "#3A923A",
        "configs/two_step_devaluation_glm47_flash_cot_50s.yaml",
    ),
    (
        "qwen35_35b_a3b",
        "Qwen3.5-35B-A3B",
        "#8E5BB7",
        "configs/two_step_devaluation_qwen35_35b_cot_50s.yaml",
    ),
)

CONDITIONS = ("cot", "nocot")
GLOBAL_SESSION_INDEX = 1
N_TRIALS = 250
MATCH_TOLERANCE = 1e-12


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--baseline-root",
        type=Path,
        help="Optional local baseline-v1 root for raw-record validation.",
    )
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_task_specs(repo_root: Path) -> tuple[dict[str, Any], list[dict[str, str]]]:
    canonical: dict[str, Any] | None = None
    mappings: list[dict[str, str]] = []
    fields = (
        "first_actions",
        "states",
        "second_actions",
        "transition_probs",
        "reward_probs",
        "reward_drift_sigma",
        "reward_drift_bounds",
        "seed",
        "training_rounds",
        "random_explore_rounds",
    )
    for model_key, model_label, color, relative_config in MODEL_SPECS:
        config_path = repo_root / relative_config
        payload = yaml.safe_load(config_path.read_text())
        task = {field: payload["two_step"][field] for field in fields}
        if canonical is None:
            canonical = task
        elif task != canonical:
            raise ValueError(f"Reward-environment mismatch in {relative_config}")
        mappings.append(
            {
                "panel_order": str(len(mappings) + 1),
                "model_key": model_key,
                "model_label": model_label,
                "model_color": color,
                "source_config": relative_config,
                "source_config_sha256": sha256(config_path),
            }
        )
    assert canonical is not None
    if canonical["training_rounds"] != N_TRIALS:
        raise ValueError(f"Expected {N_TRIALS} trials, got {canonical['training_rounds']}")
    if canonical["random_explore_rounds"] != 0:
        raise ValueError("Figure 1 schedule requires zero random-exploration trials")
    return canonical, mappings


def generate_schedule(task: dict[str, Any]) -> pd.DataFrame:
    environment_seed = int(task["seed"]) + GLOBAL_SESSION_INDEX
    env = TwoStepEnv(
        first_actions=list(task["first_actions"]),
        states=list(task["states"]),
        second_actions={key: list(value) for key, value in task["second_actions"].items()},
        transition_probs=task["transition_probs"],
        reward_probs=task["reward_probs"],
        devalued_state=str(task["states"][0]),
        seed=environment_seed,
        reward_drift_sigma=float(task["reward_drift_sigma"]),
        reward_drift_bounds=tuple(task["reward_drift_bounds"]),
    )
    option_order = list(task["reward_probs"])
    rows: list[dict[str, Any]] = []
    for trial in range(1, N_TRIALS + 1):
        for option in option_order:
            rows.append(
                {
                    "global_session_index": GLOBAL_SESSION_INDEX,
                    "environment_seed": environment_seed,
                    "trial": trial,
                    "option": option,
                    "reward_probability": float(env.reward_probs[option]),
                }
            )

        # The production runner consumes one environment transition draw and
        # one outcome draw before the four drift draws on every trial.  Their
        # realized choices change outcomes but not the random-number count, so
        # fixed valid dummy choices reproduce the choice-independent schedule.
        env.transition(task["first_actions"][0])
        env.reward(option_order[0])
        env.drift_rewards()

    frame = pd.DataFrame(rows)
    lower, upper = map(float, task["reward_drift_bounds"])
    if len(frame) != N_TRIALS * len(option_order):
        raise AssertionError("Unexpected reward-schedule row count")
    if not frame["reward_probability"].between(lower, upper).all():
        raise AssertionError("Reward probability escaped reflecting bounds")
    return frame


def validate_against_raw(
    schedule: pd.DataFrame,
    baseline_root: Path,
) -> dict[str, Any]:
    lookup = {
        (int(row.trial), str(row.option)): float(row.reward_probability)
        for row in schedule.itertuples(index=False)
    }
    reports: list[dict[str, Any]] = []
    for condition in CONDITIONS:
        for model_key, _, _, _ in MODEL_SPECS:
            path = baseline_root / "behavior" / condition / f"{model_key}.jsonl"
            if not path.is_file():
                raise FileNotFoundError(path)
            seen: dict[int, dict[str, Any]] = {}
            with path.open("rb") as handle:
                for raw_line in handle:
                    if b'"global_session_index": 1' not in raw_line:
                        continue
                    record = json.loads(raw_line)
                    if record.get("global_session_index") != GLOBAL_SESSION_INDEX:
                        continue
                    if record.get("step") != "second":
                        continue
                    trial = int(record["round"])
                    if trial in seen:
                        raise AssertionError(f"Duplicate trial {trial} in {path}")
                    seen[trial] = record
            if sorted(seen) != list(range(1, N_TRIALS + 1)):
                raise AssertionError(f"Incomplete representative session in {path}")
            errors = [
                abs(float(record["reward_prob"]) - lookup[(trial, record["second_choice"])])
                for trial, record in sorted(seen.items())
            ]
            seeds = {int(record["seed"]) for record in seen.values()}
            if seeds != {int(schedule["environment_seed"].iloc[0])}:
                raise AssertionError(f"Environment seed mismatch in {path}: {seeds}")
            max_error = max(errors)
            if max_error > MATCH_TOLERANCE:
                raise AssertionError(f"Reward schedule mismatch in {path}: {max_error:.3g}")
            reports.append(
                {
                    "model_key": model_key,
                    "condition": condition,
                    "n_stage2_trials": len(seen),
                    "environment_seed": next(iter(seeds)),
                    "max_absolute_probability_error": max_error,
                }
            )
    return {
        "status": "pass",
        "tolerance": MATCH_TOLERANCE,
        "n_cells": len(reports),
        "n_trials_per_cell": N_TRIALS,
        "cells": reports,
    }


def main() -> None:
    args = parse_args()
    repo_root = args.repo_root.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    task, mappings = load_task_specs(repo_root)
    schedule = generate_schedule(task)
    mapping = pd.DataFrame(mappings)
    mapping["global_session_index"] = GLOBAL_SESSION_INDEX
    mapping["environment_seed"] = int(schedule["environment_seed"].iloc[0])
    mapping["schedule_is_shared_across_models"] = True

    schedule_path = output_dir / "reward_schedule.csv"
    mapping_path = output_dir / "panel_model_mapping.csv"
    schedule.to_csv(schedule_path, index=False, float_format="%.17g")
    mapping.to_csv(mapping_path, index=False)

    validation: dict[str, Any] = {"status": "not_run", "reason": "--baseline-root omitted"}
    if args.baseline_root is not None:
        validation = validate_against_raw(schedule, args.baseline_root.resolve())
    validation_path = output_dir / "raw_schedule_validation.json"
    validation_path.write_text(json.dumps(validation, indent=2) + "\n")

    provenance = {
        "issue": 28,
        "quantity": "true pre-outcome reward probability for each Stage-2 option",
        "global_session_index": GLOBAL_SESSION_INDEX,
        "environment_seed": int(schedule["environment_seed"].iloc[0]),
        "n_trials": N_TRIALS,
        "options": list(task["reward_probs"]),
        "initial_reward_probabilities": task["reward_probs"],
        "reward_drift_sigma": float(task["reward_drift_sigma"]),
        "reward_drift_bounds": list(map(float, task["reward_drift_bounds"])),
        "schedule_is_shared_across_models_and_conditions": True,
        "environment_implementation": "src/reversal_llm/two_step_env.py",
        "environment_implementation_sha256": sha256(
            repo_root / "src/reversal_llm/two_step_env.py"
        ),
        "files": {
            schedule_path.name: sha256(schedule_path),
            mapping_path.name: sha256(mapping_path),
            validation_path.name: sha256(validation_path),
        },
        "raw_validation_status": validation["status"],
    }
    (output_dir / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")


if __name__ == "__main__":
    main()
