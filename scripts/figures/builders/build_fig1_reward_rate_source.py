"""Build Figure 1 empirical reward-rate trajectories from frozen behavior.

Issue #28.  The adapter stores reward as +1/-1; this builder converts it to
the literal binary outcome before aggregating across all 50 sessions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


MODEL_SPECS = (
    ("qwen3_14b", "Qwen3-14B", "#3274A1"),
    ("gemma4_12b", "Gemma4-12B", "#E1812C"),
    ("glm47_flash", "GLM-4.7-Flash", "#3A923A"),
    ("qwen35_35b_a3b", "Qwen3.5-35B-A3B", "#8E5BB7"),
)
CONDITIONS = ("nocot", "cot")
INPUT_CONDITION_LABELS = {"nocot": "NoCoT", "cot": "CoT"}
N_SESSIONS = 50
N_TRIALS = 250
SMOOTHING_WINDOW = 11


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def input_path(baseline_root: Path, model_key: str, condition: str) -> Path:
    return (
        baseline_root
        / "model_inputs"
        / "moa_adapter"
        / f"{model_key}_v1"
        / f"{model_key}_{condition}_moa_twostep_trials.csv"
    )


def load_cell(path: Path, model_key: str, model_label: str, condition: str) -> pd.DataFrame:
    frame = pd.read_csv(path, usecols=["model", "condition", "session_id", "round", "rewards"])
    expected_rows = N_SESSIONS * N_TRIALS
    if len(frame) != expected_rows:
        raise ValueError(f"{path}: expected {expected_rows} rows, got {len(frame)}")
    if frame.duplicated(["session_id", "round"]).any():
        raise ValueError(f"{path}: duplicate session/trial keys")
    expected_index = pd.MultiIndex.from_product(
        [range(N_SESSIONS), range(1, N_TRIALS + 1)], names=["session_id", "round"]
    )
    observed_index = pd.MultiIndex.from_frame(frame[["session_id", "round"]])
    if not observed_index.sort_values().equals(expected_index):
        raise ValueError(f"{path}: incomplete session/trial topology")
    if set(frame["rewards"].unique()) != {-1, 1}:
        raise ValueError(f"{path}: expected signed reward coding -1/+1")
    if set(frame["model"].unique()) != {model_label}:
        raise ValueError(f"{path}: model label mismatch")
    if set(frame["condition"].unique()) != {INPUT_CONDITION_LABELS[condition]}:
        raise ValueError(f"{path}: condition label mismatch")

    frame = frame.rename(columns={"round": "trial", "rewards": "reward_signed"})
    frame["reward"] = ((frame["reward_signed"] + 1) / 2).astype(int)
    frame["model_key"] = model_key
    frame["model_label"] = model_label
    frame["condition"] = condition
    return frame


def aggregate_cell(frame: pd.DataFrame, model_color: str) -> pd.DataFrame:
    result = (
        frame.groupby("trial", as_index=False)
        .agg(
            reward_probability=("reward", "mean"),
            n_sessions=("reward", "size"),
            n_reward=("reward", "sum"),
        )
        .sort_values("trial")
    )
    if not (result["n_sessions"] == N_SESSIONS).all():
        raise AssertionError("A trial-level reward mean did not use all 50 sessions")
    result["reward_probability_smoothed"] = result["reward_probability"].rolling(
        SMOOTHING_WINDOW, center=True, min_periods=1
    ).mean()
    first = frame.iloc[0]
    result.insert(0, "model_key", first["model_key"])
    result.insert(1, "model_label", first["model_label"])
    result.insert(2, "model_color", model_color)
    result.insert(3, "condition", first["condition"])
    result["smoothing_window_trials"] = SMOOTHING_WINDOW
    return result


def main() -> None:
    args = parse_args()
    baseline_root = args.baseline_root.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    summaries: list[pd.DataFrame] = []
    input_files: dict[str, str] = {}
    cell_checks: list[dict[str, object]] = []
    for model_key, model_label, model_color in MODEL_SPECS:
        for condition in CONDITIONS:
            path = input_path(baseline_root, model_key, condition)
            cell = load_cell(path, model_key, model_label, condition)
            summaries.append(aggregate_cell(cell, model_color))
            input_files[f"{model_key}_{condition}"] = sha256(path)
            cell_checks.append(
                {
                    "model_key": model_key,
                    "condition": condition,
                    "n_sessions": int(cell["session_id"].nunique()),
                    "n_trials": int(len(cell)),
                    "n_reward": int(cell["reward"].sum()),
                    "overall_reward_probability": float(cell["reward"].mean()),
                }
            )

    summary = pd.concat(summaries, ignore_index=True)
    if len(summary) != len(MODEL_SPECS) * len(CONDITIONS) * N_TRIALS:
        raise AssertionError("Unexpected Figure 1 reward-rate source row count")
    if not np.isfinite(summary.select_dtypes(include=[np.number])).all().all():
        raise AssertionError("Non-finite value in reward-rate source")

    source_path = output_dir / "reward_rate_by_model_condition_trial.csv"
    summary.to_csv(source_path, index=False, float_format="%.17g")
    validation = {
        "status": "pass",
        "dependent_variable": "binary reward, converted from adapter -1/+1 coding to 0/1",
        "aggregation": "mean across 50 sessions within model, condition and trial",
        "display_smoothing": f"centered {SMOOTHING_WINDOW}-trial moving mean; edge windows truncate",
        "n_source_rows": int(len(summary)),
        "expected_source_rows": len(MODEL_SPECS) * len(CONDITIONS) * N_TRIALS,
        "cells": cell_checks,
        "input_sha256": input_files,
        "output_sha256": sha256(source_path),
    }
    (output_dir / "reward_rate_validation.json").write_text(
        json.dumps(validation, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
