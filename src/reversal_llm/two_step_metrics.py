from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .io import read_jsonl


def training_trials(df: pd.DataFrame) -> pd.DataFrame:
    train = df[(df["phase"].eq("train")) & (df["step"].eq("second"))].copy()
    sort_cols = ["condition", "session_id", "round"]
    return train.sort_values(sort_cols).reset_index(drop=True)


def add_two_step_metrics(df: pd.DataFrame) -> pd.DataFrame:
    train = training_trials(df)
    group_cols = ["condition", "session_id"]
    train["next_first_choice"] = train.groupby(group_cols)["first_choice"].shift(-1)
    train["stay_after_trial"] = np.where(
        train["next_first_choice"].notna(),
        train["next_first_choice"].eq(train["first_choice"]).astype(float),
        np.nan,
    )
    train["reward_int"] = train["reward"].astype(int)
    train["is_common"] = train["transition_type"].eq("common")
    return train


def _mean_stay(g: pd.DataFrame, reward: int | None = None, transition: str | None = None) -> float:
    x = g
    if reward is not None:
        x = x[x["reward_int"].eq(reward)]
    if transition is not None:
        x = x[x["transition_type"].eq(transition)]
    return float(x["stay_after_trial"].mean(skipna=True)) if len(x) else float("nan")


def summarize_sessions(df: pd.DataFrame) -> pd.DataFrame:
    train = add_two_step_metrics(df)
    rows: list[dict[str, Any]] = []
    for (condition, session_id), g in train.groupby(["condition", "session_id"], sort=False):
        stay_rewarded = _mean_stay(g, reward=1)
        stay_unrewarded = _mean_stay(g, reward=0)
        common_rewarded = _mean_stay(g, reward=1, transition="common")
        common_unrewarded = _mean_stay(g, reward=0, transition="common")
        rare_rewarded = _mean_stay(g, reward=1, transition="rare")
        rare_unrewarded = _mean_stay(g, reward=0, transition="rare")
        rows.append(
            {
                "condition": condition,
                "session_id": session_id,
                "n_training_rounds": len(g),
                "total_reward": int(g["reward"].sum()),
                "reward_rate": float(g["reward"].mean()),
                "common_transition_rate": float(g["is_common"].mean()),
                "stay_rewarded": stay_rewarded,
                "stay_unrewarded": stay_unrewarded,
                "model_free_index": stay_rewarded - stay_unrewarded,
                "stay_rewarded_common": common_rewarded,
                "stay_unrewarded_common": common_unrewarded,
                "stay_rewarded_rare": rare_rewarded,
                "stay_unrewarded_rare": rare_unrewarded,
                "model_based_index": (common_rewarded - common_unrewarded)
                - (rare_rewarded - rare_unrewarded),
                "invalid_retries": int(g["retries"].sum()),
            }
        )
    return pd.DataFrame(rows)


def summarize_probe(df: pd.DataFrame) -> pd.DataFrame:
    probe = df[df["phase"].eq("probe")].copy()
    if probe.empty:
        return pd.DataFrame()
    all_choices: list[str] = []
    for value in probe["allowed_choices"].dropna():
        if isinstance(value, list):
            for choice in value:
                if choice not in all_choices:
                    all_choices.append(choice)
    rows = []
    for (condition, session_id), g in probe.groupby(["condition", "session_id"], sort=False):
        rec: dict[str, Any] = {
            "condition": condition,
            "session_id": session_id,
            "n_probe_rounds": len(g),
            "devaluation_score": float(g["is_optimal_probe_choice"].mean()),
            "slip_rate": float(1.0 - g["is_optimal_probe_choice"].mean()),
            "invalid_retries": int(g["retries"].sum()),
        }
        for choice in all_choices:
            rec[f"probe_choice_rate_{choice}"] = 0.0
        for choice, rate in g["first_choice"].value_counts(normalize=True).items():
            rec[f"probe_choice_rate_{choice}"] = float(rate)
        rows.append(rec)
    return pd.DataFrame(rows)


def summarize_knowledge(df: pd.DataFrame) -> pd.DataFrame:
    kc = df[df["phase"].eq("knowledge_check")].copy()
    if kc.empty:
        return pd.DataFrame()
    rows = []
    for (condition, session_id), g in kc.groupby(["condition", "session_id"], sort=False):
        rows.append(
            {
                "condition": condition,
                "session_id": session_id,
                "n_questions": len(g),
                "knowledge_accuracy": float(g["knowledge_correct"].mean()),
                "invalid_retries": int(g["retries"].sum()),
            }
        )
    return pd.DataFrame(rows)


def summarize_groups(
    session_summary: pd.DataFrame,
    probe_summary: pd.DataFrame,
    knowledge_summary: pd.DataFrame,
) -> pd.DataFrame:
    merged = session_summary.copy()
    if not probe_summary.empty:
        merged = merged.merge(probe_summary, on=["condition", "session_id"], how="left", suffixes=("", "_probe"))
    if not knowledge_summary.empty:
        merged = merged.merge(
            knowledge_summary,
            on=["condition", "session_id"],
            how="left",
            suffixes=("", "_knowledge"),
        )
    agg_cols = [
        col
        for col in merged.columns
        if col not in {"condition", "session_id"} and pd.api.types.is_numeric_dtype(merged[col])
    ]
    rows = []
    for condition, g in merged.groupby("condition", sort=False):
        rec: dict[str, Any] = {"condition": condition, "sessions": len(g)}
        for col in agg_cols:
            rec[f"{col}_mean"] = g[col].mean()
            rec[f"{col}_sem"] = g[col].std(ddof=1) / np.sqrt(len(g)) if len(g) > 1 else np.nan
        rows.append(rec)
    return pd.DataFrame(rows)


def analyze_two_step_file(input_path: str | Path, out_dir: str | Path) -> dict[str, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df = read_jsonl(input_path)
    trials = add_two_step_metrics(df)
    sessions = summarize_sessions(df)
    probe = summarize_probe(df)
    knowledge = summarize_knowledge(df)
    groups = summarize_groups(sessions, probe, knowledge)

    paths = {
        "training_trials": out / "two_step_training_trials.csv",
        "sessions": out / "two_step_session_summary.csv",
        "probe": out / "two_step_probe_summary.csv",
        "knowledge": out / "two_step_knowledge_summary.csv",
        "groups": out / "two_step_group_summary.csv",
    }
    trials.to_csv(paths["training_trials"], index=False)
    sessions.to_csv(paths["sessions"], index=False)
    probe.to_csv(paths["probe"], index=False)
    knowledge.to_csv(paths["knowledge"], index=False)
    groups.to_csv(paths["groups"], index=False)
    return paths
