"""Adapters from reversal-LLM two-step JSONL logs to MoA-HMM trial tables."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


CHOICE_MAP = {"KIP": 1, "LUM": 2}
OUTCOME_MAP = {"RED": 1, "BLUE": 2}


def _opposite(binary_one_based: int) -> int:
    if binary_one_based == 1:
        return 2
    if binary_one_based == 2:
        return 1
    raise ValueError(f"Expected one-based binary code 1/2, got {binary_one_based!r}")


def _read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with Path(path).open() as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_no}") from exc
    return records


def _complete_train_second_rows(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for record in records:
        if record.get("phase") != "train" or record.get("step") != "second":
            continue
        if record.get("first_choice") not in CHOICE_MAP:
            continue
        if record.get("state_reached") not in OUTCOME_MAP:
            continue
        if record.get("transition_type") not in {"common", "rare"}:
            continue
        if record.get("reward") not in {0, 1}:
            continue
        rows.append(record)
    return rows


def jsonl_to_moa_trial_table(
    jsonl_path: str | Path,
    *,
    model: str,
    condition: str,
    p_congruent: float = 0.7,
) -> pd.DataFrame:
    """Return one MoA-HMM-compatible row per complete training trial.

    The output uses the field names expected by the Julia `TwoStepData` struct.
    The source JSONL is read-only and never modified.
    """

    records = _read_jsonl(jsonl_path)
    rows = _complete_train_second_rows(records)
    rows = sorted(rows, key=lambda r: (int(r["session_id"]), int(r["round"])))

    out_rows: list[dict[str, Any]] = []
    prev_session = object()
    for idx, record in enumerate(rows, start=1):
        session_id = int(record["session_id"])
        round_i = int(record["round"])
        choice = CHOICE_MAP[record["first_choice"]]
        outcome = OUTCOME_MAP[record["state_reached"]]
        reward = 1 if int(record["reward"]) == 1 else -1
        is_new_session = session_id != prev_session
        prev_session = session_id

        out_rows.append(
            {
                "trial_index": idx,
                "model": model,
                "condition": condition,
                "session_id": session_id,
                "round": round_i,
                "choices": choice,
                "nonchoices": _opposite(choice),
                "outcomes": outcome,
                "nonoutcomes": _opposite(outcome),
                "rewards": reward,
                "trans_commons": record["transition_type"] == "common",
                "new_sess": is_new_session,
                "new_sess_free": is_new_session,
                "forced": False,
                "p_congruent": float(p_congruent),
                "leftprobs": False,
                "step1_times": float(idx),
                "step2_times": float(idx),
                "choice_times": float(idx),
                "outcome_times": float(idx),
                "source_jsonl": str(jsonl_path),
            }
        )

    return pd.DataFrame(out_rows)


def summarize_moa_trial_table(
    table: pd.DataFrame,
    *,
    model: str,
    condition: str,
    source_jsonl: str | Path,
) -> dict[str, Any]:
    """Summarize converted rows for quick integrity checks."""

    if table.empty:
        n_sessions = 0
    else:
        n_sessions = int(table["session_id"].nunique())
    n_trials = int(len(table))
    n_common = int(table["trans_commons"].sum()) if n_trials else 0
    n_reward = int((table["rewards"] == 1).sum()) if n_trials else 0
    return {
        "model": model,
        "condition": condition,
        "source_jsonl": str(source_jsonl),
        "n_trials": n_trials,
        "n_sessions": n_sessions,
        "n_reward": n_reward,
        "n_omission": int(n_trials - n_reward),
        "n_common": n_common,
        "n_rare": int(n_trials - n_common),
        "choice_1_n": int((table["choices"] == 1).sum()) if n_trials else 0,
        "choice_2_n": int((table["choices"] == 2).sum()) if n_trials else 0,
        "outcome_1_n": int((table["outcomes"] == 1).sum()) if n_trials else 0,
        "outcome_2_n": int((table["outcomes"] == 2).sum()) if n_trials else 0,
    }


def convert_jsonl_to_moa_tables(
    jsonl_path: str | Path,
    *,
    model: str,
    condition: str,
    out_dir: str | Path | None = None,
    stem: str | None = None,
    p_congruent: float = 0.7,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Convert a JSONL log to a MoA-HMM trial table and optional CSV outputs."""

    table = jsonl_to_moa_trial_table(
        jsonl_path,
        model=model,
        condition=condition,
        p_congruent=p_congruent,
    )
    summary = summarize_moa_trial_table(
        table,
        model=model,
        condition=condition,
        source_jsonl=jsonl_path,
    )

    if out_dir is not None:
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        file_stem = stem or Path(jsonl_path).stem
        csv_path = out_path / f"{file_stem}_moa_twostep_trials.csv"
        summary_path = out_path / f"{file_stem}_moa_twostep_summary.csv"
        table.to_csv(csv_path, index=False)
        summary = {**summary, "csv_path": str(csv_path), "summary_path": str(summary_path)}
        pd.DataFrame([summary]).to_csv(summary_path, index=False)

    return table, summary
