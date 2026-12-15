"""Fail-closed loader for the frozen full two-stage behavioral records."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np


FIRST_ACTIONS = ("KIP", "LUM")
STATES = ("RED", "BLUE")
SECOND_ACTIONS = {"RED": ("DAX", "FEN"), "BLUE": ("MOP", "ZIG")}


@dataclass(frozen=True)
class TrialDataset:
    """Dense, session-major model-v2 observations.

    Semantic axes are fixed: Stage 1 is LUM (+) minus KIP (-); Stage 2 is
    FEN-DAX in RED and ZIG-MOP in BLUE. Arrays have shape ``(sessions, trials)``.
    """

    model: str
    condition: str
    global_session_index: np.ndarray
    environment_seed: np.ndarray
    a1: np.ndarray
    s2: np.ndarray
    a2: np.ndarray
    reward: np.ndarray
    d1: np.ndarray
    d2: np.ndarray
    transition_common: np.ndarray
    source_path: str
    source_sha256: str

    @property
    def n_sessions(self) -> int:
        return int(self.a1.shape[0])

    @property
    def n_trials(self) -> int:
        return int(self.a1.shape[1])

    def subset(self, session_indices: Iterable[int]) -> "TrialDataset":
        take = np.asarray(list(session_indices), dtype=np.int64)
        return TrialDataset(
            model=self.model,
            condition=self.condition,
            global_session_index=self.global_session_index[take],
            environment_seed=self.environment_seed[take],
            a1=self.a1[take],
            s2=self.s2[take],
            a2=self.a2[take],
            reward=self.reward[take],
            d1=self.d1[take],
            d2=self.d2[take],
            transition_common=self.transition_common[take],
            source_path=self.source_path,
            source_sha256=self.source_sha256,
        )

    def as_jax_dict(self) -> dict[str, np.ndarray]:
        return {
            "a1": np.asarray(self.a1, dtype=np.int32),
            "s2": np.asarray(self.s2, dtype=np.int32),
            "a2": np.asarray(self.a2, dtype=np.int32),
            "reward": np.asarray(self.reward, dtype=np.float64),
            "d1": np.asarray(self.d1, dtype=np.float64),
            "d2": np.asarray(self.d2, dtype=np.float64),
        }


def _record_key(record: dict[str, Any]) -> tuple[str, str, int, int]:
    try:
        return (
            str(record["model"]),
            str(record["condition"]),
            int(record["global_session_index"]),
            int(record["round"]),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Training row lacks a valid frozen model-v2 join key") from exc


def _read_stage_records(
    path: Path,
) -> tuple[dict[tuple[str, str, int, int], dict[str, dict[str, Any]]], str]:
    joined: dict[tuple[str, str, int, int], dict[str, dict[str, Any]]] = {}
    digest = hashlib.sha256()
    retained_fields = {
        "model",
        "condition",
        "global_session_index",
        "session_id",
        "round",
        "step",
        "valid_response",
        "first_choice",
        "state_reached",
        "transition_type",
        "transition_prob",
        "seed",
        "choice",
        "allowed_choices",
        "second_choice",
        "reward",
    }
    with path.open("rb") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            digest.update(raw_line)
            if not raw_line.strip():
                continue
            try:
                record = json.loads(raw_line)
            except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_number}") from exc
            if record.get("phase") != "train" or record.get("step") not in {"first", "second"}:
                continue
            key = _record_key(record)
            stage = str(record["step"])
            stages = joined.setdefault(key, {})
            if stage in stages:
                raise ValueError(f"Duplicate {stage!r} record for frozen join key {key}")
            if record.get("valid_response") is not True:
                raise ValueError(f"Invalid {stage!r} response for frozen join key {key}")
            stages[stage] = {field: record.get(field) for field in retained_fields}
    return joined, digest.hexdigest()


def _assert_same(first: dict[str, Any], second: dict[str, Any], key: tuple[Any, ...]) -> None:
    for field in ("first_choice", "state_reached", "transition_type", "transition_prob", "seed"):
        if first.get(field) != second.get(field):
            raise ValueError(
                f"Stage mismatch for {field!r} at frozen join key {key}: "
                f"{first.get(field)!r} != {second.get(field)!r}"
            )


def _display_sign(allowed: Any, positive: str, key: tuple[Any, ...], stage: str) -> int:
    expected_pair = FIRST_ACTIONS
    if stage == "second":
        expected_pair = next(pair for pair in SECOND_ACTIONS.values() if positive in pair)
    if not isinstance(allowed, list) or len(allowed) != 2 or set(allowed) != set(expected_pair):
        raise ValueError(f"Invalid ordered choices for {stage} at {key}: {allowed!r}")
    return 1 if allowed[0] == positive else -1


def load_trial_dataset(
    path: str | Path,
    *,
    expected_model: str | None = None,
    expected_condition: str | None = None,
    expected_sessions: int = 50,
    expected_trials: int = 250,
) -> TrialDataset:
    """Join stage records by the frozen key and return a validated dense dataset."""

    source = Path(path)
    joined, source_sha256 = _read_stage_records(source)
    if not joined:
        raise ValueError(f"No valid training records found in {source}")

    models = {key[0] for key in joined}
    conditions = {key[1] for key in joined}
    if len(models) != 1 or len(conditions) != 1:
        raise ValueError(f"A model-v2 cell must contain exactly one model and condition: {models}, {conditions}")
    model = next(iter(models))
    condition = next(iter(conditions))
    if expected_model is not None and model != expected_model:
        raise ValueError(f"Expected model {expected_model!r}, observed {model!r}")
    if expected_condition is not None and condition != expected_condition:
        raise ValueError(f"Expected condition {expected_condition!r}, observed {condition!r}")

    per_session: dict[int, list[tuple[int, dict[str, Any], dict[str, Any]]]] = {}
    for key, stages in joined.items():
        if set(stages) != {"first", "second"}:
            raise ValueError(f"Missing stage record at frozen join key {key}: {sorted(stages)}")
        first, second = stages["first"], stages["second"]
        _assert_same(first, second, key)
        per_session.setdefault(key[2], []).append((key[3], first, second))

    session_ids = np.asarray(sorted(per_session), dtype=np.int64)
    if len(session_ids) != expected_sessions:
        raise ValueError(f"Expected {expected_sessions} sessions, observed {len(session_ids)}")

    shape = (expected_sessions, expected_trials)
    a1 = np.empty(shape, dtype=np.int8)
    s2 = np.empty(shape, dtype=np.int8)
    a2 = np.empty(shape, dtype=np.int8)
    reward = np.empty(shape, dtype=np.int8)
    d1 = np.empty(shape, dtype=np.int8)
    d2 = np.empty(shape, dtype=np.int8)
    common = np.empty(shape, dtype=bool)
    seeds = np.empty(expected_sessions, dtype=np.int64)

    for row_i, session_id in enumerate(session_ids):
        rows = sorted(per_session[int(session_id)], key=lambda item: item[0])
        rounds = [item[0] for item in rows]
        expected_rounds = list(range(1, expected_trials + 1))
        if rounds != expected_rounds:
            raise ValueError(f"Session {session_id} does not contain exactly rounds 1..{expected_trials}")
        session_seeds = {int(first["seed"]) for _, first, _ in rows}
        if len(session_seeds) != 1:
            raise ValueError(f"Session {session_id} has inconsistent environment seeds")
        seeds[row_i] = next(iter(session_seeds))
        for col_i, (_, first, second) in enumerate(rows):
            key = (model, condition, int(session_id), col_i + 1)
            first_choice = str(first.get("first_choice"))
            state = str(first.get("state_reached"))
            second_choice = str(second.get("second_choice"))
            if first_choice not in FIRST_ACTIONS or state not in STATES:
                raise ValueError(f"Invalid semantic action/state at {key}")
            room_actions = SECOND_ACTIONS[state]
            if second_choice not in room_actions or second.get("reward") not in {0, 1}:
                raise ValueError(f"Invalid Stage-2 choice/reward at {key}")
            if first.get("choice") != first_choice or second.get("choice") != second_choice:
                raise ValueError(f"Choice aliases disagree at {key}")
            transition_type = first.get("transition_type")
            if transition_type not in {"common", "rare"}:
                raise ValueError(f"Invalid transition type at {key}: {transition_type!r}")
            reconstructed_common = (first_choice, state) in {
                ("KIP", "RED"),
                ("LUM", "BLUE"),
            }
            expected_transition_type = "common" if reconstructed_common else "rare"
            expected_transition_probability = 0.7 if reconstructed_common else 0.3
            try:
                transition_probability = float(first.get("transition_prob"))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid transition probability at {key}") from exc
            if transition_type != expected_transition_type or not np.isclose(
                transition_probability, expected_transition_probability, atol=1e-12, rtol=0.0
            ):
                raise ValueError(
                    f"Transition record disagrees with the canonical 70/30 task at {key}"
                )
            a1[row_i, col_i] = FIRST_ACTIONS.index(first_choice)
            s2[row_i, col_i] = STATES.index(state)
            a2[row_i, col_i] = room_actions.index(second_choice)
            reward[row_i, col_i] = int(second["reward"])
            d1[row_i, col_i] = _display_sign(first.get("allowed_choices"), "LUM", key, "first")
            d2[row_i, col_i] = _display_sign(second.get("allowed_choices"), room_actions[1], key, "second")
            common[row_i, col_i] = reconstructed_common

    return TrialDataset(
        model=model,
        condition=condition,
        global_session_index=session_ids,
        environment_seed=seeds,
        a1=a1,
        s2=s2,
        a2=a2,
        reward=reward,
        d1=d1,
        d2=d2,
        transition_common=common,
        source_path=str(source),
        source_sha256=source_sha256,
    )
