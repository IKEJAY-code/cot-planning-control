import json

import pytest

from reversal_llm.model_v2.data import load_trial_dataset


def _records(*, sessions=2, trials=3):
    rows = []
    for session in range(1, sessions + 1):
        for trial in range(1, trials + 1):
            a1 = "LUM" if (session + trial) % 2 else "KIP"
            state = "BLUE" if a1 == "LUM" else "RED"
            a2 = "ZIG" if state == "BLUE" else "FEN"
            common = (a1, state) in {("KIP", "RED"), ("LUM", "BLUE")}
            shared = {
                "model": "toy",
                "condition": "cot",
                "global_session_index": session,
                "session_id": session,
                "seed": 100 + session,
                "phase": "train",
                "round": trial,
                "first_choice": a1,
                "state_reached": state,
                "transition_type": "common" if common else "rare",
                "transition_prob": 0.7 if common else 0.3,
                "valid_response": True,
            }
            rows.append(
                {
                    **shared,
                    "step": "first",
                    "choice": a1,
                    "allowed_choices": ["LUM", "KIP"] if trial % 2 else ["KIP", "LUM"],
                }
            )
            room_pair = ["MOP", "ZIG"] if state == "BLUE" else ["DAX", "FEN"]
            rows.append(
                {
                    **shared,
                    "step": "second",
                    "choice": a2,
                    "second_choice": a2,
                    "reward": trial % 2,
                    "allowed_choices": room_pair[::-1] if trial % 2 else room_pair,
                }
            )
    return list(reversed(rows))


def _write(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def test_loader_joins_concurrent_rows_and_derives_fixed_axis_position(tmp_path):
    path = tmp_path / "toy.jsonl"
    _write(path, _records())
    data = load_trial_dataset(path, expected_sessions=2, expected_trials=3)
    assert data.a1.shape == (2, 3)
    assert data.global_session_index.tolist() == [1, 2]
    assert data.d1[0].tolist() == [1, -1, 1]
    assert data.d2[0].tolist() == [1, -1, 1]
    assert data.environment_seed.tolist() == [101, 102]


def test_loader_fails_on_missing_or_duplicate_stage(tmp_path):
    rows = _records()
    path = tmp_path / "missing.jsonl"
    _write(path, rows[:-1])
    with pytest.raises(ValueError, match="Missing stage"):
        load_trial_dataset(path, expected_sessions=2, expected_trials=3)

    duplicate = _records()
    duplicate.append(dict(duplicate[0]))
    path = tmp_path / "duplicate.jsonl"
    _write(path, duplicate)
    with pytest.raises(ValueError, match="Duplicate"):
        load_trial_dataset(path, expected_sessions=2, expected_trials=3)


def test_loader_fails_on_stage_mismatch(tmp_path):
    rows = _records()
    second = next(row for row in rows if row["step"] == "second")
    second["state_reached"] = "RED" if second["state_reached"] == "BLUE" else "BLUE"
    path = tmp_path / "mismatch.jsonl"
    _write(path, rows)
    with pytest.raises(ValueError, match="Stage mismatch"):
        load_trial_dataset(path, expected_sessions=2, expected_trials=3)


def test_loader_fails_when_transition_label_disagrees_with_canonical_task(tmp_path):
    rows = _records()
    key = (rows[0]["global_session_index"], rows[0]["round"])
    for row in rows:
        if (row["global_session_index"], row["round"]) == key:
            row["transition_type"] = "rare" if row["transition_type"] == "common" else "common"
            row["transition_prob"] = 0.3 if row["transition_type"] == "rare" else 0.7
    path = tmp_path / "bad-transition.jsonl"
    _write(path, rows)
    with pytest.raises(ValueError, match="canonical 70/30 task"):
        load_trial_dataset(path, expected_sessions=2, expected_trials=3)
