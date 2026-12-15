import json

import pandas as pd

from reversal_llm.moa_adapter import convert_jsonl_to_moa_tables


def write_jsonl(path, records):
    with path.open("w") as f:
        for record in records:
            f.write(json.dumps(record) + "\n")


def test_convert_jsonl_to_moa_twostep_rows_preserves_original_and_maps_fields(tmp_path):
    source = tmp_path / "trials.jsonl"
    records = [
        {
            "phase": "train",
            "session_id": 2,
            "round": 1,
            "step": "first",
            "first_choice": "KIP",
            "state_reached": "RED",
            "transition_type": "common",
            "reward": None,
        },
        {
            "phase": "train",
            "session_id": 2,
            "round": 1,
            "step": "second",
            "first_choice": "KIP",
            "state_reached": "RED",
            "transition_type": "common",
            "reward": 1,
        },
        {
            "phase": "train",
            "session_id": 2,
            "round": 2,
            "step": "second",
            "first_choice": "LUM",
            "state_reached": "RED",
            "transition_type": "rare",
            "reward": 0,
        },
        {
            "phase": "train",
            "session_id": 3,
            "round": 1,
            "step": "second",
            "first_choice": "LUM",
            "state_reached": "BLUE",
            "transition_type": "common",
            "reward": 1,
        },
        {
            "phase": "probe",
            "session_id": 3,
            "round": 99,
            "step": "second",
            "first_choice": "KIP",
            "state_reached": "BLUE",
            "transition_type": "rare",
            "reward": 0,
        },
    ]
    write_jsonl(source, records)

    trial_table, summary = convert_jsonl_to_moa_tables(source, model="Toy", condition="CoT")

    assert source.read_text().count("\n") == len(records)
    assert len(trial_table) == 3
    assert summary["n_trials"] == 3
    assert summary["n_sessions"] == 2
    assert summary["n_reward"] == 2
    assert summary["n_omission"] == 1
    assert summary["n_common"] == 2
    assert summary["n_rare"] == 1

    first = trial_table.iloc[0]
    assert first["session_id"] == 2
    assert first["round"] == 1
    assert first["choices"] == 1
    assert first["nonchoices"] == 2
    assert first["outcomes"] == 1
    assert first["nonoutcomes"] == 2
    assert first["rewards"] == 1
    assert bool(first["trans_commons"]) is True
    assert bool(first["new_sess"]) is True

    second = trial_table.iloc[1]
    assert second["choices"] == 2
    assert second["nonchoices"] == 1
    assert second["outcomes"] == 1
    assert second["rewards"] == -1
    assert bool(second["trans_commons"]) is False
    assert bool(second["new_sess"]) is False

    third = trial_table.iloc[2]
    assert third["session_id"] == 3
    assert bool(third["new_sess"]) is True
    assert bool(third["forced"]) is False
    assert third["p_congruent"] == 0.7


def test_convert_jsonl_to_moa_tables_writes_csv_and_summary(tmp_path):
    source = tmp_path / "trials.jsonl"
    out_dir = tmp_path / "out"
    write_jsonl(
        source,
        [
            {
                "phase": "train",
                "session_id": 1,
                "round": 1,
                "step": "second",
                "first_choice": "KIP",
                "state_reached": "BLUE",
                "transition_type": "rare",
                "reward": 0,
            }
        ],
    )

    trial_table, summary = convert_jsonl_to_moa_tables(
        source,
        model="Toy",
        condition="NoCoT",
        out_dir=out_dir,
        stem="toy_nocot",
    )

    csv_path = out_dir / "toy_nocot_moa_twostep_trials.csv"
    summary_path = out_dir / "toy_nocot_moa_twostep_summary.csv"
    assert csv_path.exists()
    assert summary_path.exists()
    assert pd.read_csv(csv_path)["rewards"].tolist() == [-1]
    assert pd.read_csv(summary_path)["condition"].tolist() == ["NoCoT"]
    assert summary["csv_path"] == str(csv_path)
    assert len(trial_table) == 1
