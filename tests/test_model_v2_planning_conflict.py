from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from reversal_llm.model_v2.planning_conflict import (
    PlanningConflictConfig,
    derive_conflict_trials,
    reduce_conflict_sessions,
)


def _trials() -> pd.DataFrame:
    rows = []
    specifications = [
        # observed choice follows planning; full crosses toward planning
        (1, 0.4, -0.3, "supports", 0.60, 0.45),
        # observed choice opposes planning; no-MBr predicts planning, full does not
        (0, 0.4, -0.2, "opposes", 0.70, 0.40),
        # agreement is excluded from the conflict table
        (1, 0.2, 0.3, "supports", 0.55, 0.50),
    ]
    for round_i, (choice, mbr, other, observed_relation, p_full, p_no) in enumerate(
        specifications, start=1
    ):
        relation = "conflict" if mbr * other < 0 else "agree"
        rows.append(
            {
                "topology": "selected_k",
                "model": "a",
                "condition": "cot",
                "global_session_index": 0,
                "environment_seed": 7,
                "outer_fold": 0,
                "round": round_i,
                "a1_positive": choice,
                "mbr_signed_logit": mbr,
                "non_mbr_signed_logit": other,
                "mbr_non_mbr_relation": relation,
                "mbr_observed_choice_relation": observed_relation,
                "full_stage1_log_likelihood": np.log(p_full),
                "no_mbr_stage1_log_likelihood": np.log(p_no),
                "delta_ll_mbr": np.log(p_full) - np.log(p_no),
            }
        )
    return pd.DataFrame(rows)


def test_issue36_config_freezes_oof_matched_cluster_contract(tmp_path, monkeypatch):
    monkeypatch.setenv("ARTIFACT_ROOT", str(tmp_path))
    config = PlanningConflictConfig.load("configs/model_v2_planning_conflict.yaml")
    assert config.bootstrap_replicates == 10_000
    assert config.decision_threshold == 0.5
    assert config.upstream_root == tmp_path / (
        "model-v2-planning-source-analyses/20260907_33_planning-source_b3c27bc"
    )


def test_issue36_config_rejects_causal_intervention_claim(tmp_path, monkeypatch):
    monkeypatch.setenv("ARTIFACT_ROOT", str(tmp_path))
    raw = yaml.safe_load(Path("configs/model_v2_planning_conflict.yaml").read_text())
    raw["reporting"]["causal_intervention_claim"] = "allowed"
    path = tmp_path / "invalid.yaml"
    path.write_text(yaml.safe_dump(raw, sort_keys=False))
    with pytest.raises(ValueError, match="contract was changed"):
        PlanningConflictConfig.load(path)


def test_conflict_probabilities_are_aligned_to_planning_recommendation():
    conflict = derive_conflict_trials(_trials(), direction_tolerance=1e-12)
    assert len(conflict) == 2
    assert conflict["observed_follows_planning"].tolist() == [1, 0]
    assert conflict["p_planning_action_full"].tolist() == pytest.approx([0.60, 0.30])
    assert conflict["p_planning_action_no_mbr"].tolist() == pytest.approx([0.45, 0.60])
    assert conflict["delta_p_planning_action"].tolist() == pytest.approx([0.15, -0.30])
    assert conflict["planning_takeover"].tolist() == [1, 0]
    assert conflict["counter_direction_flip"].tolist() == [0, 1]


def test_session_reduction_preserves_zero_conflict_sessions_and_category_closure():
    trials = _trials()
    second = trials.copy()
    second["global_session_index"] = 1
    second["environment_seed"] = 8
    second["mbr_non_mbr_relation"] = "agree"
    second["non_mbr_signed_logit"] = second["mbr_signed_logit"].abs()
    combined = pd.concat([trials, second], ignore_index=True)
    conflict = derive_conflict_trials(combined, direction_tolerance=1e-12)
    sessions = reduce_conflict_sessions(combined, conflict)
    assert len(sessions) == 2
    assert sessions["conflict_trial_count"].tolist() == [2, 0]
    assert sessions["planning_takeover"].sum() == 1
    assert sessions["counter_direction_flip"].sum() == 1

