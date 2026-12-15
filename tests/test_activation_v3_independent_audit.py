from __future__ import annotations

import numpy as np
import pandas as pd

from reversal_llm.activation_v3.independent_audit import (
    _point_ratio,
    _trial_sufficient,
)


def _single_predictions() -> pd.DataFrame:
    rows = []
    for round_index, target in enumerate((2.0, 4.0), start=1):
        rows.append(
            {
                "model_key": "m",
                "condition": "cot",
                "checkpoint": "assistant",
                "target": "advice_mbr",
                "baseline_profile": "technical_temporal",
                "negative_control": "none",
                "global_session_index": 0,
                "environment_seed": 10,
                "outer_fold": 0,
                "round": round_index,
                "target_training_mean": 1.0,
                "y_true": target,
                "baseline_prediction": 1.0,
                "activation_prediction": target,
            }
        )
    return pd.DataFrame(rows)


def test_absolute_denominator_uses_outer_training_mean() -> None:
    sessions = _trial_sufficient(_single_predictions(), paired=False)
    result = sessions.iloc[0]
    assert np.isclose(result["sst_target"], (2.0 - 1.0) ** 2 + (4.0 - 1.0) ** 2)
    assert np.isclose(result["increment_numerator"], result["sse_baseline"])
    assert np.isclose(_point_ratio(sessions, "increment_numerator"), 1.0)


def test_paired_reasoning_uses_original_target_variance() -> None:
    predictions = _single_predictions().rename(
        columns={"activation_prediction": "joint_prediction"}
    )
    predictions["pre_prediction"] = 2.0
    sessions = _trial_sufficient(predictions, paired=True)
    expected = (
        sessions["sse_pre"].sum() - sessions["sse_joint"].sum()
    ) / sessions["sst_target"].sum()
    assert np.isclose(
        _point_ratio(sessions, "direct_reasoning_numerator"), expected
    )
