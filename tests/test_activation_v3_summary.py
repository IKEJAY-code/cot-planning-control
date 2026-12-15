from __future__ import annotations

import numpy as np
import pandas as pd

from reversal_llm.activation_v3.summary import (
    bootstrap_paired_cells,
    bootstrap_single_cells,
    equal_model_paired_reasoning,
    matched_cot_nocot_contrasts,
    matched_paired_control_contrasts,
    matched_single_control_contrasts,
    session_paired_sufficient,
    session_single_sufficient,
)


def _single_predictions() -> pd.DataFrame:
    rows = []
    for model_index, model in enumerate(("a", "b", "c", "d")):
        for condition in ("cot", "nocot"):
            for session in range(50):
                for trial in range(1, 4):
                    y = float((trial + session) % 3 - 1)
                    baseline = 0.0
                    improvement = 0.5 if condition == "cot" else 0.2
                    extended = improvement * y
                    rows.append(
                        {
                            "model_key": model,
                            "condition": condition,
                            "checkpoint": "assistant",
                            "target": "advice_mbr",
                            "negative_control": "none",
                            "global_session_index": session,
                            "environment_seed": 100 + session,
                            "outer_fold": session % 5,
                            "round": trial,
                            "target_training_mean": 0.0,
                            "y_true": y,
                            "baseline_prediction": baseline,
                            "activation_prediction": extended,
                        }
                    )
    return pd.DataFrame(rows)


def _paired_predictions() -> pd.DataFrame:
    rows = []
    for model in ("a", "b", "c", "d"):
        for session in range(50):
            for trial in range(1, 4):
                y = float((trial + session) % 3 - 1)
                rows.append(
                    {
                        "model_key": model,
                        "condition": "cot",
                        "checkpoint": "assistant_plus_think_end",
                        "target": "advice_mbr",
                        "negative_control": "none",
                        "global_session_index": session,
                        "environment_seed": 100 + session,
                        "outer_fold": session % 5,
                        "round": trial,
                        "target_training_mean": 0.0,
                        "y_true": y,
                        "baseline_prediction": 0.0,
                        "pre_prediction": 0.2 * y,
                        "joint_prediction": 0.7 * y,
                    }
                )
    return pd.DataFrame(rows)


def test_single_summary_uses_ratio_of_cluster_sums() -> None:
    sessions = session_single_sufficient(_single_predictions())
    cells = bootstrap_single_cells(sessions, replicates=100, seed=2)

    cot = cells.loc[
        cells["model_key"].eq("a") & cells["condition"].eq("cot")
    ].iloc[0]
    assert np.isclose(cot["estimate"], 0.75)
    contrasts = matched_cot_nocot_contrasts(sessions, replicates=100, seed=2)
    assert len(contrasts) == 5
    assert (contrasts["estimate"] > 0).all()


def test_paired_summary_reports_direct_post_increment() -> None:
    sessions = session_paired_sufficient(_paired_predictions())
    cells = bootstrap_paired_cells(sessions, replicates=100, seed=3)

    direct = cells.loc[
        cells["metric"].eq("direct_reasoning_absolute_incremental_r2")
    ]
    assert len(direct) == 4
    assert (direct["estimate"] > 0).all()
    equal = equal_model_paired_reasoning(sessions, replicates=100, seed=3)
    assert equal.iloc[0]["estimate"] > 0


def test_matched_circular_controls_use_the_same_session_draws() -> None:
    single_real = _single_predictions()
    single_control = single_real.copy()
    single_control["negative_control"] = "circular_shift_residual"
    single_control["activation_prediction"] = single_control["baseline_prediction"]
    single_sessions = session_single_sufficient(
        pd.concat([single_real, single_control], ignore_index=True)
    )
    single = matched_single_control_contrasts(
        single_sessions, replicates=100, seed=4
    )
    single_equal = single.loc[single["model_key"].eq("equal_model_mean")]
    assert len(single_equal) == 2
    assert single_equal["circular_control_estimate"].eq(0).all()
    assert (single_equal["estimate"] > 0).all()

    paired_real = _paired_predictions()
    paired_control = paired_real.copy()
    paired_control["negative_control"] = "circular_shift_residual"
    paired_control["pre_prediction"] = paired_control["baseline_prediction"]
    paired_control["joint_prediction"] = paired_control["baseline_prediction"]
    paired_sessions = session_paired_sufficient(
        pd.concat([paired_real, paired_control], ignore_index=True)
    )
    paired = matched_paired_control_contrasts(
        paired_sessions, replicates=100, seed=4
    )
    paired_equal = paired.loc[paired["model_key"].eq("equal_model_mean")]
    assert len(paired_equal) == 3
    assert paired_equal["circular_control_estimate"].eq(0).all()
    assert (paired_equal["estimate"] > 0).all()
