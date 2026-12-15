from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from reversal_llm.model_v2.data import TrialDataset
from reversal_llm.model_v2.k5_analysis import (
    CONTROLLERS,
    FixedK5AnalysisConfig,
    functional_state_profiles,
    matched_cluster_bootstrap,
    _cluster_bootstrap_arrays,
    restart_sensitivity_summary,
    session_oof_metrics,
    state_controller_comparison_table,
)


def test_analysis_config_freezes_issue24_design(tmp_path, monkeypatch):
    monkeypatch.setenv("ARTIFACT_ROOT", str(tmp_path))
    config = FixedK5AnalysisConfig.load("configs/model_v2_fixed_k5_analysis.yaml")
    assert config.primary_threshold == 1e-4
    assert config.thresholds == (1e-4, 5e-4, 1e-3)
    assert config.bootstrap_replicates == 10_000
    assert config.bootstrap_seed == 20260903
    assert config.fixed_run_root == tmp_path / "model-v2-fixed-k5-runs/20260903_24_fixed-k5_bc9e27f"


def test_analysis_config_rejects_shared_state_vocabulary(tmp_path, monkeypatch):
    monkeypatch.setenv("ARTIFACT_ROOT", str(tmp_path))
    raw = yaml.safe_load(Path("configs/model_v2_fixed_k5_analysis.yaml").read_text())
    raw["reporting"]["shared_state_vocabulary"] = "allowed"
    raw["fixed_k_refit_config"] = str(Path("configs/model_v2_fixed_k5_refits.yaml").resolve())
    path = tmp_path / "invalid.yaml"
    path.write_text(yaml.safe_dump(raw, sort_keys=False))
    with pytest.raises(ValueError, match="semantic gate"):
        FixedK5AnalysisConfig.load(path)


def _dataset() -> TrialDataset:
    shape = (2, 3)
    zeros = np.zeros(shape, dtype=np.int8)
    return TrialDataset(
        model="m",
        condition="cot",
        global_session_index=np.asarray([0, 1]),
        environment_seed=np.asarray([10, 11]),
        a1=zeros,
        s2=zeros,
        a2=zeros,
        reward=zeros,
        d1=zeros,
        d2=zeros,
        transition_common=np.ones(shape, dtype=bool),
        source_path="x",
        source_sha256="x",
    )


def test_session_metrics_use_prechoice_predictive_controller_contributions():
    predictive = np.asarray(
        [
            [[0.75, 0.25], [0.5, 0.5], [0.25, 0.75]],
            [[0.25, 0.75], [0.5, 0.5], [0.75, 0.25]],
        ]
    )
    advice = np.ones((2, 3, 4))
    params = {
        "beta_mbr": [2.0, 0.0],
        "beta_mfr": [0.0, 2.0],
        "beta_mbc": [0.0, 0.0],
        "beta_mfc": [0.0, 0.0],
        "q": [0.9, 0.7],
    }
    inferred = {
        "predictive": predictive,
        "advice1": advice,
        "viterbi": np.asarray([[0, 0, 1], [1, 1, 0]]),
        "increments": np.full((2, 3), -0.5),
    }
    frame = session_oof_metrics(inferred, params, _dataset())
    assert np.allclose(frame["MBr_abs_logit"], [1.0, 1.0])
    assert np.allclose(frame["MFr_abs_logit"], [1.0, 1.0])
    assert np.allclose(frame["viterbi_switch_rate"], 0.5)
    assert np.allclose(frame["stage1_log_likelihood_per_trial"], -0.5)


def test_functional_profiles_are_training_posterior_weighted():
    inferred = {
        "smoothed": np.asarray([[[1.0, 0.0], [0.5, 0.5]]]),
        "advice1": np.asarray([[[1.0, 2.0, 1.0, 1.0], [3.0, 1.0, 1.0, 1.0]]]),
    }
    params = {
        "beta_mbr": [2.0, 0.1],
        "beta_mfr": [0.1, 2.0],
        "beta_mbc": [0.0, 0.0],
        "beta_mfc": [0.0, 0.0],
    }
    profiles, archetypes = functional_state_profiles(inferred, params, tie_tolerance=1e-12)
    assert profiles.shape == (2, 4)
    assert archetypes.tolist() == [0, 1]


def test_restart_sensitivity_reports_solution_envelope():
    rows = []
    for model in ["a", "b", "c", "d"]:
        for condition in ["nocot", "cot"]:
            for outer in range(5):
                for restart, offset in enumerate([0.0, 0.5]):
                    row = {
                        "model": model,
                        "condition": condition,
                        "outer_fold": outer,
                        "restart": restart,
                        "objective_distance_per_training_trial": restart * 1e-5,
                    }
                    base = 2.0 if condition == "cot" else 1.0
                    for metric in (
                        "MBr_abs_logit",
                        "MFr_abs_logit",
                        "MBc_abs_logit",
                        "MFc_abs_logit",
                        "MBr_dominant_fraction",
                        "MFr_dominant_fraction",
                        "MBc_dominant_fraction",
                        "MFc_dominant_fraction",
                        "MBr_relative_share",
                        "MFr_relative_share",
                        "MBc_relative_share",
                        "MFc_relative_share",
                        "viterbi_switch_rate",
                        "predictive_entropy_normalized",
                        "predictive_max_probability",
                        "predictive_effective_state_count",
                        "predictive_weighted_self_transition",
                        "stage1_log_likelihood_per_trial",
                    ):
                        row[metric] = base + offset
                    rows.append(row)
    result = restart_sensitivity_summary(pd.DataFrame(rows), [1e-4])
    selected = result[result["metric"] == "MBr_abs_logit"].iloc[0]
    assert selected["cot_minus_nocot_mean_paired_fit_median"] == pytest.approx(1.0)
    assert selected["all_admissible_global_difference_minimum"] == pytest.approx(0.5)
    assert selected["all_admissible_global_difference_maximum"] == pytest.approx(1.5)
    assert selected["paired_model_fold_cells_all_solutions_positive"] == 20


def test_matched_bootstrap_uses_clusters_and_is_deterministic(monkeypatch):
    monkeypatch.setattr("reversal_llm.model_v2.k5_analysis.PRIMARY_MODELS", {"a", "b", "c", "d"})
    rows = []
    for cluster in range(50):
        for model in ["a", "b", "c", "d"]:
            for condition in ["nocot", "cot"]:
                row = {
                    "global_session_index": cluster,
                    "environment_seed": 1000 + cluster,
                    "model": model,
                    "condition": condition,
                }
                for metric in (
                    "MBr_abs_logit",
                    "MFr_abs_logit",
                    "MBc_abs_logit",
                    "MFc_abs_logit",
                    "MBr_dominant_fraction",
                    "MFr_dominant_fraction",
                    "MBc_dominant_fraction",
                    "MFc_dominant_fraction",
                    "MBr_relative_share",
                    "MFr_relative_share",
                    "MBc_relative_share",
                    "MFc_relative_share",
                    "viterbi_switch_rate",
                    "predictive_entropy_normalized",
                    "predictive_max_probability",
                    "predictive_effective_state_count",
                    "predictive_weighted_self_transition",
                    "stage1_log_likelihood_per_trial",
                ):
                    row[metric] = float(cluster + (condition == "cot"))
                rows.append(row)
    frame = pd.DataFrame(rows)
    first = matched_cluster_bootstrap(frame, replicates=100, seed=7)
    second = matched_cluster_bootstrap(frame, replicates=100, seed=7)
    pd.testing.assert_frame_equal(first, second)
    assert np.allclose(first["cot_minus_nocot"], 1.0)
    assert tuple(CONTROLLERS) == ("MBr", "MFr", "MBc", "MFc")


def test_figure_cluster_bootstrap_preserves_matched_condition_difference(monkeypatch):
    rows = []
    for cluster in range(50):
        for model in ["a", "b", "c", "d"]:
            for condition in ["nocot", "cot"]:
                rows.append(
                    {
                        "global_session_index": cluster,
                        "environment_seed": 1000 + cluster,
                        "model": model,
                        "condition": condition,
                        "metric": float(cluster + (condition == "cot")),
                    }
                )
    draws = np.random.default_rng(3).integers(0, 50, size=(100, 50))
    values, bootstrap = _cluster_bootstrap_arrays(pd.DataFrame(rows), metric="metric", draws=draws)
    assert values["cot"].shape == (50,)
    assert np.allclose(bootstrap["cot"] - bootstrap["nocot"], 1.0)


def test_state_controller_comparison_uses_raw_influence_and_local_identity():
    frame = pd.DataFrame(
        {
            "model": ["a", "a"],
            "condition": ["cot", "cot"],
            "outer_fold": [0, 0],
            "restart": [7, 7],
            "optimizer_state": [0, 1],
            "oof_smoothed_occupancy": [0.25, 0.75],
            "MBr_functional_abs_logit": [0.4, 0.8],
            "MFr_functional_abs_logit": [0.5, 0.2],
            "MBc_functional_abs_logit": [0.1, 0.3],
            "MFc_functional_abs_logit": [0.2, 0.7],
        }
    )
    result = state_controller_comparison_table(frame)
    assert result["strongest_alternative_controller"].tolist() == ["MFr", "MFc"]
    assert result["strongest_alternative_influence_abs_logit"].tolist() == [0.5, 0.7]
    assert result["planning_is_strongest"].tolist() == [False, True]
    assert set(result["state_identity_scope"]) == {"model_condition_outer_fold_local_only"}
