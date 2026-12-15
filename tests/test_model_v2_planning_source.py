from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from reversal_llm.model_v2.planning_source import (
    PlanningSourceConfig,
    RatioEstimand,
    allocate_mbr_magnitude,
    classify_controller_relation,
    matched_cluster_ratio_bootstrap,
    mbr_influence_rank,
)


def test_issue33_config_freezes_non_refit_matched_cluster_design(tmp_path, monkeypatch):
    monkeypatch.setenv("ARTIFACT_ROOT", str(tmp_path))
    config = PlanningSourceConfig.load("configs/model_v2_planning_source_attribution.yaml")
    assert config.models == (
        "hosted_vllm/qwen3-14b",
        "hosted_vllm/gemma-4-12b-it",
        "hosted_vllm/glm-4.7-flash",
        "hosted_vllm/qwen3.5-35b-a3b",
    )
    assert config.bootstrap_replicates == 10_000
    assert config.closure_tolerance == 1e-10
    assert config.fixed_k5_root == tmp_path / (
        "model-v2-fixed-k5-runs/20260903_24_fixed-k5_bc9e27f"
    )


def test_issue33_config_rejects_cross_model_state_identity(tmp_path, monkeypatch):
    monkeypatch.setenv("ARTIFACT_ROOT", str(tmp_path))
    raw = yaml.safe_load(Path("configs/model_v2_planning_source_attribution.yaml").read_text())
    raw["reporting"]["cross_model_state_identity"] = "allowed"
    raw["fixed_k_analysis_config"] = str(
        Path("configs/model_v2_fixed_k5_analysis.yaml").resolve()
    )
    path = tmp_path / "invalid.yaml"
    path.write_text(yaml.safe_dump(raw, sort_keys=False))
    with pytest.raises(ValueError, match="topology or reporting"):
        PlanningSourceConfig.load(path)


def test_mbr_allocation_closes_when_mbr_is_subdominant_in_every_state():
    predictive = np.asarray([[[0.75, 0.25], [0.2, 0.8]]])
    advice = np.asarray([[0.4, -0.2]])
    beta = np.asarray([0.5, 0.25])
    # Both local states are led by other controllers: MFr and MFc.
    archetypes = np.asarray([1, 3])
    total, host = allocate_mbr_magnitude(predictive, advice, beta, archetypes)
    expected = np.abs(advice) * np.einsum("stk,k->st", predictive, beta)
    assert np.allclose(total, expected)
    assert np.allclose(host.sum(axis=2), total)
    assert np.all(host[:, :, 0] == 0)
    assert np.all(host[:, :, 2] == 0)
    assert np.all(total > 0)


def test_relation_and_rank_are_defined_on_signed_trial_influence():
    mbr = np.asarray([[1.0, -1.0, 0.0]])
    other = np.asarray([[2.0, 2.0, -1.0]])
    relation = classify_controller_relation(mbr, other, tolerance=1e-12)
    assert relation.tolist() == [["agree", "conflict", "neutral"]]
    effective = np.asarray([[[1.0, 2.0, 0.5, 0.2], [3.0, 2.0, 1.0, 0.0]]])
    assert mbr_influence_rank(effective, tolerance=1e-12).tolist() == [[2, 1]]


def test_matched_bootstrap_uses_sessions_and_equal_model_mean():
    models = ("a", "b", "c", "d")
    rows = []
    for cluster in range(50):
        for model_index, model in enumerate(models):
            for condition in ("nocot", "cot"):
                rows.append(
                    {
                        "global_session_index": cluster,
                        "environment_seed": 1000 + cluster,
                        "model": model,
                        "condition": condition,
                        "numerator": float(model_index + (condition == "cot")),
                        "denominator": 1.0,
                    }
                )
    result = matched_cluster_ratio_bootstrap(
        pd.DataFrame(rows),
        models=models,
        replicates=100,
        seed=7,
        estimands=[RatioEstimand("test", "numerator", "denominator", "test")],
    )
    overall = result[
        (result["scope"] == "equal_model_mean")
        & (result["contrast"] == "cot_minus_nocot")
    ].iloc[0]
    assert overall["estimate"] == pytest.approx(1.0)
    assert overall["ci_low"] == pytest.approx(1.0)
    assert overall["ci_high"] == pytest.approx(1.0)
    assert set(result["bootstrap_unit"]) == {
        "matched_global_session_environment_seed_cluster"
    }
