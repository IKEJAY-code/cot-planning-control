from __future__ import annotations

import numpy as np
import pandas as pd

from reversal_llm.model_v2.recovery import (
    RecoveryConfig,
    _aligned_state_recovery,
    _bootstrap_delta,
    _jobs,
)


def test_recovery_config_matches_frozen_contract(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("ARTIFACT_ROOT", str(tmp_path))
    config = RecoveryConfig.load("configs/model_v2_recovery_issue6.yaml")
    assert config.raw["issue"] == 6
    assert config.raw["state_recovery"]["k_values"] == [1, 3, 4, 5, 6]
    assert config.raw["delta_cvll_recovery"]["signals"] == ["no_mbr", "strong_mbr"]
    assert len(_jobs(config, "state", "full")) == 500
    assert len(_jobs(config, "delta", "full")) == 200
    assert len(_jobs(config, "state", "smoke")) == 1
    assert len(_jobs(config, "delta", "smoke")) == 1
    assert f"__smoke_{config.sha256[:7]}" in config.run_directory("smoke").name


def test_delta_bootstrap_uses_session_clusters() -> None:
    frame = pd.DataFrame(
        {
            "global_session_index": np.arange(1, 51),
            "environment_seed": np.arange(101, 151),
            "delta_stage1_ll_mbr": np.full(50, 2.0),
            "n_trials": np.full(50, 250),
        }
    )
    estimate, low, high = _bootstrap_delta(frame, replicates=100, seed=7)
    assert np.isclose(estimate, 2.0 / 250.0)
    assert np.isclose(low, estimate)
    assert np.isclose(high, estimate)


def test_state_recovery_alignment_undoes_optimizer_label_permutation() -> None:
    true_profiles = np.asarray(
        [[3.0, 0.2, 0.0, 0.0], [0.2, 3.0, 0.0, 0.0], [0.2, 0.2, 2.5, 0.0]]
    )
    permutation = np.asarray([2, 0, 1])  # true state -> optimizer state
    optimizer_to_true = np.argsort(permutation)
    estimated_profiles = true_profiles[optimizer_to_true]
    true_path = np.asarray([[0, 0, 1, 1, 2, 2], [2, 1, 0, 2, 1, 0]])
    estimated_path = permutation[true_path]
    smoothed = np.eye(3)[estimated_path]
    true_transition = np.asarray(
        [[0.8, 0.1, 0.1], [0.1, 0.7, 0.2], [0.2, 0.1, 0.7]]
    )
    estimated_transition = true_transition[np.ix_(optimizer_to_true, optimizer_to_true)]
    recovered = _aligned_state_recovery(
        true_profiles=true_profiles,
        estimated_profiles=estimated_profiles,
        true_path=true_path,
        estimated_path=estimated_path,
        estimated_smoothed=smoothed,
        true_transition=true_transition,
        estimated_transition=estimated_transition,
    )
    np.testing.assert_array_equal(recovered["permutation"], permutation)
    np.testing.assert_allclose(recovered["aligned_profiles"], true_profiles)
    np.testing.assert_allclose(recovered["aligned_occupancy"], recovered["true_occupancy"])
    np.testing.assert_allclose(recovered["aligned_diagonal"], np.diag(true_transition))
    assert recovered["ari"] == 1.0
