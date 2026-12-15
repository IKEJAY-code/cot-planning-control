import numpy as np
import pandas as pd
import pytest

from reversal_llm.model_v2.alignment import (
    canonical_order,
    hungarian_profile_alignment,
    session_state_summaries,
)
from reversal_llm.model_v2.config import FrozenConfig
from reversal_llm.model_v2.cv import inner_fold_ids, outer_fold_ids
from reversal_llm.model_v2.gates import (
    CellStateGate,
    FoldStateGate,
    materialize_activation_state_targets,
)
from reversal_llm.model_v2.statistics import condition_contrast, matched_cluster_bootstrap


def test_frozen_fold_assignments_and_seed_derivation_are_deterministic():
    indices = np.arange(1, 51)
    outer = outer_fold_ids(indices)
    assert np.bincount(outer, minlength=5).tolist() == [10, 10, 10, 10, 10]
    inner = inner_fold_ids(indices[outer != 0])
    assert np.bincount(inner, minlength=4).tolist() == [10, 10, 10, 10]
    frozen = FrozenConfig.load("configs/model_v2_frozen.yaml")
    kwargs = dict(
        purpose="inner_routing_start",
        model="toy",
        condition="cot",
        candidate="full",
        outer=0,
        inner=1,
        k=3,
        index=7,
    )
    assert frozen.derive_seed(**kwargs) == frozen.derive_seed(**kwargs)


def test_alignment_uses_profiles_and_preserves_unvisited_dwell_as_missing():
    reference = np.asarray([[3.0, 0.2, 0.0, 0.0], [0.2, 3.0, 0.0, 0.0]])
    candidate = reference[::-1]
    permutation, cosine = hungarian_profile_alignment(reference, candidate)
    assert permutation.tolist() == [1, 0]
    np.testing.assert_allclose(cosine, 1.0)
    assert canonical_order(reference).tolist() == [0, 1]

    smoothed = np.asarray([[[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]]])
    viterbi = np.asarray([[0, 0, 0]])
    occupancy, dwell = session_state_summaries(smoothed, viterbi)
    np.testing.assert_allclose(occupancy, [[1.0, 0.0]])
    assert dwell[0, 0] == 3.0
    assert np.isnan(dwell[0, 1])


def test_matched_cluster_bootstrap_carries_conditions_together():
    frame = pd.DataFrame(
        {
            "global_session_index": np.repeat(np.arange(10), 2),
            "environment_seed": np.repeat(np.arange(100, 110), 2),
            "condition": [condition for _ in range(10) for condition in ("cot", "nocot")],
            "value": [value for value in range(10) for _ in range(2)],
        }
    )
    result = matched_cluster_bootstrap(
        frame,
        lambda sample: condition_contrast(sample, value_column="value"),
        replicates=100,
        seed=11,
    )
    assert result["estimate"] == 0.0
    np.testing.assert_allclose(result["bootstrap_estimates"], 0.0)


def test_hungarian_tie_uses_lexicographically_smallest_assignment():
    tied = np.asarray([[1.0, 0.0], [1.0, 0.0]])
    permutation, _ = hungarian_profile_alignment(tied, tied)
    assert permutation.tolist() == [0, 1]


def test_canonical_complete_tie_uses_absolute_tolerance():
    profiles = np.asarray([[1.0, 0.0], [1.0 + 0.9e-8, 0.0]])
    with np.testing.assert_raises_regex(ValueError, "Complete controller-profile tie"):
        canonical_order(profiles)


def test_state_target_materialization_requires_gate_object_and_fold_record(tmp_path):
    raw_path = tmp_path / "raw.npz"
    output_path = tmp_path / "targets.npz"
    predictive = np.asarray([[[0.2, 0.8]]])
    np.savez_compressed(
        raw_path,
        global_session_index=np.asarray([[1]]),
        environment_seed=np.asarray([[101]]),
        round=np.asarray([[1]]),
        predictive_state_probability=predictive,
    )
    fold = FoldStateGate(
        outer_fold=0,
        k=2,
        canonical_permutation=(1, 0),
        stable_restart_fraction=1.0,
        restart_gate_pass=True,
    )
    blocked = CellStateGate(
        pass_gate=False,
        recovery_pass=False,
        same_k_pass=True,
        restart_pass=True,
        cross_fold_profile_pass=True,
        minimum_cross_fold_cosine=1.0,
        folds=(fold,),
        canonical_profiles=(np.eye(2),),
    )
    with pytest.raises(PermissionError):
        materialize_activation_state_targets(raw_path, output_path, gate=blocked, outer_fold=0)
    passing = CellStateGate(**{**blocked.__dict__, "pass_gate": True, "recovery_pass": True})
    materialize_activation_state_targets(raw_path, output_path, gate=passing, outer_fold=0)
    np.testing.assert_allclose(
        np.load(output_path)["predictive_canonical_state_probability"],
        predictive[:, :, ::-1],
    )
