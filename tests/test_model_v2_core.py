import numpy as np
import jax
import jax.numpy as jnp

from reversal_llm.model_v2.core import controller_quantities, score_vector
from reversal_llm.model_v2.parameters import ParameterLayout


def _data():
    return {
        "a1": np.asarray([[0, 0, 1]], dtype=np.int32),
        "s2": np.asarray([[0, 1, 1]], dtype=np.int32),
        "a2": np.asarray([[1, 0, 1]], dtype=np.int32),
        "reward": np.asarray([[1.0, 0.0, 1.0]]),
        "d1": np.asarray([[1.0, -1.0, 1.0]]),
        "d2": np.asarray([[-1.0, 1.0, 1.0]]),
    }


def test_controller_timing_and_canonical_mapping_fixture():
    layout = ParameterLayout.create(1, "full")
    vector = layout.neutral_vector()
    params = layout.unpack(vector)
    quantities = controller_quantities(params, _data())
    advice = np.asarray(quantities["advice1"])[0]
    mappings = np.asarray(quantities["mapping"])[0]
    q2 = np.asarray(quantities["q2"])[0]

    np.testing.assert_allclose(advice[0], 0.0, atol=1e-10)
    np.testing.assert_allclose(q2[0], 0.5, atol=1e-10)
    # The trial-2 rare event returns cumulative evidence to a tie; trial 3
    # therefore retains the preceding mapping by the frozen convention.
    assert mappings.tolist() == [0, 1, 1]
    # Reward from trial 1 updates only the trial-2 pre-choice quantities.
    assert q2[1, 0, 1] > q2[0, 0, 1]


def test_combined_sarsa_and_trace_updates_match_frozen_fixture():
    layout = ParameterLayout.create(1, "full")
    quantities = controller_quantities(layout.unpack(layout.neutral_vector()), _data())
    np.testing.assert_allclose(np.asarray(quantities["q1_mfr"])[0, 1], [0.625, 0.5])
    np.testing.assert_allclose(np.asarray(quantities["q2"])[0, 1], [[0.5, 0.75], [0.5, 0.5]])
    np.testing.assert_allclose(np.asarray(quantities["c1"])[0, 1], [0.5, 0.0])
    np.testing.assert_allclose(np.asarray(quantities["occupancy_trace"])[0, 1], [0.5, 0.0])
    np.testing.assert_allclose(np.asarray(quantities["c2"])[0, 1], [[0.0, 0.5], [0.0, 0.0]])
    np.testing.assert_allclose(
        np.asarray(quantities["advice1"])[0, 1], [-0.25, -0.125, -0.5, -0.5]
    )


def test_stage2_emission_is_shared_across_hmm_states():
    layout = ParameterLayout.create(3, "full")
    score = score_vector(layout.neutral_vector(), layout, _data())
    logp1 = np.asarray(score["logp1_by_state"])
    assert logp1.shape == (1, 3, 3)
    assert np.asarray(score["logp2"]).shape == (1, 3)


def test_no_mbr_is_nested_and_has_no_mbr_parameters():
    full = ParameterLayout.create(2, "full")
    no_mbr = ParameterLayout.create(2, "no_mbr")
    assert "beta_mbr_raw" in full.slices
    assert "beta_mbr_raw" not in no_mbr.slices
    np.testing.assert_array_equal(np.asarray(no_mbr.unpack(no_mbr.neutral_vector())["beta_mbr"]), 0.0)
    full_vector = full.neutral_vector()
    no_mbr_vector = no_mbr.neutral_vector()
    full_vector[full.slices["beta_mbr_raw"]] = -40.0
    for name, target_slice in no_mbr.slices.items():
        full_vector[full.slices[name]] = no_mbr_vector[target_slice]
    full_score = score_vector(full_vector, full, _data())
    no_mbr_score = score_vector(no_mbr_vector, no_mbr, _data())
    np.testing.assert_allclose(
        full_score["joint_log_likelihood"], no_mbr_score["joint_log_likelihood"], atol=1e-12
    )


def test_k_comparable_transition_prior_neutral_start():
    for k in range(2, 7):
        layout = ParameterLayout.create(k, "full")
        params = layout.unpack(layout.neutral_vector())
        transition = np.asarray(params["transition"])
        np.testing.assert_allclose(np.diag(transition), 0.8, atol=1e-12)
        np.testing.assert_allclose(transition.sum(axis=1), 1.0, atol=1e-12)


def test_hard_max_uses_equal_subgradient_at_exact_tie():
    gradient = jax.grad(lambda values: jnp.max(values))(jnp.asarray([0.5, 0.5]))
    np.testing.assert_allclose(np.asarray(gradient), [0.5, 0.5], atol=1e-12)


def test_local_action_label_swap_is_likelihood_equivariant_at_neutral_parameters():
    layout = ParameterLayout.create(2, "full")
    vector = layout.neutral_vector()
    original = score_vector(vector, layout, _data())
    swapped = _data()
    swapped["a2"] = 1 - swapped["a2"]
    swapped["d2"] = -swapped["d2"]
    relabeled = score_vector(vector, layout, swapped)
    np.testing.assert_allclose(
        original["joint_log_likelihood"], relabeled["joint_log_likelihood"], atol=1e-10
    )


def test_stage2_choice_does_not_enter_current_state_posterior():
    layout = ParameterLayout.create(2, "full")
    vector = layout.neutral_vector()
    vector[layout.slices["bias1"]] = [-1.0, 1.0]
    vector[layout.slices["bias2"]] = [1.0, 0.0]
    first = {key: value[:, :1].copy() for key, value in _data().items()}
    second = {key: value.copy() for key, value in first.items()}
    first["a2"][0, 0] = 0
    second["a2"][0, 0] = 1
    scored_first = score_vector(vector, layout, first)
    scored_second = score_vector(vector, layout, second)
    np.testing.assert_allclose(scored_first["log_filtered"], scored_second["log_filtered"])
    assert scored_first["stage2_log_likelihood"] != scored_second["stage2_log_likelihood"]
