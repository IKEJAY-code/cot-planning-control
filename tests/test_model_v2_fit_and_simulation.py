import numpy as np
import pytest

from reversal_llm.model_v2.config import FrozenConfig
from reversal_llm.model_v2.data import TrialDataset
from reversal_llm.model_v2.fit import OptimizerSettings, finite_difference_gradient, fit_map
from reversal_llm.model_v2.parameters import ParameterLayout
from reversal_llm.model_v2.simulate import posterior_predictive_metrics, simulate_closed_loop
from reversal_llm.model_v2.validation import synthetic_parameters


def _toy_dataset(sessions=3, trials=10):
    rng = np.random.default_rng(7)
    shape = (sessions, trials)
    a1 = rng.integers(0, 2, shape, dtype=np.int8)
    s2 = np.where(rng.random(shape) < 0.7, a1, 1 - a1).astype(np.int8)
    a2 = rng.integers(0, 2, shape, dtype=np.int8)
    reward = rng.integers(0, 2, shape, dtype=np.int8)
    return TrialDataset(
        model="toy",
        condition="cot",
        global_session_index=np.arange(1, sessions + 1),
        environment_seed=np.arange(101, 101 + sessions),
        a1=a1,
        s2=s2,
        a2=a2,
        reward=reward,
        d1=rng.choice([-1, 1], shape).astype(np.int8),
        d2=rng.choice([-1, 1], shape).astype(np.int8),
        transition_common=s2 == a1,
        source_path="synthetic://toy",
        source_sha256="toy",
    )


def test_autodiff_gradient_matches_finite_difference_away_from_ties():
    data = _toy_dataset(sessions=2, trials=6)
    layout = ParameterLayout.create(1, "full")
    vector = layout.random_vector(123)
    analytic, numeric = finite_difference_gradient(data, layout, vector)
    scale = np.maximum.reduce([np.ones_like(analytic), np.abs(analytic), np.abs(numeric)])
    relative = np.abs(analytic - numeric) / scale
    assert np.max(relative) <= 1e-4


def test_map_fit_records_fixed_starts_stage_scores_and_data_provenance(tmp_path):
    data = _toy_dataset()
    progress = []
    result = fit_map(
        data,
        k=1,
        candidate="full",
        seeds=[123],
        n_starts=2,
        settings=OptimizerSettings(maxiter=250),
        progress_callback=progress.append,
    )
    assert len(result.restarts) == 2
    assert result.restarts[0].seed is None
    assert result.restarts[1].seed == 123
    assert [record.index for record in progress] == [0, 1]
    assert np.isfinite(result.objective)
    assert np.isclose(
        result.joint_log_likelihood,
        result.stage1_log_likelihood + result.stage2_log_likelihood,
    )
    result.save(tmp_path)
    loaded = type(result).load(tmp_path)
    assert loaded.model == data.model
    assert loaded.condition == data.condition
    assert loaded.input_sha256 == data.source_sha256
    assert loaded.global_session_indices == data.global_session_index.tolist()
    assert loaded.environment_seeds == data.environment_seed.tolist()


def test_closed_loop_uses_separate_fixed_rng_streams_reproducibly():
    frozen = FrozenConfig.load("configs/model_v2_frozen.yaml")
    params = synthetic_parameters(frozen, k=2, signal="strong")
    kwargs = dict(
        task=frozen.raw["synthetic_validation"]["task"],
        n_sessions=2,
        n_trials=20,
        environment_seeds=[1, 2],
        latent_seeds=[3, 4],
        option_order_seeds=[5, 6],
        choice_seeds=[7, 8],
    )
    first = simulate_closed_loop(params, **kwargs)
    second = simulate_closed_loop(params, **kwargs)
    np.testing.assert_array_equal(first.dataset.a1, second.dataset.a1)
    np.testing.assert_array_equal(first.dataset.reward, second.dataset.reward)
    np.testing.assert_array_equal(first.latent_state, second.latent_state)
    metrics = posterior_predictive_metrics(first.dataset)
    assert "reward_rate" in metrics
    assert not any("dwell" in name for name in metrics)


def test_primary_delta_synthetic_generators_are_frozen_to_k3():
    frozen = FrozenConfig.load("configs/model_v2_frozen.yaml")
    with pytest.raises(ValueError, match="requires K=3"):
        synthetic_parameters(frozen, k=2, signal="strong_mbr")
