"""Unit tests for the two-step decision environment (TwoStepEnv)."""

from __future__ import annotations

import numpy as np
import pytest

from reversal_llm.two_step_env import TwoStepEnv


def _make_env(seed: int = 42, drift_sigma: float = 0.025) -> TwoStepEnv:
    return TwoStepEnv(
        first_actions=["KIP", "LUM"],
        states=["RED", "BLUE"],
        second_actions={"RED": ["DAX", "FEN"], "BLUE": ["MOP", "ZIG"]},
        transition_probs={
            "KIP": {"RED": 0.7, "BLUE": 0.3},
            "LUM": {"RED": 0.3, "BLUE": 0.7},
        },
        reward_probs={"DAX": 0.5, "FEN": 0.5, "MOP": 0.5, "ZIG": 0.5},
        devalued_state="RED",
        seed=seed,
        reward_drift_sigma=drift_sigma,
        reward_drift_bounds=(0.25, 0.75),
    )


def test_transitions_follow_70_30_structure() -> None:
    env = _make_env(seed=12345)
    n = 4000
    kip_red = sum(env.transition("KIP").state == "RED" for _ in range(n))
    lum_blue = sum(env.transition("LUM").state == "BLUE" for _ in range(n))
    assert 0.66 < kip_red / n < 0.74
    assert 0.66 < lum_blue / n < 0.74


def test_transition_common_vs_rare_labels() -> None:
    env = _make_env(seed=7)
    for _ in range(200):
        res = env.transition("KIP")
        if res.state == "RED":
            assert res.transition_type == "common"
            assert np.isclose(res.transition_prob, 0.7)
        else:
            assert res.transition_type == "rare"
            assert np.isclose(res.transition_prob, 0.3)


def test_reward_drift_respects_reflecting_bounds() -> None:
    env = _make_env(seed=99, drift_sigma=0.05)
    for _ in range(500):
        env.drift_rewards()
        for p in env.reward_probs.values():
            assert 0.25 <= p <= 0.75


def test_reproducible_seed_trajectories() -> None:
    e1 = _make_env(seed=2026)
    e2 = _make_env(seed=2026)
    for _ in range(50):
        assert e1.transition("KIP") == e2.transition("KIP")
        assert e1.reward("DAX") == e2.reward("DAX")
        e1.drift_rewards()
        e2.drift_rewards()
        assert e1.reward_probs == e2.reward_probs


def test_invalid_action_raises() -> None:
    env = _make_env()
    with pytest.raises(ValueError):
        env.transition("INVALID")
    with pytest.raises(ValueError):
        env.reward("INVALID")
