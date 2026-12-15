"""Synthetic generators and true closed-loop model-v2 simulation."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.special import expit

from .data import TrialDataset


@dataclass(frozen=True)
class SimulationResult:
    dataset: TrialDataset
    latent_state: np.ndarray
    reward_probability: np.ndarray
    environment_seeds: np.ndarray
    latent_seeds: np.ndarray
    option_order_seeds: np.ndarray
    choice_seeds: np.ndarray


def _mapping(evidence: int, previous: int) -> tuple[np.ndarray, int]:
    code = 1 if evidence > 0 else (-1 if evidence < 0 else previous)
    if code == 1:
        return np.asarray([[0.7, 0.3], [0.3, 0.7]]), code
    if code == -1:
        return np.asarray([[0.3, 0.7], [0.7, 0.3]]), code
    return np.full((2, 2), 0.5), code


def _reflect(value: float, lower: float, upper: float) -> float:
    if value < lower:
        value = 2.0 * lower - value
    elif value > upper:
        value = 2.0 * upper - value
    return float(np.clip(value, lower, upper))


def _consume_summary_order_shuffles(rng: random.Random) -> None:
    # Mirrors two_step_runner._summary_orders even when full-history rendering
    # does not use the returned semantic order: first actions, states, RED pair,
    # and BLUE pair are each independently shuffled.
    for _ in range(4):
        pair = [0, 1]
        rng.shuffle(pair)


def simulate_closed_loop(
    params: dict[str, Any],
    *,
    task: dict[str, Any],
    n_sessions: int,
    n_trials: int,
    environment_seeds: list[int],
    latent_seeds: list[int],
    option_order_seeds: list[int],
    choice_seeds: list[int],
    model: str = "synthetic-model-v2",
    condition: str = "synthetic",
) -> SimulationResult:
    """Run choices against the real 70/30 environment and bounded reward drift."""

    if not all(
        len(stream) == n_sessions
        for stream in (environment_seeds, latent_seeds, option_order_seeds, choice_seeds)
    ):
        raise ValueError("Every frozen RNG stream requires one seed per synthetic session")
    pi = np.asarray(params["pi"], dtype=np.float64)
    transition_hmm = np.asarray(params["transition"], dtype=np.float64)
    k = len(pi)
    beta = np.stack(
        [np.asarray(params[name]) for name in ("beta_mbr", "beta_mfr", "beta_mbc", "beta_mfc")],
        axis=1,
    )
    initial_reward = np.asarray(
        [
            [task["initial_reward_probs"]["DAX"], task["initial_reward_probs"]["FEN"]],
            [task["initial_reward_probs"]["MOP"], task["initial_reward_probs"]["ZIG"]],
        ],
        dtype=np.float64,
    )
    true_transition = np.asarray([[0.7, 0.3], [0.3, 0.7]], dtype=np.float64)
    shape = (n_sessions, n_trials)
    a1 = np.empty(shape, dtype=np.int8)
    s2 = np.empty(shape, dtype=np.int8)
    a2 = np.empty(shape, dtype=np.int8)
    rewards = np.empty(shape, dtype=np.int8)
    d1 = np.empty(shape, dtype=np.int8)
    d2 = np.empty(shape, dtype=np.int8)
    common = np.empty(shape, dtype=bool)
    latent = np.empty(shape, dtype=np.int16)
    reward_probability = np.empty((n_sessions, n_trials, 2, 2), dtype=np.float64)
    sigma = float(task["reward_drift_sigma"])
    lower, upper = map(float, task["reward_drift_bounds"])

    for session in range(n_sessions):
        env_rng = np.random.default_rng(environment_seeds[session])
        latent_rng = np.random.default_rng(latent_seeds[session])
        order_rng = random.Random(option_order_seeds[session])
        choice_rng = np.random.default_rng(choice_seeds[session])
        q2 = np.full((2, 2), 0.5, dtype=np.float64)
        q1 = np.full(2, 0.5, dtype=np.float64)
        c1 = np.zeros(2, dtype=np.float64)
        occupancy = np.zeros(2, dtype=np.float64)
        c2 = np.zeros((2, 2), dtype=np.float64)
        reward_probs = initial_reward.copy()
        evidence = 0
        previous_mapping = 0
        z_previous = -1
        for trial in range(n_trials):
            z = int(latent_rng.choice(k, p=pi if trial == 0 else transition_hmm[z_previous]))
            latent[session, trial] = z
            mapping, mapping_code = _mapping(evidence, previous_mapping)
            downstream = np.max(q2, axis=1)
            mbr = mapping @ downstream
            mbc = mapping @ occupancy
            advice = np.asarray(
                [
                    (mbr[1] - mbr[0]) / 0.4,
                    q1[1] - q1[0],
                    (mbc[1] - mbc[0]) / 0.4,
                    c1[1] - c1[0],
                ]
            )
            order1 = [0, 1]
            order_rng.shuffle(order1)
            d1_value = 1 if order1[0] == 1 else -1
            _consume_summary_order_shuffles(order_rng)
            logit1 = float(params["bias1"][z] + beta[z] @ advice + params["rho1"] * d1_value)
            action1 = int(choice_rng.random() < expit(logit1))
            reached = int(env_rng.choice(2, p=true_transition[action1]))
            order2 = [0, 1]
            order_rng.shuffle(order2)
            d2_value = 1 if order2[0] == 1 else -1
            _consume_summary_order_shuffles(order_rng)
            advice2 = np.asarray([q2[reached, 1] - q2[reached, 0], c2[reached, 1] - c2[reached, 0]])
            logit2 = float(
                params["bias2"][reached]
                + params["beta_r2"] * advice2[0]
                + params["beta_c2"] * advice2[1]
                + params["rho2"] * d2_value
            )
            action2 = int(choice_rng.random() < expit(logit2))
            reward_probability[session, trial] = reward_probs
            outcome = int(env_rng.random() < reward_probs[reached, action2])

            a1[session, trial] = action1
            s2[session, trial] = reached
            a2[session, trial] = action2
            rewards[session, trial] = outcome
            d1[session, trial] = d1_value
            d2[session, trial] = d2_value
            common[session, trial] = true_transition[action1, reached] == 0.7

            q2_chosen = q2[reached, action2]
            delta2 = outcome - q2_chosen
            q1_old = q1[action1]
            delta1 = q2_chosen - q1_old
            q1[action1] = q1_old + params["alpha1"] * (delta1 + params["lambda"] * delta2)
            q2[reached, action2] = q2_chosen + params["alpha2"] * delta2
            c1 *= 1.0 - params["alpha_c1"]
            c1[action1] += params["alpha_c1"]
            occupancy *= 1.0 - params["alpha_o"]
            occupancy[reached] += params["alpha_o"]
            c2[reached] *= 1.0 - params["alpha_c2"]
            c2[reached, action2] += params["alpha_c2"]
            evidence += 1 if action1 == reached else -1
            previous_mapping = 1 if evidence > 0 else (-1 if evidence < 0 else mapping_code)
            for state in range(2):
                for action in range(2):
                    reward_probs[state, action] = _reflect(
                        reward_probs[state, action] + env_rng.normal(0.0, sigma), lower, upper
                    )
            z_previous = z

    session_ids = np.arange(1, n_sessions + 1, dtype=np.int64)
    dataset = TrialDataset(
        model=model,
        condition=condition,
        global_session_index=session_ids,
        environment_seed=np.asarray(environment_seeds, dtype=np.int64),
        a1=a1,
        s2=s2,
        a2=a2,
        reward=rewards,
        d1=d1,
        d2=d2,
        transition_common=common,
        source_path="synthetic://model-v2/closed-loop",
        source_sha256="synthetic",
    )
    return SimulationResult(
        dataset=dataset,
        latent_state=latent,
        reward_probability=reward_probability,
        environment_seeds=np.asarray(environment_seeds, dtype=np.uint32),
        latent_seeds=np.asarray(latent_seeds, dtype=np.uint32),
        option_order_seeds=np.asarray(option_order_seeds, dtype=np.uint32),
        choice_seeds=np.asarray(choice_seeds, dtype=np.uint32),
    )


def posterior_predictive_metrics(dataset: TrialDataset) -> dict[str, float]:
    """Observed-data metrics only; fitted latent dwell is deliberately excluded."""

    def safe_mean(values: np.ndarray) -> float:
        return float(np.mean(values)) if values.size else float("nan")

    a1, a2, reward = dataset.a1, dataset.a2, dataset.reward
    previous_a1, current_a1 = a1[:, :-1], a1[:, 1:]
    previous_reward = reward[:, :-1]
    previous_common = dataset.transition_common[:, :-1]
    stay = previous_a1 == current_a1
    result: dict[str, float] = {
        "reward_rate": float(np.mean(reward)),
        "stage1_repetition_rate": float(np.mean(stay)),
        "stage2_repetition_rate_within_room": safe_mean(
            (a2[:, 1:] == a2[:, :-1])[dataset.s2[:, 1:] == dataset.s2[:, :-1]]
        ),
        "stage1_lag1_autocorrelation": float(np.corrcoef(a1[:, :-1].ravel(), a1[:, 1:].ravel())[0, 1]),
    }
    for common_value, common_name in ((True, "common"), (False, "rare")):
        for reward_value, reward_name in ((1, "reward"), (0, "omission")):
            mask = (previous_common == common_value) & (previous_reward == reward_value)
            result[f"stage1_stay_{common_name}_{reward_name}"] = safe_mean(stay[mask])
    same_room = dataset.s2[:, 1:] == dataset.s2[:, :-1]
    stage2_stay = a2[:, 1:] == a2[:, :-1]
    for reward_value, name in ((1, "win"), (0, "loss")):
        mask = same_room & (reward[:, :-1] == reward_value)
        result[f"stage2_{name}_stay"] = safe_mean(stage2_stay[mask])
    return result
