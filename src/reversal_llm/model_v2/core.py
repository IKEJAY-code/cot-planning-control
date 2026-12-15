"""JAX float64 equations for the frozen two-stage DMC-HMM."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import logsumexp

from .parameters import ParameterLayout

jax.config.update("jax_enable_x64", True)


T_MAPPING_1 = jnp.asarray([[0.7, 0.3], [0.3, 0.7]], dtype=jnp.float64)
T_MAPPING_2 = jnp.asarray([[0.3, 0.7], [0.7, 0.3]], dtype=jnp.float64)
T_NEUTRAL = jnp.full((2, 2), 0.5, dtype=jnp.float64)


def _transition_matrix(evidence: jax.Array, previous_mapping: jax.Array) -> tuple[jax.Array, jax.Array]:
    mapping = jnp.where(evidence > 0, 1, jnp.where(evidence < 0, -1, previous_mapping))
    matrix = jnp.where(
        mapping == 1,
        T_MAPPING_1,
        jnp.where(mapping == -1, T_MAPPING_2, T_NEUTRAL),
    )
    return matrix, mapping


def _session_controller_scan(
    params: dict[str, jax.Array],
    a1: jax.Array,
    s2: jax.Array,
    a2: jax.Array,
    reward: jax.Array,
) -> dict[str, jax.Array]:
    initial = (
        jnp.full((2, 2), 0.5, dtype=jnp.float64),  # Q2
        jnp.full((2,), 0.5, dtype=jnp.float64),  # Q1 MFr
        jnp.zeros((2,), dtype=jnp.float64),  # C1
        jnp.zeros((2,), dtype=jnp.float64),  # O
        jnp.zeros((2, 2), dtype=jnp.float64),  # C2
        jnp.asarray(0, dtype=jnp.int32),  # transition evidence
        jnp.asarray(0, dtype=jnp.int32),  # previous mapping
    )

    def step(carry: tuple[jax.Array, ...], observed: tuple[jax.Array, ...]):
        q2, q1_mfr, c1, occupancy, c2, evidence, previous_mapping = carry
        current_a1, current_s2, current_a2, current_reward = observed
        transition, mapping = _transition_matrix(evidence, previous_mapping)

        downstream = jnp.max(q2, axis=1)
        mbr = transition @ downstream
        mbc = transition @ occupancy
        advice = jnp.asarray(
            [
                (mbr[1] - mbr[0]) / 0.4,
                q1_mfr[1] - q1_mfr[0],
                (mbc[1] - mbc[0]) / 0.4,
                c1[1] - c1[0],
            ],
            dtype=jnp.float64,
        )
        stage2_advice = jnp.asarray(
            [q2[current_s2, 1] - q2[current_s2, 0], c2[current_s2, 1] - c2[current_s2, 0]],
            dtype=jnp.float64,
        )

        q2_chosen = q2[current_s2, current_a2]
        q1_old = q1_mfr[current_a1]
        delta2 = current_reward - q2_chosen
        delta1 = q2_chosen - q1_old
        q1_new = q1_mfr.at[current_a1].set(
            q1_old + params["alpha1"] * (delta1 + params["lambda"] * delta2)
        )
        q2_new = q2.at[current_s2, current_a2].set(q2_chosen + params["alpha2"] * delta2)
        c1_new = (1.0 - params["alpha_c1"]) * c1
        c1_new = c1_new.at[current_a1].add(params["alpha_c1"])
        occupancy_new = (1.0 - params["alpha_o"]) * occupancy
        occupancy_new = occupancy_new.at[current_s2].add(params["alpha_o"])
        visited_c2 = (1.0 - params["alpha_c2"]) * c2[current_s2]
        visited_c2 = visited_c2.at[current_a2].add(params["alpha_c2"])
        c2_new = c2.at[current_s2].set(visited_c2)
        increment = jnp.where(current_a1 == current_s2, 1, -1)
        evidence_new = evidence + increment
        next_mapping = jnp.where(evidence_new > 0, 1, jnp.where(evidence_new < 0, -1, mapping))
        next_carry = (
            q2_new,
            q1_new,
            c1_new,
            occupancy_new,
            c2_new,
            evidence_new,
            next_mapping,
        )
        output = {
            "advice1": advice,
            "advice2": stage2_advice,
            "q2": q2,
            "q1_mfr": q1_mfr,
            "c1": c1,
            "occupancy_trace": occupancy,
            "c2": c2,
            "transition": transition,
            "mapping": mapping,
            "delta1": delta1,
            "delta2": delta2,
        }
        return next_carry, output

    _, output = jax.lax.scan(step, initial, (a1, s2, a2, reward))
    return output


def controller_quantities(params: dict[str, jax.Array], data: dict[str, jax.Array]) -> dict[str, jax.Array]:
    """Compute pre-choice quantities independently for every session."""

    return jax.vmap(_session_controller_scan, in_axes=(None, 0, 0, 0, 0))(
        params,
        data["a1"],
        data["s2"],
        data["a2"],
        data["reward"],
    )


def log_emissions(
    params: dict[str, jax.Array], data: dict[str, jax.Array]
) -> tuple[jax.Array, jax.Array, dict[str, jax.Array]]:
    quantities = controller_quantities(params, data)
    advice1 = quantities["advice1"]
    weights = jnp.stack(
        (params["beta_mbr"], params["beta_mfr"], params["beta_mbc"], params["beta_mfc"]),
        axis=1,
    )
    logits1 = jnp.einsum("stc,kc->stk", advice1, weights)
    logits1 = logits1 + params["bias1"][None, None, :] + params["rho1"] * data["d1"][:, :, None]
    signs1 = 2.0 * data["a1"][:, :, None] - 1.0
    logp1 = -jax.nn.softplus(-signs1 * logits1)

    advice2 = quantities["advice2"]
    logits2 = (
        params["beta_r2"] * advice2[:, :, 0]
        + params["beta_c2"] * advice2[:, :, 1]
        + params["bias2"][data["s2"]]
        + params["rho2"] * data["d2"]
    )
    signs2 = 2.0 * data["a2"] - 1.0
    logp2 = -jax.nn.softplus(-signs2 * logits2)
    quantities = {**quantities, "logits1": logits1, "logits2": logits2}
    return logp1, logp2, quantities


def _forward_session(
    log_emit: jax.Array, log_pi: jax.Array, log_transition: jax.Array
) -> tuple[jax.Array, tuple[jax.Array, jax.Array, jax.Array]]:
    def step(log_predictive: jax.Array, emission: jax.Array):
        joint = log_predictive + emission
        increment = logsumexp(joint)
        log_filtered = joint - increment
        next_predictive = logsumexp(log_filtered[:, None] + log_transition, axis=0)
        return next_predictive, (log_predictive, log_filtered, increment)

    _, outputs = jax.lax.scan(step, log_pi, log_emit)
    log_predictive, log_filtered, increments = outputs
    return jnp.sum(increments), (log_predictive, log_filtered, increments)


def forward_sessions(
    log_emit: jax.Array, pi: jax.Array, transition: jax.Array
) -> tuple[jax.Array, dict[str, jax.Array]]:
    log_pi = jnp.log(pi)
    log_transition = jnp.log(transition)
    ll, outputs = jax.vmap(_forward_session, in_axes=(0, None, None))(
        log_emit, log_pi, log_transition
    )
    predictive, filtered, increments = outputs
    return ll, {"log_predictive": predictive, "log_filtered": filtered, "increments": increments}


def log_likelihood_parts(
    vector: jax.Array, layout: ParameterLayout, data: dict[str, jax.Array]
) -> tuple[jax.Array, jax.Array, dict[str, jax.Array]]:
    params = layout.unpack(vector)
    logp1, logp2, quantities = log_emissions(params, data)
    session_stage1, forward = forward_sessions(logp1, params["pi"], params["transition"])
    session_stage2 = jnp.sum(logp2, axis=1)
    aux = {
        **quantities,
        **forward,
        "logp1_by_state": logp1,
        "logp2": logp2,
        "session_stage1": session_stage1,
        "session_stage2": session_stage2,
    }
    return jnp.sum(session_stage1), jnp.sum(session_stage2), aux


def negative_log_posterior(
    vector: jax.Array, layout: ParameterLayout, data: dict[str, jax.Array]
) -> jax.Array:
    stage1, stage2, _ = log_likelihood_parts(vector, layout, data)
    return -(stage1 + stage2 + layout.log_prior(vector))


def score_vector(
    vector: np.ndarray, layout: ParameterLayout, data: dict[str, np.ndarray]
) -> dict[str, np.ndarray | float]:
    jax_data = {key: jnp.asarray(value) for key, value in data.items()}
    scorer = _compiled_scorer(layout.k, layout.candidate.value)
    stage1, stage2, aux = scorer(jnp.asarray(vector), jax_data)
    result: dict[str, np.ndarray | float] = {
        "stage1_log_likelihood": float(stage1),
        "stage2_log_likelihood": float(stage2),
        "joint_log_likelihood": float(stage1 + stage2),
    }
    result.update({key: np.asarray(value) for key, value in aux.items()})
    return result


@lru_cache(maxsize=12)
def _compiled_scorer(k: int, candidate: str):
    layout = ParameterLayout.create(k, candidate)
    return jax.jit(lambda vector, data: log_likelihood_parts(vector, layout, data))


def smoothed_posteriors(
    logp1: np.ndarray, pi: np.ndarray, transition: np.ndarray
) -> np.ndarray:
    """Numerically stable forward-backward marginals, session by session."""

    sessions, trials, k = logp1.shape
    out = np.empty((sessions, trials, k), dtype=np.float64)
    log_a = np.log(transition)
    for session in range(sessions):
        alpha = np.empty((trials, k), dtype=np.float64)
        alpha[0] = np.log(pi) + logp1[session, 0]
        alpha[0] -= np.logaddexp.reduce(alpha[0])
        for trial in range(1, trials):
            alpha[trial] = logp1[session, trial] + np.logaddexp.reduce(
                alpha[trial - 1][:, None] + log_a, axis=0
            )
            alpha[trial] -= np.logaddexp.reduce(alpha[trial])
        beta = np.zeros((trials, k), dtype=np.float64)
        for trial in range(trials - 2, -1, -1):
            beta[trial] = np.logaddexp.reduce(
                log_a + logp1[session, trial + 1][None, :] + beta[trial + 1][None, :],
                axis=1,
            )
            beta[trial] -= np.logaddexp.reduce(beta[trial])
        log_gamma = alpha + beta
        log_gamma -= np.logaddexp.reduce(log_gamma, axis=1)[:, None]
        out[session] = np.exp(log_gamma)
    return out


def viterbi_paths(logp1: np.ndarray, pi: np.ndarray, transition: np.ndarray) -> np.ndarray:
    sessions, trials, k = logp1.shape
    paths = np.empty((sessions, trials), dtype=np.int16)
    log_a = np.log(transition)
    for session in range(sessions):
        scores = np.log(pi) + logp1[session, 0]
        back = np.empty((trials, k), dtype=np.int16)
        back[0] = -1
        for trial in range(1, trials):
            candidates = scores[:, None] + log_a
            back[trial] = np.argmax(candidates, axis=0)
            scores = logp1[session, trial] + np.max(candidates, axis=0)
        paths[session, -1] = int(np.argmax(scores))
        for trial in range(trials - 1, 0, -1):
            paths[session, trial - 1] = back[trial, paths[session, trial]]
    return paths


def full_inference(
    vector: np.ndarray, layout: ParameterLayout, data: dict[str, np.ndarray]
) -> dict[str, Any]:
    scored = score_vector(vector, layout, data)
    params = layout.constrained_numpy(vector)
    scored["smoothed"] = smoothed_posteriors(
        np.asarray(scored["logp1_by_state"]),
        np.asarray(params["pi"]),
        np.asarray(params["transition"]),
    )
    scored["viterbi"] = viterbi_paths(
        np.asarray(scored["logp1_by_state"]),
        np.asarray(params["pi"]),
        np.asarray(params["transition"]),
    )
    scored["predictive"] = np.exp(np.asarray(scored["log_predictive"]))
    return scored
