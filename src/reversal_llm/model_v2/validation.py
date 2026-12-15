"""Prespecified model-v2 synthetic generators and prior-predictive audit helpers."""

from __future__ import annotations

from enum import Enum
from typing import Any

import numpy as np

from .config import FrozenConfig
from .simulate import SimulationResult, simulate_closed_loop


class SyntheticSignal(str, Enum):
    MODERATE = "moderate"
    STRONG = "strong"
    NO_MBR = "no_mbr"
    STRONG_MBR = "strong_mbr"


def synthetic_parameters(
    frozen: FrozenConfig,
    *,
    k: int,
    signal: SyntheticSignal | str,
) -> dict[str, Any]:
    signal = SyntheticSignal(signal).value
    section = frozen.raw["synthetic_validation"]
    shared = section["shared_parameters"]
    if signal in {"moderate", "strong"}:
        profiles = section["state_signal_generators"][signal][:k]
    else:
        frozen_k = int(section["primary_delta_cvll_generators"]["k"])
        if k != frozen_k:
            raise ValueError(f"Frozen {signal} generator requires K={frozen_k}, received K={k}")
        profiles = section["primary_delta_cvll_generators"][signal]
    profile = np.asarray(profiles, dtype=np.float64)
    if profile.shape != (k, 4):
        raise ValueError(f"Frozen {signal} generator does not define {k} controller profiles")
    q = float(shared["self_transition_probability"])
    transition = np.full((k, k), (1.0 - q) / max(k - 1, 1), dtype=np.float64)
    np.fill_diagonal(transition, q if k > 1 else 1.0)
    return {
        "alpha1": float(shared["alpha1"]),
        "alpha2": float(shared["alpha2"]),
        "lambda": float(shared["lambda"]),
        "alpha_c1": float(shared["alpha_c1"]),
        "alpha_o": float(shared["alpha_o"]),
        "alpha_c2": float(shared["alpha_c2"]),
        "beta_mbr": profile[:, 0],
        "beta_mfr": profile[:, 1],
        "beta_mbc": profile[:, 2],
        "beta_mfc": profile[:, 3],
        "bias1": np.asarray(section["state_semantic_bias_template"][:k], dtype=np.float64),
        "beta_r2": float(shared["beta_r2"]),
        "beta_c2": float(shared["beta_c2"]),
        "bias2": np.asarray([shared["stage2_bias"]["RED"], shared["stage2_bias"]["BLUE"]]),
        "rho1": float(shared["rho1"]),
        "rho2": float(shared["rho2"]),
        "pi": np.full(k, 1.0 / k, dtype=np.float64),
        "transition": transition,
        "q": np.diag(transition),
    }


def generate_frozen_synthetic(
    frozen: FrozenConfig,
    *,
    k: int,
    signal: SyntheticSignal | str,
    replicate: int,
    model: str = "synthetic-model-v2",
) -> SimulationResult:
    signal = SyntheticSignal(signal).value
    params = synthetic_parameters(frozen, k=k, signal=signal)
    task = frozen.raw["synthetic_validation"]["task"]
    n_sessions = int(task["sessions"])
    n_trials = int(task["trials_per_session"])
    base = int(frozen.raw["randomness"]["synthetic_seed_base"])

    def seeds(purpose: str) -> list[int]:
        replicate_seed = frozen.derive_seed(
            purpose=purpose,
            model=model,
            condition=signal,
            candidate="full",
            outer="NA",
            inner="NA",
            k=k,
            index=replicate,
            base=base,
        )
        return [(replicate_seed + global_index) % (2**32) for global_index in range(1, n_sessions + 1)]

    return simulate_closed_loop(
        params,
        task=task,
        n_sessions=n_sessions,
        n_trials=n_trials,
        environment_seeds=seeds("environment"),
        latent_seeds=seeds("latent_state"),
        option_order_seeds=seeds("option_order"),
        choice_seeds=seeds("choice"),
        model=model,
        condition=signal,
    )


def prior_predictive_audit(
    *,
    k: int,
    replicates: int = 1000,
    sessions: int = 50,
    trials: int = 250,
    seed: int = 27182818,
) -> dict[str, Any]:
    """Audit identical q target/strength across K before fitting real data."""

    if k == 1:
        return {
            "k": 1,
            "replicates": replicates,
            "self_transition_mode": 1.0,
            "minimum_free_concentration": None,
            "mean_occupancy": [1.0],
            "mean_self_transition": [1.0],
            "mean_dwell": [float(trials)],
        }
    rng = np.random.default_rng(seed + k)
    occupancy_rows = []
    diagonal_rows = []
    dwell_rows = []
    alpha_pi = np.full(k, 1.0 + 2.0 / k)
    alpha_v = np.full(k - 1, 1.0 + 2.0 / (k - 1))
    for _ in range(replicates):
        pi = rng.dirichlet(alpha_pi)
        q = rng.beta(9.0, 3.0, k)
        transition = np.zeros((k, k), dtype=np.float64)
        for state in range(k):
            destinations = [other for other in range(k) if other != state]
            transition[state, state] = q[state]
            transition[state, destinations] = (1.0 - q[state]) * rng.dirichlet(alpha_v)
        counts = np.zeros(k, dtype=np.float64)
        runs: list[list[int]] = [[] for _ in range(k)]
        for _session in range(sessions):
            state = int(rng.choice(k, p=pi))
            length = 0
            for _trial in range(trials):
                counts[state] += 1
                length += 1
                next_state = int(rng.choice(k, p=transition[state]))
                if next_state != state:
                    runs[state].append(length)
                    length = 0
                state = next_state
            if length:
                runs[state].append(length)
        occupancy_rows.append(counts / counts.sum())
        diagonal_rows.append(q)
        dwell_rows.append([np.mean(values) if values else np.nan for values in runs])
    return {
        "k": k,
        "replicates": replicates,
        "self_transition_mode": 0.8,
        "minimum_free_concentration": float(min(9.0, 3.0, np.min(alpha_pi), np.min(alpha_v))),
        "mean_occupancy": np.nanmean(occupancy_rows, axis=0).tolist(),
        "mean_self_transition": np.nanmean(diagonal_rows, axis=0).tolist(),
        "mean_dwell": np.nanmean(dwell_rows, axis=0).tolist(),
    }
