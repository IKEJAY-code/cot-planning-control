"""Separate teacher-forced and true closed-loop predictive checks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .config import FrozenConfig
from .data import TrialDataset
from .fit import FitResult
from .simulate import posterior_predictive_metrics, simulate_closed_loop


def teacher_forced_check(result: FitResult, observed: TrialDataset) -> dict[str, Any]:
    score = result.score(observed)
    trials = observed.n_sessions * observed.n_trials
    return {
        "kind": "teacher_forced_one_step_prediction",
        "stage1_log_likelihood_per_trial": float(score["stage1_log_likelihood"]) / trials,
        "stage2_log_likelihood_per_trial": float(score["stage2_log_likelihood"]) / trials,
        "joint_log_likelihood_per_trial": float(score["joint_log_likelihood"]) / trials,
        "observed_metrics": posterior_predictive_metrics(observed),
    }


def closed_loop_check(
    result: FitResult,
    observed: TrialDataset,
    *,
    frozen: FrozenConfig,
    replicates: int,
    output_dir: str | Path | None = None,
    simulator_commit: str | None = None,
) -> dict[str, Any]:
    params = result.layout.constrained_numpy(result.vector)
    task = frozen.raw["synthetic_validation"]["task"]
    base = int(frozen.raw["randomness"]["synthetic_seed_base"])
    rows: list[dict[str, float]] = []
    for replicate in range(replicates):
        def session_seeds(purpose: str) -> list[int]:
            seed = frozen.derive_seed(
                purpose=purpose,
                model=observed.model,
                condition=observed.condition,
                candidate=result.candidate,
                outer="PPC",
                inner="NA",
                k=result.k,
                index=replicate,
                base=base,
            )
            return [
                (seed + int(global_index)) % (2**32)
                for global_index in observed.global_session_index
            ]

        simulated = simulate_closed_loop(
            params,
            task=task,
            n_sessions=observed.n_sessions,
            n_trials=observed.n_trials,
            environment_seeds=session_seeds("environment"),
            latent_seeds=session_seeds("latent_state"),
            option_order_seeds=session_seeds("option_order"),
            choice_seeds=session_seeds("choice"),
            model=observed.model,
            condition=observed.condition,
        )
        rows.append(posterior_predictive_metrics(simulated.dataset))
        if output_dir is not None:
            destination = Path(output_dir)
            destination.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                destination / f"closed_loop_replicate_{replicate:04d}.npz",
                a1=simulated.dataset.a1,
                s2=simulated.dataset.s2,
                a2=simulated.dataset.a2,
                reward=simulated.dataset.reward,
                d1=simulated.dataset.d1,
                d2=simulated.dataset.d2,
                environment_seeds=simulated.environment_seeds,
                latent_seeds=simulated.latent_seeds,
                option_order_seeds=simulated.option_order_seeds,
                choice_seeds=simulated.choice_seeds,
                latent_state=simulated.latent_state,
                reward_probability=simulated.reward_probability,
            )
    metric_names = sorted(rows[0])
    summary = {
        "kind": "true_environment_closed_loop_simulation",
        "replicates": replicates,
        "environment": {
            "transition_probs": task["transition_probs"],
            "reward_drift_sigma": task["reward_drift_sigma"],
            "reward_drift_bounds": task["reward_drift_bounds"],
            "shuffle_option_order": task["shuffle_option_order"],
        },
        "randomness": {
            "synthetic_seed_base": base,
            "seed_derivation": frozen.raw["randomness"]["seed_derivation"],
            "stream_purposes": frozen.raw["randomness"]["synthetic_stream_purposes"],
        },
        "frozen_config_sha256": frozen.sha256,
        "simulator_commit": simulator_commit,
        "observed_metrics": posterior_predictive_metrics(observed),
        "simulated_metrics": {
            name: {
                "mean": float(np.nanmean([row[name] for row in rows])),
                "lower_2_5": float(np.nanpercentile([row[name] for row in rows], 2.5)),
                "upper_97_5": float(np.nanpercentile([row[name] for row in rows], 97.5)),
            }
            for name in metric_names
        },
    }
    if output_dir is not None:
        Path(output_dir, "closed_loop_summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True)
        )
    return summary
