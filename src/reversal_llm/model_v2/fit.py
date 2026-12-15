"""Deterministic multi-start MAP fitting for model-v2."""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Iterable

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

from .core import full_inference, log_likelihood_parts, negative_log_posterior, score_vector
from .data import TrialDataset
from .parameters import Candidate, ParameterLayout

jax.config.update("jax_enable_x64", True)


@dataclass(frozen=True)
class OptimizerSettings:
    method: str = "L-BFGS-B"
    maxiter: int = 5000
    ftol: float = 1e-12
    gtol: float = 1e-6
    maxls: int = 50
    valid_gradient_infinity_norm_max: float = 1e-5


@dataclass
class RestartRecord:
    index: int
    seed: int | None
    initial_vector: list[float]
    final_vector: list[float]
    objective: float
    success: bool
    valid: bool
    status: int
    message: str
    iterations: int
    function_evaluations: int
    gradient_infinity_norm: float
    elapsed_seconds: float


@dataclass
class FitResult:
    layout: ParameterLayout
    vector: np.ndarray
    objective: float
    restarts: list[RestartRecord]
    stage1_log_likelihood: float
    stage2_log_likelihood: float
    joint_log_likelihood: float
    log_prior: float
    n_sessions: int
    n_trials_per_session: int
    model: str
    condition: str
    input_sha256: str
    global_session_indices: list[int]
    environment_seeds: list[int]

    @property
    def candidate(self) -> str:
        return self.layout.candidate.value

    @property
    def k(self) -> int:
        return self.layout.k

    def score(self, dataset: TrialDataset) -> dict[str, Any]:
        return score_vector(self.vector, self.layout, dataset.as_jax_dict())

    def infer(self, dataset: TrialDataset) -> dict[str, Any]:
        return full_inference(self.vector, self.layout, dataset.as_jax_dict())

    def metadata(self) -> dict[str, Any]:
        return {
            "model_version": "model-v2",
            "candidate": self.candidate,
            "k": self.k,
            "objective": self.objective,
            "stage1_log_likelihood": self.stage1_log_likelihood,
            "stage2_log_likelihood": self.stage2_log_likelihood,
            "joint_log_likelihood": self.joint_log_likelihood,
            "log_prior": self.log_prior,
            "n_sessions": self.n_sessions,
            "n_trials_per_session": self.n_trials_per_session,
            "model": self.model,
            "condition": self.condition,
            "input_sha256": self.input_sha256,
            "global_session_indices": self.global_session_indices,
            "environment_seeds": self.environment_seeds,
            "parameter_count": self.layout.size,
            "constrained_parameters": self.layout.constrained_numpy(self.vector),
        }

    def save(self, directory: str | Path) -> None:
        output = Path(directory)
        output.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(output / "fit_parameters.npz", raw_vector=self.vector)
        (output / "fit_summary.json").write_text(json.dumps(self.metadata(), indent=2, sort_keys=True))
        with (output / "restarts.jsonl").open("w") as handle:
            for record in self.restarts:
                handle.write(json.dumps(asdict(record), sort_keys=True) + "\n")

    @classmethod
    def load(cls, directory: str | Path) -> "FitResult":
        source = Path(directory)
        summary = json.loads((source / "fit_summary.json").read_text())
        vector = np.load(source / "fit_parameters.npz")["raw_vector"]
        records = [
            RestartRecord(**json.loads(line))
            for line in (source / "restarts.jsonl").read_text().splitlines()
            if line.strip()
        ]
        layout = ParameterLayout.create(summary["k"], summary["candidate"])
        return cls(
            layout=layout,
            vector=np.asarray(vector, dtype=np.float64),
            objective=float(summary["objective"]),
            restarts=records,
            stage1_log_likelihood=float(summary["stage1_log_likelihood"]),
            stage2_log_likelihood=float(summary["stage2_log_likelihood"]),
            joint_log_likelihood=float(summary["joint_log_likelihood"]),
            log_prior=float(summary["log_prior"]),
            n_sessions=int(summary["n_sessions"]),
            n_trials_per_session=int(summary["n_trials_per_session"]),
            model=str(summary["model"]),
            condition=str(summary["condition"]),
            input_sha256=str(summary["input_sha256"]),
            global_session_indices=[int(value) for value in summary["global_session_indices"]],
            environment_seeds=[int(value) for value in summary["environment_seeds"]],
        )


def _objective_functions(layout: ParameterLayout, dataset: TrialDataset):
    data = {key: jnp.asarray(value) for key, value in dataset.as_jax_dict().items()}
    value_and_grad = _compiled_value_and_grad(layout.k, layout.candidate.value)

    def evaluate(vector: np.ndarray) -> tuple[float, np.ndarray]:
        value, gradient = value_and_grad(jnp.asarray(vector, dtype=jnp.float64), data)
        return float(value), np.asarray(gradient, dtype=np.float64)

    # Compile before entering scipy or any optional parallel execution.
    evaluate(layout.neutral_vector())
    return evaluate


@lru_cache(maxsize=12)
def _compiled_value_and_grad(k: int, candidate: str):
    layout = ParameterLayout.create(k, candidate)
    return jax.jit(
        jax.value_and_grad(lambda vector, data: negative_log_posterior(vector, layout, data))
    )


def fit_map(
    dataset: TrialDataset,
    *,
    k: int,
    candidate: Candidate | str,
    seeds: Iterable[int],
    n_starts: int,
    settings: OptimizerSettings | None = None,
    progress_callback: Callable[[RestartRecord], None] | None = None,
) -> FitResult:
    """Fit one K/candidate with the exact deterministic-plus-random start contract."""

    settings = settings or OptimizerSettings()
    layout = ParameterLayout.create(k, candidate)
    seed_list = list(seeds)
    if len(seed_list) < max(0, n_starts - 1):
        raise ValueError("One distinct frozen seed is required for every random restart")
    used_seeds = seed_list[: max(0, n_starts - 1)]
    if len(set(used_seeds)) != len(used_seeds):
        raise ValueError("Random restart seeds must be distinct within a fit")
    evaluate = _objective_functions(layout, dataset)
    records: list[RestartRecord] = []
    for start_index in range(n_starts):
        seed = None if start_index == 0 else int(seed_list[start_index - 1])
        initial = layout.neutral_vector() if seed is None else layout.random_vector(seed)
        started = time.monotonic()
        result = minimize(
            evaluate,
            initial,
            jac=True,
            method=settings.method,
            options={
                "maxiter": settings.maxiter,
                "ftol": settings.ftol,
                "gtol": settings.gtol,
                "maxls": settings.maxls,
            },
        )
        final_value, final_gradient = evaluate(np.asarray(result.x, dtype=np.float64))
        gradient_norm = float(np.max(np.abs(final_gradient)))
        finite = bool(
            np.isfinite(final_value)
            and np.isfinite(final_gradient).all()
            and np.isfinite(result.x).all()
        )
        valid = finite and (bool(result.success) or gradient_norm <= settings.valid_gradient_infinity_norm_max)
        record = RestartRecord(
            index=start_index,
            seed=seed,
            initial_vector=initial.tolist(),
            final_vector=np.asarray(result.x, dtype=np.float64).tolist(),
            objective=final_value,
            success=bool(result.success),
            valid=valid,
            status=int(result.status),
            message=str(result.message),
            iterations=int(getattr(result, "nit", -1)),
            function_evaluations=int(getattr(result, "nfev", -1)),
            gradient_infinity_norm=gradient_norm,
            elapsed_seconds=float(time.monotonic() - started),
        )
        records.append(record)
        if progress_callback is not None:
            progress_callback(record)
    valid_records = [record for record in records if record.valid]
    if not valid_records:
        raise RuntimeError(f"All {n_starts} model-v2 restarts were invalid for K={k}, {candidate}")
    best = min(valid_records, key=lambda record: (record.objective, record.index))
    vector = np.asarray(best.final_vector, dtype=np.float64)
    scores = score_vector(vector, layout, dataset.as_jax_dict())
    log_prior = float(layout.log_prior(jnp.asarray(vector)))
    return FitResult(
        layout=layout,
        vector=vector,
        objective=best.objective,
        restarts=records,
        stage1_log_likelihood=float(scores["stage1_log_likelihood"]),
        stage2_log_likelihood=float(scores["stage2_log_likelihood"]),
        joint_log_likelihood=float(scores["joint_log_likelihood"]),
        log_prior=log_prior,
        n_sessions=dataset.n_sessions,
        n_trials_per_session=dataset.n_trials,
        model=dataset.model,
        condition=dataset.condition,
        input_sha256=dataset.source_sha256,
        global_session_indices=[int(value) for value in dataset.global_session_index],
        environment_seeds=[int(value) for value in dataset.environment_seed],
    )


def finite_difference_gradient(
    dataset: TrialDataset,
    layout: ParameterLayout,
    vector: np.ndarray,
    *,
    epsilon: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    evaluate = _objective_functions(layout, dataset)
    _, analytic = evaluate(vector)
    numeric = np.empty_like(vector)
    for index in range(len(vector)):
        plus = vector.copy()
        minus = vector.copy()
        plus[index] += epsilon
        minus[index] -= epsilon
        numeric[index] = (evaluate(plus)[0] - evaluate(minus)[0]) / (2.0 * epsilon)
    return analytic, numeric


def restart_basin_fraction(result: FitResult, *, tolerance_nats_per_trial: float = 1e-4) -> float:
    valid = [record for record in result.restarts if record.valid]
    if not valid:
        return math.nan
    best = min(record.objective for record in valid)
    tolerance = tolerance_nats_per_trial * result.n_sessions * result.n_trials_per_session
    return sum(record.objective - best <= tolerance for record in valid) / len(result.restarts)
