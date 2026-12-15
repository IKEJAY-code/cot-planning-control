"""Leakage-safe within-fit restart alignment and state summaries."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cmp_to_key
from itertools import permutations

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score

from .core import full_inference
from .data import TrialDataset
from .fit import FitResult, RestartRecord


PROFILE_FIELDS = ("beta_mbr", "beta_mfr", "beta_mbc", "beta_mfc")


def controller_profiles(result: FitResult, vector: np.ndarray | None = None) -> np.ndarray:
    constrained = result.layout.constrained_numpy(result.vector if vector is None else vector)
    profiles = np.stack([np.asarray(constrained[field]) for field in PROFILE_FIELDS], axis=1)
    return profiles.astype(np.float64)


def normalized_profiles(profiles: np.ndarray, *, minimum_norm: float = 1e-8) -> np.ndarray:
    norms = np.linalg.norm(profiles, axis=1)
    if np.any(norms < minimum_norm):
        raise ValueError("Controller profile norm is below the frozen alignment tolerance")
    return profiles / norms[:, None]


def canonical_order(profiles: np.ndarray, *, tie_tolerance: float = 1e-8) -> np.ndarray:
    profiles = np.asarray(profiles, dtype=np.float64)
    for first in range(len(profiles)):
        for second in range(first + 1, len(profiles)):
            if np.all(np.abs(profiles[first] - profiles[second]) <= tie_tolerance):
                raise ValueError("Complete controller-profile tie fails canonical state alignment")

    def compare(first: int, second: int) -> int:
        for field in range(profiles.shape[1]):
            difference = profiles[first, field] - profiles[second, field]
            if abs(difference) > tie_tolerance:
                return -1 if difference > 0 else 1
        return 0

    return np.asarray(sorted(range(len(profiles)), key=cmp_to_key(compare)), dtype=np.int64)


def hungarian_profile_alignment(reference: np.ndarray, candidate: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ref = normalized_profiles(reference)
    other = normalized_profiles(candidate)
    cost = 1.0 - ref @ other.T
    rows, cols = linear_sum_assignment(cost)
    optimal_cost = float(cost[rows, cols].sum())
    optimal_assignments = (
        assignment
        for assignment in permutations(range(len(ref)))
        if abs(sum(cost[row, col] for row, col in enumerate(assignment)) - optimal_cost) <= 1e-12
    )
    permutation = np.asarray(min(optimal_assignments), dtype=np.int64)
    cosine = 1.0 - cost[np.arange(len(ref)), permutation]
    return permutation, cosine


@dataclass(frozen=True)
class RestartAlignment:
    restart_index: int
    objective_distance_per_trial: float
    minimum_profile_cosine: float
    path_ari: float
    in_best_basin: bool
    stable: bool


def audit_restart_alignment(
    result: FitResult,
    dataset: TrialDataset,
    *,
    basin_tolerance_per_trial: float = 1e-4,
    minimum_cosine: float = 0.95,
    minimum_path_ari: float = 0.80,
) -> list[RestartAlignment]:
    valid = [record for record in result.restarts if record.valid]
    if not valid:
        return []
    reference_record = min(valid, key=lambda record: (record.objective, record.index))
    reference_vector = np.asarray(reference_record.final_vector, dtype=np.float64)
    reference_profiles = controller_profiles(result, reference_vector)
    reference_path = np.asarray(
        full_inference(reference_vector, result.layout, dataset.as_jax_dict())["viterbi"]
    )
    n_trials = dataset.n_sessions * dataset.n_trials
    rows: list[RestartAlignment] = []
    for record in valid:
        vector = np.asarray(record.final_vector, dtype=np.float64)
        profiles = controller_profiles(result, vector)
        permutation, cosine = hungarian_profile_alignment(reference_profiles, profiles)
        path = np.asarray(full_inference(vector, result.layout, dataset.as_jax_dict())["viterbi"])
        inverse = np.empty_like(permutation)
        inverse[permutation] = np.arange(len(permutation))
        aligned_path = inverse[path]
        ari = float(adjusted_rand_score(reference_path.ravel(), aligned_path.ravel()))
        distance = (record.objective - reference_record.objective) / n_trials
        in_basin = distance <= basin_tolerance_per_trial
        stable = in_basin and float(np.min(cosine)) >= minimum_cosine and ari >= minimum_path_ari
        rows.append(
            RestartAlignment(
                restart_index=record.index,
                objective_distance_per_trial=float(distance),
                minimum_profile_cosine=float(np.min(cosine)),
                path_ari=ari,
                in_best_basin=in_basin,
                stable=stable,
            )
        )
    return rows


def session_state_summaries(smoothed: np.ndarray, viterbi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return occupancy and contiguous Viterbi dwell; unvisited dwell stays NaN."""

    occupancy = np.mean(smoothed, axis=1)
    sessions, _, k = smoothed.shape
    dwell = np.full((sessions, k), np.nan, dtype=np.float64)
    for session in range(sessions):
        path = viterbi[session]
        starts = np.r_[0, 1 + np.flatnonzero(path[1:] != path[:-1])]
        stops = np.r_[starts[1:], len(path)]
        states = path[starts]
        lengths = stops - starts
        for state in range(k):
            selected = lengths[states == state]
            if len(selected):
                dwell[session, state] = float(np.mean(selected))
    return occupancy, dwell
