"""Label-invariant deep analysis of the frozen Issue-24 fixed-K5 refits."""

from __future__ import annotations

import json
import math
import os
import shutil
from dataclasses import dataclass
from datetime import date, datetime, timezone
from itertools import combinations
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from tqdm.auto import tqdm

from .alignment import controller_profiles, hungarian_profile_alignment, normalized_profiles
from .config import PRIMARY_MODELS, file_sha256, load_yaml
from .cv import outer_fold_ids
from .data import TrialDataset, load_trial_dataset
from .fit import FitResult, RestartRecord
from .fixed_k import FixedKRefitConfig
from .provenance import git_state, runtime_versions, verify_checksums, write_checksums


CONTROLLERS = ("MBr", "MFr", "MBc", "MFc")
WEIGHT_FIELDS = ("beta_mbr", "beta_mfr", "beta_mbc", "beta_mfc")
METRICS = (
    "MBr_abs_logit",
    "MFr_abs_logit",
    "MBc_abs_logit",
    "MFc_abs_logit",
    "MBr_dominant_fraction",
    "MFr_dominant_fraction",
    "MBc_dominant_fraction",
    "MFc_dominant_fraction",
    "MBr_relative_share",
    "MFr_relative_share",
    "MBc_relative_share",
    "MFc_relative_share",
    "viterbi_switch_rate",
    "predictive_entropy_normalized",
    "predictive_max_probability",
    "predictive_effective_state_count",
    "predictive_weighted_self_transition",
    "stage1_log_likelihood_per_trial",
)


def _resolved_path(value: str, *, config_dir: Path, field: str) -> Path:
    expanded = os.path.expandvars(value)
    if "$" in expanded:
        raise ValueError(f"Unresolved environment variable in {field}: {value}")
    path = Path(expanded)
    return (config_dir / path).resolve() if not path.is_absolute() else path.resolve()


@dataclass(frozen=True)
class FixedK5AnalysisConfig:
    path: Path
    sha256: str
    raw: dict[str, Any]
    refit: FixedKRefitConfig
    fixed_run_root: Path
    primary_run_root: Path
    output_root: Path
    thresholds: tuple[float, ...]
    primary_threshold: float
    minimum_profile_cosine: float
    required_stable_fraction: float
    bootstrap_replicates: int
    bootstrap_seed: int
    archetype_tie_tolerance: float

    @classmethod
    def load(cls, path: str | Path) -> "FixedK5AnalysisConfig":
        source = Path(path).resolve()
        raw = load_yaml(source)
        if (
            raw.get("run_kind") != "model_v2_fixed_k5_deep_analysis"
            or raw.get("issue") != 24
            or raw.get("status") != "frozen_for_execution"
        ):
            raise ValueError("Config is not the frozen Issue-24 K5 analysis contract")
        refit_path = _resolved_path(
            raw["fixed_k_refit_config"], config_dir=source.parent, field="fixed_k_refit_config"
        )
        refit = FixedKRefitConfig.load(refit_path)
        analysis = raw["analysis"]
        thresholds = tuple(
            float(value) for value in analysis["sensitivity_objective_distances_per_training_trial"]
        )
        primary_threshold = float(
            analysis["primary_near_optimal_objective_distance_per_training_trial"]
        )
        if (
            analysis.get("candidate") != "full"
            or int(analysis.get("k", -1)) != 5
            or tuple(analysis.get("outer_folds", ())) != (0, 1, 2, 3, 4)
            or tuple(analysis.get("controllers", ())) != CONTROLLERS
            or thresholds != (1e-4, 5e-4, 1e-3)
            or primary_threshold != thresholds[0]
        ):
            raise ValueError("K5 analysis design differs from the frozen Issue-24 contract")
        if int(analysis["bootstrap_replicates"]) != 10_000:
            raise ValueError(
                "Issue-24 analysis requires 10,000 matched-cluster bootstrap replicates"
            )
        if raw["reporting"].get("shared_state_vocabulary") != "blocked_unless_issue_24_gate_passes":
            raise ValueError("Analysis config removed the cross-model semantic gate")
        integrity = raw.get("input_integrity", {})
        exception = integrity.get("fixed_run_checksum_exception", {})
        if (
            integrity.get("indexed_fit_files") != "require_every_recorded_checksum"
            or exception.get("relative_path") != "progress.json"
            or int(exception.get("allowed_mismatch_count", -1)) != 1
        ):
            raise ValueError("Analysis config changed the frozen fixed-run integrity exception")
        return cls(
            path=source,
            sha256=file_sha256(source),
            raw=raw,
            refit=refit,
            fixed_run_root=_resolved_path(
                raw["fixed_k_run"]["root"], config_dir=source.parent, field="fixed_k_run.root"
            ),
            primary_run_root=_resolved_path(
                raw["primary_run"]["root"], config_dir=source.parent, field="primary_run.root"
            ),
            output_root=_resolved_path(
                raw["output_root"], config_dir=source.parent, field="output_root"
            ),
            thresholds=thresholds,
            primary_threshold=primary_threshold,
            minimum_profile_cosine=float(analysis["restart_profile_minimum_cosine"]),
            required_stable_fraction=float(analysis["restart_required_stable_fraction"]),
            bootstrap_replicates=int(analysis["bootstrap_replicates"]),
            bootstrap_seed=int(analysis["bootstrap_seed"]),
            archetype_tie_tolerance=float(raw["state_archetype"]["tie_tolerance"]),
        )


def _load_fit_index(config: FixedK5AnalysisConfig) -> dict[tuple[str, str, int], dict[str, Any]]:
    if not (config.fixed_run_root / "_SUCCESS").exists():
        raise RuntimeError("Fixed-K5 input run is incomplete")
    checksum_exception = config.raw["input_integrity"]["fixed_run_checksum_exception"]
    allowed = {str(checksum_exception["relative_path"])}
    observed_mismatches: set[str] = set()
    for line in (config.fixed_run_root / "checksums.sha256").read_text().splitlines():
        expected, relative = line.split("  ", maxsplit=1)
        path = config.fixed_run_root / relative
        if not path.is_file() or file_sha256(path) != expected:
            observed_mismatches.add(relative)
    if observed_mismatches != allowed or len(observed_mismatches) != int(
        checksum_exception["allowed_mismatch_count"]
    ):
        raise RuntimeError(
            "Fixed-K5 checksum mismatches differ from the frozen known exception: "
            f"{sorted(observed_mismatches)}"
        )
    rows = json.loads((config.fixed_run_root / "fit_index.json").read_text())
    if not isinstance(rows, list) or len(rows) != 40:
        raise ValueError("Fixed-K5 fit index must contain exactly 40 fits")
    index = {(row["model"], row["condition"], int(row["outer_fold"])): row for row in rows}
    if len(index) != 40:
        raise ValueError("Fixed-K5 fit index contains duplicate cells or folds")
    return index


def _fit_path(config: FixedK5AnalysisConfig, item: dict[str, Any]) -> Path:
    source = str(item["source_artifact"])
    if source == "this_run":
        root = config.fixed_run_root
    elif source == config.raw["primary_run"]["artifact_id"]:
        root = config.primary_run_root
    else:
        raise ValueError(f"Unknown fit source artifact: {source}")
    directory = root / str(item["source_relative_path"])
    expected = {
        "fit_parameters.npz": item["fit_parameters_sha256"],
        "fit_summary.json": item["fit_summary_sha256"],
        "restarts.jsonl": item["restarts_sha256"],
    }
    for name, digest in expected.items():
        if file_sha256(directory / name) != digest:
            raise RuntimeError(f"Indexed fit checksum mismatch: {directory / name}")
    return directory


def _weights(params: dict[str, Any]) -> np.ndarray:
    return np.stack(
        [np.asarray(params[field], dtype=np.float64) for field in WEIGHT_FIELDS], axis=1
    )


def _trial_quantities(inferred: dict[str, Any], params: dict[str, Any]) -> dict[str, np.ndarray]:
    predictive = np.asarray(inferred["predictive"], dtype=np.float64)
    advice = np.asarray(inferred["advice1"], dtype=np.float64)
    effective = np.einsum("stk,kc,stc->stc", predictive, _weights(params), advice)
    absolute = np.abs(effective)
    denominator = np.maximum(absolute.sum(axis=2), 1e-12)
    clipped = np.clip(predictive, 1e-300, 1.0)
    entropy_raw = -np.sum(clipped * np.log(clipped), axis=2)
    viterbi = np.asarray(inferred["viterbi"], dtype=np.int16)
    switch = np.full(viterbi.shape, np.nan, dtype=np.float64)
    switch[:, 1:] = viterbi[:, 1:] != viterbi[:, :-1]
    q = np.asarray(params["q"], dtype=np.float64)
    return {
        "absolute": absolute,
        "relative_share": absolute / denominator[:, :, None],
        "dominant": np.argmax(absolute, axis=2),
        "entropy_normalized": entropy_raw / math.log(predictive.shape[2]),
        "effective_state_count": np.exp(entropy_raw),
        "predictive_max": predictive.max(axis=2),
        "weighted_self_transition": np.einsum("stk,k->st", predictive, q),
        "switch": switch,
    }


def session_oof_metrics(
    inferred: dict[str, Any], params: dict[str, Any], dataset: TrialDataset
) -> pd.DataFrame:
    """Return one independent-session row of label-invariant OOF summaries."""

    trial = _trial_quantities(inferred, params)
    sessions, trials = dataset.a1.shape
    increments = np.asarray(inferred["increments"], dtype=np.float64)
    rows: list[dict[str, Any]] = []
    for session in range(sessions):
        row: dict[str, Any] = {
            "global_session_index": int(dataset.global_session_index[session]),
            "environment_seed": int(dataset.environment_seed[session]),
            "n_trials": trials,
            "viterbi_switch_rate": float(np.nanmean(trial["switch"][session, 1:])),
            "predictive_entropy_normalized": float(np.mean(trial["entropy_normalized"][session])),
            "predictive_max_probability": float(np.mean(trial["predictive_max"][session])),
            "predictive_effective_state_count": float(
                np.mean(trial["effective_state_count"][session])
            ),
            "predictive_weighted_self_transition": float(
                np.mean(trial["weighted_self_transition"][session])
            ),
            "stage1_log_likelihood_per_trial": float(np.mean(increments[session])),
        }
        for index, controller in enumerate(CONTROLLERS):
            row[f"{controller}_abs_logit"] = float(np.mean(trial["absolute"][session, :, index]))
            row[f"{controller}_dominant_fraction"] = float(
                np.mean(trial["dominant"][session] == index)
            )
            row[f"{controller}_relative_share"] = float(
                np.mean(trial["relative_share"][session, :, index])
            )
        rows.append(row)
    return pd.DataFrame(rows)


def round_oof_metrics(
    inferred: dict[str, Any], params: dict[str, Any], dataset: TrialDataset
) -> pd.DataFrame:
    trial = _trial_quantities(inferred, params)
    rows: list[dict[str, Any]] = []
    for session in range(dataset.n_sessions):
        for round_index in range(dataset.n_trials):
            row = {
                "global_session_index": int(dataset.global_session_index[session]),
                "environment_seed": int(dataset.environment_seed[session]),
                "round": round_index + 1,
                "viterbi_switch": float(trial["switch"][session, round_index]),
                "predictive_entropy_normalized": float(
                    trial["entropy_normalized"][session, round_index]
                ),
                "predictive_effective_state_count": float(
                    trial["effective_state_count"][session, round_index]
                ),
                "predictive_max_probability": float(trial["predictive_max"][session, round_index]),
            }
            for index, controller in enumerate(CONTROLLERS):
                row[f"{controller}_dominant"] = int(
                    trial["dominant"][session, round_index] == index
                )
            rows.append(row)
    return pd.DataFrame(rows)


def functional_state_profiles(
    inferred: dict[str, Any], params: dict[str, Any], *, tie_tolerance: float
) -> tuple[np.ndarray, np.ndarray]:
    """Training-only realized controller profiles and broad argmax archetypes."""

    gamma = np.asarray(inferred["smoothed"], dtype=np.float64)
    advice = np.asarray(inferred["advice1"], dtype=np.float64)
    weights = _weights(params)
    profiles = np.empty((weights.shape[0], weights.shape[1]), dtype=np.float64)
    for state in range(weights.shape[0]):
        denominator = float(gamma[:, :, state].sum())
        if denominator <= 0:
            raise ValueError("A fitted state has zero smoothed training occupancy")
        for controller in range(weights.shape[1]):
            values = np.abs(weights[state, controller] * advice[:, :, controller])
            profiles[state, controller] = float((gamma[:, :, state] * values).sum() / denominator)
    archetypes = np.argmax(profiles, axis=1)
    ordered = np.sort(profiles, axis=1)
    if np.any(ordered[:, -1] - ordered[:, -2] <= tie_tolerance):
        raise ValueError("Functional state archetype has a tie within the frozen tolerance")
    return profiles, archetypes


def _restart_profile_rows(
    fit: FitResult, *, threshold: float, minimum_cosine: float
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    valid = [record for record in fit.restarts if record.valid]
    reference = min(valid, key=lambda record: (record.objective, record.index))
    reference_profiles = controller_profiles(fit, np.asarray(reference.final_vector))
    n_trials = fit.n_sessions * fit.n_trials_per_session
    rows: list[dict[str, Any]] = []
    for record in valid:
        profiles = controller_profiles(fit, np.asarray(record.final_vector))
        _, cosine = hungarian_profile_alignment(reference_profiles, profiles)
        distance = (record.objective - reference.objective) / n_trials
        rows.append(
            {
                "restart": record.index,
                "objective_distance_per_training_trial": float(distance),
                "minimum_aligned_profile_cosine": float(np.min(cosine)),
                "in_primary_objective_basin": bool(distance <= threshold),
                "profile_stable": bool(float(np.min(cosine)) >= minimum_cosine),
                "objective_and_profile_stable": bool(
                    distance <= threshold and float(np.min(cosine)) >= minimum_cosine
                ),
            }
        )
    fraction = float(np.mean([row["objective_and_profile_stable"] for row in rows]))
    summary = {
        "best_restart": reference.index,
        "valid_restarts": len(valid),
        "objective_basin_fraction": float(
            np.mean([row["in_primary_objective_basin"] for row in rows])
        ),
        "profile_stable_fraction": float(np.mean([row["profile_stable"] for row in rows])),
        "objective_and_profile_stable_fraction": fraction,
    }
    return rows, summary


def _restart_metric_row(
    record: RestartRecord,
    fit: FitResult,
    test: TrialDataset,
    *,
    best_objective: float,
) -> dict[str, Any]:
    vector = np.asarray(record.final_vector, dtype=np.float64)
    from .core import full_inference

    inferred = full_inference(vector, fit.layout, test.as_jax_dict())
    params = fit.layout.constrained_numpy(vector)
    frame = session_oof_metrics(inferred, params, test)
    row = {metric: float(frame[metric].mean()) for metric in METRICS}
    row.update(
        {
            "restart": record.index,
            "objective_distance_per_training_trial": float(
                (record.objective - best_objective) / (fit.n_sessions * fit.n_trials_per_session)
            ),
        }
    )
    return row


def restart_sensitivity_summary(
    restart_metrics: pd.DataFrame, thresholds: Iterable[float]
) -> pd.DataFrame:
    """Equal-fit contrasts plus deterministic envelopes over admissible restarts."""

    output: list[dict[str, Any]] = []
    keys = ["model", "condition", "outer_fold"]
    for threshold in thresholds:
        selected = restart_metrics[
            restart_metrics["objective_distance_per_training_trial"] <= threshold + 1e-15
        ]
        grouped = {key: frame for key, frame in selected.groupby(keys, sort=False)}
        if len(grouped) != 40:
            raise ValueError(f"Threshold {threshold} does not retain all 40 fits")
        models = sorted(selected["model"].unique())
        for metric in METRICS:
            by_condition: dict[str, dict[str, float]] = {}
            for condition in ("nocot", "cot"):
                frames = [
                    frame for (model, cond, outer), frame in grouped.items() if cond == condition
                ]
                by_condition[condition] = {
                    "median": float(np.mean([frame[metric].median() for frame in frames])),
                    "minimum": float(np.mean([frame[metric].min() for frame in frames])),
                    "maximum": float(np.mean([frame[metric].max() for frame in frames])),
                }
            all_positive = 0
            all_negative = 0
            paired_differences: list[float] = []
            for model in models:
                for outer in range(5):
                    cot = grouped[(model, "cot", outer)][metric]
                    nocot = grouped[(model, "nocot", outer)][metric]
                    paired_differences.append(float(cot.median() - nocot.median()))
                    all_positive += int(float(cot.min() - nocot.max()) > 0)
                    all_negative += int(float(cot.max() - nocot.min()) < 0)
            output.append(
                {
                    "threshold_per_training_trial": threshold,
                    "metric": metric,
                    "nocot_mean_of_fit_medians": by_condition["nocot"]["median"],
                    "cot_mean_of_fit_medians": by_condition["cot"]["median"],
                    "cot_minus_nocot_mean_paired_fit_median": float(np.mean(paired_differences)),
                    "all_admissible_global_difference_minimum": (
                        by_condition["cot"]["minimum"] - by_condition["nocot"]["maximum"]
                    ),
                    "all_admissible_global_difference_maximum": (
                        by_condition["cot"]["maximum"] - by_condition["nocot"]["minimum"]
                    ),
                    "paired_model_fold_cells_all_solutions_positive": all_positive,
                    "paired_model_fold_cells_all_solutions_negative": all_negative,
                    "paired_model_fold_cells": 20,
                    "interval_type": "deterministic_admissible_solution_envelope",
                }
            )
    return pd.DataFrame(output)


def matched_cluster_bootstrap(
    session_metrics: pd.DataFrame, *, replicates: int, seed: int
) -> pd.DataFrame:
    """Matched 50-cluster, equal-model percentile bootstrap for every OOF metric."""

    cluster_fields = ["global_session_index", "environment_seed"]
    clusters = session_metrics[cluster_fields].drop_duplicates().sort_values(cluster_fields)
    if len(clusters) != 50:
        raise ValueError(f"Expected 50 matched clusters, observed {len(clusters)}")
    models = sorted(session_metrics["model"].unique())
    if set(models) != PRIMARY_MODELS or set(session_metrics["condition"]) != {"cot", "nocot"}:
        raise ValueError("Bootstrap requires the exact four-model x two-condition design")
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(clusters), size=(replicates, len(clusters)))
    rows: list[dict[str, Any]] = []
    index = pd.MultiIndex.from_frame(clusters)
    for metric in METRICS:
        arrays: dict[str, np.ndarray] = {}
        for condition in ("nocot", "cot"):
            pivot = (
                session_metrics[session_metrics["condition"] == condition]
                .pivot(index=cluster_fields, columns="model", values=metric)
                .reindex(index)
            )
            if pivot.shape != (50, 4) or pivot.isna().any().any():
                raise ValueError(f"Incomplete matched bootstrap matrix for {metric} / {condition}")
            arrays[condition] = pivot.to_numpy(dtype=np.float64).mean(axis=1)
        estimate_nocot = float(arrays["nocot"].mean())
        estimate_cot = float(arrays["cot"].mean())
        boot_nocot = arrays["nocot"][draws].mean(axis=1)
        boot_cot = arrays["cot"][draws].mean(axis=1)
        boot_diff = boot_cot - boot_nocot
        rows.append(
            {
                "metric": metric,
                "nocot_equal_model_mean": estimate_nocot,
                "cot_equal_model_mean": estimate_cot,
                "cot_minus_nocot": estimate_cot - estimate_nocot,
                "cot_minus_nocot_ci_low": float(np.quantile(boot_diff, 0.025)),
                "cot_minus_nocot_ci_high": float(np.quantile(boot_diff, 0.975)),
                "bootstrap_replicates": replicates,
                "bootstrap_seed": seed,
                "bootstrap_unit": "matched_global_session_environment_seed_cluster",
                "n_clusters": 50,
                "n_models": 4,
                "interval_type": "percentile_95_confidence_interval_conditional_on_fitted_oof_predictions",
            }
        )
    return pd.DataFrame(rows)


def _state_rows(
    fit: FitResult,
    vector: np.ndarray,
    train: TrialDataset,
    test: TrialDataset,
    *,
    tie_tolerance: float,
) -> tuple[list[dict[str, Any]], np.ndarray]:
    from .core import full_inference

    train_inferred = full_inference(vector, fit.layout, train.as_jax_dict())
    test_inferred = full_inference(vector, fit.layout, test.as_jax_dict())
    params = fit.layout.constrained_numpy(vector)
    profiles, archetypes = functional_state_profiles(
        train_inferred, params, tie_tolerance=tie_tolerance
    )
    shares = profiles / np.maximum(profiles.sum(axis=1, keepdims=True), 1e-12)
    train_gamma = np.asarray(train_inferred["smoothed"])
    test_gamma = np.asarray(test_inferred["smoothed"])
    q = np.asarray(params["q"])
    rows: list[dict[str, Any]] = []
    for state in range(fit.k):
        row: dict[str, Any] = {
            "optimizer_state": state,
            "functional_archetype": CONTROLLERS[int(archetypes[state])],
            "train_smoothed_occupancy": float(train_gamma[:, :, state].mean()),
            "oof_smoothed_occupancy": float(test_gamma[:, :, state].mean()),
            "self_transition_probability": float(q[state]),
            "total_absolute_functional_influence": float(profiles[state].sum()),
        }
        for controller_index, controller in enumerate(CONTROLLERS):
            row[f"{controller}_functional_abs_logit"] = float(profiles[state, controller_index])
            row[f"{controller}_functional_share"] = float(shares[state, controller_index])
        rows.append(row)
    return rows, normalized_profiles(profiles)


def _functional_matching(profile_by_fit: dict[tuple[str, str, int], np.ndarray]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    models = sorted({key[0] for key in profile_by_fit})
    for condition in ("cot", "nocot"):
        for outer in range(5):
            for first_model, second_model in combinations(models, 2):
                first = profile_by_fit[(first_model, condition, outer)]
                second = profile_by_fit[(second_model, condition, outer)]
                similarity = first @ second.T
                first_index, second_index = linear_sum_assignment(-similarity)
                for left, right in zip(first_index, second_index, strict=True):
                    rows.append(
                        {
                            "condition": condition,
                            "outer_fold": outer,
                            "first_model": first_model,
                            "second_model": second_model,
                            "first_optimizer_state": int(left),
                            "second_optimizer_state": int(right),
                            "functional_profile_cosine": float(similarity[left, right]),
                            "diagnostic_only": True,
                        }
                    )
    return pd.DataFrame(rows)


def _archetype_summary(state_rows: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for condition in ("nocot", "cot"):
        condition_frame = state_rows[state_rows["condition"] == condition]
        fit_keys = list(condition_frame.groupby(["model", "outer_fold"], sort=False))
        for controller in CONTROLLERS:
            presence: list[bool] = []
            count: list[int] = []
            occupancy: list[float] = []
            for _, frame in fit_keys:
                selected = frame[frame["functional_archetype"] == controller]
                presence.append(not selected.empty)
                count.append(len(selected))
                occupancy.append(float(selected["oof_smoothed_occupancy"].sum()))
            rows.append(
                {
                    "condition": condition,
                    "functional_archetype": controller,
                    "fits_with_archetype": int(sum(presence)),
                    "total_fits": len(fit_keys),
                    "mean_states_per_fit": float(np.mean(count)),
                    "mean_oof_occupancy": float(np.mean(occupancy)),
                    "scope": "best_restart_training_defined_archetype",
                }
            )
    return pd.DataFrame(rows)


def _strict_solution_archetype_summary(state_rows: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    keys = ["model", "condition", "outer_fold", "restart"]
    for key, frame in state_rows.groupby(keys, sort=False):
        row: dict[str, Any] = dict(zip(keys, key, strict=True))
        row["objective_distance_per_training_trial"] = float(
            frame["objective_distance_per_training_trial"].iloc[0]
        )
        row["max_state_MBr_functional_share"] = float(frame["MBr_functional_share"].max())
        for controller in CONTROLLERS:
            selected = frame[frame["functional_archetype"] == controller]
            row[f"{controller}_dominant_state_count"] = int(len(selected))
            row[f"{controller}_dominant_state_oof_occupancy"] = float(
                selected["oof_smoothed_occupancy"].sum()
            )
        rows.append(row)
    return pd.DataFrame(rows)


def _primary_routing_tables(
    config: FixedK5AnalysisConfig,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read frozen nested-CV routing evidence without treating folds as independent n."""

    verify_checksums(config.primary_run_root)
    inner_rows: list[pd.DataFrame] = []
    selected_rows: list[pd.DataFrame] = []
    for cell in config.refit.cells:
        slug = f"{cell.model}__{cell.condition}".replace("/", "_")
        cell_root = config.primary_run_root / "cells" / slug
        inner = pd.read_csv(cell_root / "inner_cv_scores.csv")
        selected = pd.read_csv(cell_root / "outer_oof_scores.csv")
        for frame in (inner, selected):
            frame.insert(0, "condition", cell.condition)
            frame.insert(0, "model", cell.model)
        inner_rows.append(inner)
        selected_rows.append(selected)
    inner = pd.concat(inner_rows, ignore_index=True)
    routing = (
        inner.groupby(["model", "condition", "candidate", "outer_fold", "k"], as_index=False)
        .agg(
            inner_stage1_ll_per_trial=("stage1_ll_per_trial", "mean"),
            inner_folds=("inner_fold", "nunique"),
        )
        .sort_values(["model", "condition", "candidate", "outer_fold", "k"])
    )
    baseline = routing[routing["k"] == 1][
        ["model", "condition", "candidate", "outer_fold", "inner_stage1_ll_per_trial"]
    ].rename(columns={"inner_stage1_ll_per_trial": "k1_inner_stage1_ll_per_trial"})
    routing = routing.merge(
        baseline, on=["model", "condition", "candidate", "outer_fold"], validate="many_to_one"
    )
    routing["delta_inner_stage1_ll_per_trial_vs_k1"] = (
        routing["inner_stage1_ll_per_trial"] - routing["k1_inner_stage1_ll_per_trial"]
    )
    selected = pd.concat(selected_rows, ignore_index=True).sort_values(
        ["model", "condition", "candidate", "outer_fold"]
    )
    return routing, selected


def _write_manifest(
    output: Path, config: FixedK5AnalysisConfig, *, git: dict[str, Any], command: list[str]
) -> None:
    shutil.copy2(config.path, output / "analysis_config.snapshot.yaml")
    shutil.copy2(config.refit.path, output / "fixed_k_refit_config.snapshot.yaml")
    payload = {
        "schema_version": 1,
        "analysis": "model_v2_fixed_k5_deep_analysis",
        "issue": 24,
        "status": "running",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "command": command,
        "git": git,
        "packages": runtime_versions(),
        "analysis_config_sha256": config.sha256,
        "fixed_k_run": config.raw["fixed_k_run"],
        "primary_run": config.raw["primary_run"],
        "independent_unit": "matched_global_session_environment_seed_cluster",
        "invalid_or_excluded_sessions": 0,
    }
    (output / "run_manifest.json").write_text(json.dumps(payload, indent=2, sort_keys=True))


def run_fixed_k5_analysis(
    config_path: str | Path, *, repo_root: str | Path, command: list[str]
) -> Path:
    config = FixedK5AnalysisConfig.load(config_path)
    repo = Path(repo_root).resolve()
    state = git_state(repo)
    if state["dirty"]:
        raise RuntimeError("Commit analysis code and config before producing a frozen output")
    run_id = f"{date.today():%Y%m%d}_24_k5-deep_{state['short_commit']}"
    output = config.output_root / run_id
    if output.exists():
        if (output / "_SUCCESS").exists():
            verify_checksums(output)
            return output
        raise RuntimeError(f"Refusing to overwrite incomplete analysis output: {output}")
    output.mkdir(parents=True)
    _write_manifest(output, config, git=state, command=command)

    fit_index = _load_fit_index(config)
    restart_profile_rows: list[dict[str, Any]] = []
    fit_stability_rows: list[dict[str, Any]] = []
    restart_metric_rows: list[dict[str, Any]] = []
    strict_state_rows: list[dict[str, Any]] = []
    best_state_rows: list[dict[str, Any]] = []
    session_rows: list[pd.DataFrame] = []
    round_rows: list[pd.DataFrame] = []
    best_functional_profiles: dict[tuple[str, str, int], np.ndarray] = {}

    tasks: list[tuple[Any, Any, int]] = [
        (cell, fit_index[(cell.model, cell.condition, outer)], outer)
        for cell in config.refit.cells
        for outer in config.refit.outer_folds
    ]
    for cell, item, outer in tqdm(tasks, desc="K5 deep analysis", unit="fit", dynamic_ncols=True):
        dataset = load_trial_dataset(
            cell.input_jsonl,
            expected_model=cell.model,
            expected_condition=cell.condition,
            expected_sessions=50,
            expected_trials=250,
        )
        folds = outer_fold_ids(dataset.global_session_index)
        train = dataset.subset(np.where(folds != outer)[0])
        test = dataset.subset(np.where(folds == outer)[0])
        fit = FitResult.load(_fit_path(config, item))
        base = {"model": cell.model, "condition": cell.condition, "outer_fold": outer}

        profile_rows, fit_summary = _restart_profile_rows(
            fit,
            threshold=config.primary_threshold,
            minimum_cosine=config.minimum_profile_cosine,
        )
        restart_profile_rows.extend([{**base, **row} for row in profile_rows])
        fit_stability_rows.append(
            {
                **base,
                **fit_summary,
                "formal_restart_gate_upper_bound_pass": bool(
                    fit_summary["objective_and_profile_stable_fraction"]
                    >= config.required_stable_fraction
                ),
                "path_ari_evaluated": False,
            }
        )

        valid = [record for record in fit.restarts if record.valid]
        best = min(valid, key=lambda record: (record.objective, record.index))
        maximum_threshold = max(config.thresholds)
        admissible = [
            record
            for record in valid
            if (record.objective - best.objective) / (fit.n_sessions * fit.n_trials_per_session)
            <= maximum_threshold + 1e-15
        ]
        for record in admissible:
            restart_metric_rows.append(
                {
                    **base,
                    **_restart_metric_row(record, fit, test, best_objective=best.objective),
                }
            )

        best_vector = np.asarray(best.final_vector, dtype=np.float64)
        from .core import full_inference

        best_oof = full_inference(best_vector, fit.layout, test.as_jax_dict())
        best_params = fit.layout.constrained_numpy(best_vector)
        sessions = session_oof_metrics(best_oof, best_params, test)
        for key, value in base.items():
            sessions[key] = value
        session_rows.append(sessions)
        rounds = round_oof_metrics(best_oof, best_params, test)
        for key, value in base.items():
            rounds[key] = value
        round_rows.append(rounds)

        best_rows, best_profiles = _state_rows(
            fit,
            best_vector,
            train,
            test,
            tie_tolerance=config.archetype_tie_tolerance,
        )
        best_state_rows.extend([{**base, "restart": best.index, **row} for row in best_rows])
        best_functional_profiles[(cell.model, cell.condition, outer)] = best_profiles

        for record in admissible:
            distance = (record.objective - best.objective) / (
                fit.n_sessions * fit.n_trials_per_session
            )
            if distance > config.primary_threshold + 1e-15:
                continue
            rows, _ = _state_rows(
                fit,
                np.asarray(record.final_vector, dtype=np.float64),
                train,
                test,
                tie_tolerance=config.archetype_tie_tolerance,
            )
            strict_state_rows.extend(
                [
                    {
                        **base,
                        "restart": record.index,
                        "objective_distance_per_training_trial": distance,
                        **row,
                    }
                    for row in rows
                ]
            )

    restart_profiles = pd.DataFrame(restart_profile_rows)
    fit_stability = pd.DataFrame(fit_stability_rows)
    restart_metrics = pd.DataFrame(restart_metric_rows)
    strict_states = pd.DataFrame(strict_state_rows)
    best_states = pd.DataFrame(best_state_rows)
    sessions = pd.concat(session_rows, ignore_index=True)
    rounds = pd.concat(round_rows, ignore_index=True)
    sensitivity = restart_sensitivity_summary(restart_metrics, config.thresholds)
    bootstrap = matched_cluster_bootstrap(
        sessions,
        replicates=config.bootstrap_replicates,
        seed=config.bootstrap_seed,
    )
    matching = _functional_matching(best_functional_profiles)
    archetype = _archetype_summary(best_states)
    strict_archetype_summary = _strict_solution_archetype_summary(strict_states)
    routing, selected_k = _primary_routing_tables(config)

    tables = {
        "restart_profile_stability.csv": restart_profiles,
        "fit_restart_stability.csv": fit_stability,
        "restart_oof_metrics.csv": restart_metrics,
        "strict_near_optimal_state_archetypes.csv": strict_states,
        "best_restart_state_archetypes.csv": best_states,
        "session_oof_label_invariant_metrics.csv": sessions,
        "round_oof_label_invariant_metrics.csv.gz": rounds,
        "restart_sensitivity_condition_contrasts.csv": sensitivity,
        "matched_cluster_bootstrap.csv": bootstrap,
        "cross_model_functional_matching_diagnostic.csv": matching,
        "best_restart_archetype_summary.csv": archetype,
        "strict_near_optimal_archetype_summary.csv": strict_archetype_summary,
        "primary_inner_cv_k_curve.csv": routing,
        "primary_outer_selected_k.csv": selected_k,
    }
    for name, frame in tables.items():
        frame.to_csv(
            output / name, index=False, compression="gzip" if name.endswith(".gz") else None
        )

    primary = sensitivity[
        sensitivity["threshold_per_training_trial"] == config.primary_threshold
    ].set_index("metric")
    strict_solution = strict_states.groupby(
        ["model", "condition", "outer_fold", "restart"], sort=False
    )
    strict_archetype_presence = strict_solution["functional_archetype"].apply(set)
    summary = {
        "status": "completed",
        "fits": int(len(fit_stability)),
        "valid_restarts": int(len(restart_profiles)),
        "strict_near_optimal_restarts": int(
            (
                restart_metrics["objective_distance_per_training_trial"]
                <= config.primary_threshold + 1e-15
            ).sum()
        ),
        "broad_near_optimal_restarts": int(len(restart_metrics)),
        "fits_passing_restart_profile_upper_bound": int(
            fit_stability["formal_restart_gate_upper_bound_pass"].sum()
        ),
        "formal_restart_gate_note": (
            "This is an upper bound because formal stability additionally requires Viterbi path ARI."
        ),
        "cot_strict_solutions_with_mbr_dominant_state": int(
            strict_archetype_summary.loc[
                strict_archetype_summary["condition"] == "cot", "MBr_dominant_state_count"
            ]
            .gt(0)
            .sum()
        ),
        "cot_strict_solutions": int(
            sum(1 for key in strict_archetype_presence.index if key[1] == "cot")
        ),
        "primary_restart_sensitivity": {
            metric: {
                "nocot": float(primary.loc[metric, "nocot_mean_of_fit_medians"]),
                "cot": float(primary.loc[metric, "cot_mean_of_fit_medians"]),
                "difference": float(primary.loc[metric, "cot_minus_nocot_mean_paired_fit_median"]),
                "all_solution_envelope": [
                    float(primary.loc[metric, "all_admissible_global_difference_minimum"]),
                    float(primary.loc[metric, "all_admissible_global_difference_maximum"]),
                ],
            }
            for metric in METRICS
        },
        "shared_five_state_vocabulary": "blocked",
        "paper_eligible_label_invariant_outputs": [
            "session_oof_label_invariant_metrics.csv",
            "matched_cluster_bootstrap.csv",
            "restart_sensitivity_condition_contrasts.csv",
        ],
        "descriptive_only_outputs": [
            "best_restart_state_archetypes.csv",
            "strict_near_optimal_state_archetypes.csv",
            "cross_model_functional_matching_diagnostic.csv",
            "strict_near_optimal_archetype_summary.csv",
        ],
    }
    (output / "analysis_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
    manifest_path = output / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest.update(
        {
            "status": "completed",
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
            "output_rows": {name: int(len(frame)) for name, frame in tables.items()},
        }
    )
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True))
    (output / "_SUCCESS").write_text("complete\n")
    write_checksums(output)
    verify_checksums(output)
    return output


def export_fixed_k5_source_data(analysis_root: str | Path, destination: str | Path) -> None:
    """Export compact, plot-ready Issue-24 tables without copying large raw outputs."""

    source = Path(analysis_root).resolve()
    verify_checksums(source)
    if not (source / "_SUCCESS").exists():
        raise RuntimeError("Cannot export source data from an incomplete analysis")
    target = Path(destination).resolve()
    if target.exists() and any(target.iterdir()):
        raise RuntimeError(f"Refusing to overwrite existing source-data directory: {target}")
    target.mkdir(parents=True, exist_ok=True)
    selected = (
        "fit_restart_stability.csv",
        "restart_sensitivity_condition_contrasts.csv",
        "matched_cluster_bootstrap.csv",
        "session_oof_label_invariant_metrics.csv",
        "best_restart_archetype_summary.csv",
        "cross_model_functional_matching_diagnostic.csv",
        "strict_near_optimal_archetype_summary.csv",
        "primary_inner_cv_k_curve.csv",
        "primary_outer_selected_k.csv",
    )
    provenance: list[dict[str, Any]] = []
    for name in selected:
        shutil.copy2(source / name, target / name)
        provenance.append({"file": name, "sha256": file_sha256(target / name)})
    payload = {
        "schema_version": 1,
        "issue": 24,
        "analysis_artifact": source.name,
        "analysis_checksum_manifest_sha256": file_sha256(source / "checksums.sha256"),
        "files": provenance,
        "shared_five_state_vocabulary": "blocked",
        "state_archetype_tables": "descriptive_only",
        "source_data_scope": "Figure 3 label-invariant design inputs",
    }
    (target / "provenance.json").write_text(json.dumps(payload, indent=2, sort_keys=True))


def _cluster_bootstrap_arrays(
    frame: pd.DataFrame,
    *,
    metric: str,
    draws: np.ndarray,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    cluster_fields = ["global_session_index", "environment_seed"]
    clusters = frame[cluster_fields].drop_duplicates().sort_values(cluster_fields)
    index = pd.MultiIndex.from_frame(clusters)
    values: dict[str, np.ndarray] = {}
    bootstrap: dict[str, np.ndarray] = {}
    for condition in ("nocot", "cot"):
        pivot = (
            frame[frame["condition"] == condition]
            .pivot(index=cluster_fields, columns="model", values=metric)
            .reindex(index)
        )
        if pivot.shape != (50, 4) or pivot.isna().any().any():
            raise ValueError(f"Incomplete Figure 3 cluster matrix for {metric} / {condition}")
        values[condition] = pivot.to_numpy(dtype=np.float64).mean(axis=1)
        bootstrap[condition] = values[condition][draws].mean(axis=1)
    return values, bootstrap


def prepare_fig3_panel_tables(
    analysis_root: str | Path,
    source_data_dir: str | Path,
    *,
    repo_root: str | Path,
) -> None:
    """Materialize final panel-level Figure 3 tables from frozen analysis outputs."""

    analysis = Path(analysis_root).resolve()
    source = Path(source_data_dir).resolve()
    repo = Path(repo_root).resolve()
    verify_checksums(analysis)
    state = git_state(repo)
    if state["dirty"]:
        raise RuntimeError("Commit the Figure 3 preparation code before generating panel tables")
    provenance_path = source / "provenance.json"
    provenance = json.loads(provenance_path.read_text())
    if provenance.get("analysis_artifact") != analysis.name:
        raise ValueError("Source-data package and analysis artifact do not match")
    existing = list(source.glob("panel_*.csv"))
    if existing:
        raise RuntimeError(f"Refusing to overwrite existing panel tables: {existing}")

    selected = pd.read_csv(source / "primary_outer_selected_k.csv")
    selected = selected[selected["candidate"] == "full"].copy()
    panel_a = (
        selected.groupby(["condition", "selected_k"], as_index=False)
        .size()
        .rename(columns={"selected_k": "k", "size": "selected_outer_fits"})
    )
    complete = pd.MultiIndex.from_product(
        [["nocot", "cot"], range(1, 7)], names=["condition", "k"]
    ).to_frame(index=False)
    panel_a = complete.merge(panel_a, how="left", on=["condition", "k"]).fillna(
        {"selected_outer_fits": 0}
    )
    panel_a["selected_outer_fits"] = panel_a["selected_outer_fits"].astype(int)
    panel_a["total_outer_fits_per_condition"] = 20

    strict = pd.read_csv(source / "strict_near_optimal_archetype_summary.csv")
    strict_states = pd.read_csv(analysis / "strict_near_optimal_state_archetypes.csv")
    other_share_columns = [
        "MFr_functional_share",
        "MBc_functional_share",
        "MFc_functional_share",
    ]
    strict_states["planning_margin_over_strongest_alternative"] = strict_states[
        "MBr_functional_share"
    ] - strict_states[other_share_columns].max(axis=1)
    solution_margin = strict_states.groupby(
        ["model", "condition", "outer_fold", "restart"], as_index=False
    ).agg(
        largest_planning_margin=(
            "planning_margin_over_strongest_alternative",
            "max",
        )
    )
    strict = strict.merge(
        solution_margin,
        on=["model", "condition", "outer_fold", "restart"],
        validate="one_to_one",
    )
    panel_b = (
        strict.groupby(["model", "condition", "outer_fold"], as_index=False)
        .agg(
            median_largest_planning_margin=("largest_planning_margin", "median"),
            minimum_largest_planning_margin=("largest_planning_margin", "min"),
            maximum_largest_planning_margin=("largest_planning_margin", "max"),
            median_largest_planning_share=("max_state_MBr_functional_share", "median"),
            admissible_restarts=("restart", "nunique"),
        )
        .sort_values(["condition", "model", "outer_fold"])
    )
    panel_b["planning_dominance_margin_threshold"] = 0.0
    panel_b["restart_interval_type"] = "deterministic_minimum_to_maximum"

    sessions = pd.read_csv(source / "session_oof_label_invariant_metrics.csv")
    seed = 20260903
    replicates = 10_000
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, 50, size=(replicates, 50))
    panel_c_rows: list[dict[str, Any]] = []
    panel_c_models: list[dict[str, Any]] = []
    for controller in CONTROLLERS:
        metric = f"{controller}_dominant_fraction"
        values, bootstrap = _cluster_bootstrap_arrays(sessions, metric=metric, draws=draws)
        difference = bootstrap["cot"] - bootstrap["nocot"]
        for condition in ("nocot", "cot"):
            panel_c_rows.append(
                {
                    "controller": controller,
                    "condition": condition,
                    "equal_model_mean_fraction": float(values[condition].mean()),
                    "condition_mean_ci_low": float(np.quantile(bootstrap[condition], 0.025)),
                    "condition_mean_ci_high": float(np.quantile(bootstrap[condition], 0.975)),
                    "cot_minus_nocot": float(values["cot"].mean() - values["nocot"].mean()),
                    "difference_ci_low": float(np.quantile(difference, 0.025)),
                    "difference_ci_high": float(np.quantile(difference, 0.975)),
                    "bootstrap_replicates": replicates,
                    "bootstrap_seed": seed,
                    "n_matched_clusters": 50,
                }
            )
        for (model, condition), frame in sessions.groupby(["model", "condition"]):
            panel_c_models.append(
                {
                    "controller": controller,
                    "model": model,
                    "condition": condition,
                    "model_mean_fraction": float(frame[metric].mean()),
                    "n_sessions": int(len(frame)),
                }
            )
    panel_c = pd.DataFrame(panel_c_rows)
    panel_c_model = pd.DataFrame(panel_c_models)

    rounds = pd.read_csv(analysis / "round_oof_label_invariant_metrics.csv.gz")
    group_fields = ["model", "condition", "global_session_index", "environment_seed"]
    rounds = rounds.sort_values(group_fields + ["round"])
    rounds["cumulative_viterbi_switches"] = (
        rounds["viterbi_switch"]
        .fillna(0.0)
        .groupby([rounds[field] for field in group_fields])
        .cumsum()
    )
    model_curves = (
        rounds.groupby(["model", "condition", "round"], as_index=False)
        .agg(
            model_mean_cumulative_switches=("cumulative_viterbi_switches", "mean"),
            n_sessions=("global_session_index", "nunique"),
        )
        .sort_values(["condition", "model", "round"])
    )
    cluster_round = rounds.groupby(
        ["condition", "global_session_index", "environment_seed", "round"],
        as_index=False,
    ).agg(cumulative_viterbi_switches=("cumulative_viterbi_switches", "mean"))
    panel_d_rows: list[dict[str, Any]] = []
    cluster_index = pd.MultiIndex.from_frame(
        sessions[["global_session_index", "environment_seed"]]
        .drop_duplicates()
        .sort_values(["global_session_index", "environment_seed"])
    )
    for condition in ("nocot", "cot"):
        matrix = (
            cluster_round[cluster_round["condition"] == condition]
            .pivot(
                index=["global_session_index", "environment_seed"],
                columns="round",
                values="cumulative_viterbi_switches",
            )
            .reindex(cluster_index)
        )
        if matrix.shape != (50, 250) or matrix.isna().any().any():
            raise ValueError(f"Incomplete cumulative-switch matrix for {condition}")
        values = matrix.to_numpy(dtype=np.float64)
        boot = values[draws].mean(axis=1)
        mean = values.mean(axis=0)
        low = np.quantile(boot, 0.025, axis=0)
        high = np.quantile(boot, 0.975, axis=0)
        for round_index in range(250):
            panel_d_rows.append(
                {
                    "condition": condition,
                    "round": round_index + 1,
                    "equal_model_mean_cumulative_switches": float(mean[round_index]),
                    "ci_low": float(low[round_index]),
                    "ci_high": float(high[round_index]),
                    "bootstrap_replicates": replicates,
                    "bootstrap_seed": seed,
                    "n_matched_clusters": 50,
                }
            )
    panel_d = pd.DataFrame(panel_d_rows)

    outputs = {
        "panel_a_selected_k_counts.csv": panel_a,
        "panel_a_selected_k_model_fold_points.csv": selected,
        "panel_b_planning_margin_by_fit.csv": panel_b,
        "panel_c_controller_dominance_summary.csv": panel_c,
        "panel_c_controller_dominance_model_means.csv": panel_c_model,
        "panel_d_cumulative_switches_summary.csv": panel_d,
        "panel_d_cumulative_switches_model_means.csv": model_curves,
    }
    panel_hashes: list[dict[str, Any]] = []
    for name, frame in outputs.items():
        frame.to_csv(source / name, index=False)
        panel_hashes.append({"file": name, "sha256": file_sha256(source / name)})
    provenance["panel_tables"] = panel_hashes
    provenance["panel_table_producer"] = {
        "git_commit": state["commit"],
        "command": (
            "uv run model-v2 fixed-k5-prepare-fig3 <analysis-root> "
            "paper/source_data/nmi_figures/fig3_model_v2_issue24"
        ),
        "bootstrap_replicates": replicates,
        "bootstrap_seed": seed,
        "external_round_source": (
            "external://llm-two-step-policy-dynamics/model-v2-fixed-k5-analyses/"
            f"{analysis.name}/round_oof_label_invariant_metrics.csv.gz"
        ),
    }
    provenance["rendering_source_gate"] = "pass"
    provenance_path.write_text(json.dumps(provenance, indent=2, sort_keys=True))


def state_controller_comparison_table(states: pd.DataFrame) -> pd.DataFrame:
    """Create the label-invariant state display used by Figure 3a.

    State identities remain local to one model, condition and outer fold.  The
    comparison uses raw absolute choice-logit influence so the reader sees the
    two quantities directly rather than a precomputed planning margin.
    """

    identity = ["model", "condition", "outer_fold", "restart", "optimizer_state"]
    controller_columns = [f"{controller}_functional_abs_logit" for controller in CONTROLLERS]
    required = {
        *identity,
        "oof_smoothed_occupancy",
        *controller_columns,
    }
    missing = sorted(required.difference(states.columns))
    if missing:
        raise ValueError(f"State controller table is missing required columns: {missing}")
    if states.duplicated(identity).any():
        raise ValueError("State controller table contains duplicate local state identities")

    output = states[
        identity
        + [
            "oof_smoothed_occupancy",
            *controller_columns,
        ]
    ].copy()
    alternatives = [
        "MFr_functional_abs_logit",
        "MBc_functional_abs_logit",
        "MFc_functional_abs_logit",
    ]
    output["strongest_alternative_controller"] = (
        output[alternatives]
        .idxmax(axis=1)
        .str.replace("_functional_abs_logit", "", regex=False)
    )
    output["planning_influence_abs_logit"] = output["MBr_functional_abs_logit"]
    output["strongest_alternative_influence_abs_logit"] = output[alternatives].max(axis=1)
    output["planning_is_strongest"] = (
        output["planning_influence_abs_logit"]
        > output["strongest_alternative_influence_abs_logit"]
    )
    output["fit_rule"] = "lowest_MAP_objective_of_50_valid_restarts"
    output["state_identity_scope"] = "model_condition_outer_fold_local_only"
    return output.sort_values(
        ["condition", "model", "outer_fold", "optimizer_state"]
    ).reset_index(drop=True)


def prepare_fig3_v2_source_data(
    analysis_root: str | Path,
    previous_source_data_dir: str | Path,
    destination: str | Path,
    *,
    repo_root: str | Path,
) -> None:
    """Freeze the three-panel Figure 3 source-data interface without overwrites."""

    analysis = Path(analysis_root).resolve()
    previous = Path(previous_source_data_dir).resolve()
    target = Path(destination).resolve()
    repo = Path(repo_root).resolve()
    verify_checksums(analysis)
    state = git_state(repo)
    if state["dirty"]:
        raise RuntimeError("Commit Figure 3 v2 preparation code before freezing source data")
    if target.exists() and any(target.iterdir()):
        raise RuntimeError(f"Refusing to overwrite existing source-data directory: {target}")

    previous_provenance_path = previous / "provenance.json"
    previous_provenance = json.loads(previous_provenance_path.read_text())
    registered = previous_provenance.get("panel_tables", [])
    for item in registered:
        path = previous / item["file"]
        if file_sha256(path) != item["sha256"]:
            raise ValueError(f"Previous Figure 3 source checksum mismatch: {path}")

    states = pd.read_csv(analysis / "best_restart_state_archetypes.csv")
    panel_a = state_controller_comparison_table(states)
    if panel_a.groupby("condition").size().to_dict() != {"cot": 100, "nocot": 100}:
        raise ValueError("Figure 3a requires exactly 100 local states per condition")
    if panel_a.loc[panel_a["condition"] == "cot", "planning_is_strongest"].any():
        raise ValueError("Frozen Figure 3a claim failed: a primary CoT state is planning-led")

    target.mkdir(parents=True, exist_ok=True)
    outputs: dict[str, pd.DataFrame] = {
        "panel_a_state_controller_comparison.csv": panel_a,
        "panel_b_cumulative_switches_summary.csv": pd.read_csv(
            previous / "panel_d_cumulative_switches_summary.csv"
        ),
        "panel_b_cumulative_switches_model_means.csv": pd.read_csv(
            previous / "panel_d_cumulative_switches_model_means.csv"
        ),
        "panel_c_controller_dominance_summary.csv": pd.read_csv(
            previous / "panel_c_controller_dominance_summary.csv"
        ),
        "panel_c_controller_dominance_model_means.csv": pd.read_csv(
            previous / "panel_c_controller_dominance_model_means.csv"
        ),
    }
    files: list[dict[str, str]] = []
    for name, frame in outputs.items():
        frame.to_csv(target / name, index=False)
        files.append({"file": name, "sha256": file_sha256(target / name)})

    payload = {
        "schema_version": 2,
        "issue": 24,
        "figure": "Figure 3",
        "design": "state composition -> temporal switching -> trial-level controller",
        "analysis_artifact": analysis.name,
        "analysis_checksum_manifest_sha256": file_sha256(analysis / "checksums.sha256"),
        "previous_source_package": str(previous.relative_to(repo)),
        "previous_source_provenance_sha256": file_sha256(previous_provenance_path),
        "producer": {
            "git_commit": state["commit"],
            "command": (
                "uv run model-v2 fixed-k5-prepare-fig3-v2 <analysis-root> "
                "paper/source_data/nmi_figures/fig3_model_v2_issue24 "
                "paper/source_data/nmi_figures/fig3_model_v2_issue24_v2"
            ),
        },
        "files": files,
        "state_points_are_independent_statistical_units": False,
        "shared_cross_model_state_identity": False,
        "rendering_source_gate": "pass",
    }
    (target / "provenance.json").write_text(json.dumps(payload, indent=2, sort_keys=True))
