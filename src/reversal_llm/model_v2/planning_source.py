"""OOF attribution of small MBr effects to mixed local policy states.

This module does not fit a model.  It replays the already selected outer-fold
refits and decomposes two frozen Figure-2 estimands without changing them:

* absolute MBr choice-logit magnitude, allocated across fit-local state hosts;
* full-minus-no-MBr Stage-1 log likelihood, partitioned by trial context.
"""

from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from .config import PRIMARY_INPUT_SHA256, PRIMARY_MODELS, file_sha256, load_yaml
from .cv import outer_fold_ids
from .data import TrialDataset, load_trial_dataset
from .fit import FitResult
from .k5_analysis import (
    CONTROLLERS,
    WEIGHT_FIELDS,
    FixedK5AnalysisConfig,
    _load_fit_index,
    functional_state_profiles,
)
from .provenance import git_state, runtime_versions, verify_checksums, write_checksums


HOSTS = CONTROLLERS


def _resolved_path(value: str, *, config_dir: Path, field: str) -> Path:
    expanded = os.path.expandvars(value)
    if "$" in expanded:
        raise ValueError(f"Unresolved environment variable in {field}: {value}")
    path = Path(expanded)
    return (config_dir / path).resolve() if not path.is_absolute() else path.resolve()


@dataclass(frozen=True)
class PlanningSourceConfig:
    path: Path
    sha256: str
    raw: dict[str, Any]
    k5_analysis: FixedK5AnalysisConfig
    primary_root: Path
    fixed_k5_root: Path
    output_root: Path
    output_artifact_id: str
    models: tuple[str, ...]
    conditions: tuple[str, ...]
    outer_folds: tuple[int, ...]
    direction_tolerance: float
    closure_tolerance: float
    bootstrap_replicates: int
    bootstrap_seed: int

    @classmethod
    def load(cls, path: str | Path) -> "PlanningSourceConfig":
        source = Path(path).resolve()
        raw = load_yaml(source)
        if (
            raw.get("run_kind") != "model_v2_planning_source_attribution"
            or int(raw.get("issue", -1)) != 33
            or raw.get("status") != "frozen_for_execution"
        ):
            raise ValueError("Config is not the frozen Issue-33 attribution contract")
        analysis = raw["analysis"]
        reporting = raw["reporting"]
        uncertainty = raw["uncertainty"]
        models = tuple(analysis["models"])
        conditions = tuple(analysis["conditions"])
        outer_folds = tuple(int(value) for value in analysis["outer_folds"])
        if (
            set(models) != PRIMARY_MODELS
            or len(models) != 4
            or conditions != ("nocot", "cot")
            or outer_folds != (0, 1, 2, 3, 4)
            or tuple(analysis["controllers"]) != CONTROLLERS
            or analysis["primary_topology"] != "independently_inner_selected_k"
            or analysis["topology_bridge"] != "fixed_k5_full_model"
            or reporting.get("state_labels_are_fit_local") is not True
            or reporting.get("cross_model_state_identity") != "forbidden"
            or reporting.get("fold_as_independent_unit") != "forbidden"
            or reporting.get("refit_models") is not False
        ):
            raise ValueError("Issue-33 attribution topology or reporting contract was changed")
        if (
            uncertainty["unit"] != "matched_global_session_environment_seed_cluster"
            or uncertainty["aggregation"]
            != "equal_session_within_model_then_equal_model"
            or uncertainty["interval"] != "percentile_95"
            or int(uncertainty["bootstrap_replicates"]) != 10_000
        ):
            raise ValueError("Issue-33 uncertainty contract was changed")
        k5_path = _resolved_path(
            raw["fixed_k_analysis_config"],
            config_dir=source.parent,
            field="fixed_k_analysis_config",
        )
        k5_analysis = FixedK5AnalysisConfig.load(k5_path)
        primary_root = _resolved_path(
            raw["primary_run"]["root"], config_dir=source.parent, field="primary_run.root"
        )
        fixed_root = _resolved_path(
            raw["fixed_k5_run"]["root"], config_dir=source.parent, field="fixed_k5_run.root"
        )
        if primary_root != k5_analysis.primary_run_root or fixed_root != k5_analysis.fixed_run_root:
            raise ValueError("Issue-33 input roots disagree with the validated Issue-24 contract")
        return cls(
            path=source,
            sha256=file_sha256(source),
            raw=raw,
            k5_analysis=k5_analysis,
            primary_root=primary_root,
            fixed_k5_root=fixed_root,
            output_root=_resolved_path(
                raw["output"]["root"], config_dir=source.parent, field="output.root"
            ),
            output_artifact_id=str(raw["output"]["artifact_id"]),
            models=models,
            conditions=conditions,
            outer_folds=outer_folds,
            direction_tolerance=float(analysis["direction_tolerance_logit"]),
            closure_tolerance=float(analysis["closure_tolerance"]),
            bootstrap_replicates=int(uncertainty["bootstrap_replicates"]),
            bootstrap_seed=int(uncertainty["bootstrap_seed"]),
        )


def _cell_slug(model: str, condition: str) -> str:
    import re

    return re.sub(r"[^a-zA-Z0-9._-]+", "_", f"{model}__{condition}")


def _weights(params: dict[str, Any]) -> np.ndarray:
    return np.stack([np.asarray(params[field], dtype=np.float64) for field in WEIGHT_FIELDS], axis=1)


def allocate_mbr_magnitude(
    predictive: np.ndarray,
    advice_mbr: np.ndarray,
    beta_mbr: np.ndarray,
    archetypes: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return exact trial MBr magnitude and its allocation to four host archetypes."""

    predictive = np.asarray(predictive, dtype=np.float64)
    advice_mbr = np.asarray(advice_mbr, dtype=np.float64)
    beta_mbr = np.asarray(beta_mbr, dtype=np.float64)
    archetypes = np.asarray(archetypes, dtype=np.int64)
    if predictive.ndim != 3 or predictive.shape[2] != beta_mbr.size:
        raise ValueError("predictive probabilities and beta_mbr have incompatible shapes")
    if advice_mbr.shape != predictive.shape[:2] or archetypes.shape != beta_mbr.shape:
        raise ValueError("MBr advice or archetype shape is incompatible with fitted states")
    if np.any(beta_mbr < 0) or np.any((archetypes < 0) | (archetypes >= len(HOSTS))):
        raise ValueError("MBr weights must be non-negative and archetypes must be valid")
    state_mass = predictive * beta_mbr[None, None, :] * np.abs(advice_mbr[:, :, None])
    host_mass = np.zeros((*predictive.shape[:2], len(HOSTS)), dtype=np.float64)
    for host_index in range(len(HOSTS)):
        host_mass[:, :, host_index] = state_mass[:, :, archetypes == host_index].sum(axis=2)
    return state_mass.sum(axis=2), host_mass


def classify_controller_relation(
    mbr: np.ndarray, non_mbr: np.ndarray, *, tolerance: float
) -> np.ndarray:
    """Classify signed MBr and combined non-MBr logits as agree/conflict/neutral."""

    mbr = np.asarray(mbr, dtype=np.float64)
    non_mbr = np.asarray(non_mbr, dtype=np.float64)
    if mbr.shape != non_mbr.shape:
        raise ValueError("MBr and non-MBr arrays must have the same shape")
    output = np.full(mbr.shape, "neutral", dtype="U8")
    active = (np.abs(mbr) > tolerance) & (np.abs(non_mbr) > tolerance)
    output[active & (mbr * non_mbr > 0)] = "agree"
    output[active & (mbr * non_mbr < 0)] = "conflict"
    return output


def mbr_influence_rank(effective: np.ndarray, *, tolerance: float) -> np.ndarray:
    """Rank absolute MBr influence among four trial-level controller influences."""

    absolute = np.abs(np.asarray(effective, dtype=np.float64))
    if absolute.ndim != 3 or absolute.shape[2] != 4:
        raise ValueError("effective contribution must have shape sessions x trials x 4")
    mbr = absolute[:, :, 0]
    return 1 + np.sum(absolute[:, :, 1:] > mbr[:, :, None] + tolerance, axis=2)


def _validate_fit(fit: FitResult, train: TrialDataset, *, candidate: str, k: int) -> None:
    if (
        fit.candidate != candidate
        or fit.k != k
        or fit.model != train.model
        or fit.condition != train.condition
        or fit.input_sha256 != train.source_sha256
        or fit.global_session_indices != [int(value) for value in train.global_session_index]
        or fit.environment_seeds != [int(value) for value in train.environment_seed]
        or fit.n_sessions != train.n_sessions
        or fit.n_trials_per_session != train.n_trials
    ):
        raise RuntimeError("Saved outer refit does not match its frozen outer-training dataset")


def _selected_k(cell_root: Path, outer: int, candidate: str) -> int:
    scores = pd.read_csv(cell_root / "outer_oof_scores.csv")
    selected = scores[
        (scores["outer_fold"] == outer) & (scores["candidate"] == candidate)
    ]
    if len(selected) != 1:
        raise RuntimeError(f"Expected one selected K for outer={outer}, candidate={candidate}")
    return int(selected.iloc[0]["selected_k"])


def _functional_archetypes(
    fit: FitResult, train: TrialDataset, *, tie_tolerance: float
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    inferred = fit.infer(train)
    params = fit.layout.constrained_numpy(fit.vector)
    profiles, archetypes = functional_state_profiles(
        inferred, params, tie_tolerance=tie_tolerance
    )
    return profiles, archetypes, params


def _state_profile_rows(
    *,
    topology: str,
    model: str,
    condition: str,
    outer: int,
    fit: FitResult,
    profiles: np.ndarray,
    archetypes: np.ndarray,
) -> list[dict[str, Any]]:
    shares = profiles / np.maximum(profiles.sum(axis=1, keepdims=True), 1e-300)
    rows: list[dict[str, Any]] = []
    for state in range(fit.k):
        row: dict[str, Any] = {
            "topology": topology,
            "model": model,
            "condition": condition,
            "outer_fold": outer,
            "selected_k": fit.k,
            "local_state": state,
            "host_archetype": HOSTS[int(archetypes[state])],
        }
        for controller_index, controller in enumerate(CONTROLLERS):
            row[f"{controller}_training_functional_abs_logit"] = float(
                profiles[state, controller_index]
            )
            row[f"{controller}_training_functional_share"] = float(
                shares[state, controller_index]
            )
        rows.append(row)
    return rows


def _trial_and_session_rows(
    *,
    topology: str,
    dataset: TrialDataset,
    outer: int,
    full_fit: FitResult,
    no_mbr_fit: FitResult | None,
    archetypes: np.ndarray,
    direction_tolerance: float,
    closure_tolerance: float,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float]]:
    full = full_fit.infer(dataset)
    params = full_fit.layout.constrained_numpy(full_fit.vector)
    predictive = np.asarray(full["predictive"], dtype=np.float64)
    advice = np.asarray(full["advice1"], dtype=np.float64)
    weights = _weights(params)
    effective = np.einsum("stk,kc,stc->stc", predictive, weights, advice)
    mbr_total, host_mass = allocate_mbr_magnitude(
        predictive, advice[:, :, 0], weights[:, 0], archetypes
    )
    observed_mbr = np.abs(effective[:, :, 0])
    magnitude_error = float(np.max(np.abs(mbr_total - observed_mbr)))
    if magnitude_error > closure_tolerance:
        raise RuntimeError(f"MBr state-host allocation failed closure: {magnitude_error}")

    full_increment = np.asarray(full["increments"], dtype=np.float64)
    if no_mbr_fit is None:
        no_mbr_increment = np.full_like(full_increment, np.nan)
        delta_ll = np.full_like(full_increment, np.nan)
    else:
        no_mbr = no_mbr_fit.infer(dataset)
        no_mbr_increment = np.asarray(no_mbr["increments"], dtype=np.float64)
        delta_ll = full_increment - no_mbr_increment

    non_mbr = effective[:, :, 1:].sum(axis=2)
    relation = classify_controller_relation(
        effective[:, :, 0], non_mbr, tolerance=direction_tolerance
    )
    rank = mbr_influence_rank(effective, tolerance=direction_tolerance)
    choice_sign = np.where(dataset.a1 > 0, 1.0, -1.0)
    mbr_choice_product = choice_sign * effective[:, :, 0]
    mbr_choice_relation = np.full(relation.shape, "neutral", dtype="U8")
    mbr_choice_relation[mbr_choice_product > direction_tolerance] = "supports"
    mbr_choice_relation[mbr_choice_product < -direction_tolerance] = "opposes"

    trial_rows: list[dict[str, Any]] = []
    session_rows: list[dict[str, Any]] = []
    for session in range(dataset.n_sessions):
        base = {
            "topology": topology,
            "model": dataset.model,
            "condition": dataset.condition,
            "global_session_index": int(dataset.global_session_index[session]),
            "environment_seed": int(dataset.environment_seed[session]),
            "outer_fold": outer,
            "full_k": full_fit.k,
            "no_mbr_k": no_mbr_fit.k if no_mbr_fit is not None else np.nan,
        }
        session_row: dict[str, Any] = {**base, "n_trials": dataset.n_trials}
        session_row["mbr_magnitude_sum"] = float(mbr_total[session].sum())
        session_row["mbr_magnitude_mean_abs_logit"] = float(mbr_total[session].mean())
        for host_index, host in enumerate(HOSTS):
            values = host_mass[session, :, host_index]
            session_row[f"mbr_host_{host}_magnitude_sum"] = float(values.sum())
            session_row[f"mbr_host_{host}_mean_abs_logit"] = float(values.mean())
        if no_mbr_fit is not None:
            session_row["delta_ll_sum"] = float(delta_ll[session].sum())
            session_row["delta_ll_per_trial"] = float(delta_ll[session].mean())
        for label in ("agree", "conflict", "neutral"):
            selected = relation[session] == label
            session_row[f"relation_{label}_trial_count"] = int(selected.sum())
            session_row[f"relation_{label}_delta_ll_sum"] = (
                float(delta_ll[session, selected].sum()) if no_mbr_fit is not None else np.nan
            )
        for value in range(1, 5):
            selected = rank[session] == value
            session_row[f"rank_{value}_trial_count"] = int(selected.sum())
            session_row[f"rank_{value}_delta_ll_sum"] = (
                float(delta_ll[session, selected].sum()) if no_mbr_fit is not None else np.nan
            )
        session_rows.append(session_row)

        for trial in range(dataset.n_trials):
            row: dict[str, Any] = {
                **base,
                "round": trial + 1,
                "a1_positive": int(dataset.a1[session, trial]),
                "reward": int(dataset.reward[session, trial]),
                "transition_common": bool(dataset.transition_common[session, trial]),
                "mbr_signed_logit": float(effective[session, trial, 0]),
                "non_mbr_signed_logit": float(non_mbr[session, trial]),
                "mbr_magnitude_abs_logit": float(mbr_total[session, trial]),
                "mbr_rank": int(rank[session, trial]),
                "mbr_non_mbr_relation": str(relation[session, trial]),
                "mbr_observed_choice_relation": str(mbr_choice_relation[session, trial]),
                "full_stage1_log_likelihood": float(full_increment[session, trial]),
                "no_mbr_stage1_log_likelihood": float(no_mbr_increment[session, trial]),
                "delta_ll_mbr": float(delta_ll[session, trial]),
            }
            for host_index, host in enumerate(HOSTS):
                row[f"mbr_host_{host}_abs_logit"] = float(
                    host_mass[session, trial, host_index]
                )
            trial_rows.append(row)

    diagnostics = {"maximum_trial_magnitude_closure_error": magnitude_error}
    return pd.DataFrame(trial_rows), pd.DataFrame(session_rows), diagnostics


@dataclass(frozen=True)
class RatioEstimand:
    name: str
    numerator: str
    denominator: str
    family: str


def _estimands() -> list[RatioEstimand]:
    output = [
        RatioEstimand(
            "mbr_magnitude_mean_abs_logit",
            "mbr_magnitude_sum",
            "n_trials",
            "mbr_magnitude",
        ),
        RatioEstimand("delta_cvll_mbr_per_trial", "delta_ll_sum", "n_trials", "delta_cvll"),
    ]
    for host in HOSTS:
        output.extend(
            [
                RatioEstimand(
                    f"mbr_host_{host}_mean_abs_logit",
                    f"mbr_host_{host}_magnitude_sum",
                    "n_trials",
                    "mbr_host_absolute",
                ),
                RatioEstimand(
                    f"mbr_host_{host}_fraction_of_mbr",
                    f"mbr_host_{host}_magnitude_sum",
                    "mbr_magnitude_sum",
                    "mbr_host_fraction",
                ),
            ]
        )
    for relation in ("agree", "conflict", "neutral"):
        output.extend(
            [
                RatioEstimand(
                    f"relation_{relation}_trial_fraction",
                    f"relation_{relation}_trial_count",
                    "n_trials",
                    "controller_relation_frequency",
                ),
                RatioEstimand(
                    f"relation_{relation}_delta_cvll_contribution_per_all_trial",
                    f"relation_{relation}_delta_ll_sum",
                    "n_trials",
                    "delta_cvll_by_controller_relation",
                ),
                RatioEstimand(
                    f"relation_{relation}_conditional_delta_ll",
                    f"relation_{relation}_delta_ll_sum",
                    f"relation_{relation}_trial_count",
                    "conditional_delta_ll_by_controller_relation",
                ),
            ]
        )
    for rank in range(1, 5):
        output.extend(
            [
                RatioEstimand(
                    f"mbr_rank_{rank}_trial_fraction",
                    f"rank_{rank}_trial_count",
                    "n_trials",
                    "mbr_rank_frequency",
                ),
                RatioEstimand(
                    f"mbr_rank_{rank}_delta_cvll_contribution_per_all_trial",
                    f"rank_{rank}_delta_ll_sum",
                    "n_trials",
                    "delta_cvll_by_mbr_rank",
                ),
            ]
        )
    return output


def matched_cluster_ratio_bootstrap(
    sessions: pd.DataFrame,
    *,
    models: Iterable[str],
    replicates: int,
    seed: int,
    estimands: Iterable[RatioEstimand] | None = None,
) -> pd.DataFrame:
    """Estimate model and equal-model ratios with one matched-cluster bootstrap."""

    models = tuple(models)
    conditions = ("nocot", "cot")
    clusters = (
        sessions[["global_session_index", "environment_seed"]]
        .drop_duplicates()
        .sort_values(["global_session_index", "environment_seed"])
        .reset_index(drop=True)
    )
    if len(clusters) != 50 or len(sessions) != 50 * len(models) * len(conditions):
        raise ValueError("Matched bootstrap requires exactly 50 clusters x models x conditions")
    cluster_keys = [tuple(row) for row in clusters.to_numpy()]
    index = {
        (int(row.global_session_index), int(row.environment_seed), row.model, row.condition): i
        for i, row in sessions.reset_index(drop=True).iterrows()
    }
    if len(index) != len(sessions):
        raise ValueError("Session attribution table has duplicate matched cell rows")
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(clusters), size=(replicates, len(clusters)))
    rows: list[dict[str, Any]] = []
    for spec in _estimands() if estimands is None else estimands:
        numerator = np.empty((len(clusters), len(models), 2), dtype=np.float64)
        denominator = np.empty_like(numerator)
        for cluster_index, (global_index, environment_seed) in enumerate(cluster_keys):
            for model_index, model in enumerate(models):
                for condition_index, condition in enumerate(conditions):
                    row = sessions.iloc[
                        index[(int(global_index), int(environment_seed), model, condition)]
                    ]
                    numerator[cluster_index, model_index, condition_index] = float(
                        row[spec.numerator]
                    )
                    denominator[cluster_index, model_index, condition_index] = float(
                        row[spec.denominator]
                    )
        summed_num = numerator.sum(axis=0)
        summed_den = denominator.sum(axis=0)
        if np.any(summed_den <= 0):
            raise ValueError(f"Estimand {spec.name} has an empty denominator")
        point = summed_num / summed_den
        boot_num = numerator[draws].sum(axis=1)
        boot_den = denominator[draws].sum(axis=1)
        boot = np.divide(
            boot_num,
            boot_den,
            out=np.full_like(boot_num, np.nan),
            where=boot_den > 0,
        )
        for model_index, model in enumerate(models):
            for condition_index, condition in enumerate(conditions):
                values = boot[:, model_index, condition_index]
                rows.append(
                    {
                        "estimand": spec.name,
                        "family": spec.family,
                        "scope": "model",
                        "model": model,
                        "contrast": condition,
                        "estimate": float(point[model_index, condition_index]),
                        "ci_low": float(np.nanquantile(values, 0.025)),
                        "ci_high": float(np.nanquantile(values, 0.975)),
                    }
                )
            values = boot[:, model_index, 1] - boot[:, model_index, 0]
            rows.append(
                {
                    "estimand": spec.name,
                    "family": spec.family,
                    "scope": "model",
                    "model": model,
                    "contrast": "cot_minus_nocot",
                    "estimate": float(point[model_index, 1] - point[model_index, 0]),
                    "ci_low": float(np.nanquantile(values, 0.025)),
                    "ci_high": float(np.nanquantile(values, 0.975)),
                }
            )
        equal_point = point.mean(axis=0)
        equal_boot = np.nanmean(boot, axis=1)
        for condition_index, condition in enumerate(conditions):
            values = equal_boot[:, condition_index]
            rows.append(
                {
                    "estimand": spec.name,
                    "family": spec.family,
                    "scope": "equal_model_mean",
                    "model": "equal_model_mean",
                    "contrast": condition,
                    "estimate": float(equal_point[condition_index]),
                    "ci_low": float(np.nanquantile(values, 0.025)),
                    "ci_high": float(np.nanquantile(values, 0.975)),
                }
            )
        values = equal_boot[:, 1] - equal_boot[:, 0]
        rows.append(
            {
                "estimand": spec.name,
                "family": spec.family,
                "scope": "equal_model_mean",
                "model": "equal_model_mean",
                "contrast": "cot_minus_nocot",
                "estimate": float(equal_point[1] - equal_point[0]),
                "ci_low": float(np.nanquantile(values, 0.025)),
                "ci_high": float(np.nanquantile(values, 0.975)),
            }
        )
    result = pd.DataFrame(rows)
    result["bootstrap_replicates"] = replicates
    result["bootstrap_seed"] = seed
    result["bootstrap_unit"] = "matched_global_session_environment_seed_cluster"
    result["interval_type"] = "percentile_95_conditional_on_fitted_oof_predictions"
    return result


def _fixed_fit_path(
    config: PlanningSourceConfig, item: dict[str, Any]
) -> Path:
    root = (
        config.fixed_k5_root
        if item["source_artifact"] == "this_run"
        else config.primary_root
    )
    return root / item["source_relative_path"]


def _write_manifest(
    output: Path,
    *,
    config: PlanningSourceConfig,
    state: dict[str, Any],
    command: list[str],
) -> None:
    shutil.copy2(config.path, output / "analysis_config.snapshot.yaml")
    payload = {
        "schema_version": 1,
        "status": "running",
        "issue": 33,
        "artifact_id": config.output_artifact_id,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "command": command,
        "git": state,
        "analysis_config": str(config.path),
        "analysis_config_sha256": config.sha256,
        "inputs": [
            {
                "artifact_id": config.raw["primary_run"]["artifact_id"],
                "uri": "external://llm-two-step-policy-dynamics/model-v2-runs/20260831_6_model-v2_01e2c45",
                "checksum_manifest_sha256": file_sha256(config.primary_root / "checksums.sha256"),
            },
            {
                "artifact_id": config.raw["fixed_k5_run"]["artifact_id"],
                "uri": "external://llm-two-step-policy-dynamics/model-v2-fixed-k5-runs/20260903_24_fixed-k5_bc9e27f",
                "fit_index_sha256": file_sha256(config.fixed_k5_root / "fit_index.json"),
            },
        ],
        "packages": runtime_versions(),
        "state_labels_are_fit_local": True,
        "model_refitting_performed": False,
    }
    (output / "run_manifest.json").write_text(json.dumps(payload, indent=2, sort_keys=True))


def run_planning_source_attribution(
    config_path: str | Path,
    *,
    repo_root: str | Path,
    command: list[str],
) -> Path:
    """Replay frozen fits and write a closure-audited Issue-33 artifact."""

    config = PlanningSourceConfig.load(config_path)
    state = git_state(repo_root)
    if state["dirty"]:
        raise RuntimeError("Issue-33 attribution requires a clean committed worktree")
    if not (config.primary_root / "_SUCCESS").exists():
        raise RuntimeError("Primary model-v2 run is incomplete")
    verify_checksums(config.primary_root)
    fixed_index = _load_fit_index(config.k5_analysis)
    run_id = f"{date.today():%Y%m%d}_33_planning-source_{state['short_commit']}"
    output = config.output_root / run_id
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite Issue-33 output: {output}")
    output.mkdir(parents=True)
    _write_manifest(output, config=config, state=state, command=command)

    trial_tables: list[pd.DataFrame] = []
    session_tables: list[pd.DataFrame] = []
    state_rows: list[dict[str, Any]] = []
    closure_rows: list[dict[str, Any]] = []
    tasks = [
        (cell, outer)
        for cell in config.k5_analysis.refit.cells
        for outer in config.outer_folds
    ]
    if {(cell.model, cell.condition) for cell, _ in tasks} != {
        (model, condition) for model in config.models for condition in config.conditions
    }:
        raise RuntimeError("Configured cells do not match the frozen four-model design")

    for cell, outer in tqdm(
        tasks, desc="Planning-source attribution", unit="outer fit", dynamic_ncols=True
    ):
        dataset = load_trial_dataset(
            cell.input_jsonl,
            expected_model=cell.model,
            expected_condition=cell.condition,
            expected_sessions=50,
            expected_trials=250,
        )
        if dataset.source_sha256 != PRIMARY_INPUT_SHA256[(cell.model, cell.condition)]:
            raise RuntimeError("Frozen behavioral input checksum mismatch")
        folds = outer_fold_ids(dataset.global_session_index)
        train = dataset.subset(np.flatnonzero(folds != outer))
        test = dataset.subset(np.flatnonzero(folds == outer))
        cell_root = config.primary_root / "cells" / _cell_slug(cell.model, cell.condition)

        full_k = _selected_k(cell_root, outer, "full")
        no_mbr_k = _selected_k(cell_root, outer, "no_mbr")
        full_fit = FitResult.load(
            cell_root / f"outer_{outer}" / "full" / f"K{full_k}" / "outer_refit"
        )
        no_mbr_fit = FitResult.load(
            cell_root / f"outer_{outer}" / "no_mbr" / f"K{no_mbr_k}" / "outer_refit"
        )
        _validate_fit(full_fit, train, candidate="full", k=full_k)
        _validate_fit(no_mbr_fit, train, candidate="no_mbr", k=no_mbr_k)
        profiles, archetypes, _ = _functional_archetypes(
            full_fit, train, tie_tolerance=config.direction_tolerance
        )
        state_rows.extend(
            _state_profile_rows(
                topology="selected_k",
                model=cell.model,
                condition=cell.condition,
                outer=outer,
                fit=full_fit,
                profiles=profiles,
                archetypes=archetypes,
            )
        )
        trials, sessions, diagnostics = _trial_and_session_rows(
            topology="selected_k",
            dataset=test,
            outer=outer,
            full_fit=full_fit,
            no_mbr_fit=no_mbr_fit,
            archetypes=archetypes,
            direction_tolerance=config.direction_tolerance,
            closure_tolerance=config.closure_tolerance,
        )
        trial_tables.append(trials)
        session_tables.append(sessions)

        frozen_session = pd.read_csv(cell_root / "session_oof_controller_magnitude.csv")
        frozen_session = frozen_session[frozen_session["outer_fold"] == outer].sort_values(
            "global_session_index"
        )
        observed_session = sessions.sort_values("global_session_index")
        magnitude_session_error = float(
            np.max(
                np.abs(
                    observed_session["mbr_magnitude_mean_abs_logit"].to_numpy()
                    - frozen_session["effective_mbr_mean_abs_logit"].to_numpy()
                )
            )
        )
        frozen_delta = pd.read_csv(cell_root / "session_delta_cvll_mbr.csv")
        frozen_delta = frozen_delta[frozen_delta["outer_fold"] == outer].sort_values(
            "global_session_index"
        )
        delta_session_error = float(
            np.max(
                np.abs(
                    observed_session["delta_ll_sum"].to_numpy()
                    - frozen_delta["delta_stage1_ll_mbr"].to_numpy()
                )
            )
        )
        if max(magnitude_session_error, delta_session_error) > config.closure_tolerance:
            raise RuntimeError("Selected-K attribution failed frozen Figure-2 session closure")
        closure_rows.append(
            {
                "topology": "selected_k",
                "model": cell.model,
                "condition": cell.condition,
                "outer_fold": outer,
                "full_k": full_k,
                "no_mbr_k": no_mbr_k,
                **diagnostics,
                "maximum_session_magnitude_closure_error": magnitude_session_error,
                "maximum_session_delta_ll_closure_error": delta_session_error,
            }
        )

        fixed_item = fixed_index[(cell.model, cell.condition, outer)]
        fixed_fit = FitResult.load(_fixed_fit_path(config, fixed_item))
        _validate_fit(fixed_fit, train, candidate="full", k=5)
        fixed_profiles, fixed_archetypes, _ = _functional_archetypes(
            fixed_fit, train, tie_tolerance=config.direction_tolerance
        )
        state_rows.extend(
            _state_profile_rows(
                topology="fixed_k5",
                model=cell.model,
                condition=cell.condition,
                outer=outer,
                fit=fixed_fit,
                profiles=fixed_profiles,
                archetypes=fixed_archetypes,
            )
        )
        fixed_trials, fixed_sessions, fixed_diagnostics = _trial_and_session_rows(
            topology="fixed_k5",
            dataset=test,
            outer=outer,
            full_fit=fixed_fit,
            no_mbr_fit=None,
            archetypes=fixed_archetypes,
            direction_tolerance=config.direction_tolerance,
            closure_tolerance=config.closure_tolerance,
        )
        trial_tables.append(fixed_trials)
        session_tables.append(fixed_sessions)
        closure_rows.append(
            {
                "topology": "fixed_k5",
                "model": cell.model,
                "condition": cell.condition,
                "outer_fold": outer,
                "full_k": 5,
                "no_mbr_k": np.nan,
                **fixed_diagnostics,
                "maximum_session_magnitude_closure_error": np.nan,
                "maximum_session_delta_ll_closure_error": np.nan,
            }
        )

    trials = pd.concat(trial_tables, ignore_index=True)
    sessions = pd.concat(session_tables, ignore_index=True)
    states = pd.DataFrame(state_rows)
    closure = pd.DataFrame(closure_rows)
    selected_sessions = sessions[sessions["topology"] == "selected_k"].copy()
    fixed_sessions = sessions[sessions["topology"] == "fixed_k5"].copy()
    selected_bootstrap = matched_cluster_ratio_bootstrap(
        selected_sessions,
        models=config.models,
        replicates=config.bootstrap_replicates,
        seed=config.bootstrap_seed,
    )
    fixed_specs = [spec for spec in _estimands() if spec.family.startswith("mbr_")]
    fixed_bootstrap = matched_cluster_ratio_bootstrap(
        fixed_sessions,
        models=config.models,
        replicates=config.bootstrap_replicates,
        seed=config.bootstrap_seed,
        estimands=fixed_specs,
    )
    selected_bootstrap["topology"] = "selected_k"
    fixed_bootstrap["topology"] = "fixed_k5"
    bootstrap = pd.concat([selected_bootstrap, fixed_bootstrap], ignore_index=True)

    trials.to_csv(output / "trial_planning_source_attribution.csv.gz", index=False)
    sessions.to_csv(output / "session_planning_source_attribution.csv", index=False)
    states.to_csv(output / "local_state_host_profiles.csv", index=False)
    closure.to_csv(output / "closure_audit.csv", index=False)
    bootstrap.to_csv(output / "matched_cluster_bootstrap.csv", index=False)
    summary = {
        "status": "completed",
        "model_refitting_performed": False,
        "trial_rows": int(len(trials)),
        "selected_k_trial_rows": int((trials["topology"] == "selected_k").sum()),
        "fixed_k5_trial_rows": int((trials["topology"] == "fixed_k5").sum()),
        "session_rows": int(len(sessions)),
        "local_state_rows": int(len(states)),
        "outer_fits": int(len(closure)),
        "selected_k_fits": int((closure["topology"] == "selected_k").sum()),
        "fixed_k5_fits": int((closure["topology"] == "fixed_k5").sum()),
        "maximum_closure_error": float(
            np.nanmax(
                closure[
                    [
                        "maximum_trial_magnitude_closure_error",
                        "maximum_session_magnitude_closure_error",
                        "maximum_session_delta_ll_closure_error",
                    ]
                ].to_numpy()
            )
        ),
        "invalid_trial_count": 0,
        "excluded_session_count": 0,
        "bootstrap_replicates": config.bootstrap_replicates,
        "bootstrap_seed": config.bootstrap_seed,
    }
    (output / "analysis_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
    manifest_path = output / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["status"] = "completed"
    manifest["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True))
    (output / "_SUCCESS").write_text("complete\n")
    write_checksums(output)
    return output
