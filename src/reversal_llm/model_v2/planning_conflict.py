"""OOF analysis of whether MBr changes choices when controllers disagree.

This module performs no model fitting. It derives binary action probabilities
from the validated Issue-33 trial likelihoods, restricts to trials on which the
signed MBr and combined non-MBr contributions conflict, and reduces them using
the frozen matched-session bootstrap.
"""

from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from .config import PRIMARY_MODELS, file_sha256, load_yaml
from .planning_source import RatioEstimand, matched_cluster_ratio_bootstrap
from .provenance import git_state, runtime_versions, verify_checksums, write_checksums


REQUIRED_COLUMNS = {
    "topology",
    "model",
    "condition",
    "global_session_index",
    "environment_seed",
    "outer_fold",
    "round",
    "a1_positive",
    "mbr_signed_logit",
    "non_mbr_signed_logit",
    "mbr_non_mbr_relation",
    "mbr_observed_choice_relation",
    "full_stage1_log_likelihood",
    "no_mbr_stage1_log_likelihood",
    "delta_ll_mbr",
}

SESSION_KEYS = (
    "model",
    "condition",
    "global_session_index",
    "environment_seed",
    "outer_fold",
)


def _resolved_path(value: str, *, config_dir: Path, field: str) -> Path:
    expanded = os.path.expandvars(value)
    if "$" in expanded:
        raise ValueError(f"Unresolved environment variable in {field}: {value}")
    path = Path(expanded)
    return (config_dir / path).resolve() if not path.is_absolute() else path.resolve()


@dataclass(frozen=True)
class PlanningConflictConfig:
    path: Path
    sha256: str
    raw: dict[str, Any]
    upstream_root: Path
    output_root: Path
    output_artifact_id: str
    models: tuple[str, ...]
    conditions: tuple[str, ...]
    direction_tolerance: float
    closure_tolerance: float
    decision_threshold: float
    bootstrap_replicates: int
    bootstrap_seed: int

    @classmethod
    def load(cls, path: str | Path) -> "PlanningConflictConfig":
        source = Path(path).resolve()
        raw = load_yaml(source)
        if (
            raw.get("run_kind") != "model_v2_planning_conflict"
            or int(raw.get("issue", -1)) != 36
            or raw.get("status") != "frozen_for_execution"
        ):
            raise ValueError("Config is not the frozen Issue-36 planning-conflict contract")
        analysis = raw["analysis"]
        uncertainty = raw["uncertainty"]
        reporting = raw["reporting"]
        models = tuple(analysis["models"])
        conditions = tuple(analysis["conditions"])
        if (
            set(models) != PRIMARY_MODELS
            or len(models) != 4
            or conditions != ("nocot", "cot")
            or analysis.get("topology") != "selected_k"
            or analysis.get("conflict_relation") != "conflict"
            or analysis.get("planning_direction_source") != "signed_oof_mbr_logit"
            or analysis.get("probability_source")
            != "exp_observed_action_oof_log_likelihood"
            or float(analysis.get("decision_threshold", -1)) != 0.5
            or uncertainty.get("unit")
            != "matched_global_session_environment_seed_cluster"
            or uncertainty.get("aggregation")
            != "pooled_conflict_trials_within_model_then_equal_model"
            or uncertainty.get("interval") != "percentile_95"
            or int(uncertainty.get("bootstrap_replicates", -1)) != 10_000
            or reporting.get("fold_as_independent_unit") != "forbidden"
            or reporting.get("model_refitting") is not False
            or reporting.get("causal_intervention_claim") != "forbidden"
        ):
            raise ValueError("Issue-36 analysis or reporting contract was changed")
        return cls(
            path=source,
            sha256=file_sha256(source),
            raw=raw,
            upstream_root=_resolved_path(
                raw["upstream"]["root"], config_dir=source.parent, field="upstream.root"
            ),
            output_root=_resolved_path(
                raw["output"]["root"], config_dir=source.parent, field="output.root"
            ),
            output_artifact_id=str(raw["output"]["artifact_id"]),
            models=models,
            conditions=conditions,
            direction_tolerance=float(analysis["direction_tolerance_logit"]),
            closure_tolerance=float(analysis["closure_tolerance"]),
            decision_threshold=float(analysis["decision_threshold"]),
            bootstrap_replicates=int(uncertainty["bootstrap_replicates"]),
            bootstrap_seed=int(uncertainty["bootstrap_seed"]),
        )


def derive_conflict_trials(
    trials: pd.DataFrame,
    *,
    direction_tolerance: float,
    decision_threshold: float = 0.5,
) -> pd.DataFrame:
    """Return conflict trials with planning-aligned probabilities and decisions."""

    missing = REQUIRED_COLUMNS.difference(trials.columns)
    if missing:
        raise ValueError(f"Issue-33 trial table is missing columns: {sorted(missing)}")
    selected = trials[trials["topology"] == "selected_k"].copy()
    if selected.empty:
        raise ValueError("Issue-33 trial table contains no selected-K rows")
    numeric = selected[
        [
            "mbr_signed_logit",
            "non_mbr_signed_logit",
            "full_stage1_log_likelihood",
            "no_mbr_stage1_log_likelihood",
            "delta_ll_mbr",
        ]
    ].to_numpy(float)
    if not np.isfinite(numeric).all():
        raise ValueError("Selected-K trial inputs contain non-finite values")
    if (
        selected["full_stage1_log_likelihood"].max() > direction_tolerance
        or selected["no_mbr_stage1_log_likelihood"].max() > direction_tolerance
    ):
        raise ValueError("Observed-action log likelihood must not be positive")
    observed_delta = (
        selected["full_stage1_log_likelihood"]
        - selected["no_mbr_stage1_log_likelihood"]
    )
    if not np.allclose(
        observed_delta,
        selected["delta_ll_mbr"],
        rtol=0.0,
        atol=direction_tolerance,
    ):
        raise ValueError("Issue-33 per-trial likelihood difference failed closure")

    conflict = selected[selected["mbr_non_mbr_relation"] == "conflict"].copy()
    active = (
        conflict["mbr_signed_logit"].abs() > direction_tolerance
    ) & (conflict["non_mbr_signed_logit"].abs() > direction_tolerance)
    opposed = conflict["mbr_signed_logit"] * conflict["non_mbr_signed_logit"] < 0
    if not bool((active & opposed).all()):
        raise ValueError("Stored conflict label disagrees with signed controller contributions")

    choice_sign = np.where(conflict["a1_positive"].to_numpy(float) > 0, 1.0, -1.0)
    planning_product = choice_sign * conflict["mbr_signed_logit"].to_numpy(float)
    if np.any(np.abs(planning_product) <= direction_tolerance):
        raise ValueError("A conflict trial has neutral planning direction")
    observed_follows = planning_product > 0
    stored_follows = conflict["mbr_observed_choice_relation"].eq("supports").to_numpy()
    stored_opposes = conflict["mbr_observed_choice_relation"].eq("opposes").to_numpy()
    if not (np.array_equal(observed_follows, stored_follows) and np.all(stored_follows | stored_opposes)):
        raise ValueError("Stored observed-choice relation disagrees with reconstructed direction")

    p_observed_full = np.exp(conflict["full_stage1_log_likelihood"].to_numpy(float))
    p_observed_no_mbr = np.exp(conflict["no_mbr_stage1_log_likelihood"].to_numpy(float))
    if (
        np.any((p_observed_full < 0) | (p_observed_full > 1))
        or np.any((p_observed_no_mbr < 0) | (p_observed_no_mbr > 1))
    ):
        raise ValueError("Recovered observed-action probability is outside [0, 1]")
    p_plan_full = np.where(observed_follows, p_observed_full, 1.0 - p_observed_full)
    p_plan_no_mbr = np.where(
        observed_follows, p_observed_no_mbr, 1.0 - p_observed_no_mbr
    )

    full_tie = p_plan_full == decision_threshold
    no_mbr_tie = p_plan_no_mbr == decision_threshold
    any_tie = full_tie | no_mbr_tie
    planning_takeover = (
        (p_plan_no_mbr < decision_threshold)
        & (p_plan_full > decision_threshold)
        & ~any_tie
    )
    counter_direction_flip = (
        (p_plan_no_mbr > decision_threshold)
        & (p_plan_full < decision_threshold)
        & ~any_tie
    )
    stable_planning = (
        (p_plan_no_mbr > decision_threshold)
        & (p_plan_full > decision_threshold)
        & ~any_tie
    )
    stable_non_planning = (
        (p_plan_no_mbr < decision_threshold)
        & (p_plan_full < decision_threshold)
        & ~any_tie
    )
    categories = np.stack(
        [planning_takeover, counter_direction_flip, stable_planning, stable_non_planning, any_tie],
        axis=1,
    )
    if not np.all(categories.sum(axis=1) == 1):
        raise RuntimeError("Predicted decision categories do not partition conflict trials")

    conflict["observed_follows_planning"] = observed_follows.astype(np.int8)
    conflict["p_planning_action_full"] = p_plan_full
    conflict["p_planning_action_no_mbr"] = p_plan_no_mbr
    conflict["delta_p_planning_action"] = p_plan_full - p_plan_no_mbr
    conflict["planning_takeover"] = planning_takeover.astype(np.int8)
    conflict["counter_direction_flip"] = counter_direction_flip.astype(np.int8)
    conflict["stable_planning_prediction"] = stable_planning.astype(np.int8)
    conflict["stable_non_planning_prediction"] = stable_non_planning.astype(np.int8)
    conflict["exact_probability_tie"] = any_tie.astype(np.int8)
    return conflict


def reduce_conflict_sessions(
    all_selected_trials: pd.DataFrame,
    conflict_trials: pd.DataFrame,
) -> pd.DataFrame:
    """Reduce derived quantities to one numerator/denominator row per session."""

    base = (
        all_selected_trials.groupby(list(SESSION_KEYS), sort=False)
        .size()
        .rename("n_trials")
        .reset_index()
    )
    sums = (
        conflict_trials.assign(
            conflict_trial_count=1,
            p_plan_full_sum=conflict_trials["p_planning_action_full"],
            p_plan_no_mbr_sum=conflict_trials["p_planning_action_no_mbr"],
            delta_p_plan_sum=conflict_trials["delta_p_planning_action"],
            observed_plan_count=conflict_trials["observed_follows_planning"],
            conflict_delta_ll_sum=conflict_trials["delta_ll_mbr"],
        )
        .groupby(list(SESSION_KEYS), sort=False)[
            [
                "conflict_trial_count",
                "p_plan_full_sum",
                "p_plan_no_mbr_sum",
                "delta_p_plan_sum",
                "observed_plan_count",
                "planning_takeover",
                "counter_direction_flip",
                "stable_planning_prediction",
                "stable_non_planning_prediction",
                "exact_probability_tie",
                "conflict_delta_ll_sum",
            ]
        ]
        .sum()
        .reset_index()
    )
    sessions = base.merge(sums, on=list(SESSION_KEYS), how="left", validate="one_to_one")
    count_columns = [
        "conflict_trial_count",
        "observed_plan_count",
        "planning_takeover",
        "counter_direction_flip",
        "stable_planning_prediction",
        "stable_non_planning_prediction",
        "exact_probability_tie",
    ]
    sum_columns = [
        "p_plan_full_sum",
        "p_plan_no_mbr_sum",
        "delta_p_plan_sum",
        "conflict_delta_ll_sum",
    ]
    sessions[count_columns] = sessions[count_columns].fillna(0).astype(np.int64)
    sessions[sum_columns] = sessions[sum_columns].fillna(0.0).astype(float)
    decision_total = sessions[
        [
            "planning_takeover",
            "counter_direction_flip",
            "stable_planning_prediction",
            "stable_non_planning_prediction",
            "exact_probability_tie",
        ]
    ].sum(axis=1)
    if not np.array_equal(decision_total, sessions["conflict_trial_count"]):
        raise RuntimeError("Session decision categories failed conflict-count closure")
    return sessions.sort_values(list(SESSION_KEYS), kind="mergesort").reset_index(drop=True)


def _estimands() -> list[RatioEstimand]:
    return [
        RatioEstimand(
            "conflict_trial_fraction",
            "conflict_trial_count",
            "n_trials",
            "denominator_transparency",
        ),
        RatioEstimand(
            "p_planning_action_full",
            "p_plan_full_sum",
            "conflict_trial_count",
            "planning_probability",
        ),
        RatioEstimand(
            "p_planning_action_no_mbr",
            "p_plan_no_mbr_sum",
            "conflict_trial_count",
            "planning_probability",
        ),
        RatioEstimand(
            "delta_p_planning_action",
            "delta_p_plan_sum",
            "conflict_trial_count",
            "planning_probability_shift",
        ),
        RatioEstimand(
            "observed_planning_choice_rate",
            "observed_plan_count",
            "conflict_trial_count",
            "observed_choice",
        ),
        RatioEstimand(
            "planning_takeover_rate",
            "planning_takeover",
            "conflict_trial_count",
            "predicted_decision",
        ),
        RatioEstimand(
            "counter_direction_flip_rate",
            "counter_direction_flip",
            "conflict_trial_count",
            "predicted_decision",
        ),
        RatioEstimand(
            "stable_planning_prediction_rate",
            "stable_planning_prediction",
            "conflict_trial_count",
            "predicted_decision",
        ),
        RatioEstimand(
            "stable_non_planning_prediction_rate",
            "stable_non_planning_prediction",
            "conflict_trial_count",
            "predicted_decision",
        ),
        RatioEstimand(
            "exact_probability_tie_rate",
            "exact_probability_tie",
            "conflict_trial_count",
            "predicted_decision",
        ),
        RatioEstimand(
            "conflict_conditional_delta_ll",
            "conflict_delta_ll_sum",
            "conflict_trial_count",
            "issue33_closure",
        ),
    ]


def _validate_coverage(
    selected: pd.DataFrame,
    sessions: pd.DataFrame,
    *,
    config: PlanningConflictConfig,
) -> None:
    key_columns = ["model", "condition", "global_session_index", "round"]
    if len(selected) != 100_000 or selected.duplicated(key_columns).any():
        raise RuntimeError("Expected 100,000 unique selected-K OOF trial rows")
    if len(sessions) != 400:
        raise RuntimeError("Expected 400 model-condition-session rows")
    if set(selected["model"]) != set(config.models) or set(selected["condition"]) != set(
        config.conditions
    ):
        raise RuntimeError("Selected-K rows do not contain the frozen eight cells")
    clusters = sessions[["global_session_index", "environment_seed"]].drop_duplicates()
    if len(clusters) != 50 or set(sessions["n_trials"]) != {250}:
        raise RuntimeError("Expected 50 matched clusters and 250 trials per session")
    cell_counts = sessions.groupby(["model", "condition"], sort=False).size()
    if len(cell_counts) != 8 or not (cell_counts == 50).all():
        raise RuntimeError("Expected 50 sessions in every model-condition cell")


def _write_manifest(
    output: Path,
    *,
    config: PlanningConflictConfig,
    state: dict[str, Any],
    command: list[str],
) -> None:
    shutil.copy2(config.path, output / "analysis_config.snapshot.yaml")
    upstream = config.raw["upstream"]
    payload = {
        "schema_version": 1,
        "status": "running",
        "issue": 36,
        "artifact_id": config.output_artifact_id,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "command": command,
        "git": state,
        "analysis_config": str(config.path),
        "analysis_config_sha256": config.sha256,
        "input": {
            "artifact_id": upstream["artifact_id"],
            "uri": upstream["uri"],
            "checksums_sha256": file_sha256(config.upstream_root / "checksums.sha256"),
            "trial_table_sha256": file_sha256(
                config.upstream_root / "trial_planning_source_attribution.csv.gz"
            ),
        },
        "packages": runtime_versions(),
        "model_refitting_performed": False,
        "input_topology": "independently_inner_selected_and_refitted_oof",
        "primary_condition": "cot",
        "statistical_unit": "matched_global_session_environment_seed_cluster",
    }
    (output / "run_manifest.json").write_text(json.dumps(payload, indent=2, sort_keys=True))


def run_planning_conflict(
    config_path: str | Path,
    *,
    repo_root: str | Path,
    command: list[str],
) -> Path:
    """Derive and bootstrap the frozen Issue-36 planning-conflict estimands."""

    config = PlanningConflictConfig.load(config_path)
    state = git_state(repo_root)
    if state["dirty"]:
        raise RuntimeError("Issue-36 analysis requires a clean committed worktree")
    if not (config.upstream_root / "_SUCCESS").exists():
        raise RuntimeError("Validated Issue-33 upstream artifact is incomplete")
    verify_checksums(config.upstream_root)
    upstream = config.raw["upstream"]
    if file_sha256(config.upstream_root / "checksums.sha256") != upstream["checksums_sha256"]:
        raise RuntimeError("Issue-33 checksum-manifest identity changed")
    trial_path = config.upstream_root / "trial_planning_source_attribution.csv.gz"
    if file_sha256(trial_path) != upstream["trial_table_sha256"]:
        raise RuntimeError("Issue-33 trial-table identity changed")

    run_id = f"{date.today():%Y%m%d}_36_planning-conflict_{state['short_commit']}"
    output = config.output_root / run_id
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite Issue-36 output: {output}")
    output.mkdir(parents=True)
    _write_manifest(output, config=config, state=state, command=command)

    with tqdm(total=4, desc="Planning-conflict analysis", unit="step", dynamic_ncols=True) as bar:
        trials = pd.read_csv(trial_path)
        selected = trials[trials["topology"] == "selected_k"].copy()
        bar.update()
        conflict = derive_conflict_trials(
            trials,
            direction_tolerance=config.direction_tolerance,
            decision_threshold=config.decision_threshold,
        )
        bar.update()
        sessions = reduce_conflict_sessions(selected, conflict)
        _validate_coverage(selected, sessions, config=config)
        bar.update()
        bootstrap = matched_cluster_ratio_bootstrap(
            sessions,
            models=config.models,
            replicates=config.bootstrap_replicates,
            seed=config.bootstrap_seed,
            estimands=_estimands(),
        )
        bar.update()

    upstream_sessions = pd.read_csv(
        config.upstream_root / "session_planning_source_attribution.csv"
    )
    upstream_sessions = upstream_sessions[upstream_sessions["topology"] == "selected_k"]
    check = sessions.merge(
        upstream_sessions[
            [
                *SESSION_KEYS,
                "relation_conflict_trial_count",
                "relation_conflict_delta_ll_sum",
            ]
        ],
        on=list(SESSION_KEYS),
        how="left",
        validate="one_to_one",
    )
    count_error = int(
        np.max(
            np.abs(
                check["conflict_trial_count"].to_numpy(int)
                - check["relation_conflict_trial_count"].to_numpy(int)
            )
        )
    )
    ll_error = float(
        np.max(
            np.abs(
                check["conflict_delta_ll_sum"].to_numpy(float)
                - check["relation_conflict_delta_ll_sum"].to_numpy(float)
            )
        )
    )
    if count_error != 0 or ll_error > config.closure_tolerance:
        raise RuntimeError("Issue-36 reductions failed Issue-33 conflict closure")

    conflict.to_csv(output / "trial_planning_conflict.csv.gz", index=False)
    sessions.to_csv(output / "session_planning_conflict.csv", index=False)
    bootstrap.to_csv(output / "matched_cluster_bootstrap.csv", index=False)
    pd.DataFrame(
        [
            {
                "issue33_conflict_count_max_abs_error": count_error,
                "issue33_conflict_delta_ll_max_abs_error": ll_error,
                "decision_category_count_max_abs_error": int(
                    np.max(
                        np.abs(
                            sessions[
                                [
                                    "planning_takeover",
                                    "counter_direction_flip",
                                    "stable_planning_prediction",
                                    "stable_non_planning_prediction",
                                    "exact_probability_tie",
                                ]
                            ].sum(axis=1)
                            - sessions["conflict_trial_count"]
                        )
                    )
                ),
            }
        ]
    ).to_csv(output / "closure_audit.csv", index=False)

    def estimate(name: str, contrast: str = "cot") -> dict[str, float]:
        row = bootstrap[
            (bootstrap["estimand"] == name)
            & (bootstrap["scope"] == "equal_model_mean")
            & (bootstrap["contrast"] == contrast)
        ]
        if len(row) != 1:
            raise RuntimeError(f"Missing equal-model bootstrap row: {name}, {contrast}")
        found = row.iloc[0]
        return {
            "estimate": float(found["estimate"]),
            "ci_low": float(found["ci_low"]),
            "ci_high": float(found["ci_high"]),
        }

    summary = {
        "status": "completed",
        "model_refitting_performed": False,
        "selected_k_trial_rows": int(len(selected)),
        "conflict_trial_rows": int(len(conflict)),
        "session_rows": int(len(sessions)),
        "matched_clusters": 50,
        "invalid_trial_count": 0,
        "excluded_session_count": 0,
        "bootstrap_replicates": config.bootstrap_replicates,
        "bootstrap_seed": config.bootstrap_seed,
        "primary_cot": {
            "conflict_trial_fraction": estimate("conflict_trial_fraction"),
            "delta_p_planning_action": estimate("delta_p_planning_action"),
            "observed_planning_choice_rate": estimate("observed_planning_choice_rate"),
            "planning_takeover_rate": estimate("planning_takeover_rate"),
            "counter_direction_flip_rate": estimate("counter_direction_flip_rate"),
        },
        "cot_minus_nocot": {
            "delta_p_planning_action": estimate(
                "delta_p_planning_action", "cot_minus_nocot"
            ),
            "observed_planning_choice_rate": estimate(
                "observed_planning_choice_rate", "cot_minus_nocot"
            ),
        },
        "maximum_closure_error": max(float(count_error), ll_error),
    }
    (output / "analysis_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
    manifest_path = output / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["status"] = "completed"
    manifest["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    (output / "_SUCCESS").write_text("complete\n")
    write_checksums(output)
    return output

