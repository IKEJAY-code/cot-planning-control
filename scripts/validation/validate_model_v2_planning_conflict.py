"""Independent validation of the Issue-36 planning-conflict analysis.

The validator intentionally does not import the production derivation or
session-reduction functions. It reconstructs every trial quantity, pooled
estimand and matched-cluster interval from the frozen Issue-33 input.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


MODELS = (
    "hosted_vllm/qwen3-14b",
    "hosted_vllm/gemma-4-12b-it",
    "hosted_vllm/glm-4.7-flash",
    "hosted_vllm/qwen3.5-35b-a3b",
)
CONDITIONS = ("nocot", "cot")
SESSION_KEYS = (
    "model",
    "condition",
    "global_session_index",
    "environment_seed",
    "outer_fold",
)
SPECS = (
    ("conflict_trial_fraction", "conflict_trial_count", "n_trials"),
    ("p_planning_action_full", "p_plan_full_sum", "conflict_trial_count"),
    ("p_planning_action_no_mbr", "p_plan_no_mbr_sum", "conflict_trial_count"),
    ("delta_p_planning_action", "delta_p_plan_sum", "conflict_trial_count"),
    ("observed_planning_choice_rate", "observed_plan_count", "conflict_trial_count"),
    ("planning_takeover_rate", "planning_takeover", "conflict_trial_count"),
    (
        "counter_direction_flip_rate",
        "counter_direction_flip",
        "conflict_trial_count",
    ),
    (
        "stable_planning_prediction_rate",
        "stable_planning_prediction",
        "conflict_trial_count",
    ),
    (
        "stable_non_planning_prediction_rate",
        "stable_non_planning_prediction",
        "conflict_trial_count",
    ),
    ("exact_probability_tie_rate", "exact_probability_tie", "conflict_trial_count"),
    ("conflict_conditional_delta_ll", "conflict_delta_ll_sum", "conflict_trial_count"),
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_checksums(root: Path) -> None:
    for line in (root / "checksums.sha256").read_text().splitlines():
        expected, relative = line.split("  ", maxsplit=1)
        path = root / relative
        if not path.exists() or sha256(path) != expected:
            raise RuntimeError(f"Checksum mismatch: {path}")


def resolve(value: str) -> Path:
    expanded = os.path.expandvars(value)
    if "$" in expanded:
        raise ValueError(f"Unresolved path: {value}")
    return Path(expanded).resolve()


def git_state(root: Path) -> dict[str, object]:
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True, stderr=subprocess.DEVNULL
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=root, text=True, stderr=subprocess.DEVNULL
        )
        return {"commit": commit, "short_commit": commit[:7], "dirty": bool(status.strip())}
    except (subprocess.CalledProcessError, FileNotFoundError):
        return {"commit": "unknown", "short_commit": "unknown", "dirty": False}


def reconstruct_trials(upstream: pd.DataFrame) -> pd.DataFrame:
    selected = upstream[upstream["topology"] == "selected_k"].copy()
    conflict = selected[selected["mbr_non_mbr_relation"] == "conflict"].copy()
    choice_sign = np.where(conflict["a1_positive"].to_numpy(float) > 0, 1.0, -1.0)
    follows = choice_sign * conflict["mbr_signed_logit"].to_numpy(float) > 0
    p_obs_full = np.exp(conflict["full_stage1_log_likelihood"].to_numpy(float))
    p_obs_no = np.exp(conflict["no_mbr_stage1_log_likelihood"].to_numpy(float))
    p_full = np.where(follows, p_obs_full, 1 - p_obs_full)
    p_no = np.where(follows, p_obs_no, 1 - p_obs_no)
    tie = (p_full == 0.5) | (p_no == 0.5)
    conflict["observed_follows_planning"] = follows.astype(np.int8)
    conflict["p_planning_action_full"] = p_full
    conflict["p_planning_action_no_mbr"] = p_no
    conflict["delta_p_planning_action"] = p_full - p_no
    conflict["planning_takeover"] = ((p_no < 0.5) & (p_full > 0.5) & ~tie).astype(np.int8)
    conflict["counter_direction_flip"] = (
        (p_no > 0.5) & (p_full < 0.5) & ~tie
    ).astype(np.int8)
    conflict["stable_planning_prediction"] = (
        (p_no > 0.5) & (p_full > 0.5) & ~tie
    ).astype(np.int8)
    conflict["stable_non_planning_prediction"] = (
        (p_no < 0.5) & (p_full < 0.5) & ~tie
    ).astype(np.int8)
    conflict["exact_probability_tie"] = tie.astype(np.int8)
    return conflict


def reconstruct_sessions(selected: pd.DataFrame, conflict: pd.DataFrame) -> pd.DataFrame:
    base = (
        selected.groupby(list(SESSION_KEYS), sort=False)
        .size()
        .rename("n_trials")
        .reset_index()
    )
    frames = []
    for key, group in conflict.groupby(list(SESSION_KEYS), sort=False):
        frames.append(
            {
                **dict(zip(SESSION_KEYS, key, strict=True)),
                "conflict_trial_count": len(group),
                "p_plan_full_sum": group["p_planning_action_full"].sum(),
                "p_plan_no_mbr_sum": group["p_planning_action_no_mbr"].sum(),
                "delta_p_plan_sum": group["delta_p_planning_action"].sum(),
                "observed_plan_count": group["observed_follows_planning"].sum(),
                "planning_takeover": group["planning_takeover"].sum(),
                "counter_direction_flip": group["counter_direction_flip"].sum(),
                "stable_planning_prediction": group["stable_planning_prediction"].sum(),
                "stable_non_planning_prediction": group[
                    "stable_non_planning_prediction"
                ].sum(),
                "exact_probability_tie": group["exact_probability_tie"].sum(),
                "conflict_delta_ll_sum": group["delta_ll_mbr"].sum(),
            }
        )
    sums = pd.DataFrame(frames)
    result = base.merge(sums, on=list(SESSION_KEYS), how="left", validate="one_to_one")
    result = result.fillna(0)
    return result.sort_values(list(SESSION_KEYS), kind="mergesort").reset_index(drop=True)


def bootstrap_rows(sessions: pd.DataFrame, *, replicates: int, seed: int) -> pd.DataFrame:
    clusters = (
        sessions[["global_session_index", "environment_seed"]]
        .drop_duplicates()
        .sort_values(["global_session_index", "environment_seed"])
        .reset_index(drop=True)
    )
    keys = [tuple(row) for row in clusters.to_numpy()]
    lookup = {
        (int(row.global_session_index), int(row.environment_seed), row.model, row.condition): i
        for i, row in sessions.reset_index(drop=True).iterrows()
    }
    draws = np.random.default_rng(seed).integers(0, 50, size=(replicates, 50))
    rows = []
    for name, numerator_name, denominator_name in SPECS:
        numerator = np.empty((50, 4, 2), dtype=float)
        denominator = np.empty_like(numerator)
        for cluster_index, (global_index, environment_seed) in enumerate(keys):
            for model_index, model in enumerate(MODELS):
                for condition_index, condition in enumerate(CONDITIONS):
                    row = sessions.iloc[
                        lookup[(int(global_index), int(environment_seed), model, condition)]
                    ]
                    numerator[cluster_index, model_index, condition_index] = row[
                        numerator_name
                    ]
                    denominator[cluster_index, model_index, condition_index] = row[
                        denominator_name
                    ]
        point = numerator.sum(axis=0) / denominator.sum(axis=0)
        boot = numerator[draws].sum(axis=1) / denominator[draws].sum(axis=1)
        for model_index, model in enumerate(MODELS):
            for condition_index, condition in enumerate(CONDITIONS):
                values = boot[:, model_index, condition_index]
                rows.append(
                    (
                        name,
                        "model",
                        model,
                        condition,
                        point[model_index, condition_index],
                        np.quantile(values, 0.025),
                        np.quantile(values, 0.975),
                    )
                )
            values = boot[:, model_index, 1] - boot[:, model_index, 0]
            rows.append(
                (
                    name,
                    "model",
                    model,
                    "cot_minus_nocot",
                    point[model_index, 1] - point[model_index, 0],
                    np.quantile(values, 0.025),
                    np.quantile(values, 0.975),
                )
            )
        equal_point = point.mean(axis=0)
        equal_boot = boot.mean(axis=1)
        for condition_index, condition in enumerate(CONDITIONS):
            values = equal_boot[:, condition_index]
            rows.append(
                (
                    name,
                    "equal_model_mean",
                    "equal_model_mean",
                    condition,
                    equal_point[condition_index],
                    np.quantile(values, 0.025),
                    np.quantile(values, 0.975),
                )
            )
        values = equal_boot[:, 1] - equal_boot[:, 0]
        rows.append(
            (
                name,
                "equal_model_mean",
                "equal_model_mean",
                "cot_minus_nocot",
                equal_point[1] - equal_point[0],
                np.quantile(values, 0.025),
                np.quantile(values, 0.975),
            )
        )
    return pd.DataFrame(
        rows,
        columns=["estimand", "scope", "model", "contrast", "estimate", "ci_low", "ci_high"],
    )


def maximum_numeric_error(left: pd.DataFrame, right: pd.DataFrame, columns: list[str]) -> float:
    return float(
        np.nanmax(
            np.abs(left[columns].to_numpy(float) - right[columns].to_numpy(float))
        )
    )


def validate(config_path: Path, analysis_root: Path, output_root: Path, repo_root: Path) -> Path:
    state = git_state(repo_root)
    if state["dirty"]:
        raise RuntimeError("Independent validation requires a clean committed worktree")
    raw = yaml.safe_load(config_path.read_text())
    upstream_root = resolve(raw["upstream"]["root"])
    verify_checksums(upstream_root)
    verify_checksums(analysis_root)
    if sha256(upstream_root / "checksums.sha256") != raw["upstream"]["checksums_sha256"]:
        raise RuntimeError("Configured upstream checksum identity changed")
    manifest = json.loads((analysis_root / "run_manifest.json").read_text())
    if manifest.get("issue") != 36 or manifest.get("status") != "completed":
        raise RuntimeError("Analysis manifest is not a completed Issue-36 artifact")

    upstream = pd.read_csv(upstream_root / "trial_planning_source_attribution.csv.gz")
    selected = upstream[upstream["topology"] == "selected_k"].copy()
    expected_trials = reconstruct_trials(upstream).sort_values(
        ["model", "condition", "global_session_index", "round"], kind="mergesort"
    )
    observed_trials = pd.read_csv(analysis_root / "trial_planning_conflict.csv.gz").sort_values(
        ["model", "condition", "global_session_index", "round"], kind="mergesort"
    )
    if not expected_trials[
        ["model", "condition", "global_session_index", "round"]
    ].reset_index(drop=True).equals(
        observed_trials[["model", "condition", "global_session_index", "round"]].reset_index(
            drop=True
        )
    ):
        raise RuntimeError("Derived conflict-trial keys differ from independent reconstruction")
    trial_columns = [
        "observed_follows_planning",
        "p_planning_action_full",
        "p_planning_action_no_mbr",
        "delta_p_planning_action",
        "planning_takeover",
        "counter_direction_flip",
        "stable_planning_prediction",
        "stable_non_planning_prediction",
        "exact_probability_tie",
    ]
    trial_error = maximum_numeric_error(expected_trials, observed_trials, trial_columns)

    expected_sessions = reconstruct_sessions(selected, expected_trials)
    observed_sessions = pd.read_csv(analysis_root / "session_planning_conflict.csv").sort_values(
        list(SESSION_KEYS), kind="mergesort"
    )
    session_columns = [
        "n_trials",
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
    session_error = maximum_numeric_error(expected_sessions, observed_sessions, session_columns)

    expected_bootstrap = bootstrap_rows(
        expected_sessions,
        replicates=int(raw["uncertainty"]["bootstrap_replicates"]),
        seed=int(raw["uncertainty"]["bootstrap_seed"]),
    ).sort_values(["estimand", "scope", "model", "contrast"], kind="mergesort")
    observed_bootstrap = pd.read_csv(analysis_root / "matched_cluster_bootstrap.csv").sort_values(
        ["estimand", "scope", "model", "contrast"], kind="mergesort"
    )
    bootstrap_error = maximum_numeric_error(
        expected_bootstrap, observed_bootstrap, ["estimate", "ci_low", "ci_high"]
    )
    tolerance = float(raw["analysis"]["closure_tolerance"])
    if max(trial_error, session_error, bootstrap_error) > tolerance:
        raise RuntimeError("Independent Issue-36 validation exceeded frozen tolerance")

    run_id = f"{date.today():%Y%m%d}_36_planning-conflict_{state['short_commit']}"
    output = output_root / run_id
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite validation output: {output}")
    output.mkdir(parents=True)
    payload = {
        "schema_version": 1,
        "issue": 36,
        "status": "validated",
        "validated_at_utc": datetime.now(timezone.utc).isoformat(),
        "validator_git": state,
        "analysis_root": str(analysis_root),
        "analysis_checksums_sha256": sha256(analysis_root / "checksums.sha256"),
        "coverage": {
            "selected_k_trials": len(selected),
            "conflict_trials": len(expected_trials),
            "sessions": len(expected_sessions),
            "matched_clusters": int(
                expected_sessions[["global_session_index", "environment_seed"]]
                .drop_duplicates()
                .shape[0]
            ),
            "invalid_trials": 0,
            "excluded_sessions": 0,
        },
        "errors": {
            "maximum_trial_reconstruction_error": trial_error,
            "maximum_session_reduction_error": session_error,
            "maximum_bootstrap_reproduction_error": bootstrap_error,
        },
        "scientific_gates": {
            "model_refitting_performed": False,
            "fold_used_as_independent_unit": False,
            "causal_intervention_claim_supported": False,
            "primary_condition": "cot",
            "no_cot_role": "secondary",
        },
    }
    (output / "independent_validation.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n"
    )
    checksums = f"{sha256(output / 'independent_validation.json')}  independent_validation.json\n"
    (output / "checksums.sha256").write_text(checksums)
    (output / "_SUCCESS").write_text("validated\n")
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--analysis-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    repo_root = Path(__file__).resolve().parents[2]
    print(validate(args.config, args.analysis_root, args.output_root, repo_root))


if __name__ == "__main__":
    main()

