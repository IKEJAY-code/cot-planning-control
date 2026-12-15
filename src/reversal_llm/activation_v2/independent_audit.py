"""Independent production-output audit for the model-v2 activation analysis.

This module intentionally does not import :mod:`activation_v2.summary`.  It
recomputes the registered estimands directly from OOF trial predictions so a
shared implementation error cannot make the producer and auditor agree.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


SESSION_KEYS = [
    "model_key",
    "condition",
    "checkpoint",
    "target",
    "negative_control",
    "global_session_index",
    "environment_seed",
]
CELL_KEYS = ["model_key", "condition", "checkpoint", "target", "negative_control"]
CHOICE_SESSION_KEYS = [
    "model_key",
    "condition",
    "checkpoint",
    "outer_fold",
    "global_session_index",
    "environment_seed",
]


@dataclass(frozen=True)
class AuditResult:
    destination: Path
    validation: dict[str, object]


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _bootstrap(values: np.ndarray, *, replicates: int, seed: int) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or len(values) != 50 or not np.isfinite(values).all():
        raise ValueError("Matched bootstrap requires 50 finite session-cluster values")
    generator = np.random.default_rng(seed)
    indices = generator.integers(0, len(values), size=(replicates, len(values)))
    distribution = values[indices].mean(axis=1)
    low, high = np.percentile(distribution, [2.5, 97.5])
    return float(values.mean()), float(low), float(high)


def recompute_session_partial_r2(predictions: pd.DataFrame) -> pd.DataFrame:
    """Recompute the session estimand without using the production summarizer."""

    required = {
        *SESSION_KEYS,
        "outer_fold",
        "round",
        "y_true",
        "nuisance_prediction",
        "history_prediction",
        "activation_prediction",
    }
    missing = required.difference(predictions.columns)
    if missing:
        raise ValueError(f"Missing OOF columns: {sorted(missing)}")
    if predictions.duplicated([*SESSION_KEYS, "round"]).any():
        raise ValueError("Duplicate target-session-round key")
    numeric = predictions[
        ["y_true", "nuisance_prediction", "history_prediction", "activation_prediction"]
    ].to_numpy(dtype=np.float64)
    if not np.isfinite(numeric).all():
        raise ValueError("Nonfinite OOF prediction")
    work = predictions.copy()
    work["sq_nuisance"] = (work["y_true"] - work["nuisance_prediction"]) ** 2
    work["sq_history"] = (work["y_true"] - work["history_prediction"]) ** 2
    work["sq_activation"] = (work["y_true"] - work["activation_prediction"]) ** 2
    sessions = (
        work.groupby(SESSION_KEYS, sort=True, observed=True)
        .agg(
            outer_fold=("outer_fold", "first"),
            n_trials=("round", "size"),
            n_unique_rounds=("round", "nunique"),
            sse_nuisance=("sq_nuisance", "sum"),
            sse_history=("sq_history", "sum"),
            sse_activation=("sq_activation", "sum"),
        )
        .reset_index()
    )
    if not sessions["n_trials"].eq(sessions["n_unique_rounds"]).all():
        raise ValueError("Duplicate rounds within a session")
    if (sessions[["sse_nuisance", "sse_history"]] <= 1e-12).any().any():
        raise ValueError("Undefined partial R2 denominator")
    sessions["partial_r2_vs_nuisance"] = (
        1.0 - sessions["sse_activation"] / sessions["sse_nuisance"]
    )
    sessions["partial_r2_vs_history"] = (
        1.0 - sessions["sse_activation"] / sessions["sse_history"]
    )
    return sessions


def recompute_cell_bootstrap(
    sessions: pd.DataFrame, *, replicates: int = 10_000, seed: int = 20_260_901
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for key, group in sessions.groupby(CELL_KEYS, sort=True, observed=True):
        ordered = group.sort_values("global_session_index")
        if ordered["global_session_index"].tolist() != list(range(50)):
            raise ValueError(f"Incomplete matched sessions for cell {key}")
        estimate, low, high = _bootstrap(
            ordered["partial_r2_vs_history"].to_numpy(),
            replicates=replicates,
            seed=seed,
        )
        row = dict(zip(CELL_KEYS, key, strict=True))
        row.update(
            metric="partial_r2_vs_history",
            estimate=estimate,
            ci_low=low,
            ci_high=high,
            n_clusters=50,
            bootstrap_replicates=replicates,
            bootstrap_seed=seed,
        )
        rows.append(row)
    return pd.DataFrame(rows)


def _matched_contrast(
    sessions: pd.DataFrame,
    *,
    left_condition: str,
    left_checkpoint: str,
    right_condition: str,
    right_checkpoint: str,
    name: str,
    replicates: int,
    seed: int,
) -> pd.DataFrame:
    data = sessions.loc[sessions["negative_control"].eq("none")].copy()
    index = ["model_key", "target", "global_session_index", "environment_seed"]
    left = data.loc[
        data["condition"].eq(left_condition) & data["checkpoint"].eq(left_checkpoint),
        [*index, "partial_r2_vs_history"],
    ].rename(columns={"partial_r2_vs_history": "left"})
    right = data.loc[
        data["condition"].eq(right_condition) & data["checkpoint"].eq(right_checkpoint),
        [*index, "partial_r2_vs_history"],
    ].rename(columns={"partial_r2_vs_history": "right"})
    matched = left.merge(right, on=index, how="outer", validate="one_to_one", indicator=True)
    if matched.empty or not matched["_merge"].eq("both").all():
        raise ValueError(f"Incomplete matched contrast: {name}")
    matched["difference"] = matched["left"] - matched["right"]
    rows: list[dict[str, object]] = []
    for (model_key, target), group in matched.groupby(
        ["model_key", "target"], sort=True, observed=True
    ):
        ordered = group.sort_values("global_session_index")
        estimate, low, high = _bootstrap(
            ordered["difference"].to_numpy(), replicates=replicates, seed=seed
        )
        rows.append(
            {
                "contrast": name,
                "model_key": model_key,
                "target": target,
                "metric": "partial_r2_vs_history",
                "estimate": estimate,
                "ci_low": low,
                "ci_high": high,
                "n_clusters": 50,
                "bootstrap_replicates": replicates,
                "bootstrap_seed": seed,
            }
        )
    equal_model = (
        matched.groupby(["target", "global_session_index"], sort=True, observed=True)[
            "difference"
        ]
        .mean()
        .reset_index()
    )
    for target, group in equal_model.groupby("target", sort=True, observed=True):
        estimate, low, high = _bootstrap(
            group.sort_values("global_session_index")["difference"].to_numpy(),
            replicates=replicates,
            seed=seed,
        )
        rows.append(
            {
                "contrast": name,
                "model_key": "equal_model_mean",
                "target": target,
                "metric": "partial_r2_vs_history",
                "estimate": estimate,
                "ci_low": low,
                "ci_high": high,
                "n_clusters": 50,
                "bootstrap_replicates": replicates,
                "bootstrap_seed": seed,
            }
        )
    return pd.DataFrame(rows)


def recompute_matched_contrasts(
    sessions: pd.DataFrame, *, replicates: int = 10_000, seed: int = 20_260_901
) -> pd.DataFrame:
    return pd.concat(
        [
            _matched_contrast(
                sessions,
                left_condition="cot",
                left_checkpoint="assistant",
                right_condition="nocot",
                right_checkpoint="assistant",
                name="cot_minus_nocot_assistant",
                replicates=replicates,
                seed=seed,
            ),
            _matched_contrast(
                sessions,
                left_condition="cot",
                left_checkpoint="think_end",
                right_condition="cot",
                right_checkpoint="assistant",
                name="cot_think_end_minus_assistant",
                replicates=replicates,
                seed=seed,
            ),
        ],
        ignore_index=True,
    )


def recompute_choice_sessions(predictions: pd.DataFrame) -> pd.DataFrame:
    required = {
        *CHOICE_SESSION_KEYS,
        "round",
        "a1",
        "baseline_choice_probability",
        "activation_choice_probability",
    }
    missing = required.difference(predictions.columns)
    if missing:
        raise ValueError(f"Missing choice-control columns: {sorted(missing)}")
    if predictions.duplicated([*CHOICE_SESSION_KEYS, "round"]).any():
        raise ValueError("Duplicate choice-control session-round key")
    work = predictions.copy()
    y = work["a1"].to_numpy(dtype=np.float64)
    baseline = np.clip(work["baseline_choice_probability"].to_numpy(), 1e-12, 1 - 1e-12)
    activation = np.clip(
        work["activation_choice_probability"].to_numpy(), 1e-12, 1 - 1e-12
    )
    work["baseline_ll"] = y * np.log(baseline) + (1 - y) * np.log1p(-baseline)
    work["activation_ll"] = y * np.log(activation) + (1 - y) * np.log1p(-activation)
    work["correct"] = ((activation >= 0.5) == y).astype(float)
    sessions = (
        work.groupby(CHOICE_SESSION_KEYS, sort=True, observed=True)
        .agg(
            n_trials=("round", "size"),
            n_unique_rounds=("round", "nunique"),
            baseline_ll=("baseline_ll", "sum"),
            activation_ll=("activation_ll", "sum"),
            accuracy=("correct", "mean"),
        )
        .reset_index()
    )
    if not sessions["n_trials"].eq(sessions["n_unique_rounds"]).all():
        raise ValueError("Duplicate choice-control rounds")
    sessions["delta_cvll_per_trial"] = (
        sessions["activation_ll"] - sessions["baseline_ll"]
    ) / sessions["n_trials"]
    return sessions


def recompute_choice_bootstrap(
    sessions: pd.DataFrame, *, replicates: int = 10_000, seed: int = 20_260_901
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for (model_key, condition), group in sessions.groupby(
        ["model_key", "condition"], sort=True, observed=True
    ):
        ordered = group.sort_values("global_session_index")
        if ordered["global_session_index"].tolist() != list(range(50)):
            raise ValueError("Incomplete choice-control session coverage")
        for metric in ("delta_cvll_per_trial", "accuracy"):
            estimate, low, high = _bootstrap(
                ordered[metric].to_numpy(), replicates=replicates, seed=seed
            )
            rows.append(
                {
                    "model_key": model_key,
                    "condition": condition,
                    "checkpoint": "im_end",
                    "metric": metric,
                    "estimate": estimate,
                    "ci_low": low,
                    "ci_high": high,
                    "n_clusters": 50,
                    "bootstrap_replicates": replicates,
                    "bootstrap_seed": seed,
                }
            )
    return pd.DataFrame(rows)


def _compare_numeric_frames(
    actual: pd.DataFrame,
    expected: pd.DataFrame,
    *,
    keys: list[str],
    numeric: list[str],
    tolerance: float = 1e-10,
) -> float:
    left = actual.sort_values(keys).reset_index(drop=True)
    right = expected.sort_values(keys).reset_index(drop=True)
    if len(left) != len(right):
        raise ValueError(f"Audit row-count mismatch: {len(left)} != {len(right)}")
    if not left[keys].equals(right[keys]):
        raise ValueError(f"Audit key mismatch for {keys}")
    difference = np.abs(left[numeric].to_numpy(dtype=float) - right[numeric].to_numpy(dtype=float))
    maximum = float(difference.max(initial=0.0))
    if maximum > tolerance:
        raise ValueError(f"Independent numerical mismatch {maximum} > {tolerance}")
    return maximum


def _expected_jobs(run_config: dict[str, object]) -> set[tuple[str, ...]]:
    models = tuple(run_config["models"])
    conditions = tuple(run_config["conditions"])
    checkpoints = {"cot": ("assistant", "think_end", "im_end"), "nocot": ("assistant", "im_end")}
    controls = tuple(run_config["negative_controls"])
    expected: set[tuple[str, ...]] = set()
    for model in models:
        for condition in conditions:
            for checkpoint in checkpoints[condition]:
                for outer in range(5):
                    for control in controls:
                        expected.add((model, condition, checkpoint, str(outer), control))
            for outer in range(5):
                expected.add((model, condition, "im_end", str(outer), "choice_positive_control"))
    return expected


def _audit_manifests(run_root: Path, run_config: dict[str, object]) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    observed: set[tuple[str, ...]] = set()
    commits: set[str] = set()
    for path in sorted(run_root.glob("*/*/*/outer_*/*/manifest.json")):
        relative = path.relative_to(run_root)
        model, condition, checkpoint, outer_name, role, _ = relative.parts
        outer_fold = int(outer_name.removeprefix("outer_"))
        key = (model, condition, checkpoint, str(outer_fold), role)
        if key in observed:
            raise ValueError(f"Duplicate job output: {key}")
        observed.add(key)
        manifest = json.loads(path.read_text())
        commits.add(str(manifest["git"]["commit"]))
        errors: list[str] = []
        expected_fields = {
            "issue": 17,
            "analysis_version": "model-v2-activation-v1",
            "run_id": run_root.name,
            "model_key": model,
            "condition": condition,
            "checkpoint": checkpoint,
            "outer_fold": outer_fold,
            "n_train_sessions": 40,
            "n_test_sessions": 10,
            "invalid_count": 0,
            "retry_count": 0,
            "timeout_count": 0,
            "exclusion_count": 0,
            "cuda_device_order": "PCI_BUS_ID",
            "process_visible_device": 0,
        }
        for field, expected in expected_fields.items():
            if manifest.get(field) != expected:
                errors.append(f"{field}={manifest.get(field)!r}")
        if manifest.get("git", {}).get("dirty") is not False:
            errors.append("dirty_git")
        physical = manifest.get("physical_gpu_id")
        if physical not in run_config["physical_gpu_ids"]:
            errors.append(f"physical_gpu_id={physical}")
        if str(manifest.get("cuda_visible_devices")) != str(physical):
            errors.append("cuda_mapping")
        if role == "choice_positive_control":
            if manifest.get("analysis_role") != "post_answer_choice_positive_control":
                errors.append("choice_role")
        elif manifest.get("negative_control") != role:
            errors.append("negative_control")
        success = path.parent / "_SUCCESS"
        if not success.is_file():
            errors.append("missing_success")
        for name, expected_hash in manifest.get("output_sha256", {}).items():
            output = path.parent / name
            if not output.is_file() or file_sha256(output) != expected_hash:
                errors.append(f"checksum:{name}")
        rows.append(
            {
                "model_key": model,
                "condition": condition,
                "checkpoint": checkpoint,
                "outer_fold": outer_fold,
                "role": role,
                "git_commit": manifest.get("git", {}).get("commit"),
                "physical_gpu_id": physical,
                "runtime_seconds": manifest.get("runtime_seconds"),
                "valid": not errors,
                "errors": ";".join(errors),
            }
        )
    expected = _expected_jobs(run_config)
    if observed != expected:
        missing = sorted(expected - observed)[:5]
        extra = sorted(observed - expected)[:5]
        raise ValueError(f"Job set mismatch; missing={missing}, extra={extra}")
    if len(commits) != 1:
        raise ValueError(f"Run mixes producer commits: {sorted(commits)}")
    audit = pd.DataFrame(rows)
    if not audit["valid"].all():
        raise ValueError(f"Manifest audit failed: {audit.loc[~audit.valid].head().to_dict('records')}")
    return audit


def _read_and_audit_predictions(
    run_root: Path, run_config: dict[str, object]
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    targets = tuple(run_config["targets"])
    session_tables: list[pd.DataFrame] = []
    choice_predictions: list[pd.DataFrame] = []
    selections: list[pd.DataFrame] = []
    for path in sorted(run_root.glob("*/*/*/outer_*/*/oof_trial_predictions.csv")):
        role = path.parent.name
        outer_fold = int(path.parents[1].name.removeprefix("outer_"))
        frame = pd.read_csv(path)
        selection_path = path.parent / "selection_and_outer_scores.csv"
        selection = pd.read_csv(selection_path)
        if role == "choice_positive_control":
            if len(frame) != 2_500 or len(selection) != 1:
                raise ValueError(f"Invalid choice-control shape: {path}")
            if frame["global_session_index"].nunique() != 10:
                raise ValueError(f"Invalid choice-control sessions: {path}")
            if not frame["outer_fold"].eq(outer_fold).all():
                raise ValueError(f"Choice-control fold mismatch: {path}")
            choice_predictions.append(frame)
            continue
        if len(frame) != 20_000 or len(selection) != len(targets):
            raise ValueError(f"Invalid probe output shape: {path}")
        if set(frame["target"]) != set(targets):
            raise ValueError(f"Probe targets mismatch: {path}")
        if frame["global_session_index"].nunique() != 10:
            raise ValueError(f"Invalid probe sessions: {path}")
        if not frame["outer_fold"].eq(outer_fold).all():
            raise ValueError(f"Probe fold mismatch: {path}")
        if not (
            frame["global_session_index"].to_numpy(dtype=int) % 5
            == frame["outer_fold"].to_numpy(dtype=int)
        ).all():
            raise ValueError(f"Frozen outer assignment mismatch: {path}")
        predicted_selection = frame[["target", "selected_layer", "selected_alpha"]].drop_duplicates()
        registered_selection = selection[["target", "selected_layer", "selected_alpha"]]
        if not predicted_selection.sort_values("target").reset_index(drop=True).equals(
            registered_selection.sort_values("target").reset_index(drop=True)
        ):
            raise ValueError(f"Selected model mismatch: {path}")
        session_tables.append(recompute_session_partial_r2(frame))
        selections.append(selection)
    sessions = pd.concat(session_tables, ignore_index=True)
    choices = pd.concat(choice_predictions, ignore_index=True)
    selected = pd.concat(selections, ignore_index=True)
    return sessions, choices, selected


def _coverage_audit(sessions: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for key, group in sessions.groupby(CELL_KEYS, sort=True, observed=True):
        observed = sorted(group["global_session_index"].astype(int).tolist())
        valid = (
            observed == list(range(50))
            and group["n_trials"].eq(250).all()
            and (group["outer_fold"].astype(int) == group["global_session_index"].astype(int) % 5).all()
        )
        row = dict(zip(CELL_KEYS, key, strict=True))
        row.update(n_sessions=len(group), n_trials=int(group["n_trials"].sum()), valid=bool(valid))
        rows.append(row)
    audit = pd.DataFrame(rows)
    if len(audit) != 480 or not audit["valid"].all():
        raise ValueError("Independent OOF coverage audit failed")
    return audit


def _depth_summary(selections: pd.DataFrame) -> pd.DataFrame:
    selected = selections.loc[selections["negative_control"].eq("none")].copy()
    keys = ["model_key", "condition", "checkpoint", "target"]
    return (
        selected.groupby(keys, sort=True, observed=True)
        .agg(
            n_outer_folds=("outer_fold", "nunique"),
            mean_normalized_depth=("selected_normalized_depth", "mean"),
            median_normalized_depth=("selected_normalized_depth", "median"),
            min_normalized_depth=("selected_normalized_depth", "min"),
            max_normalized_depth=("selected_normalized_depth", "max"),
            n_unique_layers=("selected_layer", "nunique"),
        )
        .reset_index()
    )


def _control_diagnostics(cells: pd.DataFrame) -> pd.DataFrame:
    data = cells.assign(
        target_family=np.where(cells["target"].str.startswith("advice_"), "primary_advice", "secondary_effective")
    )
    return (
        data.groupby(["negative_control", "target_family"], sort=True, observed=True)
        .agg(
            n_cells=("estimate", "size"),
            median_estimate=("estimate", "median"),
            min_estimate=("estimate", "min"),
            max_estimate=("estimate", "max"),
            n_ci_excludes_zero_positive=("ci_low", lambda values: int((values > 0).sum())),
            n_ci_excludes_zero_negative=("ci_high", lambda values: int((values < 0).sum())),
        )
        .reset_index()
    )


def _load_yaml(path: Path) -> dict[str, object]:
    with path.open() as handle:
        value = yaml.safe_load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Expected mapping in {path}")
    return value


def run_independent_audit(run_root: Path) -> AuditResult:
    run_root = run_root.resolve()
    summary_root = run_root / "summary_v1"
    if not (summary_root / "_SUCCESS").is_file():
        raise ValueError("Production summary_v1 is incomplete")
    destination = run_root / "independent_audit_v1"
    if destination.exists():
        raise FileExistsError(f"Independent audit output already exists: {destination}")
    temporary = destination.with_name(f".{destination.name}.{os.getpid()}.tmp")
    temporary.mkdir(parents=True)
    run_config = _load_yaml(run_root / "run_config.snapshot.yaml")
    analysis_config = _load_yaml(run_root / "analysis_config.snapshot.yaml")
    replicates = int(analysis_config["inference"]["bootstrap_replicates"])
    seed = int(analysis_config["inference"]["bootstrap_seed"])

    manifests = _audit_manifests(run_root, run_config)
    sessions, choice_predictions, selections = _read_and_audit_predictions(run_root, run_config)
    coverage = _coverage_audit(sessions)
    cells = recompute_cell_bootstrap(sessions, replicates=replicates, seed=seed)
    contrasts = recompute_matched_contrasts(sessions, replicates=replicates, seed=seed)
    choice_sessions = recompute_choice_sessions(choice_predictions)
    choice_cells = recompute_choice_bootstrap(choice_sessions, replicates=replicates, seed=seed)

    production_sessions = pd.read_csv(summary_root / "session_partial_r2.csv")
    production_cells = pd.read_csv(summary_root / "cell_bootstrap.csv")
    production_contrasts = pd.read_csv(summary_root / "matched_contrasts_bootstrap.csv")
    production_choice = pd.read_csv(summary_root / "choice_control_bootstrap.csv")
    numerical_differences = {
        "session_partial_r2": _compare_numeric_frames(
            sessions,
            production_sessions,
            keys=SESSION_KEYS,
            numeric=[
                "sse_nuisance",
                "sse_history",
                "sse_activation",
                "partial_r2_vs_nuisance",
                "partial_r2_vs_history",
            ],
        ),
        "cell_bootstrap": _compare_numeric_frames(
            cells,
            production_cells,
            keys=CELL_KEYS,
            numeric=["estimate", "ci_low", "ci_high"],
        ),
        "matched_contrasts": _compare_numeric_frames(
            contrasts,
            production_contrasts,
            keys=["contrast", "model_key", "target"],
            numeric=["estimate", "ci_low", "ci_high"],
        ),
        "choice_control": _compare_numeric_frames(
            choice_cells,
            production_choice,
            keys=["model_key", "condition", "metric"],
            numeric=["estimate", "ci_low", "ci_high"],
        ),
    }
    controls = _control_diagnostics(cells)
    depths = _depth_summary(selections)
    positive_choice = choice_cells.loc[choice_cells["metric"].eq("delta_cvll_per_trial")]
    choice_gate = bool(positive_choice["ci_low"].gt(0).all())
    permutation_gate = bool(
        cells.loc[cells["negative_control"].ne("none"), "ci_low"].le(0).all()
    )

    outputs = {
        "manifest_audit.csv": manifests,
        "coverage_audit_recomputed.csv": coverage,
        "session_partial_r2_recomputed.csv": sessions,
        "cell_bootstrap_recomputed.csv": cells,
        "matched_contrasts_recomputed.csv": contrasts,
        "choice_control_session_metrics_recomputed.csv": choice_sessions,
        "choice_control_bootstrap_recomputed.csv": choice_cells,
        "control_diagnostics.csv": controls,
        "selected_depth_summary.csv": depths,
    }
    for name, frame in outputs.items():
        frame.to_csv(temporary / name, index=False)
    checksums = {name: file_sha256(temporary / name) for name in outputs}
    validation: dict[str, object] = {
        "schema_version": 1,
        "issue": 17,
        "run_id": run_root.name,
        "valid": True,
        "manifest_jobs": len(manifests),
        "probe_output_directories": int((manifests["role"] != "choice_positive_control").sum()),
        "choice_control_output_directories": int((manifests["role"] == "choice_positive_control").sum()),
        "oof_session_rows": len(sessions),
        "oof_cells": len(cells),
        "bootstrap_replicates": replicates,
        "bootstrap_seed": seed,
        "numerical_agreement_tolerance": 1e-10,
        "max_abs_numerical_difference": numerical_differences,
        "permutation_controls_no_positive_interval": permutation_gate,
        "choice_positive_control_all_delta_cvll_intervals_positive": choice_gate,
        "output_sha256": checksums,
    }
    (temporary / "validation.json").write_text(json.dumps(validation, indent=2) + "\n")
    (temporary / "_SUCCESS").write_text("complete\n")
    temporary.replace(destination)
    return AuditResult(destination=destination, validation=validation)
