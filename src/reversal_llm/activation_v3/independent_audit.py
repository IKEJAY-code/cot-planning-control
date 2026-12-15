"""Independent audit of Issue #32 planning-representation OOF outputs.

This module deliberately does not import ``activation_v3.summary``.  It
reconstructs the registered absolute-variance estimands and matched cluster
bootstrap directly from trial predictions so producer and auditor cannot agree
through a shared summary implementation.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


MODELS = ("gemma4_12b", "glm47_flash", "qwen35_35b_a3b", "qwen3_14b")
CONTROLS = ("none", "circular_shift_residual")
SINGLE_KEYS = [
    "model_key",
    "condition",
    "checkpoint",
    "target",
    "baseline_profile",
    "negative_control",
    "global_session_index",
    "environment_seed",
]
PAIRED_KEYS = SINGLE_KEYS.copy()
SINGLE_CELL_KEYS = SINGLE_KEYS[:6]
PAIRED_CELL_KEYS = PAIRED_KEYS[:6]
BOOTSTRAP_REPLICATES = 10_000
BOOTSTRAP_SEED = 20_260_901
NUMERICAL_TOLERANCE = 1e-10


@dataclass(frozen=True)
class AuditResult:
    destination: Path
    validation: dict[str, object]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_yaml(path: Path) -> dict[str, object]:
    with path.open() as handle:
        value = yaml.safe_load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a mapping in {path}")
    return value


def _trial_sufficient(frame: pd.DataFrame, *, paired: bool) -> pd.DataFrame:
    prediction_columns = (
        ("baseline", "baseline_prediction"),
        ("pre", "pre_prediction"),
        ("joint", "joint_prediction"),
    ) if paired else (
        ("baseline", "baseline_prediction"),
        ("extended", "activation_prediction"),
    )
    keys = PAIRED_KEYS if paired else SINGLE_KEYS
    required = {
        *keys,
        "outer_fold",
        "round",
        "target_training_mean",
        "y_true",
        *(column for _, column in prediction_columns),
    }
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"OOF predictions lack columns: {sorted(missing)}")
    if frame.duplicated([*keys, "round"]).any():
        raise ValueError("OOF predictions duplicate a session-round key")
    numeric_columns = [
        "target_training_mean",
        "y_true",
        *(column for _, column in prediction_columns),
    ]
    if not np.isfinite(frame[numeric_columns].to_numpy(np.float64)).all():
        raise ValueError("OOF predictions contain nonfinite values")
    work = frame.copy()
    for name, column in prediction_columns:
        work[f"se_{name}"] = (work["y_true"] - work[column]) ** 2
    work["ss_target"] = (
        work["y_true"] - work["target_training_mean"]
    ) ** 2
    aggregations: dict[str, tuple[str, str]] = {
        "outer_fold": ("outer_fold", "first"),
        "n_trials": ("round", "size"),
        "n_unique_rounds": ("round", "nunique"),
        "n_training_means": ("target_training_mean", "nunique"),
        "sst_target": ("ss_target", "sum"),
    }
    for name, _ in prediction_columns:
        aggregations[f"sse_{name}"] = (f"se_{name}", "sum")
    sessions = (
        work.groupby(keys, sort=True, observed=True)
        .agg(**aggregations)
        .reset_index()
    )
    if not sessions["n_trials"].eq(sessions["n_unique_rounds"]).all():
        raise ValueError("An OOF session contains duplicate rounds")
    if not sessions["n_training_means"].eq(1).all():
        raise ValueError("Training-target mean changes within an outer-test file")
    if paired:
        sessions["pre_increment_numerator"] = (
            sessions["sse_baseline"] - sessions["sse_pre"]
        )
        sessions["joint_increment_numerator"] = (
            sessions["sse_baseline"] - sessions["sse_joint"]
        )
        sessions["direct_reasoning_numerator"] = (
            sessions["sse_pre"] - sessions["sse_joint"]
        )
    else:
        sessions["increment_numerator"] = (
            sessions["sse_baseline"] - sessions["sse_extended"]
        )
    return sessions.drop(columns=["n_unique_rounds", "n_training_means"])


def _read_outputs(run_root: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    single_sessions: list[pd.DataFrame] = []
    paired_sessions: list[pd.DataFrame] = []
    manifest_rows: list[dict[str, object]] = []
    prediction_paths = sorted(run_root.rglob("oof_trial_predictions.csv"))
    if len(prediction_paths) != 680:
        raise ValueError(f"Expected 680 OOF files, found {len(prediction_paths)}")
    for path in prediction_paths:
        manifest_path = path.parent / "manifest.json"
        success_path = path.parent / "_SUCCESS"
        if not manifest_path.is_file() or not success_path.is_file():
            raise ValueError(f"Incomplete output directory: {path.parent}")
        manifest = json.loads(manifest_path.read_text())
        expected_hash = manifest.get("output_sha256", {}).get(path.name)
        observed_hash = _sha256(path)
        if expected_hash != observed_hash:
            raise ValueError(f"Prediction checksum mismatch: {path}")
        if any(int(manifest.get(name, -1)) != 0 for name in (
            "invalid_count", "retry_count", "timeout_count", "exclusion_count"
        )):
            raise ValueError(f"Non-zero failure count in {manifest_path}")
        frame = pd.read_csv(path)
        is_paired = {"pre_prediction", "joint_prediction"}.issubset(frame.columns)
        if len(frame) != 2_500 or frame["global_session_index"].nunique() != 10:
            raise ValueError(f"Unexpected OOF shape: {path}")
        if not frame["outer_fold"].eq(int(manifest["outer_fold"])).all():
            raise ValueError(f"Outer-fold metadata mismatch: {path}")
        if not (
            frame["global_session_index"].to_numpy(int) % 5
            == frame["outer_fold"].to_numpy(int)
        ).all():
            raise ValueError(f"Frozen outer assignment mismatch: {path}")
        grouped = _trial_sufficient(frame, paired=is_paired)
        if is_paired:
            paired_sessions.append(grouped)
        else:
            single_sessions.append(grouped)
        manifest_rows.append(
            {
                "relative_output": str(path.parent.relative_to(run_root)),
                "analysis_role": manifest["analysis_role"],
                "model_key": manifest["model_key"],
                "condition": manifest["condition"],
                "checkpoint": manifest["checkpoint"],
                "target": manifest["target"],
                "baseline_profile": manifest["baseline_profile"],
                "outer_fold": manifest["outer_fold"],
                "negative_control": manifest["negative_control"],
                "producer_commit": manifest["git"]["commit"],
                "prediction_sha256": observed_hash,
                "valid": True,
            }
        )
    singles = pd.concat(single_sessions, ignore_index=True)
    paired = pd.concat(paired_sessions, ignore_index=True)
    manifests = pd.DataFrame(manifest_rows)
    if len(singles) != 6_000 or len(paired) != 800:
        raise ValueError(
            f"Unexpected session coverage: {len(singles)} single, {len(paired)} paired"
        )
    if set(manifests["producer_commit"]) != {
        "6083832ea8c20484c2c85f3d9ded140ad4a2fb71"
    }:
        raise ValueError("Run mixes or changes the registered producer commit")
    return singles, paired, manifests


def _validate_coverage(sessions: pd.DataFrame, *, paired: bool) -> pd.DataFrame:
    cell_keys = PAIRED_CELL_KEYS if paired else SINGLE_CELL_KEYS
    rows: list[dict[str, object]] = []
    for key, cell in sessions.groupby(cell_keys, sort=True, observed=True):
        ordered = cell.sort_values("global_session_index")
        session_ids = ordered["global_session_index"].to_numpy(int)
        valid = (
            np.array_equal(session_ids, np.arange(50))
            and ordered["n_trials"].eq(250).all()
            and np.array_equal(
                ordered["outer_fold"].to_numpy(int), session_ids % 5
            )
            and ordered["sst_target"].gt(0).all()
        )
        rows.append(
            {
                **dict(zip(cell_keys, key, strict=True)),
                "n_sessions": len(ordered),
                "n_trials": int(ordered["n_trials"].sum()),
                "valid": bool(valid),
            }
        )
    result = pd.DataFrame(rows)
    if not result["valid"].all():
        raise ValueError("OOF coverage audit failed")
    return result


def _point_ratio(cell: pd.DataFrame, numerator: str) -> float:
    denominator = float(cell["sst_target"].sum())
    if denominator <= 0:
        raise ValueError("Non-positive target SST")
    return float(cell[numerator].sum() / denominator)


def _ratio_bootstrap(
    cell: pd.DataFrame,
    numerator: str,
    *,
    draws: np.ndarray,
) -> np.ndarray:
    ordered = cell.sort_values("global_session_index")
    if not np.array_equal(
        ordered["global_session_index"].to_numpy(int), np.arange(50)
    ):
        raise ValueError("Bootstrap cell lacks the 50 matched clusters")
    num = ordered[numerator].to_numpy(np.float64)
    den = ordered["sst_target"].to_numpy(np.float64)
    return num[draws].sum(axis=1) / den[draws].sum(axis=1)


def _draws(seed: int = BOOTSTRAP_SEED) -> np.ndarray:
    return np.random.default_rng(seed).integers(
        0, 50, size=(BOOTSTRAP_REPLICATES, 50)
    )


def _cell_bootstrap(sessions: pd.DataFrame, *, paired: bool) -> pd.DataFrame:
    cell_keys = PAIRED_CELL_KEYS if paired else SINGLE_CELL_KEYS
    metrics = (
        (
            "pre_absolute_incremental_r2",
            "pre_increment_numerator",
        ),
        (
            "joint_absolute_incremental_r2",
            "joint_increment_numerator",
        ),
        (
            "direct_reasoning_absolute_incremental_r2",
            "direct_reasoning_numerator",
        ),
    ) if paired else (("absolute_incremental_r2", "increment_numerator"),)
    draws = _draws()
    rows: list[dict[str, object]] = []
    for key, cell in sessions.groupby(cell_keys, sort=True, observed=True):
        common = dict(zip(cell_keys, key, strict=True))
        for metric, numerator in metrics:
            boot = _ratio_bootstrap(cell, numerator, draws=draws)
            low, high = np.percentile(boot, (2.5, 97.5))
            rows.append(
                {
                    **common,
                    "metric": metric,
                    "estimate": _point_ratio(cell, numerator),
                    "ci_low": float(low),
                    "ci_high": float(high),
                    "n_clusters": 50,
                    "n_trials": 12_500,
                    "bootstrap_replicates": BOOTSTRAP_REPLICATES,
                    "bootstrap_seed": BOOTSTRAP_SEED,
                }
            )
    return pd.DataFrame(rows)


def _matched_control_contrasts(
    sessions: pd.DataFrame,
    *,
    paired: bool,
) -> pd.DataFrame:
    strata = ["condition", "checkpoint", "target", "baseline_profile"]
    metrics = (
        ("pre_absolute_incremental_r2", "pre_increment_numerator"),
        ("joint_absolute_incremental_r2", "joint_increment_numerator"),
        (
            "direct_reasoning_absolute_incremental_r2",
            "direct_reasoning_numerator",
        ),
    ) if paired else (("absolute_incremental_r2", "increment_numerator"),)
    rows: list[dict[str, object]] = []
    for stratum_key, stratum in sessions.groupby(strata, sort=True, observed=True):
        common = dict(zip(strata, stratum_key, strict=True))
        for metric_index, (metric, numerator) in enumerate(metrics):
            draws = _draws(BOOTSTRAP_SEED + metric_index * 1_000)
            model_boots: list[np.ndarray] = []
            control_boots: list[np.ndarray] = []
            differences: list[float] = []
            real_points: list[float] = []
            control_points: list[float] = []
            for model in MODELS:
                real = stratum.loc[
                    stratum["model_key"].eq(model)
                    & stratum["negative_control"].eq("none")
                ]
                control = stratum.loc[
                    stratum["model_key"].eq(model)
                    & stratum["negative_control"].eq("circular_shift_residual")
                ]
                real_boot = _ratio_bootstrap(real, numerator, draws=draws)
                control_boot = _ratio_bootstrap(control, numerator, draws=draws)
                difference_boot = real_boot - control_boot
                real_point = _point_ratio(real, numerator)
                control_point = _point_ratio(control, numerator)
                low, high = np.percentile(difference_boot, (2.5, 97.5))
                control_low, control_high = np.percentile(
                    control_boot, (2.5, 97.5)
                )
                rows.append(
                    {
                        **common,
                        "model_key": model,
                        "contrast": "real_minus_circular_shift",
                        "metric": metric,
                        "estimate": real_point - control_point,
                        "ci_low": float(low),
                        "ci_high": float(high),
                        "real_estimate": real_point,
                        "circular_control_estimate": control_point,
                        "circular_control_ci_low": float(control_low),
                        "circular_control_ci_high": float(control_high),
                        "n_clusters": 50,
                        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
                        "bootstrap_seed": BOOTSTRAP_SEED,
                    }
                )
                model_boots.append(difference_boot)
                control_boots.append(control_boot)
                differences.append(real_point - control_point)
                real_points.append(real_point)
                control_points.append(control_point)
            equal_boot = np.mean(np.vstack(model_boots), axis=0)
            equal_control = np.mean(np.vstack(control_boots), axis=0)
            low, high = np.percentile(equal_boot, (2.5, 97.5))
            control_low, control_high = np.percentile(
                equal_control, (2.5, 97.5)
            )
            rows.append(
                {
                    **common,
                    "model_key": "equal_model_mean",
                    "contrast": "real_minus_circular_shift",
                    "metric": metric,
                    "estimate": float(np.mean(differences)),
                    "ci_low": float(low),
                    "ci_high": float(high),
                    "real_estimate": float(np.mean(real_points)),
                    "circular_control_estimate": float(np.mean(control_points)),
                    "circular_control_ci_low": float(control_low),
                    "circular_control_ci_high": float(control_high),
                    "n_clusters": 50,
                    "bootstrap_replicates": BOOTSTRAP_REPLICATES,
                    "bootstrap_seed": BOOTSTRAP_SEED,
                }
            )
    return pd.DataFrame(rows)


def _cot_nocot_contrasts(sessions: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    draws = _draws()
    for profile in ("history_rich", "technical_temporal"):
        for control in CONTROLS:
            retained = sessions.loc[
                sessions["target"].eq("advice_mbr")
                & sessions["baseline_profile"].eq(profile)
                & sessions["negative_control"].eq(control)
                & sessions["checkpoint"].eq("assistant")
            ]
            model_boots: list[np.ndarray] = []
            points: list[float] = []
            for model in MODELS:
                cot = retained.loc[
                    retained["model_key"].eq(model)
                    & retained["condition"].eq("cot")
                ]
                nocot = retained.loc[
                    retained["model_key"].eq(model)
                    & retained["condition"].eq("nocot")
                ]
                boot = (
                    _ratio_bootstrap(cot, "increment_numerator", draws=draws)
                    - _ratio_bootstrap(nocot, "increment_numerator", draws=draws)
                )
                point = _point_ratio(cot, "increment_numerator") - _point_ratio(
                    nocot, "increment_numerator"
                )
                low, high = np.percentile(boot, (2.5, 97.5))
                rows.append(
                    {
                        "contrast": "cot_assistant_minus_nocot_assistant",
                        "model_key": model,
                        "target": "advice_mbr",
                        "baseline_profile": profile,
                        "negative_control": control,
                        "metric": "absolute_incremental_r2_difference",
                        "estimate": point,
                        "ci_low": float(low),
                        "ci_high": float(high),
                        "n_clusters": 50,
                        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
                        "bootstrap_seed": BOOTSTRAP_SEED,
                    }
                )
                model_boots.append(boot)
                points.append(point)
            equal_boot = np.mean(np.vstack(model_boots), axis=0)
            low, high = np.percentile(equal_boot, (2.5, 97.5))
            rows.append(
                {
                    "contrast": "cot_assistant_minus_nocot_assistant",
                    "model_key": "equal_model_mean",
                    "target": "advice_mbr",
                    "baseline_profile": profile,
                    "negative_control": control,
                    "metric": "absolute_incremental_r2_difference",
                    "estimate": float(np.mean(points)),
                    "ci_low": float(low),
                    "ci_high": float(high),
                    "n_clusters": 50,
                    "bootstrap_replicates": BOOTSTRAP_REPLICATES,
                    "bootstrap_seed": BOOTSTRAP_SEED,
                }
            )
    return pd.DataFrame(rows)


def _equal_model_paired(sessions: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    draws = _draws()
    for profile in ("history_rich", "technical_temporal"):
        for control in CONTROLS:
            retained = sessions.loc[
                sessions["baseline_profile"].eq(profile)
                & sessions["negative_control"].eq(control)
            ]
            boots: list[np.ndarray] = []
            points: list[float] = []
            for model in MODELS:
                cell = retained.loc[retained["model_key"].eq(model)]
                boots.append(
                    _ratio_bootstrap(cell, "direct_reasoning_numerator", draws=draws)
                )
                points.append(_point_ratio(cell, "direct_reasoning_numerator"))
            equal_boot = np.mean(np.vstack(boots), axis=0)
            low, high = np.percentile(equal_boot, (2.5, 97.5))
            rows.append(
                {
                    "model_key": "equal_model_mean",
                    "condition": "cot",
                    "checkpoint": "assistant_plus_think_end",
                    "target": "advice_mbr",
                    "baseline_profile": profile,
                    "negative_control": control,
                    "metric": "direct_reasoning_absolute_incremental_r2",
                    "estimate": float(np.mean(points)),
                    "ci_low": float(low),
                    "ci_high": float(high),
                    "n_clusters": 50,
                    "bootstrap_replicates": BOOTSTRAP_REPLICATES,
                    "bootstrap_seed": BOOTSTRAP_SEED,
                }
            )
    return pd.DataFrame(rows)


def _compare(
    actual: pd.DataFrame,
    expected: pd.DataFrame,
    *,
    keys: list[str],
    numeric: list[str],
) -> float:
    left = actual.sort_values(keys).reset_index(drop=True)
    right = expected.sort_values(keys).reset_index(drop=True)
    if len(left) != len(right) or not left[keys].equals(right[keys]):
        raise ValueError(f"Independent audit key mismatch for {keys}")
    difference = np.abs(
        left[numeric].to_numpy(np.float64)
        - right[numeric].to_numpy(np.float64)
    )
    maximum = float(difference.max(initial=0.0))
    if maximum > NUMERICAL_TOLERANCE:
        raise ValueError(
            f"Independent audit difference {maximum} exceeds "
            f"{NUMERICAL_TOLERANCE} for {keys}"
        )
    return maximum


def run_independent_audit(
    run_root: Path, output_dir: Path | None = None
) -> AuditResult:
    """Recompute all Issue #32 paper-facing summaries from OOF predictions."""

    run_root = run_root.resolve()
    summary_root = run_root / "summary_v5_r1"
    if not (summary_root / "validation.json").is_file():
        raise ValueError("Corrected production summary_v5_r1 is missing")
    destination = (
        output_dir.resolve()
        if output_dir is not None
        else (run_root / "independent_audit_v5_r2")
    )
    if destination.exists():
        raise FileExistsError(f"Audit output already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.{os.getpid()}.tmp")
    temporary.mkdir(parents=True)

    analysis_config = _load_yaml(run_root / "analysis_config.snapshot.yaml")
    inference = analysis_config["inference"]
    if (
        int(inference["bootstrap_replicates"]) != BOOTSTRAP_REPLICATES
        or int(inference["bootstrap_seed"]) != BOOTSTRAP_SEED
    ):
        raise ValueError("Run snapshot differs from the registered audit bootstrap")

    singles, paired, manifests = _read_outputs(run_root)
    single_coverage = _validate_coverage(singles, paired=False)
    paired_coverage = _validate_coverage(paired, paired=True)
    single_cells = _cell_bootstrap(singles, paired=False)
    paired_cells = _cell_bootstrap(paired, paired=True)
    single_controls = _matched_control_contrasts(singles, paired=False)
    paired_controls = _matched_control_contrasts(paired, paired=True)
    cot_nocot = _cot_nocot_contrasts(singles)
    equal_paired = _equal_model_paired(paired)

    comparisons = {
        "session_single": _compare(
            singles,
            pd.read_csv(summary_root / "session_single_sufficient.csv"),
            keys=SINGLE_KEYS,
            numeric=["sse_baseline", "sse_extended", "sst_target", "increment_numerator"],
        ),
        "session_paired": _compare(
            paired,
            pd.read_csv(summary_root / "session_paired_sufficient.csv"),
            keys=PAIRED_KEYS,
            numeric=[
                "sse_baseline",
                "sse_pre",
                "sse_joint",
                "sst_target",
                "pre_increment_numerator",
                "joint_increment_numerator",
                "direct_reasoning_numerator",
            ],
        ),
        "single_cells": _compare(
            single_cells,
            pd.read_csv(summary_root / "single_cell_bootstrap.csv"),
            keys=[*SINGLE_CELL_KEYS, "metric"],
            numeric=["estimate", "ci_low", "ci_high"],
        ),
        "paired_cells": _compare(
            paired_cells,
            pd.read_csv(summary_root / "paired_cell_bootstrap.csv"),
            keys=[*PAIRED_CELL_KEYS, "metric"],
            numeric=["estimate", "ci_low", "ci_high"],
        ),
        "single_controls": _compare(
            single_controls,
            pd.read_csv(summary_root / "single_real_minus_circular_shift.csv"),
            keys=[
                "condition", "checkpoint", "target", "baseline_profile",
                "model_key", "metric",
            ],
            numeric=[
                "estimate", "ci_low", "ci_high", "real_estimate",
                "circular_control_estimate", "circular_control_ci_low",
                "circular_control_ci_high",
            ],
        ),
        "paired_controls": _compare(
            paired_controls,
            pd.read_csv(summary_root / "paired_real_minus_circular_shift.csv"),
            keys=[
                "condition", "checkpoint", "target", "baseline_profile",
                "model_key", "metric",
            ],
            numeric=[
                "estimate", "ci_low", "ci_high", "real_estimate",
                "circular_control_estimate", "circular_control_ci_low",
                "circular_control_ci_high",
            ],
        ),
        "cot_nocot": _compare(
            cot_nocot,
            pd.read_csv(summary_root / "cot_nocot_matched_contrasts.csv"),
            keys=["baseline_profile", "negative_control", "model_key", "metric"],
            numeric=["estimate", "ci_low", "ci_high"],
        ),
        "equal_paired": _compare(
            equal_paired,
            pd.read_csv(summary_root / "equal_model_paired_reasoning.csv"),
            keys=["baseline_profile", "negative_control", "model_key", "metric"],
            numeric=["estimate", "ci_low", "ci_high"],
        ),
    }

    outputs = {
        "manifest_audit.csv": manifests,
        "single_coverage.csv": single_coverage,
        "paired_coverage.csv": paired_coverage,
        "session_single_recomputed.csv": singles,
        "session_paired_recomputed.csv": paired,
        "single_cells_recomputed.csv": single_cells,
        "paired_cells_recomputed.csv": paired_cells,
        "single_controls_recomputed.csv": single_controls,
        "paired_controls_recomputed.csv": paired_controls,
        "cot_nocot_recomputed.csv": cot_nocot,
        "equal_paired_recomputed.csv": equal_paired,
    }
    for name, table in outputs.items():
        table.to_csv(temporary / name, index=False)
    output_checksums = {name: _sha256(temporary / name) for name in outputs}
    repo_root = Path(__file__).resolve().parents[3]
    try:
        if (
            output_dir is None
            and subprocess.check_output(
                ["git", "status", "--porcelain"],
                cwd=repo_root,
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
        ):
            raise RuntimeError("Independent production audit requires a clean worktree")
        auditor_commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        auditor_commit = "unknown"
    validation: dict[str, object] = {
        "schema_version": 1,
        "issue": 32,
        "run_id": run_root.name,
        "valid": True,
        "producer_commit": manifests["producer_commit"].iloc[0],
        "auditor_commit": auditor_commit,
        "prediction_files": len(manifests),
        "single_session_rows": len(singles),
        "paired_session_rows": len(paired),
        "trials_per_session": 250,
        "independent_unit": "matched_global_session_environment_seed_cluster",
        "single_estimand": "(SSE_baseline-SSE_activation)/SST_target",
        "paired_reasoning_estimand": "(SSE_pre-SSE_pre_plus_post)/SST_target",
        "denominator": "sum_outer_test((target-outer_training_target_mean)^2)",
        "bootstrap_aggregation": "ratio_of_resampled_cluster_sums_then_equal_model_mean",
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "numerical_tolerance": NUMERICAL_TOLERANCE,
        "max_abs_difference_from_production": comparisons,
        "output_sha256": output_checksums,
    }
    (temporary / "validation.json").write_text(
        json.dumps(validation, indent=2, sort_keys=True) + "\n"
    )
    (temporary / "_SUCCESS").write_text("complete\n")
    temporary.replace(destination)
    return AuditResult(destination=destination, validation=validation)
