"""Cluster-level summaries for absolute planning variance partitioning."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd


SINGLE_KEYS = (
    "model_key",
    "condition",
    "checkpoint",
    "target",
    "baseline_profile",
    "negative_control",
    "global_session_index",
    "environment_seed",
)
PAIRED_KEYS = (
    "model_key",
    "condition",
    "checkpoint",
    "target",
    "baseline_profile",
    "negative_control",
    "global_session_index",
    "environment_seed",
)


def session_single_sufficient(predictions: pd.DataFrame) -> pd.DataFrame:
    if "baseline_profile" not in predictions:
        predictions = predictions.assign(
            baseline_profile="controller_conditioned"
        )
    required = {
        *SINGLE_KEYS,
        "outer_fold",
        "round",
        "target_training_mean",
        "y_true",
        "baseline_prediction",
        "activation_prediction",
    }
    missing = required.difference(predictions.columns)
    if missing:
        raise ValueError(f"Single predictions lack {sorted(missing)}")
    if predictions.duplicated([*SINGLE_KEYS, "round"]).any():
        raise ValueError("Single predictions duplicate a session-round key")
    frame = predictions.copy()
    numerical = [
        "target_training_mean",
        "y_true",
        "baseline_prediction",
        "activation_prediction",
    ]
    if not np.isfinite(frame[numerical].to_numpy(float)).all():
        raise ValueError("Single predictions contain nonfinite values")
    frame["se_baseline"] = (frame["y_true"] - frame["baseline_prediction"]) ** 2
    frame["se_extended"] = (
        frame["y_true"] - frame["activation_prediction"]
    ) ** 2
    frame["ss_target"] = (
        frame["y_true"] - frame["target_training_mean"]
    ) ** 2
    grouped = (
        frame.groupby(list(SINGLE_KEYS), sort=True, observed=True)
        .agg(
            outer_fold=("outer_fold", "first"),
            n_trials=("round", "size"),
            n_unique_rounds=("round", "nunique"),
            sse_baseline=("se_baseline", "sum"),
            sse_extended=("se_extended", "sum"),
            sst_target=("ss_target", "sum"),
        )
        .reset_index()
    )
    if not grouped["n_trials"].eq(grouped["n_unique_rounds"]).all():
        raise ValueError("Single session contains duplicate rounds")
    grouped["increment_numerator"] = (
        grouped["sse_baseline"] - grouped["sse_extended"]
    )
    return grouped


def session_paired_sufficient(predictions: pd.DataFrame) -> pd.DataFrame:
    if "baseline_profile" not in predictions:
        predictions = predictions.assign(
            baseline_profile="controller_conditioned"
        )
    required = {
        *PAIRED_KEYS,
        "outer_fold",
        "round",
        "target_training_mean",
        "y_true",
        "baseline_prediction",
        "pre_prediction",
        "joint_prediction",
    }
    missing = required.difference(predictions.columns)
    if missing:
        raise ValueError(f"Paired predictions lack {sorted(missing)}")
    if predictions.duplicated([*PAIRED_KEYS, "round"]).any():
        raise ValueError("Paired predictions duplicate a session-round key")
    frame = predictions.copy()
    numerical = [
        "target_training_mean",
        "y_true",
        "baseline_prediction",
        "pre_prediction",
        "joint_prediction",
    ]
    if not np.isfinite(frame[numerical].to_numpy(float)).all():
        raise ValueError("Paired predictions contain nonfinite values")
    for name, prediction in (
        ("baseline", "baseline_prediction"),
        ("pre", "pre_prediction"),
        ("joint", "joint_prediction"),
    ):
        frame[f"se_{name}"] = (frame["y_true"] - frame[prediction]) ** 2
    frame["ss_target"] = (
        frame["y_true"] - frame["target_training_mean"]
    ) ** 2
    grouped = (
        frame.groupby(list(PAIRED_KEYS), sort=True, observed=True)
        .agg(
            outer_fold=("outer_fold", "first"),
            n_trials=("round", "size"),
            n_unique_rounds=("round", "nunique"),
            sse_baseline=("se_baseline", "sum"),
            sse_pre=("se_pre", "sum"),
            sse_joint=("se_joint", "sum"),
            sst_target=("ss_target", "sum"),
        )
        .reset_index()
    )
    if not grouped["n_trials"].eq(grouped["n_unique_rounds"]).all():
        raise ValueError("Paired session contains duplicate rounds")
    grouped["pre_increment_numerator"] = grouped["sse_baseline"] - grouped["sse_pre"]
    grouped["joint_increment_numerator"] = (
        grouped["sse_baseline"] - grouped["sse_joint"]
    )
    grouped["direct_reasoning_numerator"] = grouped["sse_pre"] - grouped["sse_joint"]
    return grouped


def _ratio(values: pd.DataFrame, numerator: str) -> float:
    denominator = float(values["sst_target"].sum())
    if denominator <= 1e-12:
        return float("nan")
    return float(values[numerator].sum() / denominator)


def _bootstrap_ratio(
    values: pd.DataFrame,
    numerator: str,
    *,
    replicates: int,
    seed: int,
) -> tuple[float, float, float]:
    ordered = values.sort_values("global_session_index")
    if ordered["global_session_index"].duplicated().any():
        raise ValueError("Bootstrap input duplicates a global session")
    numerators = ordered[numerator].to_numpy(float)
    denominators = ordered["sst_target"].to_numpy(float)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(ordered), size=(replicates, len(ordered)))
    boot = numerators[draws].sum(axis=1) / denominators[draws].sum(axis=1)
    low, high = np.percentile(boot, (2.5, 97.5))
    return _ratio(ordered, numerator), float(low), float(high)


def _matched_control_contrasts(
    sessions: pd.DataFrame,
    *,
    strata: list[str],
    metrics: tuple[tuple[str, str], ...],
    replicates: int,
    seed: int,
) -> pd.DataFrame:
    """Compare real and circular controls with identical cluster draws.

    Model-specific rows preserve model identity. The equal-model row averages
    the four model-specific ratios on every matched bootstrap draw, rather than
    pooling their trials.
    """

    controls = set(sessions["negative_control"].unique())
    required_controls = {"none", "circular_shift_residual"}
    if not required_controls.issubset(controls):
        raise ValueError("Matched control contrast requires real and circular cells")
    rows: list[dict[str, object]] = []
    for stratum_key, stratum in sessions.groupby(strata, sort=True, observed=True):
        common = dict(zip(strata, stratum_key, strict=True))
        models = sorted(stratum["model_key"].unique())
        aligned_cells = []
        for model in models:
            for control_name in ("none", "circular_shift_residual"):
                cell = stratum.loc[
                    stratum["model_key"].eq(model)
                    & stratum["negative_control"].eq(control_name)
                ].sort_values("global_session_index")
                if len(cell) != 50:
                    raise ValueError(
                        f"Incomplete matched control cell for {model} "
                        f"{control_name}: {len(cell)}"
                    )
                aligned_cells.append(cell)
        _validate_cluster_alignment(aligned_cells)
        for metric_index, (metric, numerator) in enumerate(metrics):
            model_differences = []
            model_controls = []
            model_estimates = []
            model_real_estimates = []
            model_control_estimates = []
            rng = np.random.default_rng(seed + metric_index * 1000)
            draws = rng.integers(0, 50, size=(replicates, 50))
            for model in models:
                real = stratum.loc[
                    stratum["model_key"].eq(model)
                    & stratum["negative_control"].eq("none")
                ].sort_values("global_session_index")
                control = stratum.loc[
                    stratum["model_key"].eq(model)
                    & stratum["negative_control"].eq("circular_shift_residual")
                ].sort_values("global_session_index")
                if len(real) != 50 or len(control) != 50:
                    raise ValueError(
                        f"Incomplete matched control cell for {model}: "
                        f"{len(real)} real, {len(control)} circular"
                    )
                _validate_cluster_alignment((real, control))
                real_num = real[numerator].to_numpy(float)
                real_den = real["sst_target"].to_numpy(float)
                control_num = control[numerator].to_numpy(float)
                control_den = control["sst_target"].to_numpy(float)
                real_boot = real_num[draws].sum(axis=1) / real_den[draws].sum(axis=1)
                control_boot = (
                    control_num[draws].sum(axis=1)
                    / control_den[draws].sum(axis=1)
                )
                difference_boot = real_boot - control_boot
                real_estimate = _ratio(real, numerator)
                control_estimate = _ratio(control, numerator)
                difference_estimate = real_estimate - control_estimate
                difference_low, difference_high = np.percentile(
                    difference_boot, (2.5, 97.5)
                )
                control_low, control_high = np.percentile(
                    control_boot, (2.5, 97.5)
                )
                rows.append(
                    {
                        **common,
                        "model_key": model,
                        "contrast": "real_minus_circular_shift",
                        "metric": metric,
                        "estimate": difference_estimate,
                        "ci_low": float(difference_low),
                        "ci_high": float(difference_high),
                        "real_estimate": real_estimate,
                        "circular_control_estimate": control_estimate,
                        "circular_control_ci_low": float(control_low),
                        "circular_control_ci_high": float(control_high),
                        "n_clusters": 50,
                        "bootstrap_replicates": replicates,
                        "bootstrap_seed": seed,
                    }
                )
                model_differences.append(difference_boot)
                model_controls.append(control_boot)
                model_estimates.append(difference_estimate)
                model_real_estimates.append(real_estimate)
                model_control_estimates.append(control_estimate)
            equal_difference = np.mean(np.vstack(model_differences), axis=0)
            equal_control = np.mean(np.vstack(model_controls), axis=0)
            difference_low, difference_high = np.percentile(
                equal_difference, (2.5, 97.5)
            )
            control_low, control_high = np.percentile(equal_control, (2.5, 97.5))
            rows.append(
                {
                    **common,
                    "model_key": "equal_model_mean",
                    "contrast": "real_minus_circular_shift",
                    "metric": metric,
                    "estimate": float(np.mean(model_estimates)),
                    "ci_low": float(difference_low),
                    "ci_high": float(difference_high),
                    "real_estimate": float(np.mean(model_real_estimates)),
                    "circular_control_estimate": float(
                        np.mean(model_control_estimates)
                    ),
                    "circular_control_ci_low": float(control_low),
                    "circular_control_ci_high": float(control_high),
                    "n_clusters": 50,
                    "bootstrap_replicates": replicates,
                    "bootstrap_seed": seed,
                }
            )
    return pd.DataFrame(rows)


def matched_single_control_contrasts(
    sessions: pd.DataFrame,
    *,
    replicates: int = 10000,
    seed: int = 20260901,
) -> pd.DataFrame:
    return _matched_control_contrasts(
        sessions,
        strata=["condition", "checkpoint", "target", "baseline_profile"],
        metrics=(("absolute_incremental_r2", "increment_numerator"),),
        replicates=replicates,
        seed=seed,
    )


def matched_paired_control_contrasts(
    sessions: pd.DataFrame,
    *,
    replicates: int = 10000,
    seed: int = 20260901,
) -> pd.DataFrame:
    return _matched_control_contrasts(
        sessions,
        strata=["condition", "checkpoint", "target", "baseline_profile"],
        metrics=(
            ("pre_absolute_incremental_r2", "pre_increment_numerator"),
            ("joint_absolute_incremental_r2", "joint_increment_numerator"),
            (
                "direct_reasoning_absolute_incremental_r2",
                "direct_reasoning_numerator",
            ),
        ),
        replicates=replicates,
        seed=seed,
    )


def bootstrap_single_cells(
    sessions: pd.DataFrame,
    *,
    replicates: int = 10000,
    seed: int = 20260901,
) -> pd.DataFrame:
    grouping = [
        "model_key",
        "condition",
        "checkpoint",
        "target",
        "baseline_profile",
        "negative_control",
    ]
    rows = []
    for key, cell in sessions.groupby(grouping, sort=True, observed=True):
        estimate, low, high = _bootstrap_ratio(
            cell, "increment_numerator", replicates=replicates, seed=seed
        )
        sst = float(cell["sst_target"].sum())
        baseline_sse = float(cell["sse_baseline"].sum())
        extended_sse = float(cell["sse_extended"].sum())
        rows.append(
            {
                **dict(zip(grouping, key, strict=True)),
                "metric": "absolute_incremental_r2",
                "estimate": estimate,
                "ci_low": low,
                "ci_high": high,
                "baseline_predictive_r2": 1.0 - baseline_sse / sst,
                "extended_predictive_r2": 1.0 - extended_sse / sst,
                "legacy_partial_r2": 1.0 - extended_sse / baseline_sse,
                "residual_variance_fraction": baseline_sse / sst,
                "target_sst": sst,
                "n_clusters": len(cell),
                "n_trials": int(cell["n_trials"].sum()),
                "bootstrap_replicates": replicates,
                "bootstrap_seed": seed,
            }
        )
    return pd.DataFrame(rows)


def bootstrap_paired_cells(
    sessions: pd.DataFrame,
    *,
    replicates: int = 10000,
    seed: int = 20260901,
) -> pd.DataFrame:
    grouping = [
        "model_key",
        "condition",
        "checkpoint",
        "target",
        "baseline_profile",
        "negative_control",
    ]
    rows = []
    for key, cell in sessions.groupby(grouping, sort=True, observed=True):
        common = dict(zip(grouping, key, strict=True))
        for metric, numerator in (
            ("pre_absolute_incremental_r2", "pre_increment_numerator"),
            ("joint_absolute_incremental_r2", "joint_increment_numerator"),
            ("direct_reasoning_absolute_incremental_r2", "direct_reasoning_numerator"),
        ):
            estimate, low, high = _bootstrap_ratio(
                cell, numerator, replicates=replicates, seed=seed
            )
            rows.append(
                {
                    **common,
                    "metric": metric,
                    "estimate": estimate,
                    "ci_low": low,
                    "ci_high": high,
                    "n_clusters": len(cell),
                    "n_trials": int(cell["n_trials"].sum()),
                    "bootstrap_replicates": replicates,
                    "bootstrap_seed": seed,
                }
            )
    return pd.DataFrame(rows)


def _validate_cluster_alignment(frames: Iterable[pd.DataFrame]) -> None:
    expected = None
    for frame in frames:
        current = tuple(
            frame.sort_values("global_session_index")[
                ["global_session_index", "environment_seed"]
            ].itertuples(index=False, name=None)
        )
        if expected is None:
            expected = current
        elif current != expected:
            raise ValueError("Matched cluster identities are not aligned")


def matched_cot_nocot_contrasts(
    sessions: pd.DataFrame,
    *,
    target: str = "advice_mbr",
    baseline_profile: str = "controller_conditioned",
    control: str = "none",
    replicates: int = 10000,
    seed: int = 20260901,
) -> pd.DataFrame:
    retained = sessions.loc[
        sessions["negative_control"].eq(control)
        & sessions["target"].eq(target)
        & sessions["baseline_profile"].eq(baseline_profile)
    ]
    models = sorted(retained["model_key"].unique())
    cells: dict[tuple[str, str], pd.DataFrame] = {}
    for model in models:
        for condition in ("cot", "nocot"):
            cell = retained.loc[
                retained["model_key"].eq(model)
                & retained["condition"].eq(condition)
                & retained["checkpoint"].eq("assistant")
            ].sort_values("global_session_index")
            if len(cell) != 50:
                raise ValueError(f"Incomplete assistant cell for {model} {condition}")
            cells[(model, condition)] = cell
    _validate_cluster_alignment(cells.values())
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, 50, size=(replicates, 50))
    rows = []
    model_boot = []
    model_estimates = []
    for model in models:
        left = cells[(model, "cot")]
        right = cells[(model, "nocot")]
        effects = []
        for cell in (left, right):
            numerator = cell["increment_numerator"].to_numpy(float)
            denominator = cell["sst_target"].to_numpy(float)
            effects.append(numerator[draws].sum(axis=1) / denominator[draws].sum(axis=1))
        boot = effects[0] - effects[1]
        estimate = _ratio(left, "increment_numerator") - _ratio(
            right, "increment_numerator"
        )
        model_boot.append(boot)
        model_estimates.append(estimate)
        low, high = np.percentile(boot, (2.5, 97.5))
        rows.append(
            {
                "contrast": "cot_assistant_minus_nocot_assistant",
                "model_key": model,
                "target": target,
                "baseline_profile": baseline_profile,
                "negative_control": control,
                "metric": "absolute_incremental_r2_difference",
                "estimate": estimate,
                "ci_low": float(low),
                "ci_high": float(high),
                "n_clusters": 50,
                "bootstrap_replicates": replicates,
                "bootstrap_seed": seed,
            }
        )
    equal_boot = np.mean(np.vstack(model_boot), axis=0)
    low, high = np.percentile(equal_boot, (2.5, 97.5))
    rows.append(
        {
            "contrast": "cot_assistant_minus_nocot_assistant",
            "model_key": "equal_model_mean",
            "target": target,
            "baseline_profile": baseline_profile,
            "negative_control": control,
            "metric": "absolute_incremental_r2_difference",
            "estimate": float(np.mean(model_estimates)),
            "ci_low": float(low),
            "ci_high": float(high),
            "n_clusters": 50,
            "bootstrap_replicates": replicates,
            "bootstrap_seed": seed,
        }
    )
    return pd.DataFrame(rows)


def equal_model_paired_reasoning(
    sessions: pd.DataFrame,
    *,
    control: str = "none",
    replicates: int = 10000,
    seed: int = 20260901,
) -> pd.DataFrame:
    retained = sessions.loc[sessions["negative_control"].eq(control)]
    rows = []
    for baseline_profile, profile in retained.groupby(
        "baseline_profile", sort=True, observed=True
    ):
        models = sorted(profile["model_key"].unique())
        cells = [
            profile.loc[profile["model_key"].eq(model)].sort_values(
                "global_session_index"
            )
            for model in models
        ]
        if any(len(cell) != 50 for cell in cells):
            raise ValueError("Paired reasoning cells must contain 50 sessions")
        _validate_cluster_alignment(cells)
        rng = np.random.default_rng(seed)
        draws = rng.integers(0, 50, size=(replicates, 50))
        boots = []
        estimates = []
        for cell in cells:
            numerator = cell["direct_reasoning_numerator"].to_numpy(float)
            denominator = cell["sst_target"].to_numpy(float)
            boots.append(
                numerator[draws].sum(axis=1) / denominator[draws].sum(axis=1)
            )
            estimates.append(_ratio(cell, "direct_reasoning_numerator"))
        boot = np.mean(np.vstack(boots), axis=0)
        low, high = np.percentile(boot, (2.5, 97.5))
        rows.append(
            {
                "model_key": "equal_model_mean",
                "condition": "cot",
                "checkpoint": "assistant_plus_think_end",
                "target": "advice_mbr",
                "baseline_profile": baseline_profile,
                "negative_control": control,
                "metric": "direct_reasoning_absolute_incremental_r2",
                "estimate": float(np.mean(estimates)),
                "ci_low": float(low),
                "ci_high": float(high),
                "n_clusters": 50,
                "bootstrap_replicates": replicates,
                "bootstrap_seed": seed,
            }
        )
    return pd.DataFrame(rows)


def read_prediction_files(paths: Iterable[Path]) -> tuple[pd.DataFrame, pd.DataFrame]:
    singles = []
    paired = []
    for path in paths:
        frame = pd.read_csv(path)
        if "baseline_profile" not in frame:
            frame["baseline_profile"] = "controller_conditioned"
        if {"pre_prediction", "joint_prediction"}.issubset(frame.columns):
            paired.append(frame)
        elif "activation_prediction" in frame:
            singles.append(frame)
        else:
            raise ValueError(f"Unknown prediction schema: {path}")
    if not singles or not paired:
        raise ValueError("Both single and paired prediction files are required")
    return pd.concat(singles, ignore_index=True), pd.concat(paired, ignore_index=True)
