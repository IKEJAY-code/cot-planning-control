"""Coverage audits and matched-cluster inference for activation OOF predictions."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd


KEYS = (
    "model_key",
    "condition",
    "checkpoint",
    "target",
    "negative_control",
    "global_session_index",
    "environment_seed",
)


def session_partial_r2(predictions: pd.DataFrame) -> pd.DataFrame:
    """Reduce OOF trial predictions to the prespecified session replication unit."""

    required = {
        *KEYS,
        "outer_fold",
        "round",
        "y_true",
        "nuisance_prediction",
        "history_prediction",
        "activation_prediction",
    }
    missing = required.difference(predictions.columns)
    if missing:
        raise ValueError(f"OOF predictions lack columns: {sorted(missing)}")
    if predictions.duplicated([*KEYS, "round"]).any():
        raise ValueError("OOF predictions duplicate a session-target-round key")
    if not np.isfinite(
        predictions[
            [
                "y_true",
                "nuisance_prediction",
                "history_prediction",
                "activation_prediction",
            ]
        ].to_numpy(dtype=float)
    ).all():
        raise ValueError("OOF predictions contain nonfinite values")
    frame = predictions.copy()
    frame["squared_error_nuisance"] = (
        frame["y_true"] - frame["nuisance_prediction"]
    ) ** 2
    frame["squared_error_history"] = (
        frame["y_true"] - frame["history_prediction"]
    ) ** 2
    frame["squared_error_activation"] = (
        frame["y_true"] - frame["activation_prediction"]
    ) ** 2
    grouped = (
        frame.groupby(list(KEYS), sort=True, observed=True)
        .agg(
            outer_fold=("outer_fold", "first"),
            n_trials=("round", "size"),
            n_unique_rounds=("round", "nunique"),
            sse_nuisance=("squared_error_nuisance", "sum"),
            sse_history=("squared_error_history", "sum"),
            sse_activation=("squared_error_activation", "sum"),
        )
        .reset_index()
    )
    if not grouped["n_trials"].eq(grouped["n_unique_rounds"]).all():
        raise ValueError("A session score contains duplicate rounds")
    grouped["partial_r2_vs_nuisance"] = np.where(
        grouped["sse_nuisance"] > 1e-12,
        1.0 - grouped["sse_activation"] / grouped["sse_nuisance"],
        np.nan,
    )
    grouped["partial_r2_vs_history"] = np.where(
        grouped["sse_history"] > 1e-12,
        1.0 - grouped["sse_activation"] / grouped["sse_history"],
        np.nan,
    )
    return grouped


def audit_complete_oof(
    sessions: pd.DataFrame,
    *,
    models: Iterable[str],
    condition_checkpoints: dict[str, Iterable[str]],
    targets: Iterable[str],
    negative_controls: Iterable[str] = ("none",),
    sessions_per_cell: int = 50,
    trials_per_session: int = 250,
) -> pd.DataFrame:
    """Require every configured cell to cover every frozen OOF session once."""

    rows: list[dict[str, object]] = []
    expected_sessions = set(range(sessions_per_cell))
    for model_key in models:
        for condition, checkpoints in condition_checkpoints.items():
            for checkpoint in checkpoints:
                for target in targets:
                    for control in negative_controls:
                        mask = (
                            sessions["model_key"].eq(model_key)
                            & sessions["condition"].eq(condition)
                            & sessions["checkpoint"].eq(checkpoint)
                            & sessions["target"].eq(target)
                            & sessions["negative_control"].eq(control)
                        )
                        cell = sessions.loc[mask]
                        observed = set(cell["global_session_index"].astype(int))
                        valid = (
                            len(cell) == sessions_per_cell
                            and observed == expected_sessions
                            and cell["n_trials"].eq(trials_per_session).all()
                            and (
                                cell["outer_fold"].to_numpy(dtype=int)
                                == cell["global_session_index"].to_numpy(dtype=int) % 5
                            ).all()
                        )
                        rows.append(
                            {
                                "model_key": model_key,
                                "condition": condition,
                                "checkpoint": checkpoint,
                                "target": target,
                                "negative_control": control,
                                "n_sessions": len(cell),
                                "n_trials": int(cell["n_trials"].sum()),
                                "missing_sessions": ",".join(
                                    map(str, sorted(expected_sessions - observed))
                                ),
                                "unexpected_sessions": ",".join(
                                    map(str, sorted(observed - expected_sessions))
                                ),
                                "valid": bool(valid),
                            }
                        )
    audit = pd.DataFrame(rows)
    if not audit["valid"].all():
        invalid = audit.loc[~audit["valid"]].head(5).to_dict("records")
        raise ValueError(f"OOF coverage audit failed: {invalid}")
    return audit


def _bootstrap_mean(
    values: np.ndarray,
    *,
    replicates: int,
    seed: int,
) -> tuple[float, float, float]:
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("Bootstrap values must be a finite one-dimensional array")
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(values), size=(replicates, len(values)))
    boot = values[draws].mean(axis=1)
    low, high = np.percentile(boot, (2.5, 97.5))
    return float(values.mean()), float(low), float(high)


def bootstrap_cell_means(
    sessions: pd.DataFrame,
    *,
    metric: str = "partial_r2_vs_history",
    replicates: int = 10000,
    seed: int = 20260901,
) -> pd.DataFrame:
    """Bootstrap cell means with the global session/environment cluster as unit."""

    required = {*KEYS, metric}
    missing = required.difference(sessions.columns)
    if missing:
        raise ValueError(f"Session scores lack bootstrap columns: {sorted(missing)}")
    rows: list[dict[str, object]] = []
    grouping = [key for key in KEYS if key not in {"global_session_index", "environment_seed"}]
    for group_key, cell in sessions.groupby(grouping, sort=True, observed=True):
        ordered = cell.sort_values("global_session_index")
        if ordered["global_session_index"].duplicated().any():
            raise ValueError("Cell bootstrap input duplicates a global session")
        estimate, low, high = _bootstrap_mean(
            ordered[metric].to_numpy(dtype=float),
            replicates=replicates,
            seed=seed,
        )
        row = dict(zip(grouping, group_key, strict=True))
        row.update(
            {
                "metric": metric,
                "estimate": estimate,
                "ci_low": low,
                "ci_high": high,
                "n_clusters": len(ordered),
                "bootstrap_replicates": replicates,
                "bootstrap_seed": seed,
            }
        )
        rows.append(row)
    return pd.DataFrame(rows)


def matched_checkpoint_contrasts(
    sessions: pd.DataFrame,
    *,
    left_condition: str,
    left_checkpoint: str,
    right_condition: str,
    right_checkpoint: str,
    contrast_name: str,
    metric: str = "partial_r2_vs_history",
    control: str = "none",
    replicates: int = 10000,
    seed: int = 20260901,
) -> pd.DataFrame:
    """Bootstrap matched checkpoint/condition contrasts model-wise and equally across models."""

    retained = sessions.loc[sessions["negative_control"].eq(control)].copy()
    environment_counts = retained.groupby("global_session_index", observed=True)[
        "environment_seed"
    ].nunique()
    if not environment_counts.eq(1).all():
        raise ValueError("Global session IDs do not map to one matched environment seed")
    index = ["model_key", "target", "global_session_index", "environment_seed"]
    left = retained.loc[
        retained["condition"].eq(left_condition)
        & retained["checkpoint"].eq(left_checkpoint),
        [*index, metric],
    ].rename(columns={metric: "left"})
    right = retained.loc[
        retained["condition"].eq(right_condition)
        & retained["checkpoint"].eq(right_checkpoint),
        [*index, metric],
    ].rename(columns={metric: "right"})
    matched = left.merge(right, on=index, how="outer", validate="one_to_one", indicator=True)
    if matched.empty or not matched["_merge"].eq("both").all():
        raise ValueError(f"Matched contrast {contrast_name} has incomplete pairs")
    matched["difference"] = matched["left"] - matched["right"]
    rows: list[dict[str, object]] = []
    for (model_key, target), cell in matched.groupby(
        ["model_key", "target"], sort=True, observed=True
    ):
        ordered = cell.sort_values("global_session_index")
        estimate, low, high = _bootstrap_mean(
            ordered["difference"].to_numpy(dtype=float),
            replicates=replicates,
            seed=seed,
        )
        rows.append(
            {
                "contrast": contrast_name,
                "model_key": model_key,
                "target": target,
                "metric": metric,
                "estimate": estimate,
                "ci_low": low,
                "ci_high": high,
                "n_clusters": len(ordered),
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
    for target, cell in equal_model.groupby("target", sort=True, observed=True):
        estimate, low, high = _bootstrap_mean(
            cell.sort_values("global_session_index")["difference"].to_numpy(dtype=float),
            replicates=replicates,
            seed=seed,
        )
        rows.append(
            {
                "contrast": contrast_name,
                "model_key": "equal_model_mean",
                "target": target,
                "metric": metric,
                "estimate": estimate,
                "ci_low": low,
                "ci_high": high,
                "n_clusters": len(cell),
                "bootstrap_replicates": replicates,
                "bootstrap_seed": seed,
            }
        )
    return pd.DataFrame(rows)


def session_choice_control_metrics(predictions: pd.DataFrame) -> pd.DataFrame:
    """Reduce positive-control OOF probabilities to matched-session metrics."""

    keys = (
        "model_key",
        "condition",
        "checkpoint",
        "outer_fold",
        "global_session_index",
        "environment_seed",
    )
    required = {
        *keys,
        "round",
        "a1",
        "baseline_choice_probability",
        "activation_choice_probability",
    }
    missing = required.difference(predictions.columns)
    if missing:
        raise ValueError(f"Choice-control predictions lack columns: {sorted(missing)}")
    if predictions.duplicated([*keys, "round"]).any():
        raise ValueError("Choice-control predictions duplicate a session-round key")
    frame = predictions.copy()
    y = frame["a1"].to_numpy(dtype=float)
    baseline = np.clip(
        frame["baseline_choice_probability"].to_numpy(dtype=float),
        1e-12,
        1.0 - 1e-12,
    )
    activation = np.clip(
        frame["activation_choice_probability"].to_numpy(dtype=float),
        1e-12,
        1.0 - 1e-12,
    )
    frame["baseline_ll"] = y * np.log(baseline) + (1.0 - y) * np.log1p(-baseline)
    frame["activation_ll"] = y * np.log(activation) + (1.0 - y) * np.log1p(
        -activation
    )
    frame["activation_correct"] = (activation >= 0.5) == y
    grouped = (
        frame.groupby(list(keys), sort=True, observed=True)
        .agg(
            n_trials=("round", "size"),
            n_unique_rounds=("round", "nunique"),
            baseline_ll=("baseline_ll", "sum"),
            activation_ll=("activation_ll", "sum"),
            accuracy=("activation_correct", "mean"),
        )
        .reset_index()
    )
    if not grouped["n_trials"].eq(grouped["n_unique_rounds"]).all():
        raise ValueError("Choice-control session contains duplicate rounds")
    grouped["delta_cvll_per_trial"] = (
        grouped["activation_ll"] - grouped["baseline_ll"]
    ) / grouped["n_trials"]
    return grouped


def audit_choice_control_oof(
    sessions: pd.DataFrame,
    *,
    models: Iterable[str],
    conditions: Iterable[str],
    sessions_per_cell: int = 50,
    trials_per_session: int = 250,
) -> pd.DataFrame:
    """Require complete post-answer choice-control coverage."""

    rows = []
    expected_sessions = set(range(sessions_per_cell))
    for model_key in models:
        for condition in conditions:
            cell = sessions.loc[
                sessions["model_key"].eq(model_key)
                & sessions["condition"].eq(condition)
                & sessions["checkpoint"].eq("im_end")
            ]
            observed = set(cell["global_session_index"].astype(int))
            valid = (
                len(cell) == sessions_per_cell
                and observed == expected_sessions
                and cell["n_trials"].eq(trials_per_session).all()
                and (
                    cell["outer_fold"].to_numpy(dtype=int)
                    == cell["global_session_index"].to_numpy(dtype=int) % 5
                ).all()
            )
            rows.append(
                {
                    "model_key": model_key,
                    "condition": condition,
                    "checkpoint": "im_end",
                    "n_sessions": len(cell),
                    "n_trials": int(cell["n_trials"].sum()),
                    "valid": bool(valid),
                }
            )
    audit = pd.DataFrame(rows)
    if not audit["valid"].all():
        raise ValueError(
            "Choice-control OOF coverage audit failed: "
            f"{audit.loc[~audit['valid']].to_dict('records')}"
        )
    return audit


def bootstrap_choice_control_means(
    sessions: pd.DataFrame,
    *,
    replicates: int = 10000,
    seed: int = 20260901,
) -> pd.DataFrame:
    """Bootstrap positive-control accuracy and Delta-CVLL by matched session."""

    rows = []
    for (model_key, condition), cell in sessions.groupby(
        ["model_key", "condition"], sort=True, observed=True
    ):
        ordered = cell.sort_values("global_session_index")
        for metric in ("delta_cvll_per_trial", "accuracy"):
            estimate, low, high = _bootstrap_mean(
                ordered[metric].to_numpy(dtype=float),
                replicates=replicates,
                seed=seed,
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
                    "n_clusters": len(ordered),
                    "bootstrap_replicates": replicates,
                    "bootstrap_seed": seed,
                }
            )
    return pd.DataFrame(rows)
