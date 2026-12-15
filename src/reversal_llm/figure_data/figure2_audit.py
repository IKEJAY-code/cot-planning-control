"""Independent audit for Figure 2 source data.

The auditor intentionally does not import the production Figure 2 builder. It
rereads registered OOF inputs, independently reconstructs all rows and
bootstrap draws, then writes the validation and checksum records.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_commit(repo_root: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repo_root, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def _read_checksum_rows(path: Path) -> dict[str, str]:
    rows: dict[str, str] = {}
    for line in path.read_text().splitlines():
        if line.strip():
            digest, relative = line.split("  ", maxsplit=1)
            if relative in rows:
                raise ValueError(f"Duplicate checksum path: {relative}")
            rows[relative] = digest
    return rows


def _verify_inputs(config: dict[str, Any], input_root: Path) -> dict[str, str]:
    checksum_path = input_root / "checksums.sha256"
    expected_manifest = str(config["source"]["checksum_manifest_sha256"])
    if _sha256(checksum_path) != expected_manifest:
        raise ValueError("Independent audit: upstream checksum manifest mismatch")
    registered = _read_checksum_rows(checksum_path)
    observed: dict[str, str] = {"checksums.sha256": expected_manifest}
    for name in ("controller_magnitude", "planning", "upstream_bootstrap"):
        spec = config["source"]["files"][name]
        relative = str(spec["relative_path"])
        expected = str(spec["sha256"])
        path = input_root / relative
        digest = _sha256(path)
        if digest != expected or registered.get(relative) != expected:
            raise ValueError(f"Independent audit: input checksum mismatch for {relative}")
        observed[relative] = digest
    score_paths = sorted(input_root.glob(str(config["source"]["files"]["session_scores_glob"])))
    if len(score_paths) != 8:
        raise ValueError("Independent audit: expected eight session-score files")
    for path in score_paths:
        relative = str(path.relative_to(input_root))
        digest = _sha256(path)
        if registered.get(relative) != digest:
            raise ValueError(f"Independent audit: session-score checksum mismatch for {relative}")
        observed[relative] = digest
    return dict(sorted(observed.items()))


def _model_maps(config: dict[str, Any]) -> tuple[dict[str, dict[str, Any]], list[str]]:
    rows = config["design"]["models"]
    lookup = {
        str(row["raw_id"]): {
            "model_id": str(row["id"]),
            "model_display": str(row["display"]),
            "model_order": index,
        }
        for index, row in enumerate(rows)
    }
    return lookup, [str(row["id"]) for row in rows]


def _decorate(frame: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    lookup, _ = _model_maps(config)
    result = frame.copy()
    result["model_raw_id"] = result["model"].astype(str)
    if set(result["model_raw_id"]) != set(lookup):
        raise ValueError("Independent audit: model set mismatch")
    result["model_id"] = result["model_raw_id"].map(lambda value: lookup[value]["model_id"])
    result["model_display"] = result["model_raw_id"].map(
        lambda value: lookup[value]["model_display"]
    )
    result["model_order"] = result["model_raw_id"].map(lambda value: lookup[value]["model_order"])
    conditions = [str(value) for value in config["design"]["conditions"]]
    condition_order = {value: index for index, value in enumerate(conditions)}
    result["condition_order"] = result["condition"].map(condition_order)
    result["condition_display"] = result["condition"].map({"cot": "CoT", "nocot": "No-CoT"})
    return result.drop(columns="model")


def _independent_session_tables(
    config: dict[str, Any], input_root: Path
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    source = config["source"]["files"]
    wide = _decorate(pd.read_csv(input_root / source["controller_magnitude"]["relative_path"]), config)
    controllers = list(config["design"]["controllers"])
    long_rows: list[dict[str, Any]] = []
    for record in wide.to_dict(orient="records"):
        magnitudes = {
            str(controller["id"]): float(
                record[f"effective_{controller['id']}_mean_abs_logit"]
            )
            for controller in controllers
        }
        total = sum(magnitudes.values())
        if not np.isfinite(total) or total <= 0:
            raise ValueError("Independent audit: invalid controller total")
        for order, controller in enumerate(controllers):
            controller_id = str(controller["id"])
            signed = float(record[f"effective_{controller_id}_mean_signed_logit"])
            if abs(signed) > magnitudes[controller_id] + 1e-12:
                raise ValueError("Independent audit: signed controller mean exceeds absolute mean")
            long_rows.append(
                {
                    "model_id": record["model_id"],
                    "model_display": record["model_display"],
                    "model_order": record["model_order"],
                    "model_raw_id": record["model_raw_id"],
                    "condition": record["condition"],
                    "condition_display": record["condition_display"],
                    "condition_order": record["condition_order"],
                    "global_session_index": int(record["global_session_index"]),
                    "environment_seed": int(record["environment_seed"]),
                    "outer_fold": int(record["outer_fold"]),
                    "selected_k": int(record["selected_k"]),
                    "controller_id": controller_id,
                    "controller_display": str(controller["display"]),
                    "controller_order": order,
                    "controller_family": str(controller["family"]),
                    "effective_mean_abs_logit": magnitudes[controller_id],
                    "effective_mean_signed_logit": signed,
                    "total_effective_abs_logit": total,
                    "within_session_share": magnitudes[controller_id] / total,
                }
            )
    controller_long = pd.DataFrame(long_rows).sort_values(
        ["model_order", "condition_order", "global_session_index", "controller_order"]
    ).reset_index(drop=True)
    family_rows: list[dict[str, Any]] = []
    session_keys = [
        "model_id",
        "model_display",
        "model_order",
        "model_raw_id",
        "condition",
        "condition_display",
        "condition_order",
        "global_session_index",
        "environment_seed",
        "outer_fold",
        "selected_k",
    ]
    for key, group in controller_long.groupby(session_keys, sort=False):
        base = dict(zip(session_keys, key))
        for family_order, family_id in enumerate(("reward", "history")):
            selected = group.loc[group["controller_family"] == family_id]
            family_rows.append(
                {
                    **base,
                    "family_id": family_id,
                    "effective_mean_abs_logit": float(selected["effective_mean_abs_logit"].sum()),
                    "within_session_share": float(selected["within_session_share"].sum()),
                    "family_display": "Reward-driven" if family_id == "reward" else "History-driven",
                    "family_order": family_order,
                }
            )
    family_long = pd.DataFrame(family_rows).sort_values(
        ["model_order", "condition_order", "global_session_index", "family_order"]
    ).reset_index(drop=True)
    planning_raw = _decorate(pd.read_csv(input_root / source["planning"]["relative_path"]), config)
    score_paths = sorted(input_root.glob(str(source["session_scores_glob"])))
    scores = _decorate(pd.concat([pd.read_csv(path) for path in score_paths], ignore_index=True), config)
    score_lookup: dict[tuple[Any, ...], dict[str, Any]] = {}
    for record in scores.to_dict(orient="records"):
        key = (
            record["model_id"],
            record["condition"],
            int(record["global_session_index"]),
            int(record["environment_seed"]),
            str(record["candidate"]),
        )
        if key in score_lookup:
            raise ValueError("Independent audit: duplicate session-score key")
        score_lookup[key] = record
    planning_rows: list[dict[str, Any]] = []
    for record in planning_raw.to_dict(orient="records"):
        base_key = (
            record["model_id"],
            record["condition"],
            int(record["global_session_index"]),
            int(record["environment_seed"]),
        )
        full = score_lookup[(*base_key, "full")]
        no_mbr = score_lookup[(*base_key, "no_mbr")]
        delta = float(record["stage1_ll_full"] - record["stage1_ll_no_mbr"])
        if not np.isclose(delta, float(record["delta_stage1_ll_mbr"]), rtol=0.0, atol=1e-12):
            raise ValueError("Independent audit: planning delta does not reconstruct")
        planning_rows.append(
            {
                "model_id": record["model_id"],
                "model_display": record["model_display"],
                "model_order": record["model_order"],
                "model_raw_id": record["model_raw_id"],
                "condition": record["condition"],
                "condition_display": record["condition_display"],
                "condition_order": record["condition_order"],
                "global_session_index": int(record["global_session_index"]),
                "environment_seed": int(record["environment_seed"]),
                "outer_fold": int(record["outer_fold"]),
                "n_trials": int(record["n_trials"]),
                "selected_k_full": int(full["selected_k"]),
                "selected_k_no_mbr": int(no_mbr["selected_k"]),
                "stage1_ll_full": float(record["stage1_ll_full"]),
                "stage1_ll_no_mbr": float(record["stage1_ll_no_mbr"]),
                "delta_stage1_ll_mbr": delta,
                "delta_stage1_ll_mbr_per_trial": delta / float(record["n_trials"]),
            }
        )
    planning = pd.DataFrame(planning_rows).sort_values(
        ["model_order", "condition_order", "global_session_index"]
    ).reset_index(drop=True)
    upstream = pd.read_csv(input_root / source["upstream_bootstrap"]["relative_path"])
    return controller_long, family_long, planning, upstream


def _draw_indices(config: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    sessions = int(config["design"]["sessions_per_cell"])
    replicates = int(config["bootstrap"]["replicates"])
    rng = np.random.default_rng(int(config["bootstrap"]["seed"]))
    draws = rng.integers(0, sessions, size=(replicates, sessions))
    weights = np.zeros((replicates, sessions), dtype=np.int16)
    np.add.at(weights, (np.repeat(np.arange(replicates), sessions), draws.ravel()), 1)
    return draws, weights


def _summary_record(
    row_id: str,
    payload: dict[str, Any],
    estimate: float,
    draws: np.ndarray,
    config: dict[str, Any],
) -> dict[str, Any]:
    lower, upper = np.percentile(draws, [2.5, 97.5])
    return {
        "row_id": row_id,
        **payload,
        "estimate": float(estimate),
        "ci_lower": float(lower),
        "ci_upper": float(upper),
        "bootstrap_unit": str(config["bootstrap"]["unit"]),
        "bootstrap_replicates": int(config["bootstrap"]["replicates"]),
        "bootstrap_seed": int(config["bootstrap"]["seed"]),
        "interval": str(config["bootstrap"]["interval"]),
        "n_clusters": int(config["design"]["sessions_per_cell"]),
    }


def _independent_control_summaries(
    controller: pd.DataFrame,
    family: pd.DataFrame,
    config: dict[str, Any],
    draw_indices: np.ndarray,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, np.ndarray]]:
    lookup, model_ids = _model_maps(config)
    display_by_id = {row["model_id"]: row["model_display"] for row in lookup.values()}
    conditions = [str(value) for value in config["design"]["conditions"]]
    definitions = [
        (
            "controller",
            controller,
            "controller_id",
            [(str(row["id"]), str(row["display"])) for row in config["design"]["controllers"]],
        ),
        (
            "family",
            family,
            "family_id",
            [("reward", "Reward-driven"), ("history", "History-driven")],
        ),
    ]
    summary_rows: list[dict[str, Any]] = []
    contrast_rows: list[dict[str, Any]] = []
    arrays: dict[str, np.ndarray] = {}
    for component_type, frame, component_column, components in definitions:
        for metric, unit in (
            ("effective_mean_abs_logit", "Stage-1 logit units"),
            ("within_session_share", "proportion"),
        ):
            for component_id, component_display in components:
                cell_estimates: dict[tuple[str, str], float] = {}
                cell_draws: dict[tuple[str, str], np.ndarray] = {}
                independent = not (component_type == "family" and component_id == "history")
                for condition in conditions:
                    per_model_draws = []
                    for model_id in model_ids:
                        values = (
                            frame.loc[
                                (frame["model_id"] == model_id)
                                & (frame["condition"] == condition)
                                & (frame[component_column] == component_id)
                            ]
                            .sort_values("global_session_index")[metric]
                            .to_numpy(dtype=float)
                        )
                        draws = values[draw_indices].mean(axis=1)
                        estimate = float(values.mean())
                        cell_estimates[(model_id, condition)] = estimate
                        cell_draws[(model_id, condition)] = draws
                        per_model_draws.append(draws)
                        row_id = (
                            f"control_summary__{component_type}__{component_id}__{metric}__"
                            f"{model_id}__{condition}"
                        )
                        arrays[row_id] = draws
                        summary_rows.append(
                            _summary_record(
                                row_id,
                                {
                                    "component_type": component_type,
                                    "component_id": component_id,
                                    "component_display": component_display,
                                    "metric": metric,
                                    "unit": unit,
                                    "scope": "model",
                                    "model_id": model_id,
                                    "model_display": display_by_id[model_id],
                                    "condition": condition,
                                    "condition_display": "CoT" if condition == "cot" else "No-CoT",
                                    "independent_comparison": independent,
                                },
                                estimate,
                                draws,
                                config,
                            )
                        )
                    equal_draws = np.mean(np.stack(per_model_draws, axis=1), axis=1)
                    equal_estimate = float(
                        np.mean([cell_estimates[(model_id, condition)] for model_id in model_ids])
                    )
                    row_id = (
                        f"control_summary__{component_type}__{component_id}__{metric}__"
                        f"equal_model__{condition}"
                    )
                    arrays[row_id] = equal_draws
                    summary_rows.append(
                        _summary_record(
                            row_id,
                            {
                                "component_type": component_type,
                                "component_id": component_id,
                                "component_display": component_display,
                                "metric": metric,
                                "unit": unit,
                                "scope": "equal_model",
                                "model_id": "equal_model",
                                "model_display": "Equal-model mean",
                                "condition": condition,
                                "condition_display": "CoT" if condition == "cot" else "No-CoT",
                                "independent_comparison": independent,
                            },
                            equal_estimate,
                            equal_draws,
                            config,
                        )
                    )
                model_contrasts = []
                for model_id in model_ids:
                    contrast_draws = cell_draws[(model_id, "cot")] - cell_draws[(model_id, "nocot")]
                    contrast_estimate = cell_estimates[(model_id, "cot")] - cell_estimates[
                        (model_id, "nocot")
                    ]
                    model_contrasts.append(contrast_draws)
                    row_id = (
                        f"control_contrast__{component_type}__{component_id}__{metric}__{model_id}"
                    )
                    arrays[row_id] = contrast_draws
                    contrast_rows.append(
                        _summary_record(
                            row_id,
                            {
                                "component_type": component_type,
                                "component_id": component_id,
                                "component_display": component_display,
                                "metric": metric,
                                "unit": unit,
                                "scope": "model",
                                "model_id": model_id,
                                "model_display": display_by_id[model_id],
                                "contrast": "cot_minus_nocot",
                                "contrast_display": "CoT minus No-CoT",
                                "independent_comparison": independent,
                            },
                            contrast_estimate,
                            contrast_draws,
                            config,
                        )
                    )
                equal_draws = np.mean(np.stack(model_contrasts, axis=1), axis=1)
                equal_estimate = float(
                    np.mean(
                        [
                            cell_estimates[(model_id, "cot")]
                            - cell_estimates[(model_id, "nocot")]
                            for model_id in model_ids
                        ]
                    )
                )
                row_id = (
                    f"control_contrast__{component_type}__{component_id}__{metric}__equal_model"
                )
                arrays[row_id] = equal_draws
                contrast_rows.append(
                    _summary_record(
                        row_id,
                        {
                            "component_type": component_type,
                            "component_id": component_id,
                            "component_display": component_display,
                            "metric": metric,
                            "unit": unit,
                            "scope": "equal_model",
                            "model_id": "equal_model",
                            "model_display": "Equal-model mean",
                            "contrast": "cot_minus_nocot",
                            "contrast_display": "CoT minus No-CoT",
                            "independent_comparison": independent,
                        },
                        equal_estimate,
                        equal_draws,
                        config,
                    )
                )
    return pd.DataFrame(summary_rows), pd.DataFrame(contrast_rows), arrays


def _independent_planning_summaries(
    planning: pd.DataFrame,
    config: dict[str, Any],
    draw_indices: np.ndarray,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    lookup, model_ids = _model_maps(config)
    display_by_id = {row["model_id"]: row["model_display"] for row in lookup.values()}
    conditions = [str(value) for value in config["design"]["conditions"]]
    rows: list[dict[str, Any]] = []
    arrays: dict[str, np.ndarray] = {}
    estimates: dict[tuple[str, str], float] = {}
    draws_by_cell: dict[tuple[str, str], np.ndarray] = {}
    for condition in conditions:
        condition_draws = []
        for model_id in model_ids:
            cell = planning.loc[
                (planning["model_id"] == model_id) & (planning["condition"] == condition)
            ].sort_values("global_session_index")
            numerator = cell["delta_stage1_ll_mbr"].to_numpy(dtype=float)
            denominator = cell["n_trials"].to_numpy(dtype=float)
            draws = numerator[draw_indices].sum(axis=1) / denominator[draw_indices].sum(axis=1)
            estimate = float(numerator.sum() / denominator.sum())
            estimates[(model_id, condition)] = estimate
            draws_by_cell[(model_id, condition)] = draws
            condition_draws.append(draws)
            row_id = f"planning_summary__{model_id}__{condition}"
            arrays[row_id] = draws
            rows.append(
                _summary_record(
                    row_id,
                    {
                        "estimand": "delta_cvll_mbr_stage1_per_trial",
                        "unit": "natural-log nats per valid Stage-1 trial",
                        "scope": "model_condition",
                        "model_id": model_id,
                        "model_display": display_by_id[model_id],
                        "condition": condition,
                        "condition_display": "CoT" if condition == "cot" else "No-CoT",
                        "contrast": "none",
                    },
                    estimate,
                    draws,
                    config,
                )
            )
        equal_draws = np.mean(np.stack(condition_draws, axis=1), axis=1)
        row_id = f"planning_summary__equal_model__{condition}"
        arrays[row_id] = equal_draws
        rows.append(
            _summary_record(
                row_id,
                {
                    "estimand": "delta_cvll_mbr_stage1_per_trial",
                    "unit": "natural-log nats per valid Stage-1 trial",
                    "scope": "equal_model_condition",
                    "model_id": "equal_model",
                    "model_display": "Equal-model mean",
                    "condition": condition,
                    "condition_display": "CoT" if condition == "cot" else "No-CoT",
                    "contrast": "none",
                },
                float(np.mean([estimates[(model_id, condition)] for model_id in model_ids])),
                equal_draws,
                config,
            )
        )
    model_contrasts = []
    for model_id in model_ids:
        draws = draws_by_cell[(model_id, "cot")] - draws_by_cell[(model_id, "nocot")]
        estimate = estimates[(model_id, "cot")] - estimates[(model_id, "nocot")]
        model_contrasts.append(draws)
        row_id = f"planning_contrast__{model_id}__cot_minus_nocot"
        arrays[row_id] = draws
        rows.append(
            _summary_record(
                row_id,
                {
                    "estimand": "delta_cvll_mbr_stage1_per_trial",
                    "unit": "natural-log nats per valid Stage-1 trial",
                    "scope": "model_contrast",
                    "model_id": model_id,
                    "model_display": display_by_id[model_id],
                    "condition": "contrast",
                    "condition_display": "CoT minus No-CoT",
                    "contrast": "cot_minus_nocot",
                },
                estimate,
                draws,
                config,
            )
        )
    equal_draws = np.mean(np.stack(model_contrasts, axis=1), axis=1)
    row_id = "planning_contrast__equal_model__cot_minus_nocot"
    arrays[row_id] = equal_draws
    rows.append(
        _summary_record(
            row_id,
            {
                "estimand": "delta_cvll_mbr_stage1_per_trial",
                "unit": "natural-log nats per valid Stage-1 trial",
                "scope": "equal_model_contrast",
                "model_id": "equal_model",
                "model_display": "Equal-model mean",
                "condition": "contrast",
                "condition_display": "CoT minus No-CoT",
                "contrast": "cot_minus_nocot",
            },
            float(
                np.mean(
                    [
                        estimates[(model_id, "cot")] - estimates[(model_id, "nocot")]
                        for model_id in model_ids
                    ]
                )
            ),
            equal_draws,
            config,
        )
    )
    return pd.DataFrame(rows), arrays


def _assert_frame_equal(expected: pd.DataFrame, observed: pd.DataFrame, *, name: str, atol: float) -> float:
    if list(expected.columns) != list(observed.columns):
        raise AssertionError(f"{name} columns differ")
    if len(expected) != len(observed):
        raise AssertionError(f"{name} row count differs")
    max_delta = 0.0
    for column in expected.columns:
        left = expected[column]
        right = observed[column]
        if pd.api.types.is_numeric_dtype(left) and pd.api.types.is_numeric_dtype(right):
            delta = np.max(np.abs(left.to_numpy(dtype=float) - right.to_numpy(dtype=float)))
            max_delta = max(max_delta, float(delta))
            if not np.allclose(left, right, rtol=0.0, atol=atol, equal_nan=True):
                raise AssertionError(f"{name} numeric mismatch in {column}: {delta}")
        elif left.astype(str).tolist() != right.astype(str).tolist():
            raise AssertionError(f"{name} text mismatch in {column}")
    return max_delta


def _upstream_crosscheck(
    upstream: pd.DataFrame,
    planning_summary: pd.DataFrame,
    control_contrasts: pd.DataFrame,
    config: dict[str, Any],
) -> tuple[int, float]:
    raw_lookup, _ = _model_maps(config)
    max_delta = 0.0
    checked = 0
    for record in upstream.to_dict(orient="records"):
        name = str(record["name"])
        target: pd.Series
        if name == "delta_cvll_mbr_cot_minus_nocot__four_model_mean":
            target = planning_summary.loc[
                planning_summary["row_id"]
                == "planning_contrast__equal_model__cot_minus_nocot"
            ].iloc[0]
        elif name.startswith("delta_cvll_mbr__"):
            remainder = name.removeprefix("delta_cvll_mbr__")
            raw_model, condition = remainder.rsplit("__", maxsplit=1)
            model_id = raw_lookup[raw_model]["model_id"]
            target = planning_summary.loc[
                planning_summary["row_id"] == f"planning_summary__{model_id}__{condition}"
            ].iloc[0]
        elif name.startswith("delta_cvll_mbr_cot_minus_nocot__"):
            raw_model = name.removeprefix("delta_cvll_mbr_cot_minus_nocot__")
            model_id = raw_lookup[raw_model]["model_id"]
            target = planning_summary.loc[
                planning_summary["row_id"]
                == f"planning_contrast__{model_id}__cot_minus_nocot"
            ].iloc[0]
        elif name.startswith("effective_mbr_cot_minus_nocot__"):
            raw_model = name.removeprefix("effective_mbr_cot_minus_nocot__")
            model_id = raw_lookup[raw_model]["model_id"]
            target = control_contrasts.loc[
                control_contrasts["row_id"]
                == f"control_contrast__controller__mbr__effective_mean_abs_logit__{model_id}"
            ].iloc[0]
        else:
            raise AssertionError(f"Unrecognized upstream estimand: {name}")
        for upstream_column, target_column in (
            ("estimate", "estimate"),
            ("ci_lower", "ci_lower"),
            ("ci_upper", "ci_upper"),
        ):
            delta = abs(float(record[upstream_column]) - float(target[target_column]))
            max_delta = max(max_delta, delta)
        checked += 1
    tolerance = float(config["numerics"]["upstream_csv_tolerance"])
    if max_delta > tolerance:
        raise AssertionError(f"Upstream aggregate mismatch: {max_delta} > {tolerance}")
    return checked, max_delta


def _write_checksums(output: Path) -> dict[str, str]:
    destination = output / "checksums.sha256"
    rows: list[str] = []
    digests: dict[str, str] = {}
    for path in sorted(item for item in output.iterdir() if item.is_file() and item != destination):
        digest = _sha256(path)
        digests[path.name] = digest
        rows.append(f"{digest}  {path.name}")
    destination.write_text("\n".join(rows) + "\n")
    return digests


def _expected_panel_index() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "panel": "2b",
                "evidence_role": "absolute_controller_influence",
                "session_file": "figure2_controller_session_long.csv",
                "summary_file": "figure2_controller_summary.csv",
                "contrast_file": "figure2_controller_contrasts.csv",
                "required_filter": "component_type=controller; metric=effective_mean_abs_logit",
                "primary_comparison": "cot_minus_nocot within matched clusters",
            },
            {
                "panel": "2c",
                "evidence_role": "controller_composition",
                "session_file": "figure2_controller_session_long.csv",
                "summary_file": "figure2_controller_summary.csv",
                "contrast_file": "figure2_controller_contrasts.csv",
                "required_filter": "component_type=controller; metric=within_session_share",
                "primary_comparison": "cot_minus_nocot reward-family share",
            },
            {
                "panel": "2c",
                "evidence_role": "reward_history_family_composition",
                "session_file": "figure2_family_session_long.csv",
                "summary_file": "figure2_controller_summary.csv",
                "contrast_file": "figure2_controller_contrasts.csv",
                "required_filter": "component_type=family; metric=within_session_share",
                "primary_comparison": "reward family is primary; history is compositional complement",
            },
            {
                "panel": "2d",
                "evidence_role": "unique_planning_prediction",
                "session_file": "figure2_planning_session.csv",
                "summary_file": "figure2_planning_summary.csv",
                "contrast_file": "figure2_planning_summary.csv",
                "required_filter": "estimand=delta_cvll_mbr_stage1_per_trial",
                "primary_comparison": "refitted full minus no-MBr and matched CoT minus No-CoT",
            },
        ]
    )


def _audit_dictionary(output: Path, frames: dict[str, pd.DataFrame]) -> tuple[int, int]:
    dictionary = pd.read_csv(output / "figure2_data_dictionary.csv")
    expected_pairs = {
        (filename, column) for filename, frame in frames.items() for column in frame.columns
    }
    observed_pairs = set(zip(dictionary["file"], dictionary["column"]))
    if observed_pairs != expected_pairs or dictionary.duplicated(["file", "column"]).any():
        raise AssertionError("Figure 2 data dictionary does not cover every source-data column once")
    required = {"file", "column", "pandas_dtype", "unit", "description"}
    if set(dictionary.columns) != required:
        raise AssertionError("Figure 2 data-dictionary schema differs")
    if dictionary[["unit", "description"]].isna().any().any():
        raise AssertionError("Figure 2 data dictionary contains blank semantics")
    panel_index = pd.read_csv(output / "figure2_panel_index.csv")
    expected_index = _expected_panel_index()
    _assert_frame_equal(expected_index, panel_index, name="panel_index", atol=0.0)
    referenced = set(panel_index["session_file"]) | set(panel_index["summary_file"]) | set(
        panel_index["contrast_file"]
    )
    if not referenced.issubset(set(frames)):
        raise AssertionError("Panel index references an unknown Figure 2 table")
    return len(dictionary), len(panel_index)


def audit_figure2_source_data(
    config_path: str | Path,
    input_root: str | Path,
    output_directory: str | Path,
    *,
    repo_root: str | Path,
) -> dict[str, Any]:
    """Independently recompute and validate a complete Figure 2 package."""

    config_path = Path(config_path)
    config = yaml.safe_load(config_path.read_text())
    input_path = Path(input_root)
    output = Path(output_directory)
    if not output.is_dir():
        raise FileNotFoundError(f"Figure 2 output directory does not exist: {output}")
    for forbidden in ("figure2_validation.json", "checksums.sha256", "_SUCCESS"):
        if (output / forbidden).exists():
            raise FileExistsError(f"Refusing to overwrite existing audit file: {forbidden}")
    verified_inputs = _verify_inputs(config, input_path)
    expected_controller, expected_family, expected_planning, upstream = _independent_session_tables(
        config, input_path
    )
    draw_indices, weights = _draw_indices(config)
    expected_control_summary, expected_control_contrasts, control_arrays = (
        _independent_control_summaries(expected_controller, expected_family, config, draw_indices)
    )
    expected_planning_summary, planning_arrays = _independent_planning_summaries(
        expected_planning, config, draw_indices
    )
    comparisons = (
        (expected_controller, pd.read_csv(output / "figure2_controller_session_long.csv"), "controller_session"),
        (expected_family, pd.read_csv(output / "figure2_family_session_long.csv"), "family_session"),
        (expected_control_summary, pd.read_csv(output / "figure2_controller_summary.csv"), "controller_summary"),
        (expected_control_contrasts, pd.read_csv(output / "figure2_controller_contrasts.csv"), "controller_contrasts"),
        (expected_planning, pd.read_csv(output / "figure2_planning_session.csv"), "planning_session"),
        (expected_planning_summary, pd.read_csv(output / "figure2_planning_summary.csv"), "planning_summary"),
    )
    tolerance = float(config["numerics"]["absolute_tolerance"])
    frame_deltas = {
        name: _assert_frame_equal(expected, observed, name=name, atol=tolerance)
        for expected, observed, name in comparisons
    }
    observed_frames = {
        "figure2_controller_session_long.csv": comparisons[0][1],
        "figure2_family_session_long.csv": comparisons[1][1],
        "figure2_controller_summary.csv": comparisons[2][1],
        "figure2_controller_contrasts.csv": comparisons[3][1],
        "figure2_planning_session.csv": comparisons[4][1],
        "figure2_planning_summary.csv": comparisons[5][1],
    }
    dictionary_rows, panel_index_rows = _audit_dictionary(output, observed_frames)
    expected_arrays = {
        "cluster_bootstrap_weights": weights,
        **control_arrays,
        **planning_arrays,
    }
    array_delta = 0.0
    with np.load(output / "figure2_bootstrap_draws.npz") as archive:
        if set(archive.files) != set(expected_arrays):
            raise AssertionError("Bootstrap archive keys differ from independently expected keys")
        for name, expected in expected_arrays.items():
            observed = np.asarray(archive[name])
            delta = float(np.max(np.abs(observed.astype(float) - np.asarray(expected).astype(float))))
            array_delta = max(array_delta, delta)
            if not np.allclose(observed, expected, rtol=0.0, atol=tolerance):
                raise AssertionError(f"Bootstrap draw mismatch for {name}: {delta}")
    observed_planning_summary = pd.read_csv(output / "figure2_planning_summary.csv")
    observed_control_contrasts = pd.read_csv(output / "figure2_controller_contrasts.csv")
    upstream_rows, upstream_delta = _upstream_crosscheck(
        upstream, observed_planning_summary, observed_control_contrasts, config
    )
    metadata = json.loads((output / "figure2_metadata.json").read_text())
    if metadata["source_checksums"] != verified_inputs:
        raise AssertionError("Metadata source checksums differ from independent verification")
    expected_counts = {
        "controller_session_rows": 1600,
        "family_session_rows": 800,
        "controller_summary_rows": 120,
        "controller_contrast_rows": 60,
        "planning_session_rows": 400,
        "planning_summary_rows": 15,
        "data_dictionary_rows": dictionary_rows,
        "panel_index_rows": panel_index_rows,
    }
    for name, expected in expected_counts.items():
        if int(metadata["counts"][name]) != expected:
            raise AssertionError(f"Metadata count mismatch for {name}")
    validation = {
        "schema_version": 1,
        "issue": int(config["issue"]),
        "figure": int(config["figure"]),
        "status": "pass",
        "auditor_git_commit": _git_commit(Path(repo_root)),
        "independence": "does_not_import_production_figure2_builder",
        "input_checksums_verified": True,
        "matched_design": {
            "models": 4,
            "conditions": 2,
            "clusters": 50,
            "controller_session_rows": len(expected_controller),
            "family_session_rows": len(expected_family),
            "planning_session_rows": len(expected_planning),
        },
        "bootstrap": config["bootstrap"],
        "checks": {
            "session_tables_recomputed": True,
            "summary_tables_recomputed": True,
            "bootstrap_draws_recomputed": True,
            "upstream_registered_summaries_reproduced": True,
            "controller_share_sums": True,
            "family_share_sums": True,
            "planning_delta_reconstructed": True,
            "full_and_no_mbr_selected_k_retained": True,
            "data_dictionary_complete": True,
            "panel_index_valid": True,
        },
        "maximum_absolute_differences": {
            **frame_deltas,
            "bootstrap_draws": array_delta,
            "upstream_summary": upstream_delta,
        },
        "upstream_summary_rows_checked": upstream_rows,
        "paper_facing": False,
        "upstream_validation_dependency": "Issue #6",
    }
    (output / "figure2_validation.json").write_text(
        json.dumps(validation, indent=2, sort_keys=True) + "\n"
    )
    (output / "_SUCCESS").write_text("complete\n")
    digests = _write_checksums(output)
    validation["output_checksums"] = digests
    return validation
