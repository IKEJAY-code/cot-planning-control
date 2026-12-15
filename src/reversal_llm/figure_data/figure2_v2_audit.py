"""Independent computational audit for Issue #23 Figure 2 source data.

This module deliberately does not import the production Figure 2 v2 builder.
It reconstructs session-level behavior and OOF controller quantities from the
registered inputs, and independently checks every new bootstrap result.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from reversal_llm.model_v2.data import load_trial_dataset


SCIENTIFIC_FILES = {
    "figure2v2_stay_session.csv",
    "figure2v2_stay_metrics.csv",
    "figure2v2_stay_summary.csv",
    "figure2v2_stay_contrasts.csv",
    "figure2v2_decomposition_session.csv",
    "figure2v2_decomposition_summary.csv",
    "figure2v2_decomposition_contrasts.csv",
    "figure2v2_planning_session.csv",
    "figure2v2_planning_summary.csv",
    "figure2v2_data_dictionary.csv",
    "figure2v2_panel_index.csv",
    "figure2v2_bootstrap_draws.npz",
    "figure2v2_metadata.json",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _weights(seed: int, replicates: int, sessions: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    sampled = rng.integers(0, sessions, size=(replicates, sessions))
    weights = np.zeros((replicates, sessions), dtype=np.int16)
    np.add.at(
        weights,
        (np.repeat(np.arange(replicates), sessions), sampled.ravel()),
        1,
    )
    return weights


def _draw_mean(weights: np.ndarray, values: np.ndarray) -> np.ndarray:
    return weights @ np.asarray(values, dtype=float) / weights.sum(axis=1)


def _centered_p(values: np.ndarray, weights: np.ndarray) -> float:
    observed = float(np.mean(values))
    centered = np.asarray(values, dtype=float) - observed
    null = _draw_mean(weights, centered)
    return float((np.count_nonzero(np.abs(null) >= abs(observed)) + 1) / (len(null) + 1))


def _holm(values: list[float]) -> list[float]:
    order = np.argsort(values)
    result = np.empty(len(values), dtype=float)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (len(values) - rank) * float(values[index]))
        result[index] = min(1.0, running)
    return result.tolist()


def _assert_close(observed: Any, expected: Any, *, name: str, atol: float = 1e-12) -> float:
    left = np.asarray(observed, dtype=float)
    right = np.asarray(expected, dtype=float)
    if left.shape != right.shape:
        raise ValueError(f"{name} shape mismatch: {left.shape} != {right.shape}")
    difference = float(np.max(np.abs(left - right))) if left.size else 0.0
    if not np.allclose(left, right, rtol=0.0, atol=atol, equal_nan=True):
        raise ValueError(f"{name} differs; maximum absolute error {difference}")
    return difference


def _audit_checksums(output: Path) -> None:
    rows: dict[str, str] = {}
    for line in (output / "checksums.sha256").read_text().splitlines():
        digest, filename = line.split("  ", maxsplit=1)
        rows[filename] = digest
    if set(rows) != SCIENTIFIC_FILES:
        raise ValueError("Scientific checksum file set does not match the frozen contract")
    for filename, expected in rows.items():
        if _sha256(output / filename) != expected:
            raise ValueError(f"Output checksum mismatch: {filename}")


def _audit_stay_raw(
    raw: dict[str, Any], artifact_root: Path, observed: pd.DataFrame
) -> float:
    baseline = artifact_root / str(raw["sources"]["baseline"]["behavior_relative_path"])
    indexed = observed.set_index(
        ["model_id", "condition", "global_session_index", "previous_trial_type"]
    )
    max_error = 0.0
    cells = (
        ("common_reward", True, 1),
        ("rare_reward", False, 1),
        ("common_omission", True, 0),
        ("rare_omission", False, 0),
    )
    checked = 0
    for model in raw["design"]["models"]:
        for condition in raw["design"]["conditions"]:
            data = load_trial_dataset(
                baseline / condition / str(model["behavior_file"]),
                expected_model=str(model["raw_id"]),
                expected_condition=str(condition),
                expected_sessions=int(raw["design"]["sessions_per_cell"]),
                expected_trials=int(raw["design"]["trials_per_session"]),
            )
            stay = data.a1[:, 1:] == data.a1[:, :-1]
            common = data.transition_common[:, :-1]
            reward = data.reward[:, :-1]
            for row, session_id in enumerate(data.global_session_index):
                total = 0
                for type_id, is_common, outcome in cells:
                    mask = (common[row] == is_common) & (reward[row] == outcome)
                    n_trials = int(mask.sum())
                    n_stay = int(stay[row, mask].sum())
                    total += n_trials
                    record = indexed.loc[(str(model["id"]), condition, int(session_id), type_id)]
                    if int(record.n_trials) != n_trials or int(record.n_stay) != n_stay:
                        raise ValueError("Raw stay counts do not reproduce")
                    max_error = max(
                        max_error,
                        abs(float(record.stay_probability) - n_stay / n_trials),
                    )
                    if int(record.environment_seed) != int(data.environment_seed[row]):
                        raise ValueError("Stay-table environment seed mismatch")
                    checked += 1
                if total != int(raw["design"]["stay_trials_per_session"]):
                    raise ValueError("Previous-trial cells do not partition trials 2..250")
    if checked != len(observed):
        raise ValueError(f"Stay row coverage mismatch: {checked} != {len(observed)}")
    return max_error


def _audit_decomposition_raw(
    raw: dict[str, Any], artifact_root: Path, observed: pd.DataFrame
) -> float:
    root = artifact_root / str(raw["sources"]["model_v2"]["run_relative_path"])
    model_map = {str(row["raw_id"]): str(row["id"]) for row in raw["design"]["models"]}
    controller_map = {
        str(row["id"]): int(row["target_index"])
        for row in raw["design"]["controllers"]
    }
    indexed = observed.set_index(
        ["model_id", "condition", "global_session_index", "controller_id"]
    )
    max_error = 0.0
    checked = 0
    seen: set[tuple[str, str, int]] = set()
    for path in sorted(root.glob("cells/*/outer_*/full/K*/outer_refit/activation_targets_test.npz")):
        fit = json.loads(path.with_name("fit_summary.json").read_text())
        model_id = model_map[str(fit["model"])]
        condition = str(fit["condition"])
        outer_fold = int(path.parts[-5].removeprefix("outer_"))
        with np.load(path, allow_pickle=False) as target:
            sessions = target["global_session_index"][:, 0].astype(int)
            seeds = target["environment_seed"][:, 0].astype(int)
            advice = target["advice1_scaled"].astype(float)
            effective = target["effective_contribution1"].astype(float)
        for source_row, session_id in enumerate(sessions):
            session_key = (model_id, condition, int(session_id))
            if session_key in seen:
                raise ValueError(f"Duplicate OOF target session: {session_key}")
            seen.add(session_key)
            for controller_id, target_index in controller_map.items():
                a = float(np.mean(np.abs(advice[source_row, :, target_index])))
                e = float(np.mean(np.abs(effective[source_row, :, target_index])))
                g = e / a
                row = indexed.loc[(*session_key, controller_id)]
                max_error = max(
                    max_error,
                    _assert_close(
                        row[["advice_strength", "advice_weighted_gain", "realized_influence"]],
                        [a, g, e],
                        name=f"OOF decomposition {session_key}/{controller_id}",
                    ),
                )
                if int(row.environment_seed) != int(seeds[source_row]):
                    raise ValueError("Decomposition environment seed mismatch")
                if int(row.outer_fold) != outer_fold or int(row.selected_k) != int(fit["k"]):
                    raise ValueError("Decomposition fold or selected-K mismatch")
                checked += 1
    if checked != len(observed) or len(seen) != len(raw["design"]["models"]) * 2 * 50:
        raise ValueError("Incomplete OOF decomposition coverage")
    return max_error


def _load_draws(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        return {name: archive[name] for name in archive.files}


def _audit_summary_rows(
    summary: pd.DataFrame,
    source: pd.DataFrame,
    draws: dict[str, np.ndarray],
    weights: np.ndarray,
    *,
    kind: str,
) -> float:
    errors: list[float] = []
    for row in summary.itertuples(index=False):
        if kind == "stay":
            subset = source[source.previous_trial_type == row.previous_trial_type]
            value_column = "stay_probability"
        else:
            subset = source[source.controller_id == row.controller_id]
            value_column = row.metric
        if row.scope == "model":
            subset = subset[subset.model_id == row.model_id]
            matrix = subset.pivot(
                index="global_session_index", columns="condition", values=value_column
            )
            values = matrix[row.condition].to_numpy()
        else:
            matrix = subset.pivot(
                index="global_session_index", columns=["model_id", "condition"], values=value_column
            )
            values = matrix.xs(row.condition, axis=1, level="condition").mean(axis=1).to_numpy()
        expected_draws = _draw_mean(weights, values)
        observed_draws = draws[row.row_id]
        errors.append(_assert_close(observed_draws, expected_draws, name=row.row_id))
        expected = [values.mean(), *np.percentile(expected_draws, [2.5, 97.5])]
        errors.append(
            _assert_close(
                [row.estimate, row.ci_lower, row.ci_upper], expected, name=f"summary {row.row_id}"
            )
        )
    return max(errors, default=0.0)


def _stay_metric_values(metrics: pd.DataFrame, row: Any) -> np.ndarray:
    subset = metrics
    if row.scope == "model":
        subset = subset[subset.model_id == row.model_id]
        matrix = subset.pivot(
            index="global_session_index", columns="condition", values=row.estimand
        )
        return (matrix["cot"] - matrix["nocot"]).to_numpy()
    matrix = subset.pivot(
        index="global_session_index", columns=["model_id", "condition"], values=row.estimand
    )
    cot = matrix.xs("cot", axis=1, level="condition")
    nocot = matrix.xs("nocot", axis=1, level="condition")
    return (cot - nocot).mean(axis=1).to_numpy()


def _audit_stay_contrasts(
    contrasts: pd.DataFrame,
    stay: pd.DataFrame,
    metrics: pd.DataFrame,
    draws: dict[str, np.ndarray],
    weights: np.ndarray,
) -> float:
    errors: list[float] = []
    raw_p: dict[tuple[str, str], float] = {}
    for row in contrasts.itertuples(index=False):
        if row.contrast_family == "four_previous_trial_types":
            subset = stay[stay.previous_trial_type == row.previous_trial_type]
            if row.scope == "model":
                subset = subset[subset.model_id == row.model_id]
                matrix = subset.pivot(
                    index="global_session_index", columns="condition", values="stay_probability"
                )
                values = (matrix["cot"] - matrix["nocot"]).to_numpy()
            else:
                matrix = subset.pivot(
                    index="global_session_index",
                    columns=["model_id", "condition"],
                    values="stay_probability",
                )
                values = (
                    matrix.xs("cot", axis=1, level="condition")
                    - matrix.xs("nocot", axis=1, level="condition")
                ).mean(axis=1).to_numpy()
            raw_p[(row.model_id, row.previous_trial_type)] = _centered_p(values, weights)
        else:
            values = _stay_metric_values(metrics, row)
        expected_draws = _draw_mean(weights, values)
        errors.append(_assert_close(draws[row.row_id], expected_draws, name=row.row_id))
        expected = [values.mean(), *np.percentile(expected_draws, [2.5, 97.5])]
        errors.append(_assert_close([row.estimate, row.ci_lower, row.ci_upper], expected, name=row.row_id))
        errors.append(_assert_close(row.p_value_raw, _centered_p(values, weights), name=f"P {row.row_id}"))
    order = ["common_reward", "rare_reward", "common_omission", "rare_omission"]
    for model_id in contrasts.model_id.unique():
        adjusted = _holm([raw_p[(model_id, cell)] for cell in order])
        rows = contrasts[
            (contrasts.model_id == model_id)
            & (contrasts.contrast_family == "four_previous_trial_types")
        ].set_index("previous_trial_type")
        errors.append(
            _assert_close(
                rows.loc[order, "p_value_adjusted"], adjusted, name=f"Holm {model_id}"
            )
        )
    return max(errors, default=0.0)


def _audit_decomposition_contrasts(
    contrasts: pd.DataFrame,
    source: pd.DataFrame,
    draws: dict[str, np.ndarray],
    weights: np.ndarray,
) -> float:
    errors: list[float] = []
    for row in contrasts.itertuples(index=False):
        metric = (
            "realized_influence"
            if row.metric
            in {
                "delta_realized_influence_difference",
                "cot_realized_influence_difference",
            }
            else row.metric
        )
        matrix = source.pivot(
            index="global_session_index",
            columns=["model_id", "condition", "controller_id"],
            values=metric,
        )
        models = sorted(source.model_id.unique()) if row.scope == "equal_model" else [row.model_id]
        if row.metric == "delta_realized_influence_difference":
            values = np.mean(
                [
                    (matrix[(model, "cot", "mfr")] - matrix[(model, "nocot", "mfr")])
                    - (matrix[(model, "cot", "mbr")] - matrix[(model, "nocot", "mbr")])
                    for model in models
                ],
                axis=0,
            )
        elif row.metric == "cot_realized_influence_difference":
            comparator = str(row.controller_id).removeprefix("mbr_minus_")
            values = np.mean(
                [
                    matrix[(model, "cot", "mbr")]
                    - matrix[(model, "cot", comparator)]
                    for model in models
                ],
                axis=0,
            )
        else:
            values = np.mean(
                [
                    matrix[(model, "cot", row.controller_id)]
                    - matrix[(model, "nocot", row.controller_id)]
                    for model in models
                ],
                axis=0,
            )
        expected_draws = _draw_mean(weights, values)
        errors.append(_assert_close(draws[row.row_id], expected_draws, name=row.row_id))
        expected = [np.mean(values), *np.percentile(expected_draws, [2.5, 97.5])]
        errors.append(_assert_close([row.estimate, row.ci_lower, row.ci_upper], expected, name=row.row_id))
    return max(errors, default=0.0)


def audit_figure2_v2_source_data(
    *, config_path: str | Path, artifact_root: str | Path, output_dir: str | Path
) -> dict[str, Any]:
    config_path = Path(config_path)
    artifact_root = Path(artifact_root)
    output = Path(output_dir)
    if (output / "_SUCCESS").exists() or (output / "figure2v2_validation.json").exists():
        raise FileExistsError("Refusing to overwrite an already audited source-data package")
    raw = yaml.safe_load(config_path.read_text())
    _audit_checksums(output)
    metadata = json.loads((output / "figure2v2_metadata.json").read_text())
    if metadata["config_sha256"] != _sha256(config_path):
        raise ValueError("Builder metadata does not match the audited configuration")

    stay = pd.read_csv(output / "figure2v2_stay_session.csv")
    stay_metrics = pd.read_csv(output / "figure2v2_stay_metrics.csv")
    stay_summary = pd.read_csv(output / "figure2v2_stay_summary.csv")
    stay_contrasts = pd.read_csv(output / "figure2v2_stay_contrasts.csv")
    decomp = pd.read_csv(output / "figure2v2_decomposition_session.csv")
    decomp_summary = pd.read_csv(output / "figure2v2_decomposition_summary.csv")
    decomp_contrasts = pd.read_csv(output / "figure2v2_decomposition_contrasts.csv")
    draws = _load_draws(output / "figure2v2_bootstrap_draws.npz")
    weights = _weights(
        int(raw["bootstrap"]["seed"]),
        int(raw["bootstrap"]["replicates"]),
        int(raw["design"]["sessions_per_cell"]),
    )
    errors = {
        "stay_raw": _audit_stay_raw(raw, artifact_root, stay),
        "decomposition_raw": _audit_decomposition_raw(raw, artifact_root, decomp),
        "bootstrap_weights": _assert_close(
            draws["cluster_bootstrap_weights"], weights, name="bootstrap weights", atol=0.0
        ),
        "stay_summaries": _audit_summary_rows(
            stay_summary, stay, draws, weights, kind="stay"
        ),
        "stay_contrasts": _audit_stay_contrasts(
            stay_contrasts, stay, stay_metrics, draws, weights
        ),
        "decomposition_summaries": _audit_summary_rows(
            decomp_summary, decomp, draws, weights, kind="decomposition"
        ),
        "decomposition_contrasts": _audit_decomposition_contrasts(
            decomp_contrasts, decomp, draws, weights
        ),
    }
    identity_error = float(
        np.max(
            np.abs(
                decomp.advice_strength * decomp.advice_weighted_gain
                - decomp.realized_influence
            )
        )
    )
    if identity_error > float(raw["numerics"]["identity_tolerance"]):
        raise ValueError("E=A*G identity failed independent audit")

    planning = raw["sources"]["planning"]
    planning_root = artifact_root / str(planning["run_relative_path"])
    for key in ("session", "summary"):
        copied = output / f"figure2v2_planning_{key}.csv"
        source = planning_root / str(planning[f"{key}_file"])
        if _sha256(copied) != _sha256(source) or _sha256(source) != str(planning[f"{key}_sha256"]):
            raise ValueError(f"Planning {key} table is not the registered byte-identical source")

    dictionary = pd.read_csv(output / "figure2v2_data_dictionary.csv")
    expected_pairs: set[tuple[str, str]] = set()
    for filename in sorted(SCIENTIFIC_FILES):
        if filename.endswith(".csv") and "dictionary" not in filename and "panel_index" not in filename:
            for column in pd.read_csv(output / filename, nrows=0).columns:
                expected_pairs.add((filename, column))
    observed_pairs = set(zip(dictionary.file, dictionary.column, strict=True))
    if observed_pairs != expected_pairs or dictionary.duplicated(["file", "column"]).any():
        raise ValueError("Data dictionary does not cover every table column exactly once")
    panel_index = pd.read_csv(output / "figure2v2_panel_index.csv")
    if set(panel_index.panel) != {"2a", "2b", "2c"}:
        raise ValueError("Panel index is incomplete")

    validation = {
        "status": "pass",
        "issue": 23,
        "independent_auditor_imports_production_builder": False,
        "maximum_absolute_errors": errors,
        "max_abs_e_minus_a_times_g": identity_error,
        "row_counts": {
            "stay_session": len(stay),
            "stay_summary": len(stay_summary),
            "stay_contrasts": len(stay_contrasts),
            "decomposition_session": len(decomp),
            "decomposition_summary": len(decomp_summary),
            "decomposition_contrasts": len(decomp_contrasts),
            "data_dictionary": len(dictionary),
        },
        "planning_tables_byte_identical": True,
        "scientific_checksum_contract": True,
    }
    (output / "figure2v2_validation.json").write_text(
        json.dumps(validation, indent=2, sort_keys=True) + "\n"
    )
    (output / "_SUCCESS").write_text("audited\n")
    return validation
