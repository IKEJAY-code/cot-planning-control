"""Deterministic source-data builder for model-v2 Main Figure 2.

This module transforms registered OOF session outputs into plotting-independent
tables. It deliberately contains no plotting imports or rendering logic.
"""

from __future__ import annotations

import hashlib
import io
import json
import subprocess
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml


CONTROLLER_WIDE_COLUMNS = (
    "model",
    "condition",
    "global_session_index",
    "environment_seed",
    "outer_fold",
    "selected_k",
    "effective_mbr_mean_abs_logit",
    "effective_mbr_mean_signed_logit",
    "effective_mfr_mean_abs_logit",
    "effective_mfr_mean_signed_logit",
    "effective_mbc_mean_abs_logit",
    "effective_mbc_mean_signed_logit",
    "effective_mfc_mean_abs_logit",
    "effective_mfc_mean_signed_logit",
)

PLANNING_WIDE_COLUMNS = (
    "model",
    "condition",
    "global_session_index",
    "environment_seed",
    "outer_fold",
    "n_trials",
    "stage1_ll_full",
    "stage1_ll_no_mbr",
    "stage2_ll_full",
    "stage2_ll_no_mbr",
    "joint_ll_full",
    "joint_ll_no_mbr",
    "delta_stage1_ll_mbr",
    "delta_stage1_ll_mbr_per_trial",
)

SESSION_SCORE_COLUMNS = (
    "model",
    "condition",
    "global_session_index",
    "environment_seed",
    "outer_fold",
    "candidate",
    "selected_k",
    "stage1_ll",
    "stage2_ll",
    "joint_ll",
    "n_trials",
)

SCIENTIFIC_OUTPUTS = (
    "figure2_controller_session_long.csv",
    "figure2_family_session_long.csv",
    "figure2_controller_summary.csv",
    "figure2_controller_contrasts.csv",
    "figure2_planning_session.csv",
    "figure2_planning_summary.csv",
    "figure2_data_dictionary.csv",
    "figure2_panel_index.csv",
    "figure2_bootstrap_draws.npz",
    "figure2_metadata.json",
)

COLUMN_DESCRIPTIONS = {
    "row_id": ("Stable join key for one summary or contrast and its bootstrap draws", "identifier"),
    "model_id": ("Canonical repository model identifier", "identifier"),
    "model_display": ("Reader-facing model label", "label"),
    "model_order": ("Frozen zero-based display order; not a ranking", "index"),
    "model_raw_id": ("Exact model identifier stored in the upstream artifact", "identifier"),
    "condition": ("Condition identifier: cot or nocot", "identifier"),
    "condition_display": ("Reader-facing condition label", "label"),
    "condition_order": ("Frozen zero-based display order", "index"),
    "global_session_index": ("Matched global-session/environment cluster index", "index"),
    "environment_seed": ("Environment seed paired across all eight cells", "seed"),
    "outer_fold": ("Session-held-out outer fold", "index"),
    "selected_k": ("Inner-CV-selected full-model HMM state count", "count"),
    "selected_k_full": ("Inner-CV-selected state count for the refitted full candidate", "count"),
    "selected_k_no_mbr": ("Inner-CV-selected state count for the refitted no-MBr candidate", "count"),
    "controller_id": ("Controller identifier: mbr, mfr, mbc or mfc", "identifier"),
    "controller_display": ("Plain-language controller label followed by acronym", "label"),
    "controller_order": ("Frozen zero-based controller display order", "index"),
    "controller_family": ("Reward-driven or history-driven controller family", "identifier"),
    "family_id": ("Controller-family identifier: reward or history", "identifier"),
    "family_display": ("Reader-facing controller-family label", "label"),
    "family_order": ("Frozen zero-based family display order", "index"),
    "effective_mean_abs_logit": (
        "OOF predictive-state-weighted mean absolute Stage-1 controller contribution",
        "Stage-1 logit units",
    ),
    "effective_mean_signed_logit": (
        "OOF predictive-state-weighted mean signed Stage-1 controller contribution",
        "Stage-1 logit units",
    ),
    "total_effective_abs_logit": (
        "Within-session sum of four absolute controller contributions",
        "Stage-1 logit units",
    ),
    "within_session_share": (
        "Absolute controller or family contribution divided by the four-controller total",
        "proportion",
    ),
    "component_type": ("Whether a summary row describes a controller or family", "identifier"),
    "component_id": ("Controller or family identifier", "identifier"),
    "component_display": ("Reader-facing controller or family label", "label"),
    "metric": ("Source session-level metric summarized in this row", "identifier"),
    "unit": ("Unit of estimate and confidence interval", "label"),
    "scope": ("Model-specific or equal-model aggregation scope", "identifier"),
    "independent_comparison": (
        "False only for a compositional complement that is not a second independent test",
        "boolean",
    ),
    "contrast": ("Named direct comparison; none for condition summaries", "identifier"),
    "contrast_display": ("Reader-facing direct-comparison label", "label"),
    "estimate": ("Observed estimand at the declared scope", "see unit column"),
    "ci_lower": ("2.5th percentile of matched cluster-bootstrap estimates", "see unit column"),
    "ci_upper": ("97.5th percentile of matched cluster-bootstrap estimates", "see unit column"),
    "bootstrap_unit": ("Resampling unit", "identifier"),
    "bootstrap_replicates": ("Number of bootstrap replicates", "count"),
    "bootstrap_seed": ("Frozen bootstrap random seed", "seed"),
    "interval": ("Confidence-interval definition", "identifier"),
    "n_clusters": ("Number of unique matched clusters", "count"),
    "n_trials": ("Number of valid Stage-1 trials in the held-out session", "count"),
    "stage1_ll_full": ("Held-out Stage-1 natural-log likelihood under the refitted full model", "nats"),
    "stage1_ll_no_mbr": (
        "Held-out Stage-1 natural-log likelihood under the independently refitted no-MBr model",
        "nats",
    ),
    "delta_stage1_ll_mbr": ("Full minus no-MBr held-out Stage-1 log likelihood", "nats"),
    "delta_stage1_ll_mbr_per_trial": (
        "Full minus no-MBr held-out Stage-1 log likelihood per valid trial",
        "nats per valid Stage-1 trial",
    ),
    "estimand": ("Canonical estimand identifier", "identifier"),
}


@dataclass(frozen=True)
class ModelDefinition:
    raw_id: str
    id: str
    display: str
    order: int


@dataclass(frozen=True)
class ControllerDefinition:
    id: str
    display: str
    family: str
    order: int


@dataclass(frozen=True)
class Figure2Config:
    path: Path
    sha256: str
    raw: dict[str, Any]
    models: tuple[ModelDefinition, ...]
    controllers: tuple[ControllerDefinition, ...]

    @classmethod
    def load(cls, path: str | Path) -> "Figure2Config":
        config_path = Path(path)
        raw = yaml.safe_load(config_path.read_text())
        if int(raw.get("schema_version", -1)) != 1:
            raise ValueError("Unsupported Figure 2 source-data config schema")
        models = tuple(
            ModelDefinition(
                raw_id=str(row["raw_id"]),
                id=str(row["id"]),
                display=str(row["display"]),
                order=index,
            )
            for index, row in enumerate(raw["design"]["models"])
        )
        controllers = tuple(
            ControllerDefinition(
                id=str(row["id"]),
                display=str(row["display"]),
                family=str(row["family"]),
                order=index,
            )
            for index, row in enumerate(raw["design"]["controllers"])
        )
        if len(models) != 4 or len({row.raw_id for row in models}) != 4:
            raise ValueError("Figure 2 config requires four unique model definitions")
        if tuple(row.id for row in controllers) != ("mbr", "mfr", "mbc", "mfc"):
            raise ValueError("Figure 2 controller order must be MBr, MFr, MBc, MFc")
        if {row.family for row in controllers} != {"reward", "history"}:
            raise ValueError("Figure 2 controller families must be reward and history")
        return cls(
            path=config_path,
            sha256=file_sha256(config_path),
            raw=raw,
            models=models,
            controllers=controllers,
        )

    @property
    def replicates(self) -> int:
        return int(self.raw["bootstrap"]["replicates"])

    @property
    def seed(self) -> int:
        return int(self.raw["bootstrap"]["seed"])

    @property
    def sessions_per_cell(self) -> int:
        return int(self.raw["design"]["sessions_per_cell"])

    @property
    def trials_per_session(self) -> int:
        return int(self.raw["design"]["trials_per_session"])

    @property
    def tolerance(self) -> float:
        return float(self.raw["numerics"]["absolute_tolerance"])

    @property
    def share_tolerance(self) -> float:
        return float(self.raw["numerics"]["share_sum_tolerance"])


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _assert_exact_columns(frame: pd.DataFrame, expected: tuple[str, ...], *, name: str) -> None:
    observed = tuple(frame.columns)
    if observed != expected:
        raise ValueError(f"{name} columns differ from the frozen schema: {observed}")


def _read_checksum_manifest(path: Path) -> dict[str, str]:
    rows: dict[str, str] = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        digest, relative = line.split("  ", maxsplit=1)
        if relative in rows:
            raise ValueError(f"Duplicate path in upstream checksum manifest: {relative}")
        rows[relative] = digest
    if not rows:
        raise ValueError("Upstream checksum manifest is empty")
    return rows


def _verify_registered_inputs(config: Figure2Config, input_root: Path) -> dict[str, str]:
    checksum_path = input_root / "checksums.sha256"
    if not checksum_path.is_file():
        raise FileNotFoundError(f"Missing upstream checksum manifest: {checksum_path}")
    expected_manifest_hash = str(config.raw["source"]["checksum_manifest_sha256"])
    if file_sha256(checksum_path) != expected_manifest_hash:
        raise ValueError("Upstream checksum-manifest hash does not match the registered artifact")
    checksum_rows = _read_checksum_manifest(checksum_path)
    verified: dict[str, str] = {"checksums.sha256": expected_manifest_hash}
    for name in ("controller_magnitude", "planning", "upstream_bootstrap"):
        spec = config.raw["source"]["files"][name]
        relative = str(spec["relative_path"])
        expected = str(spec["sha256"])
        path = input_root / relative
        if not path.is_file():
            raise FileNotFoundError(f"Missing registered Figure 2 input: {path}")
        observed = file_sha256(path)
        if observed != expected or checksum_rows.get(relative) != expected:
            raise ValueError(f"Registered input checksum mismatch: {relative}")
        verified[relative] = observed
    score_glob = str(config.raw["source"]["files"]["session_scores_glob"])
    score_paths = sorted(input_root.glob(score_glob))
    if len(score_paths) != 8:
        raise ValueError(f"Expected eight session score files, found {len(score_paths)}")
    for path in score_paths:
        relative = str(path.relative_to(input_root))
        expected = checksum_rows.get(relative)
        if expected is None or file_sha256(path) != expected:
            raise ValueError(f"Session-score checksum mismatch: {relative}")
        verified[relative] = expected
    return dict(sorted(verified.items()))


def _canonicalize_models(frame: pd.DataFrame, config: Figure2Config, *, name: str) -> pd.DataFrame:
    raw_to_model = {row.raw_id: row for row in config.models}
    observed = set(frame["model"].astype(str))
    if observed != set(raw_to_model):
        raise ValueError(f"{name} model set differs from the frozen four-model design: {observed}")
    result = frame.copy()
    result["model_raw_id"] = result["model"].astype(str)
    result["model_id"] = result["model_raw_id"].map(lambda value: raw_to_model[value].id)
    result["model_display"] = result["model_raw_id"].map(lambda value: raw_to_model[value].display)
    result["model_order"] = result["model_raw_id"].map(lambda value: raw_to_model[value].order)
    result = result.drop(columns="model")
    conditions = tuple(config.raw["design"]["conditions"])
    if set(result["condition"].astype(str)) != set(conditions):
        raise ValueError(f"{name} condition set differs from the frozen design")
    condition_order = {condition: index for index, condition in enumerate(conditions)}
    result["condition_order"] = result["condition"].map(condition_order)
    result["condition_display"] = result["condition"].map({"cot": "CoT", "nocot": "No-CoT"})
    return result


def _validate_matched_frame(
    frame: pd.DataFrame,
    config: Figure2Config,
    *,
    name: str,
    extra_key: tuple[str, ...] = (),
) -> None:
    keys = [
        "model_id",
        "condition",
        "global_session_index",
        "environment_seed",
        *extra_key,
    ]
    if frame.duplicated(keys).any():
        raise ValueError(f"Duplicate matched key in {name}")
    expected_cells = len(config.models) * len(config.raw["design"]["conditions"])
    expected_rows = expected_cells * config.sessions_per_cell
    if extra_key:
        expected_rows *= len(config.raw["design"]["candidates"])
    if len(frame) != expected_rows:
        raise ValueError(f"{name} has {len(frame)} rows; expected {expected_rows}")
    cluster_map = frame[["global_session_index", "environment_seed"]].drop_duplicates()
    if len(cluster_map) != config.sessions_per_cell:
        raise ValueError(f"{name} does not contain exactly {config.sessions_per_cell} clusters")
    if cluster_map["global_session_index"].nunique() != config.sessions_per_cell:
        raise ValueError(f"{name} global-session indices are not unique")
    if cluster_map["environment_seed"].nunique() != config.sessions_per_cell:
        raise ValueError(f"{name} environment seeds are not uniquely matched")
    if not np.array_equal(
        np.sort(cluster_map["global_session_index"].to_numpy(dtype=int)),
        np.arange(config.sessions_per_cell),
    ):
        raise ValueError(f"{name} global-session indices must be 0..49")
    if not np.array_equal(
        frame["outer_fold"].to_numpy(dtype=int),
        frame["global_session_index"].to_numpy(dtype=int)
        % int(config.raw["design"]["outer_folds"]),
    ):
        raise ValueError(f"{name} outer folds do not match the frozen assignment")
    cell_counts = frame.groupby(["model_id", "condition"], sort=False).size()
    multiplier = len(config.raw["design"]["candidates"]) if extra_key else 1
    if not (cell_counts == config.sessions_per_cell * multiplier).all():
        raise ValueError(f"{name} has incomplete model-condition cells")


def _load_and_validate_inputs(
    config: Figure2Config,
    input_root: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, str]]:
    verified = _verify_registered_inputs(config, input_root)
    source_files = config.raw["source"]["files"]
    controller = pd.read_csv(input_root / source_files["controller_magnitude"]["relative_path"])
    planning = pd.read_csv(input_root / source_files["planning"]["relative_path"])
    upstream = pd.read_csv(input_root / source_files["upstream_bootstrap"]["relative_path"])
    score_paths = sorted(input_root.glob(str(source_files["session_scores_glob"])))
    scores = pd.concat([pd.read_csv(path) for path in score_paths], ignore_index=True)
    _assert_exact_columns(controller, CONTROLLER_WIDE_COLUMNS, name="controller magnitude")
    _assert_exact_columns(planning, PLANNING_WIDE_COLUMNS, name="planning")
    _assert_exact_columns(scores, SESSION_SCORE_COLUMNS, name="session scores")
    controller = _canonicalize_models(controller, config, name="controller magnitude")
    planning = _canonicalize_models(planning, config, name="planning")
    scores = _canonicalize_models(scores, config, name="session scores")
    _validate_matched_frame(controller, config, name="controller magnitude")
    _validate_matched_frame(planning, config, name="planning")
    _validate_matched_frame(scores, config, name="session scores", extra_key=("candidate",))
    candidates = set(scores["candidate"].astype(str))
    if candidates != set(config.raw["design"]["candidates"]):
        raise ValueError("Session-score candidates differ from full/no-MBr contract")
    numeric_frames = ((controller, "controller"), (planning, "planning"), (scores, "scores"))
    for frame, name in numeric_frames:
        numeric = frame.select_dtypes(include=[np.number])
        if not np.isfinite(numeric.to_numpy(dtype=float)).all():
            raise ValueError(f"Nonfinite numeric value in {name}")
    if not (planning["n_trials"] == config.trials_per_session).all():
        raise ValueError("Planning rows do not all contain 250 valid trials")
    if not (scores["n_trials"] == config.trials_per_session).all():
        raise ValueError("Session-score rows do not all contain 250 valid trials")
    return controller, planning, scores, upstream, verified


def _prepare_controller_tables(
    controller: pd.DataFrame,
    config: Figure2Config,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    id_columns = [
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
    rows: list[pd.DataFrame] = []
    for definition in config.controllers:
        part = controller[id_columns].copy()
        part["controller_id"] = definition.id
        part["controller_display"] = definition.display
        part["controller_order"] = definition.order
        part["controller_family"] = definition.family
        part["effective_mean_abs_logit"] = controller[
            f"effective_{definition.id}_mean_abs_logit"
        ].to_numpy(dtype=float)
        part["effective_mean_signed_logit"] = controller[
            f"effective_{definition.id}_mean_signed_logit"
        ].to_numpy(dtype=float)
        if np.any(
            np.abs(part["effective_mean_signed_logit"].to_numpy(dtype=float))
            > part["effective_mean_abs_logit"].to_numpy(dtype=float) + config.tolerance
        ):
            raise ValueError("Absolute controller contribution is smaller than absolute signed mean")
        rows.append(part)
    long = pd.concat(rows, ignore_index=True)
    if (long["effective_mean_abs_logit"] < 0).any():
        raise ValueError("Negative absolute controller contribution")
    session_keys = [
        "model_id",
        "condition",
        "global_session_index",
        "environment_seed",
    ]
    totals = long.groupby(session_keys, sort=False)["effective_mean_abs_logit"].transform("sum")
    if (totals <= 0).any():
        raise ValueError("Nonpositive total controller magnitude")
    long["total_effective_abs_logit"] = totals
    long["within_session_share"] = long["effective_mean_abs_logit"] / totals
    share_sums = long.groupby(session_keys)["within_session_share"].sum()
    if not np.allclose(share_sums, 1.0, rtol=0.0, atol=config.share_tolerance):
        raise ValueError("Controller shares do not sum to one within session")
    long = long.sort_values(
        ["model_order", "condition_order", "global_session_index", "controller_order"]
    ).reset_index(drop=True)
    family = (
        long.groupby(
            [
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
                "controller_family",
            ],
            as_index=False,
            sort=False,
        )
        .agg(
            effective_mean_abs_logit=("effective_mean_abs_logit", "sum"),
            within_session_share=("within_session_share", "sum"),
        )
        .rename(columns={"controller_family": "family_id"})
    )
    family["family_display"] = family["family_id"].map(
        {"reward": "Reward-driven", "history": "History-driven"}
    )
    family["family_order"] = family["family_id"].map({"reward": 0, "history": 1})
    family = family.sort_values(
        ["model_order", "condition_order", "global_session_index", "family_order"]
    ).reset_index(drop=True)
    family_sums = family.groupby(session_keys)["within_session_share"].sum()
    if not np.allclose(family_sums, 1.0, rtol=0.0, atol=config.share_tolerance):
        raise ValueError("Reward/history shares do not sum to one")
    expected_long = len(config.models) * 2 * config.sessions_per_cell * len(config.controllers)
    if len(long) != expected_long or len(family) != expected_long // 2:
        raise ValueError("Controller long-table row count differs from the frozen design")
    return long, family


def _prepare_planning_table(
    planning: pd.DataFrame,
    scores: pd.DataFrame,
    controller_long: pd.DataFrame,
    config: Figure2Config,
) -> pd.DataFrame:
    score_keys = [
        "model_id",
        "condition",
        "global_session_index",
        "environment_seed",
        "outer_fold",
        "n_trials",
    ]
    pivot = scores.pivot(index=score_keys, columns="candidate", values=["selected_k", "stage1_ll", "stage2_ll", "joint_ll"]).reset_index()
    pivot.columns = [
        "_".join(filter(None, map(str, column))).rstrip("_")
        if isinstance(column, tuple)
        else column
        for column in pivot.columns
    ]
    if len(pivot) != len(planning):
        raise ValueError("Session-score pivot does not reproduce planning row count")
    merge_keys = ["model_id", "condition", "global_session_index", "environment_seed", "outer_fold"]
    merged = planning.merge(pivot, on=merge_keys, suffixes=("", "_score"), validate="one_to_one")
    comparisons = {
        "n_trials": "n_trials_score",
        "stage1_ll_full": "stage1_ll_full_score",
        "stage1_ll_no_mbr": "stage1_ll_no_mbr_score",
        "stage2_ll_full": "stage2_ll_full_score",
        "stage2_ll_no_mbr": "stage2_ll_no_mbr_score",
        "joint_ll_full": "joint_ll_full_score",
        "joint_ll_no_mbr": "joint_ll_no_mbr_score",
    }
    for left, right in comparisons.items():
        if not np.allclose(merged[left], merged[right], rtol=0.0, atol=1e-10):
            raise ValueError(f"Aggregate planning input differs from session scores: {left}")
    reconstructed = merged["stage1_ll_full"] - merged["stage1_ll_no_mbr"]
    if not np.allclose(
        reconstructed,
        merged["delta_stage1_ll_mbr"],
        rtol=0.0,
        atol=config.tolerance,
    ):
        raise ValueError("Planning Stage-1 LL difference does not reconstruct")
    if not np.allclose(
        reconstructed / merged["n_trials"],
        merged["delta_stage1_ll_mbr_per_trial"],
        rtol=0.0,
        atol=config.tolerance,
    ):
        raise ValueError("Planning per-trial Delta CVLL does not reconstruct")
    full_k = (
        controller_long.drop_duplicates(merge_keys)[merge_keys + ["selected_k"]]
        .rename(columns={"selected_k": "selected_k_full_from_controller"})
    )
    merged = merged.merge(full_k, on=merge_keys, validate="one_to_one")
    if not np.array_equal(
        merged["selected_k_full"].to_numpy(dtype=int),
        merged["selected_k_full_from_controller"].to_numpy(dtype=int),
    ):
        raise ValueError("Controller selected K differs from full-model session score K")
    selected_columns = [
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
        "n_trials",
        "selected_k_full",
        "selected_k_no_mbr",
        "stage1_ll_full",
        "stage1_ll_no_mbr",
        "delta_stage1_ll_mbr",
        "delta_stage1_ll_mbr_per_trial",
    ]
    result = merged[selected_columns].copy()
    result = result.sort_values(
        ["model_order", "condition_order", "global_session_index"]
    ).reset_index(drop=True)
    return result


def _bootstrap_weights(n_clusters: int, replicates: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_clusters, size=(replicates, n_clusters))
    weights = np.zeros((replicates, n_clusters), dtype=np.int16)
    row = np.repeat(np.arange(replicates), n_clusters)
    np.add.at(weights, (row, draws.ravel()), 1)
    return weights


def _interval(draws: np.ndarray) -> tuple[float, float]:
    lower, upper = np.percentile(np.asarray(draws, dtype=float), [2.5, 97.5])
    return float(lower), float(upper)


def _add_summary_row(
    rows: list[dict[str, Any]],
    arrays: dict[str, np.ndarray],
    *,
    row_id: str,
    payload: dict[str, Any],
    estimate: float,
    draws: np.ndarray,
    config: Figure2Config,
) -> None:
    if row_id in arrays:
        raise ValueError(f"Duplicate bootstrap row ID: {row_id}")
    lower, upper = _interval(draws)
    rows.append(
        {
            "row_id": row_id,
            **payload,
            "estimate": float(estimate),
            "ci_lower": lower,
            "ci_upper": upper,
            "bootstrap_unit": str(config.raw["bootstrap"]["unit"]),
            "bootstrap_replicates": config.replicates,
            "bootstrap_seed": config.seed,
            "interval": str(config.raw["bootstrap"]["interval"]),
            "n_clusters": config.sessions_per_cell,
        }
    )
    arrays[row_id] = np.asarray(draws, dtype=np.float64)


def _session_cube(
    frame: pd.DataFrame,
    value_column: str,
    config: Figure2Config,
    component_column: str,
    components: list[str],
) -> np.ndarray:
    model_ids = [row.id for row in config.models]
    conditions = list(config.raw["design"]["conditions"])
    cube = np.empty(
        (len(model_ids), len(conditions), config.sessions_per_cell, len(components)),
        dtype=np.float64,
    )
    for model_index, model_id in enumerate(model_ids):
        for condition_index, condition in enumerate(conditions):
            cell = frame.loc[
                (frame["model_id"] == model_id) & (frame["condition"] == condition)
            ]
            for component_index, component in enumerate(components):
                values = (
                    cell.loc[cell[component_column] == component]
                    .sort_values("global_session_index")[value_column]
                    .to_numpy(dtype=float)
                )
                if len(values) != config.sessions_per_cell:
                    raise ValueError(f"Incomplete session cube for {model_id}/{condition}/{component}")
                cube[model_index, condition_index, :, component_index] = values
    return cube


def _controller_summaries(
    controller_long: pd.DataFrame,
    family_long: pd.DataFrame,
    config: Figure2Config,
    weights: np.ndarray,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, np.ndarray]]:
    summary_rows: list[dict[str, Any]] = []
    contrast_rows: list[dict[str, Any]] = []
    arrays: dict[str, np.ndarray] = {}
    definitions: list[tuple[str, pd.DataFrame, str, list[str], dict[str, str]]] = [
        (
            "controller",
            controller_long,
            "controller_id",
            [row.id for row in config.controllers],
            {row.id: row.display for row in config.controllers},
        ),
        (
            "family",
            family_long,
            "family_id",
            ["reward", "history"],
            {"reward": "Reward-driven", "history": "History-driven"},
        ),
    ]
    metrics = (
        ("effective_mean_abs_logit", "Stage-1 logit units"),
        ("within_session_share", "proportion"),
    )
    conditions = list(config.raw["design"]["conditions"])
    model_ids = [row.id for row in config.models]
    model_lookup = {row.id: row for row in config.models}
    denominator = weights.sum(axis=1, dtype=np.float64)
    for component_type, frame, component_column, components, display_lookup in definitions:
        for metric, unit in metrics:
            cube = _session_cube(frame, metric, config, component_column, components)
            draw_cube = np.einsum("rs,mcsk->rmck", weights, cube, optimize=True)
            draw_cube = draw_cube / denominator[:, None, None, None]
            estimate_cube = cube.mean(axis=2)
            for component_index, component in enumerate(components):
                independent = not (component_type == "family" and component == "history")
                for condition_index, condition in enumerate(conditions):
                    model_draws = []
                    for model_index, model_id in enumerate(model_ids):
                        draws = draw_cube[:, model_index, condition_index, component_index]
                        model_draws.append(draws)
                        row_id = (
                            f"control_summary__{component_type}__{component}__{metric}__"
                            f"{model_id}__{condition}"
                        )
                        _add_summary_row(
                            summary_rows,
                            arrays,
                            row_id=row_id,
                            payload={
                                "component_type": component_type,
                                "component_id": component,
                                "component_display": display_lookup[component],
                                "metric": metric,
                                "unit": unit,
                                "scope": "model",
                                "model_id": model_id,
                                "model_display": model_lookup[model_id].display,
                                "condition": condition,
                                "condition_display": "CoT" if condition == "cot" else "No-CoT",
                                "independent_comparison": independent,
                            },
                            estimate=estimate_cube[model_index, condition_index, component_index],
                            draws=draws,
                            config=config,
                        )
                    equal_draws = np.mean(np.stack(model_draws, axis=1), axis=1)
                    equal_estimate = float(estimate_cube[:, condition_index, component_index].mean())
                    row_id = (
                        f"control_summary__{component_type}__{component}__{metric}__"
                        f"equal_model__{condition}"
                    )
                    _add_summary_row(
                        summary_rows,
                        arrays,
                        row_id=row_id,
                        payload={
                            "component_type": component_type,
                            "component_id": component,
                            "component_display": display_lookup[component],
                            "metric": metric,
                            "unit": unit,
                            "scope": "equal_model",
                            "model_id": "equal_model",
                            "model_display": "Equal-model mean",
                            "condition": condition,
                            "condition_display": "CoT" if condition == "cot" else "No-CoT",
                            "independent_comparison": independent,
                        },
                        estimate=equal_estimate,
                        draws=equal_draws,
                        config=config,
                    )
                nocot_index = conditions.index("nocot")
                cot_index = conditions.index("cot")
                model_contrast_draws = []
                for model_index, model_id in enumerate(model_ids):
                    draws = (
                        draw_cube[:, model_index, cot_index, component_index]
                        - draw_cube[:, model_index, nocot_index, component_index]
                    )
                    model_contrast_draws.append(draws)
                    estimate = (
                        estimate_cube[model_index, cot_index, component_index]
                        - estimate_cube[model_index, nocot_index, component_index]
                    )
                    row_id = (
                        f"control_contrast__{component_type}__{component}__{metric}__{model_id}"
                    )
                    _add_summary_row(
                        contrast_rows,
                        arrays,
                        row_id=row_id,
                        payload={
                            "component_type": component_type,
                            "component_id": component,
                            "component_display": display_lookup[component],
                            "metric": metric,
                            "unit": unit,
                            "scope": "model",
                            "model_id": model_id,
                            "model_display": model_lookup[model_id].display,
                            "contrast": "cot_minus_nocot",
                            "contrast_display": "CoT minus No-CoT",
                            "independent_comparison": independent,
                        },
                        estimate=estimate,
                        draws=draws,
                        config=config,
                    )
                equal_draws = np.mean(np.stack(model_contrast_draws, axis=1), axis=1)
                equal_estimate = float(
                    (
                        estimate_cube[:, cot_index, component_index]
                        - estimate_cube[:, nocot_index, component_index]
                    ).mean()
                )
                row_id = (
                    f"control_contrast__{component_type}__{component}__{metric}__equal_model"
                )
                _add_summary_row(
                    contrast_rows,
                    arrays,
                    row_id=row_id,
                    payload={
                        "component_type": component_type,
                        "component_id": component,
                        "component_display": display_lookup[component],
                        "metric": metric,
                        "unit": unit,
                        "scope": "equal_model",
                        "model_id": "equal_model",
                        "model_display": "Equal-model mean",
                        "contrast": "cot_minus_nocot",
                        "contrast_display": "CoT minus No-CoT",
                        "independent_comparison": independent,
                    },
                    estimate=equal_estimate,
                    draws=equal_draws,
                    config=config,
                )
    return pd.DataFrame(summary_rows), pd.DataFrame(contrast_rows), arrays


def _planning_summaries(
    planning: pd.DataFrame,
    config: Figure2Config,
    weights: np.ndarray,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    rows: list[dict[str, Any]] = []
    arrays: dict[str, np.ndarray] = {}
    model_ids = [row.id for row in config.models]
    model_lookup = {row.id: row for row in config.models}
    conditions = list(config.raw["design"]["conditions"])
    numerator = np.empty((len(model_ids), len(conditions), config.sessions_per_cell))
    denominator = np.empty_like(numerator)
    for model_index, model_id in enumerate(model_ids):
        for condition_index, condition in enumerate(conditions):
            cell = planning.loc[
                (planning["model_id"] == model_id) & (planning["condition"] == condition)
            ].sort_values("global_session_index")
            numerator[model_index, condition_index] = cell["delta_stage1_ll_mbr"].to_numpy()
            denominator[model_index, condition_index] = cell["n_trials"].to_numpy()
    draw_numerator = np.einsum("rs,mcs->rmc", weights, numerator, optimize=True)
    draw_denominator = np.einsum("rs,mcs->rmc", weights, denominator, optimize=True)
    draw_cells = draw_numerator / draw_denominator
    estimate_cells = numerator.sum(axis=2) / denominator.sum(axis=2)
    for condition_index, condition in enumerate(conditions):
        model_draws = []
        for model_index, model_id in enumerate(model_ids):
            draws = draw_cells[:, model_index, condition_index]
            model_draws.append(draws)
            row_id = f"planning_summary__{model_id}__{condition}"
            _add_summary_row(
                rows,
                arrays,
                row_id=row_id,
                payload={
                    "estimand": "delta_cvll_mbr_stage1_per_trial",
                    "unit": "natural-log nats per valid Stage-1 trial",
                    "scope": "model_condition",
                    "model_id": model_id,
                    "model_display": model_lookup[model_id].display,
                    "condition": condition,
                    "condition_display": "CoT" if condition == "cot" else "No-CoT",
                    "contrast": "none",
                },
                estimate=estimate_cells[model_index, condition_index],
                draws=draws,
                config=config,
            )
        equal_draws = np.mean(np.stack(model_draws, axis=1), axis=1)
        row_id = f"planning_summary__equal_model__{condition}"
        _add_summary_row(
            rows,
            arrays,
            row_id=row_id,
            payload={
                "estimand": "delta_cvll_mbr_stage1_per_trial",
                "unit": "natural-log nats per valid Stage-1 trial",
                "scope": "equal_model_condition",
                "model_id": "equal_model",
                "model_display": "Equal-model mean",
                "condition": condition,
                "condition_display": "CoT" if condition == "cot" else "No-CoT",
                "contrast": "none",
            },
            estimate=float(estimate_cells[:, condition_index].mean()),
            draws=equal_draws,
            config=config,
        )
    nocot_index = conditions.index("nocot")
    cot_index = conditions.index("cot")
    model_contrast_draws = []
    for model_index, model_id in enumerate(model_ids):
        draws = draw_cells[:, model_index, cot_index] - draw_cells[:, model_index, nocot_index]
        model_contrast_draws.append(draws)
        row_id = f"planning_contrast__{model_id}__cot_minus_nocot"
        _add_summary_row(
            rows,
            arrays,
            row_id=row_id,
            payload={
                "estimand": "delta_cvll_mbr_stage1_per_trial",
                "unit": "natural-log nats per valid Stage-1 trial",
                "scope": "model_contrast",
                "model_id": model_id,
                "model_display": model_lookup[model_id].display,
                "condition": "contrast",
                "condition_display": "CoT minus No-CoT",
                "contrast": "cot_minus_nocot",
            },
            estimate=(
                estimate_cells[model_index, cot_index]
                - estimate_cells[model_index, nocot_index]
            ),
            draws=draws,
            config=config,
        )
    equal_draws = np.mean(np.stack(model_contrast_draws, axis=1), axis=1)
    _add_summary_row(
        rows,
        arrays,
        row_id="planning_contrast__equal_model__cot_minus_nocot",
        payload={
            "estimand": "delta_cvll_mbr_stage1_per_trial",
            "unit": "natural-log nats per valid Stage-1 trial",
            "scope": "equal_model_contrast",
            "model_id": "equal_model",
            "model_display": "Equal-model mean",
            "condition": "contrast",
            "condition_display": "CoT minus No-CoT",
            "contrast": "cot_minus_nocot",
        },
        estimate=float((estimate_cells[:, cot_index] - estimate_cells[:, nocot_index]).mean()),
        draws=equal_draws,
        config=config,
    )
    return pd.DataFrame(rows), arrays


def _write_deterministic_npz(path: Path, arrays: dict[str, np.ndarray]) -> None:
    with zipfile.ZipFile(path, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for name in sorted(arrays):
            buffer = io.BytesIO()
            np.lib.format.write_array(buffer, np.asarray(arrays[name]), allow_pickle=False)
            info = zipfile.ZipInfo(f"{name}.npy", date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o600 << 16
            archive.writestr(info, buffer.getvalue(), compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)


def _data_dictionary(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for filename, frame in frames.items():
        for column in frame.columns:
            if column not in COLUMN_DESCRIPTIONS:
                raise ValueError(f"No Figure 2 data-dictionary entry for {filename}:{column}")
            description, unit = COLUMN_DESCRIPTIONS[column]
            rows.append(
                {
                    "file": filename,
                    "column": column,
                    "pandas_dtype": str(frame[column].dtype),
                    "unit": unit,
                    "description": description,
                }
            )
    return pd.DataFrame(rows)


def _panel_index() -> pd.DataFrame:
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


def _git_commit(repo_root: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repo_root, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def build_figure2_source_data(
    config_path: str | Path,
    input_root: str | Path,
    output_directory: str | Path,
    *,
    repo_root: str | Path,
) -> dict[str, Any]:
    """Validate registered inputs and write deterministic Figure 2 tables."""

    config = Figure2Config.load(config_path)
    input_path = Path(input_root)
    output = Path(output_directory)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite Figure 2 output: {output}")
    output.mkdir(parents=True)
    controller, planning, scores, upstream, verified = _load_and_validate_inputs(
        config, input_path
    )
    controller_long, family_long = _prepare_controller_tables(controller, config)
    planning_session = _prepare_planning_table(planning, scores, controller_long, config)
    weights = _bootstrap_weights(config.sessions_per_cell, config.replicates, config.seed)
    controller_summary, controller_contrasts, controller_arrays = _controller_summaries(
        controller_long, family_long, config, weights
    )
    planning_summary, planning_arrays = _planning_summaries(planning_session, config, weights)
    frames = {
        "figure2_controller_session_long.csv": controller_long,
        "figure2_family_session_long.csv": family_long,
        "figure2_controller_summary.csv": controller_summary,
        "figure2_controller_contrasts.csv": controller_contrasts,
        "figure2_planning_session.csv": planning_session,
        "figure2_planning_summary.csv": planning_summary,
    }
    dictionary = _data_dictionary(frames)
    panel_index = _panel_index()
    arrays = {
        "cluster_bootstrap_weights": weights,
        **controller_arrays,
        **planning_arrays,
    }
    controller_long.to_csv(output / "figure2_controller_session_long.csv", index=False)
    family_long.to_csv(output / "figure2_family_session_long.csv", index=False)
    controller_summary.to_csv(output / "figure2_controller_summary.csv", index=False)
    controller_contrasts.to_csv(output / "figure2_controller_contrasts.csv", index=False)
    planning_session.to_csv(output / "figure2_planning_session.csv", index=False)
    planning_summary.to_csv(output / "figure2_planning_summary.csv", index=False)
    dictionary.to_csv(output / "figure2_data_dictionary.csv", index=False)
    panel_index.to_csv(output / "figure2_panel_index.csv", index=False)
    _write_deterministic_npz(output / "figure2_bootstrap_draws.npz", arrays)
    metadata = {
        "schema_version": 1,
        "issue": int(config.raw["issue"]),
        "figure": int(config.raw["figure"]),
        "lifecycle_status": str(config.raw["lifecycle_status"]),
        "paper_facing": bool(config.raw["paper_facing"]),
        "source_artifact_id": str(config.raw["source"]["artifact_id"]),
        "source_run_uri": str(config.raw["source"]["run_uri"]),
        "source_checksums": verified,
        "config_sha256": config.sha256,
        "producer_git_commit": _git_commit(Path(repo_root)),
        "bootstrap": config.raw["bootstrap"],
        "counts": {
            "matched_clusters": config.sessions_per_cell,
            "model_condition_cells": len(config.models) * 2,
            "controller_session_rows": len(controller_long),
            "family_session_rows": len(family_long),
            "controller_summary_rows": len(controller_summary),
            "controller_contrast_rows": len(controller_contrasts),
            "planning_session_rows": len(planning_session),
            "planning_summary_rows": len(planning_summary),
            "data_dictionary_rows": len(dictionary),
            "panel_index_rows": len(panel_index),
            "upstream_summary_rows": len(upstream),
        },
        "estimand_boundaries": {
            "absolute_controller": "predictive-state-weighted mean absolute Stage-1 logit contribution",
            "controller_share": "within-session absolute contribution divided by four-controller total",
            "planning": "refitted full minus no-MBr held-out Stage-1 natural-log likelihood per valid trial",
        },
        "scientific_output_files": list(SCIENTIFIC_OUTPUTS),
    }
    (output / "figure2_metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n"
    )
    return metadata
