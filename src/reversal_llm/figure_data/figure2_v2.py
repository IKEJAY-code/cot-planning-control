"""Reader-traceable source data for the Issue #23 Figure 2 redesign."""

from __future__ import annotations

import hashlib
import io
import json
from dataclasses import dataclass
from pathlib import Path
import shutil
import subprocess
from typing import Any
import zipfile

import numpy as np
import pandas as pd
import yaml

from reversal_llm.model_v2.data import load_trial_dataset


SCIENTIFIC_OUTPUTS = (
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
)


COLUMN_METADATA = {
    "row_id": ("Stable key joining a plotted row to its bootstrap draws", "identifier"),
    "model_id": ("Canonical repository model identifier", "identifier"),
    "model_display": ("Reader-facing model label", "label"),
    "model_order": ("Frozen zero-based display order; not a ranking", "index"),
    "model_raw_id": ("Exact model identifier in the input artifact", "identifier"),
    "condition": ("Condition identifier: cot or nocot", "identifier"),
    "condition_display": ("Reader-facing condition label", "label"),
    "condition_order": ("Frozen zero-based condition display order", "index"),
    "global_session_index": ("Matched global-session/environment cluster index", "index"),
    "environment_seed": ("Environment seed shared across matched cells", "seed"),
    "previous_trial_type": ("Previous transition and outcome cell", "identifier"),
    "previous_trial_display": ("Reader-facing previous-trial cell label", "label"),
    "previous_trial_order": ("Frozen zero-based previous-trial cell order", "index"),
    "n_trials": ("Number of analyzable trials contributing to the row", "count"),
    "n_stay": ("Number of trials whose Stage-1 action repeated", "count"),
    "stay_probability": ("Session probability of repeating the previous Stage-1 action", "proportion"),
    "common_reward": ("Stay probability after a common rewarded trial", "proportion"),
    "rare_reward": ("Stay probability after a rare rewarded trial", "proportion"),
    "common_omission": ("Stay probability after a common unrewarded trial", "proportion"),
    "rare_omission": ("Stay probability after a rare unrewarded trial", "proportion"),
    "reward_main_effect": ("Half-sum rewarded minus half-sum unrewarded stay probability", "probability difference"),
    "reward_transition_interaction": ("Daw reward-by-transition stay contrast", "probability difference"),
    "scope": ("Model-specific or equal-model aggregation scope", "identifier"),
    "estimate": ("Observed estimand at the declared scope", "see metric"),
    "ci_lower": ("2.5th percentile of matched cluster-bootstrap estimates", "see metric"),
    "ci_upper": ("97.5th percentile of matched cluster-bootstrap estimates", "see metric"),
    "bootstrap_unit": ("Resampling unit", "identifier"),
    "bootstrap_replicates": ("Number of bootstrap replicates", "count"),
    "bootstrap_seed": ("Frozen bootstrap seed", "seed"),
    "interval": ("Confidence-interval definition", "identifier"),
    "n_clusters": ("Number of matched global-session/environment clusters", "count"),
    "contrast_family": ("Prespecified family used for multiplicity handling", "identifier"),
    "estimand": ("Canonical estimand identifier", "identifier"),
    "contrast": ("Named direct comparison", "identifier"),
    "contrast_display": ("Reader-facing direct-comparison label", "label"),
    "p_value_raw": ("Two-sided centered matched-cluster bootstrap P value", "probability"),
    "p_value_adjusted": ("Multiplicity-adjusted P value", "probability"),
    "p_adjustment": ("Multiplicity procedure applied to the row", "identifier"),
    "outer_fold": ("Session-held-out outer fold", "index"),
    "selected_k": ("Inner-CV-selected full-model HMM state count", "count"),
    "selected_k_full": ("Inner-CV-selected state count for the refitted full model", "count"),
    "selected_k_no_mbr": ("Inner-CV-selected state count for the refitted no-MBr model", "count"),
    "controller_id": (
        "Controller identifier: mbr, mfr, mbc, mfc, or a prespecified contrast",
        "identifier",
    ),
    "controller_display": ("Plain-language controller label followed by acronym", "label"),
    "controller_order": ("Frozen zero-based controller display order", "index"),
    "advice_strength": ("Mean absolute prescaled controller advice, A", "scaled advice units"),
    "advice_weighted_gain": ("Realized influence divided by advice strength, G", "Stage-1 logit per scaled advice unit"),
    "realized_influence": ("Mean absolute OOF predictive-state-weighted contribution, E", "Stage-1 logit units"),
    "metric": ("Metric summarized or contrasted in the row", "identifier"),
    "unit": ("Unit of the estimate and confidence interval", "label"),
    "stage1_ll_full": ("Held-out Stage-1 natural-log likelihood under the refitted full model", "nats"),
    "stage1_ll_no_mbr": ("Held-out Stage-1 natural-log likelihood under the refitted no-MBr model", "nats"),
    "delta_stage1_ll_mbr": ("Full minus no-MBr held-out Stage-1 log likelihood", "nats"),
    "delta_stage1_ll_mbr_per_trial": ("Full minus no-MBr held-out Stage-1 log likelihood per valid trial", "nats per valid Stage-1 trial"),
}


@dataclass(frozen=True)
class ModelSpec:
    raw_id: str
    id: str
    display: str
    behavior_file: str
    order: int


@dataclass(frozen=True)
class Figure2V2Config:
    path: Path
    raw: dict[str, Any]
    sha256: str
    models: tuple[ModelSpec, ...]

    @classmethod
    def load(cls, path: str | Path) -> "Figure2V2Config":
        source = Path(path)
        raw = yaml.safe_load(source.read_text())
        if int(raw.get("schema_version", -1)) != 2:
            raise ValueError("Figure 2 source-data v2 requires schema_version 2")
        models = tuple(
            ModelSpec(
                raw_id=str(row["raw_id"]),
                id=str(row["id"]),
                display=str(row["display"]),
                behavior_file=str(row["behavior_file"]),
                order=index,
            )
            for index, row in enumerate(raw["design"]["models"])
        )
        if len(models) != 4 or len({row.id for row in models}) != 4:
            raise ValueError("Exactly four unique models are required")
        return cls(source, raw, file_sha256(source), models)

    @property
    def sessions(self) -> int:
        return int(self.raw["design"]["sessions_per_cell"])

    @property
    def trials(self) -> int:
        return int(self.raw["design"]["trials_per_session"])

    @property
    def replicates(self) -> int:
        return int(self.raw["bootstrap"]["replicates"])

    @property
    def seed(self) -> int:
        return int(self.raw["bootstrap"]["seed"])


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_checksums(path: Path, *, strip_prefix: str = "") -> dict[str, str]:
    rows: dict[str, str] = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        digest, relative = line.split("  ", maxsplit=1)
        relative = relative.removeprefix(strip_prefix)
        if relative in rows:
            raise ValueError(f"Duplicate checksum path: {relative}")
        rows[relative] = digest
    return rows


def _verify_inputs(config: Figure2V2Config, artifact_root: Path) -> dict[str, str]:
    verified: dict[str, str] = {}
    baseline = config.raw["sources"]["baseline"]
    behavior_manifest = artifact_root / str(baseline["checksum_relative_path"])
    if file_sha256(behavior_manifest) != str(baseline["checksum_manifest_sha256"]):
        raise ValueError("baseline-v1 behavior checksum manifest mismatch")
    behavior_checksums = _read_checksums(behavior_manifest, strip_prefix="./")
    behavior_root = artifact_root / str(baseline["behavior_relative_path"])
    for model in config.models:
        for condition in config.raw["design"]["conditions"]:
            relative = f"{condition}/{model.behavior_file}"
            path = behavior_root / relative
            expected = behavior_checksums.get(relative)
            if expected is None or file_sha256(path) != expected:
                raise ValueError(f"Frozen behavior checksum mismatch: {relative}")
            verified[f"baseline-v1/behavior/{relative}"] = expected

    model_source = config.raw["sources"]["model_v2"]
    model_root = artifact_root / str(model_source["run_relative_path"])
    model_manifest = model_root / "checksums.sha256"
    if file_sha256(model_manifest) != str(model_source["checksum_manifest_sha256"]):
        raise ValueError("model-v2 checksum manifest mismatch")
    model_checksums = _read_checksums(model_manifest)
    target_paths = sorted(
        model_root.glob("cells/*/outer_*/full/K*/outer_refit/activation_targets_test.npz")
    )
    if len(target_paths) != 40:
        raise ValueError(f"Expected 40 OOF target files, found {len(target_paths)}")
    for path in target_paths:
        relative = str(path.relative_to(model_root))
        expected = model_checksums.get(relative)
        if expected is None or file_sha256(path) != expected:
            raise ValueError(f"OOF target checksum mismatch: {relative}")
        verified[f"model-v2/{relative}"] = expected

    planning = config.raw["sources"]["planning"]
    planning_root = artifact_root / str(planning["run_relative_path"])
    for key in ("session", "summary"):
        filename = str(planning[f"{key}_file"])
        expected = str(planning[f"{key}_sha256"])
        if file_sha256(planning_root / filename) != expected:
            raise ValueError(f"Registered planning checksum mismatch: {filename}")
        verified[f"planning/{filename}"] = expected
    return dict(sorted(verified.items()))


def _bootstrap_weights(config: Figure2V2Config) -> np.ndarray:
    rng = np.random.default_rng(config.seed)
    draws = rng.integers(0, config.sessions, size=(config.replicates, config.sessions))
    weights = np.zeros((config.replicates, config.sessions), dtype=np.int16)
    np.add.at(
        weights,
        (np.repeat(np.arange(config.replicates), config.sessions), draws.ravel()),
        1,
    )
    return weights


def _ci(draws: np.ndarray) -> tuple[float, float]:
    low, high = np.percentile(np.asarray(draws, dtype=float), [2.5, 97.5])
    return float(low), float(high)


def _centered_bootstrap_p(values: np.ndarray, weights: np.ndarray) -> float:
    values = np.asarray(values, dtype=float)
    observed = float(values.mean())
    centered = values - observed
    null_draws = weights @ centered / weights.sum(axis=1)
    exceed = int(np.count_nonzero(np.abs(null_draws) >= abs(observed)))
    return float((exceed + 1) / (len(null_draws) + 1))


def _holm(values: list[float]) -> list[float]:
    order = np.argsort(values)
    adjusted = np.empty(len(values), dtype=float)
    running = 0.0
    for rank, index in enumerate(order):
        candidate = (len(values) - rank) * float(values[index])
        running = max(running, candidate)
        adjusted[index] = min(1.0, running)
    return adjusted.tolist()


def _draw_mean(weights: np.ndarray, values: np.ndarray) -> np.ndarray:
    return weights @ np.asarray(values, dtype=float) / weights.sum(axis=1)


def _summary_payload(
    estimate: float,
    draws: np.ndarray,
    config: Figure2V2Config,
) -> dict[str, Any]:
    low, high = _ci(draws)
    return {
        "estimate": float(estimate),
        "ci_lower": low,
        "ci_upper": high,
        "bootstrap_unit": str(config.raw["bootstrap"]["unit"]),
        "bootstrap_replicates": config.replicates,
        "bootstrap_seed": config.seed,
        "interval": str(config.raw["bootstrap"]["interval"]),
        "n_clusters": config.sessions,
    }


def _stay_session_table(
    config: Figure2V2Config,
    artifact_root: Path,
) -> pd.DataFrame:
    behavior_root = artifact_root / str(config.raw["sources"]["baseline"]["behavior_relative_path"])
    type_order = [
        ("common_reward", True, 1, "Common + reward"),
        ("rare_reward", False, 1, "Rare + reward"),
        ("common_omission", True, 0, "Common + omission"),
        ("rare_omission", False, 0, "Rare + omission"),
    ]
    rows: list[dict[str, Any]] = []
    for model in config.models:
        for condition_order, condition in enumerate(config.raw["design"]["conditions"]):
            dataset = load_trial_dataset(
                behavior_root / condition / model.behavior_file,
                expected_model=model.raw_id,
                expected_condition=condition,
                expected_sessions=config.sessions,
                expected_trials=config.trials,
            )
            stay = dataset.a1[:, 1:] == dataset.a1[:, :-1]
            previous_common = dataset.transition_common[:, :-1]
            previous_reward = dataset.reward[:, :-1]
            for session_row, session_id in enumerate(dataset.global_session_index):
                total = 0
                for type_index, (type_id, common, reward, display) in enumerate(type_order):
                    mask = (previous_common[session_row] == common) & (
                        previous_reward[session_row] == reward
                    )
                    n_trials = int(mask.sum())
                    n_stay = int(stay[session_row, mask].sum())
                    if n_trials <= 0:
                        raise ValueError(
                            f"Empty stay cell for {model.id}/{condition}/session {session_id}/{type_id}"
                        )
                    total += n_trials
                    rows.append(
                        {
                            "model_id": model.id,
                            "model_display": model.display,
                            "model_order": model.order,
                            "model_raw_id": model.raw_id,
                            "condition": condition,
                            "condition_display": "CoT" if condition == "cot" else "No-CoT",
                            "condition_order": condition_order,
                            "global_session_index": int(session_id),
                            "environment_seed": int(dataset.environment_seed[session_row]),
                            "previous_trial_type": type_id,
                            "previous_trial_display": display,
                            "previous_trial_order": type_index,
                            "n_trials": n_trials,
                            "n_stay": n_stay,
                            "stay_probability": n_stay / n_trials,
                        }
                    )
                if total != int(config.raw["design"]["stay_trials_per_session"]):
                    raise ValueError("Stay trial types do not partition trials 2..250")
    frame = pd.DataFrame(rows).sort_values(
        ["model_order", "condition_order", "global_session_index", "previous_trial_order"]
    ).reset_index(drop=True)
    expected = len(config.models) * 2 * config.sessions * 4
    if len(frame) != expected:
        raise ValueError(f"Stay session rows {len(frame)} != {expected}")
    return frame


def _stay_metrics(stay: pd.DataFrame) -> pd.DataFrame:
    index = [
        "model_id",
        "model_display",
        "model_order",
        "condition",
        "condition_display",
        "condition_order",
        "global_session_index",
        "environment_seed",
    ]
    wide = stay.pivot(index=index, columns="previous_trial_type", values="stay_probability").reset_index()
    cr = wide["common_reward"]
    rr = wide["rare_reward"]
    co = wide["common_omission"]
    ro = wide["rare_omission"]
    wide["reward_main_effect"] = 0.5 * ((cr + rr) - (co + ro))
    wide["reward_transition_interaction"] = 0.5 * ((cr - rr) - (co - ro))
    return wide


def _stay_summaries(
    stay: pd.DataFrame,
    metrics: pd.DataFrame,
    config: Figure2V2Config,
    weights: np.ndarray,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, np.ndarray]]:
    models = [row.id for row in config.models]
    lookup = {row.id: row for row in config.models}
    conditions = list(config.raw["design"]["conditions"])
    trial_types = stay.sort_values("previous_trial_order")["previous_trial_type"].drop_duplicates().tolist()
    display = stay.drop_duplicates("previous_trial_type").set_index("previous_trial_type")["previous_trial_display"].to_dict()
    summary_rows: list[dict[str, Any]] = []
    contrast_rows: list[dict[str, Any]] = []
    arrays: dict[str, np.ndarray] = {"cluster_bootstrap_weights": weights}
    cubes: dict[str, np.ndarray] = {}
    for type_id in trial_types:
        cube = np.empty((4, 2, config.sessions), dtype=float)
        for mi, model in enumerate(models):
            for ci, condition in enumerate(conditions):
                values = stay.loc[
                    (stay.model_id == model)
                    & (stay.condition == condition)
                    & (stay.previous_trial_type == type_id)
                ].sort_values("global_session_index")["stay_probability"].to_numpy()
                cube[mi, ci] = values
        cubes[type_id] = cube
        draw = np.einsum("rs,mcs->rmc", weights, cube, optimize=True) / weights.sum(axis=1)[:, None, None]
        estimate = cube.mean(axis=2)
        for mi, model in enumerate(models):
            for ci, condition in enumerate(conditions):
                row_id = f"stay_summary__{type_id}__{model}__{condition}"
                arrays[row_id] = draw[:, mi, ci]
                summary_rows.append(
                    {
                        "row_id": row_id,
                        "previous_trial_type": type_id,
                        "previous_trial_display": display[type_id],
                        "scope": "model",
                        "model_id": model,
                        "model_display": lookup[model].display,
                        "condition": condition,
                        "condition_display": "CoT" if condition == "cot" else "No-CoT",
                        **_summary_payload(estimate[mi, ci], draw[:, mi, ci], config),
                    }
                )
        for ci, condition in enumerate(conditions):
            row_id = f"stay_summary__{type_id}__equal_model__{condition}"
            values = draw[:, :, ci].mean(axis=1)
            arrays[row_id] = values
            summary_rows.append(
                {
                    "row_id": row_id,
                    "previous_trial_type": type_id,
                    "previous_trial_display": display[type_id],
                    "scope": "equal_model",
                    "model_id": "equal_model",
                    "model_display": "Equal-model mean",
                    "condition": condition,
                    "condition_display": "CoT" if condition == "cot" else "No-CoT",
                    **_summary_payload(estimate[:, ci].mean(), values, config),
                }
            )

        for mi, model in enumerate(models + ["equal_model"]):
            if model == "equal_model":
                session_diff = (cube[:, 1, :] - cube[:, 0, :]).mean(axis=0)
            else:
                session_diff = cube[mi, 1, :] - cube[mi, 0, :]
            draws = _draw_mean(weights, session_diff)
            p_value = _centered_bootstrap_p(session_diff, weights)
            row_id = f"stay_contrast__{type_id}__{model}__cot_minus_nocot"
            arrays[row_id] = draws
            contrast_rows.append(
                {
                    "row_id": row_id,
                    "contrast_family": "four_previous_trial_types",
                    "estimand": "stay_probability",
                    "previous_trial_type": type_id,
                    "previous_trial_display": display[type_id],
                    "scope": "equal_model" if model == "equal_model" else "model",
                    "model_id": model,
                    "model_display": "Equal-model mean" if model == "equal_model" else lookup[model].display,
                    "contrast": "cot_minus_nocot",
                    "contrast_display": "CoT minus No-CoT",
                    "p_value_raw": p_value,
                    "p_value_adjusted": np.nan,
                    "p_adjustment": "holm_within_scope_across_four_trial_types",
                    **_summary_payload(session_diff.mean(), draws, config),
                }
            )
        # Holm correction is applied across trial types below, not across models.

    contrast_frame = pd.DataFrame(contrast_rows)
    for model in models + ["equal_model"]:
        mask = (contrast_frame.model_id == model) & (
            contrast_frame.contrast_family == "four_previous_trial_types"
        )
        contrast_frame.loc[mask, "p_value_adjusted"] = _holm(
            contrast_frame.loc[mask, "p_value_raw"].tolist()
        )

    metric_names = ["reward_main_effect", "reward_transition_interaction"]
    for metric in metric_names:
        cube = np.empty((4, 2, config.sessions), dtype=float)
        for mi, model in enumerate(models):
            for ci, condition in enumerate(conditions):
                cube[mi, ci] = metrics.loc[
                    (metrics.model_id == model) & (metrics.condition == condition)
                ].sort_values("global_session_index")[metric].to_numpy()
        for mi, model in enumerate(models + ["equal_model"]):
            session_diff = (
                (cube[:, 1] - cube[:, 0]).mean(axis=0)
                if model == "equal_model"
                else cube[mi, 1] - cube[mi, 0]
            )
            draws = _draw_mean(weights, session_diff)
            row_id = f"stay_contrast__{metric}__{model}__cot_minus_nocot"
            arrays[row_id] = draws
            contrast_frame.loc[len(contrast_frame)] = {
                "row_id": row_id,
                "contrast_family": "planned_reward_and_interaction",
                "estimand": metric,
                "previous_trial_type": "contrast",
                "previous_trial_display": metric.replace("_", " ").title(),
                "scope": "equal_model" if model == "equal_model" else "model",
                "model_id": model,
                "model_display": "Equal-model mean" if model == "equal_model" else lookup[model].display,
                "contrast": "cot_minus_nocot",
                "contrast_display": "CoT minus No-CoT",
                "p_value_raw": _centered_bootstrap_p(session_diff, weights),
                "p_value_adjusted": _centered_bootstrap_p(session_diff, weights),
                "p_adjustment": "none_prespecified_contrast",
                **_summary_payload(session_diff.mean(), draws, config),
            }
    return pd.DataFrame(summary_rows), contrast_frame, arrays


def _decomposition_session_table(
    config: Figure2V2Config,
    artifact_root: Path,
) -> pd.DataFrame:
    model_root = artifact_root / str(config.raw["sources"]["model_v2"]["run_relative_path"])
    model_lookup = {row.raw_id: row for row in config.models}
    controller_specs = config.raw["design"]["controllers"]
    rows: list[dict[str, Any]] = []
    seen: set[tuple[str, str, int]] = set()
    paths = sorted(model_root.glob("cells/*/outer_*/full/K*/outer_refit/activation_targets_test.npz"))
    for path in paths:
        summary = json.loads(path.with_name("fit_summary.json").read_text())
        raw_model = str(summary["model"])
        condition = str(summary["condition"])
        model = model_lookup.get(raw_model)
        if model is None or condition not in {"cot", "nocot"}:
            raise ValueError("Unexpected OOF fit model or condition")
        outer_fold = int(path.parts[-5].removeprefix("outer_"))
        selected_k = int(summary["k"])
        with np.load(path, allow_pickle=False) as target:
            sessions = target["global_session_index"][:, 0].astype(int)
            seeds = target["environment_seed"][:, 0].astype(int)
            advice = target["advice1_scaled"].astype(float)
            effective = target["effective_contribution1"].astype(float)
            if advice.shape != (10, config.trials, 4) or effective.shape != advice.shape:
                raise ValueError(f"Unexpected OOF target shape: {path}")
            for row_index, session_id in enumerate(sessions):
                key = (model.id, condition, int(session_id))
                if key in seen:
                    raise ValueError(f"Duplicate OOF session coverage: {key}")
                seen.add(key)
                for controller_order, spec in enumerate(controller_specs):
                    target_index = int(spec["target_index"])
                    a = float(np.mean(np.abs(advice[row_index, :, target_index])))
                    e = float(np.mean(np.abs(effective[row_index, :, target_index])))
                    if not np.isfinite([a, e]).all() or a <= float(config.raw["numerics"]["advice_tolerance"]):
                        raise ValueError(f"Invalid advice/influence for {key}/{spec['id']}")
                    g = e / a
                    if not np.isclose(a * g, e, rtol=0.0, atol=float(config.raw["numerics"]["identity_tolerance"])):
                        raise ValueError("E=A*G identity failure")
                    rows.append(
                        {
                            "model_id": model.id,
                            "model_display": model.display,
                            "model_order": model.order,
                            "model_raw_id": model.raw_id,
                            "condition": condition,
                            "condition_display": "CoT" if condition == "cot" else "No-CoT",
                            "condition_order": 1 if condition == "cot" else 0,
                            "global_session_index": int(session_id),
                            "environment_seed": int(seeds[row_index]),
                            "outer_fold": outer_fold,
                            "selected_k": selected_k,
                            "controller_id": str(spec["id"]),
                            "controller_display": str(spec["display"]),
                            "controller_order": controller_order,
                            "advice_strength": a,
                            "advice_weighted_gain": g,
                            "realized_influence": e,
                        }
                    )
    expected_sessions = len(config.models) * 2 * config.sessions
    if len(seen) != expected_sessions or len(rows) != expected_sessions * len(
        controller_specs
    ):
        raise ValueError("Incomplete OOF decomposition coverage")
    return pd.DataFrame(rows).sort_values(
        ["model_order", "condition_order", "global_session_index", "controller_order"]
    ).reset_index(drop=True)


def _decomposition_summaries(
    session: pd.DataFrame,
    config: Figure2V2Config,
    weights: np.ndarray,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, np.ndarray]]:
    models = [row.id for row in config.models]
    lookup = {row.id: row for row in config.models}
    conditions = list(config.raw["design"]["conditions"])
    controller_specs = list(config.raw["design"]["controllers"])
    controllers = [str(row["id"]) for row in controller_specs]
    controller_display = {
        str(row["id"]): str(row["display"]) for row in controller_specs
    }
    metrics = ["advice_strength", "advice_weighted_gain", "realized_influence"]
    summary_rows: list[dict[str, Any]] = []
    contrast_rows: list[dict[str, Any]] = []
    arrays: dict[str, np.ndarray] = {}
    metric_cubes: dict[str, np.ndarray] = {}
    for metric in metrics:
        cube = np.empty((4, 2, config.sessions, len(controllers)), dtype=float)
        for mi, model in enumerate(models):
            for ci, condition in enumerate(conditions):
                for ki, controller in enumerate(controllers):
                    cube[mi, ci, :, ki] = session.loc[
                        (session.model_id == model)
                        & (session.condition == condition)
                        & (session.controller_id == controller)
                    ].sort_values("global_session_index")[metric].to_numpy()
        metric_cubes[metric] = cube
        draw = np.einsum("rs,mcsk->rmck", weights, cube, optimize=True) / weights.sum(axis=1)[:, None, None, None]
        estimate = cube.mean(axis=2)
        for ki, controller in enumerate(controllers):
            for mi, model in enumerate(models):
                for ci, condition in enumerate(conditions):
                    row_id = f"decomp_summary__{controller}__{metric}__{model}__{condition}"
                    arrays[row_id] = draw[:, mi, ci, ki]
                    summary_rows.append(
                        {
                            "row_id": row_id,
                            "controller_id": controller,
                            "controller_display": controller_display[controller],
                            "metric": metric,
                            "scope": "model",
                            "model_id": model,
                            "model_display": lookup[model].display,
                            "condition": condition,
                            "condition_display": "CoT" if condition == "cot" else "No-CoT",
                            **_summary_payload(estimate[mi, ci, ki], draw[:, mi, ci, ki], config),
                        }
                    )
            for ci, condition in enumerate(conditions):
                row_id = f"decomp_summary__{controller}__{metric}__equal_model__{condition}"
                values = draw[:, :, ci, ki].mean(axis=1)
                arrays[row_id] = values
                summary_rows.append(
                    {
                        "row_id": row_id,
                        "controller_id": controller,
                        "controller_display": controller_display[controller],
                        "metric": metric,
                        "scope": "equal_model",
                        "model_id": "equal_model",
                        "model_display": "Equal-model mean",
                        "condition": condition,
                        "condition_display": "CoT" if condition == "cot" else "No-CoT",
                        **_summary_payload(estimate[:, ci, ki].mean(), values, config),
                    }
                )
            for mi, model in enumerate(models + ["equal_model"]):
                diff = (
                    (cube[:, 1, :, ki] - cube[:, 0, :, ki]).mean(axis=0)
                    if model == "equal_model"
                    else cube[mi, 1, :, ki] - cube[mi, 0, :, ki]
                )
                draws = _draw_mean(weights, diff)
                row_id = f"decomp_contrast__{controller}__{metric}__{model}__cot_minus_nocot"
                arrays[row_id] = draws
                contrast_rows.append(
                    {
                        "row_id": row_id,
                        "controller_id": controller,
                        "controller_display": controller_display[controller],
                        "metric": metric,
                        "scope": "equal_model" if model == "equal_model" else "model",
                        "model_id": model,
                        "model_display": "Equal-model mean" if model == "equal_model" else lookup[model].display,
                        "contrast": "cot_minus_nocot",
                        "contrast_display": "CoT minus No-CoT",
                        **_summary_payload(diff.mean(), draws, config),
                    }
                )

    e = metric_cubes["realized_influence"]
    mbr_index = controllers.index("mbr")
    mfr_index = controllers.index("mfr")
    for mi, model in enumerate(models + ["equal_model"]):
        diff = (
            ((e[:, 1, :, mfr_index] - e[:, 0, :, mfr_index]) - (e[:, 1, :, mbr_index] - e[:, 0, :, mbr_index])).mean(axis=0)
            if model == "equal_model"
            else (e[mi, 1, :, mfr_index] - e[mi, 0, :, mfr_index]) - (e[mi, 1, :, mbr_index] - e[mi, 0, :, mbr_index])
        )
        draws = _draw_mean(weights, diff)
        row_id = f"decomp_contrast__mfr_minus_mbr__delta_realized_influence__{model}"
        arrays[row_id] = draws
        contrast_rows.append(
            {
                "row_id": row_id,
                "controller_id": "mfr_minus_mbr",
                "controller_display": "Past-outcome learning minus future planning",
                "metric": "delta_realized_influence_difference",
                "scope": "equal_model" if model == "equal_model" else "model",
                "model_id": model,
                "model_display": "Equal-model mean" if model == "equal_model" else lookup[model].display,
                "contrast": "delta_mfr_minus_delta_mbr",
                "contrast_display": "CoT change in MFr minus CoT change in MBr",
                **_summary_payload(diff.mean(), draws, config),
            }
        )

    for comparator in config.raw["design"].get("dominance_comparators", []):
        comparator = str(comparator)
        if comparator not in controllers or comparator == "mbr":
            raise ValueError(f"Invalid MBr dominance comparator: {comparator}")
        comparator_index = controllers.index(comparator)
        values = (
            e[:, 1, :, mbr_index] - e[:, 1, :, comparator_index]
        ).mean(axis=0)
        draws = _draw_mean(weights, values)
        row_id = f"decomp_contrast__mbr_minus_{comparator}__cot_realized_influence"
        arrays[row_id] = draws
        contrast_rows.append(
            {
                "row_id": row_id,
                "controller_id": f"mbr_minus_{comparator}",
                "controller_display": (
                    f"Transition planning minus {controller_display[comparator]}"
                ),
                "metric": "cot_realized_influence_difference",
                "scope": "equal_model",
                "model_id": "equal_model",
                "model_display": "Equal-model mean",
                "contrast": f"cot_mbr_minus_{comparator}",
                "contrast_display": (
                    f"CoT MBr fitted influence minus CoT {comparator.upper()} influence"
                ),
                **_summary_payload(values.mean(), draws, config),
            }
        )
    return pd.DataFrame(summary_rows), pd.DataFrame(contrast_rows), arrays


def _write_npz(path: Path, arrays: dict[str, np.ndarray]) -> None:
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for name in sorted(arrays):
            buffer = io.BytesIO()
            np.lib.format.write_array(buffer, np.asarray(arrays[name]), allow_pickle=False)
            info = zipfile.ZipInfo(f"{name}.npy", date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o600 << 16
            archive.writestr(info, buffer.getvalue())


def _data_dictionary(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows: list[dict[str, str]] = []
    for filename, frame in frames.items():
        for column in frame.columns:
            if column not in COLUMN_METADATA:
                raise ValueError(f"Missing source-data definition for {filename}:{column}")
            description, unit = COLUMN_METADATA[column]
            rows.append(
                {
                    "file": filename,
                    "column": column,
                    "dtype": str(frame[column].dtype),
                    "unit": unit,
                    "description": description,
                }
            )
    return pd.DataFrame(rows)


def _panel_index(config: Figure2V2Config) -> pd.DataFrame:
    controller_ids = [
        str(row["id"]).upper() for row in config.raw["design"]["controllers"]
    ]
    controller_filter = ", ".join(controller_ids)
    return pd.DataFrame(
        [
            {
                "panel": "2a",
                "role": "Observed Stage-1 stay behavior",
                "session_file": "figure2v2_stay_session.csv",
                "summary_file": "figure2v2_stay_summary.csv",
                "contrast_file": "figure2v2_stay_contrasts.csv",
                "filter": "all four previous-trial types; CoT and No-CoT",
                "estimand": "Stage-1 stay probability and direct CoT-minus-No-CoT contrasts",
                "unit": "proportion or probability difference",
                "statistical_unit": "matched global-session/environment-seed cluster",
                "claim_role": "Shows the behavioral pattern before model decomposition",
            },
            {
                "panel": "2b",
                "role": "OOF controller influence decomposition",
                "session_file": "figure2v2_decomposition_session.csv",
                "summary_file": "figure2v2_decomposition_summary.csv",
                "contrast_file": "figure2v2_decomposition_contrasts.csv",
                "filter": (
                    f"{controller_filter}; advice strength, advice-weighted gain, "
                    "realized influence"
                ),
                "estimand": "E equals A times G and direct change in MFr minus direct change in MBr",
                "unit": "scaled advice and Stage-1 logit units",
                "statistical_unit": "matched global-session/environment-seed cluster",
                "claim_role": "Explains whether CoT changes available advice, choice gain, or both",
            },
            {
                "panel": "2c",
                "role": "Unique held-out planning information",
                "session_file": "figure2v2_planning_session.csv",
                "summary_file": "figure2v2_planning_summary.csv",
                "contrast_file": "figure2v2_planning_summary.csv",
                "filter": "estimand=delta_stage1_ll_mbr_per_trial; contrast=cot_minus_nocot",
                "estimand": "Direct CoT change in refitted full-minus-no-MBr held-out Stage-1 CVLL",
                "unit": "natural-log units per valid Stage-1 trial",
                "statistical_unit": "matched global-session/environment-seed cluster",
                "claim_role": "Tests whether planning adds unique prediction and shows heterogeneity",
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


def build_figure2_v2_source_data(
    *,
    config_path: str | Path,
    artifact_root: str | Path,
    output_dir: str | Path,
    repo_root: str | Path,
) -> dict[str, Any]:
    config = Figure2V2Config.load(config_path)
    artifact = Path(artifact_root)
    output = Path(output_dir)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite source-data output: {output}")
    output.mkdir(parents=True)
    verified = _verify_inputs(config, artifact)
    weights = _bootstrap_weights(config)
    stay_session = _stay_session_table(config, artifact)
    stay_metrics = _stay_metrics(stay_session)
    stay_summary, stay_contrasts, stay_arrays = _stay_summaries(
        stay_session, stay_metrics, config, weights
    )
    decomp_session = _decomposition_session_table(config, artifact)
    decomp_summary, decomp_contrasts, decomp_arrays = _decomposition_summaries(
        decomp_session, config, weights
    )
    planning_spec = config.raw["sources"]["planning"]
    planning_root = artifact / str(planning_spec["run_relative_path"])
    planning_session = pd.read_csv(planning_root / str(planning_spec["session_file"]))
    planning_summary = pd.read_csv(planning_root / str(planning_spec["summary_file"]))
    frames = {
        "figure2v2_stay_session.csv": stay_session,
        "figure2v2_stay_metrics.csv": stay_metrics,
        "figure2v2_stay_summary.csv": stay_summary,
        "figure2v2_stay_contrasts.csv": stay_contrasts,
        "figure2v2_decomposition_session.csv": decomp_session,
        "figure2v2_decomposition_summary.csv": decomp_summary,
        "figure2v2_decomposition_contrasts.csv": decomp_contrasts,
        "figure2v2_planning_session.csv": planning_session,
        "figure2v2_planning_summary.csv": planning_summary,
    }
    dictionary = _data_dictionary(frames)
    panel_index = _panel_index(config)
    frames["figure2v2_data_dictionary.csv"] = dictionary
    frames["figure2v2_panel_index.csv"] = panel_index
    planning_copies = {
        "figure2v2_planning_session.csv": planning_root / str(planning_spec["session_file"]),
        "figure2v2_planning_summary.csv": planning_root / str(planning_spec["summary_file"]),
    }
    for filename, frame in frames.items():
        if filename in planning_copies:
            shutil.copyfile(planning_copies[filename], output / filename)
        else:
            frame.to_csv(output / filename, index=False)
    arrays = {**stay_arrays, **decomp_arrays}
    _write_npz(output / "figure2v2_bootstrap_draws.npz", arrays)
    counts = {filename: len(frame) for filename, frame in frames.items()}
    identity_error = float(
        np.max(
            np.abs(
                decomp_session["advice_strength"]
                * decomp_session["advice_weighted_gain"]
                - decomp_session["realized_influence"]
            )
        )
    )
    metadata = {
        "schema_version": 2,
        "issue": 23,
        "figure": 2,
        "lifecycle_status": "completed",
        "paper_facing": False,
        "producer_git_commit": _git_commit(Path(repo_root)),
        "config_sha256": config.sha256,
        "verified_inputs": verified,
        "bootstrap": config.raw["bootstrap"],
        "counts": counts,
        "max_abs_e_minus_a_times_g": identity_error,
        "structural_exclusion": "Trial 1 only; no previous trial exists",
    }
    (output / "figure2v2_metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n"
    )
    scientific_files = sorted(path.name for path in output.iterdir())
    if set(scientific_files) != set(SCIENTIFIC_OUTPUTS):
        raise ValueError(f"Scientific output contract mismatch: {scientific_files}")
    checksums = {name: file_sha256(output / name) for name in scientific_files}
    (output / "checksums.sha256").write_text(
        "".join(f"{digest}  {name}\n" for name, digest in sorted(checksums.items()))
    )
    return metadata
