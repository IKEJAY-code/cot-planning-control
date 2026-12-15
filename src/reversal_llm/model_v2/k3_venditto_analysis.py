"""Venditto-style descriptive state analysis for frozen Issue-35 K3 fits."""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from .config import file_sha256, load_yaml
from .core import full_inference
from .cv import outer_fold_ids
from .data import TrialDataset, load_trial_dataset
from .fit import FitResult
from .fixed_k import FixedKRefitConfig
from .k3_analysis import _fit_path, _load_fit_index
from .k5_analysis import CONTROLLERS, functional_state_profiles
from .provenance import git_state, runtime_versions, verify_checksums, write_checksums


WEIGHT_FIELDS = ("beta_mbr", "beta_mfr", "beta_mbc", "beta_mfc")
STATE_LABELS = ("S1", "S2", "S3")


def _resolved_path(value: str, *, config_dir: Path, field: str) -> Path:
    import os

    expanded = os.path.expandvars(value)
    if "$" in expanded:
        raise ValueError(f"Unresolved environment variable in {field}: {value}")
    path = Path(expanded)
    return (config_dir / path).resolve() if not path.is_absolute() else path.resolve()


@dataclass(frozen=True)
class VendittoK3AnalysisConfig:
    path: Path
    sha256: str
    raw: dict[str, Any]
    refit: FixedKRefitConfig
    fixed_run_root: Path
    primary_run_root: Path
    output_root: Path
    tie_tolerance: float
    bootstrap_replicates: int
    bootstrap_seed: int
    temporal_bins: dict[str, tuple[int, int]]

    @classmethod
    def load(cls, path: str | Path) -> "VendittoK3AnalysisConfig":
        source = Path(path).resolve()
        raw = load_yaml(source)
        if (
            raw.get("run_kind") != "model_v2_fixed_k3_venditto_state_analysis"
            or raw.get("issue") != 35
            or raw.get("status") != "frozen_for_execution"
        ):
            raise ValueError("Config is not the frozen Issue-35 Venditto-style contract")
        refit = FixedKRefitConfig.load(
            _resolved_path(
                raw["fixed_k_refit_config"],
                config_dir=source.parent,
                field="fixed_k_refit_config",
            )
        )
        analysis = raw["analysis"]
        order = analysis["canonical_order"]
        expected_order = {
            "state_1": "highest_initial_state_probability",
            "state_2": "highest_beta_mbr_among_remaining_states",
            "state_3": "remaining_state",
        }
        if (
            refit.issue != 35
            or refit.k != 3
            or analysis.get("candidate") != "full"
            or int(analysis.get("k", -1)) != 3
            or tuple(analysis.get("outer_folds", ())) != (0, 1, 2, 3, 4)
            or tuple(analysis.get("controllers", ())) != CONTROLLERS
            or any(order.get(key) != value for key, value in expected_order.items())
        ):
            raise ValueError("Venditto-style K3 analysis differs from the frozen contract")
        reporting = raw["reporting"]
        if (
            reporting.get("ordering_scope")
            != "descriptive_venditto_style_not_frozen_predictive_state_rank"
            or not reporting.get("non_tautological_properties_must_be_reported_separately")
            or not reporting.get("folds_are_not_independent_replicates")
        ):
            raise ValueError("Venditto-style reporting boundary was weakened")
        bins = {
            name: (int(bounds[0]), int(bounds[1]))
            for name, bounds in analysis["temporal_state_summary"]["trial_bins"].items()
        }
        if bins != {"early": (1, 83), "middle": (84, 167), "late": (168, 250)}:
            raise ValueError("Unexpected temporal bins")
        return cls(
            path=source,
            sha256=file_sha256(source),
            raw=raw,
            refit=refit,
            fixed_run_root=_resolved_path(
                raw["fixed_k_run"]["root"],
                config_dir=source.parent,
                field="fixed_k_run.root",
            ),
            primary_run_root=_resolved_path(
                raw["primary_run"]["root"],
                config_dir=source.parent,
                field="primary_run.root",
            ),
            output_root=_resolved_path(
                raw["output_root"], config_dir=source.parent, field="output_root"
            ),
            tie_tolerance=float(order["tie_tolerance"]),
            bootstrap_replicates=int(analysis["bootstrap_replicates"]),
            bootstrap_seed=int(analysis["bootstrap_seed"]),
            temporal_bins=bins,
        )


def venditto_canonical_order(
    initial_probability: np.ndarray,
    beta_mbr: np.ndarray,
    *,
    tie_tolerance: float,
) -> np.ndarray:
    """Return S1=highest pi, S2=highest remaining MBr, S3=remaining."""

    pi = np.asarray(initial_probability, dtype=np.float64)
    mbr = np.asarray(beta_mbr, dtype=np.float64)
    if pi.shape != (3,) or mbr.shape != (3,):
        raise ValueError("Venditto ordering requires exactly three states")
    if not np.all(np.isfinite(pi)) or not np.all(np.isfinite(mbr)):
        raise ValueError("Venditto ordering received non-finite parameters")
    descending_pi = np.argsort(-pi, kind="stable")
    if pi[descending_pi[0]] - pi[descending_pi[1]] <= tie_tolerance:
        raise ValueError("Initial-state probability tie prevents Venditto ordering")
    state_1 = int(descending_pi[0])
    remaining = [state for state in range(3) if state != state_1]
    if abs(mbr[remaining[0]] - mbr[remaining[1]]) <= tie_tolerance:
        raise ValueError("Remaining-state MBr tie prevents Venditto ordering")
    remaining.sort(key=lambda state: mbr[state], reverse=True)
    return np.asarray([state_1, remaining[0], remaining[1]], dtype=np.int64)


def _run_lengths(path: np.ndarray, state: int) -> list[int]:
    lengths: list[int] = []
    current = 0
    for value in path:
        if int(value) == state:
            current += 1
        elif current:
            lengths.append(current)
            current = 0
    if current:
        lengths.append(current)
    return lengths


def _temporal_bin_mask(trials: int, bounds: tuple[int, int]) -> np.ndarray:
    start, stop = bounds
    rounds = np.arange(1, trials + 1)
    return (rounds >= start) & (rounds <= stop)


def _analyze_fit(
    fit: FitResult,
    train: TrialDataset,
    test: TrialDataset,
    *,
    tie_tolerance: float,
    temporal_bins: dict[str, tuple[int, int]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    valid = [record for record in fit.restarts if record.valid]
    best = min(valid, key=lambda record: (record.objective, record.index))
    vector = np.asarray(best.final_vector, dtype=np.float64)
    params = fit.layout.constrained_numpy(vector)
    order = venditto_canonical_order(
        np.asarray(params["pi"]),
        np.asarray(params["beta_mbr"]),
        tie_tolerance=tie_tolerance,
    )
    inverse_order = np.empty(3, dtype=np.int64)
    inverse_order[order] = np.arange(3)

    train_inferred = full_inference(vector, fit.layout, train.as_jax_dict())
    test_inferred = full_inference(vector, fit.layout, test.as_jax_dict())
    functional, archetypes = functional_state_profiles(
        train_inferred, params, tie_tolerance=1e-12
    )
    shares = functional / np.maximum(functional.sum(axis=1, keepdims=True), 1e-12)
    train_gamma = np.asarray(train_inferred["smoothed"], dtype=np.float64)
    test_gamma = np.asarray(test_inferred["smoothed"], dtype=np.float64)
    test_viterbi = np.asarray(test_inferred["viterbi"], dtype=np.int64)
    transition = np.asarray(params["transition"], dtype=np.float64)
    pi = np.asarray(params["pi"], dtype=np.float64)
    rounds = np.arange(1, test.n_trials + 1, dtype=np.float64)

    state_rows: list[dict[str, Any]] = []
    session_rows: list[dict[str, Any]] = []
    temporal_rows: list[dict[str, Any]] = []
    for canonical_index, optimizer_state in enumerate(order):
        label = STATE_LABELS[canonical_index]
        train_mass = float(train_gamma[:, :, optimizer_state].sum())
        test_mass = float(test_gamma[:, :, optimizer_state].sum())
        if train_mass <= 0 or test_mass <= 0:
            raise ValueError("A Venditto-ordered state has zero posterior mass")
        row: dict[str, Any] = {
            "canonical_state": label,
            "canonical_rank": canonical_index + 1,
            "optimizer_state": int(optimizer_state),
            "ordering_role": (
                "highest_initial_probability"
                if canonical_index == 0
                else "higher_remaining_beta_mbr"
                if canonical_index == 1
                else "remaining_state"
            ),
            "initial_state_probability": float(pi[optimizer_state]),
            "train_smoothed_occupancy": float(train_gamma[:, :, optimizer_state].mean()),
            "oof_smoothed_occupancy": float(test_gamma[:, :, optimizer_state].mean()),
            "self_transition_probability": float(transition[optimizer_state, optimizer_state]),
            "oof_temporal_center_round": float(
                (test_gamma[:, :, optimizer_state] * rounds[None, :]).sum() / test_mass
            ),
            "functional_archetype": CONTROLLERS[int(archetypes[optimizer_state])],
            "total_absolute_functional_influence": float(functional[optimizer_state].sum()),
        }
        for controller_index, (controller, field) in enumerate(
            zip(CONTROLLERS, WEIGHT_FIELDS, strict=True)
        ):
            row[f"beta_{controller}"] = float(np.asarray(params[field])[optimizer_state])
            row[f"{controller}_functional_abs_logit"] = float(
                functional[optimizer_state, controller_index]
            )
            row[f"{controller}_functional_share"] = float(
                shares[optimizer_state, controller_index]
            )
        for destination_index, destination_state in enumerate(order):
            row[f"transition_to_{STATE_LABELS[destination_index]}"] = float(
                transition[optimizer_state, destination_state]
            )
        for name, bounds in temporal_bins.items():
            mask = _temporal_bin_mask(test.n_trials, bounds)
            row[f"oof_{name}_occupancy"] = float(
                test_gamma[:, mask, optimizer_state].mean()
            )
        state_rows.append(row)

        for session in range(test.n_sessions):
            posterior = test_gamma[session, :, optimizer_state]
            mass = float(posterior.sum())
            lengths = _run_lengths(test_viterbi[session], int(optimizer_state))
            session_row: dict[str, Any] = {
                "global_session_index": int(test.global_session_index[session]),
                "environment_seed": int(test.environment_seed[session]),
                "canonical_state": label,
                "canonical_rank": canonical_index + 1,
                "smoothed_occupancy": float(posterior.mean()),
                "temporal_center_round": (
                    float((posterior * rounds).sum() / mass) if mass > 0 else np.nan
                ),
                "viterbi_occupancy": float(
                    np.mean(test_viterbi[session] == optimizer_state)
                ),
                "viterbi_mean_dwell": float(np.mean(lengths)) if lengths else np.nan,
                "viterbi_run_count": len(lengths),
            }
            for name, bounds in temporal_bins.items():
                mask = _temporal_bin_mask(test.n_trials, bounds)
                session_row[f"{name}_occupancy"] = float(posterior[mask].mean())
            session_rows.append(session_row)
            for round_index, probability in enumerate(posterior, start=1):
                temporal_rows.append(
                    {
                        "global_session_index": int(test.global_session_index[session]),
                        "environment_seed": int(test.environment_seed[session]),
                        "round": round_index,
                        "canonical_state": label,
                        "canonical_rank": canonical_index + 1,
                        "smoothed_probability": float(probability),
                        "viterbi_active": int(
                            test_viterbi[session, round_index - 1] == optimizer_state
                        ),
                    }
                )

    by_state = {row["canonical_state"]: row for row in state_rows}
    s1, s2, s3 = (by_state[label] for label in STATE_LABELS)
    contrast_row = {
        "best_restart": best.index,
        "s1_pi_minus_s2_pi": s1["initial_state_probability"]
        - s2["initial_state_probability"],
        "s1_pi_minus_s3_pi": s1["initial_state_probability"]
        - s3["initial_state_probability"],
        "s2_beta_MBr_minus_s3": s2["beta_MBr"] - s3["beta_MBr"],
        "s2_beta_MBr_minus_s1": s2["beta_MBr"] - s1["beta_MBr"],
        "s1_beta_MBc_minus_s2": s1["beta_MBc"] - s2["beta_MBc"],
        "s1_beta_MBc_minus_s3": s1["beta_MBc"] - s3["beta_MBc"],
        "s3_beta_MBc_minus_s2": s3["beta_MBc"] - s2["beta_MBc"],
        "s3_beta_MFc_minus_s2": s3["beta_MFc"] - s2["beta_MFc"],
        "s3_beta_MFr_minus_s2": s3["beta_MFr"] - s2["beta_MFr"],
        "s1_to_s2_minus_s1_to_s3": s1["transition_to_S2"]
        - s1["transition_to_S3"],
        "s2_temporal_center_minus_s1": s2["oof_temporal_center_round"]
        - s1["oof_temporal_center_round"],
        "s3_temporal_center_minus_s2": s3["oof_temporal_center_round"]
        - s2["oof_temporal_center_round"],
        "s3_late_minus_early_occupancy": s3["oof_late_occupancy"]
        - s3["oof_early_occupancy"],
        "s2_MBr_functional_minus_s1": s2["MBr_functional_abs_logit"]
        - s1["MBr_functional_abs_logit"],
        "s2_MBr_functional_minus_s3": s2["MBr_functional_abs_logit"]
        - s3["MBr_functional_abs_logit"],
    }
    return state_rows, session_rows, temporal_rows, contrast_row


def _model_summaries(state_profiles: pd.DataFrame, contrasts: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    profile_numeric = [
        column
        for column in state_profiles.columns
        if column
        not in {
            "model",
            "condition",
            "outer_fold",
            "canonical_state",
            "canonical_rank",
            "optimizer_state",
            "ordering_role",
            "functional_archetype",
            "restart",
        }
        and pd.api.types.is_numeric_dtype(state_profiles[column])
    ]
    model_states = (
        state_profiles.groupby(["model", "condition", "canonical_state", "canonical_rank"], as_index=False)[profile_numeric]
        .median()
        .sort_values(["condition", "model", "canonical_rank"])
    )
    contrast_numeric = [
        column
        for column in contrasts.columns
        if column not in {"model", "condition", "outer_fold", "best_restart"}
    ]
    model_contrasts = (
        contrasts.groupby(["model", "condition"], as_index=False)[contrast_numeric]
        .median()
        .sort_values(["condition", "model"])
    )
    return model_states, model_contrasts


def _cross_model_contrast_summary(model_contrasts: pd.DataFrame) -> pd.DataFrame:
    value_columns = [
        column
        for column in model_contrasts.columns
        if column not in {"model", "condition"}
    ]
    guaranteed = {
        "s1_pi_minus_s2_pi",
        "s1_pi_minus_s3_pi",
        "s2_beta_MBr_minus_s3",
    }
    rows: list[dict[str, Any]] = []
    for condition, frame in model_contrasts.groupby("condition"):
        for metric in value_columns:
            values = frame[metric].to_numpy(dtype=np.float64)
            rows.append(
                {
                    "condition": condition,
                    "contrast": metric,
                    "equal_model_mean": float(np.mean(values)),
                    "cross_model_median": float(np.median(values)),
                    "cross_model_minimum": float(np.min(values)),
                    "cross_model_maximum": float(np.max(values)),
                    "models_positive": int(np.sum(values > 0)),
                    "models_negative": int(np.sum(values < 0)),
                    "models_total": len(values),
                    "ordering_guaranteed": metric in guaranteed,
                    "inferential_p_value": "not_computed_four_models_folds_not_replicates",
                }
            )
    return pd.DataFrame(rows)


def _temporal_summary(temporal: pd.DataFrame) -> pd.DataFrame:
    model_round = (
        temporal.groupby(
            ["model", "condition", "canonical_state", "canonical_rank", "round"],
            as_index=False,
        )[["smoothed_probability", "viterbi_active"]]
        .mean()
        .rename(
            columns={
                "smoothed_probability": "model_mean_smoothed_probability",
                "viterbi_active": "model_mean_viterbi_active",
            }
        )
    )
    return (
        model_round.groupby(
            ["condition", "canonical_state", "canonical_rank", "round"], as_index=False
        )[["model_mean_smoothed_probability", "model_mean_viterbi_active"]]
        .mean()
        .rename(
            columns={
                "model_mean_smoothed_probability": "equal_model_mean_smoothed_probability",
                "model_mean_viterbi_active": "equal_model_mean_viterbi_active",
            }
        )
    )


def _matched_cluster_bootstrap(
    session_states: pd.DataFrame, *, replicates: int, seed: int
) -> pd.DataFrame:
    metrics = (
        "smoothed_occupancy",
        "temporal_center_round",
        "viterbi_occupancy",
        "early_occupancy",
        "middle_occupancy",
        "late_occupancy",
    )
    cluster_fields = ["global_session_index", "environment_seed"]
    clusters = (
        session_states[cluster_fields]
        .drop_duplicates()
        .sort_values(cluster_fields)
    )
    if len(clusters) != 50:
        raise ValueError("Venditto bootstrap requires 50 matched session/environment clusters")
    index = pd.MultiIndex.from_frame(clusters)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(clusters), size=(replicates, len(clusters)))
    rows: list[dict[str, Any]] = []
    for canonical_state in STATE_LABELS:
        state_frame = session_states[
            session_states["canonical_state"] == canonical_state
        ]
        for metric in metrics:
            values: dict[str, np.ndarray] = {}
            bootstrap: dict[str, np.ndarray] = {}
            for condition in ("nocot", "cot"):
                pivot = (
                    state_frame[state_frame["condition"] == condition]
                    .pivot(index=cluster_fields, columns="model", values=metric)
                    .reindex(index)
                )
                if pivot.shape != (50, 4) or pivot.isna().any().any():
                    raise ValueError(
                        f"Incomplete matched state matrix for {canonical_state}/{metric}/{condition}"
                    )
                values[condition] = pivot.to_numpy(dtype=np.float64).mean(axis=1)
                bootstrap[condition] = values[condition][draws].mean(axis=1)
            difference = bootstrap["cot"] - bootstrap["nocot"]
            rows.append(
                {
                    "canonical_state": canonical_state,
                    "metric": metric,
                    "nocot_equal_model_mean": float(values["nocot"].mean()),
                    "cot_equal_model_mean": float(values["cot"].mean()),
                    "cot_minus_nocot": float(
                        values["cot"].mean() - values["nocot"].mean()
                    ),
                    "cot_minus_nocot_ci_low": float(np.quantile(difference, 0.025)),
                    "cot_minus_nocot_ci_high": float(np.quantile(difference, 0.975)),
                    "bootstrap_replicates": replicates,
                    "bootstrap_seed": seed,
                    "bootstrap_unit": "matched_global_session_environment_seed_cluster",
                    "n_clusters": 50,
                    "n_models": 4,
                    "interval_type": "percentile_95_confidence_interval_conditional_on_fitted_oof_segmentation",
                }
            )
    return pd.DataFrame(rows)


def run_venditto_k3_analysis(
    config_path: str | Path, *, repo_root: str | Path, command: list[str]
) -> Path:
    config = VendittoK3AnalysisConfig.load(config_path)
    state = git_state(repo_root)
    if state["dirty"]:
        raise RuntimeError("Commit Venditto-style analysis code and config before execution")
    output = config.output_root / f"{date.today():%Y%m%d}_35_venditto-k3_{state['short_commit']}"
    if output.exists():
        if (output / "_SUCCESS").exists():
            verify_checksums(output)
            return output
        raise RuntimeError(f"Refusing to overwrite incomplete analysis output: {output}")
    output.mkdir(parents=True)
    shutil.copy2(config.path, output / "analysis_config.snapshot.yaml")
    shutil.copy2(config.refit.path, output / "fixed_k_refit_config.snapshot.yaml")
    manifest = {
        "schema_version": 1,
        "analysis": "model_v2_fixed_k3_venditto_state_analysis",
        "issue": 35,
        "status": "running",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "command": command,
        "git": state,
        "packages": runtime_versions(),
        "analysis_config_sha256": config.sha256,
        "fixed_k_run": config.raw["fixed_k_run"],
        "primary_run": config.raw["primary_run"],
        "invalid_or_excluded_sessions": 0,
    }
    (output / "run_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True))

    fit_index = _load_fit_index(config)  # type: ignore[arg-type]
    state_rows: list[dict[str, Any]] = []
    session_rows: list[dict[str, Any]] = []
    temporal_rows: list[dict[str, Any]] = []
    contrast_rows: list[dict[str, Any]] = []
    tasks = [
        (cell, fit_index[(cell.model, cell.condition, outer)], outer)
        for cell in config.refit.cells
        for outer in config.refit.outer_folds
    ]
    for cell, item, outer in tqdm(
        tasks, desc="Venditto-style K3", unit="fit", dynamic_ncols=True
    ):
        dataset = load_trial_dataset(
            cell.input_jsonl,
            expected_model=cell.model,
            expected_condition=cell.condition,
            expected_sessions=50,
            expected_trials=250,
        )
        folds = outer_fold_ids(dataset.global_session_index)
        train = dataset.subset(np.flatnonzero(folds != outer))
        test = dataset.subset(np.flatnonzero(folds == outer))
        fit = FitResult.load(_fit_path(config, item))  # type: ignore[arg-type]
        states, sessions, temporal, contrasts = _analyze_fit(
            fit,
            train,
            test,
            tie_tolerance=config.tie_tolerance,
            temporal_bins=config.temporal_bins,
        )
        base = {"model": cell.model, "condition": cell.condition, "outer_fold": outer}
        best_restart = contrasts["best_restart"]
        state_rows.extend([{**base, "restart": best_restart, **row} for row in states])
        session_rows.extend([{**base, **row} for row in sessions])
        temporal_rows.extend([{**base, **row} for row in temporal])
        contrast_rows.append({**base, **contrasts})

    state_profiles = pd.DataFrame(state_rows)
    session_states = pd.DataFrame(session_rows)
    temporal = pd.DataFrame(temporal_rows)
    contrasts = pd.DataFrame(contrast_rows)
    model_states, model_contrasts = _model_summaries(state_profiles, contrasts)
    cross_model_contrasts = _cross_model_contrast_summary(model_contrasts)
    temporal_equal_model = _temporal_summary(temporal)
    bootstrap = _matched_cluster_bootstrap(
        session_states,
        replicates=config.bootstrap_replicates,
        seed=config.bootstrap_seed,
    )
    tables = {
        "venditto_canonical_state_profiles.csv": state_profiles,
        "venditto_fit_contrasts.csv": contrasts,
        "venditto_model_state_profiles.csv": model_states,
        "venditto_model_contrasts.csv": model_contrasts,
        "venditto_cross_model_contrast_summary.csv": cross_model_contrasts,
        "venditto_oof_session_states.csv": session_states,
        "venditto_oof_temporal_states.csv.gz": temporal,
        "venditto_equal_model_temporal_summary.csv": temporal_equal_model,
        "venditto_matched_cluster_bootstrap.csv": bootstrap,
    }
    for name, frame in tables.items():
        frame.to_csv(
            output / name,
            index=False,
            compression="gzip" if name.endswith(".gz") else None,
        )

    non_tautological = cross_model_contrasts[
        ~cross_model_contrasts["ordering_guaranteed"]
    ]
    summary = {
        "status": "completed",
        "fits": int(contrasts.shape[0]),
        "models": int(model_contrasts["model"].nunique()),
        "conditions": sorted(model_contrasts["condition"].unique()),
        "oof_sessions": int(
            session_states[["model", "condition", "global_session_index"]]
            .drop_duplicates()
            .shape[0]
        ),
        "oof_session_state_rows": int(session_states.shape[0]),
        "oof_temporal_state_rows": int(temporal.shape[0]),
        "bootstrap_rows": int(bootstrap.shape[0]),
        "ordering_guaranteed_contrasts": sorted(
            cross_model_contrasts.loc[
                cross_model_contrasts["ordering_guaranteed"], "contrast"
            ].unique()
        ),
        "non_tautological_four_of_four_positive": non_tautological.loc[
            non_tautological["models_positive"] == 4, ["condition", "contrast"]
        ].to_dict("records"),
        "non_tautological_four_of_four_negative": non_tautological.loc[
            non_tautological["models_negative"] == 4, ["condition", "contrast"]
        ].to_dict("records"),
        "state_identity_scope": "venditto_style_descriptive_functional_order",
        "restart_gate_role": "optimization_diagnostic_not_state_existence_test",
        "external_validation": "pending_separate_issue_contract",
    }
    (output / "analysis_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
    manifest.update(
        {
            "status": "completed",
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
            "output_rows": {name: int(len(frame)) for name, frame in tables.items()},
        }
    )
    (output / "run_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True))
    (output / "_SUCCESS").write_text("complete\n")
    write_checksums(output)
    verify_checksums(output)
    return output
