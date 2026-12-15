"""Issue-35 parsimonious fixed-K3 anatomy and topology comparison."""

from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from .alignment import audit_restart_alignment
from .config import file_sha256, load_yaml
from .cv import outer_fold_ids
from .data import load_trial_dataset
from .fit import FitResult
from .fixed_k import FixedKRefitConfig
from .k5_analysis import (
    CONTROLLERS,
    METRICS,
    _archetype_summary,
    _fit_path,
    _functional_matching,
    _primary_routing_tables,
    _resolved_path,
    _restart_metric_row,
    _restart_profile_rows,
    _state_rows,
    _strict_solution_archetype_summary,
    matched_cluster_bootstrap,
    restart_sensitivity_summary,
    round_oof_metrics,
    session_oof_metrics,
)
from .provenance import git_state, runtime_versions, verify_checksums, write_checksums


@dataclass(frozen=True)
class FixedK3AnalysisConfig:
    path: Path
    sha256: str
    raw: dict[str, Any]
    refit: FixedKRefitConfig
    fixed_run_root: Path
    primary_run_root: Path
    fixed_k5_analysis_root: Path
    output_root: Path
    thresholds: tuple[float, ...]
    primary_threshold: float
    minimum_profile_cosine: float
    minimum_path_ari: float
    required_stable_fraction: float
    bootstrap_replicates: int
    bootstrap_seed: int
    archetype_tie_tolerance: float

    @classmethod
    def load(cls, path: str | Path) -> "FixedK3AnalysisConfig":
        source = Path(path).resolve()
        raw = load_yaml(source)
        if (
            raw.get("run_kind") != "model_v2_fixed_k3_deep_analysis"
            or raw.get("issue") != 35
            or raw.get("status") != "frozen_for_execution"
        ):
            raise ValueError("Config is not the frozen Issue-35 K3 analysis contract")
        refit = FixedKRefitConfig.load(
            _resolved_path(
                raw["fixed_k_refit_config"],
                config_dir=source.parent,
                field="fixed_k_refit_config",
            )
        )
        analysis = raw["analysis"]
        thresholds = tuple(
            float(value) for value in analysis["sensitivity_objective_distances_per_training_trial"]
        )
        primary_threshold = float(
            analysis["primary_near_optimal_objective_distance_per_training_trial"]
        )
        if (
            refit.issue != 35
            or refit.k != 3
            or analysis.get("candidate") != "full"
            or int(analysis.get("k", -1)) != 3
            or tuple(analysis.get("outer_folds", ())) != (0, 1, 2, 3, 4)
            or tuple(analysis.get("controllers", ())) != CONTROLLERS
            or thresholds != (1e-4, 5e-4, 1e-3)
            or primary_threshold != thresholds[0]
        ):
            raise ValueError("K3 analysis design differs from the frozen Issue-35 contract")
        if int(analysis["bootstrap_replicates"]) != 10_000:
            raise ValueError("Issue-35 analysis requires 10,000 matched-cluster replicates")
        if raw["state_archetype"].get("shared_state_identity") != (
            "blocked_pending_external_validation"
        ):
            raise ValueError("K3 analysis removed the cross-model semantic boundary")
        resolve = lambda key, field: _resolved_path(  # noqa: E731
            raw[key]["root"], config_dir=source.parent, field=field
        )
        return cls(
            path=source,
            sha256=file_sha256(source),
            raw=raw,
            refit=refit,
            fixed_run_root=resolve("fixed_k_run", "fixed_k_run.root"),
            primary_run_root=resolve("primary_run", "primary_run.root"),
            fixed_k5_analysis_root=resolve("fixed_k5_analysis", "fixed_k5_analysis.root"),
            output_root=_resolved_path(
                raw["output_root"], config_dir=source.parent, field="output_root"
            ),
            thresholds=thresholds,
            primary_threshold=primary_threshold,
            minimum_profile_cosine=float(analysis["restart_profile_minimum_cosine"]),
            minimum_path_ari=float(analysis["restart_path_minimum_ari"]),
            required_stable_fraction=float(analysis["restart_required_stable_fraction"]),
            bootstrap_replicates=int(analysis["bootstrap_replicates"]),
            bootstrap_seed=int(analysis["bootstrap_seed"]),
            archetype_tie_tolerance=float(raw["state_archetype"]["tie_tolerance"]),
        )


def _load_fit_index(config: FixedK3AnalysisConfig) -> dict[tuple[str, str, int], dict[str, Any]]:
    verify_checksums(config.fixed_run_root)
    if not (config.fixed_run_root / "_SUCCESS").exists():
        raise RuntimeError("Fixed-K3 input run is incomplete")
    rows = json.loads((config.fixed_run_root / "fit_index.json").read_text())
    if not isinstance(rows, list) or len(rows) != 40:
        raise ValueError("Fixed-K3 fit index must contain exactly 40 fits")
    index = {(row["model"], row["condition"], int(row["outer_fold"])): row for row in rows}
    if len(index) != 40:
        raise ValueError("Fixed-K3 fit index contains duplicate cells or folds")
    if any(int(row["k"]) != 3 or int(row["n_valid_restarts"]) != 50 for row in rows):
        raise ValueError("Fixed-K3 fit index violates the 3-state, 50-valid-restart contract")
    return index


def _topology_comparison(
    k3_sessions: pd.DataFrame,
    k5_root: Path,
    selected: pd.DataFrame,
    *,
    replicates: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    verify_checksums(k5_root)
    k5_sessions = pd.read_csv(k5_root / "session_oof_label_invariant_metrics.csv")
    keys = [
        "model",
        "condition",
        "outer_fold",
        "global_session_index",
        "environment_seed",
    ]
    paired = k3_sessions[keys + ["stage1_log_likelihood_per_trial"]].merge(
        k5_sessions[keys + ["stage1_log_likelihood_per_trial"]],
        on=keys,
        suffixes=("_k3", "_k5"),
        validate="one_to_one",
    )
    if len(paired) != 400:
        raise ValueError("K3/K5 session comparison must contain 400 paired sessions")
    paired["k3_minus_k5_stage1_ll_per_trial"] = (
        paired["stage1_log_likelihood_per_trial_k3"]
        - paired["stage1_log_likelihood_per_trial_k5"]
    )
    clusters = (
        paired[["global_session_index", "environment_seed"]]
        .drop_duplicates()
        .sort_values(["global_session_index", "environment_seed"])
    )
    if len(clusters) != 50:
        raise ValueError("K3/K5 comparison requires 50 matched clusters")
    index = pd.MultiIndex.from_frame(clusters)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, 50, size=(replicates, 50))
    summary_rows: list[dict[str, Any]] = []
    for condition in ("nocot", "cot"):
        matrix = (
            paired[paired["condition"] == condition]
            .pivot(
                index=["global_session_index", "environment_seed"],
                columns="model",
                values="k3_minus_k5_stage1_ll_per_trial",
            )
            .reindex(index)
        )
        if matrix.shape != (50, 4) or matrix.isna().any().any():
            raise ValueError(f"Incomplete K3/K5 comparison for {condition}")
        values = matrix.to_numpy(dtype=np.float64).mean(axis=1)
        boot = values[draws].mean(axis=1)
        summary_rows.append(
            {
                "comparison": "fixed_K3_minus_fixed_K5",
                "condition": condition,
                "equal_model_mean_stage1_ll_per_trial": float(values.mean()),
                "ci_low": float(np.quantile(boot, 0.025)),
                "ci_high": float(np.quantile(boot, 0.975)),
                "bootstrap_replicates": replicates,
                "bootstrap_seed": seed,
                "n_matched_clusters": 50,
            }
        )

    fold = paired.groupby(["model", "condition", "outer_fold"], as_index=False).agg(
        fixed_k3_stage1_ll_per_trial=("stage1_log_likelihood_per_trial_k3", "mean"),
        fixed_k5_stage1_ll_per_trial=("stage1_log_likelihood_per_trial_k5", "mean"),
    )
    selected_full = selected[selected["candidate"] == "full"][
        ["model", "condition", "outer_fold", "selected_k", "stage1_ll_per_trial"]
    ].rename(columns={"stage1_ll_per_trial": "selected_k_stage1_ll_per_trial"})
    fold = fold.merge(
        selected_full,
        on=["model", "condition", "outer_fold"],
        validate="one_to_one",
    )
    fold["fixed_k3_minus_selected_stage1_ll_per_trial"] = (
        fold["fixed_k3_stage1_ll_per_trial"] - fold["selected_k_stage1_ll_per_trial"]
    )
    fold["fixed_k5_minus_selected_stage1_ll_per_trial"] = (
        fold["fixed_k5_stage1_ll_per_trial"] - fold["selected_k_stage1_ll_per_trial"]
    )
    return paired, pd.concat([pd.DataFrame(summary_rows), fold], ignore_index=True)


def _routing_retention(routing: pd.DataFrame) -> dict[str, float]:
    full = routing[routing["candidate"] == "full"]
    means = full.groupby("k")["delta_inner_stage1_ll_per_trial_vs_k1"].mean()
    if 3 not in means or 5 not in means or means.loc[5] <= 0:
        raise ValueError("Cannot compute prespecified K1-to-K5 routing retention")
    return {
        "k3_delta_inner_stage1_ll_per_trial_vs_k1": float(means.loc[3]),
        "k5_delta_inner_stage1_ll_per_trial_vs_k1": float(means.loc[5]),
        "k3_fraction_of_k1_to_k5_improvement": float(means.loc[3] / means.loc[5]),
    }


def run_fixed_k3_analysis(
    config_path: str | Path, *, repo_root: str | Path, command: list[str]
) -> Path:
    config = FixedK3AnalysisConfig.load(config_path)
    state = git_state(repo_root)
    if state["dirty"]:
        raise RuntimeError("Commit Issue-35 analysis code and config before producing output")
    output = config.output_root / f"{date.today():%Y%m%d}_35_k3-anatomy_{state['short_commit']}"
    if output.exists():
        if (output / "_SUCCESS").exists():
            verify_checksums(output)
            return output
        raise RuntimeError(f"Refusing to overwrite incomplete K3 analysis output: {output}")
    output.mkdir(parents=True)
    shutil.copy2(config.path, output / "analysis_config.snapshot.yaml")
    shutil.copy2(config.refit.path, output / "fixed_k_refit_config.snapshot.yaml")
    manifest = {
        "schema_version": 1,
        "analysis": "model_v2_fixed_k3_deep_analysis",
        "issue": 35,
        "status": "running",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "command": command,
        "git": state,
        "packages": runtime_versions(),
        "analysis_config_sha256": config.sha256,
        "fixed_k_run": config.raw["fixed_k_run"],
        "primary_run": config.raw["primary_run"],
        "fixed_k5_analysis": config.raw["fixed_k5_analysis"],
        "invalid_or_excluded_sessions": 0,
    }
    (output / "run_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True))

    fit_index = _load_fit_index(config)
    restart_rows: list[dict[str, Any]] = []
    fit_stability_rows: list[dict[str, Any]] = []
    restart_metric_rows: list[dict[str, Any]] = []
    strict_state_rows: list[dict[str, Any]] = []
    best_state_rows: list[dict[str, Any]] = []
    session_rows: list[pd.DataFrame] = []
    round_rows: list[pd.DataFrame] = []
    best_profiles: dict[tuple[str, str, int], np.ndarray] = {}

    tasks = [
        (cell, fit_index[(cell.model, cell.condition, outer)], outer)
        for cell in config.refit.cells
        for outer in config.refit.outer_folds
    ]
    for cell, item, outer in tqdm(tasks, desc="K3 anatomy", unit="fit", dynamic_ncols=True):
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
        fit = FitResult.load(_fit_path(config, item))
        base = {"model": cell.model, "condition": cell.condition, "outer_fold": outer}

        profile_rows, profile_summary = _restart_profile_rows(
            fit,
            threshold=config.primary_threshold,
            minimum_cosine=config.minimum_profile_cosine,
        )
        alignment = audit_restart_alignment(
            fit,
            train,
            basin_tolerance_per_trial=config.primary_threshold,
            minimum_cosine=config.minimum_profile_cosine,
            minimum_path_ari=config.minimum_path_ari,
        )
        by_restart = {row.restart_index: row for row in alignment}
        for row in profile_rows:
            aligned = by_restart[int(row["restart"])]
            restart_rows.append(
                {
                    **base,
                    **row,
                    "training_viterbi_path_ari": aligned.path_ari,
                    "formal_stable": aligned.stable,
                }
            )
        stable_fraction = float(np.mean([row.stable for row in alignment]))
        fit_stability_rows.append(
            {
                **base,
                **profile_summary,
                "formal_stable_fraction": stable_fraction,
                "formal_restart_gate_pass": bool(
                    stable_fraction >= config.required_stable_fraction
                ),
                "minimum_path_ari": config.minimum_path_ari,
            }
        )

        valid = [record for record in fit.restarts if record.valid]
        best = min(valid, key=lambda record: (record.objective, record.index))
        admissible = [
            record
            for record in valid
            if (record.objective - best.objective)
            / (fit.n_sessions * fit.n_trials_per_session)
            <= max(config.thresholds) + 1e-15
        ]
        for record in admissible:
            restart_metric_rows.append(
                {**base, **_restart_metric_row(record, fit, test, best_objective=best.objective)}
            )

        from .core import full_inference

        best_vector = np.asarray(best.final_vector, dtype=np.float64)
        best_oof = full_inference(best_vector, fit.layout, test.as_jax_dict())
        best_params = fit.layout.constrained_numpy(best_vector)
        sessions = session_oof_metrics(best_oof, best_params, test)
        rounds = round_oof_metrics(best_oof, best_params, test)
        for key, value in base.items():
            sessions[key] = value
            rounds[key] = value
        session_rows.append(sessions)
        round_rows.append(rounds)

        rows, profiles = _state_rows(
            fit,
            best_vector,
            train,
            test,
            tie_tolerance=config.archetype_tie_tolerance,
        )
        best_state_rows.extend([{**base, "restart": best.index, **row} for row in rows])
        best_profiles[(cell.model, cell.condition, outer)] = profiles
        for record in admissible:
            distance = (record.objective - best.objective) / (
                fit.n_sessions * fit.n_trials_per_session
            )
            if distance > config.primary_threshold + 1e-15:
                continue
            rows, _ = _state_rows(
                fit,
                np.asarray(record.final_vector, dtype=np.float64),
                train,
                test,
                tie_tolerance=config.archetype_tie_tolerance,
            )
            strict_state_rows.extend(
                [
                    {
                        **base,
                        "restart": record.index,
                        "objective_distance_per_training_trial": distance,
                        **row,
                    }
                    for row in rows
                ]
            )

    restarts = pd.DataFrame(restart_rows)
    fit_stability = pd.DataFrame(fit_stability_rows)
    restart_metrics = pd.DataFrame(restart_metric_rows)
    strict_states = pd.DataFrame(strict_state_rows)
    best_states = pd.DataFrame(best_state_rows)
    sessions = pd.concat(session_rows, ignore_index=True)
    rounds = pd.concat(round_rows, ignore_index=True)
    sensitivity = restart_sensitivity_summary(restart_metrics, config.thresholds)
    bootstrap = matched_cluster_bootstrap(
        sessions, replicates=config.bootstrap_replicates, seed=config.bootstrap_seed
    )
    matching = _functional_matching(best_profiles)
    archetypes = _archetype_summary(best_states)
    strict_archetypes = _strict_solution_archetype_summary(strict_states)
    routing, selected = _primary_routing_tables(config)
    paired_topology, topology = _topology_comparison(
        sessions,
        config.fixed_k5_analysis_root,
        selected,
        replicates=config.bootstrap_replicates,
        seed=config.bootstrap_seed,
    )
    retention = _routing_retention(routing)

    tables = {
        "restart_stability.csv": restarts,
        "fit_restart_stability.csv": fit_stability,
        "restart_oof_metrics.csv": restart_metrics,
        "strict_near_optimal_state_archetypes.csv": strict_states,
        "best_restart_state_archetypes.csv": best_states,
        "session_oof_label_invariant_metrics.csv": sessions,
        "round_oof_label_invariant_metrics.csv.gz": rounds,
        "restart_sensitivity_condition_contrasts.csv": sensitivity,
        "matched_cluster_bootstrap.csv": bootstrap,
        "cross_model_functional_matching_diagnostic.csv": matching,
        "best_restart_archetype_summary.csv": archetypes,
        "strict_near_optimal_archetype_summary.csv": strict_archetypes,
        "primary_inner_cv_k_curve.csv": routing,
        "primary_outer_selected_k.csv": selected,
        "paired_k3_k5_session_comparison.csv": paired_topology,
        "topology_comparison.csv": topology,
    }
    for name, frame in tables.items():
        frame.to_csv(
            output / name,
            index=False,
            compression="gzip" if name.endswith(".gz") else None,
        )

    strict_solution = strict_states.groupby(
        ["model", "condition", "outer_fold", "restart"], sort=False
    )
    strict_presence = strict_solution["functional_archetype"].apply(set)
    summary = {
        "status": "completed",
        "fits": int(len(fit_stability)),
        "valid_restarts": int(len(restarts)),
        "strict_near_optimal_restarts": int(
            (restarts["objective_distance_per_training_trial"] <= config.primary_threshold).sum()
        ),
        "fits_passing_formal_restart_gate": int(
            fit_stability["formal_restart_gate_pass"].sum()
        ),
        "cot_strict_solutions": int(sum(1 for key in strict_presence.index if key[1] == "cot")),
        "cot_strict_solutions_with_mbr_dominant_state": int(
            sum(
                "MBr" in values
                for key, values in strict_presence.items()
                if key[1] == "cot"
            )
        ),
        "routing_retention": retention,
        "shared_three_state_vocabulary": "blocked_pending_external_validation",
        "state_identity_scope": "fit_local",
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
