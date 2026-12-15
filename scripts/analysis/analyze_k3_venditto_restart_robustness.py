#!/usr/bin/env python3
"""Audit Venditto-style functional contrasts across all valid K3 restarts."""

from __future__ import annotations

import json
import os
import shutil
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from reversal_llm.model_v2.config import file_sha256
from reversal_llm.model_v2.fit import FitResult
from reversal_llm.model_v2.k3_venditto_analysis import venditto_canonical_order
from reversal_llm.model_v2.provenance import (
    git_state,
    runtime_versions,
    verify_checksums,
    write_checksums,
)


def _path(value: str) -> Path:
    expanded = os.path.expandvars(value)
    if "$" in expanded:
        raise ValueError(f"Unresolved path: {value}")
    return Path(expanded).resolve()


def main() -> None:
    repo = Path(__file__).resolve().parents[2]
    config_path = repo / "configs/model_v2_fixed_k3_venditto_restart.yaml"
    config = yaml.safe_load(config_path.read_text())
    if (
        config.get("run_kind") != "model_v2_fixed_k3_venditto_restart_diagnostic"
        or config.get("issue") != 35
        or config.get("status") != "frozen_for_execution"
    ):
        raise ValueError("Invalid Issue-35 restart diagnostic config")
    thresholds = tuple(
        float(value)
        for value in config["analysis"]["objective_distances_per_training_trial"]
    )
    if thresholds != (1e-4, 5e-4, 1e-3):
        raise ValueError("Unexpected restart sensitivity thresholds")
    if config["reporting"].get("purpose") != (
        "continuous_near_optimal_solution_robustness_not_claim_gate"
    ):
        raise ValueError("Restart diagnostic was converted into a hard claim gate")

    state = git_state(repo)
    if state["dirty"]:
        raise RuntimeError("Commit restart diagnostic code and config before execution")
    fixed_root = _path(config["fixed_k_run"]["root"])
    primary_root = _path(config["primary_run"]["root"])
    verify_checksums(fixed_root)
    fit_index = json.loads((fixed_root / "fit_index.json").read_text())
    if len(fit_index) != 40:
        raise ValueError("Expected 40 K3 outer fits")

    output = _path(config["output_root"]) / (
        f"{date.today():%Y%m%d}_35_venditto-restarts_{state['short_commit']}"
    )
    if output.exists():
        if (output / "_SUCCESS").exists():
            verify_checksums(output)
            print(output)
            return
        raise RuntimeError(f"Refusing to overwrite incomplete diagnostic: {output}")
    output.mkdir(parents=True)
    shutil.copy2(config_path, output / "analysis_config.snapshot.yaml")

    rows: list[dict[str, object]] = []
    for item in fit_index:
        source = str(item["source_artifact"])
        if source == "this_run":
            source_root = fixed_root
        elif source == config["primary_run"]["artifact_id"]:
            source_root = primary_root
        else:
            raise ValueError(f"Unknown source artifact: {source}")
        fit = FitResult.load(source_root / str(item["source_relative_path"]))
        valid = [record for record in fit.restarts if record.valid]
        best_objective = min(record.objective for record in valid)
        training_trials = fit.n_sessions * fit.n_trials_per_session
        for record in valid:
            distance = (record.objective - best_objective) / training_trials
            params = fit.layout.constrained_numpy(np.asarray(record.final_vector))
            base: dict[str, object] = {
                "model": item["model"],
                "condition": item["condition"],
                "outer_fold": int(item["outer_fold"]),
                "restart": record.index,
                "objective_distance_per_training_trial": distance,
            }
            try:
                order = venditto_canonical_order(
                    np.asarray(params["pi"]),
                    np.asarray(params["beta_mbr"]),
                    tie_tolerance=float(
                        config["analysis"]["canonical_order"]["tie_tolerance"]
                    ),
                )
            except ValueError as error:
                rows.append({**base, "orderable": False, "ordering_error": str(error)})
                continue
            value = lambda field, rank: float(np.asarray(params[field])[order[rank - 1]])
            transition = np.asarray(params["transition"])
            rows.append(
                {
                    **base,
                    "orderable": True,
                    "ordering_error": "",
                    "s2_beta_MBr_minus_s1": value("beta_mbr", 2)
                    - value("beta_mbr", 1),
                    "s1_beta_MBc_minus_s2": value("beta_mbc", 1)
                    - value("beta_mbc", 2),
                    "s1_beta_MBc_minus_s3": value("beta_mbc", 1)
                    - value("beta_mbc", 3),
                    "s3_beta_MBc_minus_s2": value("beta_mbc", 3)
                    - value("beta_mbc", 2),
                    "s3_beta_MFc_minus_s2": value("beta_mfc", 3)
                    - value("beta_mfc", 2),
                    "s1_to_s2_minus_s1_to_s3": float(
                        transition[order[0], order[1]] - transition[order[0], order[2]]
                    ),
                }
            )

    restart_rows = pd.DataFrame(rows)
    property_names = list(config["analysis"]["properties"])
    summary_rows: list[dict[str, object]] = []
    for threshold in thresholds:
        admissible = restart_rows[
            restart_rows["objective_distance_per_training_trial"] <= threshold
        ]
        for condition in ("nocot", "cot"):
            condition_rows = admissible[admissible["condition"] == condition]
            ordered = condition_rows[condition_rows["orderable"]]
            for property_name in property_names:
                expected_direction = "negative" if property_name.startswith("s1_beta_MBc") else "positive"
                success = (
                    ordered[property_name] < 0
                    if expected_direction == "negative"
                    else ordered[property_name] > 0
                )
                fit_fraction = (
                    ordered.assign(success=success)
                    .groupby(["model", "outer_fold"])["success"]
                    .mean()
                )
                model_fraction = fit_fraction.groupby("model").median()
                summary_rows.append(
                    {
                        "threshold_per_training_trial": threshold,
                        "condition": condition,
                        "property": property_name,
                        "expected_direction": expected_direction,
                        "admissible_solutions": len(condition_rows),
                        "orderable_solutions": len(ordered),
                        "orderable_fraction": float(condition_rows["orderable"].mean()),
                        "raw_solution_direction_fraction": float(success.mean()),
                        "equal_model_mean_of_median_fit_fraction": float(
                            model_fraction.mean()
                        ),
                        "models_with_median_fit_fraction_at_least_half": int(
                            (model_fraction >= 0.5).sum()
                        ),
                        "models_total": len(model_fraction),
                        "scope": "continuous_optimization_sensitivity_not_inferential_replicates",
                    }
                )
    summary = pd.DataFrame(summary_rows)
    restart_rows.to_csv(output / "venditto_restart_contrasts.csv.gz", index=False)
    summary.to_csv(output / "venditto_restart_property_summary.csv", index=False)
    manifest = {
        "schema_version": 1,
        "issue": 35,
        "analysis": config["run_kind"],
        "status": "completed",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "git": state,
        "packages": runtime_versions(),
        "analysis_config_sha256": file_sha256(config_path),
        "fixed_k_run": config["fixed_k_run"],
        "primary_run": config["primary_run"],
        "fits": 40,
        "valid_restarts": len(restart_rows),
        "summary_rows": len(summary),
    }
    (output / "run_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True))
    (output / "_SUCCESS").write_text("complete\n")
    write_checksums(output)
    verify_checksums(output)
    print(output)


if __name__ == "__main__":
    main()
