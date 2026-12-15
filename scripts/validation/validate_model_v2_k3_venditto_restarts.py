#!/usr/bin/env python3
"""Independently reproduce an Issue-35 Venditto-style restart summary."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from reversal_llm.model_v2.provenance import verify_checksums


def validate(analysis_root: Path) -> dict[str, object]:
    root = analysis_root.resolve()
    verify_checksums(root)
    if not (root / "_SUCCESS").exists():
        raise RuntimeError("Venditto-style K3 restart artifact is incomplete")

    restarts = pd.read_csv(root / "venditto_restart_contrasts.csv.gz")
    reported = pd.read_csv(root / "venditto_restart_property_summary.csv")
    key = ["model", "condition", "outer_fold", "restart"]
    if len(restarts) != 2000 or restarts.duplicated(key).any():
        raise ValueError("Expected 2,000 unique restart rows")
    per_fit = restarts.groupby(key[:-1]).size()
    if len(per_fit) != 40 or not (per_fit == 50).all():
        raise ValueError("Expected 40 fits with 50 restarts each")
    best_distance = restarts.groupby(key[:-1])["objective_distance_per_training_trial"].min()
    if not np.allclose(best_distance, 0.0, atol=1e-12):
        raise ValueError("Every fit must include its zero-distance best restart")

    thresholds = (1e-4, 5e-4, 1e-3)
    properties = (
        "s2_beta_MBr_minus_s1",
        "s1_beta_MBc_minus_s2",
        "s1_beta_MBc_minus_s3",
        "s3_beta_MBc_minus_s2",
        "s3_beta_MFc_minus_s2",
        "s1_to_s2_minus_s1_to_s3",
    )
    recalculated: list[dict[str, object]] = []
    for threshold in thresholds:
        admissible = restarts[
            restarts["objective_distance_per_training_trial"] <= threshold
        ]
        for condition in ("nocot", "cot"):
            condition_rows = admissible[admissible["condition"] == condition]
            ordered = condition_rows[condition_rows["orderable"]]
            for property_name in properties:
                expected = (
                    "negative" if property_name.startswith("s1_beta_MBc") else "positive"
                )
                success = (
                    ordered[property_name] < 0
                    if expected == "negative"
                    else ordered[property_name] > 0
                )
                fit_fraction = (
                    ordered.assign(success=success)
                    .groupby(["model", "outer_fold"])["success"]
                    .mean()
                )
                model_fraction = fit_fraction.groupby("model").median()
                recalculated.append(
                    {
                        "threshold_per_training_trial": threshold,
                        "condition": condition,
                        "property": property_name,
                        "expected_direction": expected,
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
                    }
                )
    expected = pd.DataFrame(recalculated)
    join = ["threshold_per_training_trial", "condition", "property"]
    merged = reported.merge(expected, on=join, suffixes=("_reported", "_expected"))
    if len(reported) != 36 or len(merged) != 36:
        raise ValueError("Restart summary must contain exactly 36 unique cells")
    maximum_error = 0.0
    for column in (
        "admissible_solutions",
        "orderable_solutions",
        "orderable_fraction",
        "raw_solution_direction_fraction",
        "equal_model_mean_of_median_fit_fraction",
        "models_with_median_fit_fraction_at_least_half",
        "models_total",
    ):
        error = np.max(
            np.abs(
                merged[f"{column}_reported"].to_numpy(dtype=float)
                - merged[f"{column}_expected"].to_numpy(dtype=float)
            )
        )
        maximum_error = max(maximum_error, float(error))
    if maximum_error > 1e-12:
        raise ValueError(f"Restart summary reproduction failed: {maximum_error}")
    for column in ("expected_direction",):
        if not (
            merged[f"{column}_reported"] == merged[f"{column}_expected"]
        ).all():
            raise ValueError(f"Restart summary label differs: {column}")

    return {
        "status": "validated",
        "analysis_artifact": root.name,
        "fits": 40,
        "valid_restarts": 2000,
        "summary_cells": 36,
        "strict_near_optimal_cot_solutions": int(
            (
                (restarts["condition"] == "cot")
                & (restarts["objective_distance_per_training_trial"] <= 1e-4)
            ).sum()
        ),
        "strict_near_optimal_nocot_solutions": int(
            (
                (restarts["condition"] == "nocot")
                & (restarts["objective_distance_per_training_trial"] <= 1e-4)
            ).sum()
        ),
        "maximum_summary_reproduction_error": maximum_error,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("analysis_root", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = validate(args.analysis_root)
    payload = json.dumps(result, indent=2, sort_keys=True)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n")
    print(payload)


if __name__ == "__main__":
    main()
