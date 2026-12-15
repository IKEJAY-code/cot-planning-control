from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_csv(table: pd.DataFrame, path: Path) -> None:
    table.to_csv(path, index=False, float_format="%.12g", lineterminator="\n")


def checkpoint_key(condition: str, checkpoint: str) -> str:
    return f"{condition}_{checkpoint}"


def control_arrays(block: pd.DataFrame) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    controls = {}
    for control in ("none", "circular_shift_residual"):
        values = block.loc[block["negative_control"].eq(control)].sort_values(
            ["global_session_index", "environment_seed"]
        )
        controls[control] = (
            values["increment_numerator"].to_numpy(float),
            values["sst_target"].to_numpy(float),
        )
    return controls


def corrected_score(arrays: dict[str, tuple[np.ndarray, np.ndarray]]) -> float:
    scores = {
        control: numerator.sum() / denominator.sum()
        for control, (numerator, denominator) in arrays.items()
    }
    return float(scores["none"] - scores["circular_shift_residual"])


def bootstrap_corrected_scores(
    arrays: dict[str, tuple[np.ndarray, np.ndarray]], draws: np.ndarray
) -> np.ndarray:
    scores = {}
    for control, (numerator, denominator) in arrays.items():
        scores[control] = numerator[draws].sum(axis=1) / denominator[draws].sum(axis=1)
    return scores["none"] - scores["circular_shift_residual"]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build source data for representation reorganization in Extended Data Figure 3"
    )
    parser.add_argument(
        "--config",
        default="configs/extended_data_figure3_representation_reorganization_v1.yaml",
    )
    parser.add_argument(
        "--artifact-root",
        default=os.environ.get("ARTIFACT_ROOT"),
        help="Root containing externally registered llm-two-step-policy-dynamics artifacts",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if not args.artifact_root:
        raise ValueError("Set ARTIFACT_ROOT or pass --artifact-root")

    config_path = Path(args.config)
    config = yaml.safe_load(config_path.read_text())
    if config.get("issue") != 46 or config.get("schema_version") != 1:
        raise ValueError("Extended Data Figure 3 requires the Issue #46 v1 config")

    upstream = Path(args.artifact_root) / config["source"]["upstream_relative_dir"]
    output = Path(config["source"]["derived_dir"])
    if output.exists() and any(output.iterdir()) and not args.overwrite:
        raise FileExistsError(f"Refusing to overwrite populated source directory: {output}")
    output.mkdir(parents=True, exist_ok=True)

    summary_path = upstream / "single_real_minus_circular_shift.csv"
    session_path = upstream / "session_single_sufficient.csv"
    validation_path = upstream / "validation.json"
    summary = pd.read_csv(summary_path)
    sessions = pd.read_csv(session_path)
    upstream_validation = json.loads(validation_path.read_text())

    models = [item["key"] for item in config["models"]]
    targets = [item["key"] for item in config["targets"]]
    baseline = config["analysis"]["baseline_profile"]
    checkpoints = [
        (item["key"], item["condition"], item["checkpoint"])
        for item in config["checkpoints"]
    ]
    keep_cells = {(condition, checkpoint) for _, condition, checkpoint in checkpoints}

    panel = summary.loc[
        summary["baseline_profile"].eq(baseline)
        & summary["target"].isin(targets)
        & summary[["condition", "checkpoint"]].apply(tuple, axis=1).isin(keep_cells)
    ].copy()
    panel["checkpoint_key"] = [
        checkpoint_key(condition, checkpoint)
        for condition, checkpoint in zip(panel["condition"], panel["checkpoint"], strict=True)
    ]
    expected_rows = len(targets) * len(checkpoints) * (len(models) + 1)
    if len(panel) != expected_rows:
        raise ValueError(f"Expected {expected_rows} summary rows, found {len(panel)}")

    session = sessions.loc[
        sessions["baseline_profile"].eq(baseline)
        & sessions["target"].isin(targets)
        & sessions[["condition", "checkpoint"]].apply(tuple, axis=1).isin(keep_cells)
        & sessions["model_key"].isin(models)
    ].copy()
    session["checkpoint_key"] = [
        checkpoint_key(condition, checkpoint)
        for condition, checkpoint in zip(session["condition"], session["checkpoint"], strict=True)
    ]
    expected_session_rows = len(targets) * len(checkpoints) * len(models) * 2 * 50
    if len(session) != expected_session_rows:
        raise ValueError(
            f"Expected {expected_session_rows} session sufficient-statistic rows, found {len(session)}"
        )

    key = ["global_session_index", "environment_seed"]
    reference = None
    blocks: dict[tuple[str, str, str], dict[str, tuple[np.ndarray, np.ndarray]]] = {}
    for model in models:
        for target in targets:
            for checkpoint_name, _, _ in checkpoints:
                block = session.loc[
                    session["model_key"].eq(model)
                    & session["target"].eq(target)
                    & session["checkpoint_key"].eq(checkpoint_name)
                ].copy()
                cluster_keys = (
                    block.loc[block["negative_control"].eq("none"), key]
                    .sort_values(key)
                    .reset_index(drop=True)
                )
                if len(cluster_keys) != 50:
                    raise ValueError("Every model-target-checkpoint cell must contain 50 clusters")
                if reference is None:
                    reference = cluster_keys
                elif not cluster_keys.equals(reference):
                    raise ValueError("Session/environment clusters are not matched across cells")
                blocks[(model, target, checkpoint_name)] = control_arrays(block)

    replicates = int(config["analysis"]["bootstrap_replicates"])
    seed = int(config["analysis"]["bootstrap_seed"])
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, 50, size=(replicates, 50))
    contrast_rows = []
    for target in targets:
        per_model_observed = []
        per_model_replicates = []
        for model in models:
            pre = blocks[(model, target, "cot_assistant")]
            post = blocks[(model, target, "cot_think_end")]
            observed = corrected_score(post) - corrected_score(pre)
            boot = bootstrap_corrected_scores(post, draws) - bootstrap_corrected_scores(
                pre, draws
            )
            low, high = np.quantile(boot, [0.025, 0.975])
            contrast_rows.append(
                {
                    "target": target,
                    "model_key": model,
                    "contrast": "cot_after_minus_cot_before",
                    "estimate": observed,
                    "ci_low": float(low),
                    "ci_high": float(high),
                }
            )
            per_model_observed.append(observed)
            per_model_replicates.append(boot)
        equal_boot = np.stack(per_model_replicates, axis=1).mean(axis=1)
        low, high = np.quantile(equal_boot, [0.025, 0.975])
        contrast_rows.append(
            {
                "target": target,
                "model_key": "equal_model_mean",
                "contrast": "cot_after_minus_cot_before",
                "estimate": float(np.mean(per_model_observed)),
                "ci_low": float(low),
                "ci_high": float(high),
            }
        )
    contrasts = pd.DataFrame(contrast_rows)
    contrasts["bootstrap_replicates"] = replicates
    contrasts["bootstrap_seed"] = seed
    contrasts["bootstrap_unit"] = config["analysis"]["bootstrap_unit"]
    contrasts["interval_type"] = "percentile_95_conditional_on_frozen_oof_predictions"

    panel = panel[
        [
            "target",
            "model_key",
            "condition",
            "checkpoint",
            "checkpoint_key",
            "estimate",
            "ci_low",
            "ci_high",
            "n_clusters",
            "bootstrap_replicates",
            "bootstrap_seed",
        ]
    ].sort_values(["target", "checkpoint_key", "model_key"])
    write_csv(panel, output / "panel_controller_decoding.csv")
    write_csv(contrasts, output / "panel_cot_reasoning_contrasts.csv")

    dictionary = pd.DataFrame(
        [
            (
                "estimate",
                "ratio",
                "Held-out target variance explained by activation beyond technical/temporal covariates, minus the same score after a within-session non-zero circular shift",
            ),
            (
                "cot_after_minus_cot_before",
                "ratio",
                "Difference in corrected absolute incremental R2 between separately cross-validated post- and pre-reasoning activation probes on matched CoT sessions",
            ),
        ],
        columns=["field", "unit", "definition"],
    )
    write_csv(dictionary, output / "data_dictionary.csv")

    checks = {
        "upstream_validation_passed": upstream_validation.get("valid") is True,
        "complete_summary_coverage": len(panel) == expected_rows,
        "complete_session_coverage": len(session) == expected_session_rows,
        "matched_cluster_coverage": reference is not None and len(reference) == 50,
        "finite_values": bool(
            panel[["estimate", "ci_low", "ci_high"]].map(np.isfinite).all().all()
            and contrasts[["estimate", "ci_low", "ci_high"]].map(np.isfinite).all().all()
        ),
    }
    if not all(checks.values()):
        raise RuntimeError(f"Source-data validation failed: {checks}")
    validation = {
        "issue": 46,
        "figure": "ExtendedDataFigure3",
        "schema_version": 1,
        "status": "prototype_source_data",
        "upstream_artifact_id": config["source"]["upstream_artifact_id"],
        "upstream_files": {
            summary_path.name: {"sha256": sha256(summary_path), "rows": int(len(summary))},
            session_path.name: {"sha256": sha256(session_path), "rows": int(len(sessions))},
            validation_path.name: {"sha256": sha256(validation_path)},
        },
        "coverage": {
            "models": len(models),
            "targets": len(targets),
            "checkpoints": len(checkpoints),
            "matched_clusters": 50,
            "trials_per_model_condition_checkpoint": 12500,
        },
        "analysis": {
            "baseline_profile": baseline,
            "negative_control": "within-session non-zero circular shift",
            "bootstrap_replicates": replicates,
            "bootstrap_seed": seed,
            "bootstrap_unit": config["analysis"]["bootstrap_unit"],
            "model_refitting_performed": False,
            "probe_refitting_performed": False,
        },
        "checks": checks,
    }
    (output / "validation.json").write_text(json.dumps(validation, indent=2) + "\n")
    (output / "README.md").write_text(
        "# Extended Data Figure 3 source data\n\n"
        "This package compares validated Issue #32 v5 activation decoding across\n"
        "four controller targets and three response checkpoints. It contains no new\n"
        "probe fitting. CoT pre-to-post differences compare separately cross-validated\n"
        "readouts; only the main Figure 5 nested paired probe tests information unique\n"
        "to post-reasoning activity beyond the pre-reasoning representation.\n"
    )
    package_files = sorted(path for path in output.iterdir() if path.name != "checksums.sha256")
    (output / "checksums.sha256").write_text(
        "".join(f"{sha256(path)}  {path.name}\n" for path in package_files)
    )
    print(json.dumps(validation, indent=2))


if __name__ == "__main__":
    main()
