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


def pooled_ratio(numerator: np.ndarray, denominator: np.ndarray) -> float:
    return float(numerator.sum() / denominator.sum())


def bootstrap_ratio(
    numerator: np.ndarray, denominator: np.ndarray, draws: np.ndarray
) -> np.ndarray:
    return numerator[draws].sum(axis=1) / denominator[draws].sum(axis=1)


def checkpoint_key(condition: str, checkpoint: str) -> str:
    return f"{condition}_{checkpoint}"


def summarize_cells(
    blocks: dict[tuple[str, ...], tuple[np.ndarray, np.ndarray]],
    leading_keys: list[tuple[str, ...]],
    models: list[str],
    controls: list[str],
    draws: np.ndarray,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, object]] = []
    differences: list[dict[str, object]] = []
    for leading_key in leading_keys:
        observed_by_control: dict[str, list[float]] = {control: [] for control in controls}
        boot_by_control: dict[str, list[np.ndarray]] = {control: [] for control in controls}
        for model in models:
            model_scores: dict[str, float] = {}
            model_boot: dict[str, np.ndarray] = {}
            for control in controls:
                numerator, denominator = blocks[(*leading_key, model, control)]
                observed = pooled_ratio(numerator, denominator)
                boot = bootstrap_ratio(numerator, denominator, draws)
                low, high = np.quantile(boot, [0.025, 0.975])
                rows.append(
                    {
                        **{f"key_{i}": value for i, value in enumerate(leading_key)},
                        "model_key": model,
                        "alignment": control,
                        "estimate": observed,
                        "ci_low": float(low),
                        "ci_high": float(high),
                    }
                )
                model_scores[control] = observed
                model_boot[control] = boot
                observed_by_control[control].append(observed)
                boot_by_control[control].append(boot)
            difference = model_scores[controls[0]] - model_scores[controls[1]]
            difference_boot = model_boot[controls[0]] - model_boot[controls[1]]
            low, high = np.quantile(difference_boot, [0.025, 0.975])
            differences.append(
                {
                    **{f"key_{i}": value for i, value in enumerate(leading_key)},
                    "model_key": model,
                    "contrast": "correct_minus_circular_shift",
                    "estimate": difference,
                    "ci_low": float(low),
                    "ci_high": float(high),
                }
            )

        for control in controls:
            equal_observed = float(np.mean(observed_by_control[control]))
            equal_boot = np.stack(boot_by_control[control], axis=1).mean(axis=1)
            low, high = np.quantile(equal_boot, [0.025, 0.975])
            rows.append(
                {
                    **{f"key_{i}": value for i, value in enumerate(leading_key)},
                    "model_key": "equal_model_mean",
                    "alignment": control,
                    "estimate": equal_observed,
                    "ci_low": float(low),
                    "ci_high": float(high),
                }
            )
        equal_difference = np.asarray(observed_by_control[controls[0]]) - np.asarray(
            observed_by_control[controls[1]]
        )
        equal_difference_boot = np.stack(
            boot_by_control[controls[0]], axis=1
        ).mean(axis=1) - np.stack(boot_by_control[controls[1]], axis=1).mean(axis=1)
        low, high = np.quantile(equal_difference_boot, [0.025, 0.975])
        differences.append(
            {
                **{f"key_{i}": value for i, value in enumerate(leading_key)},
                "model_key": "equal_model_mean",
                "contrast": "correct_minus_circular_shift",
                "estimate": float(equal_difference.mean()),
                "ci_low": float(low),
                "ci_high": float(high),
            }
        )
    return pd.DataFrame(rows), pd.DataFrame(differences)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build source data for the trial-alignment control in Extended Data Figure 4"
    )
    parser.add_argument(
        "--config", default="configs/extended_data_figure4_trial_alignment_v1.yaml"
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
        raise ValueError("Extended Data Figure 4 requires the Issue #46 v1 config")

    upstream = Path(args.artifact_root) / config["source"]["upstream_relative_dir"]
    output = Path(config["source"]["derived_dir"])
    if output.exists() and any(output.iterdir()) and not args.overwrite:
        raise FileExistsError(f"Refusing to overwrite populated source directory: {output}")
    output.mkdir(parents=True, exist_ok=True)

    single_path = upstream / "session_single_sufficient.csv"
    paired_path = upstream / "session_paired_sufficient.csv"
    validation_path = upstream / "validation.json"
    single = pd.read_csv(single_path)
    paired = pd.read_csv(paired_path)
    upstream_validation = json.loads(validation_path.read_text())

    models = [item["key"] for item in config["models"]]
    controls = [
        config["analysis"]["real_control"],
        config["analysis"]["shifted_control"],
    ]
    target = config["analysis"]["target"]
    baseline = config["analysis"]["baseline_profile"]
    checkpoints = [
        (item["key"], item["condition"], item["checkpoint"])
        for item in config["checkpoints"]
    ]
    checkpoint_lookup = {
        (condition, checkpoint): key for key, condition, checkpoint in checkpoints
    }

    single = single.loc[
        single["target"].eq(target)
        & single["baseline_profile"].eq(baseline)
        & single["model_key"].isin(models)
        & single["negative_control"].isin(controls)
        & single[["condition", "checkpoint"]].apply(tuple, axis=1).isin(checkpoint_lookup)
    ].copy()
    single["checkpoint_key"] = [
        checkpoint_lookup[(condition, checkpoint)]
        for condition, checkpoint in zip(
            single["condition"], single["checkpoint"], strict=True
        )
    ]
    paired = paired.loc[
        paired["target"].eq(target)
        & paired["baseline_profile"].eq(baseline)
        & paired["model_key"].isin(models)
        & paired["negative_control"].isin(controls)
        & paired["condition"].eq("cot")
        & paired["checkpoint"].eq("assistant_plus_think_end")
    ].copy()

    expected_single = len(models) * len(controls) * len(checkpoints) * 50
    expected_paired = len(models) * len(controls) * 50
    if len(single) != expected_single:
        raise ValueError(f"Expected {expected_single} single-session rows, found {len(single)}")
    if len(paired) != expected_paired:
        raise ValueError(f"Expected {expected_paired} paired-session rows, found {len(paired)}")

    cluster_columns = ["global_session_index", "environment_seed"]
    reference: pd.DataFrame | None = None

    def extract_arrays(
        frame: pd.DataFrame, numerator_column: str
    ) -> tuple[np.ndarray, np.ndarray]:
        nonlocal reference
        ordered = frame.sort_values(cluster_columns)
        keys = ordered[cluster_columns].reset_index(drop=True)
        if len(keys) != 50:
            raise ValueError("Every analysis cell must contain 50 matched clusters")
        if reference is None:
            reference = keys
        elif not keys.equals(reference):
            raise ValueError("Session/environment clusters are not matched across cells")
        return (
            ordered[numerator_column].to_numpy(float),
            ordered["sst_target"].to_numpy(float),
        )

    single_blocks: dict[tuple[str, ...], tuple[np.ndarray, np.ndarray]] = {}
    for checkpoint, _, _ in checkpoints:
        for model in models:
            for control in controls:
                block = single.loc[
                    single["checkpoint_key"].eq(checkpoint)
                    & single["model_key"].eq(model)
                    & single["negative_control"].eq(control)
                ]
                single_blocks[(checkpoint, model, control)] = extract_arrays(
                    block, "increment_numerator"
                )

    paired_blocks: dict[tuple[str, ...], tuple[np.ndarray, np.ndarray]] = {}
    for model in models:
        for control in controls:
            block = paired.loc[
                paired["model_key"].eq(model)
                & paired["negative_control"].eq(control)
            ]
            paired_blocks[("direct_reasoning", model, control)] = extract_arrays(
                block, "direct_reasoning_numerator"
            )

    replicates = int(config["analysis"]["bootstrap_replicates"])
    seed = int(config["analysis"]["bootstrap_seed"])
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, 50, size=(replicates, 50))
    checkpoint_scores, checkpoint_differences = summarize_cells(
        single_blocks,
        [(checkpoint,) for checkpoint, _, _ in checkpoints],
        models,
        controls,
        draws,
    )
    checkpoint_scores = checkpoint_scores.rename(columns={"key_0": "checkpoint_key"})
    checkpoint_differences = checkpoint_differences.rename(
        columns={"key_0": "checkpoint_key"}
    )
    reasoning_scores, reasoning_differences = summarize_cells(
        paired_blocks,
        [("direct_reasoning",)],
        models,
        controls,
        draws,
    )
    reasoning_scores = reasoning_scores.rename(columns={"key_0": "estimand"})
    reasoning_differences = reasoning_differences.rename(columns={"key_0": "estimand"})

    common_columns = {
        "bootstrap_replicates": replicates,
        "bootstrap_seed": seed,
        "bootstrap_unit": config["analysis"]["bootstrap_unit"],
        "interval_type": "percentile_95_conditional_on_frozen_oof_predictions",
    }
    for table in (
        checkpoint_scores,
        checkpoint_differences,
        reasoning_scores,
        reasoning_differences,
    ):
        for column, value in common_columns.items():
            table[column] = value

    write_csv(checkpoint_scores, output / "panel_a_checkpoint_alignment.csv")
    write_csv(checkpoint_differences, output / "panel_a_alignment_advantage.csv")
    write_csv(reasoning_scores, output / "panel_b_reasoning_alignment.csv")
    write_csv(reasoning_differences, output / "panel_b_alignment_advantage.csv")

    dictionary = pd.DataFrame(
        [
            (
                "none",
                "alignment",
                "Activation and controller target are matched to the same held-out trial",
            ),
            (
                "circular_shift_residual",
                "alignment",
                "The same activation sequence is shifted by a non-zero offset within session before decoding",
            ),
            (
                "estimate",
                "ratio",
                "Held-out target variance decoded by activation beyond the history-rich task baseline",
            ),
            (
                "correct_minus_circular_shift",
                "ratio",
                "Correctly aligned decoding score minus the within-session circular-shift score",
            ),
            (
                "direct_reasoning",
                "ratio",
                "Additional held-out planning-value variance decoded after reasoning beyond the selected pre-reasoning activation and history-rich task baseline",
            ),
        ],
        columns=["field", "unit", "definition"],
    )
    write_csv(dictionary, output / "data_dictionary.csv")

    finite_tables = [
        checkpoint_scores,
        checkpoint_differences,
        reasoning_scores,
        reasoning_differences,
    ]
    checks = {
        "upstream_validation_passed": upstream_validation.get("valid") is True,
        "complete_single_session_coverage": len(single) == expected_single,
        "complete_paired_session_coverage": len(paired) == expected_paired,
        "matched_cluster_coverage": reference is not None and len(reference) == 50,
        "finite_values": all(
            table[["estimate", "ci_low", "ci_high"]].map(np.isfinite).all().all()
            for table in finite_tables
        ),
    }
    if not all(checks.values()):
        raise RuntimeError(f"Source-data validation failed: {checks}")

    validation = {
        "issue": 46,
        "figure": "ExtendedDataFigure4",
        "schema_version": 1,
        "status": "prototype_source_data",
        "upstream_artifact_id": config["source"]["upstream_artifact_id"],
        "upstream_files": {
            single_path.name: {"sha256": sha256(single_path), "rows": int(len(pd.read_csv(single_path)))},
            paired_path.name: {"sha256": sha256(paired_path), "rows": int(len(pd.read_csv(paired_path)))},
            validation_path.name: {"sha256": sha256(validation_path)},
        },
        "coverage": {
            "models": len(models),
            "checkpoints": len(checkpoints),
            "alignment_conditions": len(controls),
            "matched_clusters": 50,
            "trials_per_model_checkpoint": 12500,
        },
        "analysis": {
            "target": target,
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
        "# Extended Data Figure 4 source data\n\n"
        "This package exposes the correctly aligned and within-session circular-shift\n"
        "components of the validated Issue #32 v5 planning-decoding result. It contains\n"
        "no new probe fitting. The circular shift preserves the activation sequence and\n"
        "session while breaking the mapping to the current-trial planning target.\n"
    )
    package_files = sorted(path for path in output.iterdir() if path.name != "checksums.sha256")
    (output / "checksums.sha256").write_text(
        "".join(f"{sha256(path)}  {path.name}\n" for path in package_files)
    )
    print(json.dumps(validation, indent=2))


if __name__ == "__main__":
    main()
