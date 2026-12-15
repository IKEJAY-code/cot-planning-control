from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import pandas as pd
import yaml


REQUIRED_INNER_COLUMNS = {
    "model",
    "condition",
    "candidate",
    "outer_fold",
    "k",
    "inner_stage1_ll_per_trial",
    "inner_folds",
    "k1_inner_stage1_ll_per_trial",
    "delta_inner_stage1_ll_per_trial_vs_k1",
}
REQUIRED_OUTER_COLUMNS = {
    "model",
    "condition",
    "outer_fold",
    "candidate",
    "selected_k",
    "stage1_ll",
    "stage1_ll_per_trial",
    "n_test_sessions",
    "n_test_trials",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require_columns(table: pd.DataFrame, required: set[str], name: str) -> None:
    missing = sorted(required - set(table.columns))
    if missing:
        raise ValueError(f"{name} is missing columns: {missing}")


def write_csv(table: pd.DataFrame, path: Path) -> None:
    table.to_csv(path, index=False, float_format="%.12g", lineterminator="\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build frozen plotting tables for NMI Extended Data Figure 1"
    )
    parser.add_argument("--config", default="configs/extended_data_figure1_v1.yaml")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    config_path = Path(args.config)
    config = yaml.safe_load(config_path.read_text())
    if config.get("issue") != 46 or config.get("schema_version") != 1:
        raise ValueError("Extended Data Figure 1 requires the Issue #46 v1 config")

    upstream = Path(config["source"]["upstream_dir"])
    output = Path(config["source"]["derived_dir"])
    if output.exists() and any(output.iterdir()) and not args.overwrite:
        raise FileExistsError(f"Refusing to overwrite populated source directory: {output}")
    output.mkdir(parents=True, exist_ok=True)

    inner_path = upstream / "primary_inner_cv_k_curve.csv"
    outer_path = upstream / "primary_outer_selected_k.csv"
    inner = pd.read_csv(inner_path)
    outer = pd.read_csv(outer_path)
    require_columns(inner, REQUIRED_INNER_COLUMNS, inner_path.name)
    require_columns(outer, REQUIRED_OUTER_COLUMNS, outer_path.name)

    model_map = {item["source"]: item for item in config["models"]}
    expected_models = set(model_map)
    expected_conditions = {item["key"] for item in config["conditions"]}
    expected_candidates = {item["key"] for item in config["candidates"]}

    if set(inner["model"]) != expected_models or set(outer["model"]) != expected_models:
        raise ValueError("Model coverage does not match the frozen display order")
    if set(inner["condition"]) != expected_conditions or set(outer["condition"]) != expected_conditions:
        raise ValueError("Condition coverage does not match the frozen display order")
    if set(inner["candidate"]) != expected_candidates or set(outer["candidate"]) != expected_candidates:
        raise ValueError("Candidate coverage does not match the frozen display order")
    if set(inner["outer_fold"]) != set(range(5)) or set(outer["outer_fold"]) != set(range(5)):
        raise ValueError("Expected exactly outer folds 0..4")
    if set(inner["k"]) != set(range(1, 7)):
        raise ValueError("Expected exactly K=1..6")
    if len(inner) != 4 * 2 * 2 * 5 * 6:
        raise ValueError(f"Unexpected inner curve row count: {len(inner)}")
    if len(outer) != 4 * 2 * 2 * 5:
        raise ValueError(f"Unexpected outer score row count: {len(outer)}")
    if not (outer["n_test_sessions"] == 10).all() or not (outer["n_test_trials"] == 2500).all():
        raise ValueError("Each outer fold must contain 10 sessions and 2,500 trials")

    def decorate(table: pd.DataFrame) -> pd.DataFrame:
        result = table.copy()
        result["model_key"] = result["model"].map(lambda value: model_map[value]["key"])
        result["model_label"] = result["model"].map(lambda value: model_map[value]["label"])
        return result

    full_inner = decorate(inner.loc[inner["candidate"].eq("full")])
    panel_a = (
        full_inner.groupby(
            ["model_key", "model_label", "condition", "k"],
            as_index=False,
            sort=False,
        )["delta_inner_stage1_ll_per_trial_vs_k1"]
        .agg(["mean", "min", "max", "count"])
        .reset_index()
        .rename(
            columns={
                "mean": "mean_gain_nats_per_trial",
                "min": "min_gain_nats_per_trial",
                "max": "max_gain_nats_per_trial",
                "count": "n_outer_training_splits",
            }
        )
    )

    panel_b = decorate(outer)[
        [
            "model_key",
            "model_label",
            "condition",
            "outer_fold",
            "candidate",
            "selected_k",
        ]
    ].sort_values(["model_key", "condition", "outer_fold", "candidate"])

    full_outer = decorate(outer.loc[outer["candidate"].eq("full")])
    fold_rows = full_outer[
        [
            "model_key",
            "model_label",
            "condition",
            "outer_fold",
            "stage1_ll",
            "stage1_ll_per_trial",
            "n_test_sessions",
            "n_test_trials",
        ]
    ].copy()
    fold_rows["summary_level"] = "outer_fold"
    fold_rows["geometric_mean_probability_observed_choice"] = fold_rows[
        "stage1_ll_per_trial"
    ].map(math.exp)

    pooled = (
        full_outer.groupby(
            ["model_key", "model_label", "condition"], as_index=False, sort=False
        )[["stage1_ll", "n_test_sessions", "n_test_trials"]]
        .sum()
    )
    pooled["outer_fold"] = pd.NA
    pooled["stage1_ll_per_trial"] = pooled["stage1_ll"] / pooled["n_test_trials"]
    pooled["summary_level"] = "pooled_oof"
    pooled["geometric_mean_probability_observed_choice"] = pooled[
        "stage1_ll_per_trial"
    ].map(math.exp)
    panel_c = pd.concat([fold_rows, pooled], ignore_index=True).sort_values(
        ["model_key", "condition", "summary_level", "outer_fold"], na_position="last"
    )

    write_csv(panel_a, output / "panel_a_inner_cv_gain.csv")
    write_csv(panel_b, output / "panel_b_selected_k.csv")
    write_csv(panel_c, output / "panel_c_outer_prediction.csv")

    dictionary = pd.DataFrame(
        [
            ("panel_a", "mean_gain_nats_per_trial", "Mean inner-held-out Stage-1 LL/trial gain over K=1 across outer-training splits"),
            ("panel_a", "min_gain_nats_per_trial", "Minimum descriptive gain across the five outer-training splits"),
            ("panel_a", "max_gain_nats_per_trial", "Maximum descriptive gain across the five outer-training splits"),
            ("panel_b", "selected_k", "K selected by inner CV within the corresponding outer-training split"),
            ("panel_c", "stage1_ll_per_trial", "Natural-log held-out Stage-1 likelihood divided by held-out trials"),
            ("panel_c", "geometric_mean_probability_observed_choice", "exp(stage1_ll_per_trial), the geometric mean probability assigned to the observed held-out action"),
        ],
        columns=["panel", "field", "definition"],
    )
    write_csv(dictionary, output / "data_dictionary.csv")

    validation = {
        "issue": 46,
        "figure": "ExtendedDataFigure1",
        "schema_version": 1,
        "status": "prototype_source_data",
        "upstream_artifact_id": config["source"]["upstream_artifact_id"],
        "upstream_files": {
            str(inner_path): {"sha256": sha256(inner_path), "rows": len(inner)},
            str(outer_path): {"sha256": sha256(outer_path), "rows": len(outer)},
        },
        "coverage": {
            "models": len(expected_models),
            "conditions": len(expected_conditions),
            "candidates": len(expected_candidates),
            "outer_folds": 5,
            "inner_folds_per_score": sorted(inner["inner_folds"].unique().tolist()),
            "k_values": sorted(inner["k"].unique().tolist()),
            "outer_test_sessions_per_cell": int(pooled["n_test_sessions"].iloc[0]),
            "outer_test_trials_per_cell": int(pooled["n_test_trials"].iloc[0]),
        },
        "transformations": {
            "panel_a": "full-model inner-CV Stage-1 LL/trial minus same-split K=1; mean/min/max across five outer-training splits",
            "panel_b": "no aggregation; one selected K per model-condition-candidate-outer fold",
            "panel_c": "full-model outer-test Stage-1 log likelihood; exp(sum LL / sum trials) for pooled OOF summary",
        },
        "checks": {
            "row_counts": "pass",
            "complete_factorial_coverage": "pass",
            "finite_values": bool(
                panel_a.select_dtypes("number").map(math.isfinite).all().all()
                and panel_b.select_dtypes("number").map(math.isfinite).all().all()
                and panel_c.dropna(subset=["stage1_ll_per_trial"])
                .select_dtypes("number")
                .map(math.isfinite)
                .all()
                .all()
            ),
            "panel_c_probability_range": bool(
                panel_c["geometric_mean_probability_observed_choice"].between(0, 1).all()
            ),
        },
    }
    if not all(value == "pass" or value is True for value in validation["checks"].values()):
        raise RuntimeError(f"Source-data validation failed: {validation['checks']}")
    (output / "validation.json").write_text(json.dumps(validation, indent=2) + "\n")

    readme = """# Extended Data Figure 1 source data\n\nThese tables are deterministic derivatives of the frozen model-v2 nested-CV\nsummary tables registered under Issue #24. They support only the diagnostic\nclaims in `docs/figures/EXTENDED_DATA_FIGURE_CONTRACT.md`. Fold ranges and fold\npoints are descriptive and are not confidence intervals or statistical units.\n\n- `panel_a_inner_cv_gain.csv`: validation gain over K=1 for the full model.\n- `panel_b_selected_k.csv`: full and no-MBr selected K for every outer fold.\n- `panel_c_outer_prediction.csv`: fold-level and pooled OOF predictive scores.\n- `data_dictionary.csv`: plotted-field definitions.\n- `validation.json`: coverage, transformations and upstream hashes.\n- `checksums.sha256`: checksums of this source package.\n"""
    (output / "README.md").write_text(readme)

    package_files = sorted(path for path in output.iterdir() if path.name != "checksums.sha256")
    checksum_text = "".join(f"{sha256(path)}  {path.name}\n" for path in package_files)
    (output / "checksums.sha256").write_text(checksum_text)
    print(json.dumps(validation, indent=2))


if __name__ == "__main__":
    main()
