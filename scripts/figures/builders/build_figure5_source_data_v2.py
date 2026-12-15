"""Build traceable source-data tables for the Issue #32 Figure 5 redesign."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


MODELS = ["qwen3_14b", "gemma4_12b", "glm47_flash", "qwen35_35b_a3b"]
MODEL_LABELS = {
    "qwen3_14b": "Qwen3-14B",
    "gemma4_12b": "Gemma4-12B",
    "glm47_flash": "GLM-4.7-Flash",
    "qwen35_35b_a3b": "Qwen3.5-35B-A3B",
    "equal_model_mean": "Across models",
}
CHECKPOINTS = [
    ("nocot", "assistant", "No-CoT answer start", 0),
    ("cot", "assistant", "CoT before reasoning", 1),
    ("cot", "think_end", "CoT after reasoning", 2),
]
DIRECT_METRIC = "direct_reasoning_absolute_incremental_r2"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary-dir", type=Path, required=True)
    parser.add_argument("--audit-validation", type=Path, required=True)
    parser.add_argument("--behavior-summary", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_csv(frame: pd.DataFrame, path: Path) -> None:
    frame.to_csv(path, index=False, lineterminator="\n", float_format="%.17g")


def require_columns(frame: pd.DataFrame, columns: set[str], name: str) -> None:
    missing = columns - set(frame.columns)
    if missing:
        raise ValueError(f"{name} is missing columns: {sorted(missing)}")


def validate_registered_inputs(
    summary_dir: Path, audit_validation: Path, behavior_summary: Path
) -> dict[str, object]:
    audit = json.loads(audit_validation.read_text())
    if audit.get("valid") is not True:
        raise ValueError("independent activation audit is not valid")
    if audit.get("prediction_files") != 680:
        raise ValueError("independent audit does not cover 680 prediction files")
    if audit.get("trials_per_session") != 250:
        raise ValueError("independent audit does not confirm 250 trials per session")
    if audit.get("denominator") != "sum_outer_test((target-outer_training_target_mean)^2)":
        raise ValueError("independent audit denominator is not the registered target SST")
    if max(audit["max_abs_difference_from_production"].values()) > audit["numerical_tolerance"]:
        raise ValueError("independent audit exceeds its registered tolerance")

    summary_validation_path = summary_dir / "validation.json"
    summary_validation = json.loads(summary_validation_path.read_text())
    if summary_validation.get("valid") is not True:
        raise ValueError("production summary is not valid")

    expected = {
        "descriptive_layer_curves.csv",
        "paired_real_minus_circular_shift.csv",
        "single_real_minus_circular_shift.csv",
    }
    missing = [name for name in expected if not (summary_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"summary directory is incomplete: {missing}")
    if not behavior_summary.is_file():
        raise FileNotFoundError(behavior_summary)

    return {
        "summary_validation": summary_validation_path,
        "audit_validation": audit_validation,
        "behavior_summary": behavior_summary,
    }


def build_panel_a(layer_curves: pd.DataFrame) -> pd.DataFrame:
    require_columns(
        layer_curves,
        {
            "model_key",
            "condition",
            "checkpoint",
            "outer_fold",
            "target",
            "baseline_profile",
            "negative_control",
            "layer",
            "normalized_depth",
            "sse_baseline",
            "sse_extended",
            "sst_target",
            "analysis_phase",
        },
        "descriptive_layer_curves",
    )
    keep = layer_curves.loc[
        layer_curves["model_key"].isin(MODELS)
        & layer_curves["target"].eq("advice_mbr")
        & layer_curves["baseline_profile"].eq("technical_temporal")
        & layer_curves["analysis_phase"].isna()
    ].copy()
    checkpoint_keys = {(condition, checkpoint) for condition, checkpoint, _, _ in CHECKPOINTS}
    keep = keep.loc[
        keep[["condition", "checkpoint"]].apply(tuple, axis=1).isin(checkpoint_keys)
    ]
    keep["numerator"] = keep["sse_baseline"] - keep["sse_extended"]

    keys = [
        "model_key",
        "condition",
        "checkpoint",
        "negative_control",
        "layer",
        "normalized_depth",
    ]
    counts = keep.groupby(keys, observed=True)["outer_fold"].nunique()
    if not counts.eq(5).all():
        raise ValueError("each layer/control cell must contain five outer folds")
    pooled = (
        keep.groupby(keys, as_index=False, observed=True)
        .agg(numerator=("numerator", "sum"), denominator=("sst_target", "sum"))
    )
    if (pooled["denominator"] <= 0).any():
        raise ValueError("Panel A contains a non-positive target-SST denominator")
    pooled["absolute_incremental_r2"] = pooled["numerator"] / pooled["denominator"]
    wide = pooled.pivot(
        index=["model_key", "condition", "checkpoint", "layer", "normalized_depth"],
        columns="negative_control",
        values=["absolute_incremental_r2", "numerator", "denominator"],
    )
    wide.columns = [f"{metric}__{control}" for metric, control in wide.columns]
    wide = wide.reset_index()
    real = "absolute_incremental_r2__none"
    control = "absolute_incremental_r2__circular_shift_residual"
    if wide[[real, control]].isna().any().any():
        raise ValueError("Panel A real/control pairing is incomplete")
    wide["corrected_absolute_incremental_r2"] = wide[real] - wide[control]
    wide["corrected_percent_target_variance"] = 100 * wide[
        "corrected_absolute_incremental_r2"
    ]
    checkpoint_meta = pd.DataFrame(
        CHECKPOINTS,
        columns=["condition", "checkpoint", "checkpoint_display", "checkpoint_order"],
    )
    wide = wide.merge(checkpoint_meta, on=["condition", "checkpoint"], validate="many_to_one")
    wide["model_display"] = wide["model_key"].map(MODEL_LABELS)
    wide["model_order"] = wide["model_key"].map({key: i for i, key in enumerate(MODELS)})
    columns = [
        "model_key",
        "model_display",
        "model_order",
        "condition",
        "checkpoint",
        "checkpoint_display",
        "checkpoint_order",
        "layer",
        "normalized_depth",
        real,
        control,
        "corrected_absolute_incremental_r2",
        "corrected_percent_target_variance",
        "numerator__none",
        "denominator__none",
        "numerator__circular_shift_residual",
        "denominator__circular_shift_residual",
    ]
    return wide[columns].sort_values(
        ["model_order", "checkpoint_order", "normalized_depth"]
    )


def build_panel_b(paired: pd.DataFrame) -> pd.DataFrame:
    require_columns(
        paired,
        {
            "model_key",
            "condition",
            "checkpoint",
            "target",
            "baseline_profile",
            "contrast",
            "metric",
            "estimate",
            "ci_low",
            "ci_high",
            "real_estimate",
            "circular_control_estimate",
            "n_clusters",
            "bootstrap_replicates",
            "bootstrap_seed",
        },
        "paired_real_minus_circular_shift",
    )
    keep = paired.loc[
        paired["condition"].eq("cot")
        & paired["checkpoint"].eq("assistant_plus_think_end")
        & paired["target"].eq("advice_mbr")
        & paired["contrast"].eq("real_minus_circular_shift")
        & paired["metric"].eq(DIRECT_METRIC)
        & paired["baseline_profile"].isin(["technical_temporal", "history_rich"])
        & paired["model_key"].isin(MODELS + ["equal_model_mean"])
    ].copy()
    if len(keep) != 10:
        raise ValueError(f"expected 10 Panel B rows, found {len(keep)}")
    if not keep["n_clusters"].eq(50).all() or not keep["bootstrap_replicates"].eq(10_000).all():
        raise ValueError("Panel B inference metadata is inconsistent")
    keep["model_display"] = keep["model_key"].map(MODEL_LABELS)
    order = {key: i for i, key in enumerate(MODELS + ["equal_model_mean"])}
    keep["model_order"] = keep["model_key"].map(order)
    keep["baseline_display"] = keep["baseline_profile"].map(
        {
            "technical_temporal": "Beyond timing controls",
            "history_rich": "Beyond full task history",
        }
    )
    keep["baseline_order"] = keep["baseline_profile"].map(
        {"technical_temporal": 0, "history_rich": 1}
    )
    for source, target in [
        ("estimate", "estimate_percent_target_variance"),
        ("ci_low", "ci_low_percent_target_variance"),
        ("ci_high", "ci_high_percent_target_variance"),
        ("real_estimate", "real_percent_target_variance"),
        ("circular_control_estimate", "circular_percent_target_variance"),
    ]:
        keep[target] = 100 * keep[source]
    return keep.sort_values(["model_order", "baseline_order"]).reset_index(drop=True)


def build_panel_c(panel_b: pd.DataFrame, behavior: pd.DataFrame) -> pd.DataFrame:
    require_columns(
        behavior,
        {
            "model_id",
            "model_display",
            "condition",
            "contrast",
            "estimand",
            "unit",
            "estimate",
            "ci_lower",
            "ci_upper",
            "n_clusters",
            "bootstrap_replicates",
            "bootstrap_seed",
        },
        "figure2_planning_summary",
    )
    behavior_cot = behavior.loc[
        behavior["model_id"].isin(MODELS)
        & behavior["condition"].eq("cot")
        & behavior["contrast"].eq("none")
        & behavior["estimand"].eq("delta_cvll_mbr_stage1_per_trial")
    ].copy()
    if len(behavior_cot) != 4:
        raise ValueError(f"expected four CoT behavioural rows, found {len(behavior_cot)}")
    activation = panel_b.loc[
        panel_b["model_key"].isin(MODELS)
        & panel_b["baseline_profile"].eq("history_rich")
    ][
        [
            "model_key",
            "estimate",
            "ci_low",
            "ci_high",
            "estimate_percent_target_variance",
            "ci_low_percent_target_variance",
            "ci_high_percent_target_variance",
        ]
    ].rename(columns={"model_key": "model_id"})
    joined = behavior_cot.merge(activation, on="model_id", validate="one_to_one")
    joined["model_key"] = joined["model_id"]
    joined["model_order"] = joined["model_key"].map(
        {key: i for i, key in enumerate(MODELS)}
    )
    for source, target in [
        ("estimate_x", "behavior_nats_per_100_trials"),
        ("ci_lower", "behavior_ci_low_nats_per_100_trials"),
        ("ci_upper", "behavior_ci_high_nats_per_100_trials"),
    ]:
        joined[target] = 100 * joined[source]
    joined = joined.rename(
        columns={
            "estimate_x": "behavior_delta_cvll_mbr_per_trial",
            "estimate_y": "representation_delta_r2",
            "ci_low": "representation_ci_low",
            "ci_high": "representation_ci_high",
            "n_clusters": "behavior_n_clusters",
            "bootstrap_replicates": "behavior_bootstrap_replicates",
            "bootstrap_seed": "behavior_bootstrap_seed",
        }
    )
    columns = [
        "model_key",
        "model_display",
        "model_order",
        "behavior_delta_cvll_mbr_per_trial",
        "ci_lower",
        "ci_upper",
        "behavior_nats_per_100_trials",
        "behavior_ci_low_nats_per_100_trials",
        "behavior_ci_high_nats_per_100_trials",
        "representation_delta_r2",
        "representation_ci_low",
        "representation_ci_high",
        "estimate_percent_target_variance",
        "ci_low_percent_target_variance",
        "ci_high_percent_target_variance",
        "unit",
        "behavior_n_clusters",
        "behavior_bootstrap_replicates",
        "behavior_bootstrap_seed",
    ]
    return joined[columns].sort_values("model_order")


def build_extended(single: pd.DataFrame) -> pd.DataFrame:
    require_columns(
        single,
        {
            "model_key",
            "condition",
            "checkpoint",
            "target",
            "baseline_profile",
            "metric",
            "estimate",
            "ci_low",
            "ci_high",
        },
        "single_real_minus_circular_shift",
    )
    checkpoints = {(condition, checkpoint) for condition, checkpoint, _, _ in CHECKPOINTS}
    keep = single.loc[
        single["model_key"].isin(MODELS + ["equal_model_mean"])
        & single["baseline_profile"].eq("technical_temporal")
        & single["metric"].eq("absolute_incremental_r2")
        & single[["condition", "checkpoint"]].apply(tuple, axis=1).isin(checkpoints)
    ].copy()
    if len(keep) != 60:
        raise ValueError(f"expected 60 controller-decoding rows, found {len(keep)}")
    keep["model_display"] = keep["model_key"].map(MODEL_LABELS)
    keep["target_display"] = keep["target"].map(
        {
            "advice_mbr": "Planning value",
            "advice_mfr": "Reward-learning value",
            "advice_mbc": "Reached-state history",
            "advice_mfc": "Previous-choice history",
        }
    )
    checkpoint_meta = pd.DataFrame(
        CHECKPOINTS,
        columns=["condition", "checkpoint", "checkpoint_display", "checkpoint_order"],
    )
    keep = keep.merge(checkpoint_meta, on=["condition", "checkpoint"], validate="many_to_one")
    keep["estimate_percent_target_variance"] = 100 * keep["estimate"]
    keep["ci_low_percent_target_variance"] = 100 * keep["ci_low"]
    keep["ci_high_percent_target_variance"] = 100 * keep["ci_high"]
    return keep.sort_values(["target", "model_key", "checkpoint_order"])


def data_dictionary() -> pd.DataFrame:
    rows = [
        ("corrected_absolute_incremental_r2", "ratio", "Real minus circular-shift held-out absolute incremental R2."),
        ("absolute_incremental_r2", "ratio", "(SSE_baseline - SSE_activation) / target SST."),
        ("direct_reasoning_absolute_incremental_r2", "ratio", "(SSE_best_pre - SSE_best_pre_plus_post) / target SST."),
        ("target SST", "squared target units", "Sum over outer-test trials of squared target deviations from the outer-training target mean."),
        ("behavior_delta_cvll_mbr_per_trial", "natural-log nats per valid Stage-1 trial", "Held-out Stage-1 CVLL(full) minus CVLL(independently refitted no-planning model), divided by valid held-out trials."),
        ("estimate_percent_target_variance", "percentage points", "One hundred times the corrected incremental R2."),
        ("behavior_nats_per_100_trials", "natural-log nats per 100 valid Stage-1 trials", "One hundred times delta_cvll_mbr_stage1_per_trial; display transformation only."),
        ("n_clusters", "matched clusters", "Global-session/environment-seed clusters resampled for uncertainty."),
    ]
    return pd.DataFrame(rows, columns=["field", "unit", "definition"])


def main() -> None:
    args = parse_args()
    inputs = validate_registered_inputs(
        args.summary_dir, args.audit_validation, args.behavior_summary
    )
    layer_curves = pd.read_csv(args.summary_dir / "descriptive_layer_curves.csv", low_memory=False)
    paired = pd.read_csv(args.summary_dir / "paired_real_minus_circular_shift.csv")
    single = pd.read_csv(args.summary_dir / "single_real_minus_circular_shift.csv")
    behavior = pd.read_csv(args.behavior_summary)

    panel_a = build_panel_a(layer_curves)
    panel_b = build_panel_b(paired)
    panel_c = build_panel_c(panel_b, behavior)
    extended = build_extended(single)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_frames = {
        "panel_a_layer_profiles.csv": panel_a,
        "panel_b_reasoning_increment.csv": panel_b,
        "panel_c_representation_behavior.csv": panel_c,
        "extended_controller_decoding.csv": extended,
        "data_dictionary.csv": data_dictionary(),
    }
    for name, frame in output_frames.items():
        write_csv(frame, args.output_dir / name)

    numeric_outputs = [path for path in args.output_dir.iterdir() if path.suffix == ".csv"]
    validation = {
        "schema_version": 1,
        "issue": 32,
        "status": "pass",
        "paper_facing": True,
        "figure": 5,
        "single_estimand": "(SSE_baseline-SSE_activation)/SST_target",
        "paired_reasoning_estimand": "(SSE_best_pre-SSE_best_pre_plus_post)/SST_target",
        "denominator": "sum_outer_test((target-outer_training_target_mean)^2)",
        "activation_contrast": "real_minus_within_session_circular_shift_residual",
        "independent_unit": "matched_global_session_environment_seed_cluster",
        "bootstrap_replicates": 10000,
        "activation_bootstrap_seed": 20260901,
        "behavior_bootstrap_seed": 20260831,
        "checks": {
            "independent_activation_audit_passed": True,
            "all_activation_prediction_files_audited": True,
            "target_sst_denominators_positive": True,
            "real_circular_layer_pairs_complete": True,
            "five_outer_folds_per_layer_control_cell": True,
            "four_model_behavior_join_one_to_one": True,
            "no_fold_variance_used_as_ci": True,
        },
        "row_counts": {name: len(frame) for name, frame in output_frames.items()},
        "input_sha256": {
            "activation_summary_validation.json": sha256(inputs["summary_validation"]),
            "activation_independent_audit_validation.json": sha256(
                inputs["audit_validation"]
            ),
            "figure2_planning_summary.csv": sha256(inputs["behavior_summary"]),
            "descriptive_layer_curves.csv": sha256(
                args.summary_dir / "descriptive_layer_curves.csv"
            ),
            "paired_real_minus_circular_shift.csv": sha256(
                args.summary_dir / "paired_real_minus_circular_shift.csv"
            ),
            "single_real_minus_circular_shift.csv": sha256(
                args.summary_dir / "single_real_minus_circular_shift.csv"
            ),
        },
        "output_sha256": {path.name: sha256(path) for path in sorted(numeric_outputs)},
    }
    validation_path = args.output_dir / "validation.json"
    validation_path.write_text(json.dumps(validation, indent=2, sort_keys=True) + "\n")
    print(validation_path)


if __name__ == "__main__":
    main()
