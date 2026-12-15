"""Paper-candidate tables and figures for independently audited Issue #17 outputs."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


TARGET_ORDER = ["advice_mbr", "advice_mfr", "advice_mbc", "advice_mfc"]
TARGET_LABELS = {
    "advice_mbr": "MBr",
    "advice_mfr": "MFr",
    "advice_mbc": "MBc",
    "advice_mfc": "MFc",
    "effective_mbr": "effective MBr",
    "effective_mfr": "effective MFr",
    "effective_mbc": "effective MBc",
    "effective_mfc": "effective MFc",
}
MODEL_LABELS = {
    "qwen3_14b": "Qwen3-14B",
    "gemma4_12b": "Gemma4-12B",
    "glm47_flash": "GLM-4.7-Flash",
    "qwen35_35b_a3b": "Qwen3.5-35B-A3B",
    "equal_model_mean": "Equal-model mean",
}
MODEL_COLORS = {
    "qwen3_14b": "#3B82F6",
    "gemma4_12b": "#F59E0B",
    "glm47_flash": "#10B981",
    "qwen35_35b_a3b": "#A855F7",
    "equal_model_mean": "#111827",
}
CHECKPOINT_COLORS = {
    "nocot_assistant": "#9CA3AF",
    "cot_assistant": "#3B82F6",
    "cot_think_end": "#EF4444",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _bootstrap(values: np.ndarray, *, seed: int = 20_260_901) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=np.float64)
    if values.shape != (50,) or not np.isfinite(values).all():
        raise ValueError("Analysis bootstrap requires 50 finite matched clusters")
    generator = np.random.default_rng(seed)
    indices = generator.integers(0, 50, size=(10_000, 50))
    draws = values[indices].mean(axis=1)
    low, high = np.percentile(draws, [2.5, 97.5])
    return float(values.mean()), float(low), float(high)


def equal_model_absolute_bootstrap(sessions: pd.DataFrame) -> pd.DataFrame:
    """Average models within matched session before the fixed cluster bootstrap."""

    retained = sessions.loc[sessions["negative_control"].eq("none")].copy()
    environment_counts = retained.groupby("global_session_index")["environment_seed"].nunique()
    if not environment_counts.eq(1).all():
        raise ValueError("Global session does not map to one environment seed")
    rows: list[dict[str, object]] = []
    for key, group in retained.groupby(["condition", "checkpoint", "target"], sort=True):
        per_cluster = (
            group.groupby("global_session_index", sort=True)["partial_r2_vs_history"]
            .mean()
            .reindex(range(50))
        )
        estimate, low, high = _bootstrap(per_cluster.to_numpy())
        rows.append(
            {
                "condition": key[0],
                "checkpoint": key[1],
                "target": key[2],
                "model_key": "equal_model_mean",
                "metric": "partial_r2_vs_history",
                "estimate": estimate,
                "ci_low": low,
                "ci_high": high,
                "n_models": group["model_key"].nunique(),
                "n_clusters": 50,
                "bootstrap_replicates": 10_000,
                "bootstrap_seed": 20_260_901,
            }
        )
    return pd.DataFrame(rows)


def model_agreement(contrasts: pd.DataFrame) -> pd.DataFrame:
    retained = contrasts.loc[
        contrasts["model_key"].ne("equal_model_mean")
        & contrasts["target"].isin(TARGET_ORDER)
    ]
    return (
        retained.groupby(["contrast", "target"], sort=True)
        .agg(
            n_models=("model_key", "nunique"),
            n_positive_point_estimates=("estimate", lambda x: int((x > 0).sum())),
            n_positive_intervals=("ci_low", lambda x: int((x > 0).sum())),
            n_negative_intervals=("ci_high", lambda x: int((x < 0).sum())),
            min_estimate=("estimate", "min"),
            max_estimate=("estimate", "max"),
        )
        .reset_index()
    )


def descriptive_normalized_depth(run_root: Path) -> pd.DataFrame:
    """Interpolate outer-test descriptive curves to one normalized-depth grid."""

    grid = np.linspace(0.0, 1.0, 41)
    frames = []
    for path in sorted(run_root.glob("*/*/*/outer_*/none/descriptive_layer_curves.csv")):
        frame = pd.read_csv(path)
        frame = frame.loc[frame["target"].isin(TARGET_ORDER)]
        frames.append(frame)
    curves = pd.concat(frames, ignore_index=True)
    rows: list[dict[str, object]] = []
    keys = ["model_key", "condition", "checkpoint", "outer_fold", "target"]
    for key, group in curves.groupby(keys, sort=True):
        ordered = group.sort_values("normalized_depth")
        values = np.interp(
            grid,
            ordered["normalized_depth"].to_numpy(dtype=float),
            ordered["outer_mean_session_partial_r2"].to_numpy(dtype=float),
        )
        for depth, value in zip(grid, values, strict=True):
            rows.append(
                {
                    **dict(zip(keys, key, strict=True)),
                    "normalized_depth": depth,
                    "outer_mean_session_partial_r2": value,
                }
            )
    interpolated = pd.DataFrame(rows)
    model_curves = (
        interpolated.groupby(
            ["model_key", "condition", "checkpoint", "target", "normalized_depth"],
            sort=True,
        )["outer_mean_session_partial_r2"]
        .mean()
        .reset_index()
        .rename(columns={"outer_mean_session_partial_r2": "estimate"})
    )
    equal_model = (
        model_curves.groupby(
            ["condition", "checkpoint", "target", "normalized_depth"], sort=True
        )["estimate"]
        .mean()
        .reset_index()
    )
    equal_model.insert(0, "model_key", "equal_model_mean")
    return pd.concat([model_curves, equal_model], ignore_index=True)


def _style_axis(axis: plt.Axes) -> None:
    axis.spines[["top", "right"]].set_visible(False)
    axis.tick_params(labelsize=8)
    axis.grid(axis="y", color="#E5E7EB", linewidth=0.6, zorder=0)


def plot_matched_contrasts(contrasts: pd.DataFrame, destination: Path) -> None:
    contrasts = contrasts.loc[contrasts["target"].isin(TARGET_ORDER)].copy()
    contrasts["target"] = pd.Categorical(contrasts["target"], TARGET_ORDER, ordered=True)
    panels = [
        ("cot_minus_nocot_assistant", "CoT − No-CoT at assistant"),
        ("cot_think_end_minus_assistant", "think_end − assistant within CoT"),
    ]
    models = [*MODEL_LABELS]
    offsets = np.linspace(-0.27, 0.27, len(models))
    figure, axes = plt.subplots(1, 2, figsize=(10.4, 4.2), sharey=True)
    for axis, (contrast_name, title) in zip(axes, panels, strict=True):
        panel = contrasts.loc[contrasts["contrast"].eq(contrast_name)]
        for offset, model in zip(offsets, models, strict=True):
            subset = panel.loc[panel["model_key"].eq(model)].sort_values("target")
            y = np.arange(len(TARGET_ORDER)) + offset
            linewidth = 2.0 if model == "equal_model_mean" else 0.9
            markersize = 6.5 if model == "equal_model_mean" else 4.0
            axis.errorbar(
                subset["estimate"],
                y,
                xerr=np.vstack(
                    [
                        subset["estimate"].to_numpy() - subset["ci_low"].to_numpy(),
                        subset["ci_high"].to_numpy() - subset["estimate"].to_numpy(),
                    ]
                ),
                fmt="o",
                color=MODEL_COLORS[model],
                linewidth=linewidth,
                markersize=markersize,
                capsize=2,
                label=MODEL_LABELS[model],
                zorder=3,
            )
        axis.axvline(0, color="#6B7280", linewidth=0.8)
        axis.set_title(title, fontsize=10, weight="bold")
        axis.set_xlabel("Matched Δ partial $R^2$ vs history", fontsize=9)
        axis.set_yticks(np.arange(len(TARGET_ORDER)), [TARGET_LABELS[t] for t in TARGET_ORDER])
        _style_axis(axis)
    axes[0].invert_yaxis()
    axes[1].legend(frameon=False, fontsize=7, loc="lower right")
    figure.suptitle("CoT selectively increases decodability of prospective reward advice", fontsize=12)
    figure.tight_layout()
    figure.savefig(destination.with_suffix(".png"), dpi=240, bbox_inches="tight")
    figure.savefig(destination.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)


def plot_absolute_encoding(cells: pd.DataFrame, equal: pd.DataFrame, destination: Path) -> None:
    cells = cells.loc[
        cells["negative_control"].eq("none") & cells["target"].isin(TARGET_ORDER)
    ].copy()
    retained = pd.concat(
        [
            cells,
            equal.assign(negative_control="none"),
        ],
        ignore_index=True,
        sort=False,
    )
    checkpoints = [
        ("nocot", "assistant", "No-CoT\nassistant"),
        ("cot", "assistant", "CoT\nassistant"),
        ("cot", "think_end", "CoT\nthink_end"),
    ]
    models = [*MODEL_LABELS]
    offsets = np.linspace(-0.22, 0.22, len(models))
    figure, axes = plt.subplots(1, 4, figsize=(13.2, 3.7), sharey=False)
    for axis, target in zip(axes, TARGET_ORDER, strict=True):
        panel = retained.loc[retained["target"].eq(target)]
        for offset, model in zip(offsets, models, strict=True):
            values = []
            lows = []
            highs = []
            for condition, checkpoint, _ in checkpoints:
                row = panel.loc[
                    panel["model_key"].eq(model)
                    & panel["condition"].eq(condition)
                    & panel["checkpoint"].eq(checkpoint)
                ].iloc[0]
                values.append(row["estimate"])
                lows.append(row["ci_low"])
                highs.append(row["ci_high"])
            values_array = np.asarray(values)
            axis.errorbar(
                np.arange(3) + offset,
                values_array,
                yerr=np.vstack([values_array - lows, np.asarray(highs) - values_array]),
                fmt="o",
                color=MODEL_COLORS[model],
                linewidth=1.7 if model == "equal_model_mean" else 0.8,
                markersize=5.5 if model == "equal_model_mean" else 3.5,
                capsize=1.5,
                zorder=3,
            )
        axis.axhline(0, color="#6B7280", linewidth=0.8)
        axis.set_xticks(np.arange(3), [label for _, _, label in checkpoints])
        axis.set_title(TARGET_LABELS[target], fontsize=10, weight="bold")
        axis.set_ylabel("Held-out partial $R^2$ vs history", fontsize=8)
        _style_axis(axis)
    handles = [
        plt.Line2D([], [], marker="o", linestyle="", color=MODEL_COLORS[m], label=MODEL_LABELS[m])
        for m in models
    ]
    figure.legend(
        handles=handles,
        frameon=False,
        fontsize=7,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.91),
        ncol=5,
    )
    figure.suptitle("Absolute pre-choice controller decodability", y=0.99, fontsize=12)
    figure.tight_layout(rect=(0, 0, 1, 0.82))
    figure.savefig(destination.with_suffix(".png"), dpi=240, bbox_inches="tight")
    figure.savefig(destination.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)


def plot_depth_profiles(curves: pd.DataFrame, destination: Path) -> None:
    curves = curves.loc[curves["model_key"].eq("equal_model_mean")]
    lines = [
        ("nocot", "assistant", "No-CoT assistant", CHECKPOINT_COLORS["nocot_assistant"]),
        ("cot", "assistant", "CoT assistant", CHECKPOINT_COLORS["cot_assistant"]),
        ("cot", "think_end", "CoT think_end", CHECKPOINT_COLORS["cot_think_end"]),
    ]
    figure, axes = plt.subplots(1, 4, figsize=(12.5, 3.3), sharex=True)
    for axis, target in zip(axes, TARGET_ORDER, strict=True):
        for condition, checkpoint, label, color in lines:
            subset = curves.loc[
                curves["condition"].eq(condition)
                & curves["checkpoint"].eq(checkpoint)
                & curves["target"].eq(target)
            ].sort_values("normalized_depth")
            axis.plot(subset["normalized_depth"], subset["estimate"], label=label, color=color)
        axis.axhline(0, color="#6B7280", linewidth=0.8)
        axis.set_title(TARGET_LABELS[target], fontsize=10, weight="bold")
        axis.set_xlabel("Normalized depth", fontsize=8)
        axis.set_ylabel("Descriptive outer partial $R^2$", fontsize=8)
        _style_axis(axis)
    axes[-1].legend(frameon=False, fontsize=7)
    figure.suptitle("Descriptive depth profiles; paper-facing layers use inner-CV selection", fontsize=11)
    figure.tight_layout()
    figure.savefig(destination.with_suffix(".png"), dpi=240, bbox_inches="tight")
    figure.savefig(destination.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)


def run_scientific_analysis(run_root: Path) -> Path:
    run_root = run_root.resolve()
    audit_root = run_root / "independent_audit_v1"
    audit_validation = json.loads((audit_root / "validation.json").read_text())
    if not audit_validation.get("valid"):
        raise ValueError("Independent audit is not valid")
    destination = run_root / "analysis_v2"
    if destination.exists():
        raise FileExistsError(f"Analysis output already exists: {destination}")
    temporary = destination.with_name(f".{destination.name}.{os.getpid()}.tmp")
    temporary.mkdir(parents=True)
    sessions = pd.read_csv(audit_root / "session_partial_r2_recomputed.csv")
    cells = pd.read_csv(audit_root / "cell_bootstrap_recomputed.csv")
    contrasts = pd.read_csv(audit_root / "matched_contrasts_recomputed.csv")
    choices = pd.read_csv(audit_root / "choice_control_bootstrap_recomputed.csv")
    controls = pd.read_csv(audit_root / "control_diagnostics.csv")
    depths = pd.read_csv(audit_root / "selected_depth_summary.csv")

    equal = equal_model_absolute_bootstrap(sessions)
    agreement = model_agreement(contrasts)
    curves = descriptive_normalized_depth(run_root)
    primary_cells = cells.loc[
        cells["negative_control"].eq("none") & cells["target"].isin(TARGET_ORDER)
    ].copy()
    primary_contrasts = contrasts.loc[contrasts["target"].isin(TARGET_ORDER)].copy()
    effective_contrasts = contrasts.loc[contrasts["target"].str.startswith("effective_")].copy()

    tables = {
        "primary_cell_bootstrap.csv": primary_cells,
        "equal_model_absolute_bootstrap.csv": equal,
        "primary_matched_contrasts.csv": primary_contrasts,
        "secondary_effective_matched_contrasts.csv": effective_contrasts,
        "model_agreement.csv": agreement,
        "selected_depth_summary.csv": depths.loc[depths["target"].isin(TARGET_ORDER)],
        "normalized_depth_descriptive.csv": curves,
        "negative_control_diagnostics.csv": controls,
        "choice_positive_control.csv": choices,
    }
    for name, frame in tables.items():
        frame.to_csv(temporary / name, index=False)
    plot_matched_contrasts(primary_contrasts, temporary / "primary_matched_contrasts")
    plot_absolute_encoding(primary_cells, equal, temporary / "absolute_encoding")
    plot_depth_profiles(curves, temporary / "normalized_depth_profiles")

    output_paths = sorted(path for path in temporary.iterdir() if path.is_file())
    try:
        analysis_commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parents[3],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        analysis_commit = "unknown"
    validation = {
        "schema_version": 1,
        "issue": 17,
        "run_id": run_root.name,
        "source_audit_validation_sha256": _sha256(audit_root / "validation.json"),
        "analysis_git_commit": analysis_commit,
        "primary_metric": "outer_session_heldout_partial_r2_vs_nuisance_plus_history",
        "primary_cross_condition_contrast": "cot_minus_nocot_assistant",
        "primary_within_cot_contrast": "cot_think_end_minus_assistant",
        "depth_profiles_are_descriptive": True,
        "valid": True,
        "output_sha256": {path.name: _sha256(path) for path in output_paths},
    }
    (temporary / "validation.json").write_text(json.dumps(validation, indent=2) + "\n")
    (temporary / "_SUCCESS").write_text("complete\n")
    temporary.replace(destination)
    return destination
