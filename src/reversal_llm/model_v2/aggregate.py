"""Second-level aggregation of state-free OOF estimands across eight cells."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from .statistics import condition_contrast, matched_cluster_bootstrap


def _cell_directories(run_directory: Path) -> list[Path]:
    return sorted(path for path in (run_directory / "cells").iterdir() if path.is_dir())


def _validate_matched_design(frame: pd.DataFrame, *, name: str) -> None:
    cell_columns = ["model", "condition"]
    cluster_columns = ["global_session_index", "environment_seed"]
    if frame.duplicated(cluster_columns + cell_columns).any():
        raise ValueError(f"Duplicate cell row within a matched cluster in {name}")
    clusters = frame[cluster_columns].drop_duplicates()
    if len(clusters) != 50:
        raise ValueError(f"Primary aggregation requires 50 matched clusters in {name}")
    if clusters["global_session_index"].nunique() != 50:
        raise ValueError(f"Environment seed is not uniquely matched to global session in {name}")
    expected_cells = set(map(tuple, frame[cell_columns].drop_duplicates().to_numpy()))
    if len(expected_cells) != 8:
        raise ValueError(f"Primary aggregation requires all eight model-condition cells in {name}")
    for _, group in frame.groupby(cluster_columns, sort=False):
        if set(map(tuple, group[cell_columns].to_numpy())) != expected_cells:
            raise ValueError(f"Matched cluster does not carry all eight cells in {name}")


def aggregate_primary_outputs(
    run_directory: str | Path,
    *,
    replicates: int,
    seed: int,
    progress_callback: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    root = Path(run_directory)
    deltas = pd.concat(
        [pd.read_csv(path / "session_delta_cvll_mbr.csv") for path in _cell_directories(root)],
        ignore_index=True,
    )
    magnitudes = pd.concat(
        [pd.read_csv(path / "session_oof_controller_magnitude.csv") for path in _cell_directories(root)],
        ignore_index=True,
    )
    _validate_matched_design(deltas, name="Delta CVLL")
    _validate_matched_design(magnitudes, name="controller magnitudes")
    deltas.to_csv(root / "all_cells_session_delta_cvll_mbr.csv", index=False)
    magnitudes.to_csv(root / "all_cells_session_controller_magnitude.csv", index=False)
    rows: list[dict[str, Any]] = []
    bootstrap_arrays: dict[str, np.ndarray] = {}

    def add_result(name: str, frame: pd.DataFrame, statistic, estimand: str) -> None:
        result = matched_cluster_bootstrap(
            frame,
            statistic,
            replicates=replicates,
            seed=seed,
        )
        rows.append(
            {
                "name": name,
                "estimand": estimand,
                "estimate": result["estimate"],
                "ci_lower": result["ci_lower"],
                "ci_upper": result["ci_upper"],
                "bootstrap_unit": "global_session_environment_seed_cluster",
                "replicates": replicates,
                "seed": seed,
            }
        )
        array_key = re.sub(r"[^a-zA-Z0-9._-]+", "_", name)
        bootstrap_arrays[array_key] = np.asarray(result["bootstrap_estimates"])
        if progress_callback is not None:
            progress_callback(name)

    for model in sorted(deltas["model"].unique()):
        model_delta = deltas.loc[deltas["model"] == model]
        model_magnitude = magnitudes.loc[magnitudes["model"] == model]
        for condition in ("cot", "nocot"):
            cell = model_delta.loc[model_delta["condition"] == condition]
            add_result(
                f"delta_cvll_mbr__{model}__{condition}",
                cell,
                lambda sample: float(sample["delta_stage1_ll_mbr"].sum() / sample["n_trials"].sum()),
                "held-out Stage-1 Delta CVLL_MBr per valid trial",
            )
        add_result(
            f"delta_cvll_mbr_cot_minus_nocot__{model}",
            model_delta,
            lambda sample: condition_contrast(
                sample,
                value_column="delta_stage1_ll_mbr_per_trial",
            ),
            "CoT minus no-CoT held-out Stage-1 Delta CVLL_MBr per trial",
        )
        add_result(
            f"effective_mbr_cot_minus_nocot__{model}",
            model_magnitude,
            lambda sample: condition_contrast(
                sample,
                value_column="effective_mbr_mean_abs_logit",
            ),
            "CoT minus no-CoT standardized effective MBr mean absolute logit",
        )

    add_result(
        "delta_cvll_mbr_cot_minus_nocot__four_model_mean",
        deltas,
        lambda sample: float(
            sample.groupby(["model", "condition"])["delta_stage1_ll_mbr_per_trial"]
            .mean()
            .unstack("condition")
            .eval("cot - nocot")
            .mean()
        ),
        "Unweighted four-model mean CoT minus no-CoT Stage-1 Delta CVLL_MBr per trial",
    )
    summary_frame = pd.DataFrame(rows)
    summary_frame.to_csv(root / "primary_matched_cluster_bootstrap.csv", index=False)
    np.savez_compressed(root / "primary_matched_cluster_bootstrap_draws.npz", **bootstrap_arrays)
    summary = {
        "model_version": "model-v2",
        "bootstrap_unit": "global_session_environment_seed_cluster",
        "replicates": replicates,
        "seed": seed,
        "estimands": rows,
    }
    (root / "primary_aggregate_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
    return summary
