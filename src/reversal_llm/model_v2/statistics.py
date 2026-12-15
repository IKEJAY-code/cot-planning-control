"""Matched global-session/environment-seed cluster bootstrap."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd


def matched_cluster_bootstrap(
    frame: pd.DataFrame,
    statistic: Callable[[pd.DataFrame], float],
    *,
    cluster_columns: tuple[str, ...] = ("global_session_index", "environment_seed"),
    replicates: int = 10_000,
    seed: int = 20260831,
) -> dict[str, Any]:
    missing = set(cluster_columns) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing matched-cluster columns: {sorted(missing)}")
    cluster_rows = frame.loc[:, list(cluster_columns)].drop_duplicates().sort_values(
        list(cluster_columns)
    )
    clusters = [tuple(row) for row in cluster_rows.itertuples(index=False, name=None)]
    if len(clusters) == 0:
        raise ValueError("No clusters available for bootstrap")
    grouped = {
        cluster: frame.loc[
            np.logical_and.reduce(
                [frame[column].to_numpy() == value for column, value in zip(cluster_columns, cluster)]
            )
        ]
        for cluster in clusters
    }
    rng = np.random.default_rng(seed)
    estimates = np.empty(replicates, dtype=np.float64)
    for replicate in range(replicates):
        draw = rng.integers(0, len(clusters), size=len(clusters))
        sample = pd.concat([grouped[clusters[index]] for index in draw], ignore_index=True)
        estimates[replicate] = statistic(sample)
    observed = float(statistic(frame))
    lower, upper = np.percentile(estimates, [2.5, 97.5])
    return {
        "estimate": observed,
        "ci_lower": float(lower),
        "ci_upper": float(upper),
        "replicates": replicates,
        "seed": seed,
        "cluster_columns": list(cluster_columns),
        "bootstrap_estimates": estimates,
    }


def condition_contrast(
    frame: pd.DataFrame,
    *,
    value_column: str,
    positive: str = "cot",
    negative: str = "nocot",
) -> float:
    means = frame.groupby("condition")[value_column].mean()
    return float(means[positive] - means[negative])
