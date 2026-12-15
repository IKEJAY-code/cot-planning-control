#!/usr/bin/env python3
"""Independent structural audit of an Issue-35 Venditto-style K3 artifact."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from reversal_llm.model_v2.provenance import verify_checksums


def _require_unique(frame: pd.DataFrame, columns: list[str], label: str) -> None:
    if frame.duplicated(columns).any():
        raise ValueError(f"{label} contains duplicate keys: {columns}")


def _viterbi_temporal_diagnostics(
    temporal: pd.DataFrame, sessions: pd.DataFrame
) -> dict[str, object]:
    keys = ["model", "condition", "global_session_index"]
    active = temporal.loc[temporal["viterbi_active"] == 1].sort_values(keys + ["round"])
    path_rows: list[dict[str, object]] = []
    run_rows: list[dict[str, object]] = []
    for key, group in active.groupby(keys, sort=False):
        path = group["canonical_state"].to_numpy()
        starts = np.r_[0, np.flatnonzero(path[1:] != path[:-1]) + 1]
        stops = np.r_[starts[1:], len(path)]
        compressed = tuple(path[starts])
        path_rows.append(
            {
                **dict(zip(keys, key, strict=True)),
                "switches": len(starts) - 1,
                "starts_s1": path[0] == "S1",
                "no_return_s1_s2_s3": compressed == ("S1", "S2", "S3"),
            }
        )
        run_rows.extend(
            {
                **dict(zip(keys, key, strict=True)),
                "canonical_state": state,
                "run_length": int(stop - start),
            }
            for state, start, stop in zip(path[starts], starts, stops, strict=True)
        )
    paths = pd.DataFrame(path_rows)
    runs = pd.DataFrame(run_rows)
    recorded_switches = (
        sessions.groupby(keys)["viterbi_run_count"].sum().sub(1).sort_index()
    )
    reproduced_switches = paths.set_index(keys)["switches"].sort_index()
    if not np.array_equal(recorded_switches.to_numpy(), reproduced_switches.to_numpy()):
        raise ValueError("Viterbi paths do not reproduce session run counts")

    condition: dict[str, object] = {}
    for label, group in paths.groupby("condition"):
        condition[label] = {
            "sessions": len(group),
            "mean_switches": float(group["switches"].mean()),
            "median_switches": float(group["switches"].median()),
            "switches_iqr": [
                float(group["switches"].quantile(0.25)),
                float(group["switches"].quantile(0.75)),
            ],
            "starts_s1_fraction": float(group["starts_s1"].mean()),
            "no_return_s1_s2_s3_sessions": int(group["no_return_s1_s2_s3"].sum()),
        }
    cot_paths = paths.loc[paths["condition"] == "cot"]
    model_switches = cot_paths.groupby("model")["switches"].mean().to_dict()
    cot_runs = runs.loc[runs["condition"] == "cot"]
    median_run_length = cot_runs.groupby("canonical_state")["run_length"].median().to_dict()
    return {
        "condition": condition,
        "cot_mean_switches_by_model": {
            str(model): float(value) for model, value in model_switches.items()
        },
        "cot_median_run_length_by_state": {
            str(state): float(value) for state, value in median_run_length.items()
        },
    }


def validate(analysis_root: Path) -> dict[str, object]:
    root = analysis_root.resolve()
    verify_checksums(root)
    if not (root / "_SUCCESS").exists():
        raise RuntimeError("Venditto-style K3 artifact is incomplete")

    states = pd.read_csv(root / "venditto_canonical_state_profiles.csv")
    contrasts = pd.read_csv(root / "venditto_fit_contrasts.csv")
    model_states = pd.read_csv(root / "venditto_model_state_profiles.csv")
    model_contrasts = pd.read_csv(root / "venditto_model_contrasts.csv")
    cross_model = pd.read_csv(root / "venditto_cross_model_contrast_summary.csv")
    sessions = pd.read_csv(root / "venditto_oof_session_states.csv")
    temporal = pd.read_csv(root / "venditto_oof_temporal_states.csv.gz")
    temporal_summary = pd.read_csv(root / "venditto_equal_model_temporal_summary.csv")
    bootstrap = pd.read_csv(root / "venditto_matched_cluster_bootstrap.csv")

    expected_rows = {
        "states": 120,
        "contrasts": 40,
        "model_states": 24,
        "model_contrasts": 8,
        "sessions": 1200,
        "temporal": 300000,
        "temporal_summary": 1500,
        "bootstrap": 18,
    }
    observed_rows = {
        "states": len(states),
        "contrasts": len(contrasts),
        "model_states": len(model_states),
        "model_contrasts": len(model_contrasts),
        "sessions": len(sessions),
        "temporal": len(temporal),
        "temporal_summary": len(temporal_summary),
        "bootstrap": len(bootstrap),
    }
    if observed_rows != expected_rows:
        raise ValueError(f"Unexpected row coverage: {observed_rows}")

    _require_unique(states, ["model", "condition", "outer_fold", "canonical_state"], "states")
    _require_unique(contrasts, ["model", "condition", "outer_fold"], "contrasts")
    _require_unique(
        sessions,
        ["model", "condition", "global_session_index", "canonical_state"],
        "sessions",
    )
    _require_unique(
        temporal,
        ["model", "condition", "global_session_index", "round", "canonical_state"],
        "temporal",
    )

    indexed = states.set_index(["model", "condition", "outer_fold", "canonical_state"])
    s1 = indexed.xs("S1", level="canonical_state")
    s2 = indexed.xs("S2", level="canonical_state")
    s3 = indexed.xs("S3", level="canonical_state")
    if not (
        (s1["initial_state_probability"] > s2["initial_state_probability"]).all()
        and (s1["initial_state_probability"] > s3["initial_state_probability"]).all()
        and (s2["beta_MBr"] > s3["beta_MBr"]).all()
    ):
        raise ValueError("Canonical ordering invariants failed")

    session_sums = sessions.groupby(
        ["model", "condition", "global_session_index"]
    )["smoothed_occupancy"].sum()
    temporal_probability_sums = temporal.groupby(
        ["model", "condition", "global_session_index", "round"]
    )["smoothed_probability"].sum()
    temporal_viterbi_sums = temporal.groupby(
        ["model", "condition", "global_session_index", "round"]
    )["viterbi_active"].sum()
    maximum_closure_error = float(
        max(
            np.max(np.abs(session_sums.to_numpy() - 1.0)),
            np.max(np.abs(temporal_probability_sums.to_numpy() - 1.0)),
        )
    )
    if maximum_closure_error > 1e-10 or not (temporal_viterbi_sums == 1).all():
        raise ValueError("State posterior or Viterbi closure failed")

    if set(states["canonical_state"]) != {"S1", "S2", "S3"}:
        raise ValueError("Canonical state vocabulary is incomplete")
    if set(states["condition"]) != {"cot", "nocot"} or states["model"].nunique() != 4:
        raise ValueError("Model-condition coverage is incomplete")
    if states["outer_fold"].nunique() != 5:
        raise ValueError("Outer-fold coverage is incomplete")
    if temporal["round"].min() != 1 or temporal["round"].max() != 250:
        raise ValueError("Temporal output does not cover rounds 1..250")

    guaranteed = set(
        cross_model.loc[cross_model["ordering_guaranteed"], "contrast"]
    )
    expected_guaranteed = {
        "s1_pi_minus_s2_pi",
        "s1_pi_minus_s3_pi",
        "s2_beta_MBr_minus_s3",
    }
    if guaranteed != expected_guaranteed:
        raise ValueError(f"Ordering-guaranteed contrast labels differ: {guaranteed}")
    if (
        set(bootstrap["canonical_state"]) != {"S1", "S2", "S3"}
        or bootstrap["metric"].nunique() != 6
        or not (bootstrap["bootstrap_replicates"] == 10000).all()
        or not (bootstrap["n_clusters"] == 50).all()
    ):
        raise ValueError("Matched-cluster bootstrap coverage or contract failed")

    temporal_diagnostics = _viterbi_temporal_diagnostics(temporal, sessions)

    return {
        "status": "validated",
        "analysis_artifact": root.name,
        "row_counts": observed_rows,
        "models": 4,
        "conditions": 2,
        "outer_fits": 40,
        "oof_sessions": 400,
        "maximum_probability_closure_error": maximum_closure_error,
        "viterbi_one_hot_closure": True,
        "ordering_invariants": True,
        "ordering_guaranteed_contrasts": sorted(expected_guaranteed),
        "non_tautological_contrasts": int(
            (~cross_model["ordering_guaranteed"]).sum()
        ),
        "viterbi_temporal_diagnostics": temporal_diagnostics,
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
