from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


MODEL_KEY = {
    "hosted_vllm/qwen3-14b": "qwen3_14b",
    "hosted_vllm/gemma-4-12b-it": "gemma4_12b",
    "hosted_vllm/glm-4.7-flash": "glm47_flash",
    "hosted_vllm/qwen3.5-35b-a3b": "qwen35_35b_a3b",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_csv(table: pd.DataFrame, path: Path) -> None:
    table.to_csv(path, index=False, float_format="%.12g", lineterminator="\n")


def equal_model_bootstrap(
    sessions: pd.DataFrame,
    value: str,
    *,
    topologies: list[str],
    models: list[str],
    replicates: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    key = ["global_session_index", "environment_seed"]
    cluster_sets = []
    arrays: dict[tuple[str, str], np.ndarray] = {}
    for model in models:
        for topology in topologies:
            block = (
                sessions.loc[
                    sessions["model"].eq(model) & sessions["topology"].eq(topology),
                    [*key, value],
                ]
                .sort_values(key)
                .reset_index(drop=True)
            )
            cluster_sets.append(block[key])
            arrays[(model, topology)] = block[value].to_numpy(float)
    first = cluster_sets[0]
    if len(first) != 50 or any(not block.equals(first) for block in cluster_sets[1:]):
        raise ValueError("Expected the same 50 matched session/environment clusters everywhere")

    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(first), size=(replicates, len(first)))
    replicate_values: dict[str, np.ndarray] = {}
    summary_rows: list[dict[str, object]] = []
    for topology in topologies:
        by_model = np.stack(
            [arrays[(model, topology)][draws].mean(axis=1) for model in models], axis=1
        )
        values = by_model.mean(axis=1)
        replicate_values[topology] = values
        observed = float(
            np.mean([arrays[(model, topology)].mean() for model in models])
        )
        low, high = np.quantile(values, [0.025, 0.975])
        summary_rows.append(
            {
                "topology": topology,
                "estimand": value,
                "estimate": observed,
                "ci_low": float(low),
                "ci_high": float(high),
                "contrast": topology,
            }
        )

    delta = replicate_values["fixed_k5"] - replicate_values["selected_k"]
    observed_delta = summary_rows[1]["estimate"] - summary_rows[0]["estimate"]
    low, high = np.quantile(delta, [0.025, 0.975])
    contrast = pd.DataFrame(
        [
            {
                "estimand": value,
                "contrast": "fixed_k5_minus_selected_k",
                "estimate": float(observed_delta),
                "ci_low": float(low),
                "ci_high": float(high),
                "bootstrap_replicates": replicates,
                "bootstrap_seed": seed,
                "bootstrap_unit": "matched_global_session_environment_seed_cluster",
                "interval_type": "percentile_95_conditional_on_fitted_oof_predictions",
            }
        ]
    )
    summary = pd.DataFrame(summary_rows)
    summary["bootstrap_replicates"] = replicates
    summary["bootstrap_seed"] = seed
    summary["bootstrap_unit"] = "matched_global_session_environment_seed_cluster"
    summary["interval_type"] = "percentile_95_conditional_on_fitted_oof_predictions"
    return summary, contrast


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build source data for NMI Extended Data Figure 2 K robustness"
    )
    parser.add_argument(
        "--config", default="configs/extended_data_figure2_k_robustness_v1.yaml"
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
        raise ValueError("Extended Data Figure 2 requires the Issue #46 v1 config")

    upstream = Path(args.artifact_root) / config["source"]["upstream_relative_dir"]
    output = Path(config["source"]["derived_dir"])
    if output.exists() and any(output.iterdir()) and not args.overwrite:
        raise FileExistsError(f"Refusing to overwrite populated source directory: {output}")
    output.mkdir(parents=True, exist_ok=True)

    session_path = upstream / "session_planning_source_attribution.csv"
    trial_path = upstream / "trial_planning_source_attribution.csv.gz"
    state_path = upstream / "local_state_host_profiles.csv"
    session = pd.read_csv(session_path)
    trial = pd.read_csv(trial_path)
    state = pd.read_csv(state_path)

    topologies = list(config["analysis"]["topologies"])
    models = [item["source"] for item in config["models"]]
    condition = config["analysis"]["condition"]
    replicates = int(config["analysis"]["bootstrap_replicates"])
    seed = int(config["analysis"]["bootstrap_seed"])

    session = session.loc[
        session["condition"].eq(condition) & session["topology"].isin(topologies)
    ].copy()
    trial = trial.loc[
        trial["condition"].eq(condition) & trial["topology"].isin(topologies)
    ].copy()
    state = state.loc[
        state["condition"].eq(condition) & state["topology"].isin(topologies)
    ].copy()

    if len(session) != 2 * 4 * 50 or len(trial) != 2 * 4 * 50 * 250:
        raise ValueError("Unexpected CoT session or trial coverage")
    if set(session["model"]) != set(models) or set(trial["model"]) != set(models):
        raise ValueError("Model coverage does not match the config")
    if session.duplicated(["topology", "model", "global_session_index"]).any():
        raise ValueError("Duplicate session rows")
    if trial.duplicated(["topology", "model", "global_session_index", "round"]).any():
        raise ValueError("Duplicate trial rows")

    trial["mbr_top_two"] = trial["mbr_rank"].le(2).astype(float)
    top_two_session = (
        trial.groupby(
            ["topology", "model", "global_session_index", "environment_seed"],
            as_index=False,
        )["mbr_top_two"]
        .mean()
        .rename(columns={"mbr_top_two": "mbr_top_two_trial_fraction"})
    )
    session = session.merge(
        top_two_session,
        on=["topology", "model", "global_session_index", "environment_seed"],
        how="left",
        validate="one_to_one",
    )

    def model_points(value: str) -> pd.DataFrame:
        result = (
            session.groupby(["topology", "model"], as_index=False)[value]
            .mean()
            .rename(columns={value: "estimate"})
        )
        result["model_key"] = result["model"].map(MODEL_KEY)
        result["estimand"] = value
        return result

    magnitude_summary, magnitude_delta = equal_model_bootstrap(
        session,
        "mbr_magnitude_mean_abs_logit",
        topologies=topologies,
        models=models,
        replicates=replicates,
        seed=seed,
    )
    top_two_summary, top_two_delta = equal_model_bootstrap(
        session,
        "mbr_top_two_trial_fraction",
        topologies=topologies,
        models=models,
        replicates=replicates,
        seed=seed + 1,
    )
    panel_a = pd.concat(
        [model_points("mbr_magnitude_mean_abs_logit"), magnitude_summary.assign(model="equal_model_mean", model_key="equal_model_mean")],
        ignore_index=True,
        sort=False,
    )
    panel_b = pd.concat(
        [model_points("mbr_top_two_trial_fraction"), top_two_summary.assign(model="equal_model_mean", model_key="equal_model_mean")],
        ignore_index=True,
        sort=False,
    )

    controller_rows = []
    controller_map = {
        "MBr": "mbr_host_MBr_fraction_of_mbr",
        "MFr": "mbr_host_MFr_fraction_of_mbr",
        "MBc": "mbr_host_MBc_fraction_of_mbr",
        "MFc": "mbr_host_MFc_fraction_of_mbr",
    }
    upstream_bootstrap = pd.read_csv(upstream / "matched_cluster_bootstrap.csv")
    for topology in topologies:
        for controller, estimand in controller_map.items():
            row = upstream_bootstrap.loc[
                upstream_bootstrap["topology"].eq(topology)
                & upstream_bootstrap["scope"].eq("equal_model_mean")
                & upstream_bootstrap["contrast"].eq(condition)
                & upstream_bootstrap["estimand"].eq(estimand)
            ]
            if len(row) != 1:
                raise ValueError(f"Expected one host-fraction row for {topology}/{controller}")
            controller_rows.append(
                {
                    "topology": topology,
                    "controller": controller,
                    "estimate": float(row["estimate"].iloc[0]),
                    "ci_low": float(row["ci_low"].iloc[0]),
                    "ci_high": float(row["ci_high"].iloc[0]),
                }
            )
    panel_c = pd.DataFrame(controller_rows)

    mode_counts = (
        state.groupby("topology")
        .agg(total_modes=("local_state", "size"), planning_led_modes=("host_archetype", lambda x: int((x == "MBr").sum())))
        .reset_index()
    )
    if not mode_counts["planning_led_modes"].eq(0).all():
        raise RuntimeError("The frozen no-planning-led-mode result was not reproduced")

    contrasts = pd.concat([magnitude_delta, top_two_delta], ignore_index=True)
    write_csv(panel_a, output / "panel_a_planning_influence.csv")
    write_csv(panel_b, output / "panel_b_top_two_frequency.csv")
    write_csv(panel_c, output / "panel_c_host_composition.csv")
    write_csv(mode_counts, output / "panel_c_mode_counts.csv")
    write_csv(contrasts, output / "paired_topology_contrasts.csv")

    dictionary = pd.DataFrame(
        [
            ("panel_a", "mbr_magnitude_mean_abs_logit", "Mean absolute Stage-1 logit contribution from transition-based planning across held-out CoT trials"),
            ("panel_b", "mbr_top_two_trial_fraction", "Fraction of held-out CoT trials on which planning ranked first or second among four absolute controller contributions"),
            ("panel_c", "host fraction", "Fraction of total absolute planning contribution occurring on trials assigned to a policy mode led by the named controller"),
            ("panel_c", "planning_led_modes", "Number of fit-local CoT policy modes in which planning had the largest training-set functional influence"),
        ],
        columns=["panel", "field", "definition"],
    )
    write_csv(dictionary, output / "data_dictionary.csv")

    validation = {
        "issue": 46,
        "figure": "ExtendedDataFigure2",
        "schema_version": 1,
        "status": "prototype_source_data",
        "upstream_artifact_id": config["source"]["upstream_artifact_id"],
        "upstream_files": {
            name: {"sha256": sha256(path), "rows": int(len(table))}
            for name, path, table in [
                (session_path.name, session_path, pd.read_csv(session_path)),
                (trial_path.name, trial_path, pd.read_csv(trial_path)),
                (state_path.name, state_path, pd.read_csv(state_path)),
            ]
        },
        "coverage": {
            "condition": condition,
            "topologies": topologies,
            "models": len(models),
            "matched_clusters_per_model_topology": 50,
            "trials_per_model_topology": 12500,
            "selected_k_cot_modes": int(mode_counts.loc[mode_counts["topology"].eq("selected_k"), "total_modes"].iloc[0]),
            "fixed_k5_cot_modes": int(mode_counts.loc[mode_counts["topology"].eq("fixed_k5"), "total_modes"].iloc[0]),
        },
        "analysis": {
            "bootstrap_replicates": replicates,
            "bootstrap_seed_panel_a": seed,
            "bootstrap_seed_panel_b": seed + 1,
            "bootstrap_unit": config["analysis"]["bootstrap_unit"],
            "aggregation": "mean within each model, followed by an equal-weight mean across the four model families",
            "model_refitting_performed": False,
        },
        "checks": {
            "complete_matched_coverage": "pass",
            "no_duplicate_trials_or_sessions": "pass",
            "host_fractions_sum_to_one": bool(
                np.allclose(panel_c.groupby("topology")["estimate"].sum().to_numpy(), 1.0)
            ),
            "no_planning_led_modes": bool(mode_counts["planning_led_modes"].eq(0).all()),
            "finite_values": bool(
                panel_a["estimate"].map(np.isfinite).all()
                and panel_b["estimate"].map(np.isfinite).all()
                and panel_c[["estimate", "ci_low", "ci_high"]].map(np.isfinite).all().all()
            ),
        },
    }
    if not all(value == "pass" or value is True for value in validation["checks"].values()):
        raise RuntimeError(f"Source-data validation failed: {validation['checks']}")
    (output / "validation.json").write_text(json.dumps(validation, indent=2) + "\n")
    (output / "README.md").write_text(
        "# Extended Data Figure 2 source data\n\n"
        "This package compares the frozen nested-CV selected-K CoT fits with the\n"
        "already validated fixed-K=5 CoT refits. It contains no new model fitting.\n"
        "Matched bootstrap resampling uses the 50 shared global-session/environment-\n"
        "seed clusters and preserves equal weight across the four model families.\n"
    )
    package_files = sorted(path for path in output.iterdir() if path.name != "checksums.sha256")
    (output / "checksums.sha256").write_text(
        "".join(f"{sha256(path)}  {path.name}\n" for path in package_files)
    )
    print(json.dumps(validation, indent=2))


if __name__ == "__main__":
    main()
