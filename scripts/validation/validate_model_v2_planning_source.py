#!/usr/bin/env python3
"""Independent closure audit and compact source-data freeze for Issue #33."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


HOSTS = ("MBr", "MFr", "MBc", "MFc")
MODELS = (
    "hosted_vllm/qwen3-14b",
    "hosted_vllm/gemma-4-12b-it",
    "hosted_vllm/glm-4.7-flash",
    "hosted_vllm/qwen3.5-35b-a3b",
)
CONDITIONS = ("nocot", "cot")
KEY = ["model", "condition", "global_session_index", "environment_seed", "outer_fold"]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_manifest(root: Path) -> None:
    for line in (root / "checksums.sha256").read_text().splitlines():
        expected, relative = line.split("  ", maxsplit=1)
        observed = sha256(root / relative)
        if observed != expected:
            raise RuntimeError(f"Checksum mismatch: {relative}")


def estimands() -> dict[str, tuple[str, str]]:
    output = {
        "mbr_magnitude_mean_abs_logit": ("mbr_magnitude_sum", "n_trials"),
        "delta_cvll_mbr_per_trial": ("delta_ll_sum", "n_trials"),
    }
    for host in HOSTS:
        output[f"mbr_host_{host}_mean_abs_logit"] = (
            f"mbr_host_{host}_magnitude_sum",
            "n_trials",
        )
        output[f"mbr_host_{host}_fraction_of_mbr"] = (
            f"mbr_host_{host}_magnitude_sum",
            "mbr_magnitude_sum",
        )
    for relation in ("agree", "conflict", "neutral"):
        output[f"relation_{relation}_trial_fraction"] = (
            f"relation_{relation}_trial_count",
            "n_trials",
        )
        output[f"relation_{relation}_delta_cvll_contribution_per_all_trial"] = (
            f"relation_{relation}_delta_ll_sum",
            "n_trials",
        )
        output[f"relation_{relation}_conditional_delta_ll"] = (
            f"relation_{relation}_delta_ll_sum",
            f"relation_{relation}_trial_count",
        )
    for rank in range(1, 5):
        output[f"mbr_rank_{rank}_trial_fraction"] = (
            f"rank_{rank}_trial_count",
            "n_trials",
        )
        output[f"mbr_rank_{rank}_delta_cvll_contribution_per_all_trial"] = (
            f"rank_{rank}_delta_ll_sum",
            "n_trials",
        )
    return output


def bootstrap_lookup(
    sessions: pd.DataFrame, *, replicates: int, seed: int, allowed: set[str]
) -> dict[tuple[str, str, str, str], tuple[float, float, float]]:
    clusters = (
        sessions[["global_session_index", "environment_seed"]]
        .drop_duplicates()
        .sort_values(["global_session_index", "environment_seed"])
        .to_records(index=False)
    )
    if len(clusters) != 50:
        raise RuntimeError("Independent bootstrap did not find 50 matched clusters")
    indexed = sessions.set_index(
        ["global_session_index", "environment_seed", "model", "condition"]
    )
    draws = np.random.default_rng(seed).integers(0, 50, size=(replicates, 50))
    output: dict[tuple[str, str, str, str], tuple[float, float, float]] = {}
    for name, (numerator_name, denominator_name) in estimands().items():
        if name not in allowed:
            continue
        numerator = np.empty((50, 4, 2), dtype=np.float64)
        denominator = np.empty_like(numerator)
        for cluster_index, (global_index, environment_seed) in enumerate(clusters):
            for model_index, model in enumerate(MODELS):
                for condition_index, condition in enumerate(CONDITIONS):
                    row = indexed.loc[(global_index, environment_seed, model, condition)]
                    numerator[cluster_index, model_index, condition_index] = row[numerator_name]
                    denominator[cluster_index, model_index, condition_index] = row[
                        denominator_name
                    ]
        point = numerator.sum(axis=0) / denominator.sum(axis=0)
        boot_num = numerator[draws].sum(axis=1)
        boot_den = denominator[draws].sum(axis=1)
        boot = np.divide(
            boot_num,
            boot_den,
            out=np.full_like(boot_num, np.nan),
            where=boot_den > 0,
        )
        for model_index, model in enumerate(MODELS):
            for condition_index, condition in enumerate(CONDITIONS):
                values = boot[:, model_index, condition_index]
                output[(name, "model", model, condition)] = (
                    float(point[model_index, condition_index]),
                    float(np.nanquantile(values, 0.025)),
                    float(np.nanquantile(values, 0.975)),
                )
            difference = boot[:, model_index, 1] - boot[:, model_index, 0]
            output[(name, "model", model, "cot_minus_nocot")] = (
                float(point[model_index, 1] - point[model_index, 0]),
                float(np.nanquantile(difference, 0.025)),
                float(np.nanquantile(difference, 0.975)),
            )
        equal_point = point.mean(axis=0)
        equal_boot = np.nanmean(boot, axis=1)
        for condition_index, condition in enumerate(CONDITIONS):
            values = equal_boot[:, condition_index]
            output[(name, "equal_model_mean", "equal_model_mean", condition)] = (
                float(equal_point[condition_index]),
                float(np.nanquantile(values, 0.025)),
                float(np.nanquantile(values, 0.975)),
            )
        difference = equal_boot[:, 1] - equal_boot[:, 0]
        output[(name, "equal_model_mean", "equal_model_mean", "cot_minus_nocot")] = (
            float(equal_point[1] - equal_point[0]),
            float(np.nanquantile(difference, 0.025)),
            float(np.nanquantile(difference, 0.975)),
        )
    return output


def validate(
    analysis: Path,
    primary: Path,
    fixed_analysis: Path,
) -> dict[str, object]:
    verify_manifest(analysis)
    trials = pd.read_csv(analysis / "trial_planning_source_attribution.csv.gz")
    sessions = pd.read_csv(analysis / "session_planning_source_attribution.csv")
    states = pd.read_csv(analysis / "local_state_host_profiles.csv")
    reported = pd.read_csv(analysis / "matched_cluster_bootstrap.csv")
    if (len(trials), len(sessions), len(states)) != (200_000, 800, 379):
        raise RuntimeError("Unexpected Issue-33 table coverage")

    maximum_host_error = 0.0
    for topology in ("selected_k", "fixed_k5"):
        selected = trials[trials["topology"] == topology]
        if len(selected) != 100_000 or selected.duplicated(
            ["model", "condition", "global_session_index", "round"]
        ).any():
            raise RuntimeError(f"Invalid {topology} trial coverage or duplicate keys")
        observed = selected[[f"mbr_host_{host}_abs_logit" for host in HOSTS]].sum(axis=1)
        error = float(np.max(np.abs(observed - selected["mbr_magnitude_abs_logit"])))
        maximum_host_error = max(maximum_host_error, error)

    profile_fields = [f"{controller}_training_functional_abs_logit" for controller in HOSTS]
    observed_host = np.asarray(HOSTS)[np.argmax(states[profile_fields].to_numpy(), axis=1)]
    if not np.array_equal(observed_host, states["host_archetype"].to_numpy()):
        raise RuntimeError("A local-state host does not equal its training-profile argmax")
    state_counts = states.groupby(["topology", "model", "condition", "outer_fold"]).size()
    expected_counts = states.groupby(
        ["topology", "model", "condition", "outer_fold"]
    )["selected_k"].first()
    if not state_counts.equals(expected_counts):
        raise RuntimeError("Local-state row count does not equal K for every outer fit")

    grouping = ["topology", *KEY]
    reduced = (
        trials.groupby(grouping, sort=False)
        .agg(
            mbr_recomputed=("mbr_magnitude_abs_logit", "sum"),
            delta_recomputed=("delta_ll_mbr", "sum"),
            trial_count_recomputed=("round", "size"),
        )
        .reset_index()
    )
    reduced = reduced.merge(sessions, on=grouping, validate="one_to_one")
    maximum_trial_session_mbr_error = float(
        np.max(np.abs(reduced["mbr_recomputed"] - reduced["mbr_magnitude_sum"]))
    )
    selected_reduced = reduced[reduced["topology"] == "selected_k"]
    maximum_trial_session_delta_error = float(
        np.max(
            np.abs(selected_reduced["delta_recomputed"] - selected_reduced["delta_ll_sum"])
        )
    )

    primary_magnitude = pd.read_csv(primary / "all_cells_session_controller_magnitude.csv")
    primary_delta = pd.read_csv(primary / "all_cells_session_delta_cvll_mbr.csv")
    selected_sessions = sessions[sessions["topology"] == "selected_k"]
    primary_join = selected_sessions.merge(
        primary_magnitude[KEY + ["effective_mbr_mean_abs_logit"]],
        on=KEY,
        validate="one_to_one",
    ).merge(
        primary_delta[KEY + ["delta_stage1_ll_mbr"]], on=KEY, validate="one_to_one"
    )
    maximum_figure2_magnitude_error = float(
        np.max(
            np.abs(
                primary_join["mbr_magnitude_mean_abs_logit"]
                - primary_join["effective_mbr_mean_abs_logit"]
            )
        )
    )
    maximum_figure2_delta_error = float(
        np.max(np.abs(primary_join["delta_ll_sum"] - primary_join["delta_stage1_ll_mbr"]))
    )

    fixed_reference = pd.read_csv(fixed_analysis / "session_oof_label_invariant_metrics.csv")
    fixed_sessions = sessions[sessions["topology"] == "fixed_k5"]
    fixed_join = fixed_sessions.merge(
        fixed_reference[KEY + ["MBr_abs_logit"]], on=KEY, validate="one_to_one"
    )
    maximum_figure4_magnitude_error = float(
        np.max(
            np.abs(
                fixed_join["mbr_magnitude_mean_abs_logit"] - fixed_join["MBr_abs_logit"]
            )
        )
    )

    for topology in ("selected_k", "fixed_k5"):
        subset = reported[
            (reported["topology"] == topology)
            & (reported["family"] == "mbr_host_fraction")
        ]
        sums = subset.groupby(["scope", "model", "contrast"])["estimate"].sum()
        for (*_, contrast), value in sums.items():
            expected = 0.0 if contrast == "cot_minus_nocot" else 1.0
            if not np.isclose(value, expected, atol=1e-12, rtol=0):
                raise RuntimeError("MBr host fractions fail exact composition closure")
    selected_reported = reported[reported["topology"] == "selected_k"]
    totals = selected_reported[
        selected_reported["estimand"] == "delta_cvll_mbr_per_trial"
    ].set_index(["scope", "model", "contrast"])["estimate"]
    for family in ("delta_cvll_by_controller_relation", "delta_cvll_by_mbr_rank"):
        parts = selected_reported[selected_reported["family"] == family].groupby(
            ["scope", "model", "contrast"]
        )["estimate"].sum()
        if not np.allclose(parts, totals.loc[parts.index], atol=1e-12, rtol=0):
            raise RuntimeError(f"{family} fails Delta-CVLL closure")

    maximum_bootstrap_error = 0.0
    for topology, topology_sessions in (
        ("selected_k", selected_sessions),
        ("fixed_k5", fixed_sessions),
    ):
        output_rows = reported[reported["topology"] == topology]
        allowed = set(output_rows["estimand"])
        independent = bootstrap_lookup(
            topology_sessions,
            replicates=10_000,
            seed=20260907,
            allowed=allowed,
        )
        for row in output_rows.itertuples(index=False):
            key = (row.estimand, row.scope, row.model, row.contrast)
            expected = independent[key]
            maximum_bootstrap_error = max(
                maximum_bootstrap_error,
                abs(row.estimate - expected[0]),
                abs(row.ci_low - expected[1]),
                abs(row.ci_high - expected[2]),
            )

    errors = {
        "maximum_trial_host_closure_error": maximum_host_error,
        "maximum_trial_to_session_mbr_error": maximum_trial_session_mbr_error,
        "maximum_trial_to_session_delta_error": maximum_trial_session_delta_error,
        "maximum_figure2_magnitude_error": maximum_figure2_magnitude_error,
        "maximum_figure2_delta_error": maximum_figure2_delta_error,
        "maximum_figure4_magnitude_error": maximum_figure4_magnitude_error,
        "maximum_bootstrap_reproduction_error": maximum_bootstrap_error,
    }
    if max(errors.values()) > 1e-10:
        raise RuntimeError(f"Independent validation exceeded tolerance: {errors}")
    selected_states = states[(states["topology"] == "selected_k") & (states["condition"] == "cot")]
    fixed_states = states[(states["topology"] == "fixed_k5") & (states["condition"] == "cot")]
    if (selected_states["host_archetype"] == "MBr").any() or (
        fixed_states["host_archetype"] == "MBr"
    ).any():
        raise RuntimeError("A CoT local state is unexpectedly MBr-led")
    return {
        "status": "validated",
        "validated_at_utc": datetime.now(timezone.utc).isoformat(),
        "analysis_root": str(analysis),
        "analysis_checksum_manifest_sha256": sha256(analysis / "checksums.sha256"),
        "coverage": {
            "trial_rows": len(trials),
            "session_rows": len(sessions),
            "local_state_rows": len(states),
            "selected_k_trials": int((trials["topology"] == "selected_k").sum()),
            "fixed_k5_trials": int((trials["topology"] == "fixed_k5").sum()),
            "excluded_sessions": 0,
            "invalid_trials": 0,
        },
        "errors": errors,
        "scientific_gates": {
            "selected_k_cot_mbr_led_state_count": 0,
            "fixed_k5_cot_mbr_led_state_count": 0,
            "state_labels_are_fit_local": True,
            "cross_model_state_identity_used": False,
            "model_refitting_performed": False,
        },
    }


def freeze_source_data(analysis: Path, destination: Path, report: dict[str, object]) -> None:
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite source-data package: {destination}")
    destination.mkdir(parents=True)
    names = (
        "analysis_summary.json",
        "closure_audit.csv",
        "local_state_host_profiles.csv",
        "matched_cluster_bootstrap.csv",
        "session_planning_source_attribution.csv",
    )
    for name in names:
        shutil.copy2(analysis / name, destination / name)
    (destination / "independent_validation.json").write_text(
        json.dumps(report, indent=2, sort_keys=True)
    )
    manifest = {
        "schema_version": 1,
        "status": "frozen",
        "issue": 33,
        "source_analysis": "external://llm-two-step-policy-dynamics/model-v2-planning-source-analyses/20260907_33_planning-source_b3c27bc",
        "analysis_checksum_manifest_sha256": report["analysis_checksum_manifest_sha256"],
        "files": {name: sha256(destination / name) for name in (*names, "independent_validation.json")},
        "excluded_session_count": 0,
        "invalid_trial_count": 0,
        "state_labels_are_fit_local": True,
        "cross_model_state_identity_used": False,
    }
    (destination / "source_data_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True)
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--analysis", type=Path, required=True)
    parser.add_argument("--primary", type=Path, required=True)
    parser.add_argument("--fixed-analysis", type=Path, required=True)
    parser.add_argument("--validation-output", type=Path, required=True)
    parser.add_argument("--source-data", type=Path, required=True)
    args = parser.parse_args()
    report = validate(args.analysis.resolve(), args.primary.resolve(), args.fixed_analysis.resolve())
    if args.validation_output.exists():
        raise FileExistsError(f"Refusing to overwrite validation output: {args.validation_output}")
    args.validation_output.mkdir(parents=True)
    repo_root = Path(__file__).resolve().parents[2]
    try:
        report["validator_git_commit"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        report["validator_git_commit"] = "unknown"
    (args.validation_output / "validation_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True)
    )
    (args.validation_output / "_SUCCESS").write_text("complete\n")
    checksum_lines = [
        f"{sha256(path)}  {path.name}"
        for path in sorted(args.validation_output.iterdir())
        if path.name != "checksums.sha256"
    ]
    (args.validation_output / "checksums.sha256").write_text("\n".join(checksum_lines) + "\n")
    freeze_source_data(args.analysis.resolve(), args.source_data.resolve(), report)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
