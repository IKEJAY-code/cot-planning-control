"""Resumable CLI for Issue #32 planning-representation analysis."""

from __future__ import annotations

import json
import os
import platform
import shutil
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import typer
import numpy as np
import pandas as pd
import yaml
from tqdm.auto import tqdm

from reversal_llm.activation_v2.cli import (
    _ensure_run_snapshots,
    _git_metadata,
    _load_sessions,
    _package_versions,
    _prepare_destination,
    _progress_path,
    _validate_baseline_activation_catalog,
    _write_job,
    _write_progress,
)
from reversal_llm.activation_v2.data import (
    audit_activation_row_catalog,
    load_target_split,
)
from reversal_llm.artifact_paths import BaselineArtifacts

from . import (
    ANALYSIS_VERSION,
    PROFILE_ANALYSIS_VERSIONS,
    SUPPORTED_ANALYSIS_VERSIONS,
    V3_ANALYSIS_VERSION,
    V4_ANALYSIS_VERSION,
)
from .config import PlanningRunConfig, file_sha256
from .probe import (
    ProbeResult,
    run_paired_reasoning_probe,
    run_paired_reasoning_probe_v3,
    run_single_checkpoint_probe,
)
from .summary import (
    bootstrap_paired_cells,
    bootstrap_single_cells,
    equal_model_paired_reasoning,
    matched_cot_nocot_contrasts,
    matched_paired_control_contrasts,
    matched_single_control_contrasts,
    read_prediction_files,
    session_paired_sufficient,
    session_single_sufficient,
)


app = typer.Typer(no_args_is_help=True)


def _resolved_run_id(config: PlanningRunConfig, git: dict[str, object]) -> str:
    environment = os.environ.get("PLANNING_REPRESENTATION_RUN_ID")
    if environment:
        if config.run_id != "auto" and config.run_id != environment:
            raise RuntimeError("Run ID environment variable disagrees with config")
        run_id = environment
    elif config.run_id != "auto":
        run_id = config.run_id
    else:
        version_slug = {
            ANALYSIS_VERSION: "planning-representation-v5",
            V4_ANALYSIS_VERSION: "planning-representation-v4",
            V3_ANALYSIS_VERSION: "planning-representation-v3",
        }.get(config.analysis_version, "planning-representation")
        run_id = f"{datetime.now(UTC):%Y%m%d}_32_{version_slug}_{git['short_commit']}"
    if Path(run_id).name != run_id or run_id in {"", ".", ".."}:
        raise RuntimeError("Resolved run ID must be one safe directory name")
    return run_id


def _selected(values: tuple, requested, *, name: str) -> tuple:
    if requested is None:
        return values
    if requested not in values:
        raise typer.BadParameter(f"{name} {requested!r} is not enabled")
    return (requested,)


def _control_result(result: ProbeResult, control: str) -> ProbeResult:
    def select(frame):
        return frame.loc[frame["negative_control"].eq(control)].reset_index(drop=True)

    return ProbeResult(
        predictions=select(result.predictions),
        selections=select(result.selections),
        layer_curves=select(result.layer_curves),
    )


def _metadata(
    *,
    config: PlanningRunConfig,
    git: dict[str, object],
    run_id: str,
    model_key: str,
    condition: str,
    checkpoint: str,
    target: str,
    baseline_profile: str,
    outer_fold: int,
    control: str,
    activation_catalog_sha256: str,
    started_at: datetime,
    runtime_seconds: float,
    role: str,
) -> dict[str, object]:
    return {
        "schema_version": 1,
        "issue": 32,
        "analysis_version": config.analysis_version,
        "analysis_role": role,
        "run_id": run_id,
        "started_at_utc": started_at.isoformat(),
        "completed_at_utc": datetime.now(UTC).isoformat(),
        "runtime_seconds": runtime_seconds,
        "command_argv": list(sys.argv),
        "git": git,
        "model_key": model_key,
        "condition": condition,
        "checkpoint": checkpoint,
        "outer_fold": outer_fold,
        "target": target,
        "baseline_profile": baseline_profile,
        "baseline_controller_covariates": (
            [
                value
                for value in (
                    "advice_mbr",
                    "advice_mfr",
                    "advice_mbc",
                    "advice_mfc",
                )
                if value != target
            ]
            if baseline_profile == "controller_conditioned"
            else []
        ),
        "negative_control": control,
        "device": config.device,
        "physical_gpu_id": config.active_physical_gpu_id(),
        "allocated_physical_gpu_ids": list(config.physical_gpu_ids),
        "cuda_device_order": os.environ.get("CUDA_DEVICE_ORDER"),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "process_visible_device": 0 if config.device.startswith("cuda") else None,
        "analysis_config_sha256": config.analysis_sha256,
        "run_config_sha256": file_sha256(config.path),
        "behavioral_run_root_identity": (
            "external://llm-two-step-policy-dynamics/model-v2-runs/"
            "20260831_6_model-v2_01e2c45"
        ),
        "activation_artifact_id": "baseline-v1",
        "activation_checksum_manifest_sha256": activation_catalog_sha256,
        "behavioral_run_manifest_sha256": config.behavioral_run_manifest_sha256,
        "packages": _package_versions(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "invalid_count": 0,
        "retry_count": 0,
        "timeout_count": 0,
        "exclusion_count": 0,
    }


@app.command()
def preflight(config_path: Path) -> None:
    """Validate frozen activations and fold-local target inputs."""

    config = PlanningRunConfig.load(config_path)
    baseline = BaselineArtifacts.from_environment()
    missing = baseline.validate()
    if missing:
        raise typer.BadParameter(f"baseline-v1 is incomplete: {missing[:3]}")
    repo_root = Path(__file__).resolve().parents[3]
    _validate_baseline_activation_catalog(baseline, repo_root, config.models, ("cot", "nocot"))
    for model_key in config.models:
        for condition in ("cot", "nocot"):
            audit_activation_row_catalog(baseline, model_key, condition)
        for condition, _ in config.single_checkpoint_cells:
            for outer_fold in range(5):
                for split in ("train", "test"):
                    load_target_split(
                        config.behavioral_run_root,
                        model_key,
                        condition,
                        outer_fold,
                        split,
                    )
    typer.echo("Validated activation catalogs and all frozen fold-local targets")


@app.command("run-single")
def run_single(
    config_path: Path,
    model: str | None = typer.Option(None),
    condition: str | None = typer.Option(None),
    checkpoint: str | None = typer.Option(None),
    target: str | None = typer.Option(None),
    baseline_profile: str | None = typer.Option(None),
    outer_fold: int | None = typer.Option(None, min=0, max=4),
) -> None:
    """Run selected single-checkpoint controller-conditioned probes."""

    config = PlanningRunConfig.load(config_path)
    config.validate_device_environment()
    baseline = BaselineArtifacts.from_environment()
    repo_root = Path(__file__).resolve().parents[3]
    missing = baseline.validate()
    if missing:
        raise RuntimeError(f"baseline-v1 is incomplete: {missing[:3]}")
    catalogs = _validate_baseline_activation_catalog(
        baseline, repo_root, config.models, ("cot", "nocot")
    )
    git = _git_metadata(repo_root)
    if git["dirty"]:
        raise RuntimeError("Production probes require a clean tracked worktree")
    run_id = _resolved_run_id(config, git)
    run_root = config.output_root / run_id
    _ensure_run_snapshots(run_root, config)
    models = _selected(config.models, model, name="model")
    cells = config.single_checkpoint_cells
    if condition is not None:
        cells = tuple(cell for cell in cells if cell[0] == condition)
    if checkpoint is not None:
        cells = tuple(cell for cell in cells if cell[1] == checkpoint)
    if not cells:
        raise typer.BadParameter("Requested condition/checkpoint cell is not enabled")
    folds = tuple(range(5)) if outer_fold is None else (outer_fold,)
    profile_targets = config.single_profile_targets
    if baseline_profile is not None:
        profile_targets = tuple(
            item for item in profile_targets if item[0] == baseline_profile
        )
        if not profile_targets:
            raise typer.BadParameter(
                f"baseline-profile {baseline_profile!r} is not enabled"
            )
    if target is not None:
        profile_targets = tuple(
            (profile, tuple(value for value in targets if value == target))
            for profile, targets in profile_targets
        )
        profile_targets = tuple(
            (profile, targets) for profile, targets in profile_targets if targets
        )
        if not profile_targets:
            raise typer.BadParameter(f"target {target!r} is not enabled")
    jobs = [
        (
            model_key,
            selected_condition,
            selected_checkpoint,
            selected_profile,
            selected_target,
            fold,
        )
        for selected_condition, selected_checkpoint in cells
        for selected_profile, selected_targets in profile_targets
        for selected_target in selected_targets
        for fold in folds
        for model_key in models
    ]
    local_progress = os.environ.get("ACTIVATION_SNAPSHOT_PROGRESS") != "1"
    for (
        model_key,
        selected_condition,
        selected_checkpoint,
        selected_profile,
        selected_target,
        fold,
    ) in tqdm(
        jobs,
        desc="planning single OOF jobs",
        unit="job",
        disable=not local_progress,
    ):
        checkpoint_root = (
            run_root
            / model_key
            / selected_condition
            / selected_checkpoint
        )
        if config.analysis_version in PROFILE_ANALYSIS_VERSIONS:
            checkpoint_root /= selected_profile
            checkpoint_root /= selected_target
        elif config.analysis_version == V3_ANALYSIS_VERSION:
            checkpoint_root /= selected_target
        job_root = checkpoint_root / f"outer_{fold}"
        pending = tuple(
            control
            for control in config.negative_controls
            if _prepare_destination(job_root / control, resume=config.resume)
        )
        if not pending:
            continue
        progress_path = _progress_path(
            run_root,
            analysis="planning_single",
            model_key=model_key,
            condition=selected_condition,
            checkpoint=(
                f"{selected_checkpoint}__{selected_profile}__{selected_target}"
                if config.analysis_version in PROFILE_ANALYSIS_VERSIONS
                else f"{selected_checkpoint}__{selected_target}"
            ),
            outer_fold=fold,
        )
        started_at = datetime.now(UTC)
        started = time.monotonic()
        base_progress = {
            "analysis": "planning_single",
            "model_key": model_key,
            "condition": selected_condition,
            "checkpoint": selected_checkpoint,
            "baseline_profile": selected_profile,
            "target": selected_target,
            "outer_fold": fold,
        }

        def report(event: dict[str, object]) -> None:
            _write_progress(progress_path, {**base_progress, **event, "status": "running"})

        report({"phase": "load_train", "session_index": 0, "session_total": 40})
        train = _load_sessions(
            config,
            baseline,
            model_key=model_key,
            condition=selected_condition,
            checkpoint=selected_checkpoint,
            outer_fold=fold,
            split="train",
            show_progress=local_progress,
            progress_callback=report,
        )
        report({"phase": "load_test", "session_index": 0, "session_total": 10})
        test = _load_sessions(
            config,
            baseline,
            model_key=model_key,
            condition=selected_condition,
            checkpoint=selected_checkpoint,
            outer_fold=fold,
            split="test",
            show_progress=local_progress,
            progress_callback=report,
        )
        result = run_single_checkpoint_probe(
            train,
            test,
            outer_fold=fold,
            target=selected_target,
            baseline_profile=selected_profile,
            alphas=config.ridge_alphas,
            pca_components=config.pca_components,
            pca_power_iterations=config.pca_power_iterations,
            seed=config.probe_seed,
            device=config.device,
            negative_controls=pending,
            minimum_shift=config.minimum_shift,
            maximum_shift=config.maximum_shift,
            allow_baseline_only=config.allow_baseline_only,
            progress_callback=report,
        )
        report({"phase": "write"})
        runtime = time.monotonic() - started
        for control in pending:
            _write_job(
                job_root / control,
                _control_result(result, control),
                _metadata(
                    config=config,
                    git=git,
                    run_id=run_id,
                    model_key=model_key,
                    condition=selected_condition,
                    checkpoint=selected_checkpoint,
                    target=selected_target,
                    baseline_profile=selected_profile,
                    outer_fold=fold,
                    control=control,
                    activation_catalog_sha256=catalogs[
                        f"{model_key}_{selected_condition}"
                    ],
                    started_at=started_at,
                    runtime_seconds=runtime,
                    role="single_checkpoint_absolute_variance_partition",
                ),
            )
        _write_progress(
            progress_path,
            {**base_progress, "phase": "complete", "status": "complete"},
        )


@app.command("run-paired")
def run_paired(
    config_path: Path,
    model: str | None = typer.Option(None),
    baseline_profile: str | None = typer.Option(None),
    outer_fold: int | None = typer.Option(None, min=0, max=4),
) -> None:
    """Run direct post-reasoning-over-pre-reasoning probes."""

    config = PlanningRunConfig.load(config_path)
    if not config.run_paired_reasoning:
        raise typer.BadParameter("Paired reasoning is disabled")
    config.validate_device_environment()
    baseline = BaselineArtifacts.from_environment()
    repo_root = Path(__file__).resolve().parents[3]
    if baseline.validate():
        raise RuntimeError("baseline-v1 is incomplete")
    catalogs = _validate_baseline_activation_catalog(
        baseline, repo_root, config.models, ("cot",)
    )
    git = _git_metadata(repo_root)
    if git["dirty"]:
        raise RuntimeError("Production probes require a clean tracked worktree")
    run_id = _resolved_run_id(config, git)
    run_root = config.output_root / run_id
    _ensure_run_snapshots(run_root, config)
    models = _selected(config.models, model, name="model")
    profiles = _selected(
        config.paired_baseline_profiles,
        baseline_profile,
        name="baseline-profile",
    )
    folds = tuple(range(5)) if outer_fold is None else (outer_fold,)
    jobs = [
        (model_key, selected_profile, fold)
        for selected_profile in profiles
        for fold in folds
        for model_key in models
    ]
    local_progress = os.environ.get("ACTIVATION_SNAPSHOT_PROGRESS") != "1"
    for model_key, selected_profile, fold in tqdm(
        jobs, desc="planning paired OOF jobs", unit="job", disable=not local_progress
    ):
        checkpoint_root = (
            run_root
            / model_key
            / "cot"
            / "assistant_plus_think_end"
        )
        if config.analysis_version in PROFILE_ANALYSIS_VERSIONS:
            checkpoint_root /= selected_profile
        job_root = checkpoint_root / f"outer_{fold}"
        pending = tuple(
            control
            for control in config.negative_controls
            if _prepare_destination(job_root / control, resume=config.resume)
        )
        if not pending:
            continue
        progress_path = _progress_path(
            run_root,
            analysis="planning_paired",
            model_key=model_key,
            condition="cot",
            checkpoint=(
                f"assistant_plus_think_end__{selected_profile}"
                if config.analysis_version in PROFILE_ANALYSIS_VERSIONS
                else "assistant_plus_think_end"
            ),
            outer_fold=fold,
        )
        started_at = datetime.now(UTC)
        started = time.monotonic()
        base_progress = {
            "analysis": "planning_paired",
            "model_key": model_key,
            "condition": "cot",
            "checkpoint": "assistant_plus_think_end",
            "baseline_profile": selected_profile,
            "target": config.primary_target,
            "outer_fold": fold,
        }

        def report(event: dict[str, object]) -> None:
            _write_progress(progress_path, {**base_progress, **event, "status": "running"})

        loaded: dict[tuple[str, str], list] = {}
        for split, count in (("train", 40), ("test", 10)):
            for checkpoint_name in ("assistant", "think_end"):
                report(
                    {
                        "phase": f"load_{split}",
                        "checkpoint_loading": checkpoint_name,
                        "session_index": 0,
                        "session_total": count,
                    }
                )
                loaded[(split, checkpoint_name)] = _load_sessions(
                    config,
                    baseline,
                    model_key=model_key,
                    condition="cot",
                    checkpoint=checkpoint_name,
                    outer_fold=fold,
                    split=split,
                    show_progress=local_progress,
                    progress_callback=report,
                )
        paired_runner = (
            run_paired_reasoning_probe_v3
            if config.paired_selection == "best_pre_then_post_residual"
            else run_paired_reasoning_probe
        )
        result = paired_runner(
            loaded[("train", "assistant")],
            loaded[("test", "assistant")],
            loaded[("train", "think_end")],
            loaded[("test", "think_end")],
            outer_fold=fold,
            target=config.primary_target,
            baseline_profile=selected_profile,
            alphas=config.ridge_alphas,
            pca_components_per_checkpoint=config.paired_components_per_checkpoint,
            pca_power_iterations=config.pca_power_iterations,
            seed=config.probe_seed,
            device=config.device,
            negative_controls=pending,
            minimum_shift=config.minimum_shift,
            maximum_shift=config.maximum_shift,
            progress_callback=report,
        )
        report({"phase": "write"})
        runtime = time.monotonic() - started
        for control in pending:
            _write_job(
                job_root / control,
                _control_result(result, control),
                _metadata(
                    config=config,
                    git=git,
                    run_id=run_id,
                    model_key=model_key,
                    condition="cot",
                    checkpoint="assistant_plus_think_end",
                    target=config.primary_target,
                    baseline_profile=selected_profile,
                    outer_fold=fold,
                    control=control,
                    activation_catalog_sha256=catalogs[f"{model_key}_cot"],
                    started_at=started_at,
                    runtime_seconds=runtime,
                    role="direct_post_over_pre_reasoning_variance_partition",
                ),
            )
        _write_progress(
            progress_path,
            {**base_progress, "phase": "complete", "status": "complete"},
        )


@app.command()
def launch(
    config_path: Path,
    gpus: str = typer.Option("4,5,6,7", help="Physical GPU IDs"),
    run_id: str | None = typer.Option(None),
    poll_seconds: float = typer.Option(0.5, min=0.1),
) -> None:
    """Schedule resumable Issue #32 jobs across physical GPUs."""

    from .launcher import run_launcher

    config = PlanningRunConfig.load(config_path)
    repo_root = Path(__file__).resolve().parents[3]
    git = _git_metadata(repo_root)
    if git["dirty"]:
        raise RuntimeError("Production probes require a clean tracked worktree")
    gpu_ids = tuple(int(value.strip()) for value in gpus.split(",") if value.strip())
    resolved = run_id or _resolved_run_id(config, git)
    run_launcher(
        config,
        repo_root=repo_root,
        run_root=config.output_root / resolved,
        run_id=resolved,
        gpu_ids=gpu_ids,
        poll_seconds=poll_seconds,
    )


def _upper_alpha_boundary_policy(analysis_version: str) -> str:
    """Return the validation role of a selected largest finite ridge penalty."""

    return (
        "diagnostic_only"
        if analysis_version == ANALYSIS_VERSION
        else "fail_validation"
    )


@app.command()
def summarize(run_root: Path) -> None:
    """Validate complete OOF coverage and build matched-cluster summaries."""

    run_root = run_root.resolve()
    run_snapshot = run_root / "run_config.snapshot.yaml"
    if not run_snapshot.is_file():
        raise typer.BadParameter("Run lacks its immutable config snapshot")
    with run_snapshot.open() as handle:
        run_config = yaml.safe_load(handle)
    with (run_root / "analysis_config.snapshot.yaml").open() as handle:
        analysis_config = yaml.safe_load(handle)
    if (
        analysis_config.get("analysis_version") not in SUPPORTED_ANALYSIS_VERSIONS
        or analysis_config.get("issue") != 32
    ):
        raise typer.BadParameter("Run snapshot is not an Issue #32 analysis")
    models = tuple(run_config["models"])
    analysis_version = str(analysis_config["analysis_version"])
    target_config = (
        analysis_config.get("targets", {})
        if analysis_version in PROFILE_ANALYSIS_VERSIONS
        else analysis_config.get("target", {})
    )
    primary_target = str(target_config.get("primary", "advice_mbr"))
    if analysis_version in PROFILE_ANALYSIS_VERSIONS:
        single_profile_targets = (
            (
                "technical_temporal",
                tuple(
                    str(value)
                    for value in target_config.get("primary_profile_targets", ())
                ),
            ),
            (
                "history_rich",
                tuple(
                    str(value)
                    for value in target_config.get("secondary_profile_targets", ())
                ),
            ),
        )
        paired_profiles = ("technical_temporal", "history_rich")
    elif analysis_version == V3_ANALYSIS_VERSION:
        single_profile_targets = (
            (
                "controller_conditioned",
                (
                    primary_target,
                    *(
                        str(value)
                        for value in target_config.get("control_targets", ())
                    ),
                ),
            ),
        )
        paired_profiles = ("controller_conditioned",)
    else:
        single_profile_targets = (("controller_conditioned", (primary_target,)),)
        paired_profiles = ("controller_conditioned",)
    expected_single_pairs = {
        (profile, target)
        for profile, targets in single_profile_targets
        for target in targets
    }
    single_checkpoint_cells = tuple(
        tuple(cell) for cell in run_config["single_checkpoint_cells"]
    )
    negative_controls = tuple(run_config["negative_controls"])
    run_paired_reasoning = bool(run_config.get("run_paired_reasoning", True))
    prediction_paths = sorted(run_root.rglob("oof_trial_predictions.csv"))
    expected_single = (
        len(models)
        * len(single_checkpoint_cells)
        * len(expected_single_pairs)
        * 5
        * len(negative_controls)
    )
    expected_paired = (
        len(models) * len(paired_profiles) * 5 * len(negative_controls)
        if run_paired_reasoning
        else 0
    )
    if len(prediction_paths) != expected_single + expected_paired:
        raise typer.BadParameter(
            f"Expected {expected_single + expected_paired} prediction files; "
            f"found {len(prediction_paths)}"
        )
    single_predictions, paired_predictions = read_prediction_files(prediction_paths)
    observed_single_pairs = set(
        single_predictions[["baseline_profile", "target"]].itertuples(
            index=False, name=None
        )
    )
    if observed_single_pairs != expected_single_pairs:
        raise RuntimeError("Single-checkpoint profile-target coverage is incomplete")
    if set(paired_predictions["target"].unique()) != {primary_target}:
        raise RuntimeError("Paired probe must contain only the primary target")
    if set(paired_predictions["baseline_profile"].unique()) != set(paired_profiles):
        raise RuntimeError("Paired baseline-profile coverage is incomplete")
    single_sessions = session_single_sufficient(single_predictions)
    paired_sessions = session_paired_sufficient(paired_predictions)
    expected_single_sessions = expected_single * 10
    expected_paired_sessions = expected_paired * 10
    if len(single_sessions) != expected_single_sessions:
        raise RuntimeError("Single-checkpoint OOF session coverage is incomplete")
    if len(paired_sessions) != expected_paired_sessions:
        raise RuntimeError("Paired OOF session coverage is incomplete")
    for sessions in (single_sessions, paired_sessions):
        if not sessions["n_trials"].eq(250).all():
            raise RuntimeError("An OOF session does not contain 250 trials")
        if not (
            sessions["outer_fold"].to_numpy(int)
            == sessions["global_session_index"].to_numpy(int) % 5
        ).all():
            raise RuntimeError("OOF session violates the frozen fold assignment")
    single_cells = bootstrap_single_cells(single_sessions)
    paired_cells = bootstrap_paired_cells(paired_sessions)
    single_control_contrasts = matched_single_control_contrasts(single_sessions)
    paired_control_contrasts = matched_paired_control_contrasts(paired_sessions)
    contrasts = []
    paired_equal = []
    for control in negative_controls:
        for profile in paired_profiles:
            contrasts.append(
                matched_cot_nocot_contrasts(
                    single_sessions,
                    target=primary_target,
                    baseline_profile=profile,
                    control=control,
                )
            )
        paired_equal.append(equal_model_paired_reasoning(paired_sessions, control=control))
    selections = []
    curves = []
    for path in prediction_paths:
        selections.append(pd.read_csv(path.parent / "selection_and_outer_scores.csv"))
        curves.append(pd.read_csv(path.parent / "descriptive_layer_curves.csv"))
    summary_version = {
        ANALYSIS_VERSION: "v5_r1",
        V4_ANALYSIS_VERSION: "v4",
        V3_ANALYSIS_VERSION: "v3",
    }.get(analysis_version, "v2")
    destination = run_root / f"summary_{summary_version}"
    if destination.exists():
        raise FileExistsError(f"Summary output already exists: {destination}")
    temporary = destination.with_name(f".{destination.name}.{os.getpid()}.tmp")
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir()
    tables = {
        "session_single_sufficient.csv": single_sessions,
        "session_paired_sufficient.csv": paired_sessions,
        "single_cell_bootstrap.csv": single_cells,
        "paired_cell_bootstrap.csv": paired_cells,
        "cot_nocot_matched_contrasts.csv": pd.concat(contrasts, ignore_index=True),
        "equal_model_paired_reasoning.csv": pd.concat(paired_equal, ignore_index=True),
        "single_real_minus_circular_shift.csv": single_control_contrasts,
        "paired_real_minus_circular_shift.csv": paired_control_contrasts,
        "selection_and_outer_scores.csv": pd.concat(selections, ignore_index=True),
        "descriptive_layer_curves.csv": pd.concat(curves, ignore_index=True),
    }
    for name, table in tables.items():
        table.to_csv(temporary / name, index=False)
    output_sha256 = {
        name: file_sha256(temporary / name) for name in sorted(tables)
    }
    all_selections = tables["selection_and_outer_scores.csv"]
    largest_alpha = float(analysis_config["cross_validation"]["ridge_alphas"][-1])
    selected_at_upper_boundary = []
    for alpha_column in (
        "selected_alpha",
        "selected_pre_alpha",
        "selected_post_alpha",
    ):
        if alpha_column not in all_selections:
            continue
        values = pd.to_numeric(all_selections[alpha_column], errors="coerce")
        hits = all_selections.loc[np.isclose(values, largest_alpha, equal_nan=False)]
        for row in hits.itertuples(index=False):
            selected_at_upper_boundary.append(
                {
                    "model_key": getattr(row, "model_key"),
                    "condition": getattr(row, "condition"),
                    "checkpoint": getattr(row, "checkpoint"),
                    "outer_fold": int(getattr(row, "outer_fold")),
                    "negative_control": getattr(row, "negative_control"),
                    "alpha_column": alpha_column,
                }
            )
    control_rows = pd.concat(
        [single_control_contrasts, paired_control_contrasts], ignore_index=True
    )
    control_rows = control_rows.loc[control_rows["model_key"].eq("equal_model_mean")]
    control_rows = control_rows.assign(
        control_interval_contains_zero=(
            control_rows["circular_control_ci_low"].le(0)
            & control_rows["circular_control_ci_high"].ge(0)
        )
    )
    control_calibration = control_rows[
        [
            "condition",
            "checkpoint",
            "target",
            "baseline_profile",
            "metric",
            "circular_control_estimate",
            "circular_control_ci_low",
            "circular_control_ci_high",
            "control_interval_contains_zero",
        ]
    ].to_dict(orient="records")
    enforce_v3 = analysis_version == V3_ANALYSIS_VERSION
    upper_boundary_policy = _upper_alpha_boundary_policy(analysis_version)
    valid = (
        upper_boundary_policy != "fail_validation"
        or not selected_at_upper_boundary
    ) and (
        not enforce_v3
        or all(row["control_interval_contains_zero"] for row in control_calibration)
    )
    validation = {
        "schema_version": 3,
        "issue": 32,
        "analysis_version": analysis_version,
        "run_id": run_root.name,
        "n_prediction_files": len(prediction_paths),
        "n_single_sessions": len(single_sessions),
        "n_paired_sessions": len(paired_sessions),
        "expected_trials_per_session": 250,
        "bootstrap_replicates": 10000,
        "bootstrap_seed": 20260901,
        "largest_finite_ridge_alpha": largest_alpha,
        "selected_at_upper_alpha_boundary": selected_at_upper_boundary,
        "upper_alpha_boundary_policy": upper_boundary_policy,
        "upper_alpha_boundary_interpretation": (
            "reported hyperparameter-selection diagnostic; a large finite ridge "
            "penalty approaches the explicit baseline-only candidate and does not "
            "invalidate otherwise complete OOF results"
        ),
        "equal_model_circular_control_calibration": control_calibration,
        "control_acceptance_rule": (
            "report matched real-minus-circular; no centered-zero validity gate"
            if analysis_version in PROFILE_ANALYSIS_VERSIONS
            else "each equal-model 95% circular-control interval contains zero"
        ),
        "output_sha256": output_sha256,
        "valid": valid,
    }
    (temporary / "validation.json").write_text(
        json.dumps(validation, indent=2, sort_keys=True) + "\n"
    )
    temporary.replace(destination)
    status = "validated" if valid else "INVALID"
    typer.echo(f"Wrote {status} Issue #32 summary to {destination}")
    if not valid:
        raise typer.Exit(code=2)


if __name__ == "__main__":
    app()
