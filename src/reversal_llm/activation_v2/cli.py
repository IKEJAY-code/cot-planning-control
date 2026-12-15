"""Command-line runner for Issue #17 activation encoding."""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
import time
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import typer
import yaml
import pandas as pd
from tqdm.auto import tqdm

from reversal_llm.artifact_paths import BaselineArtifacts
from .config import ActivationRunConfig, file_sha256
from .choice_control import run_choice_control_outer_fold
from .data import (
    CONTROLLERS,
    align_activation_session,
    audit_activation_row_catalog,
    load_target_split,
)
from .probe import NEGATIVE_CONTROLS, NegativeControl, ProbeResult, run_outer_fold_probe
from .summary import (
    audit_complete_oof,
    audit_choice_control_oof,
    bootstrap_cell_means,
    bootstrap_choice_control_means,
    matched_checkpoint_contrasts,
    session_choice_control_metrics,
    session_partial_r2,
)


app = typer.Typer(no_args_is_help=True)


def _git_metadata(root: Path) -> dict[str, object]:
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True, stderr=subprocess.DEVNULL
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain", "--untracked-files=no"],
                cwd=root,
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
        )
        return {"commit": commit, "short_commit": commit[:7], "dirty": dirty}
    except (subprocess.CalledProcessError, FileNotFoundError):
        return {"commit": "unknown", "short_commit": "unknown", "dirty": False}


def _package_versions() -> dict[str, str]:
    output = {}
    for package in ("numpy", "pandas", "scikit-learn", "torch", "pyyaml"):
        try:
            output[package] = version(package)
        except PackageNotFoundError:
            output[package] = "unavailable"
    return output


def _resolved_run_id(config: ActivationRunConfig, git: dict[str, object]) -> str:
    environment_run_id = os.environ.get("ACTIVATION_RUN_ID")
    if environment_run_id:
        if config.run_id != "auto" and config.run_id != environment_run_id:
            raise RuntimeError("ACTIVATION_RUN_ID disagrees with the explicit run config")
        run_id = environment_run_id
    elif config.run_id != "auto":
        run_id = config.run_id
    else:
        run_id = f"{datetime.now(UTC):%Y%m%d}_17_activation_{git['short_commit']}"
    if Path(run_id).name != run_id or run_id in {"", ".", ".."}:
        raise RuntimeError("Resolved run ID must be one safe directory name")
    return run_id


def _selected(
    available: tuple[str, ...], requested: str | None, *, name: str
) -> tuple[str, ...]:
    if requested is None:
        return available
    if requested not in available:
        raise typer.BadParameter(f"{name} {requested!r} is not enabled by the run config")
    return (requested,)


def _validate_baseline_activation_catalog(
    baseline: BaselineArtifacts,
    repo_root: Path,
    models: tuple[str, ...],
    conditions: tuple[str, ...],
) -> dict[str, str]:
    with (repo_root / "artifacts/manifests/baseline-v1.yaml").open() as handle:
        manifest = yaml.safe_load(handle)
    expected = {
        item["relative_name"].removeprefix("activations/"): item[
            "checksum_manifest_sha256"
        ]
        for item in manifest["collections"]
        if item["role"] == "hidden_activations"
    }
    validated: dict[str, str] = {}
    for model_key in models:
        for condition in conditions:
            key = f"{model_key}_{condition}"
            checksum_path = baseline.root / "checksums" / f"activations__{key}.sha256"
            if key not in expected or not checksum_path.is_file():
                raise RuntimeError(f"Missing frozen activation checksum catalog for {key}")
            if file_sha256(checksum_path) != expected[key]:
                raise RuntimeError(f"Activation checksum catalog mismatch for {key}")
            validated[key] = expected[key]
    return validated


def _load_sessions(
    config: ActivationRunConfig,
    baseline: BaselineArtifacts,
    *,
    model_key: str,
    condition: str,
    checkpoint: str,
    outer_fold: int,
    split: str,
    show_progress: bool = True,
    progress_callback=None,
) -> list:
    targets = load_target_split(
        config.behavioral_run_root,
        model_key,
        condition,
        outer_fold,
        split,
    )
    session_ids = sorted(targets.frame["global_session_index"].unique())
    sessions = []
    iterator = tqdm(
        session_ids,
        desc=f"load {model_key} {condition} {checkpoint} O{outer_fold} {split}",
        unit="session",
        leave=False,
        disable=not show_progress,
    )
    for session_index, session_id in enumerate(iterator, start=1):
        sessions.append(
            align_activation_session(
                baseline,
                targets,
                int(session_id),
                checkpoint,
            )
        )
        if progress_callback is not None:
            progress_callback(
                {
                    "phase": f"load_{split}",
                    "session_index": session_index,
                    "session_total": len(session_ids),
                }
            )
    return sessions


def _atomic_copy(source: Path, destination: Path) -> None:
    temporary = destination.with_name(f".{destination.name}.{os.getpid()}.tmp")
    shutil.copyfile(source, temporary)
    temporary.replace(destination)


def _ensure_run_snapshots(run_root: Path, config: ActivationRunConfig) -> None:
    run_root.mkdir(parents=True, exist_ok=True)
    snapshot = run_root / "run_config.snapshot.yaml"
    analysis_snapshot = run_root / "analysis_config.snapshot.yaml"
    if not snapshot.exists():
        _atomic_copy(config.path, snapshot)
    if not analysis_snapshot.exists():
        _atomic_copy(config.analysis_config, analysis_snapshot)
    if file_sha256(snapshot) != file_sha256(config.path):
        raise RuntimeError("Existing run ID has a different run config snapshot")
    if file_sha256(analysis_snapshot) != config.analysis_sha256:
        raise RuntimeError("Existing run ID has a different analysis config snapshot")


def _progress_path(
    run_root: Path,
    *,
    analysis: str,
    model_key: str,
    condition: str,
    checkpoint: str,
    outer_fold: int,
) -> Path:
    name = f"{analysis}__{model_key}__{condition}__{checkpoint}__outer_{outer_fold}.json"
    return run_root / "_progress" / name


def _write_progress(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    complete = {
        **payload,
        "updated_at_utc": datetime.now(UTC).isoformat(),
        "pid": os.getpid(),
    }
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(complete, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def _quarantine_incomplete(destination: Path) -> None:
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    quarantine = destination.with_name(f"{destination.name}.incomplete-{stamp}")
    suffix = 1
    while quarantine.exists():
        quarantine = destination.with_name(
            f"{destination.name}.incomplete-{stamp}-{suffix}"
        )
        suffix += 1
    destination.rename(quarantine)


def _prepare_destination(destination: Path, *, resume: bool) -> bool:
    if (destination / "_SUCCESS").is_file():
        if resume:
            return False
        raise FileExistsError(f"Completed output will not be overwritten: {destination}")
    if destination.exists():
        if not resume:
            raise FileExistsError(
                f"Incomplete output requires a new versioned run ID: {destination}"
            )
        _quarantine_incomplete(destination)
    return True


def _write_job(
    destination: Path,
    result,
    metadata: dict[str, object],
) -> None:
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite incomplete output: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.{os.getpid()}.tmp")
    if temporary.exists():
        _quarantine_incomplete(temporary)
    temporary.mkdir()
    result.predictions.to_csv(temporary / "oof_trial_predictions.csv", index=False)
    result.selections.to_csv(temporary / "selection_and_outer_scores.csv", index=False)
    result.layer_curves.to_csv(temporary / "descriptive_layer_curves.csv", index=False)
    checksums = {
        path.name: file_sha256(path)
        for path in sorted(temporary.glob("*.csv"))
    }
    metadata = {**metadata, "output_sha256": checksums}
    (temporary / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")
    (temporary / "_SUCCESS").write_text("complete\n")
    temporary.replace(destination)


def _control_result(result: ProbeResult, control: str) -> ProbeResult:
    def selected(frame: pd.DataFrame) -> pd.DataFrame:
        return frame.loc[frame["negative_control"].eq(control)].reset_index(drop=True)

    return ProbeResult(
        predictions=selected(result.predictions),
        selections=selected(result.selections),
        layer_curves=selected(result.layer_curves),
    )


@app.command()
def preflight(config_path: Path) -> None:
    """Validate every enabled fold-local target payload without fitting probes."""

    config = ActivationRunConfig.load(config_path)
    baseline = BaselineArtifacts.from_environment()
    missing = baseline.validate()
    if missing:
        raise typer.BadParameter(f"baseline-v1 is incomplete: {missing[:3]}")
    repo_root = Path(__file__).resolve().parents[3]
    _validate_baseline_activation_catalog(
        baseline, repo_root, config.models, config.conditions
    )
    activation_cells = 0
    for model_key in config.models:
        for condition in config.conditions:
            audit_activation_row_catalog(baseline, model_key, condition)
            activation_cells += 1
    count = 0
    for model_key in config.models:
        for condition in config.conditions:
            for outer_fold in range(5):
                for split in ("train", "test"):
                    load_target_split(
                        config.behavioral_run_root,
                        model_key,
                        condition,
                        outer_fold,
                        split,
                    )
                    count += 1
    typer.echo(
        f"Validated {count} fold-local target payloads, "
        f"{activation_cells} activation cells, and baseline-v1 checksum catalogs"
    )


@app.command()
def launch(
    config_path: Path,
    gpus: str = typer.Option("4,5,6,7", help="Physical GPU IDs"),
    run_id: str | None = typer.Option(
        None,
        help="Stable versioned run ID; required by the production wrapper",
    ),
    poll_seconds: float = typer.Option(0.5, min=0.1),
) -> None:
    """Schedule all resumable probe and control jobs across physical GPUs."""

    from .launcher import run_launcher

    config = ActivationRunConfig.load(config_path)
    repo_root = Path(__file__).resolve().parents[3]
    git = _git_metadata(repo_root)
    if git["dirty"]:
        raise RuntimeError("Activation runs require a clean tracked Git worktree")
    try:
        gpu_ids = tuple(int(value.strip()) for value in gpus.split(",") if value.strip())
    except ValueError as error:
        raise typer.BadParameter("gpus must be a comma-separated list of integers") from error
    resolved_run_id = run_id or _resolved_run_id(config, git)
    if "/" in resolved_run_id or resolved_run_id in {"", ".", ".."}:
        raise typer.BadParameter("run-id must be one safe directory name")
    run_root = config.output_root / resolved_run_id
    run_launcher(
        config,
        repo_root=repo_root,
        run_root=run_root,
        run_id=resolved_run_id,
        gpu_ids=gpu_ids,
        poll_seconds=poll_seconds,
    )


@app.command()
def run(
    config_path: Path,
    model: str | None = typer.Option(None),
    condition: str | None = typer.Option(None),
    checkpoint: str | None = typer.Option(None),
    outer_fold: int | None = typer.Option(None, min=0, max=4),
    control: str = typer.Option(
        "configured",
        help="configured, none, row_permutation, or session_permutation",
    ),
) -> None:
    """Run selected nested OOF jobs; config selections are the default."""

    config = ActivationRunConfig.load(config_path)
    config.validate_device_environment()
    baseline = BaselineArtifacts.from_environment()
    repo_root = Path(__file__).resolve().parents[3]
    missing = baseline.validate()
    if missing:
        raise RuntimeError(f"baseline-v1 is incomplete: {missing[:3]}")
    activation_catalogs = _validate_baseline_activation_catalog(
        baseline, repo_root, config.models, config.conditions
    )
    git = _git_metadata(repo_root)
    if git["dirty"]:
        raise RuntimeError("Activation runs require a clean tracked Git worktree")
    run_id = _resolved_run_id(config, git)
    run_root = config.output_root / run_id
    _ensure_run_snapshots(run_root, config)
    if control == "configured":
        selected_controls = config.negative_controls
    elif control in NEGATIVE_CONTROLS:
        selected_controls = (control,)
    else:
        raise typer.BadParameter(f"Unknown control {control!r}")
    models = _selected(config.models, model, name="model")
    conditions = _selected(config.conditions, condition, name="condition")
    folds = tuple(range(5)) if outer_fold is None else (outer_fold,)
    jobs = [
        (model_key, selected_condition, selected_checkpoint, fold)
        for model_key in models
        for selected_condition in conditions
        for selected_checkpoint in _selected(
            config.checkpoints[selected_condition], checkpoint, name="checkpoint"
        )
        for fold in folds
    ]
    show_local_progress = os.environ.get("ACTIVATION_SNAPSHOT_PROGRESS") != "1"
    for model_key, selected_condition, selected_checkpoint, fold in tqdm(
        jobs,
        desc="activation OOF jobs",
        unit="job",
        disable=not show_local_progress,
    ):
        job_root = (
            run_root / model_key / selected_condition / selected_checkpoint / f"outer_{fold}"
        )
        pending_controls = tuple(
            selected_control
            for selected_control in selected_controls
            if _prepare_destination(
                job_root / selected_control,
                resume=config.resume,
            )
        )
        if not pending_controls:
            continue
        progress_path = _progress_path(
            run_root,
            analysis="probe",
            model_key=model_key,
            condition=selected_condition,
            checkpoint=selected_checkpoint,
            outer_fold=fold,
        )
        job_started_at = datetime.now(UTC)
        job_started_monotonic = time.monotonic()
        base_progress = {
            "analysis": "probe",
            "model_key": model_key,
            "condition": selected_condition,
            "checkpoint": selected_checkpoint,
            "outer_fold": fold,
            "controls": list(pending_controls),
            "targets": list(config.targets),
        }

        def report(event: dict[str, object]) -> None:
            _write_progress(progress_path, {**base_progress, **event, "status": "running"})

        report({"phase": "load_train", "session_index": 0, "session_total": 40})
        train_sessions = _load_sessions(
            config,
            baseline,
            model_key=model_key,
            condition=selected_condition,
            checkpoint=selected_checkpoint,
            outer_fold=fold,
            split="train",
            show_progress=show_local_progress,
            progress_callback=report,
        )
        report({"phase": "load_test", "session_index": 0, "session_total": 10})
        test_sessions = _load_sessions(
            config,
            baseline,
            model_key=model_key,
            condition=selected_condition,
            checkpoint=selected_checkpoint,
            outer_fold=fold,
            split="test",
            show_progress=show_local_progress,
            progress_callback=report,
        )
        result = run_outer_fold_probe(
            train_sessions,
            test_sessions,
            config.targets,
            outer_fold=fold,
            device=config.device,
            negative_controls=pending_controls,
            progress=show_local_progress,
            progress_callback=report,
        )
        report({"phase": "write", "layer_index": None, "layer_total": None})
        for selected_control in pending_controls:
            metadata = {
                "schema_version": 1,
                "issue": 17,
                "analysis_version": "model-v2-activation-v1",
                "run_id": run_id,
                "started_at_utc": job_started_at.isoformat(),
                "completed_at_utc": datetime.now(UTC).isoformat(),
                "runtime_seconds": time.monotonic() - job_started_monotonic,
                "command_argv": list(sys.argv),
                "git": git,
                "model_key": model_key,
                "condition": selected_condition,
                "checkpoint": selected_checkpoint,
                "outer_fold": fold,
                "targets": list(config.targets),
                "negative_control": selected_control,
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
                "activation_checksum_manifest_sha256": activation_catalogs[
                    f"{model_key}_{selected_condition}"
                ],
                "behavioral_run_manifest_sha256": (
                    config.behavioral_run_manifest_sha256
                ),
                "packages": _package_versions(),
                "python": platform.python_version(),
                "platform": platform.platform(),
                "n_train_sessions": len(train_sessions),
                "n_test_sessions": len(test_sessions),
                "invalid_count": 0,
                "retry_count": 0,
                "timeout_count": 0,
                "exclusion_count": 0,
            }
            _write_job(
                job_root / selected_control,
                _control_result(result, selected_control),
                metadata,
            )
        _write_progress(
            progress_path,
            {**base_progress, "phase": "complete", "status": "complete"},
        )
        del train_sessions, test_sessions, result


@app.command("run-choice-control")
def run_choice_control(
    config_path: Path,
    model: str | None = typer.Option(None),
    condition: str | None = typer.Option(None),
    outer_fold: int | None = typer.Option(None, min=0, max=4),
) -> None:
    """Run nested post-answer choice decoding as the positive control."""

    config = ActivationRunConfig.load(config_path)
    if not config.run_choice_control:
        raise typer.BadParameter("run_choice_control is disabled by the run config")
    config.validate_device_environment()
    baseline = BaselineArtifacts.from_environment()
    repo_root = Path(__file__).resolve().parents[3]
    missing = baseline.validate()
    if missing:
        raise RuntimeError(f"baseline-v1 is incomplete: {missing[:3]}")
    activation_catalogs = _validate_baseline_activation_catalog(
        baseline, repo_root, config.models, config.conditions
    )
    git = _git_metadata(repo_root)
    if git["dirty"]:
        raise RuntimeError("Activation runs require a clean tracked Git worktree")
    run_id = _resolved_run_id(config, git)
    run_root = config.output_root / run_id
    _ensure_run_snapshots(run_root, config)
    models = _selected(config.models, model, name="model")
    conditions = _selected(config.conditions, condition, name="condition")
    for selected_condition in conditions:
        if "im_end" not in config.checkpoints[selected_condition]:
            raise typer.BadParameter(
                f"im_end is not enabled for {selected_condition} in the run config"
            )
    folds = tuple(range(5)) if outer_fold is None else (outer_fold,)
    jobs = [
        (model_key, selected_condition, fold)
        for model_key in models
        for selected_condition in conditions
        for fold in folds
    ]
    show_local_progress = os.environ.get("ACTIVATION_SNAPSHOT_PROGRESS") != "1"
    for model_key, selected_condition, fold in tqdm(
        jobs,
        desc="choice-control OOF jobs",
        unit="job",
        disable=not show_local_progress,
    ):
        destination = (
            run_root
            / model_key
            / selected_condition
            / "im_end"
            / f"outer_{fold}"
            / "choice_positive_control"
        )
        if not _prepare_destination(destination, resume=config.resume):
            continue
        progress_path = _progress_path(
            run_root,
            analysis="choice_control",
            model_key=model_key,
            condition=selected_condition,
            checkpoint="im_end",
            outer_fold=fold,
        )
        job_started_at = datetime.now(UTC)
        job_started_monotonic = time.monotonic()
        base_progress = {
            "analysis": "choice_control",
            "model_key": model_key,
            "condition": selected_condition,
            "checkpoint": "im_end",
            "outer_fold": fold,
        }

        def report(event: dict[str, object]) -> None:
            _write_progress(progress_path, {**base_progress, **event, "status": "running"})

        report({"phase": "load_train", "session_index": 0, "session_total": 40})
        train_sessions = _load_sessions(
            config,
            baseline,
            model_key=model_key,
            condition=selected_condition,
            checkpoint="im_end",
            outer_fold=fold,
            split="train",
            show_progress=show_local_progress,
            progress_callback=report,
        )
        report({"phase": "load_test", "session_index": 0, "session_total": 10})
        test_sessions = _load_sessions(
            config,
            baseline,
            model_key=model_key,
            condition=selected_condition,
            checkpoint="im_end",
            outer_fold=fold,
            split="test",
            show_progress=show_local_progress,
            progress_callback=report,
        )
        result = run_choice_control_outer_fold(
            train_sessions,
            test_sessions,
            outer_fold=fold,
            device=config.device,
            progress=show_local_progress,
            progress_callback=report,
        )
        report({"phase": "write", "layer_index": None, "layer_total": None})
        metadata = {
            "schema_version": 1,
            "issue": 17,
            "analysis_version": "model-v2-activation-v1",
            "analysis_role": "post_answer_choice_positive_control",
            "run_id": run_id,
            "started_at_utc": job_started_at.isoformat(),
            "completed_at_utc": datetime.now(UTC).isoformat(),
            "runtime_seconds": time.monotonic() - job_started_monotonic,
            "command_argv": list(sys.argv),
            "git": git,
            "model_key": model_key,
            "condition": selected_condition,
            "checkpoint": "im_end",
            "outer_fold": fold,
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
            "activation_checksum_manifest_sha256": activation_catalogs[
                f"{model_key}_{selected_condition}"
            ],
            "behavioral_run_manifest_sha256": (
                config.behavioral_run_manifest_sha256
            ),
            "packages": _package_versions(),
            "python": platform.python_version(),
            "platform": platform.platform(),
            "n_train_sessions": len(train_sessions),
            "n_test_sessions": len(test_sessions),
            "invalid_count": 0,
            "retry_count": 0,
            "timeout_count": 0,
            "exclusion_count": 0,
        }
        _write_job(destination, result, metadata)
        _write_progress(
            progress_path,
            {**base_progress, "phase": "complete", "status": "complete"},
        )
        del train_sessions, test_sessions, result


@app.command()
def summarize(run_root: Path) -> None:
    """Audit a complete primary run and compute matched-cluster summaries."""

    run_root = run_root.resolve()
    run_snapshot = run_root / "run_config.snapshot.yaml"
    analysis_snapshot = run_root / "analysis_config.snapshot.yaml"
    if not run_snapshot.is_file() or not analysis_snapshot.is_file():
        raise typer.BadParameter("Run is missing immutable config snapshots")
    with run_snapshot.open() as handle:
        run_config = yaml.safe_load(handle)
    with analysis_snapshot.open() as handle:
        analysis_config = yaml.safe_load(handle)
    models = tuple(run_config["models"])
    conditions = tuple(run_config["conditions"])
    checkpoint_raw = run_config.get("checkpoints", "auto")
    if checkpoint_raw == "auto":
        condition_checkpoints = {
            condition: tuple(analysis_config["inputs"]["checkpoints"][condition])
            for condition in conditions
        }
    elif isinstance(checkpoint_raw, dict):
        condition_checkpoints = {
            condition: tuple(checkpoint_raw[condition]) for condition in conditions
        }
    else:
        condition_checkpoints = {
            condition: tuple(checkpoint_raw) for condition in conditions
        }
    targets = tuple(run_config.get("targets", analysis_config["targets"]["primary"]))
    negative_controls = tuple(run_config.get("negative_controls", ("none",)))
    prediction_paths = sorted(
        path
        for path in run_root.rglob("oof_trial_predictions.csv")
        if path.parent.name in negative_controls
    )
    if not prediction_paths:
        raise typer.BadParameter("Run contains no primary OOF prediction files")
    predictions = pd.concat(
        [pd.read_csv(path) for path in prediction_paths], ignore_index=True
    )
    sessions = session_partial_r2(predictions)
    audit = audit_complete_oof(
        sessions,
        models=models,
        condition_checkpoints=condition_checkpoints,
        targets=targets,
        negative_controls=negative_controls,
    )
    cells = bootstrap_cell_means(sessions)
    contrasts = []
    if "cot" in condition_checkpoints and "nocot" in condition_checkpoints:
        if (
            "assistant" in condition_checkpoints["cot"]
            and "assistant" in condition_checkpoints["nocot"]
        ):
            contrasts.append(
                matched_checkpoint_contrasts(
                    sessions,
                    left_condition="cot",
                    left_checkpoint="assistant",
                    right_condition="nocot",
                    right_checkpoint="assistant",
                    contrast_name="cot_minus_nocot_assistant",
                )
            )
    if "cot" in condition_checkpoints and {
        "assistant",
        "think_end",
    }.issubset(condition_checkpoints["cot"]):
        contrasts.append(
            matched_checkpoint_contrasts(
                sessions,
                left_condition="cot",
                left_checkpoint="think_end",
                right_condition="cot",
                right_checkpoint="assistant",
                contrast_name="cot_think_end_minus_assistant",
            )
        )
    contrast_frame = pd.concat(contrasts, ignore_index=True) if contrasts else pd.DataFrame()
    choice_paths = sorted(
        path
        for path in run_root.rglob("oof_trial_predictions.csv")
        if path.parent.name == "choice_positive_control"
    )
    choice_sessions = pd.DataFrame()
    choice_audit = pd.DataFrame()
    choice_bootstrap = pd.DataFrame()
    if bool(run_config.get("run_choice_control", True)):
        if not choice_paths:
            raise typer.BadParameter("Run contains no positive choice-control predictions")
        choice_predictions = pd.concat(
            [pd.read_csv(path) for path in choice_paths], ignore_index=True
        )
        choice_sessions = session_choice_control_metrics(choice_predictions)
        choice_audit = audit_choice_control_oof(
            choice_sessions,
            models=models,
            conditions=conditions,
        )
        choice_bootstrap = bootstrap_choice_control_means(choice_sessions)

    destination = run_root / "summary_v1"
    if not _prepare_destination(destination, resume=False):
        raise RuntimeError("Unreachable completed summary state")
    temporary = destination.with_name(f".{destination.name}.{os.getpid()}.tmp")
    if temporary.exists():
        _quarantine_incomplete(temporary)
    temporary.mkdir()
    sessions.to_csv(temporary / "session_partial_r2.csv", index=False)
    audit.to_csv(temporary / "coverage_audit.csv", index=False)
    cells.to_csv(temporary / "cell_bootstrap.csv", index=False)
    contrast_frame.to_csv(temporary / "matched_contrasts_bootstrap.csv", index=False)
    if not choice_sessions.empty:
        choice_sessions.to_csv(
            temporary / "choice_control_session_metrics.csv", index=False
        )
        choice_audit.to_csv(
            temporary / "choice_control_coverage_audit.csv", index=False
        )
        choice_bootstrap.to_csv(
            temporary / "choice_control_bootstrap.csv", index=False
        )
    checksums = {
        path.name: file_sha256(path) for path in sorted(temporary.glob("*.csv"))
    }
    validation = {
        "schema_version": 1,
        "issue": 17,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "valid": True,
        "n_prediction_files": len(prediction_paths),
        "n_choice_control_files": len(choice_paths),
        "n_trial_prediction_rows": len(predictions),
        "n_session_score_rows": len(sessions),
        "bootstrap_replicates": 10000,
        "bootstrap_seed": 20260901,
        "output_sha256": checksums,
    }
    (temporary / "validation.json").write_text(json.dumps(validation, indent=2) + "\n")
    (temporary / "_SUCCESS").write_text("complete\n")
    temporary.replace(destination)


if __name__ == "__main__":
    app()
