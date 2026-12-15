"""Resumable fixed-K outer-training refits for secondary HMM anatomy."""

from __future__ import annotations

import json
import multiprocessing
import os
import queue
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .config import (
    PRIMARY_INPUT_SHA256,
    PRIMARY_MODELS,
    CellConfig,
    FrozenConfig,
    file_sha256,
    load_yaml,
)
from .cv import _fit_or_resume, _seeds, outer_fold_ids
from .data import TrialDataset, load_trial_dataset
from .fit import FitResult, OptimizerSettings
from .progress import DirectProgressQueue, RunProgress
from .provenance import git_state, runtime_versions, verify_checksums, write_checksums


def _resolved_path(value: str, *, config_dir: Path, field: str) -> Path:
    expanded = os.path.expandvars(value)
    if "$" in expanded:
        raise ValueError(f"Unresolved environment variable in {field}: {value}")
    path = Path(expanded)
    return (config_dir / path).resolve() if not path.is_absolute() else path.resolve()


@dataclass(frozen=True)
class FixedKRefitConfig:
    path: Path
    issue: int
    artifact_id: str
    frozen: FrozenConfig
    semantic_contract_path: Path
    semantic_contract_sha256: str
    output_root: Path
    reuse_artifact_id: str
    reuse_root: Path
    resume: bool
    workers: int
    candidate: str
    k: int
    outer_folds: tuple[int, ...]
    starts: int
    seed_purpose: str
    cells: tuple[CellConfig, ...]

    @classmethod
    def load(cls, path: str | Path) -> "FixedKRefitConfig":
        config_path = Path(path).resolve()
        raw = load_yaml(config_path)
        config_dir = config_path.parent
        if raw.get("run_kind") != "model_v2_fixed_k_outer_refits":
            raise ValueError("Config is not a fixed-K outer-refit contract")
        issue = int(raw.get("issue", -1))
        if issue not in {24, 35}:
            raise ValueError("Fixed-K refits must use an explicitly registered issue contract")
        frozen = FrozenConfig.load(
            _resolved_path(raw["frozen_config"], config_dir=config_dir, field="frozen_config")
        )
        semantic_path = _resolved_path(
            raw["semantic_contract"], config_dir=config_dir, field="semantic_contract"
        )
        semantic = load_yaml(semantic_path)
        approved_contract = {
            24: ("model_v2_cross_model_semantic_alignment", 5),
            35: ("model_v2_fixed_k3_state_anatomy", 3),
        }
        expected_contract, expected_k = approved_contract[issue]
        if semantic.get("contract") != expected_contract or semantic.get("issue") != issue:
            raise ValueError(f"semantic_contract is not the frozen Issue #{issue} contract")

        execution = raw["execution"]
        fit = raw["fit"]
        reuse = raw["reuse"]
        cells = tuple(
            CellConfig(
                model=str(item["model"]),
                condition=str(item["condition"]),
                input_jsonl=_resolved_path(
                    item["input_jsonl"],
                    config_dir=config_dir,
                    field=f"cells[{index}].input_jsonl",
                ),
            )
            for index, item in enumerate(raw["cells"])
        )
        conditions_by_model: dict[str, set[str]] = {}
        for cell in cells:
            conditions_by_model.setdefault(cell.model, set()).add(cell.condition)
        if (
            len(cells) != 8
            or set(conditions_by_model) != PRIMARY_MODELS
            or any(value != {"cot", "nocot"} for value in conditions_by_model.values())
        ):
            raise ValueError("Fixed-K refits require the exact four-model x two-condition design")
        if len({(cell.model, cell.condition) for cell in cells}) != 8:
            raise ValueError("Fixed-K refit config contains duplicate cells")
        if (
            fit.get("candidate") != "full"
            or int(fit.get("k", -1)) != expected_k
            or tuple(fit.get("outer_folds", ())) != (0, 1, 2, 3, 4)
            or int(fit.get("starts", -1))
            != int(frozen.optimization["outer_selected_refit_starts"])
            or fit.get("seed_purpose") != "outer_refit_start"
            or fit.get("optimizer_settings") != "inherit_model_v2_frozen"
        ):
            label = f"K{expected_k}"
            raise ValueError(
                f"Fixed-K refit settings differ from the frozen {label} anatomy contract"
            )
        workers = int(execution["workers"])
        if workers < 1 or workers > 8:
            raise ValueError("Fixed-K refit workers must be in 1,...,8")
        return cls(
            path=config_path,
            issue=issue,
            artifact_id=str(raw["artifact_id"]),
            frozen=frozen,
            semantic_contract_path=semantic_path,
            semantic_contract_sha256=file_sha256(semantic_path),
            output_root=_resolved_path(
                raw["output_root"], config_dir=config_dir, field="output_root"
            ),
            reuse_artifact_id=str(reuse["artifact_id"]),
            reuse_root=_resolved_path(reuse["root"], config_dir=config_dir, field="reuse.root"),
            resume=bool(execution["resume"]),
            workers=workers,
            candidate="full",
            k=expected_k,
            outer_folds=(0, 1, 2, 3, 4),
            starts=int(fit["starts"]),
            seed_purpose="outer_refit_start",
            cells=cells,
        )


def _cell_slug(model: str, condition: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", f"{model}__{condition}")


def _optimizer(frozen: FrozenConfig) -> OptimizerSettings:
    settings = frozen.optimization
    return OptimizerSettings(
        method=str(settings["method"]),
        maxiter=int(settings["maxiter"]),
        ftol=float(settings["ftol"]),
        gtol=float(settings["gtol"]),
        maxls=int(settings["maxls"]),
        valid_gradient_infinity_norm_max=float(settings["valid_gradient_infinity_norm_max"]),
    )


def _load_dataset(config: FixedKRefitConfig, cell: CellConfig) -> TrialDataset:
    dataset = load_trial_dataset(
        cell.input_jsonl,
        expected_model=cell.model,
        expected_condition=cell.condition,
        expected_sessions=int(config.frozen.raw["data"]["sessions_per_cell"]),
        expected_trials=int(config.frozen.raw["data"]["trials_per_session"]),
    )
    if dataset.source_sha256 != PRIMARY_INPUT_SHA256[(cell.model, cell.condition)]:
        raise ValueError(f"Frozen input checksum mismatch for {cell.model} / {cell.condition}")
    return dataset


def _verify_reusable_fit(
    directory: Path,
    dataset: TrialDataset,
    *,
    config: FixedKRefitConfig,
    outer: int,
) -> FitResult:
    fit = FitResult.load(directory)
    expected_seeds = [None] + _seeds(
        config.frozen,
        purpose=config.seed_purpose,
        dataset=dataset,
        candidate=config.candidate,
        outer=outer,
        inner="NA",
        k=config.k,
        n_starts=config.starts,
    )
    observed_seeds = [record.seed for record in fit.restarts]
    expected_sessions = [int(value) for value in dataset.global_session_index]
    expected_environment_seeds = [int(value) for value in dataset.environment_seed]
    if (
        fit.k != config.k
        or fit.candidate != config.candidate
        or fit.model != dataset.model
        or fit.condition != dataset.condition
        or fit.input_sha256 != dataset.source_sha256
        or fit.global_session_indices != expected_sessions
        or fit.environment_seeds != expected_environment_seeds
        or observed_seeds != expected_seeds
    ):
        raise RuntimeError(f"Reusable fit does not match the frozen contract: {directory}")
    return fit


def _fit_one_cell(
    config_path: str,
    cell_index: int,
    output_path: str,
    progress_queue: Any | None,
) -> list[dict[str, Any]]:
    config = FixedKRefitConfig.load(config_path)
    cell = config.cells[cell_index]
    dataset = _load_dataset(config, cell)
    outer_ids = outer_fold_ids(dataset.global_session_index)
    slug = _cell_slug(cell.model, cell.condition)
    rows: list[dict[str, Any]] = []

    def report(event: dict[str, Any]) -> None:
        if progress_queue is not None:
            progress_queue.put({"cell_index": cell_index, **event})

    for outer in config.outer_folds:
        outer_train = dataset.subset(np.flatnonzero(outer_ids != outer))
        relative = (
            Path("cells")
            / slug
            / f"outer_{outer}"
            / "full"
            / f"K{config.k}"
            / "outer_refit"
        )
        reused = config.reuse_root / relative
        target = Path(output_path) / relative
        if (target / "_SUCCESS").exists():
            fit = _verify_reusable_fit(target, outer_train, config=config, outer=outer)
            report(
                {
                    "advance": config.starts,
                    "outer": outer,
                    "candidate": "full",
                    "k": config.k,
                    "phase": "outer_refit",
                    "inner": "NA",
                    "restart_index": None,
                    "n_starts": config.starts,
                    "status": "resumed",
                }
            )
            source_artifact = "this_run"
            fit_directory = target
        elif (reused / "_SUCCESS").exists():
            fit = _verify_reusable_fit(reused, outer_train, config=config, outer=outer)
            report(
                {
                    "advance": config.starts,
                    "outer": outer,
                    "candidate": "full",
                    "k": config.k,
                    "phase": "outer_refit",
                    "inner": "NA",
                    "restart_index": None,
                    "n_starts": config.starts,
                    "status": "reused verified",
                }
            )
            source_artifact = config.reuse_artifact_id
            fit_directory = reused
        else:
            fit = _fit_or_resume(
                target,
                outer_train,
                frozen=config.frozen,
                purpose=config.seed_purpose,
                candidate=config.candidate,
                outer=outer,
                inner="NA",
                k=config.k,
                n_starts=config.starts,
                optimizer=_optimizer(config.frozen),
                resume=config.resume,
                progress_callback=report,
            )
            source_artifact = "this_run"
            fit_directory = target
        rows.append(
            {
                "model": cell.model,
                "condition": cell.condition,
                "outer_fold": outer,
                "k": fit.k,
                "candidate": fit.candidate,
                "n_training_sessions": fit.n_sessions,
                "n_restarts": len(fit.restarts),
                "n_valid_restarts": sum(record.valid for record in fit.restarts),
                "objective": fit.objective,
                "source_artifact": source_artifact,
                "source_relative_path": str(relative),
                "fit_summary_sha256": file_sha256(fit_directory / "fit_summary.json"),
                "fit_parameters_sha256": file_sha256(fit_directory / "fit_parameters.npz"),
                "restarts_sha256": file_sha256(fit_directory / "restarts.jsonl"),
            }
        )
    return rows


def _write_json_atomic(path: Path, payload: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True))
    temporary.replace(path)


def _write_manifest(
    output: Path,
    config: FixedKRefitConfig,
    *,
    command: list[str],
    git: dict[str, Any],
) -> None:
    output.mkdir(parents=True, exist_ok=True)
    (output / "run_config.snapshot.yaml").write_bytes(config.path.read_bytes())
    (output / "frozen_config.snapshot.yaml").write_bytes(config.frozen.path.read_bytes())
    (output / "semantic_contract.snapshot.yaml").write_bytes(
        config.semantic_contract_path.read_bytes()
    )
    _write_json_atomic(
        output / "run_manifest.json",
        {
            "schema_version": 1,
            "run_kind": "model_v2_fixed_k_outer_refits",
            "status": "running",
            "issue": config.issue,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "command": command,
            "git": git,
            "python": sys.version,
            "packages": runtime_versions(),
            "run_config_sha256": file_sha256(config.path),
            "frozen_config_sha256": config.frozen.sha256,
            "semantic_contract_sha256": config.semantic_contract_sha256,
            "input_artifact_id": config.artifact_id,
            "reuse_artifact_id": config.reuse_artifact_id,
            "fit_contract": {
                "candidate": "full",
                "k": config.k,
                "outer_folds": len(config.outer_folds),
                "starts": config.starts,
            },
        },
    )


def _assert_resume(output: Path, config: FixedKRefitConfig, commit: str) -> None:
    manifest = json.loads((output / "run_manifest.json").read_text())
    observed = {
        "run_config_sha256": manifest.get("run_config_sha256"),
        "frozen_config_sha256": manifest.get("frozen_config_sha256"),
        "semantic_contract_sha256": manifest.get("semantic_contract_sha256"),
        "git_commit": manifest.get("git", {}).get("commit"),
    }
    expected = {
        "run_config_sha256": file_sha256(config.path),
        "frozen_config_sha256": config.frozen.sha256,
        "semantic_contract_sha256": config.semantic_contract_sha256,
        "git_commit": commit,
    }
    if observed != expected:
        raise RuntimeError(
            f"Refusing to resume fixed-K{config.k} refits from another contract or commit"
        )


def _seal_completed_output(output: Path, display: RunProgress) -> None:
    """Freeze the last progress snapshot before writing artifact checksums."""

    display.close()
    write_checksums(output)
    (output / "_SUCCESS").write_text("complete\n")


def preflight_fixed_k_refits(config_path: str | Path) -> dict[str, Any]:
    """Verify frozen inputs and count exact reusable fits without writing outputs."""

    config = FixedKRefitConfig.load(config_path)
    verify_checksums(config.reuse_root)
    reference_indices: np.ndarray | None = None
    reference_seeds: np.ndarray | None = None
    reused = 0
    missing = 0
    for cell in config.cells:
        dataset = _load_dataset(config, cell)
        if reference_indices is None:
            reference_indices = dataset.global_session_index
            reference_seeds = dataset.environment_seed
        elif not (
            np.array_equal(reference_indices, dataset.global_session_index)
            and np.array_equal(reference_seeds, dataset.environment_seed)
        ):
            raise ValueError("Cells do not share matched session/environment clusters")
        outer_ids = outer_fold_ids(dataset.global_session_index)
        slug = _cell_slug(cell.model, cell.condition)
        for outer in config.outer_folds:
            outer_train = dataset.subset(np.flatnonzero(outer_ids != outer))
            relative = (
                Path("cells")
                / slug
                / f"outer_{outer}"
                / "full"
                / f"K{config.k}"
                / "outer_refit"
            )
            source = config.reuse_root / relative
            if (source / "_SUCCESS").exists():
                _verify_reusable_fit(source, outer_train, config=config, outer=outer)
                reused += 1
            else:
                missing += 1
    return {
        "cells": len(config.cells),
        "outer_folds": len(config.outer_folds),
        "required_fits": len(config.cells) * len(config.outer_folds),
        "verified_reusable_fits": reused,
        "new_fits_required": missing,
        "new_optimizer_starts": missing * config.starts,
    }


def run_fixed_k_refits(config_path: str | Path, *, repo_root: str | Path) -> Path:
    config = FixedKRefitConfig.load(config_path)
    state = git_state(repo_root)
    if state["dirty"]:
        raise RuntimeError(
            f"Fixed-K{config.k} paper analysis requires a clean committed worktree"
        )
    run_id = (
        f"{date.today():%Y%m%d}_{config.issue}_fixed-k{config.k}_{state['short_commit']}"
    )
    output = config.output_root / run_id
    if (output / "_SUCCESS").exists():
        _assert_resume(output, config, str(state["commit"]))
        verify_checksums(output)
        return output
    if output.exists() and any(output.iterdir()):
        if not config.resume:
            raise FileExistsError(f"Partial run exists and resume is disabled: {output}")
        _assert_resume(output, config, str(state["commit"]))
    else:
        _write_manifest(output, config, command=sys.argv, git=state)

    preflight_fixed_k_refits(config.path)

    display = RunProgress(
        cells=[(cell.model, cell.condition) for cell in config.cells],
        total_per_cell=len(config.outer_folds) * config.starts,
        output_directory=output,
    )
    display_closed = False
    rows: list[dict[str, Any]] = []
    try:
        if config.workers == 1:
            queue_sink = DirectProgressQueue(display)
            for cell_index in range(len(config.cells)):
                rows.extend(_fit_one_cell(str(config.path), cell_index, str(output), queue_sink))
                display.complete_cell(cell_index)
        else:
            context = multiprocessing.get_context("spawn")
            with context.Manager() as manager:
                progress_queue = manager.Queue()
                with ProcessPoolExecutor(
                    max_workers=config.workers, mp_context=context
                ) as executor:
                    futures = {
                        executor.submit(
                            _fit_one_cell,
                            str(config.path),
                            cell_index,
                            str(output),
                            progress_queue,
                        ): cell_index
                        for cell_index in range(len(config.cells))
                    }
                    pending = set(futures)
                    while pending:
                        try:
                            display.update(progress_queue.get(timeout=0.2))
                        except queue.Empty:
                            pass
                        completed = {future for future in pending if future.done()}
                        for future in completed:
                            cell_index = futures[future]
                            try:
                                rows.extend(future.result())
                            except Exception as error:
                                display.fail_cell(cell_index, str(error))
                                raise
                            display.complete_cell(cell_index)
                            pending.remove(future)
        rows.sort(key=lambda row: (row["model"], row["condition"], row["outer_fold"]))
        _write_json_atomic(output / "fit_index.json", rows)
        manifest_path = output / "run_manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["status"] = "completed"
        manifest["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
        manifest["fit_count"] = len(rows)
        manifest["reused_fit_count"] = sum(
            row["source_artifact"] == config.reuse_artifact_id for row in rows
        )
        manifest["new_fit_count"] = sum(row["source_artifact"] == "this_run" for row in rows)
        _write_json_atomic(manifest_path, manifest)
        _seal_completed_output(output, display)
        display_closed = True
    finally:
        if not display_closed:
            display.close()
    return output
