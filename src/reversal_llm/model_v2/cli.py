"""YAML-driven command line interface for the frozen model-v2 pipeline."""

from __future__ import annotations

import json
import multiprocessing
import queue
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import typer
from tqdm.auto import tqdm

from .config import PRIMARY_INPUT_SHA256, RunConfig, file_sha256
from .cv import CVSettings, run_nested_cv_cell
from .data import load_trial_dataset
from .aggregate import aggregate_primary_outputs
from .fit import FitResult
from .fixed_k import preflight_fixed_k_refits, run_fixed_k_refits
from .k5_analysis import (
    export_fixed_k5_source_data,
    prepare_fig3_panel_tables,
    prepare_fig3_v2_source_data,
    run_fixed_k5_analysis,
)
from .ppc import closed_loop_check, teacher_forced_check
from .planning_source import run_planning_source_attribution
from .planning_conflict import run_planning_conflict
from .progress import DirectProgressQueue, RunProgress, cell_restart_total
from .provenance import (
    assert_resume_manifest,
    git_state,
    mark_manifest_complete,
    write_checksums,
    write_run_manifest,
    verify_checksums,
)
from .validation import SyntheticSignal, generate_frozen_synthetic, prior_predictive_audit


app = typer.Typer(no_args_is_help=True, help="Frozen two-stage DMC-HMM training and validation.")


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _cell_slug(model: str, condition: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", f"{model}__{condition}")


def _preflight_inputs(run: RunConfig) -> list[dict[str, object]]:
    summaries: list[dict[str, object]] = []
    reference_indices: np.ndarray | None = None
    reference_seeds: np.ndarray | None = None
    for cell in tqdm(
        run.cells,
        desc="Validating frozen inputs",
        unit="cell",
        dynamic_ncols=True,
        disable=not sys.stderr.isatty(),
    ):
        dataset = load_trial_dataset(
            cell.input_jsonl,
            expected_model=cell.model,
            expected_condition=cell.condition,
            expected_sessions=int(run.frozen.raw["data"]["sessions_per_cell"]),
            expected_trials=int(run.frozen.raw["data"]["trials_per_session"]),
        )
        if reference_indices is None:
            reference_indices = dataset.global_session_index
            reference_seeds = dataset.environment_seed
        elif not (
            np.array_equal(dataset.global_session_index, reference_indices)
            and np.array_equal(dataset.environment_seed, reference_seeds)
        ):
            raise ValueError(
                "Configured cells do not share the frozen global-session/environment-seed clusters"
            )
        if (
            run.profile == "primary"
            and dataset.source_sha256 != PRIMARY_INPUT_SHA256[(cell.model, cell.condition)]
        ):
            raise ValueError(
                f"Frozen baseline-v1 input checksum mismatch for {cell.model} / {cell.condition}"
            )
        summaries.append(
            {
                "model": cell.model,
                "condition": cell.condition,
                "sessions": dataset.n_sessions,
                "trials_per_session": dataset.n_trials,
                "sha256": dataset.source_sha256,
            }
        )
    return summaries


def _run_cell_worker(
    config_path: str,
    cell_index: int,
    output_path: str,
    settings_payload: dict[str, object],
    progress_queue: Any | None = None,
) -> dict[str, object]:
    run = RunConfig.load(config_path)
    cell = run.cells[cell_index]

    def report(event: dict[str, Any]) -> None:
        if progress_queue is not None:
            progress_queue.put({"cell_index": cell_index, **event})

    report({"advance": 0, "phase": "data", "status": "loading data"})
    dataset = load_trial_dataset(
        cell.input_jsonl,
        expected_model=cell.model,
        expected_condition=cell.condition,
        expected_sessions=int(run.frozen.raw["data"]["sessions_per_cell"]),
        expected_trials=int(run.frozen.raw["data"]["trials_per_session"]),
    )
    report({"advance": 0, "phase": "data", "status": "data loaded"})

    return run_nested_cv_cell(
        dataset,
        frozen=run.frozen,
        output_dir=Path(output_path) / "cells" / _cell_slug(cell.model, cell.condition),
        settings=CVSettings(
            k_candidates=tuple(settings_payload["k_candidates"]),
            inner_starts=int(settings_payload["inner_starts"]),
            outer_starts=int(settings_payload["outer_starts"]),
            maxiter=int(settings_payload["maxiter"]),
            paper_eligible=bool(settings_payload["paper_eligible"]),
        ),
        resume=run.resume,
        progress_callback=report,
    )


def _drain_progress(progress_queue: Any, display: RunProgress) -> None:
    while True:
        try:
            display.update(progress_queue.get_nowait())
        except queue.Empty:
            return


@app.command("validate-data")
def validate_data(config: Path = typer.Argument(..., exists=True, readable=True)) -> None:
    """Fail closed unless every configured cell obeys the frozen 50x250 join contract."""

    run = RunConfig.load(config)
    summaries = _preflight_inputs(run)
    typer.echo(json.dumps(summaries, indent=2, sort_keys=True))


@app.command("run")
def run_pipeline(config: Path = typer.Argument(..., exists=True, readable=True)) -> None:
    """Execute nested CV for all configured cells with deterministic seeds and resume."""

    run = RunConfig.load(config)
    state = git_state(_repo_root())
    effective = run.effective_settings()
    if bool(effective["paper_eligible"]) and state["dirty"]:
        raise RuntimeError("Paper-eligible primary runs require a clean committed worktree")
    typer.echo("Preflighting frozen inputs and matched session/environment clusters")
    _preflight_inputs(run)
    run_id = f"{date.today():%Y%m%d}_{run.issue}_model-v2_{state['short_commit']}"
    output = run.output_root / run_id
    config_sha256 = file_sha256(run.path)
    if (output / "_SUCCESS").exists():
        if run.resume:
            assert_resume_manifest(
                output / "run_manifest.json",
                run_config_sha256=config_sha256,
                frozen_config_sha256=run.frozen.sha256,
                artifact_id=run.artifact_id,
                profile=run.profile,
                paper_eligible=bool(effective["paper_eligible"]),
                git_commit=str(state["commit"]),
            )
            verify_checksums(output)
            typer.echo(f"Completed run already exists; not overwriting: {output}")
            return
        raise FileExistsError(f"Completed run exists and resume is disabled: {output}")
    if output.exists() and any(output.iterdir()) and not run.resume:
        raise FileExistsError(f"Partial run exists and resume is disabled: {output}")
    existing_partial = output.exists() and any(output.iterdir())
    if existing_partial:
        assert_resume_manifest(
            output / "run_manifest.json",
            run_config_sha256=config_sha256,
            frozen_config_sha256=run.frozen.sha256,
            artifact_id=run.artifact_id,
            profile=run.profile,
            paper_eligible=bool(effective["paper_eligible"]),
            git_commit=str(state["commit"]),
        )
    output.mkdir(parents=True, exist_ok=True)
    if not existing_partial:
        write_run_manifest(
            output / "run_manifest.json",
            issue=run.issue,
            command=sys.argv,
            run_config_path=run.path,
            run_config_sha256=config_sha256,
            frozen_config_path=run.frozen.path,
            frozen_config_sha256=run.frozen.sha256,
            artifact_id=run.artifact_id,
            profile=run.profile,
            paper_eligible=bool(effective["paper_eligible"]),
            git=state,
        )
    settings = CVSettings(
        k_candidates=tuple(effective["k_candidates"]),
        inner_starts=int(effective["inner_starts"]),
        outer_starts=int(effective["outer_starts"]),
        maxiter=int(effective["maxiter"]),
        paper_eligible=bool(effective["paper_eligible"]),
    )
    summaries = []
    settings_payload = {
        "k_candidates": settings.k_candidates,
        "inner_starts": settings.inner_starts,
        "outer_starts": settings.outer_starts,
        "maxiter": settings.maxiter,
        "paper_eligible": settings.paper_eligible,
    }
    total_per_cell = cell_restart_total(
        k_count=len(settings.k_candidates),
        inner_starts=settings.inner_starts,
        outer_starts=settings.outer_starts,
    )
    display = RunProgress(
        cells=[(cell.model, cell.condition) for cell in run.cells],
        total_per_cell=total_per_cell,
        output_directory=output,
    )
    try:
        if run.workers <= 1:
            direct_queue = DirectProgressQueue(display)
            for cell_index, _cell in enumerate(run.cells):
                try:
                    summaries.append(
                        _run_cell_worker(
                            str(run.path),
                            cell_index,
                            str(output),
                            settings_payload,
                            direct_queue,
                        )
                    )
                except Exception as exc:
                    display.fail_cell(cell_index, str(exc))
                    raise
                display.complete_cell(cell_index)
        else:
            context = multiprocessing.get_context("spawn")
            with context.Manager() as manager:
                progress_queue = manager.Queue()
                with ProcessPoolExecutor(
                    max_workers=min(run.workers, len(run.cells)), mp_context=context
                ) as executor:
                    futures = {
                        executor.submit(
                            _run_cell_worker,
                            str(run.path),
                            cell_index,
                            str(output),
                            settings_payload,
                            progress_queue,
                        ): cell_index
                        for cell_index, _cell in enumerate(run.cells)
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
                            _drain_progress(progress_queue, display)
                            try:
                                summaries.append(future.result())
                            except Exception as exc:
                                display.fail_cell(cell_index, str(exc))
                                raise
                            display.complete_cell(cell_index)
                            pending.remove(future)
                    _drain_progress(progress_queue, display)
            summaries.sort(key=lambda row: (str(row["model"]), str(row["condition"])))
    finally:
        display.close()
    (output / "run_summary.json").write_text(json.dumps(summaries, indent=2, sort_keys=True))
    if len(run.cells) == 8:
        bootstrap_bar = tqdm(
            total=13,
            desc="Matched bootstrap estimands",
            unit="estimand",
            dynamic_ncols=True,
            disable=not sys.stderr.isatty(),
        )
        try:

            def update_bootstrap(name: str) -> None:
                bootstrap_bar.set_postfix_str(name, refresh=False)
                bootstrap_bar.update(1)

            aggregate_primary_outputs(
                output,
                replicates=int(run.frozen.raw["inference"]["bootstrap_replicates"]),
                seed=int(run.frozen.raw["randomness"]["bootstrap_seed"]),
                progress_callback=update_bootstrap,
            )
        finally:
            bootstrap_bar.close()
    mark_manifest_complete(output / "run_manifest.json")
    write_checksums(output)
    (output / "_SUCCESS").write_text("complete\n")
    typer.echo(str(output))


@app.command("prior-audit")
def run_prior_audit(
    frozen_config: Path = typer.Argument(..., exists=True, readable=True),
    output: Path = typer.Argument(...),
    replicates: int = typer.Option(1000, min=1),
) -> None:
    """Audit K=1,...,6 sticky-prior occupancy, persistence, and dwell."""

    from .config import FrozenConfig

    frozen = FrozenConfig.load(frozen_config)
    rows = [
        prior_predictive_audit(
            k=k,
            replicates=replicates,
            seed=int(frozen.raw["randomness"]["synthetic_seed_base"]),
        )
        for k in frozen.cross_validation["k_candidates"]
    ]
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(rows, indent=2, sort_keys=True))


@app.command("fixed-k5-refits")
def fixed_k5_refits(config: Path = typer.Argument(..., exists=True, readable=True)) -> None:
    """Run or resume the frozen Issue-24 fixed-K5 outer-training refits."""

    typer.echo(str(run_fixed_k_refits(config, repo_root=_repo_root())))


@app.command("fixed-k5-preflight")
def fixed_k5_preflight(config: Path = typer.Argument(..., exists=True, readable=True)) -> None:
    """Verify Issue-24 inputs and exact reusable K5 outer refits without writing."""

    typer.echo(json.dumps(preflight_fixed_k_refits(config), indent=2, sort_keys=True))


@app.command("fixed-k5-analyze")
def fixed_k5_analyze(config: Path = typer.Argument(..., exists=True, readable=True)) -> None:
    """Run the frozen label-invariant Issue-24 fixed-K5 deep analysis."""

    typer.echo(
        str(
            run_fixed_k5_analysis(
                config,
                repo_root=_repo_root(),
                command=["model-v2", "fixed-k5-analyze", str(config)],
            )
        )
    )


@app.command("fixed-k5-export-source-data")
def fixed_k5_export_source_data(
    analysis_root: Path = typer.Argument(..., exists=True, file_okay=False),
    destination: Path = typer.Argument(...),
) -> None:
    """Export compact Figure-3 source tables from a verified Issue-24 analysis."""

    export_fixed_k5_source_data(analysis_root, destination)
    typer.echo(str(destination.resolve()))


@app.command("fixed-k5-prepare-fig3")
def fixed_k5_prepare_fig3(
    analysis_root: Path = typer.Argument(..., exists=True, file_okay=False),
    source_data_dir: Path = typer.Argument(..., exists=True, file_okay=False),
) -> None:
    """Prepare final panel-level Figure 3 tables from frozen Issue-24 outputs."""

    prepare_fig3_panel_tables(analysis_root, source_data_dir, repo_root=_repo_root())
    typer.echo(str(source_data_dir.resolve()))


@app.command("fixed-k5-prepare-fig3-v2")
def fixed_k5_prepare_fig3_v2(
    analysis_root: Path = typer.Argument(..., exists=True, file_okay=False),
    previous_source_data_dir: Path = typer.Argument(..., exists=True, file_okay=False),
    destination: Path = typer.Argument(...),
) -> None:
    """Prepare the final three-panel Figure 3 source package without overwrites."""

    prepare_fig3_v2_source_data(
        analysis_root,
        previous_source_data_dir,
        destination,
        repo_root=_repo_root(),
    )
    typer.echo(str(destination.resolve()))


@app.command("planning-source-attribution")
def planning_source_attribution(
    config: Path = typer.Argument(..., exists=True, readable=True),
) -> None:
    """Locate frozen OOF MBr magnitude and predictive gain without refitting."""

    typer.echo(
        str(
            run_planning_source_attribution(
                config,
                repo_root=_repo_root(),
                command=["model-v2", "planning-source-attribution", str(config)],
            )
        )
    )


@app.command("planning-conflict")
def planning_conflict(
    config: Path = typer.Argument(..., exists=True, readable=True),
) -> None:
    """Quantify OOF planning pull and decision takeover on controller-conflict trials."""

    typer.echo(
        str(
            run_planning_conflict(
                config,
                repo_root=_repo_root(),
                command=["model-v2", "planning-conflict", str(config)],
            )
        )
    )


@app.command("generate-synthetic")
def generate_synthetic(
    frozen_config: Path = typer.Argument(..., exists=True, readable=True),
    output: Path = typer.Argument(...),
    k: int = typer.Option(..., min=1, max=6),
    signal: SyntheticSignal = typer.Option(...),
    replicate: int = typer.Option(..., min=0),
) -> None:
    """Generate one immutable prespecified recovery dataset with separate RNG streams."""

    from .config import FrozenConfig

    frozen = FrozenConfig.load(frozen_config)
    simulated = generate_frozen_synthetic(frozen, k=k, signal=signal, replicate=replicate)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        a1=simulated.dataset.a1,
        s2=simulated.dataset.s2,
        a2=simulated.dataset.a2,
        reward=simulated.dataset.reward,
        d1=simulated.dataset.d1,
        d2=simulated.dataset.d2,
        transition_common=simulated.dataset.transition_common,
        global_session_index=simulated.dataset.global_session_index,
        environment_seeds=simulated.environment_seeds,
        latent_seeds=simulated.latent_seeds,
        option_order_seeds=simulated.option_order_seeds,
        choice_seeds=simulated.choice_seeds,
        latent_state=simulated.latent_state,
        reward_probability=simulated.reward_probability,
        model_version=np.asarray("model-v2"),
        signal=np.asarray(signal.value),
        k=np.asarray(k),
        replicate=np.asarray(replicate),
        frozen_config_sha256=np.asarray(frozen.sha256),
    )


@app.command("ppc")
def run_ppc(
    frozen_config: Path = typer.Argument(..., exists=True, readable=True),
    fit_directory: Path = typer.Argument(..., exists=True, file_okay=False),
    behavior_jsonl: Path = typer.Argument(..., exists=True, readable=True),
    output_directory: Path = typer.Argument(...),
    model: str = typer.Option(...),
    condition: str = typer.Option(...),
    closed_loop_replicates: int = typer.Option(100, min=1),
) -> None:
    """Report teacher-forced prediction separately from true closed-loop simulation."""

    from .config import FrozenConfig

    frozen = FrozenConfig.load(frozen_config)
    fit = FitResult.load(fit_directory)
    observed = load_trial_dataset(
        behavior_jsonl,
        expected_model=model,
        expected_condition=condition,
        expected_sessions=int(frozen.raw["data"]["sessions_per_cell"]),
        expected_trials=int(frozen.raw["data"]["trials_per_session"]),
    )
    output_directory.mkdir(parents=True, exist_ok=True)
    teacher = teacher_forced_check(fit, observed)
    (output_directory / "teacher_forced_summary.json").write_text(
        json.dumps(teacher, indent=2, sort_keys=True)
    )
    closed_loop_check(
        fit,
        observed,
        frozen=frozen,
        replicates=closed_loop_replicates,
        output_dir=output_directory,
        simulator_commit=str(git_state(_repo_root())["commit"]),
    )


if __name__ == "__main__":
    app()
