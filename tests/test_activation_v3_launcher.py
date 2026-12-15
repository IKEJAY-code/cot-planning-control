from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from reversal_llm.activation_v2.config import file_sha256
from reversal_llm.activation_v3.config import PlanningRunConfig
from reversal_llm.activation_v3.launcher import (
    _gpu_has_compute_process,
    _shell_command,
    build_launch_tasks,
)


def _config(tmp_path: Path) -> PlanningRunConfig:
    behavior = tmp_path / "behavior"
    behavior.mkdir()
    (behavior / "run_manifest.json").write_text("{}\n")
    analysis = tmp_path / "analysis.yaml"
    analysis.write_text(
        f"""\
analysis_version: model-v2-planning-representation-v2
issue: 32
status: frozen_for_implementation
inputs:
  behavioral_run_manifest_sha256: {file_sha256(behavior / 'run_manifest.json')}
  single_checkpoint_cells:
    - [nocot, assistant]
    - [cot, assistant]
    - [cot, think_end]
"""
    )
    run = tmp_path / "run.yaml"
    run.write_text(
        f"""\
analysis_config: {analysis}
behavioral_run_root: {behavior}
legacy_activation_run_root: {tmp_path / 'legacy'}
output_root: {tmp_path / 'outputs'}
run_id: smoke
models: [qwen3_14b, gemma4_12b]
single_checkpoint_cells:
  - [nocot, assistant]
  - [cot, assistant]
  - [cot, think_end]
run_paired_reasoning: true
negative_controls: [none, circular_shift_residual]
device: cuda
physical_gpu_ids: [4, 5]
workers: 1
resume: true
"""
    )
    return PlanningRunConfig.load(run)


def test_launcher_has_sixty_single_and_twenty_paired_jobs_at_full_scale(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path)
    tasks = build_launch_tasks(config)

    assert len([task for task in tasks if task.analysis == "single"]) == 30
    assert len([task for task in tasks if task.analysis == "paired"]) == 10
    shell = _shell_command(
        tasks[0],
        4,
        Path("/env/model-v2-planning-representation"),
        Path("/configs/run.yaml"),
        "20260905_32_planning-representation_deadbee",
    )
    assert "export CUDA_DEVICE_ORDER=PCI_BUS_ID" in shell
    assert "export CUDA_VISIBLE_DEVICES=4" in shell
    assert "export PLANNING_REPRESENTATION_RUN_ID=" in shell


def test_v3_launcher_expands_all_controller_targets(tmp_path: Path) -> None:
    legacy = _config(tmp_path)
    config = replace(
        legacy,
        analysis_version="model-v2-planning-representation-v3",
        single_targets=("advice_mbr", "advice_mfr", "advice_mbc", "advice_mfc"),
        single_profile_targets=(
            (
                "controller_conditioned",
                ("advice_mbr", "advice_mfr", "advice_mbc", "advice_mfc"),
            ),
        ),
    )

    tasks = build_launch_tasks(config)
    singles = [task for task in tasks if task.analysis == "single"]

    assert len(singles) == 120
    assert {task.target for task in singles} == {
        "advice_mbr",
        "advice_mfr",
        "advice_mbc",
        "advice_mfc",
    }
    assert "/advice_mbr/outer_0" in str(singles[0].root(Path("/run")))
    assert "--target" in singles[0].command(Path("/entry"), Path("/config"))


def test_v4_launcher_expands_frozen_profile_target_grid(tmp_path: Path) -> None:
    legacy = _config(tmp_path)
    primary_targets = ("advice_mbr", "advice_mfr", "advice_mbc", "advice_mfc")
    config = replace(
        legacy,
        analysis_version="model-v2-planning-representation-v4",
        single_targets=primary_targets,
        single_profile_targets=(
            ("technical_temporal", primary_targets),
            ("history_rich", ("advice_mbr",)),
        ),
        paired_baseline_profiles=("technical_temporal", "history_rich"),
    )

    tasks = build_launch_tasks(config)
    singles = [task for task in tasks if task.analysis == "single"]
    paired = [task for task in tasks if task.analysis == "paired"]

    # Two models in this fixture: 3 cells x (4 + 1) targets x 5 folds x 2 models.
    assert len(singles) == 150
    assert len(paired) == 20
    assert len({task.root(Path("/run")) for task in tasks}) == 170
    assert {
        (task.baseline_profile, task.target) for task in singles
    } == {
        ("technical_temporal", "advice_mbr"),
        ("technical_temporal", "advice_mfr"),
        ("technical_temporal", "advice_mbc"),
        ("technical_temporal", "advice_mfc"),
        ("history_rich", "advice_mbr"),
    }
    command = singles[0].command(Path("/entry"), Path("/config"))
    assert "--baseline-profile" in command
    assert "/technical_temporal/" in str(singles[0].root(Path("/run")))


def test_gpu_availability_gate_reads_compute_processes(
    monkeypatch,
) -> None:
    class Result:
        stdout = "76316\n"

    def fake_run(*args, **kwargs):
        assert "--id=5" in args[0]
        assert kwargs == {"check": True, "capture_output": True, "text": True}
        return Result()

    monkeypatch.setattr("reversal_llm.activation_v3.launcher.subprocess.run", fake_run)

    assert _gpu_has_compute_process(5)
