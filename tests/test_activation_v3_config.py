from __future__ import annotations

from pathlib import Path

import pytest

from reversal_llm.activation_v2.config import file_sha256
from reversal_llm.activation_v3.config import PlanningRunConfig


def _config(tmp_path: Path, *, device: str = "cpu", physical: str = "[]") -> Path:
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
models: [qwen3_14b]
single_checkpoint_cells:
  - [nocot, assistant]
  - [cot, assistant]
  - [cot, think_end]
run_paired_reasoning: true
negative_controls: [none, circular_shift_residual]
device: {device}
physical_gpu_ids: {physical}
workers: 1
resume: true
"""
    )
    return run


def test_config_loads_frozen_contract(tmp_path: Path) -> None:
    config = PlanningRunConfig.load(_config(tmp_path))

    assert config.models == ("qwen3_14b",)
    assert config.single_checkpoint_cells == (
        ("nocot", "assistant"),
        ("cot", "assistant"),
        ("cot", "think_end"),
    )
    assert config.run_paired_reasoning
    assert config.negative_controls == ("none", "circular_shift_residual")
    assert config.single_targets == ("advice_mbr",)


def test_v3_config_requires_null_and_extended_alpha_grid(tmp_path: Path) -> None:
    path = _config(tmp_path)
    analysis = tmp_path / "analysis.yaml"
    text = analysis.read_text().replace(
        "model-v2-planning-representation-v2",
        "model-v2-planning-representation-v3",
    )
    text += """\
target:
  primary: advice_mbr
  control_targets: [advice_mfr, advice_mbc, advice_mfc]
cross_validation:
  allow_baseline_only: true
  paired_selection: best_pre_then_post_residual
  ridge_alphas: [0.0001, 1.0, 10000.0, 100000000.0]
"""
    analysis.write_text(text)

    config = PlanningRunConfig.load(path)

    assert config.analysis_version == "model-v2-planning-representation-v3"
    assert config.allow_baseline_only
    assert config.paired_selection == "best_pre_then_post_residual"
    assert config.ridge_alphas[-1] == 1e8
    assert config.single_targets == (
        "advice_mbr",
        "advice_mfr",
        "advice_mbc",
        "advice_mfc",
    )


def test_v4_config_freezes_two_interpretable_baselines(tmp_path: Path) -> None:
    path = _config(tmp_path)
    analysis = tmp_path / "analysis.yaml"
    text = analysis.read_text().replace(
        "model-v2-planning-representation-v2",
        "model-v2-planning-representation-v4",
    )
    text += """\
targets:
  primary: advice_mbr
  primary_profile_targets: [advice_mbr, advice_mfr, advice_mbc, advice_mfc]
  secondary_profile_targets: [advice_mbr]
baseline_profiles:
  technical_temporal:
    include_current_choice: false
    include_history: false
    include_other_controllers: false
  history_rich:
    include_current_choice: false
    include_history: true
    include_other_controllers: false
cross_validation:
  allow_baseline_only: true
  paired_selection: best_pre_then_post_residual
  ridge_alphas: [0.0001, 1.0, 10000.0, 100000000.0]
resources:
  wait_until_no_existing_compute_process: true
"""
    analysis.write_text(text)

    config = PlanningRunConfig.load(path)

    assert config.single_profile_targets == (
        (
            "technical_temporal",
            ("advice_mbr", "advice_mfr", "advice_mbc", "advice_mfc"),
        ),
        ("history_rich", ("advice_mbr",)),
    )
    assert config.paired_baseline_profiles == (
        "technical_temporal",
        "history_rich",
    )
    assert config.wait_for_idle_gpus


def test_v5_extends_the_v4_alpha_path_without_changing_profiles(
    tmp_path: Path,
) -> None:
    path = _config(tmp_path)
    analysis = tmp_path / "analysis.yaml"
    text = analysis.read_text().replace(
        "model-v2-planning-representation-v2",
        "model-v2-planning-representation-v5",
    )
    text += """\
targets:
  primary: advice_mbr
  primary_profile_targets: [advice_mbr, advice_mfr, advice_mbc, advice_mfc]
  secondary_profile_targets: [advice_mbr]
baseline_profiles:
  technical_temporal:
    include_current_choice: false
    include_history: false
    include_other_controllers: false
  history_rich:
    include_current_choice: false
    include_history: true
    include_other_controllers: false
cross_validation:
  allow_baseline_only: true
  paired_selection: best_pre_then_post_residual
  ridge_alphas: [0.0001, 1.0, 100000000.0, 1000000000.0, 10000000000.0, 100000000000.0, 1000000000000.0]
resources:
  wait_until_no_existing_compute_process: true
"""
    analysis.write_text(text)

    config = PlanningRunConfig.load(path)

    assert config.analysis_version == "model-v2-planning-representation-v5"
    assert config.ridge_alphas[-1] == 1e12
    assert config.single_profile_targets[0][0] == "technical_temporal"
    assert config.single_profile_targets[1] == ("history_rich", ("advice_mbr",))


def test_gpu_environment_must_match_physical_allocation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = PlanningRunConfig.load(_config(tmp_path, device="cuda", physical="[4]"))
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "5")

    with pytest.raises(RuntimeError, match="listed physical GPU"):
        config.validate_device_environment()


def test_gpu_environment_accepts_explicit_device(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = PlanningRunConfig.load(_config(tmp_path, device="cuda", physical="[4]"))
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4")

    config.validate_device_environment()
    assert config.active_physical_gpu_id() == 4
