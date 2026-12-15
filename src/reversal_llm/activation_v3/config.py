"""Validated configuration for Issue #32 planning-representation runs."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import yaml

from reversal_llm.activation_v2.config import _expand, _path, file_sha256
from reversal_llm.activation_v2.data import CHECKPOINTS, RUN_CELL_NAMES

from . import (
    ANALYSIS_VERSION,
    PROFILE_ANALYSIS_VERSIONS,
    SUPPORTED_ANALYSIS_VERSIONS,
    V3_ANALYSIS_VERSION,
)
from .probe import NEGATIVE_CONTROLS


@dataclass(frozen=True)
class PlanningRunConfig:
    path: Path
    analysis_version: str
    analysis_config: Path
    analysis_sha256: str
    behavioral_run_manifest_sha256: str
    behavioral_run_root: Path
    legacy_activation_run_root: Path
    output_root: Path
    run_id: str
    models: tuple[str, ...]
    single_checkpoint_cells: tuple[tuple[str, str], ...]
    primary_target: str
    single_targets: tuple[str, ...]
    single_profile_targets: tuple[tuple[str, tuple[str, ...]], ...]
    paired_baseline_profiles: tuple[str, ...]
    run_paired_reasoning: bool
    negative_controls: tuple[str, ...]
    device: str
    physical_gpu_ids: tuple[int, ...]
    workers: int
    wait_for_idle_gpus: bool
    resume: bool
    ridge_alphas: tuple[float, ...]
    pca_components: int
    paired_components_per_checkpoint: int
    pca_power_iterations: int
    probe_seed: int
    minimum_shift: int
    maximum_shift: int
    allow_baseline_only: bool
    paired_selection: str

    @classmethod
    def load(cls, path: str | Path) -> "PlanningRunConfig":
        config_path = Path(path).resolve()
        with config_path.open() as handle:
            raw = _expand(yaml.safe_load(handle))
        if not isinstance(raw, dict):
            raise ValueError("Planning run config must be a YAML mapping")
        config_dir = config_path.parent
        analysis_config = _path(
            str(raw["analysis_config"]),
            config_dir=config_dir,
            field="analysis_config",
        )
        with analysis_config.open() as handle:
            frozen = yaml.safe_load(handle)
        analysis_version = str(frozen.get("analysis_version"))
        if (
            analysis_version not in SUPPORTED_ANALYSIS_VERSIONS
            or frozen.get("issue") != 32
            or frozen.get("status") != "frozen_for_implementation"
        ):
            raise ValueError("Analysis config is not the frozen Issue #32 contract")
        cross_validation = frozen.get("cross_validation", {})
        activation_reduction = cross_validation.get("activation_reduction", {})
        ridge_alphas = tuple(
            float(value)
            for value in cross_validation.get(
                "ridge_alphas",
                (1e-4, 1e-3, 1e-2, 1e-1, 1, 10, 100, 1000, 10000),
            )
        )
        if (
            not ridge_alphas
            or any(value <= 0 for value in ridge_alphas)
            or tuple(sorted(set(ridge_alphas))) != ridge_alphas
        ):
            raise ValueError("ridge_alphas must be unique, positive and increasing")
        allow_baseline_only = bool(
            cross_validation.get("allow_baseline_only", False)
        )
        paired_selection = str(
            cross_validation.get("paired_selection", "same_layer_joint")
        )
        if analysis_version in {V3_ANALYSIS_VERSION, *PROFILE_ANALYSIS_VERSIONS}:
            if not allow_baseline_only:
                raise ValueError("v3/v4/v5 require an exact baseline-only candidate")
            if paired_selection != "best_pre_then_post_residual":
                raise ValueError("v3/v4/v5 require best-pre-then-post residual selection")
            if ridge_alphas[-1] < 1e8:
                raise ValueError("v3/v4/v5 ridge grid must extend through at least 1e8")
        target_config = (
            frozen.get("targets", {})
            if analysis_version in PROFILE_ANALYSIS_VERSIONS
            else frozen.get("target", {})
        )
        primary_target = str(target_config.get("primary", "advice_mbr"))
        available_targets = {
            "advice_mbr",
            "advice_mfr",
            "advice_mbc",
            "advice_mfc",
        }
        if primary_target not in available_targets:
            raise ValueError(f"Unknown primary controller target: {primary_target}")
        if analysis_version == V3_ANALYSIS_VERSION:
            single_targets = (
                primary_target,
                *(str(value) for value in target_config.get("control_targets", ())),
            )
        elif analysis_version in PROFILE_ANALYSIS_VERSIONS:
            primary_profile_targets = tuple(
                str(value)
                for value in target_config.get("primary_profile_targets", ())
            )
            secondary_profile_targets = tuple(
                str(value)
                for value in target_config.get("secondary_profile_targets", ())
            )
            single_targets = tuple(
                dict.fromkeys((*primary_profile_targets, *secondary_profile_targets))
            )
        else:
            # Preserve the completed v2 implementation, which ran only MBr even
            # though its frozen prose listed unimplemented control targets.
            single_targets = (primary_target,)
        if (
            not single_targets
            or len(set(single_targets)) != len(single_targets)
            or set(single_targets).difference(available_targets)
        ):
            raise ValueError(f"Invalid or duplicate controller targets: {single_targets}")
        if analysis_version in PROFILE_ANALYSIS_VERSIONS:
            profiles = frozen.get("baseline_profiles", {})
            expected_profiles = {"technical_temporal", "history_rich"}
            if set(profiles) != expected_profiles:
                raise ValueError("v4/v5 require the two frozen baseline profiles")
            technical = profiles["technical_temporal"]
            history = profiles["history_rich"]
            if any(
                bool(technical.get(key))
                for key in (
                    "include_current_choice",
                    "include_history",
                    "include_other_controllers",
                )
            ):
                raise ValueError("technical_temporal baseline violates v4/v5")
            if (
                bool(history.get("include_current_choice"))
                or not bool(history.get("include_history"))
                or bool(history.get("include_other_controllers"))
            ):
                raise ValueError("history_rich baseline violates v4/v5")
            if set(primary_profile_targets) != available_targets:
                raise ValueError("v4/v5 primary profile must include all controllers")
            if secondary_profile_targets != (primary_target,):
                raise ValueError("v4/v5 secondary profile must contain only MBr")
            single_profile_targets = (
                ("technical_temporal", primary_profile_targets),
                ("history_rich", secondary_profile_targets),
            )
            paired_baseline_profiles = ("technical_temporal", "history_rich")
        else:
            single_profile_targets = (("controller_conditioned", single_targets),)
            paired_baseline_profiles = ("controller_conditioned",)
        controls_config = frozen.get("controls", {}).get("circular_shift", {})
        behavioral_run_root = _path(
            str(raw["behavioral_run_root"]),
            config_dir=config_dir,
            field="behavioral_run_root",
        )
        expected_manifest = str(frozen["inputs"]["behavioral_run_manifest_sha256"])
        manifest = behavioral_run_root / "run_manifest.json"
        if not manifest.is_file() or file_sha256(manifest) != expected_manifest:
            raise ValueError("Behavioral run manifest does not match the frozen artifact")
        models = tuple(raw.get("models", ()))
        if not models or len(set(models)) != len(models) or set(models).difference(RUN_CELL_NAMES):
            raise ValueError(f"Unknown, duplicate or empty model selection: {models}")
        cells = tuple(tuple(item) for item in raw.get("single_checkpoint_cells", ()))
        if not cells or len(set(cells)) != len(cells):
            raise ValueError("single_checkpoint_cells must be non-empty and unique")
        for cell in cells:
            if len(cell) != 2 or cell[0] not in CHECKPOINTS or cell[1] not in CHECKPOINTS[cell[0]]:
                raise ValueError(f"Invalid condition/checkpoint cell: {cell}")
        allowed_cells = {
            tuple(item) for item in frozen["inputs"]["single_checkpoint_cells"]
        }
        if set(cells).difference(allowed_cells):
            raise ValueError("Run config requests a checkpoint outside the frozen contract")
        controls = tuple(raw.get("negative_controls", ("none",)))
        if (
            not controls
            or len(set(controls)) != len(controls)
            or set(controls).difference(NEGATIVE_CONTROLS)
            or "none" not in controls
        ):
            raise ValueError("negative_controls violate the Issue #32 contract")
        workers = int(raw.get("workers", 1))
        if workers != 1:
            raise ValueError("Each planning probe process must own exactly one GPU")
        resources = frozen.get("resources", {})
        wait_for_idle_gpus = bool(
            resources.get("wait_until_no_existing_compute_process", False)
        )
        if analysis_version in PROFILE_ANALYSIS_VERSIONS and not wait_for_idle_gpus:
            raise ValueError("v4/v5 require the frozen shared-GPU availability gate")
        return cls(
            path=config_path,
            analysis_version=analysis_version,
            analysis_config=analysis_config,
            analysis_sha256=file_sha256(analysis_config),
            behavioral_run_manifest_sha256=expected_manifest,
            behavioral_run_root=behavioral_run_root,
            legacy_activation_run_root=_path(
                str(raw["legacy_activation_run_root"]),
                config_dir=config_dir,
                field="legacy_activation_run_root",
            ),
            output_root=_path(
                str(raw["output_root"]), config_dir=config_dir, field="output_root"
            ),
            run_id=str(raw.get("run_id", "auto")),
            models=models,
            single_checkpoint_cells=cells,
            primary_target=primary_target,
            single_targets=single_targets,
            single_profile_targets=single_profile_targets,
            paired_baseline_profiles=paired_baseline_profiles,
            run_paired_reasoning=bool(raw.get("run_paired_reasoning", True)),
            negative_controls=controls,
            device=str(raw.get("device", "cpu")),
            physical_gpu_ids=tuple(int(v) for v in raw.get("physical_gpu_ids", ())),
            workers=workers,
            wait_for_idle_gpus=wait_for_idle_gpus,
            resume=bool(raw.get("resume", True)),
            ridge_alphas=ridge_alphas,
            pca_components=int(activation_reduction.get("components", 256)),
            paired_components_per_checkpoint=int(
                activation_reduction.get("paired_components_per_checkpoint", 256)
            ),
            pca_power_iterations=int(
                activation_reduction.get("power_iterations", 4)
            ),
            probe_seed=int(frozen.get("randomness", {}).get("probe_seed", 20260901)),
            minimum_shift=int(
                controls_config.get("minimum_absolute_shift_trials", 25)
            ),
            maximum_shift=int(
                controls_config.get("maximum_absolute_shift_trials", 225)
            ),
            allow_baseline_only=allow_baseline_only,
            paired_selection=paired_selection,
        )

    def validate_device_environment(self) -> None:
        if not self.device.startswith("cuda"):
            return
        if os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID":
            raise RuntimeError("GPU runs require CUDA_DEVICE_ORDER=PCI_BUS_ID")
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        if visible is None or not visible.strip():
            raise RuntimeError("GPU runs require an explicit CUDA_VISIBLE_DEVICES")
        allocated = [int(value.strip()) for value in visible.split(",")]
        if len(allocated) != 1 or allocated[0] not in self.physical_gpu_ids:
            raise RuntimeError("Each process requires one listed physical GPU")

    def active_physical_gpu_id(self) -> int | None:
        if not self.device.startswith("cuda"):
            return None
        self.validate_device_environment()
        return int(os.environ["CUDA_VISIBLE_DEVICES"])
