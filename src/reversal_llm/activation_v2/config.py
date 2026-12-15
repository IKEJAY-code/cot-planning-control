"""Validated YAML configuration for model-v2 activation encoding runs."""

from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from .data import CHECKPOINTS, RUN_CELL_NAMES


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _expand(value: Any) -> Any:
    if isinstance(value, str):
        return os.path.expandvars(value)
    if isinstance(value, list):
        return [_expand(item) for item in value]
    if isinstance(value, dict):
        return {key: _expand(item) for key, item in value.items()}
    return value


def _path(value: str, *, config_dir: Path, field: str) -> Path:
    unresolved = re.findall(r"\$\{[^}]+\}|\$[A-Za-z_][A-Za-z0-9_]*", value)
    if unresolved:
        raise ValueError(f"Unresolved environment variable in {field}: {unresolved}")
    path = Path(value)
    return (path if path.is_absolute() else config_dir / path).resolve()


@dataclass(frozen=True)
class ActivationRunConfig:
    path: Path
    analysis_config: Path
    analysis_sha256: str
    behavioral_run_manifest_sha256: str
    behavioral_run_root: Path
    output_root: Path
    run_id: str
    models: tuple[str, ...]
    conditions: tuple[str, ...]
    checkpoints: dict[str, tuple[str, ...]]
    targets: tuple[str, ...]
    negative_controls: tuple[str, ...]
    run_choice_control: bool
    device: str
    physical_gpu_ids: tuple[int, ...]
    workers: int
    resume: bool

    @classmethod
    def load(cls, path: str | Path) -> "ActivationRunConfig":
        config_path = Path(path).resolve()
        with config_path.open() as handle:
            raw = _expand(yaml.safe_load(handle))
        if not isinstance(raw, dict):
            raise ValueError("Activation run config must be a YAML mapping")
        config_dir = config_path.parent
        analysis_config = _path(
            str(raw["analysis_config"]), config_dir=config_dir, field="analysis_config"
        )
        with analysis_config.open() as handle:
            frozen = yaml.safe_load(handle)
        if frozen.get("analysis_version") != "model-v2-activation-v1":
            raise ValueError("Analysis config does not define model-v2-activation-v1")
        if frozen.get("status") != "frozen_for_implementation" or frozen.get("issue") != 17:
            raise ValueError("Analysis config is not the frozen Issue #17 contract")
        behavioral_run_root = _path(
            str(raw["behavioral_run_root"]),
            config_dir=config_dir,
            field="behavioral_run_root",
        )
        expected_manifest = str(frozen["inputs"]["behavioral_run_manifest_sha256"])
        manifest_path = behavioral_run_root / "run_manifest.json"
        if not manifest_path.is_file() or file_sha256(manifest_path) != expected_manifest:
            raise ValueError("Behavioral run manifest does not match the frozen artifact")
        models = tuple(raw.get("models", ()))
        conditions = tuple(raw.get("conditions", ()))
        if not models or set(models).difference(RUN_CELL_NAMES):
            raise ValueError(f"Unknown or empty model selection: {models}")
        if not conditions or set(conditions).difference(CHECKPOINTS):
            raise ValueError(f"Unknown or empty condition selection: {conditions}")
        checkpoint_raw = raw.get("checkpoints", "auto")
        if checkpoint_raw == "auto":
            checkpoints = {
                condition: tuple(frozen["inputs"]["checkpoints"][condition])
                for condition in conditions
            }
        elif isinstance(checkpoint_raw, dict):
            checkpoints = {
                condition: tuple(checkpoint_raw[condition]) for condition in conditions
            }
        else:
            common = tuple(checkpoint_raw)
            checkpoints = {condition: common for condition in conditions}
        for condition, values in checkpoints.items():
            if not values or set(values).difference(CHECKPOINTS[condition]):
                raise ValueError(f"Invalid checkpoints for {condition}: {values}")
        frozen_targets = tuple(frozen["targets"]["primary"]) + tuple(
            frozen["targets"].get("secondary", ())
        )
        targets = tuple(raw.get("targets", frozen["targets"]["primary"]))
        if not targets or len(set(targets)) != len(targets):
            raise ValueError("Activation targets must be non-empty and unique")
        unknown_targets = set(targets).difference(frozen_targets)
        if unknown_targets:
            raise ValueError(
                f"Activation targets are outside the frozen contract: {sorted(unknown_targets)}"
            )
        negative_controls = tuple(raw.get("negative_controls", ("none",)))
        allowed_controls = {"none", *frozen["controls"]["negative_controls"]}
        if (
            not negative_controls
            or len(set(negative_controls)) != len(negative_controls)
            or set(negative_controls).difference(allowed_controls)
        ):
            raise ValueError(
                "negative_controls must be a unique non-empty subset of "
                f"{sorted(allowed_controls)}"
            )
        if "none" not in negative_controls:
            raise ValueError("negative_controls must include the unpermuted 'none' analysis")
        workers = int(raw.get("workers", 1))
        if workers != 1:
            raise ValueError(
                "The current runner is one process per GPU; launch separate configs per GPU"
            )
        device = str(raw.get("device", "cpu"))
        physical_gpu_ids = tuple(int(value) for value in raw.get("physical_gpu_ids", ()))
        return cls(
            path=config_path,
            analysis_config=analysis_config,
            analysis_sha256=file_sha256(analysis_config),
            behavioral_run_manifest_sha256=expected_manifest,
            behavioral_run_root=behavioral_run_root,
            output_root=_path(
                str(raw["output_root"]), config_dir=config_dir, field="output_root"
            ),
            run_id=str(raw.get("run_id", "auto")),
            models=models,
            conditions=conditions,
            checkpoints=checkpoints,
            targets=targets,
            negative_controls=negative_controls,
            run_choice_control=bool(raw.get("run_choice_control", True)),
            device=device,
            physical_gpu_ids=physical_gpu_ids,
            workers=workers,
            resume=bool(raw.get("resume", True)),
        )

    def validate_device_environment(self) -> None:
        if not self.device.startswith("cuda"):
            return
        if os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID":
            raise RuntimeError("GPU runs require CUDA_DEVICE_ORDER=PCI_BUS_ID")
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        if visible is None or not visible.strip():
            raise RuntimeError("GPU runs require an explicit CUDA_VISIBLE_DEVICES")
        if not self.physical_gpu_ids:
            raise RuntimeError("GPU run config must record physical_gpu_ids")
        allocated = [int(value.strip()) for value in visible.split(",")]
        if len(allocated) != 1 or allocated[0] not in self.physical_gpu_ids:
            raise RuntimeError(
                "Each process accepts one GPU listed in physical_gpu_ids"
            )

    def active_physical_gpu_id(self) -> int | None:
        if not self.device.startswith("cuda"):
            return None
        self.validate_device_environment()
        return int(os.environ["CUDA_VISIBLE_DEVICES"])
