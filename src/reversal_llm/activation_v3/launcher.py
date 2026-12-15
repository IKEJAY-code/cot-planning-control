"""Four-GPU resumable scheduler for Issue #32."""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
import time
from collections import deque
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TextIO

from tqdm.auto import tqdm

from . import ANALYSIS_VERSION, PROFILE_ANALYSIS_VERSIONS, V3_ANALYSIS_VERSION
from .config import PlanningRunConfig


@dataclass(frozen=True)
class LaunchTask:
    analysis: str
    model_key: str
    condition: str
    checkpoint: str
    baseline_profile: str | None
    target: str | None
    outer_fold: int

    @property
    def label(self) -> str:
        profile = (
            f" {self.baseline_profile}" if self.baseline_profile is not None else ""
        )
        target = f" {self.target}" if self.target is not None else ""
        return (
            f"{self.analysis} {self.model_key} {self.condition} "
            f"{self.checkpoint}{profile}{target} O{self.outer_fold}"
        )

    def root(self, run_root: Path) -> Path:
        root = (
            run_root
            / self.model_key
            / self.condition
            / self.checkpoint
        )
        if self.baseline_profile is not None:
            root /= self.baseline_profile
        if self.target is not None:
            root /= self.target
        return root / f"outer_{self.outer_fold}"

    def complete(self, run_root: Path, config: PlanningRunConfig) -> bool:
        return all(
            (self.root(run_root) / control / "_SUCCESS").is_file()
            for control in config.negative_controls
        )

    def progress_path(self, run_root: Path) -> Path:
        profile_suffix = (
            f"__{self.baseline_profile}"
            if self.baseline_profile is not None
            else ""
        )
        target_suffix = f"__{self.target}" if self.target is not None else ""
        return run_root / "_progress" / (
            f"planning_{self.analysis}__{self.model_key}__{self.condition}__"
            f"{self.checkpoint}{profile_suffix}{target_suffix}__"
            f"outer_{self.outer_fold}.json"
        )

    def command(self, entrypoint: Path, config_path: Path) -> list[str]:
        command = "run-paired" if self.analysis == "paired" else "run-single"
        values = [
            str(entrypoint),
            command,
            str(config_path),
            "--model",
            self.model_key,
            "--outer-fold",
            str(self.outer_fold),
        ]
        if self.analysis == "single":
            values.extend(["--condition", self.condition, "--checkpoint", self.checkpoint])
            if self.target is not None:
                values.extend(["--target", self.target])
        if self.baseline_profile is not None:
            values.extend(["--baseline-profile", self.baseline_profile])
        return values


@dataclass
class ActiveWorker:
    gpu_id: int
    task: LaunchTask
    process: subprocess.Popen[bytes]
    log_handle: TextIO
    log_path: Path


def build_launch_tasks(config: PlanningRunConfig) -> list[LaunchTask]:
    tasks = []
    for condition, checkpoint in config.single_checkpoint_cells:
        for profile, targets in config.single_profile_targets:
            task_profile = (
                profile
                if config.analysis_version in PROFILE_ANALYSIS_VERSIONS
                else None
            )
            for target in targets:
                task_target = (
                    target
                    if config.analysis_version
                    in {V3_ANALYSIS_VERSION, *PROFILE_ANALYSIS_VERSIONS}
                    else None
                )
                for outer_fold in range(5):
                    for model_key in config.models:
                        tasks.append(
                            LaunchTask(
                                "single",
                                model_key,
                                condition,
                                checkpoint,
                                task_profile,
                                task_target,
                                outer_fold,
                            )
                        )
    if config.run_paired_reasoning:
        for profile in config.paired_baseline_profiles:
            task_profile = (
                profile
                if config.analysis_version in PROFILE_ANALYSIS_VERSIONS
                else None
            )
            for outer_fold in range(5):
                for model_key in config.models:
                    tasks.append(
                        LaunchTask(
                            "paired",
                            model_key,
                            "cot",
                            "assistant_plus_think_end",
                            task_profile,
                            None,
                            outer_fold,
                        )
                    )
    return tasks


def _shell_command(
    task: LaunchTask,
    gpu_id: int,
    entrypoint: Path,
    config_path: Path,
    run_id: str,
) -> str:
    command = " ".join(shlex.quote(value) for value in task.command(entrypoint, config_path))
    return "\n".join(
        (
            "set -euo pipefail",
            "export CUDA_DEVICE_ORDER=PCI_BUS_ID",
            f"export CUDA_VISIBLE_DEVICES={gpu_id}",
            "export ACTIVATION_SNAPSHOT_PROGRESS=1",
            f"export PLANNING_REPRESENTATION_RUN_ID={shlex.quote(run_id)}",
            f"exec {command}",
        )
    )


def _gpu_has_compute_process(gpu_id: int) -> bool:
    """Return whether a physical GPU already has a compute process."""

    completed = subprocess.run(
        [
            "nvidia-smi",
            f"--id={gpu_id}",
            "--query-compute-apps=pid",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return bool(completed.stdout.strip())


def _read_progress(task: LaunchTask, run_root: Path) -> dict[str, object]:
    path = task.progress_path(run_root)
    if not path.is_file():
        return {"phase": "starting"}
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return {"phase": "starting"}


def _fraction(payload: dict[str, object]) -> tuple[float, str]:
    phase = str(payload.get("phase", "starting"))
    if phase == "load_train":
        current = int(payload.get("session_index", 0))
        total = max(1, int(payload.get("session_total", 40)))
        return 0.08 * current / total, f"load train {current}/{total}"
    if phase == "load_test":
        current = int(payload.get("session_index", 0))
        total = max(1, int(payload.get("session_total", 10)))
        return 0.08 + 0.04 * current / total, f"load test {current}/{total}"
    if phase in {"layers", "paired_layers"}:
        current = int(payload.get("layer_index", 0))
        total = max(1, int(payload.get("layer_total", 1)))
        return 0.12 + 0.86 * current / total, f"layer {current}/{total}"
    if phase == "paired_pre_layers":
        current = int(payload.get("layer_index", 0))
        total = max(1, int(payload.get("layer_total", 1)))
        return 0.12 + 0.43 * current / total, f"select pre layer {current}/{total}"
    if phase == "paired_post_layers":
        current = int(payload.get("layer_index", 0))
        total = max(1, int(payload.get("layer_total", 1)))
        return 0.55 + 0.43 * current / total, f"test post layer {current}/{total}"
    if phase == "write":
        return 0.99, "writing checksummed outputs"
    if phase == "complete":
        return 1.0, "complete"
    return 0.0, phase


def _write_snapshot(
    path: Path,
    *,
    analysis_version: str,
    total: int,
    complete: int,
    queued: int,
    active: dict[int, ActiveWorker],
    failures: list[dict[str, object]],
) -> None:
    payload = {
        "analysis_version": analysis_version,
        "updated_at_utc": datetime.now(UTC).isoformat(),
        "total_compute_jobs": total,
        "completed_compute_jobs": complete,
        "queued_compute_jobs": queued,
        "active": {
            str(gpu): {
                "task": worker.task.label,
                "pid": worker.process.pid,
                "log": str(worker.log_path),
            }
            for gpu, worker in active.items()
        },
        "failures": failures,
    }
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def run_launcher(
    config: PlanningRunConfig,
    *,
    repo_root: Path,
    run_root: Path,
    run_id: str,
    gpu_ids: tuple[int, ...],
    poll_seconds: float = 0.5,
) -> None:
    if not config.device.startswith("cuda"):
        raise ValueError("Multi-GPU launch requires a CUDA config")
    if not gpu_ids or len(set(gpu_ids)) != len(gpu_ids):
        raise ValueError("GPU IDs must be non-empty and unique")
    if set(gpu_ids) != set(config.physical_gpu_ids):
        raise ValueError("Launcher GPUs must equal the frozen physical allocation")
    if os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID":
        raise RuntimeError("Launcher requires CUDA_DEVICE_ORDER=PCI_BUS_ID")
    entrypoint = Path(sys.executable).with_name("model-v2-planning-representation")
    if not entrypoint.is_file():
        raise FileNotFoundError(f"Missing environment entrypoint: {entrypoint}")
    all_tasks = build_launch_tasks(config)
    complete = sum(task.complete(run_root, config) for task in all_tasks)
    pending = deque(task for task in all_tasks if not task.complete(run_root, config))
    run_root.mkdir(parents=True, exist_ok=True)
    logs = run_root / "launcher_logs"
    logs.mkdir(exist_ok=True)
    snapshot = run_root / "launcher_progress.json"
    failures: list[dict[str, object]] = []
    active: dict[int, ActiveWorker] = {}
    next_availability_check = {gpu: 0.0 for gpu in gpu_ids}
    overall = tqdm(
        total=len(all_tasks),
        initial=complete,
        desc="planning-rep total",
        unit="job",
        dynamic_ncols=True,
        position=0,
        bar_format="{desc:<22.22} {percentage:3.0f}%|{bar:18}| {n_fmt}/{total_fmt} ETA {remaining}",
    )
    lanes = {
        gpu: tqdm(
            total=100,
            desc=f"physical GPU {gpu}",
            position=index + 1,
            unit="%",
            dynamic_ncols=True,
            bar_format="{desc:<22.22} {bar:18} {n:3.0f}% {postfix}",
        )
        for index, gpu in enumerate(gpu_ids)
    }

    def start(gpu: int, task: LaunchTask) -> None:
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        profile_slug = (
            f"_{task.baseline_profile}" if task.baseline_profile is not None else ""
        )
        target_slug = f"_{task.target}" if task.target is not None else ""
        log_path = logs / (
            f"gpu{gpu}_{stamp}_{task.analysis}_{task.model_key}"
            f"{profile_slug}{target_slug}_{task.outer_fold}.log"
        )
        handle = log_path.open("a")
        shell = _shell_command(task, gpu, entrypoint, config.path, run_id)
        handle.write(f"# {task.label}\n# {shell}\n")
        handle.flush()
        process = subprocess.Popen(
            ["bash", "-lc", shell],
            cwd=repo_root,
            stdout=handle,
            stderr=subprocess.STDOUT,
            env={**os.environ, "PLANNING_REPRESENTATION_RUN_ID": run_id},
        )
        active[gpu] = ActiveWorker(gpu, task, process, handle, log_path)
        lanes[gpu].n = 0
        lanes[gpu].set_postfix_str(task.label, refresh=True)

    try:
        while pending or active:
            for gpu in gpu_ids:
                if gpu not in active and pending:
                    now = time.monotonic()
                    if config.wait_for_idle_gpus and now >= next_availability_check[gpu]:
                        if _gpu_has_compute_process(gpu):
                            next_availability_check[gpu] = now + 30.0
                            lanes[gpu].n = 0
                            lanes[gpu].set_postfix_str(
                                "waiting for existing compute process", refresh=True
                            )
                            continue
                    if now < next_availability_check[gpu]:
                        continue
                    start(gpu, pending.popleft())
            for gpu, worker in list(active.items()):
                fraction, detail = _fraction(_read_progress(worker.task, run_root))
                lanes[gpu].n = min(100.0, 100.0 * fraction)
                lanes[gpu].set_postfix_str(f"{worker.task.label} | {detail}", refresh=True)
                code = worker.process.poll()
                if code is None:
                    continue
                worker.log_handle.close()
                if code == 0 and worker.task.complete(run_root, config):
                    complete += 1
                    overall.update(1)
                    lanes[gpu].n = 100
                    lanes[gpu].set_postfix_str(f"{worker.task.label} | complete", refresh=True)
                else:
                    failures.append(
                        {
                            "gpu_id": gpu,
                            "task": worker.task.label,
                            "return_code": code,
                            "log": str(worker.log_path),
                        }
                    )
                    lanes[gpu].set_postfix_str(f"FAILED | {worker.log_path.name}", refresh=True)
                del active[gpu]
            _write_snapshot(
                snapshot,
                analysis_version=config.analysis_version,
                total=len(all_tasks),
                complete=complete,
                queued=len(pending),
                active=active,
                failures=failures,
            )
            time.sleep(poll_seconds)
    except KeyboardInterrupt:
        for worker in active.values():
            worker.process.terminate()
        raise
    finally:
        for worker in active.values():
            worker.log_handle.close()
        _write_snapshot(
            snapshot,
            analysis_version=config.analysis_version,
            total=len(all_tasks),
            complete=complete,
            queued=len(pending),
            active=active,
            failures=failures,
        )
        overall.close()
        for lane in lanes.values():
            lane.close()
    if failures:
        raise RuntimeError(f"{len(failures)} jobs failed; inspect {snapshot}")
