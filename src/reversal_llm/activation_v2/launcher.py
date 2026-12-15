"""Four-GPU resumable scheduler with a parent-owned progress display."""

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

from .config import ActivationRunConfig


@dataclass(frozen=True)
class LaunchTask:
    analysis: str
    model_key: str
    condition: str
    checkpoint: str
    outer_fold: int

    @property
    def label(self) -> str:
        role = "choice" if self.analysis == "choice_control" else "probe"
        return (
            f"{role} {self.model_key} {self.condition} "
            f"{self.checkpoint} O{self.outer_fold}"
        )

    def progress_path(self, run_root: Path) -> Path:
        return (
            run_root
            / "_progress"
            / (
                f"{self.analysis}__{self.model_key}__{self.condition}__"
                f"{self.checkpoint}__outer_{self.outer_fold}.json"
            )
        )

    def complete(self, run_root: Path, config: ActivationRunConfig) -> bool:
        root = (
            run_root
            / self.model_key
            / self.condition
            / self.checkpoint
            / f"outer_{self.outer_fold}"
        )
        if self.analysis == "choice_control":
            return (root / "choice_positive_control" / "_SUCCESS").is_file()
        return all((root / control / "_SUCCESS").is_file() for control in config.negative_controls)

    def command(self, entrypoint: Path, config_path: Path) -> list[str]:
        if self.analysis == "choice_control":
            command = "run-choice-control"
            extra: list[str] = []
        else:
            command = "run"
            extra = ["--checkpoint", self.checkpoint, "--control", "configured"]
        return [
            str(entrypoint),
            command,
            str(config_path),
            "--model",
            self.model_key,
            "--condition",
            self.condition,
            "--outer-fold",
            str(self.outer_fold),
            *extra,
        ]


@dataclass
class ActiveWorker:
    gpu_id: int
    task: LaunchTask
    process: subprocess.Popen[bytes]
    log_handle: TextIO
    log_path: Path


def build_launch_tasks(config: ActivationRunConfig) -> list[LaunchTask]:
    """Interleave models so the first wave occupies each GPU with a different model."""

    tasks = []
    for condition in config.conditions:
        for checkpoint in config.checkpoints[condition]:
            for outer_fold in range(5):
                for model_key in config.models:
                    tasks.append(
                        LaunchTask(
                            "probe",
                            model_key,
                            condition,
                            checkpoint,
                            outer_fold,
                        )
                    )
    if config.run_choice_control:
        for condition in config.conditions:
            for outer_fold in range(5):
                for model_key in config.models:
                    tasks.append(
                        LaunchTask(
                            "choice_control",
                            model_key,
                            condition,
                            "im_end",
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
    command = " ".join(
        shlex.quote(value) for value in task.command(entrypoint, config_path)
    )
    return "\n".join(
        (
            "set -euo pipefail",
            "export CUDA_DEVICE_ORDER=PCI_BUS_ID",
            f"export CUDA_VISIBLE_DEVICES={gpu_id}",
            "export ACTIVATION_SNAPSHOT_PROGRESS=1",
            f"export ACTIVATION_RUN_ID={shlex.quote(run_id)}",
            f"exec {command}",
        )
    )


def _read_progress(task: LaunchTask, run_root: Path) -> dict[str, object]:
    path = task.progress_path(run_root)
    if not path.is_file():
        return {"phase": "starting"}
    try:
        with path.open() as handle:
            return json.load(handle)
    except (OSError, json.JSONDecodeError):
        return {"phase": "starting"}


def _fraction_and_detail(payload: dict[str, object]) -> tuple[float, str]:
    phase = str(payload.get("phase", "starting"))
    if phase == "load_train":
        current = int(payload.get("session_index", 0))
        total = max(1, int(payload.get("session_total", 40)))
        return 0.08 * current / total, f"load train {current}/{total}"
    if phase == "load_test":
        current = int(payload.get("session_index", 0))
        total = max(1, int(payload.get("session_total", 10)))
        return 0.08 + 0.04 * current / total, f"load test {current}/{total}"
    if phase == "layers":
        current = int(payload.get("layer_index", 0))
        total = max(1, int(payload.get("layer_total", 1)))
        return 0.12 + 0.86 * current / total, f"layer {current}/{total}"
    if phase == "write":
        return 0.99, "writing checksummed outputs"
    if phase == "complete":
        return 1.0, "complete"
    return 0.0, phase


def _write_launcher_snapshot(
    path: Path,
    *,
    total: int,
    complete: int,
    queued: int,
    active: dict[int, ActiveWorker],
    failures: list[dict[str, object]],
) -> None:
    payload = {
        "analysis_version": "model-v2-activation-v1",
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
    config: ActivationRunConfig,
    *,
    repo_root: Path,
    run_root: Path,
    run_id: str,
    gpu_ids: tuple[int, ...],
    poll_seconds: float = 0.5,
) -> None:
    """Dynamically schedule fold jobs while keeping one process on each GPU."""

    if not config.device.startswith("cuda"):
        raise ValueError("The multi-GPU launcher requires a CUDA run config")
    if not gpu_ids or len(set(gpu_ids)) != len(gpu_ids):
        raise ValueError("GPU IDs must be non-empty and unique")
    if set(gpu_ids) != set(config.physical_gpu_ids):
        raise ValueError(
            "Launcher GPU IDs must exactly match physical_gpu_ids in the run config"
        )
    if os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID":
        raise RuntimeError("Launcher requires exported CUDA_DEVICE_ORDER=PCI_BUS_ID")
    entrypoint = Path(sys.executable).with_name("model-v2-activation")
    if not entrypoint.is_file():
        raise FileNotFoundError(f"Missing environment entrypoint: {entrypoint}")
    all_tasks = build_launch_tasks(config)
    completed = sum(task.complete(run_root, config) for task in all_tasks)
    pending = deque(task for task in all_tasks if not task.complete(run_root, config))
    run_root.mkdir(parents=True, exist_ok=True)
    log_root = run_root / "launcher_logs"
    log_root.mkdir(exist_ok=True)
    snapshot_path = run_root / "launcher_progress.json"
    failures: list[dict[str, object]] = []
    active: dict[int, ActiveWorker] = {}

    overall = tqdm(
        total=len(all_tasks),
        initial=completed,
        desc="activation-v2 total",
        position=0,
        unit="job",
        dynamic_ncols=True,
        bar_format=(
            "{desc:<22.22} {percentage:3.0f}%|{bar:18}| "
            "{n_fmt}/{total_fmt} ETA {remaining}"
        ),
    )
    lanes = {
        gpu_id: tqdm(
            total=100,
            desc=f"physical GPU {gpu_id}",
            position=index + 1,
            unit="%",
            dynamic_ncols=True,
            bar_format="{desc:<22.22} {bar:18} {n:3.0f}% {postfix}",
        )
        for index, gpu_id in enumerate(gpu_ids)
    }

    def start(gpu_id: int, task: LaunchTask) -> None:
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        log_path = log_root / (
            f"gpu{gpu_id}_{stamp}_{task.analysis}_{task.model_key}_{task.condition}_"
            f"{task.checkpoint}_O{task.outer_fold}.log"
        )
        log_handle = log_path.open("a")
        shell = _shell_command(task, gpu_id, entrypoint, config.path, run_id)
        log_handle.write(f"# {task.label}\n# {shell}\n")
        log_handle.flush()
        process = subprocess.Popen(
            ["bash", "-lc", shell],
            cwd=repo_root,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            env={**os.environ, "ACTIVATION_RUN_ID": run_id},
        )
        active[gpu_id] = ActiveWorker(gpu_id, task, process, log_handle, log_path)
        lane = lanes[gpu_id]
        lane.n = 0
        lane.set_postfix_str(task.label, refresh=True)

    try:
        while pending or active:
            for gpu_id in gpu_ids:
                if gpu_id not in active and pending:
                    start(gpu_id, pending.popleft())
            for gpu_id, worker in list(active.items()):
                payload = _read_progress(worker.task, run_root)
                fraction, detail = _fraction_and_detail(payload)
                lane = lanes[gpu_id]
                lane.n = min(100.0, 100.0 * fraction)
                lane.set_postfix_str(f"{worker.task.label} | {detail}", refresh=True)
                return_code = worker.process.poll()
                if return_code is None:
                    continue
                worker.log_handle.close()
                if return_code == 0 and worker.task.complete(run_root, config):
                    completed += 1
                    overall.update(1)
                    lane.n = 100
                    lane.set_postfix_str(f"{worker.task.label} | complete", refresh=True)
                else:
                    failures.append(
                        {
                            "gpu_id": gpu_id,
                            "task": worker.task.label,
                            "return_code": return_code,
                            "log": str(worker.log_path),
                        }
                    )
                    lane.set_postfix_str(f"FAILED | {worker.log_path.name}", refresh=True)
                del active[gpu_id]
            _write_launcher_snapshot(
                snapshot_path,
                total=len(all_tasks),
                complete=completed,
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
        _write_launcher_snapshot(
            snapshot_path,
            total=len(all_tasks),
            complete=completed,
            queued=len(pending),
            active=active,
            failures=failures,
        )
        overall.close()
        for lane in lanes.values():
            lane.close()
    if failures:
        raise RuntimeError(
            f"{len(failures)} activation jobs failed; inspect {snapshot_path} and launcher logs"
        )
