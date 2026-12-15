"""Resumable simulate-fit-recover validation for the frozen model-v2."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import jax
import numpy as np
import pandas as pd
import typer
import yaml
from sklearn.metrics import adjusted_rand_score
from tqdm.auto import tqdm

from .alignment import controller_profiles, hungarian_profile_alignment
from .config import FrozenConfig, file_sha256, load_yaml
from .cv import CVSettings, run_nested_cv_cell
from .data import TrialDataset
from .fit import OptimizerSettings, fit_map, restart_basin_fraction
from .provenance import git_state, runtime_versions, verify_checksums, write_checksums
from .validation import generate_frozen_synthetic, synthetic_parameters


app = typer.Typer(no_args_is_help=True, help="Frozen model-v2 synthetic recovery.")


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        handle.write(json.dumps(payload, sort_keys=True) + "\n")


class RecoveryConfig:
    def __init__(self, path: Path, raw: dict[str, Any], frozen: FrozenConfig):
        self.path = path
        self.raw = raw
        self.frozen = frozen
        self.sha256 = file_sha256(path)

    @classmethod
    def load(cls, path: str | Path) -> "RecoveryConfig":
        config_path = Path(path).resolve()
        raw = load_yaml(config_path)
        if raw.get("schema_version") != 1 or raw.get("model_version") != "model-v2":
            raise ValueError("Recovery config must use schema 1 and model-v2")
        if int(raw.get("issue", 0)) != 6:
            raise ValueError("The frozen recovery experiment is registered to Issue #6")
        frozen_path = Path(raw["frozen_config"])
        if not frozen_path.is_absolute():
            frozen_path = config_path.parent / frozen_path
        frozen = FrozenConfig.load(frozen_path)
        state = raw["state_recovery"]
        delta = raw["delta_cvll_recovery"]
        if "$" in str(raw["output_root"]):
            raise ValueError("Set ARTIFACT_ROOT before loading the recovery config")
        frozen_validation = frozen.raw["synthetic_validation"]
        if state["signals"] != ["moderate", "strong"]:
            raise ValueError("State recovery signals must match the frozen generators")
        if int(state["replicates_per_cell"]) != int(
            frozen_validation["state_signal_generators"]["replicates_per_selected_k_and_signal"]
        ):
            raise ValueError("State recovery replicate count differs from the frozen contract")
        if list(state["k_values"]) != [1, 3, 4, 5, 6]:
            raise ValueError("State recovery K values must match the registered real-data selections")
        if list(raw["selected_k_provenance"]["distinct_full_model_k"]) != list(
            state["k_values"]
        ):
            raise ValueError("Selected-K provenance and state-recovery K values disagree")
        if state["candidate"] != "full":
            raise ValueError("State recovery must fit the full candidate")
        if int(state["starts"]) != int(frozen.optimization["outer_selected_refit_starts"]):
            raise ValueError("State recovery starts differ from the frozen refit contract")
        if int(state["maxiter"]) != int(frozen.optimization["maxiter"]):
            raise ValueError("State recovery maxiter differs from the frozen optimizer contract")
        if delta["signals"] != ["no_mbr", "strong_mbr"]:
            raise ValueError("Delta-CVLL signals must match the frozen generators")
        frozen_delta = frozen_validation["primary_delta_cvll_generators"]
        if int(delta["generating_k"]) != int(frozen_delta["k"]):
            raise ValueError("Delta-CVLL generating K differs from the frozen contract")
        if int(delta["replicates_per_signal"]) != int(frozen_delta["replicates"]):
            raise ValueError("Delta-CVLL replicate count differs from the frozen contract")
        if list(delta["k_candidates"]) != list(frozen.cross_validation["k_candidates"]):
            raise ValueError("Delta-CVLL K candidates differ from the frozen contract")
        if int(delta["inner_starts"]) != int(frozen.optimization["inner_routing_starts"]):
            raise ValueError("Delta-CVLL routing starts differ from the frozen contract")
        if int(delta["outer_starts"]) != int(frozen.optimization["outer_selected_refit_starts"]):
            raise ValueError("Delta-CVLL refit starts differ from the frozen contract")
        if int(delta["maxiter"]) != int(frozen.optimization["maxiter"]):
            raise ValueError("Delta-CVLL maxiter differs from the frozen optimizer contract")
        if int(delta["bootstrap_replicates"]) != int(
            frozen.raw["inference"]["bootstrap_replicates"]
        ):
            raise ValueError("Delta-CVLL bootstrap count differs from the frozen contract")
        if (
            delta["bootstrap_seed_rule"]
            != "frozen_bootstrap_seed_plus_replicate_modulo_2_32"
        ):
            raise ValueError("Unexpected Delta-CVLL bootstrap seed rule")
        return cls(config_path, raw, frozen)

    def run_directory(self, profile: str) -> Path:
        state = git_state(_repo_root())
        suffix = "" if profile == "full" else f"__smoke_{self.sha256[:7]}"
        return Path(self.raw["output_root"]) / f"{self.raw['run_slug']}_{state['short_commit']}{suffix}"


def _hardware_record() -> dict[str, Any]:
    return {
        "recorded_at_utc": _utc_now(),
        "hostname": platform.node(),
        "jax_backend": jax.default_backend(),
        "jax_devices": [str(device) for device in jax.devices()],
        "cuda_device_order": os.environ.get("CUDA_DEVICE_ORDER"),
        "physical_cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "process_visible_devices": [getattr(device, "id", None) for device in jax.devices()],
        "packages": runtime_versions(),
        "python": sys.version,
    }


def _verify_selected_k_provenance(config: RecoveryConfig) -> dict[str, Any]:
    registered = config.raw["selected_k_provenance"]
    artifact_root = Path(config.raw["output_root"]).parent
    source_root = artifact_root / registered["relative_root"]
    summaries = sorted(source_root.glob("*/nested_cv_summary.json"))
    if len(summaries) != 8:
        raise RuntimeError(f"Expected eight primary nested-CV summaries at {source_root}")
    digest = hashlib.sha256()
    selected: set[int] = set()
    for path in summaries:
        digest.update(path.relative_to(source_root).as_posix().encode())
        digest.update(path.read_bytes())
        payload = json.loads(path.read_text())
        selected.update(int(candidates["full"]) for candidates in payload["selected_k"].values())
    observed_hash = digest.hexdigest()
    observed_k = sorted(selected)
    if observed_hash != registered["nested_summary_combined_sha256"]:
        raise RuntimeError("Primary selected-K provenance checksum mismatch")
    if observed_k != list(registered["distinct_full_model_k"]):
        raise RuntimeError(
            f"Primary selected-K set mismatch: expected {registered['distinct_full_model_k']}, "
            f"observed {observed_k}"
        )
    return {
        "artifact_id": registered["artifact_id"],
        "source_root": str(source_root),
        "summary_count": len(summaries),
        "combined_sha256": observed_hash,
        "distinct_full_model_k": observed_k,
    }


def _verify_manifest(config: RecoveryConfig, run_directory: Path, profile: str) -> dict[str, Any]:
    manifest_path = run_directory / "run_manifest.json"
    if not manifest_path.exists():
        raise RuntimeError(f"Prepare the recovery run before execution: {manifest_path}")
    manifest = json.loads(manifest_path.read_text())
    state = git_state(_repo_root())
    expected = {
        "issue": 6,
        "profile": profile,
        "recovery_config_sha256": config.sha256,
        "frozen_config_sha256": config.frozen.sha256,
        "git_commit": state["commit"],
    }
    observed = {key: manifest.get(key) for key in expected}
    if observed != expected:
        raise RuntimeError(f"Recovery manifest mismatch: expected {expected}, observed {observed}")
    if profile == "full" and state["dirty"]:
        raise RuntimeError("Full recovery execution requires the prepared commit to remain clean")
    return manifest


@app.command("prepare")
def prepare(
    config_path: Path = typer.Argument(..., exists=True, readable=True),
    profile: str = typer.Option("full", help="full or smoke"),
) -> None:
    """Create and freeze a run manifest before any replicate starts."""

    if profile not in {"full", "smoke"}:
        raise typer.BadParameter("profile must be full or smoke")
    config = RecoveryConfig.load(config_path)
    state = git_state(_repo_root())
    if (
        profile == "full"
        and bool(config.raw["execution"]["require_clean_worktree_for_full"])
        and state["dirty"]
    ):
        raise RuntimeError("Full recovery runs require a clean committed worktree")
    output = config.run_directory(profile)
    manifest_path = output / "run_manifest.json"
    if manifest_path.exists():
        _verify_manifest(config, output, profile)
        typer.echo(str(output))
        return
    if output.exists() and any(output.iterdir()):
        raise RuntimeError(f"Refusing populated recovery directory without manifest: {output}")
    output.mkdir(parents=True, exist_ok=True)
    selected_k_provenance = _verify_selected_k_provenance(config)
    (output / "recovery_config.snapshot.yaml").write_bytes(config.path.read_bytes())
    (output / "frozen_config.snapshot.yaml").write_bytes(config.frozen.path.read_bytes())
    manifest = {
        "schema_version": 1,
        "model_version": "model-v2",
        "issue": 6,
        "artifact_id": config.raw["artifact_id"],
        "profile": profile,
        "status": "prepared",
        "created_at_utc": _utc_now(),
        "command": sys.argv,
        "recovery_config": str(config.path),
        "recovery_config_sha256": config.sha256,
        "frozen_config": str(config.frozen.path),
        "frozen_config_sha256": config.frozen.sha256,
        "git_commit": state["commit"],
        "git_short_commit": state["short_commit"],
        "hardware_at_prepare": _hardware_record(),
        "selected_k_provenance": selected_k_provenance,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    typer.echo(str(output))


def _synthetic_path(replicate_directory: Path) -> Path:
    return replicate_directory / "synthetic_dataset.npz"


def _save_or_load_synthetic(
    config: RecoveryConfig,
    replicate_directory: Path,
    *,
    signal: str,
    k: int,
    replicate: int,
) -> tuple[TrialDataset, np.ndarray, dict[str, np.ndarray]]:
    path = _synthetic_path(replicate_directory)
    if not path.exists():
        simulated = generate_frozen_synthetic(
            config.frozen, k=k, signal=signal, replicate=replicate
        )
        np.savez_compressed(
            path,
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
            signal=np.asarray(signal),
            k=np.asarray(k),
            replicate=np.asarray(replicate),
            frozen_config_sha256=np.asarray(config.frozen.sha256),
        )
    payload = np.load(path)
    if (
        str(payload["signal"]) != signal
        or int(payload["k"]) != k
        or int(payload["replicate"]) != replicate
        or str(payload["frozen_config_sha256"]) != config.frozen.sha256
    ):
        raise RuntimeError(f"Synthetic dataset metadata mismatch: {path}")
    dataset = TrialDataset(
        model="synthetic-model-v2",
        condition=signal,
        global_session_index=np.asarray(payload["global_session_index"], dtype=np.int64),
        environment_seed=np.asarray(payload["environment_seeds"], dtype=np.int64),
        a1=np.asarray(payload["a1"], dtype=np.int8),
        s2=np.asarray(payload["s2"], dtype=np.int8),
        a2=np.asarray(payload["a2"], dtype=np.int8),
        reward=np.asarray(payload["reward"], dtype=np.int8),
        d1=np.asarray(payload["d1"], dtype=np.int8),
        d2=np.asarray(payload["d2"], dtype=np.int8),
        transition_common=np.asarray(payload["transition_common"], dtype=bool),
        source_path=str(path),
        source_sha256=_sha256(path),
    )
    seeds = {
        name: np.asarray(payload[name], dtype=np.uint32)
        for name in ("environment_seeds", "latent_seeds", "option_order_seeds", "choice_seeds")
    }
    return dataset, np.asarray(payload["latent_state"], dtype=np.int64), seeds


def _optimizer(config: RecoveryConfig, maxiter: int) -> OptimizerSettings:
    frozen = config.frozen.optimization
    return OptimizerSettings(
        method=str(frozen["method"]),
        maxiter=maxiter,
        ftol=float(frozen["ftol"]),
        gtol=float(frozen["gtol"]),
        maxls=int(frozen["maxls"]),
        valid_gradient_infinity_norm_max=float(frozen["valid_gradient_infinity_norm_max"]),
    )


def _state_fit_seeds(config: RecoveryConfig, dataset: TrialDataset, k: int, starts: int) -> list[int]:
    return [
        config.frozen.derive_seed(
            purpose="outer_refit_start",
            model=dataset.model,
            condition=dataset.condition,
            candidate="full",
            outer="NA",
            inner="NA",
            k=k,
            index=index,
        )
        for index in range(1, starts)
    ]


def _aligned_state_recovery(
    *,
    true_profiles: np.ndarray,
    estimated_profiles: np.ndarray,
    true_path: np.ndarray,
    estimated_path: np.ndarray,
    estimated_smoothed: np.ndarray,
    true_transition: np.ndarray,
    estimated_transition: np.ndarray,
) -> dict[str, Any]:
    k = len(true_profiles)
    permutation, cosine = hungarian_profile_alignment(true_profiles, estimated_profiles)
    aligned_profiles = estimated_profiles[permutation]
    inverse = np.empty_like(permutation)
    inverse[permutation] = np.arange(k)
    aligned_path = inverse[np.asarray(estimated_path, dtype=np.int64)]
    ari = float(adjusted_rand_score(true_path.ravel(), aligned_path.ravel())) if k > 1 else None
    true_occupancy = np.bincount(true_path.ravel(), minlength=k).astype(float)
    true_occupancy /= true_occupancy.sum()
    estimated_occupancy = np.asarray(estimated_smoothed, dtype=float).mean(axis=(0, 1))
    aligned_occupancy = estimated_occupancy[permutation]
    aligned_diagonal = np.diag(estimated_transition)[permutation]
    true_diagonal = np.diag(true_transition)
    return {
        "permutation": permutation,
        "cosine": cosine,
        "aligned_profiles": aligned_profiles,
        "ari": ari,
        "true_occupancy": true_occupancy,
        "aligned_occupancy": aligned_occupancy,
        "true_diagonal": true_diagonal,
        "aligned_diagonal": aligned_diagonal,
    }


def _run_state_replicate(
    config: RecoveryConfig,
    directory: Path,
    *,
    signal: str,
    k: int,
    replicate: int,
    starts: int,
    maxiter: int,
    progress: tqdm,
) -> dict[str, Any]:
    dataset, true_path, seeds = _save_or_load_synthetic(
        config, directory, signal=signal, k=k, replicate=replicate
    )

    def report(record) -> None:
        progress.set_postfix_str(
            f"{signal} K{k} r{replicate:03d} restart {record.index + 1}/{starts}"
        )

    fit_directory = directory / "fit"
    marker = fit_directory / "_SUCCESS"
    if marker.exists():
        from .fit import FitResult

        fit = FitResult.load(fit_directory)
        if (
            fit.input_sha256 != dataset.source_sha256
            or fit.k != k
            or fit.candidate != "full"
            or fit.environment_seeds != dataset.environment_seed.tolist()
        ):
            raise RuntimeError(f"Incompatible state-recovery fit resume: {fit_directory}")
    else:
        fit = fit_map(
            dataset,
            k=k,
            candidate="full",
            seeds=_state_fit_seeds(config, dataset, k, starts),
            n_starts=starts,
            settings=_optimizer(config, maxiter),
            progress_callback=report,
        )
        fit.save(fit_directory)
        marker.write_text("complete\n")

    true_params = synthetic_parameters(config.frozen, k=k, signal=signal)
    true_profiles = np.stack(
        [np.asarray(true_params[field]) for field in ("beta_mbr", "beta_mfr", "beta_mbc", "beta_mfc")],
        axis=1,
    )
    estimated_profiles = controller_profiles(fit)
    inferred = fit.infer(dataset)
    estimated_transition = np.asarray(
        fit.layout.constrained_numpy(fit.vector)["transition"], dtype=float
    )
    true_transition = np.asarray(true_params["transition"], dtype=float)
    recovery = _aligned_state_recovery(
        true_profiles=true_profiles,
        estimated_profiles=estimated_profiles,
        true_path=true_path,
        estimated_path=np.asarray(inferred["viterbi"], dtype=np.int64),
        estimated_smoothed=np.asarray(inferred["smoothed"], dtype=float),
        true_transition=true_transition,
        estimated_transition=estimated_transition,
    )
    permutation = recovery["permutation"]
    cosine = recovery["cosine"]
    aligned_profiles = recovery["aligned_profiles"]
    true_occupancy = recovery["true_occupancy"]
    aligned_occupancy = recovery["aligned_occupancy"]
    true_diagonal = recovery["true_diagonal"]
    aligned_diagonal = recovery["aligned_diagonal"]
    controller_rows = []
    for state in range(k):
        for controller_index, controller in enumerate(("mbr", "mfr", "mbc", "mfc")):
            controller_rows.append(
                {
                    "signal": signal,
                    "k": k,
                    "replicate": replicate,
                    "true_state": state,
                    "controller": controller,
                    "true_coefficient": float(true_profiles[state, controller_index]),
                    "recovered_coefficient": float(aligned_profiles[state, controller_index]),
                    "absolute_error": float(
                        abs(aligned_profiles[state, controller_index] - true_profiles[state, controller_index])
                    ),
                    "matched_profile_cosine": float(cosine[state]),
                }
            )
    pd.DataFrame(controller_rows).to_csv(directory / "controller_recovery.csv", index=False)
    state_rows = pd.DataFrame(
        {
            "signal": signal,
            "k": k,
            "replicate": replicate,
            "true_state": np.arange(k),
            "matched_optimizer_state": permutation,
            "true_occupancy": true_occupancy,
            "recovered_occupancy": aligned_occupancy,
            "true_self_transition": true_diagonal,
            "recovered_self_transition": aligned_diagonal,
            "matched_profile_cosine": cosine,
        }
    )
    state_rows.to_csv(directory / "state_recovery.csv", index=False)
    summary = {
        "experiment": "state_recovery",
        "signal": signal,
        "k": k,
        "replicate": replicate,
        "valid": True,
        "n_sessions": dataset.n_sessions,
        "n_trials": dataset.n_sessions * dataset.n_trials,
        "input_sha256": dataset.source_sha256,
        "frozen_config_sha256": config.frozen.sha256,
        "controller_coefficient_mae": float(np.mean(np.abs(aligned_profiles - true_profiles))),
        "minimum_matched_profile_cosine": float(np.min(cosine)),
        "state_ari": recovery["ari"],
        "occupancy_mae": float(np.mean(np.abs(aligned_occupancy - true_occupancy))),
        "self_transition_mae": float(np.mean(np.abs(aligned_diagonal - true_diagonal))),
        "restart_basin_fraction": restart_basin_fraction(fit),
        "restart_count": len(fit.restarts),
        "invalid_restart_count": sum(not record.valid for record in fit.restarts),
        "rng_stream_first_seeds": {name: int(values[0]) for name, values in seeds.items()},
        "completed_at_utc": _utc_now(),
    }
    (directory / "replicate_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
    return summary


def _bootstrap_delta(
    frame: pd.DataFrame, *, replicates: int, seed: int
) -> tuple[float, float, float]:
    ordered = frame.sort_values(["global_session_index", "environment_seed"])
    numerator = ordered["delta_stage1_ll_mbr"].to_numpy(float)
    denominator = ordered["n_trials"].to_numpy(float)
    if len(ordered) != 50:
        raise ValueError("Delta-CVLL recovery requires exactly 50 session clusters")
    estimate = float(numerator.sum() / denominator.sum())
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(ordered), size=(replicates, len(ordered)))
    bootstrap = numerator[draws].sum(axis=1) / denominator[draws].sum(axis=1)
    low, high = np.quantile(bootstrap, [0.025, 0.975])
    return estimate, float(low), float(high)


def _run_delta_replicate(
    config: RecoveryConfig,
    directory: Path,
    *,
    signal: str,
    replicate: int,
    settings: CVSettings,
    bootstrap_replicates: int,
    progress: tqdm,
) -> dict[str, Any]:
    k = int(config.raw["delta_cvll_recovery"]["generating_k"])
    dataset, _true_path, seeds = _save_or_load_synthetic(
        config, directory, signal=signal, k=k, replicate=replicate
    )

    def report(event: dict[str, Any]) -> None:
        phase = str(event.get("phase", "fit"))
        outer = event.get("outer", "?")
        candidate = event.get("candidate", "?")
        kval = event.get("k", "?")
        restart = event.get("restart_index")
        restart_text = "resume" if restart is None else f"R{int(restart) + 1}"
        progress.set_postfix_str(
            f"{signal} r{replicate:03d} O{outer} {candidate} K{kval} {phase} {restart_text}"
        )

    cv_directory = directory / "nested_cv"
    nested = run_nested_cv_cell(
        dataset,
        frozen=config.frozen,
        output_dir=cv_directory,
        settings=settings,
        resume=True,
        progress_callback=report,
    )
    sessions = pd.read_csv(cv_directory / "session_delta_cvll_mbr.csv")
    bootstrap_seed = (
        int(config.frozen.raw["randomness"]["bootstrap_seed"]) + replicate
    ) % (2**32)
    estimate, low, high = _bootstrap_delta(
        sessions, replicates=bootstrap_replicates, seed=bootstrap_seed
    )
    summary = {
        "experiment": "delta_cvll_recovery",
        "signal": signal,
        "generating_k": k,
        "replicate": replicate,
        "valid": True,
        "n_sessions": dataset.n_sessions,
        "n_trials": dataset.n_sessions * dataset.n_trials,
        "input_sha256": dataset.source_sha256,
        "frozen_config_sha256": config.frozen.sha256,
        "delta_cvll_mbr_per_trial": estimate,
        "ci_low": low,
        "ci_high": high,
        "positive_detection": bool(low > 0.0),
        "bootstrap_replicates": bootstrap_replicates,
        "bootstrap_seed": bootstrap_seed,
        "full_selected_k": nested["selected_k"],
        "restart_count": int(nested["restart_count"]),
        "invalid_restart_count": int(nested["invalid_restart_count"]),
        "rng_stream_first_seeds": {name: int(values[0]) for name, values in seeds.items()},
        "completed_at_utc": _utc_now(),
    }
    (directory / "replicate_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
    return summary


def _jobs(config: RecoveryConfig, phase: str, profile: str) -> list[dict[str, Any]]:
    if profile == "smoke":
        if phase == "state":
            item = config.raw["smoke"]["state"]
            return [{"signal": item["signal"], "k": int(item["k"]), "replicate": int(item["replicate"])}]
        item = config.raw["smoke"]["delta_cvll"]
        return [{"signal": item["signal"], "replicate": int(item["replicate"])}]
    if phase == "state":
        state = config.raw["state_recovery"]
        return [
            {"signal": signal, "k": int(k), "replicate": replicate}
            for signal in state["signals"]
            for k in state["k_values"]
            for replicate in range(int(state["replicates_per_cell"]))
        ]
    delta = config.raw["delta_cvll_recovery"]
    return [
        {"signal": signal, "replicate": replicate}
        for signal in delta["signals"]
        for replicate in range(int(delta["replicates_per_signal"]))
    ]


@app.command("run")
def run(
    config_path: Path = typer.Argument(..., exists=True, readable=True),
    phase: str = typer.Option(..., help="state or delta"),
    profile: str = typer.Option("full", help="full or smoke"),
    shard_index: int = typer.Option(0, min=0),
    shard_count: int = typer.Option(1, min=1),
    retry_failed: bool = typer.Option(False),
) -> None:
    """Run one stable recovery shard; repeat with the same command to resume."""

    if phase not in {"state", "delta"} or profile not in {"full", "smoke"}:
        raise typer.BadParameter("phase must be state/delta and profile must be full/smoke")
    if shard_index >= shard_count:
        raise typer.BadParameter("shard-index must be less than shard-count")
    config = RecoveryConfig.load(config_path)
    run_directory = config.run_directory(profile)
    _verify_manifest(config, run_directory, profile)
    hardware = _hardware_record()
    if hardware["jax_backend"] == "gpu" and (
        hardware["cuda_device_order"] != "PCI_BUS_ID"
        or not hardware["physical_cuda_visible_devices"]
    ):
        raise RuntimeError(
            "GPU recovery requires CUDA_DEVICE_ORDER=PCI_BUS_ID and explicit CUDA_VISIBLE_DEVICES"
        )
    worker_record = {
        "phase": phase,
        "profile": profile,
        "shard_index": shard_index,
        "shard_count": shard_count,
        "command": sys.argv,
        "started_at_utc": _utc_now(),
        "hardware": hardware,
    }
    workers = run_directory / "workers"
    workers.mkdir(exist_ok=True)
    (workers / f"{phase}_shard_{shard_index:02d}_of_{shard_count:02d}.json").write_text(
        json.dumps(worker_record, indent=2, sort_keys=True) + "\n"
    )

    all_jobs = _jobs(config, phase, profile)
    jobs = [job for index, job in enumerate(all_jobs) if index % shard_count == shard_index]
    completed = failed = skipped = 0
    bar = tqdm(jobs, desc=f"recovery {phase} shard {shard_index + 1}/{shard_count}", unit="rep", dynamic_ncols=True)
    for job in bar:
        if phase == "state":
            directory = (
                run_directory
                / "state_recovery"
                / str(job["signal"])
                / f"K{int(job['k'])}"
                / f"replicate_{int(job['replicate']):03d}"
            )
        else:
            directory = (
                run_directory
                / "delta_cvll_recovery"
                / str(job["signal"])
                / f"replicate_{int(job['replicate']):03d}"
            )
        directory.mkdir(parents=True, exist_ok=True)
        if (directory / "_SUCCESS").exists():
            verify_checksums(directory)
            completed += 1
            continue
        if (directory / "_FAILED").exists() and not retry_failed:
            skipped += 1
            continue
        if retry_failed:
            (directory / "_FAILED").unlink(missing_ok=True)
        started = time.monotonic()
        _append_jsonl(
            directory / "attempts.jsonl",
            {"event": "start", "time_utc": _utc_now(), "job": job, "hardware": _hardware_record()},
        )
        try:
            if phase == "state":
                section = config.raw["smoke"]["state"] if profile == "smoke" else config.raw["state_recovery"]
                _run_state_replicate(
                    config,
                    directory,
                    signal=str(job["signal"]),
                    k=int(job["k"]),
                    replicate=int(job["replicate"]),
                    starts=int(section["starts"]),
                    maxiter=int(section["maxiter"]),
                    progress=bar,
                )
            else:
                section = config.raw["smoke"]["delta_cvll"] if profile == "smoke" else config.raw["delta_cvll_recovery"]
                settings = CVSettings(
                    k_candidates=tuple(int(k) for k in section["k_candidates"]),
                    inner_starts=int(section["inner_starts"]),
                    outer_starts=int(section["outer_starts"]),
                    maxiter=int(section["maxiter"]),
                    paper_eligible=profile == "full",
                )
                _run_delta_replicate(
                    config,
                    directory,
                    signal=str(job["signal"]),
                    replicate=int(job["replicate"]),
                    settings=settings,
                    bootstrap_replicates=int(section["bootstrap_replicates"]),
                    progress=bar,
                )
            completed += 1
            _append_jsonl(
                directory / "attempts.jsonl",
                {"event": "success", "time_utc": _utc_now(), "elapsed_seconds": time.monotonic() - started},
            )
            write_checksums(directory)
            (directory / "_SUCCESS").write_text("complete\n")
        except Exception as exc:
            failed += 1
            _append_jsonl(
                directory / "attempts.jsonl",
                {
                    "event": "failure",
                    "time_utc": _utc_now(),
                    "elapsed_seconds": time.monotonic() - started,
                    "exception_type": type(exc).__name__,
                    "message": str(exc),
                },
            )
            (directory / "_FAILED").write_text(f"{type(exc).__name__}: {exc}\n")
            if not bool(config.raw["execution"]["continue_after_failed_replicate"]):
                raise
    summary = {
        **worker_record,
        "finished_at_utc": _utc_now(),
        "assigned_jobs": len(jobs),
        "completed_or_resumed": completed,
        "failed": failed,
        "skipped_failed": skipped,
    }
    (workers / f"{phase}_shard_{shard_index:02d}_of_{shard_count:02d}_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
    typer.echo(json.dumps(summary, indent=2, sort_keys=True))


@app.command("summarize")
def summarize(
    config_path: Path = typer.Argument(..., exists=True, readable=True),
    profile: str = typer.Option("full", help="full or smoke"),
) -> None:
    """Aggregate completed and failed replicates without refitting."""

    config = RecoveryConfig.load(config_path)
    root = config.run_directory(profile)
    _verify_manifest(config, root, profile)
    summary_directory = root / "summary"
    if (summary_directory / "_SUCCESS").exists():
        verify_checksums(summary_directory)
        typer.echo((summary_directory / "validation_summary.json").read_text())
        return
    state_rows = [json.loads(path.read_text()) for path in root.glob("state_recovery/*/K*/replicate_*/replicate_summary.json")]
    delta_rows = [json.loads(path.read_text()) for path in root.glob("delta_cvll_recovery/*/replicate_*/replicate_summary.json")]
    state_frame = pd.DataFrame(state_rows)
    delta_frame = pd.DataFrame(delta_rows)
    expected_state = len(_jobs(config, "state", profile))
    expected_delta = len(_jobs(config, "delta", profile))
    failed_state = len(list(root.glob("state_recovery/*/K*/replicate_*/_FAILED")))
    failed_delta = len(list(root.glob("delta_cvll_recovery/*/replicate_*/_FAILED")))
    if len(state_rows) + failed_state < expected_state or len(delta_rows) + failed_delta < expected_delta:
        raise RuntimeError(
            "Recovery run is incomplete: "
            f"state terminal {len(state_rows) + failed_state}/{expected_state}, "
            f"delta terminal {len(delta_rows) + failed_delta}/{expected_delta}"
        )
    summary_directory.mkdir(exist_ok=True)
    state_frame.to_csv(summary_directory / "state_recovery_replicates.csv", index=False)
    delta_frame.to_csv(summary_directory / "delta_cvll_recovery_replicates.csv", index=False)

    acceptance = config.frozen.raw["synthetic_validation"]["acceptance"]
    state_groups = []
    if not state_frame.empty:
        for (signal, k), group in state_frame.groupby(["signal", "k"]):
            expected = 1 if profile == "smoke" else int(config.raw["state_recovery"]["replicates_per_cell"])
            row = {
                "signal": signal,
                "k": int(k),
                "valid_replicates": int(len(group)),
                "expected_replicates": expected,
                "valid_fraction": float(len(group) / expected),
                "mean_controller_coefficient_mae": float(group["controller_coefficient_mae"].mean()),
                "mean_occupancy_mae": float(group["occupancy_mae"].mean()),
                "mean_self_transition_mae": float(group["self_transition_mae"].mean()),
                "mean_state_ari": None if int(k) == 1 else float(group["state_ari"].mean()),
            }
            row["passes_frozen_state_gate"] = bool(
                profile == "full"
                and row["valid_fraction"] >= float(acceptance["minimum_valid_replicate_fraction"])
                and (int(k) == 1 or row["mean_state_ari"] >= float(acceptance["state_ari_min"]))
                and row["mean_occupancy_mae"] <= float(acceptance["occupancy_mae_max"])
                and row["mean_self_transition_mae"] <= float(acceptance["self_transition_mae_max"])
            )
            state_groups.append(row)
    pd.DataFrame(state_groups).to_csv(summary_directory / "state_recovery_by_generator.csv", index=False)

    delta_groups = []
    if not delta_frame.empty:
        for signal, group in delta_frame.groupby("signal"):
            expected = 1 if profile == "smoke" else int(config.raw["delta_cvll_recovery"]["replicates_per_signal"])
            detection_rate = float(group["positive_detection"].mean())
            row = {
                "signal": signal,
                "valid_replicates": int(len(group)),
                "expected_replicates": expected,
                "valid_fraction": float(len(group) / expected),
                "positive_detection_rate": detection_rate,
                "mean_delta_cvll_mbr_per_trial": float(group["delta_cvll_mbr_per_trial"].mean()),
            }
            if signal == "no_mbr":
                row["passes_frozen_rate_gate"] = bool(
                    profile == "full"
                    and row["valid_fraction"] >= float(acceptance["minimum_valid_replicate_fraction"])
                    and detection_rate <= float(acceptance["no_mbr_false_positive_rate_max"])
                )
            else:
                row["passes_frozen_rate_gate"] = bool(
                    profile == "full"
                    and row["valid_fraction"] >= float(acceptance["minimum_valid_replicate_fraction"])
                    and detection_rate >= float(acceptance["strong_mbr_positive_detection_rate_min"])
                )
            delta_groups.append(row)
    pd.DataFrame(delta_groups).to_csv(summary_directory / "delta_cvll_recovery_by_generator.csv", index=False)

    failure_count = failed_state + failed_delta
    payload = {
        "profile": profile,
        "state_completed": len(state_rows),
        "delta_completed": len(delta_rows),
        "failed_replicates": failure_count,
        "state_groups": state_groups,
        "delta_groups": delta_groups,
        "generated_at_utc": _utc_now(),
    }
    (summary_directory / "validation_summary.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n"
    )
    write_checksums(summary_directory)
    (summary_directory / "_SUCCESS").write_text("complete\n")
    typer.echo(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    app()
