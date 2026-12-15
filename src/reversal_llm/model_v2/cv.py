"""Frozen nested session-held-out topology for model-v2."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from scipy.special import expit

from .alignment import session_state_summaries
from .config import FrozenConfig
from .data import TrialDataset
from .fit import FitResult, OptimizerSettings, RestartRecord, fit_map
from .parameters import Candidate


@dataclass(frozen=True)
class CVSettings:
    k_candidates: tuple[int, ...]
    inner_starts: int
    outer_starts: int
    maxiter: int
    paper_eligible: bool


def outer_fold_ids(global_session_indices: np.ndarray) -> np.ndarray:
    return np.asarray(global_session_indices, dtype=np.int64) % 5


def inner_fold_ids(global_session_indices: np.ndarray) -> np.ndarray:
    order = np.argsort(np.asarray(global_session_indices, dtype=np.int64))
    folds = np.empty(len(order), dtype=np.int8)
    folds[order] = np.arange(len(order), dtype=np.int64) % 4
    return folds


def _seeds(
    frozen: FrozenConfig,
    *,
    purpose: str,
    dataset: TrialDataset,
    candidate: str,
    outer: int,
    inner: int | str,
    k: int,
    n_starts: int,
) -> list[int]:
    return [
        frozen.derive_seed(
            purpose=purpose,
            model=dataset.model,
            condition=dataset.condition,
            candidate=candidate,
            outer=outer,
            inner=inner,
            k=k,
            index=index,
        )
        for index in range(1, n_starts)
    ]


def _fit_or_resume(
    directory: Path,
    dataset: TrialDataset,
    *,
    frozen: FrozenConfig,
    purpose: str,
    candidate: str,
    outer: int,
    inner: int | str,
    k: int,
    n_starts: int,
    optimizer: OptimizerSettings,
    resume: bool,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> FitResult:
    marker = directory / "_SUCCESS"
    if resume and marker.exists():
        result = FitResult.load(directory)
        expected_sessions = [int(value) for value in dataset.global_session_index]
        expected_seeds = [int(value) for value in dataset.environment_seed]
        if (
            result.k != k
            or result.candidate != candidate
            or result.model != dataset.model
            or result.condition != dataset.condition
            or result.input_sha256 != dataset.source_sha256
            or result.global_session_indices != expected_sessions
            or result.environment_seeds != expected_seeds
        ):
            raise RuntimeError(f"Refusing incompatible model-v2 fit resume at {directory}")
        if progress_callback is not None:
            progress_callback(
                {
                    "advance": n_starts,
                    "outer": outer,
                    "candidate": candidate,
                    "k": k,
                    "phase": "inner" if inner != "NA" else "outer_refit",
                    "inner": inner,
                    "restart_index": None,
                    "n_starts": n_starts,
                    "status": "resumed",
                }
            )
        return result
    if progress_callback is not None:
        progress_callback(
            {
                "advance": 0,
                "outer": outer,
                "candidate": candidate,
                "k": k,
                "phase": "inner" if inner != "NA" else "outer_refit",
                "inner": inner,
                "restart_index": None,
                "n_starts": n_starts,
                "status": "starting",
            }
        )

    def report_restart(record: RestartRecord) -> None:
        if progress_callback is not None:
            progress_callback(
                {
                    "advance": 1,
                    "outer": outer,
                    "candidate": candidate,
                    "k": k,
                    "phase": "inner" if inner != "NA" else "outer_refit",
                    "inner": inner,
                    "restart_index": record.index,
                    "n_starts": n_starts,
                    "status": "valid" if record.valid else "invalid",
                }
            )

    result = fit_map(
        dataset,
        k=k,
        candidate=candidate,
        seeds=_seeds(
            frozen,
            purpose=purpose,
            dataset=dataset,
            candidate=candidate,
            outer=outer,
            inner=inner,
            k=k,
            n_starts=n_starts,
        ),
        n_starts=n_starts,
        settings=optimizer,
        progress_callback=report_restart,
    )
    result.save(directory)
    marker.write_text("complete\n")
    return result


def _target_payload(result: FitResult, dataset: TrialDataset) -> dict[str, np.ndarray]:
    inferred = result.infer(dataset)
    params = result.layout.constrained_numpy(result.vector)
    weights = np.stack(
        (
            np.asarray(params["beta_mbr"]),
            np.asarray(params["beta_mfr"]),
            np.asarray(params["beta_mbc"]),
            np.asarray(params["beta_mfc"]),
        ),
        axis=1,
    )
    predictive = np.asarray(inferred["predictive"])
    advice = np.asarray(inferred["advice1"])
    effective = np.einsum("stk,kc,stc->stc", predictive, weights, advice)
    probability1 = np.sum(predictive * expit(np.asarray(inferred["logits1"])), axis=2)
    probability2 = expit(np.asarray(inferred["logits2"]))
    sessions, trials = dataset.a1.shape
    return {
        "global_session_index": np.repeat(dataset.global_session_index[:, None], trials, axis=1),
        "environment_seed": np.repeat(dataset.environment_seed[:, None], trials, axis=1),
        "round": np.broadcast_to(np.arange(1, trials + 1), (sessions, trials)),
        "a1": dataset.a1,
        "s2": dataset.s2,
        "a2": dataset.a2,
        "reward": dataset.reward,
        "d1": dataset.d1,
        "d2": dataset.d2,
        "advice1_scaled": advice,
        "advice2": np.asarray(inferred["advice2"]),
        "effective_contribution1": effective,
        "q2_prechoice": np.asarray(inferred["q2"]),
        "predictive_state_probability": predictive,
        "smoothed_state_probability": np.asarray(inferred["smoothed"]),
        "viterbi_state": np.asarray(inferred["viterbi"]),
        "stage1_choice_probability_positive": probability1,
        "stage2_choice_probability_positive": probability2,
        "stage1_log_likelihood_increment": np.asarray(inferred["increments"]),
        "stage2_log_likelihood_increment": np.asarray(inferred["logp2"]),
        "canonical_mapping_code": np.asarray(inferred["mapping"]),
    }


def _save_payload(path: Path, payload: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **payload)


def _activation_payload_without_state(payload: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    forbidden = {"predictive_state_probability", "smoothed_state_probability", "viterbi_state"}
    return {key: value for key, value in payload.items() if key not in forbidden}


def _raw_state_payload(payload: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    retained = {
        "global_session_index",
        "environment_seed",
        "round",
        "predictive_state_probability",
        "smoothed_state_probability",
        "viterbi_state",
    }
    return {key: value for key, value in payload.items() if key in retained}


def run_nested_cv_cell(
    dataset: TrialDataset,
    *,
    frozen: FrozenConfig,
    output_dir: str | Path,
    settings: CVSettings,
    resume: bool = True,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Run all five outer folds, with independent full/no-MBr inner K selection."""

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    outer_ids = outer_fold_ids(dataset.global_session_index)
    optimizer = OptimizerSettings(
        method=str(frozen.optimization["method"]),
        maxiter=settings.maxiter,
        ftol=float(frozen.optimization["ftol"]),
        gtol=float(frozen.optimization["gtol"]),
        maxls=int(frozen.optimization["maxls"]),
        valid_gradient_infinity_norm_max=float(
            frozen.optimization["valid_gradient_infinity_norm_max"]
        ),
    )
    inner_rows: list[dict[str, Any]] = []
    outer_rows: list[dict[str, Any]] = []
    session_rows: list[dict[str, Any]] = []
    magnitude_rows: list[dict[str, Any]] = []
    raw_state_rows: list[dict[str, Any]] = []
    selected: dict[int, dict[str, int]] = {}

    for outer in range(5):
        train_indices = np.flatnonzero(outer_ids != outer)
        test_indices = np.flatnonzero(outer_ids == outer)
        outer_train = dataset.subset(train_indices)
        outer_test = dataset.subset(test_indices)
        inner_ids = inner_fold_ids(outer_train.global_session_index)
        selected[outer] = {}
        for candidate in (Candidate.FULL.value, Candidate.NO_MBR.value):
            candidate_scores: dict[int, float] = {}
            for k in settings.k_candidates:
                fold_scores: list[float] = []
                for inner in range(4):
                    inner_train = outer_train.subset(np.flatnonzero(inner_ids != inner))
                    inner_test = outer_train.subset(np.flatnonzero(inner_ids == inner))
                    fit_dir = output / f"outer_{outer}" / candidate / f"K{k}" / f"inner_{inner}"
                    fit = _fit_or_resume(
                        fit_dir,
                        inner_train,
                        frozen=frozen,
                        purpose="inner_routing_start",
                        candidate=candidate,
                        outer=outer,
                        inner=inner,
                        k=k,
                        n_starts=settings.inner_starts,
                        optimizer=optimizer,
                        resume=resume,
                        progress_callback=progress_callback,
                    )
                    score = fit.score(inner_test)
                    per_trial = float(score["stage1_log_likelihood"]) / (
                        inner_test.n_sessions * inner_test.n_trials
                    )
                    fold_scores.append(per_trial)
                    inner_rows.append(
                        {
                            "outer_fold": outer,
                            "candidate": candidate,
                            "k": k,
                            "inner_fold": inner,
                            "stage1_ll_per_trial": per_trial,
                            "stage2_ll_per_trial": float(score["stage2_log_likelihood"])
                            / (inner_test.n_sessions * inner_test.n_trials),
                            "joint_ll_per_trial": float(score["joint_log_likelihood"])
                            / (inner_test.n_sessions * inner_test.n_trials),
                            "n_test_sessions": inner_test.n_sessions,
                        }
                    )
                candidate_scores[k] = float(np.mean(fold_scores))
            best_score = max(candidate_scores.values())
            tolerance = float(frozen.cross_validation["selection_tolerance_nats_per_trial"])
            selected_k = min(
                k for k, score in candidate_scores.items() if best_score - score <= tolerance
            )
            selected[outer][candidate] = selected_k

            final_dir = output / f"outer_{outer}" / candidate / f"K{selected_k}" / "outer_refit"
            final_fit = _fit_or_resume(
                final_dir,
                outer_train,
                frozen=frozen,
                purpose="outer_refit_start",
                candidate=candidate,
                outer=outer,
                inner="NA",
                k=selected_k,
                n_starts=settings.outer_starts,
                optimizer=optimizer,
                resume=resume,
                progress_callback=progress_callback,
            )
            test_score = final_fit.score(outer_test)
            outer_rows.append(
                {
                    "outer_fold": outer,
                    "candidate": candidate,
                    "selected_k": selected_k,
                    "stage1_ll": float(test_score["stage1_log_likelihood"]),
                    "stage2_ll": float(test_score["stage2_log_likelihood"]),
                    "joint_ll": float(test_score["joint_log_likelihood"]),
                    "stage1_ll_per_trial": float(test_score["stage1_log_likelihood"])
                    / (outer_test.n_sessions * outer_test.n_trials),
                    "n_test_sessions": outer_test.n_sessions,
                    "n_test_trials": outer_test.n_sessions * outer_test.n_trials,
                }
            )
            per_session_s1 = np.asarray(test_score["session_stage1"])
            per_session_s2 = np.asarray(test_score["session_stage2"])
            for index, global_index in enumerate(outer_test.global_session_index):
                session_rows.append(
                    {
                        "model": dataset.model,
                        "condition": dataset.condition,
                        "global_session_index": int(global_index),
                        "environment_seed": int(outer_test.environment_seed[index]),
                        "outer_fold": outer,
                        "candidate": candidate,
                        "selected_k": selected_k,
                        "stage1_ll": float(per_session_s1[index]),
                        "stage2_ll": float(per_session_s2[index]),
                        "joint_ll": float(per_session_s1[index] + per_session_s2[index]),
                        "n_trials": outer_test.n_trials,
                    }
                )
            if candidate == Candidate.FULL.value:
                train_payload = _target_payload(final_fit, outer_train)
                test_payload = _target_payload(final_fit, outer_test)
                _save_payload(
                    final_dir / "activation_targets_train.npz",
                    _activation_payload_without_state(train_payload),
                )
                _save_payload(
                    final_dir / "activation_targets_test.npz",
                    _activation_payload_without_state(test_payload),
                )
                _save_payload(
                    final_dir / "raw_state_diagnostics_train__not_paper_facing.npz",
                    _raw_state_payload(train_payload),
                )
                _save_payload(
                    final_dir / "raw_state_diagnostics_test__not_paper_facing.npz",
                    _raw_state_payload(test_payload),
                )
                contribution = np.asarray(test_payload["effective_contribution1"])
                for index, global_index in enumerate(outer_test.global_session_index):
                    row = {
                        "model": dataset.model,
                        "condition": dataset.condition,
                        "global_session_index": int(global_index),
                        "environment_seed": int(outer_test.environment_seed[index]),
                        "outer_fold": outer,
                        "selected_k": selected_k,
                    }
                    for controller_index, controller in enumerate(("mbr", "mfr", "mbc", "mfc")):
                        row[f"effective_{controller}_mean_abs_logit"] = float(
                            np.mean(np.abs(contribution[index, :, controller_index]))
                        )
                        row[f"effective_{controller}_mean_signed_logit"] = float(
                            np.mean(contribution[index, :, controller_index])
                        )
                    magnitude_rows.append(row)
                occupancy, dwell = session_state_summaries(
                    np.asarray(test_payload["smoothed_state_probability"]),
                    np.asarray(test_payload["viterbi_state"]),
                )
                for index, global_index in enumerate(outer_test.global_session_index):
                    for raw_state in range(selected_k):
                        raw_state_rows.append(
                            {
                                "model": dataset.model,
                                "condition": dataset.condition,
                                "global_session_index": int(global_index),
                                "outer_fold": outer,
                                "selected_k": selected_k,
                                "raw_optimizer_state": raw_state,
                                "occupancy_smoothed": float(occupancy[index, raw_state]),
                                "dwell_viterbi": float(dwell[index, raw_state]),
                                "paper_facing": False,
                            }
                        )

    inner_frame = pd.DataFrame(inner_rows)
    outer_frame = pd.DataFrame(outer_rows)
    session_frame = pd.DataFrame(session_rows)
    inner_frame.to_csv(output / "inner_cv_scores.csv", index=False)
    outer_frame.to_csv(output / "outer_oof_scores.csv", index=False)
    session_frame.to_csv(output / "session_oof_scores.csv", index=False)
    pd.DataFrame(magnitude_rows).to_csv(output / "session_oof_controller_magnitude.csv", index=False)
    pd.DataFrame(raw_state_rows).to_csv(output / "session_oof_raw_state_summaries.csv", index=False)
    pivot = session_frame.pivot(
        index=["model", "condition", "global_session_index", "environment_seed", "outer_fold", "n_trials"],
        columns="candidate",
        values=["stage1_ll", "stage2_ll", "joint_ll"],
    ).reset_index()
    pivot.columns = ["_".join(filter(None, map(str, column))).rstrip("_") if isinstance(column, tuple) else column for column in pivot.columns]
    pivot["delta_stage1_ll_mbr"] = pivot["stage1_ll_full"] - pivot["stage1_ll_no_mbr"]
    pivot["delta_stage1_ll_mbr_per_trial"] = pivot["delta_stage1_ll_mbr"] / pivot["n_trials"]
    pivot.to_csv(output / "session_delta_cvll_mbr.csv", index=False)
    restart_records = [
        json.loads(line)
        for restart_file in output.rglob("restarts.jsonl")
        for line in restart_file.read_text().splitlines()
        if line.strip()
    ]
    summary = {
        "model_version": "model-v2",
        "model": dataset.model,
        "condition": dataset.condition,
        "paper_eligible": settings.paper_eligible,
        "selected_k": selected,
        "stage1_delta_cvll_mbr": float(pivot["delta_stage1_ll_mbr"].sum()),
        "stage1_delta_cvll_mbr_per_trial": float(pivot["delta_stage1_ll_mbr"].sum())
        / float(pivot["n_trials"].sum()),
        "n_sessions": dataset.n_sessions,
        "n_trials": dataset.n_sessions * dataset.n_trials,
        "input_sha256": dataset.source_sha256,
        "frozen_config_sha256": frozen.sha256,
        "runtime_seconds": float(time.monotonic() - started),
        "restart_count": len(restart_records),
        "invalid_restart_count": sum(not bool(record["valid"]) for record in restart_records),
        "invalid_trial_count": 0,
        "excluded_session_count": 0,
        "retry_count": 0,
        "timeout_count": 0,
    }
    (output / "nested_cv_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
    (output / "_SUCCESS").write_text("complete\n")
    return summary
