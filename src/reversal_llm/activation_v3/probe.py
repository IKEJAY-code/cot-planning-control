"""Nested held-out variance partitioning for planning-related activations."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from reversal_llm.activation_v2.data import (
    CONTROLLERS,
    AlignedSession,
    build_history_design,
    build_nuisance_design,
)
from reversal_llm.activation_v2.probe import activation_residual_pca


NegativeControl = Literal["none", "circular_shift_residual"]
BaselineProfile = Literal[
    "technical_temporal",
    "history_rich",
    "controller_conditioned",
]
NEGATIVE_CONTROLS: tuple[NegativeControl, ...] = (
    "none",
    "circular_shift_residual",
)


@dataclass(frozen=True)
class ProbeResult:
    """OOF predictions, inner selections and descriptive layer curves."""

    predictions: pd.DataFrame
    selections: pd.DataFrame
    layer_curves: pd.DataFrame


def _stack_sessions(
    sessions: Sequence[AlignedSession],
) -> tuple[pd.DataFrame, np.ndarray]:
    if not sessions:
        raise ValueError("At least one aligned session is required")
    layers = np.asarray(sessions[0].layers, dtype=int)
    identities = {
        (session.model_key, session.condition, session.checkpoint)
        for session in sessions
    }
    if len(identities) != 1:
        raise ValueError("Sessions must belong to one model-condition-checkpoint cell")
    ids = [session.global_session_index for session in sessions]
    if len(ids) != len(set(ids)):
        raise ValueError("Probe input duplicates a global session")
    for session in sessions:
        if not np.array_equal(session.layers, layers):
            raise ValueError("Probe sessions have inconsistent layer grids")
        if session.activations.shape[:2] != (len(session.frame), len(layers)):
            raise ValueError("Activation shape does not match rows and layers")
    frame = pd.concat([session.frame for session in sessions], ignore_index=True)
    if frame.duplicated(["global_session_index", "round"]).any():
        raise ValueError("Stacked rows duplicate a session-round key")
    return frame, layers


def _scale_design(
    train: np.ndarray, test: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    mean = train.mean(axis=0)
    scale = train.std(axis=0)
    constant = scale < 1e-10
    scale[constant] = 1.0
    train_scaled = (train - mean) / scale
    test_scaled = (test - mean) / scale
    train_scaled[:, constant] = 0.0
    test_scaled[:, constant] = 0.0
    intercept = np.all(np.isclose(train, 1.0), axis=0)
    train_scaled[:, intercept] = 1.0
    test_scaled[:, intercept] = 1.0
    return train_scaled, test_scaled


def _ols_predictions(
    train_design: np.ndarray,
    test_design: np.ndarray,
    y_train: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    train_scaled, test_scaled = _scale_design(train_design, test_design)
    coefficients = np.linalg.lstsq(train_scaled, y_train, rcond=None)[0]
    return train_scaled @ coefficients, test_scaled @ coefficients


def _technical_temporal_design(
    frame: pd.DataFrame,
    *,
    paired_post_frame: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build v4 nuisance columns without conditioning on the current choice."""

    nuisance = build_nuisance_design(frame).drop(columns=["choice_stage1"])
    if paired_post_frame is not None:
        keys = ["global_session_index", "environment_seed", "round"]
        if not frame[keys].reset_index(drop=True).equals(
            paired_post_frame[keys].reset_index(drop=True)
        ):
            raise ValueError("Pre/post checkpoint rows are not aligned")
        nuisance = nuisance.drop(columns=["token_position", "sequence_length"])
        nuisance = nuisance.assign(
            pre_token_position=frame["token_position"].to_numpy(dtype=float),
            pre_sequence_length=frame["sequence_length"].to_numpy(dtype=float),
            post_token_position=paired_post_frame["token_position"].to_numpy(dtype=float),
            post_sequence_length=paired_post_frame["sequence_length"].to_numpy(dtype=float),
        )
    return nuisance


def build_baseline_design(
    frame: pd.DataFrame,
    *,
    target: str = "advice_mbr",
    baseline_profile: BaselineProfile = "controller_conditioned",
    paired_post_frame: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build one frozen baseline profile for a controller target."""

    if target not in {f"advice_{controller}" for controller in CONTROLLERS}:
        raise ValueError(f"Unknown controller target {target!r}")
    if baseline_profile not in {
        "technical_temporal",
        "history_rich",
        "controller_conditioned",
    }:
        raise ValueError(f"Unknown baseline profile {baseline_profile!r}")
    if baseline_profile == "controller_conditioned":
        nuisance = build_nuisance_design(frame)
        if paired_post_frame is not None:
            keys = ["global_session_index", "environment_seed", "round"]
            if not frame[keys].reset_index(drop=True).equals(
                paired_post_frame[keys].reset_index(drop=True)
            ):
                raise ValueError("Pre/post checkpoint rows are not aligned")
            nuisance = nuisance.drop(columns=["token_position", "sequence_length"])
            nuisance = nuisance.assign(
                pre_token_position=frame["token_position"].to_numpy(dtype=float),
                pre_sequence_length=frame["sequence_length"].to_numpy(dtype=float),
                post_token_position=paired_post_frame["token_position"].to_numpy(
                    dtype=float
                ),
                post_sequence_length=paired_post_frame["sequence_length"].to_numpy(
                    dtype=float
                ),
            )
    else:
        nuisance = _technical_temporal_design(
            frame, paired_post_frame=paired_post_frame
        )
    pieces = [nuisance]
    if baseline_profile in {"history_rich", "controller_conditioned"}:
        pieces.append(build_history_design(frame))
    if baseline_profile == "controller_conditioned":
        other_controllers = [
            f"advice_{controller}"
            for controller in CONTROLLERS
            if f"advice_{controller}" != target
        ]
        missing = set(other_controllers).difference(frame.columns)
        if missing:
            raise ValueError(f"Controller-conditioned design lacks {sorted(missing)}")
        pieces.append(frame[other_controllers].astype(float))
    design = pd.concat(pieces, axis=1)
    if design.columns.duplicated().any() or not np.isfinite(design.to_numpy()).all():
        raise ValueError("Baseline design is invalid")
    return design


def build_conditioned_design(
    frame: pd.DataFrame,
    *,
    target: str = "advice_mbr",
    paired_post_frame: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build the legacy v2/v3 controller-conditioned baseline."""

    return build_baseline_design(
        frame,
        target=target,
        baseline_profile="controller_conditioned",
        paired_post_frame=paired_post_frame,
    )


def _absolute_components(
    y: np.ndarray,
    baseline: np.ndarray,
    extended: np.ndarray,
    *,
    reference_mean: float,
) -> dict[str, float]:
    sse_baseline = float(np.sum((y - baseline) ** 2))
    sse_extended = float(np.sum((y - extended) ** 2))
    sst = float(np.sum((y - reference_mean) ** 2))
    return {
        "sse_baseline": sse_baseline,
        "sse_extended": sse_extended,
        "sst_target": sst,
        "absolute_incremental_r2": (
            (sse_baseline - sse_extended) / sst if sst > 1e-12 else float("nan")
        ),
        "baseline_predictive_r2": (
            1.0 - sse_baseline / sst if sst > 1e-12 else float("nan")
        ),
        "extended_predictive_r2": (
            1.0 - sse_extended / sst if sst > 1e-12 else float("nan")
        ),
        "legacy_partial_r2": (
            1.0 - sse_extended / sse_baseline
            if sse_baseline > 1e-12
            else float("nan")
        ),
    }


def _circular_shift_within_sessions(
    values: np.ndarray,
    session_ids: np.ndarray,
    *,
    seed: int,
    minimum_shift: int = 25,
    maximum_shift: int = 225,
) -> np.ndarray:
    """Shift complete session vectors without changing their autocorrelation."""

    if values.ndim != 1 or len(values) != len(session_ids):
        raise ValueError("Circular-shift inputs must be aligned vectors")
    output = np.empty_like(values)
    rng = np.random.default_rng(seed)
    for session_id in np.unique(session_ids):
        mask = session_ids == session_id
        session_values = values[mask]
        upper = min(maximum_shift, len(session_values) - 1)
        lower = min(minimum_shift, upper)
        if lower < 1:
            raise ValueError("Session is too short for a non-zero circular shift")
        shift = int(rng.integers(lower, upper + 1))
        output[mask] = np.roll(session_values, shift)
    return output


def _training_residual(
    design: np.ndarray,
    y: np.ndarray,
    session_ids: np.ndarray,
    *,
    control: NegativeControl,
    seed: int,
    minimum_shift: int,
    maximum_shift: int,
) -> np.ndarray:
    baseline_train, _ = _ols_predictions(design, design, y)
    residual = y - baseline_train
    if control == "none":
        return residual
    if control != "circular_shift_residual":
        raise ValueError(f"Unknown negative control {control!r}")
    return _circular_shift_within_sessions(
        residual,
        session_ids,
        seed=seed,
        minimum_shift=minimum_shift,
        maximum_shift=maximum_shift,
    )


def _inner_score_single(
    scores: np.ndarray,
    frame: pd.DataFrame,
    design: np.ndarray,
    y: np.ndarray,
    *,
    alpha: float,
    control: NegativeControl,
    seed: int,
    minimum_shift: int,
    maximum_shift: int,
) -> float:
    session_ids = frame["global_session_index"].to_numpy(dtype=int)
    fold_ids = session_ids % 5
    unique_folds = sorted(np.unique(fold_ids))
    if len(unique_folds) != 4:
        raise ValueError("Outer training must contain four remaining fold IDs")
    numerator = 0.0
    denominator = 0.0
    for fold in unique_folds:
        validation = fold_ids == fold
        training = ~validation
        baseline_train, baseline_validation = _ols_predictions(
            design[training], design[validation], y[training]
        )
        residual_train = y[training] - baseline_train
        if control == "circular_shift_residual":
            residual_train = _circular_shift_within_sessions(
                residual_train,
                session_ids[training],
                seed=seed + int(fold),
                minimum_shift=minimum_shift,
                maximum_shift=maximum_shift,
            )
        ridge = Ridge(alpha=alpha, fit_intercept=True)
        ridge.fit(scores[training], residual_train)
        extended = baseline_validation + ridge.predict(scores[validation])
        parts = _absolute_components(
            y[validation],
            baseline_validation,
            extended,
            reference_mean=float(y[training].mean()),
        )
        numerator += parts["sse_baseline"] - parts["sse_extended"]
        denominator += parts["sst_target"]
    return numerator / denominator if denominator > 1e-12 else float("nan")


def _select_alpha_single(
    scores: np.ndarray,
    frame: pd.DataFrame,
    design: np.ndarray,
    y: np.ndarray,
    alphas: Sequence[float],
    *,
    control: NegativeControl,
    seed: int,
    minimum_shift: int,
    maximum_shift: int,
) -> tuple[float, float]:
    best_alpha = float("nan")
    best_metric = -np.inf
    for alpha in sorted(float(value) for value in alphas):
        metric = _inner_score_single(
            scores,
            frame,
            design,
            y,
            alpha=alpha,
            control=control,
            seed=seed,
            minimum_shift=minimum_shift,
            maximum_shift=maximum_shift,
        )
        if metric > best_metric + 1e-12:
            best_alpha = alpha
            best_metric = metric
    if not np.isfinite(best_alpha):
        raise RuntimeError("No finite ridge alpha was selected")
    return best_alpha, best_metric


def _select_alpha_or_null_single(
    scores: np.ndarray,
    frame: pd.DataFrame,
    design: np.ndarray,
    y: np.ndarray,
    alphas: Sequence[float],
    *,
    control: NegativeControl,
    seed: int,
    minimum_shift: int,
    maximum_shift: int,
) -> tuple[float | None, float]:
    """Select a ridge penalty while retaining the exact baseline-only model."""

    best_alpha: float | None = None
    best_metric = 0.0
    for alpha in sorted(float(value) for value in alphas):
        metric = _inner_score_single(
            scores,
            frame,
            design,
            y,
            alpha=alpha,
            control=control,
            seed=seed,
            minimum_shift=minimum_shift,
            maximum_shift=maximum_shift,
        )
        if metric > best_metric + 1e-12:
            best_alpha = alpha
            best_metric = metric
    return best_alpha, best_metric


def run_single_checkpoint_probe(
    train_sessions: Sequence[AlignedSession],
    test_sessions: Sequence[AlignedSession],
    *,
    outer_fold: int,
    target: str = "advice_mbr",
    baseline_profile: BaselineProfile = "controller_conditioned",
    alphas: Sequence[float] = (1e-4, 1e-3, 1e-2, 1e-1, 1, 10, 100, 1000, 10000),
    pca_components: int = 256,
    pca_power_iterations: int = 4,
    seed: int = 20260901,
    device: str = "cpu",
    negative_controls: Sequence[NegativeControl] = NEGATIVE_CONTROLS,
    minimum_shift: int = 25,
    maximum_shift: int = 225,
    allow_baseline_only: bool = False,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> ProbeResult:
    """Fit one controller-conditioned single-checkpoint OOF probe."""

    train_frame, layers = _stack_sessions(train_sessions)
    test_frame, test_layers = _stack_sessions(test_sessions)
    if not np.array_equal(layers, test_layers):
        raise ValueError("Train and test layer grids differ")
    if (train_frame["global_session_index"] % 5 == outer_fold).any():
        raise ValueError("Outer-training rows contain outer-test sessions")
    if not (test_frame["global_session_index"] % 5 == outer_fold).all():
        raise ValueError("Outer-test rows violate frozen fold assignment")
    if target not in train_frame or target not in test_frame:
        raise ValueError(f"Missing target {target!r}")
    controls = tuple(negative_controls)
    if not controls or len(set(controls)) != len(controls):
        raise ValueError("negative_controls must be non-empty and unique")
    if set(controls).difference(NEGATIVE_CONTROLS):
        raise ValueError("Unknown negative control")

    design_train = build_baseline_design(
        train_frame, target=target, baseline_profile=baseline_profile
    ).to_numpy(float)
    design_test = build_baseline_design(
        test_frame, target=target, baseline_profile=baseline_profile
    ).to_numpy(float)
    y_train = train_frame[target].to_numpy(float)
    y_test = test_frame[target].to_numpy(float)
    session_train = train_frame["global_session_index"].to_numpy(int)
    session_test = test_frame["global_session_index"].to_numpy(int)
    baseline_train, baseline_test = _ols_predictions(
        design_train, design_test, y_train
    )
    train_mean = float(y_train.mean())
    if allow_baseline_only:
        baseline_parts = _absolute_components(
            y_test, baseline_test, baseline_test, reference_mean=train_mean
        )
        best: dict[str, dict[str, Any]] = {
            control: {
                "inner": 0.0,
                "layer": -1,
                "depth": float("nan"),
                "alpha": None,
                "prediction": baseline_test.copy(),
                "parts": baseline_parts,
                "selection": "baseline_only",
            }
            for control in controls
        }
    else:
        best = {control: {"inner": -np.inf} for control in controls}
    layer_rows: list[dict[str, Any]] = []
    for layer_index, layer in enumerate(layers):
        x_train = np.concatenate(
            [session.activations[:, layer_index, :] for session in train_sessions]
        )
        x_test = np.concatenate(
            [session.activations[:, layer_index, :] for session in test_sessions]
        )
        scores_train, scores_test = activation_residual_pca(
            x_train,
            x_test,
            design_train,
            design_test,
            components=pca_components,
            power_iterations=pca_power_iterations,
            seed=seed + outer_fold * 100 + int(layer),
            device=device,
        )
        for control_index, control in enumerate(controls):
            selection_seed = seed + outer_fold * 1000 + control_index * 100
            if allow_baseline_only:
                alpha, inner = _select_alpha_or_null_single(
                    scores_train,
                    train_frame,
                    design_train,
                    y_train,
                    alphas,
                    control=control,
                    seed=selection_seed,
                    minimum_shift=minimum_shift,
                    maximum_shift=maximum_shift,
                )
            else:
                alpha, inner = _select_alpha_single(
                    scores_train,
                    train_frame,
                    design_train,
                    y_train,
                    alphas,
                    control=control,
                    seed=selection_seed,
                    minimum_shift=minimum_shift,
                    maximum_shift=maximum_shift,
                )
            residual_train = y_train - baseline_train
            if control == "circular_shift_residual":
                residual_train = _circular_shift_within_sessions(
                    residual_train,
                    session_train,
                    seed=selection_seed,
                    minimum_shift=minimum_shift,
                    maximum_shift=maximum_shift,
                )
            if alpha is None:
                extended_test = baseline_test.copy()
                selection = "baseline_only"
            else:
                ridge = Ridge(alpha=alpha, fit_intercept=True)
                ridge.fit(scores_train, residual_train)
                extended_test = baseline_test + ridge.predict(scores_test)
                selection = "activation"
            parts = _absolute_components(
                y_test,
                baseline_test,
                extended_test,
                reference_mean=train_mean,
            )
            layer_rows.append(
                {
                    "outer_fold": outer_fold,
                    "target": target,
                    "baseline_profile": baseline_profile,
                    "negative_control": control,
                    "layer": int(layer),
                    "normalized_depth": layer_index / max(1, len(layers) - 1),
                    "selected_alpha": float("nan") if alpha is None else alpha,
                    "selection": selection,
                    "inner_absolute_incremental_r2": inner,
                    **parts,
                }
            )
            if inner > float(best[control]["inner"]) + 1e-12:
                best[control] = {
                    "inner": inner,
                    "layer": int(layer),
                    "depth": layer_index / max(1, len(layers) - 1),
                    "alpha": alpha,
                    "prediction": extended_test.copy(),
                    "parts": parts,
                    "selection": selection,
                }
        if progress_callback is not None:
            progress_callback(
                {
                    "phase": "layers",
                    "layer": int(layer),
                    "layer_index": layer_index + 1,
                    "layer_total": len(layers),
                }
            )

    model_key = train_sessions[0].model_key
    condition = train_sessions[0].condition
    checkpoint = train_sessions[0].checkpoint
    keys = test_frame[
        ["global_session_index", "environment_seed", "round"]
    ].reset_index(drop=True)
    predictions = []
    selections = []
    for control in controls:
        selected = best[control]
        if "prediction" not in selected:
            raise RuntimeError(f"No layer selected for {control}")
        selection = {
            "model_key": model_key,
            "condition": condition,
            "checkpoint": checkpoint,
            "outer_fold": outer_fold,
            "target": target,
            "baseline_profile": baseline_profile,
            "negative_control": control,
            "selected_layer": selected["layer"],
            "selected_normalized_depth": selected["depth"],
            "selected_alpha": (
                float("nan") if selected["alpha"] is None else selected["alpha"]
            ),
            "selected_model": selected.get("selection", "activation"),
            "inner_absolute_incremental_r2": selected["inner"],
            **selected["parts"],
        }
        selections.append(selection)
        frame = keys.copy()
        frame.insert(0, "model_key", model_key)
        frame.insert(1, "condition", condition)
        frame.insert(2, "checkpoint", checkpoint)
        frame["outer_fold"] = outer_fold
        frame["target"] = target
        frame["baseline_profile"] = baseline_profile
        frame["negative_control"] = control
        frame["selected_layer"] = selected["layer"]
        frame["selected_alpha"] = (
            float("nan") if selected["alpha"] is None else selected["alpha"]
        )
        frame["target_training_mean"] = train_mean
        frame["y_true"] = y_test
        frame["baseline_prediction"] = baseline_test
        frame["activation_prediction"] = selected["prediction"]
        predictions.append(frame)
    curves = pd.DataFrame(layer_rows)
    curves.insert(0, "model_key", model_key)
    curves.insert(1, "condition", condition)
    curves.insert(2, "checkpoint", checkpoint)
    return ProbeResult(
        predictions=pd.concat(predictions, ignore_index=True),
        selections=pd.DataFrame(selections),
        layer_curves=curves,
    )


def _validate_paired_sessions(
    pre_sessions: Sequence[AlignedSession],
    post_sessions: Sequence[AlignedSession],
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    pre_frame, layers = _stack_sessions(pre_sessions)
    post_frame, post_layers = _stack_sessions(post_sessions)
    if not np.array_equal(layers, post_layers):
        raise ValueError("Pre/post layer grids differ")
    keys = ["global_session_index", "environment_seed", "round"]
    if not pre_frame[keys].reset_index(drop=True).equals(
        post_frame[keys].reset_index(drop=True)
    ):
        raise ValueError("Pre/post checkpoint rows are not one-to-one aligned")
    common = ["a1", "s2", "a2", "reward", "d1", "d2", *[f"advice_{c}" for c in CONTROLLERS]]
    if not np.allclose(
        pre_frame[common].to_numpy(float), post_frame[common].to_numpy(float)
    ):
        raise ValueError("Pre/post checkpoint behavioral targets disagree")
    return pre_frame, post_frame, layers


def _inner_score_paired(
    pre_scores: np.ndarray,
    joint_scores: np.ndarray,
    frame: pd.DataFrame,
    design: np.ndarray,
    y: np.ndarray,
    *,
    alpha: float,
    control: NegativeControl,
    seed: int,
    minimum_shift: int,
    maximum_shift: int,
) -> tuple[float, float]:
    session_ids = frame["global_session_index"].to_numpy(int)
    fold_ids = session_ids % 5
    unique_folds = sorted(np.unique(fold_ids))
    pre_num = joint_num = denominator = 0.0
    for fold in unique_folds:
        validation = fold_ids == fold
        training = ~validation
        baseline_train, baseline_validation = _ols_predictions(
            design[training], design[validation], y[training]
        )
        residual_train = y[training] - baseline_train
        if control == "circular_shift_residual":
            residual_train = _circular_shift_within_sessions(
                residual_train,
                session_ids[training],
                seed=seed + int(fold),
                minimum_shift=minimum_shift,
                maximum_shift=maximum_shift,
            )
        pre_model = Ridge(alpha=alpha, fit_intercept=True).fit(
            pre_scores[training], residual_train
        )
        joint_model = Ridge(alpha=alpha, fit_intercept=True).fit(
            joint_scores[training], residual_train
        )
        pre_prediction = baseline_validation + pre_model.predict(pre_scores[validation])
        joint_prediction = baseline_validation + joint_model.predict(joint_scores[validation])
        sse_base = float(np.sum((y[validation] - baseline_validation) ** 2))
        sse_pre = float(np.sum((y[validation] - pre_prediction) ** 2))
        sse_joint = float(np.sum((y[validation] - joint_prediction) ** 2))
        sst = float(np.sum((y[validation] - y[training].mean()) ** 2))
        pre_num += sse_base - sse_pre
        joint_num += sse_base - sse_joint
        denominator += sst
    if denominator <= 1e-12:
        return float("nan"), float("nan")
    return pre_num / denominator, joint_num / denominator


def _inner_score_post_given_pre(
    pre_scores: np.ndarray | None,
    post_scores: np.ndarray,
    frame: pd.DataFrame,
    design: np.ndarray,
    y: np.ndarray,
    *,
    pre_alpha: float | None,
    post_alpha: float,
    control: NegativeControl,
    seed: int,
    minimum_shift: int,
    maximum_shift: int,
) -> tuple[float, float]:
    """Score post activity after a pre representation fixed by inner CV.

    The pre model is fitted first. The post model is then fitted to the remaining
    training residual, so the post increment cannot be created by replacing the
    selected pre layer with a weaker same-layer comparator.
    """

    if (pre_scores is None) != (pre_alpha is None):
        raise ValueError("pre_scores and pre_alpha must both be present or absent")
    session_ids = frame["global_session_index"].to_numpy(int)
    fold_ids = session_ids % 5
    unique_folds = sorted(np.unique(fold_ids))
    if len(unique_folds) != 4:
        raise ValueError("Outer training must contain four remaining fold IDs")
    pre_num = joint_num = denominator = 0.0
    for fold in unique_folds:
        validation = fold_ids == fold
        training = ~validation
        baseline_train, baseline_validation = _ols_predictions(
            design[training], design[validation], y[training]
        )
        residual_train = y[training] - baseline_train
        if control == "circular_shift_residual":
            residual_train = _circular_shift_within_sessions(
                residual_train,
                session_ids[training],
                seed=seed + int(fold),
                minimum_shift=minimum_shift,
                maximum_shift=maximum_shift,
            )
        if pre_scores is None:
            pre_train_component = np.zeros(training.sum(), dtype=float)
            pre_validation_component = np.zeros(validation.sum(), dtype=float)
        else:
            pre_model = Ridge(alpha=pre_alpha, fit_intercept=True).fit(
                pre_scores[training], residual_train
            )
            pre_train_component = pre_model.predict(pre_scores[training])
            pre_validation_component = pre_model.predict(pre_scores[validation])
        pre_prediction = baseline_validation + pre_validation_component
        post_model = Ridge(alpha=post_alpha, fit_intercept=True).fit(
            post_scores[training], residual_train - pre_train_component
        )
        joint_prediction = pre_prediction + post_model.predict(post_scores[validation])
        sse_base = float(np.sum((y[validation] - baseline_validation) ** 2))
        sse_pre = float(np.sum((y[validation] - pre_prediction) ** 2))
        sse_joint = float(np.sum((y[validation] - joint_prediction) ** 2))
        sst = float(np.sum((y[validation] - y[training].mean()) ** 2))
        pre_num += sse_base - sse_pre
        joint_num += sse_base - sse_joint
        denominator += sst
    if denominator <= 1e-12:
        return float("nan"), float("nan")
    return pre_num / denominator, joint_num / denominator


def run_paired_reasoning_probe_v3(
    pre_train_sessions: Sequence[AlignedSession],
    pre_test_sessions: Sequence[AlignedSession],
    post_train_sessions: Sequence[AlignedSession],
    post_test_sessions: Sequence[AlignedSession],
    *,
    outer_fold: int,
    target: str = "advice_mbr",
    baseline_profile: BaselineProfile = "controller_conditioned",
    alphas: Sequence[float] = (
        1e-4,
        1e-3,
        1e-2,
        1e-1,
        1,
        10,
        100,
        1000,
        10000,
        100000,
        1000000,
        10000000,
        100000000,
    ),
    pca_components_per_checkpoint: int = 256,
    pca_power_iterations: int = 4,
    seed: int = 20260901,
    device: str = "cpu",
    negative_controls: Sequence[NegativeControl] = NEGATIVE_CONTROLS,
    minimum_shift: int = 25,
    maximum_shift: int = 225,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> ProbeResult:
    """Estimate post-reasoning information beyond the best pre readout.

    This is the corrected v3 estimator. Within each outer-training set it first
    selects the best pre layer and ridge strength. Holding that pre
    representation fixed, it then selects a potentially different post layer
    that predicts the remaining target residual. Both stages include the exact
    baseline-only candidate.
    """

    pre_train, post_train, layers = _validate_paired_sessions(
        pre_train_sessions, post_train_sessions
    )
    pre_test, post_test, test_layers = _validate_paired_sessions(
        pre_test_sessions, post_test_sessions
    )
    if not np.array_equal(layers, test_layers):
        raise ValueError("Train/test paired layer grids differ")
    if (pre_train["global_session_index"] % 5 == outer_fold).any():
        raise ValueError("Outer-training rows contain outer-test sessions")
    if not (pre_test["global_session_index"] % 5 == outer_fold).all():
        raise ValueError("Outer-test rows violate frozen fold assignment")
    controls = tuple(negative_controls)
    if (
        not controls
        or len(set(controls)) != len(controls)
        or set(controls).difference(NEGATIVE_CONTROLS)
    ):
        raise ValueError("Invalid paired negative controls")

    design_train = build_baseline_design(
        pre_train,
        target=target,
        baseline_profile=baseline_profile,
        paired_post_frame=post_train,
    ).to_numpy(float)
    design_test = build_baseline_design(
        pre_test,
        target=target,
        baseline_profile=baseline_profile,
        paired_post_frame=post_test,
    ).to_numpy(float)
    y_train = pre_train[target].to_numpy(float)
    y_test = pre_test[target].to_numpy(float)
    train_ids = pre_train["global_session_index"].to_numpy(int)
    baseline_train, baseline_test = _ols_predictions(design_train, design_test, y_train)
    train_mean = float(y_train.mean())
    baseline_parts = _absolute_components(
        y_test, baseline_test, baseline_test, reference_mean=train_mean
    )

    pre_best: dict[str, dict[str, Any]] = {}
    for control_index, control in enumerate(controls):
        pre_best[control] = {
            "inner": 0.0,
            "layer": -1,
            "depth": float("nan"),
            "alpha": None,
            "scores_train": None,
            "scores_test": None,
            "component_train": np.zeros(len(y_train), dtype=float),
            "component_test": np.zeros(len(y_test), dtype=float),
            "prediction": baseline_test.copy(),
            "parts": baseline_parts,
            "selection": "baseline_only",
            "control_index": control_index,
        }

    layer_rows: list[dict[str, Any]] = []
    for layer_index, layer in enumerate(layers):
        pre_x_train = np.concatenate(
            [session.activations[:, layer_index, :] for session in pre_train_sessions]
        )
        pre_x_test = np.concatenate(
            [session.activations[:, layer_index, :] for session in pre_test_sessions]
        )
        pre_scores_train, pre_scores_test = activation_residual_pca(
            pre_x_train,
            pre_x_test,
            design_train,
            design_test,
            components=pca_components_per_checkpoint,
            power_iterations=pca_power_iterations,
            seed=seed + outer_fold * 100 + int(layer),
            device=device,
        )
        for control_index, control in enumerate(controls):
            control_seed = seed + outer_fold * 1000 + control_index * 100
            alpha, inner = _select_alpha_or_null_single(
                pre_scores_train,
                pre_train,
                design_train,
                y_train,
                alphas,
                control=control,
                seed=control_seed,
                minimum_shift=minimum_shift,
                maximum_shift=maximum_shift,
            )
            residual_train = y_train - baseline_train
            if control == "circular_shift_residual":
                residual_train = _circular_shift_within_sessions(
                    residual_train,
                    train_ids,
                    seed=control_seed,
                    minimum_shift=minimum_shift,
                    maximum_shift=maximum_shift,
                )
            if alpha is None:
                component_train = np.zeros(len(y_train), dtype=float)
                component_test = np.zeros(len(y_test), dtype=float)
                prediction = baseline_test.copy()
                parts = baseline_parts
                selection = "baseline_only"
            else:
                model = Ridge(alpha=alpha, fit_intercept=True).fit(
                    pre_scores_train, residual_train
                )
                component_train = model.predict(pre_scores_train)
                component_test = model.predict(pre_scores_test)
                prediction = baseline_test + component_test
                parts = _absolute_components(
                    y_test, baseline_test, prediction, reference_mean=train_mean
                )
                selection = "activation"
            layer_rows.append(
                {
                    "analysis_phase": "pre_selection",
                    "outer_fold": outer_fold,
                    "target": target,
                    "baseline_profile": baseline_profile,
                    "negative_control": control,
                    "layer": int(layer),
                    "normalized_depth": layer_index / max(1, len(layers) - 1),
                    "selected_alpha": float("nan") if alpha is None else alpha,
                    "selection": selection,
                    "inner_absolute_incremental_r2": inner,
                    **parts,
                }
            )
            if inner > float(pre_best[control]["inner"]) + 1e-12:
                pre_best[control] = {
                    "inner": inner,
                    "layer": int(layer),
                    "depth": layer_index / max(1, len(layers) - 1),
                    "alpha": alpha,
                    "scores_train": pre_scores_train.copy(),
                    "scores_test": pre_scores_test.copy(),
                    "component_train": component_train.copy(),
                    "component_test": component_test.copy(),
                    "prediction": prediction.copy(),
                    "parts": parts,
                    "selection": selection,
                    "control_index": control_index,
                }
        if progress_callback is not None:
            progress_callback(
                {
                    "phase": "paired_pre_layers",
                    "layer": int(layer),
                    "layer_index": layer_index + 1,
                    "layer_total": len(layers),
                }
            )

    post_best: dict[str, dict[str, Any]] = {}
    for control in controls:
        pre = pre_best[control]
        post_best[control] = {
            "inner_joint": float(pre["inner"]),
            "inner_direct": 0.0,
            "layer": -1,
            "depth": float("nan"),
            "alpha": None,
            "prediction": pre["prediction"].copy(),
            "parts": pre["parts"],
            "selection": "baseline_only",
        }

    for layer_index, layer in enumerate(layers):
        post_x_train = np.concatenate(
            [session.activations[:, layer_index, :] for session in post_train_sessions]
        )
        post_x_test = np.concatenate(
            [session.activations[:, layer_index, :] for session in post_test_sessions]
        )
        post_scores_train, post_scores_test = activation_residual_pca(
            post_x_train,
            post_x_test,
            design_train,
            design_test,
            components=pca_components_per_checkpoint,
            power_iterations=pca_power_iterations,
            seed=seed + 10000 + outer_fold * 100 + int(layer),
            device=device,
        )
        for control_index, control in enumerate(controls):
            pre = pre_best[control]
            control_seed = seed + outer_fold * 1000 + control_index * 100
            best_alpha: float | None = None
            best_joint_inner = float(pre["inner"])
            for alpha in sorted(float(value) for value in alphas):
                pre_inner, joint_inner = _inner_score_post_given_pre(
                    pre["scores_train"],
                    post_scores_train,
                    pre_train,
                    design_train,
                    y_train,
                    pre_alpha=pre["alpha"],
                    post_alpha=alpha,
                    control=control,
                    seed=control_seed,
                    minimum_shift=minimum_shift,
                    maximum_shift=maximum_shift,
                )
                if not np.isclose(pre_inner, float(pre["inner"]), atol=1e-10):
                    raise RuntimeError("Fixed pre inner score changed during post selection")
                if joint_inner > best_joint_inner + 1e-12:
                    best_alpha = alpha
                    best_joint_inner = joint_inner
            residual_train = y_train - baseline_train
            if control == "circular_shift_residual":
                residual_train = _circular_shift_within_sessions(
                    residual_train,
                    train_ids,
                    seed=control_seed,
                    minimum_shift=minimum_shift,
                    maximum_shift=maximum_shift,
                )
            if best_alpha is None:
                joint_prediction = pre["prediction"].copy()
                joint_parts = pre["parts"]
                selection = "baseline_only"
            else:
                post_model = Ridge(alpha=best_alpha, fit_intercept=True).fit(
                    post_scores_train,
                    residual_train - pre["component_train"],
                )
                joint_prediction = pre["prediction"] + post_model.predict(
                    post_scores_test
                )
                joint_parts = _absolute_components(
                    y_test,
                    baseline_test,
                    joint_prediction,
                    reference_mean=train_mean,
                )
                selection = "activation"
            direct = (
                float(pre["parts"]["sse_extended"])
                - float(joint_parts["sse_extended"])
            ) / float(joint_parts["sst_target"])
            layer_rows.append(
                {
                    "analysis_phase": "post_increment",
                    "outer_fold": outer_fold,
                    "target": target,
                    "baseline_profile": baseline_profile,
                    "negative_control": control,
                    "layer": int(layer),
                    "normalized_depth": layer_index / max(1, len(layers) - 1),
                    "selected_pre_layer": pre["layer"],
                    "selected_pre_normalized_depth": pre["depth"],
                    "selected_pre_alpha": (
                        float("nan") if pre["alpha"] is None else pre["alpha"]
                    ),
                    "selected_post_alpha": (
                        float("nan") if best_alpha is None else best_alpha
                    ),
                    "selection": selection,
                    "inner_pre_absolute_incremental_r2": pre["inner"],
                    "inner_joint_absolute_incremental_r2": best_joint_inner,
                    "inner_direct_reasoning_r2": best_joint_inner - pre["inner"],
                    "outer_pre_absolute_incremental_r2": pre["parts"][
                        "absolute_incremental_r2"
                    ],
                    "outer_joint_absolute_incremental_r2": joint_parts[
                        "absolute_incremental_r2"
                    ],
                    "outer_direct_reasoning_r2": direct,
                }
            )
            if best_joint_inner > float(post_best[control]["inner_joint"]) + 1e-12:
                post_best[control] = {
                    "inner_joint": best_joint_inner,
                    "inner_direct": best_joint_inner - pre["inner"],
                    "layer": int(layer),
                    "depth": layer_index / max(1, len(layers) - 1),
                    "alpha": best_alpha,
                    "prediction": joint_prediction.copy(),
                    "parts": joint_parts,
                    "selection": selection,
                }
        if progress_callback is not None:
            progress_callback(
                {
                    "phase": "paired_post_layers",
                    "layer": int(layer),
                    "layer_index": layer_index + 1,
                    "layer_total": len(layers),
                }
            )

    model_key = pre_train_sessions[0].model_key
    keys = pre_test[
        ["global_session_index", "environment_seed", "round"]
    ].reset_index(drop=True)
    predictions = []
    selections = []
    for control in controls:
        pre = pre_best[control]
        post = post_best[control]
        frame = keys.copy()
        frame.insert(0, "model_key", model_key)
        frame["condition"] = "cot"
        frame["checkpoint"] = "assistant_plus_think_end"
        frame["outer_fold"] = outer_fold
        frame["target"] = target
        frame["baseline_profile"] = baseline_profile
        frame["negative_control"] = control
        frame["selected_pre_layer"] = pre["layer"]
        frame["selected_post_layer"] = post["layer"]
        frame["selected_pre_alpha"] = (
            float("nan") if pre["alpha"] is None else pre["alpha"]
        )
        frame["selected_post_alpha"] = (
            float("nan") if post["alpha"] is None else post["alpha"]
        )
        frame["target_training_mean"] = train_mean
        frame["y_true"] = y_test
        frame["baseline_prediction"] = baseline_test
        frame["pre_prediction"] = pre["prediction"]
        frame["joint_prediction"] = post["prediction"]
        predictions.append(frame)
        direct = (
            float(pre["parts"]["sse_extended"])
            - float(post["parts"]["sse_extended"])
        ) / float(post["parts"]["sst_target"])
        selections.append(
            {
                "model_key": model_key,
                "condition": "cot",
                "checkpoint": "assistant_plus_think_end",
                "outer_fold": outer_fold,
                "target": target,
                "baseline_profile": baseline_profile,
                "negative_control": control,
                "selection_method": "best_pre_then_post_residual",
                "selected_pre_layer": pre["layer"],
                "selected_pre_normalized_depth": pre["depth"],
                "selected_pre_alpha": (
                    float("nan") if pre["alpha"] is None else pre["alpha"]
                ),
                "selected_pre_model": pre["selection"],
                "selected_post_layer": post["layer"],
                "selected_post_normalized_depth": post["depth"],
                "selected_post_alpha": (
                    float("nan") if post["alpha"] is None else post["alpha"]
                ),
                "selected_post_model": post["selection"],
                "inner_pre_absolute_incremental_r2": pre["inner"],
                "inner_joint_absolute_incremental_r2": post["inner_joint"],
                "inner_direct_reasoning_r2": post["inner_direct"],
                "outer_pre_absolute_incremental_r2": pre["parts"][
                    "absolute_incremental_r2"
                ],
                "outer_joint_absolute_incremental_r2": post["parts"][
                    "absolute_incremental_r2"
                ],
                "outer_direct_reasoning_r2": direct,
                **{f"pre_{key}": value for key, value in pre["parts"].items()},
                **{f"joint_{key}": value for key, value in post["parts"].items()},
            }
        )
    curves = pd.DataFrame(layer_rows)
    curves.insert(0, "model_key", model_key)
    curves.insert(1, "condition", "cot")
    curves.insert(2, "checkpoint", "assistant_plus_think_end")
    return ProbeResult(
        predictions=pd.concat(predictions, ignore_index=True),
        selections=pd.DataFrame(selections),
        layer_curves=curves,
    )


def run_paired_reasoning_probe(
    pre_train_sessions: Sequence[AlignedSession],
    pre_test_sessions: Sequence[AlignedSession],
    post_train_sessions: Sequence[AlignedSession],
    post_test_sessions: Sequence[AlignedSession],
    *,
    outer_fold: int,
    target: str = "advice_mbr",
    baseline_profile: BaselineProfile = "controller_conditioned",
    alphas: Sequence[float] = (1e-4, 1e-3, 1e-2, 1e-1, 1, 10, 100, 1000, 10000),
    pca_components_per_checkpoint: int = 256,
    pca_power_iterations: int = 4,
    seed: int = 20260901,
    device: str = "cpu",
    negative_controls: Sequence[NegativeControl] = NEGATIVE_CONTROLS,
    minimum_shift: int = 25,
    maximum_shift: int = 225,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> ProbeResult:
    """Estimate post-reasoning information beyond the pre-reasoning activation."""

    pre_train, post_train, layers = _validate_paired_sessions(
        pre_train_sessions, post_train_sessions
    )
    pre_test, post_test, test_layers = _validate_paired_sessions(
        pre_test_sessions, post_test_sessions
    )
    if not np.array_equal(layers, test_layers):
        raise ValueError("Train/test paired layer grids differ")
    if (pre_train["global_session_index"] % 5 == outer_fold).any():
        raise ValueError("Outer-training rows contain outer-test sessions")
    if not (pre_test["global_session_index"] % 5 == outer_fold).all():
        raise ValueError("Outer-test rows violate frozen fold assignment")
    design_train = build_baseline_design(
        pre_train,
        target=target,
        baseline_profile=baseline_profile,
        paired_post_frame=post_train,
    ).to_numpy(float)
    design_test = build_baseline_design(
        pre_test,
        target=target,
        baseline_profile=baseline_profile,
        paired_post_frame=post_test,
    ).to_numpy(float)
    y_train = pre_train[target].to_numpy(float)
    y_test = pre_test[target].to_numpy(float)
    train_ids = pre_train["global_session_index"].to_numpy(int)
    baseline_train, baseline_test = _ols_predictions(design_train, design_test, y_train)
    train_mean = float(y_train.mean())
    controls = tuple(negative_controls)
    if not controls or set(controls).difference(NEGATIVE_CONTROLS):
        raise ValueError("Invalid paired negative controls")
    best: dict[str, dict[str, Any]] = {
        control: {"inner_direct": -np.inf} for control in controls
    }
    layer_rows: list[dict[str, Any]] = []
    for layer_index, layer in enumerate(layers):
        pre_x_train = np.concatenate(
            [session.activations[:, layer_index, :] for session in pre_train_sessions]
        )
        pre_x_test = np.concatenate(
            [session.activations[:, layer_index, :] for session in pre_test_sessions]
        )
        post_x_train = np.concatenate(
            [session.activations[:, layer_index, :] for session in post_train_sessions]
        )
        post_x_test = np.concatenate(
            [session.activations[:, layer_index, :] for session in post_test_sessions]
        )
        pre_scores_train, pre_scores_test = activation_residual_pca(
            pre_x_train,
            pre_x_test,
            design_train,
            design_test,
            components=pca_components_per_checkpoint,
            power_iterations=pca_power_iterations,
            seed=seed + outer_fold * 100 + int(layer),
            device=device,
        )
        post_scores_train, post_scores_test = activation_residual_pca(
            post_x_train,
            post_x_test,
            design_train,
            design_test,
            components=pca_components_per_checkpoint,
            power_iterations=pca_power_iterations,
            seed=seed + 10000 + outer_fold * 100 + int(layer),
            device=device,
        )
        joint_train = np.column_stack([pre_scores_train, post_scores_train])
        joint_test = np.column_stack([pre_scores_test, post_scores_test])
        for control_index, control in enumerate(controls):
            best_pre_alpha = float("nan")
            best_joint_alpha = float("nan")
            best_pre = -np.inf
            best_joint = -np.inf
            for alpha in sorted(float(value) for value in alphas):
                pre_inner, joint_inner = _inner_score_paired(
                    pre_scores_train,
                    joint_train,
                    pre_train,
                    design_train,
                    y_train,
                    alpha=alpha,
                    control=control,
                    seed=seed + outer_fold * 1000 + control_index * 100,
                    minimum_shift=minimum_shift,
                    maximum_shift=maximum_shift,
                )
                if pre_inner > best_pre + 1e-12:
                    best_pre_alpha = alpha
                    best_pre = pre_inner
                if joint_inner > best_joint + 1e-12:
                    best_joint_alpha = alpha
                    best_joint = joint_inner
            residual_train = y_train - baseline_train
            if control == "circular_shift_residual":
                residual_train = _circular_shift_within_sessions(
                    residual_train,
                    train_ids,
                    seed=seed + outer_fold * 1000 + control_index * 100,
                    minimum_shift=minimum_shift,
                    maximum_shift=maximum_shift,
                )
            pre_model = Ridge(alpha=best_pre_alpha, fit_intercept=True).fit(
                pre_scores_train, residual_train
            )
            joint_model = Ridge(alpha=best_joint_alpha, fit_intercept=True).fit(
                joint_train, residual_train
            )
            pre_prediction = baseline_test + pre_model.predict(pre_scores_test)
            joint_prediction = baseline_test + joint_model.predict(joint_test)
            pre_parts = _absolute_components(
                y_test,
                baseline_test,
                pre_prediction,
                reference_mean=train_mean,
            )
            joint_parts = _absolute_components(
                y_test,
                baseline_test,
                joint_prediction,
                reference_mean=train_mean,
            )
            direct = (
                pre_parts["sse_extended"] - joint_parts["sse_extended"]
            ) / joint_parts["sst_target"]
            row = {
                "outer_fold": outer_fold,
                "target": target,
                "baseline_profile": baseline_profile,
                "negative_control": control,
                "layer": int(layer),
                "normalized_depth": layer_index / max(1, len(layers) - 1),
                "selected_pre_alpha": best_pre_alpha,
                "selected_joint_alpha": best_joint_alpha,
                "inner_pre_absolute_incremental_r2": best_pre,
                "inner_joint_absolute_incremental_r2": best_joint,
                "inner_direct_reasoning_r2": best_joint - best_pre,
                "outer_pre_absolute_incremental_r2": pre_parts[
                    "absolute_incremental_r2"
                ],
                "outer_joint_absolute_incremental_r2": joint_parts[
                    "absolute_incremental_r2"
                ],
                "outer_direct_reasoning_r2": direct,
            }
            layer_rows.append(row)
            if row["inner_direct_reasoning_r2"] > float(best[control]["inner_direct"]) + 1e-12:
                best[control] = {
                    **row,
                    "inner_direct": row["inner_direct_reasoning_r2"],
                    "pre_prediction": pre_prediction.copy(),
                    "joint_prediction": joint_prediction.copy(),
                    "pre_parts": pre_parts,
                    "joint_parts": joint_parts,
                }
        if progress_callback is not None:
            progress_callback(
                {
                    "phase": "paired_layers",
                    "layer": int(layer),
                    "layer_index": layer_index + 1,
                    "layer_total": len(layers),
                }
            )

    model_key = pre_train_sessions[0].model_key
    keys = pre_test[
        ["global_session_index", "environment_seed", "round"]
    ].reset_index(drop=True)
    predictions = []
    selections = []
    for control in controls:
        selected = best[control]
        frame = keys.copy()
        frame.insert(0, "model_key", model_key)
        frame["condition"] = "cot"
        frame["checkpoint"] = "assistant_plus_think_end"
        frame["outer_fold"] = outer_fold
        frame["target"] = target
        frame["baseline_profile"] = baseline_profile
        frame["negative_control"] = control
        frame["selected_layer"] = selected["layer"]
        frame["selected_pre_alpha"] = selected["selected_pre_alpha"]
        frame["selected_joint_alpha"] = selected["selected_joint_alpha"]
        frame["target_training_mean"] = train_mean
        frame["y_true"] = y_test
        frame["baseline_prediction"] = baseline_test
        frame["pre_prediction"] = selected["pre_prediction"]
        frame["joint_prediction"] = selected["joint_prediction"]
        predictions.append(frame)
        selections.append(
            {
                "model_key": model_key,
                "condition": "cot",
                "checkpoint": "assistant_plus_think_end",
                **{
                    key: value
                    for key, value in selected.items()
                    if key not in {"pre_prediction", "joint_prediction", "pre_parts", "joint_parts"}
                },
                **{f"pre_{key}": value for key, value in selected["pre_parts"].items()},
                **{f"joint_{key}": value for key, value in selected["joint_parts"].items()},
            }
        )
    curves = pd.DataFrame(layer_rows)
    curves.insert(0, "model_key", model_key)
    curves.insert(1, "condition", "cot")
    curves.insert(2, "checkpoint", "assistant_plus_think_end")
    return ProbeResult(
        predictions=pd.concat(predictions, ignore_index=True),
        selections=pd.DataFrame(selections),
        layer_curves=curves,
    )
