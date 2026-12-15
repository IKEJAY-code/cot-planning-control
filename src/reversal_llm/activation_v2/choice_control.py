"""Post-answer Stage-1 choice decoding as a positive-control pipeline check."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from .data import AlignedSession, build_nuisance_design
from .probe import _scale_design, _stack_sessions, activation_residual_pca


@dataclass(frozen=True)
class ChoiceControlResult:
    predictions: pd.DataFrame
    selections: pd.DataFrame
    layer_curves: pd.DataFrame


def _choice_designs(
    train_frame: pd.DataFrame, test_frame: pd.DataFrame
) -> tuple[np.ndarray, np.ndarray]:
    train = build_nuisance_design(train_frame).drop(columns="choice_stage1")
    test = build_nuisance_design(test_frame).drop(columns="choice_stage1")
    return _scale_design(train.to_numpy(dtype=float), test.to_numpy(dtype=float))


def _fit_logistic(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    *,
    alpha: float,
) -> np.ndarray:
    if len(np.unique(y_train)) != 2:
        raise ValueError("Choice-control training fold must contain both choices")
    model = LogisticRegression(
        C=1.0 / float(alpha),
        solver="lbfgs",
        max_iter=5000,
        random_state=0,
    )
    model.fit(x_train, y_train)
    return model.predict_proba(x_test)[:, 1]


def _log_likelihood(y: np.ndarray, probability: np.ndarray) -> float:
    clipped = np.clip(probability, 1e-12, 1.0 - 1e-12)
    return float(np.sum(y * np.log(clipped) + (1.0 - y) * np.log1p(-clipped)))


def _select_alpha(
    scores: np.ndarray,
    design: np.ndarray,
    frame: pd.DataFrame,
    alphas: Sequence[float],
) -> tuple[float, float]:
    y = frame["a1"].to_numpy(dtype=int)
    fold_ids = frame["global_session_index"].to_numpy(dtype=int) % 5
    best_alpha = float("nan")
    best_ll = -np.inf
    for alpha in sorted(float(value) for value in alphas):
        ll = 0.0
        n_trials = 0
        for fold in sorted(np.unique(fold_ids)):
            validation = fold_ids == fold
            training = ~validation
            features_train = np.column_stack([design[training], scores[training]])
            features_validation = np.column_stack(
                [design[validation], scores[validation]]
            )
            probability = _fit_logistic(
                features_train,
                y[training],
                features_validation,
                alpha=alpha,
            )
            ll += _log_likelihood(y[validation], probability)
            n_trials += int(validation.sum())
        mean_ll = ll / n_trials
        if mean_ll > best_ll + 1e-12:
            best_ll = mean_ll
            best_alpha = alpha
    if not np.isfinite(best_alpha):
        raise RuntimeError("Choice-control alpha selection failed")
    return best_alpha, best_ll


def run_choice_control_outer_fold(
    train_sessions: Sequence[AlignedSession],
    test_sessions: Sequence[AlignedSession],
    *,
    outer_fold: int,
    alphas: Sequence[float] = (1e-4, 1e-3, 1e-2, 1e-1, 1, 10, 100, 1000, 10000),
    pca_components: int = 256,
    pca_power_iterations: int = 4,
    seed: int = 20260901,
    device: str = "cpu",
    progress: bool = False,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> ChoiceControlResult:
    """Select a post-answer choice decoder inside training and score outer test."""

    train_frame, layers = _stack_sessions(train_sessions)
    test_frame, test_layers = _stack_sessions(test_sessions)
    if not np.array_equal(layers, test_layers):
        raise ValueError("Choice-control train and test layer grids differ")
    if {session.checkpoint for session in (*train_sessions, *test_sessions)} != {"im_end"}:
        raise ValueError("The positive choice control is defined only at im_end")
    if (train_frame["global_session_index"] % 5 == outer_fold).any():
        raise ValueError("Choice-control training contains outer-test sessions")
    if not (test_frame["global_session_index"] % 5 == outer_fold).all():
        raise ValueError("Choice-control test violates frozen outer assignment")
    design_train, design_test = _choice_designs(train_frame, test_frame)
    y_train = train_frame["a1"].to_numpy(dtype=int)
    y_test = test_frame["a1"].to_numpy(dtype=int)
    baseline_probability = _fit_logistic(
        design_train,
        y_train,
        design_test,
        alpha=1e-4,
    )
    baseline_ll = _log_likelihood(y_test, baseline_probability)
    best_inner = -np.inf
    best: dict[str, object] = {}
    layer_rows: list[dict[str, object]] = []
    layer_iterator = enumerate(layers)
    if progress:
        from tqdm.auto import tqdm

        layer_iterator = enumerate(tqdm(layers, desc="choice-control layers", unit="layer"))
    for layer_index, layer in layer_iterator:
        x_train = np.concatenate(
            [session.activations[:, layer_index, :] for session in train_sessions], axis=0
        )
        x_test = np.concatenate(
            [session.activations[:, layer_index, :] for session in test_sessions], axis=0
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
        alpha, inner_ll = _select_alpha(scores_train, design_train, train_frame, alphas)
        probability = _fit_logistic(
            np.column_stack([design_train, scores_train]),
            y_train,
            np.column_stack([design_test, scores_test]),
            alpha=alpha,
        )
        full_ll = _log_likelihood(y_test, probability)
        delta_cvll = (full_ll - baseline_ll) / len(y_test)
        accuracy = float(np.mean((probability >= 0.5) == y_test))
        layer_rows.append(
            {
                "outer_fold": outer_fold,
                "layer": int(layer),
                "normalized_depth": float(layer_index / max(1, len(layers) - 1)),
                "selected_alpha": alpha,
                "inner_log_likelihood_per_trial": inner_ll,
                "outer_delta_cvll_per_trial": delta_cvll,
                "outer_accuracy": accuracy,
            }
        )
        if inner_ll > best_inner + 1e-12:
            best_inner = inner_ll
            best = {
                "layer": int(layer),
                "depth": float(layer_index / max(1, len(layers) - 1)),
                "alpha": alpha,
                "probability": probability.copy(),
                "delta_cvll": delta_cvll,
                "accuracy": accuracy,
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
    if not best:
        raise RuntimeError("Choice-control layer selection failed")
    model_key = train_sessions[0].model_key
    condition = train_sessions[0].condition
    predictions = test_frame[
        ["global_session_index", "environment_seed", "round", "a1"]
    ].copy()
    predictions.insert(0, "model_key", model_key)
    predictions.insert(1, "condition", condition)
    predictions.insert(2, "checkpoint", "im_end")
    predictions["outer_fold"] = outer_fold
    predictions["selected_layer"] = int(best["layer"])
    predictions["selected_alpha"] = float(best["alpha"])
    predictions["baseline_choice_probability"] = baseline_probability
    predictions["activation_choice_probability"] = np.asarray(best["probability"])
    selections = pd.DataFrame(
        [
            {
                "model_key": model_key,
                "condition": condition,
                "checkpoint": "im_end",
                "outer_fold": outer_fold,
                "selected_layer": int(best["layer"]),
                "selected_normalized_depth": float(best["depth"]),
                "selected_alpha": float(best["alpha"]),
                "inner_log_likelihood_per_trial": best_inner,
                "outer_delta_cvll_per_trial": float(best["delta_cvll"]),
                "outer_accuracy": float(best["accuracy"]),
            }
        ]
    )
    layer_curves = pd.DataFrame(layer_rows)
    layer_curves.insert(0, "model_key", model_key)
    layer_curves.insert(1, "condition", condition)
    layer_curves.insert(2, "checkpoint", "im_end")
    return ChoiceControlResult(predictions, selections, layer_curves)
