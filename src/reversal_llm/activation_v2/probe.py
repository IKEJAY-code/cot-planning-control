"""Nested, outer-session-held-out linear encoding analysis."""

from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Callable
from typing import Any, Literal, Sequence

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge

from .data import AlignedSession, build_history_design, build_nuisance_design


NegativeControl = Literal["none", "row_permutation", "session_permutation"]
NEGATIVE_CONTROLS: tuple[NegativeControl, ...] = (
    "none",
    "row_permutation",
    "session_permutation",
)


@dataclass(frozen=True)
class ProbeResult:
    """Paper-facing OOF predictions plus selection and diagnostic layer curves."""

    predictions: pd.DataFrame
    selections: pd.DataFrame
    layer_curves: pd.DataFrame


def _stack_sessions(
    sessions: Sequence[AlignedSession],
) -> tuple[pd.DataFrame, np.ndarray]:
    if not sessions:
        raise ValueError("At least one aligned session is required")
    layers = np.asarray(sessions[0].layers, dtype=int)
    checkpoints = {session.checkpoint for session in sessions}
    conditions = {session.condition for session in sessions}
    models = {session.model_key for session in sessions}
    global_sessions = [session.global_session_index for session in sessions]
    if len(checkpoints) != 1 or len(conditions) != 1 or len(models) != 1:
        raise ValueError("Probe sessions must belong to one model-condition-checkpoint cell")
    if len(set(global_sessions)) != len(global_sessions):
        raise ValueError("Probe input duplicates a global session")
    for session in sessions:
        if not np.array_equal(session.layers, layers):
            raise ValueError("Probe sessions have inconsistent layer grids")
        if session.activations.shape[:2] != (len(session.frame), len(layers)):
            raise ValueError("Probe activation shape does not match rows and layers")
    frame = pd.concat([session.frame for session in sessions], ignore_index=True)
    if frame.duplicated(["global_session_index", "round"]).any():
        raise ValueError("Stacked probe rows duplicate a trial key")
    return frame, layers


def _designs(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    nuisance = build_nuisance_design(frame)
    history = build_history_design(frame)
    combined = pd.concat([nuisance, history], axis=1)
    if combined.columns.duplicated().any():
        raise ValueError("Probe design contains duplicate columns")
    return nuisance.to_numpy(dtype=float), combined.to_numpy(dtype=float)


def _scale_design(
    train_design: np.ndarray, test_design: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    mean = train_design.mean(axis=0)
    scale = train_design.std(axis=0)
    constant = scale < 1e-10
    scale[constant] = 1.0
    train_scaled = (train_design - mean) / scale
    test_scaled = (test_design - mean) / scale
    train_scaled[:, constant] = 0.0
    test_scaled[:, constant] = 0.0
    intercept = np.all(np.isclose(train_design, 1.0), axis=0)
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


def _partial_r2_by_session(
    y: np.ndarray,
    baseline: np.ndarray,
    full: np.ndarray,
    sessions: np.ndarray,
) -> tuple[float, float]:
    scores: list[float] = []
    total_baseline = 0.0
    total_full = 0.0
    for session in np.unique(sessions):
        mask = sessions == session
        sse_baseline = float(np.sum((y[mask] - baseline[mask]) ** 2))
        sse_full = float(np.sum((y[mask] - full[mask]) ** 2))
        if sse_baseline > 1e-12:
            scores.append(1.0 - sse_full / sse_baseline)
        total_baseline += sse_baseline
        total_full += sse_full
    mean_score = float(np.mean(scores)) if scores else float("nan")
    pooled_score = (
        1.0 - total_full / total_baseline if total_baseline > 1e-12 else float("nan")
    )
    return mean_score, pooled_score


def _activation_residual_pca_cpu(
    x_train: np.ndarray,
    x_test: np.ndarray,
    design_train: np.ndarray,
    design_test: np.ndarray,
    *,
    components: int,
    power_iterations: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    design_train, design_test = _scale_design(design_train, design_test)
    coefficients = np.linalg.lstsq(design_train, x_train, rcond=None)[0]
    train_residual = x_train - design_train @ coefficients
    test_residual = x_test - design_test @ coefficients
    mean = train_residual.mean(axis=0)
    scale = train_residual.std(axis=0)
    scale[scale < 1e-8] = 1.0
    train_scaled = (train_residual - mean) / scale
    test_scaled = (test_residual - mean) / scale
    n_components = min(components, len(train_scaled) - 1, train_scaled.shape[1])
    if n_components < 1:
        raise ValueError("Activation reduction has no available component")
    pca = PCA(
        n_components=n_components,
        svd_solver="randomized",
        iterated_power=power_iterations,
        random_state=seed,
    )
    return pca.fit_transform(train_scaled), pca.transform(test_scaled)


def _activation_residual_pca_cuda(
    x_train: np.ndarray,
    x_test: np.ndarray,
    design_train: np.ndarray,
    design_test: np.ndarray,
    *,
    components: int,
    power_iterations: int,
    seed: int,
    device: str,
) -> tuple[np.ndarray, np.ndarray]:
    import torch

    torch_device = torch.device(device)
    torch.manual_seed(seed)
    if torch_device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    design_train, design_test = _scale_design(design_train, design_test)
    x_train_t = torch.as_tensor(x_train, dtype=torch.float32, device=torch_device)
    x_test_t = torch.as_tensor(x_test, dtype=torch.float32, device=torch_device)
    b_train = torch.as_tensor(design_train, dtype=torch.float32, device=torch_device)
    b_test = torch.as_tensor(design_test, dtype=torch.float32, device=torch_device)
    gram = b_train.T @ b_train
    coefficients = torch.linalg.pinv(gram) @ (b_train.T @ x_train_t)
    train_residual = x_train_t - b_train @ coefficients
    test_residual = x_test_t - b_test @ coefficients
    mean = train_residual.mean(dim=0)
    scale = train_residual.std(dim=0, correction=0)
    scale = torch.where(scale < 1e-8, torch.ones_like(scale), scale)
    train_scaled = (train_residual - mean) / scale
    test_scaled = (test_residual - mean) / scale
    n_components = min(components, len(train_scaled) - 1, train_scaled.shape[1])
    if n_components < 1:
        raise ValueError("Activation reduction has no available component")
    _, _, axes = torch.pca_lowrank(
        train_scaled,
        q=n_components,
        center=False,
        niter=power_iterations,
    )
    return (
        (train_scaled @ axes).detach().cpu().numpy(),
        (test_scaled @ axes).detach().cpu().numpy(),
    )


def activation_residual_pca(
    x_train: np.ndarray,
    x_test: np.ndarray,
    design_train: np.ndarray,
    design_test: np.ndarray,
    *,
    components: int = 256,
    power_iterations: int = 4,
    seed: int = 20260901,
    device: str = "cpu",
) -> tuple[np.ndarray, np.ndarray]:
    """Residualize and reduce activations using outer-training rows only."""

    inputs = (x_train, x_test, design_train, design_test)
    if any(not np.isfinite(value).all() for value in inputs):
        raise ValueError("Activation reduction received nonfinite values")
    if x_train.ndim != 2 or x_test.ndim != 2 or x_train.shape[1] != x_test.shape[1]:
        raise ValueError("Activation matrices must be train/test rows x common hidden size")
    if design_train.shape[0] != x_train.shape[0] or design_test.shape[0] != x_test.shape[0]:
        raise ValueError("Activation and design row counts differ")
    if device == "cpu":
        return _activation_residual_pca_cpu(
            x_train,
            x_test,
            design_train,
            design_test,
            components=components,
            power_iterations=power_iterations,
            seed=seed,
        )
    return _activation_residual_pca_cuda(
        x_train,
        x_test,
        design_train,
        design_test,
        components=components,
        power_iterations=power_iterations,
        seed=seed,
        device=device,
    )


def _permuted_training_target(
    frame: pd.DataFrame,
    target: str,
    control: NegativeControl,
    seed: int,
) -> np.ndarray:
    values = frame[target].to_numpy(dtype=float)
    if control == "none":
        return values
    rng = np.random.default_rng(seed)
    if control == "row_permutation":
        return values[rng.permutation(len(values))]
    if control != "session_permutation":
        raise ValueError(f"Unknown negative control {control!r}")
    sessions = sorted(frame["global_session_index"].unique())
    destination = rng.permutation(sessions)
    output = np.empty_like(values)
    for source_session, destination_session in zip(sessions, destination, strict=True):
        source_mask = frame["global_session_index"].eq(source_session).to_numpy()
        destination_mask = frame["global_session_index"].eq(destination_session).to_numpy()
        source_values = values[source_mask]
        if source_values.shape != output[destination_mask].shape:
            raise ValueError("Session permutation requires equal trial counts")
        output[destination_mask] = source_values
    return output


def _select_alpha(
    scores: np.ndarray,
    frame: pd.DataFrame,
    design: np.ndarray,
    y: np.ndarray,
    alphas: Sequence[float],
) -> tuple[float, float]:
    sessions = frame["global_session_index"].to_numpy(dtype=int)
    fold_ids = sessions % 5
    unique_folds = sorted(np.unique(fold_ids))
    if len(unique_folds) != 4:
        raise ValueError("Outer-training sessions must contain four remaining fold IDs")
    best_alpha = float("nan")
    best_metric = -np.inf
    for alpha in sorted(float(value) for value in alphas):
        session_scores: list[float] = []
        for fold in unique_folds:
            validation = fold_ids == fold
            training = ~validation
            baseline_train, baseline_validation = _ols_predictions(
                design[training], design[validation], y[training]
            )
            residual_train = y[training] - baseline_train
            ridge = Ridge(alpha=alpha, fit_intercept=True)
            ridge.fit(scores[training], residual_train)
            full_validation = baseline_validation + ridge.predict(scores[validation])
            mean_score, _ = _partial_r2_by_session(
                y[validation],
                baseline_validation,
                full_validation,
                sessions[validation],
            )
            session_scores.append(mean_score)
        metric = float(np.nanmean(session_scores))
        if metric > best_metric + 1e-12:
            best_metric = metric
            best_alpha = alpha
    if not np.isfinite(best_alpha):
        raise RuntimeError("No finite ridge alpha was selected")
    return best_alpha, best_metric


def _select_alphas_multi(
    scores: np.ndarray,
    frame: pd.DataFrame,
    design: np.ndarray,
    y: np.ndarray,
    alphas: Sequence[float],
) -> tuple[np.ndarray, np.ndarray]:
    """Select one alpha per target while sharing each multi-output ridge solve."""

    if y.ndim != 2:
        raise ValueError("Multi-target selection requires a rows x targets matrix")
    sessions = frame["global_session_index"].to_numpy(dtype=int)
    fold_ids = sessions % 5
    unique_folds = sorted(np.unique(fold_ids))
    if len(unique_folds) != 4:
        raise ValueError("Outer-training sessions must contain four remaining fold IDs")
    ordered_alphas = np.asarray(sorted(float(value) for value in alphas), dtype=float)
    fold_scores = np.empty((len(ordered_alphas), len(unique_folds), y.shape[1]))
    for fold_index, fold in enumerate(unique_folds):
        validation = fold_ids == fold
        training = ~validation
        baseline_train, baseline_validation = _ols_predictions(
            design[training], design[validation], y[training]
        )
        residual_train = y[training] - baseline_train
        for alpha_index, alpha in enumerate(ordered_alphas):
            ridge = Ridge(alpha=alpha, fit_intercept=True)
            ridge.fit(scores[training], residual_train)
            predicted = np.asarray(ridge.predict(scores[validation]))
            if predicted.ndim == 1:
                predicted = predicted[:, None]
            full_validation = baseline_validation + predicted
            for target_index in range(y.shape[1]):
                mean_score, _ = _partial_r2_by_session(
                    y[validation, target_index],
                    baseline_validation[:, target_index],
                    full_validation[:, target_index],
                    sessions[validation],
                )
                fold_scores[alpha_index, fold_index, target_index] = mean_score
    mean_scores = np.nanmean(fold_scores, axis=1)
    best_indices = np.zeros(y.shape[1], dtype=int)
    for target_index in range(y.shape[1]):
        best_metric = -np.inf
        for alpha_index in range(len(ordered_alphas)):
            metric = float(mean_scores[alpha_index, target_index])
            if metric > best_metric + 1e-12:
                best_metric = metric
                best_indices[target_index] = alpha_index
    selected = ordered_alphas[best_indices]
    metrics = mean_scores[best_indices, np.arange(y.shape[1])]
    if not np.isfinite(selected).all() or not np.isfinite(metrics).all():
        raise RuntimeError("No finite multi-target ridge alpha was selected")
    return selected, metrics


def run_outer_fold_probe(
    train_sessions: Sequence[AlignedSession],
    test_sessions: Sequence[AlignedSession],
    targets: Sequence[str],
    *,
    outer_fold: int,
    alphas: Sequence[float] = (1e-4, 1e-3, 1e-2, 1e-1, 1, 10, 100, 1000, 10000),
    pca_components: int = 256,
    pca_power_iterations: int = 4,
    seed: int = 20260901,
    device: str = "cpu",
    negative_control: NegativeControl = "none",
    negative_controls: Sequence[NegativeControl] | None = None,
    progress: bool = False,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> ProbeResult:
    """Select layers/alphas inside outer training and score outer-test sessions once."""

    if outer_fold not in range(5):
        raise ValueError("outer_fold must be in 0,...,4")
    train_frame, layers = _stack_sessions(train_sessions)
    test_frame, test_layers = _stack_sessions(test_sessions)
    if not np.array_equal(layers, test_layers):
        raise ValueError("Train and test layer grids differ")
    if (train_frame["global_session_index"] % 5 == outer_fold).any():
        raise ValueError("Outer-training rows contain outer-test sessions")
    if not (test_frame["global_session_index"] % 5 == outer_fold).all():
        raise ValueError("Outer-test rows violate the frozen fold assignment")
    missing = set(targets).difference(train_frame.columns).union(
        set(targets).difference(test_frame.columns)
    )
    if missing:
        raise ValueError(f"Probe target columns are missing: {sorted(missing)}")
    nuisance_train, history_train = _designs(train_frame)
    nuisance_test, history_test = _designs(test_frame)
    train_session_ids = train_frame["global_session_index"].to_numpy(dtype=int)
    test_session_ids = test_frame["global_session_index"].to_numpy(dtype=int)

    controls = (
        tuple(negative_controls) if negative_controls is not None else (negative_control,)
    )
    if not controls or len(set(controls)) != len(controls):
        raise ValueError("negative_controls must be non-empty and unique")
    unknown_controls = set(controls).difference(NEGATIVE_CONTROLS)
    if unknown_controls:
        raise ValueError(f"Unknown negative controls: {sorted(unknown_controls)}")

    target_data: dict[tuple[str, str], dict[str, np.ndarray | float | int]] = {}
    for control in controls:
        for target_index, target in enumerate(targets):
            y_train = _permuted_training_target(
                train_frame,
                target,
                control,
                seed + outer_fold * 1000 + target_index,
            )
            y_test = test_frame[target].to_numpy(dtype=float)
            baseline_train, baseline_test = _ols_predictions(
                history_train, history_test, y_train
            )
            _, nuisance_test_prediction = _ols_predictions(
                nuisance_train, nuisance_test, y_train
            )
            target_data[(control, target)] = {
                "y_train": y_train,
                "y_test": y_test,
                "baseline_train": baseline_train,
                "baseline_test": baseline_test,
                "nuisance_test": nuisance_test_prediction,
                "best_inner": -np.inf,
            }
    target_keys = list(target_data)
    y_train_matrix = np.column_stack(
        [np.asarray(target_data[key]["y_train"]) for key in target_keys]
    )
    y_test_matrix = np.column_stack(
        [np.asarray(target_data[key]["y_test"]) for key in target_keys]
    )
    baseline_train_matrix = np.column_stack(
        [np.asarray(target_data[key]["baseline_train"]) for key in target_keys]
    )
    baseline_test_matrix = np.column_stack(
        [np.asarray(target_data[key]["baseline_test"]) for key in target_keys]
    )

    layer_rows: list[dict[str, float | int | str]] = []
    layer_iterator = enumerate(layers)
    if progress:
        from tqdm.auto import tqdm

        layer_iterator = enumerate(tqdm(layers, desc="activation layers", unit="layer"))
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
            history_train,
            history_test,
            components=pca_components,
            power_iterations=pca_power_iterations,
            seed=seed + outer_fold * 100 + int(layer),
            device=device,
        )
        selected_alphas, inner_metrics = _select_alphas_multi(
            scores_train,
            train_frame,
            history_train,
            y_train_matrix,
            alphas,
        )
        residual_train_matrix = y_train_matrix - baseline_train_matrix
        full_test_matrix = np.empty_like(y_test_matrix)
        for best_alpha in np.unique(selected_alphas):
            columns = np.flatnonzero(selected_alphas == best_alpha)
            ridge = Ridge(alpha=float(best_alpha), fit_intercept=True)
            ridge.fit(scores_train, residual_train_matrix[:, columns])
            predicted = np.asarray(ridge.predict(scores_test))
            if predicted.ndim == 1:
                predicted = predicted[:, None]
            full_test_matrix[:, columns] = baseline_test_matrix[:, columns] + predicted
        for target_index, (control, target) in enumerate(target_keys):
            data = target_data[(control, target)]
            y_test = y_test_matrix[:, target_index]
            best_alpha = float(selected_alphas[target_index])
            inner_metric = float(inner_metrics[target_index])
            full_test = full_test_matrix[:, target_index]
            outer_mean, outer_pooled = _partial_r2_by_session(
                y_test,
                baseline_test_matrix[:, target_index],
                full_test,
                test_session_ids,
            )
            layer_rows.append(
                {
                    "outer_fold": outer_fold,
                    "target": target,
                    "layer": int(layer),
                    "normalized_depth": float(
                        layer_index / max(1, len(layers) - 1)
                    ),
                    "selected_alpha": best_alpha,
                    "inner_mean_session_partial_r2": inner_metric,
                    "outer_mean_session_partial_r2": outer_mean,
                    "outer_pooled_partial_r2": outer_pooled,
                    "negative_control": control,
                }
            )
            if inner_metric > float(data["best_inner"]) + 1e-12:
                data.update(
                    {
                        "best_inner": inner_metric,
                        "selected_alpha": best_alpha,
                        "selected_layer": int(layer),
                        "selected_depth": float(
                            layer_index / max(1, len(layers) - 1)
                        ),
                        "full_test": full_test.copy(),
                        "outer_mean": outer_mean,
                        "outer_pooled": outer_pooled,
                    }
                )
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
    selection_rows: list[dict[str, float | int | str]] = []
    prediction_frames: list[pd.DataFrame] = []
    keys = test_frame[
        ["global_session_index", "environment_seed", "round"]
    ].reset_index(drop=True)
    for control in controls:
        for target in targets:
            data = target_data[(control, target)]
            if "full_test" not in data:
                raise RuntimeError(f"No layer was selected for {control} {target}")
            selection_rows.append(
                {
                    "model_key": model_key,
                    "condition": condition,
                    "checkpoint": checkpoint,
                    "outer_fold": outer_fold,
                    "target": target,
                    "selected_layer": int(data["selected_layer"]),
                    "selected_normalized_depth": float(data["selected_depth"]),
                    "selected_alpha": float(data["selected_alpha"]),
                    "inner_mean_session_partial_r2": float(data["best_inner"]),
                    "outer_mean_session_partial_r2": float(data["outer_mean"]),
                    "outer_pooled_partial_r2": float(data["outer_pooled"]),
                    "negative_control": control,
                }
            )
            target_predictions = keys.copy()
            target_predictions.insert(0, "model_key", model_key)
            target_predictions.insert(1, "condition", condition)
            target_predictions.insert(2, "checkpoint", checkpoint)
            target_predictions["outer_fold"] = outer_fold
            target_predictions["target"] = target
            target_predictions["selected_layer"] = int(data["selected_layer"])
            target_predictions["selected_alpha"] = float(data["selected_alpha"])
            target_predictions["y_true"] = np.asarray(data["y_test"])
            target_predictions["nuisance_prediction"] = np.asarray(
                data["nuisance_test"]
            )
            target_predictions["history_prediction"] = np.asarray(
                data["baseline_test"]
            )
            target_predictions["activation_prediction"] = np.asarray(data["full_test"])
            target_predictions["negative_control"] = control
            prediction_frames.append(target_predictions)
    layer_curves = pd.DataFrame(layer_rows)
    layer_curves.insert(0, "model_key", model_key)
    layer_curves.insert(1, "condition", condition)
    layer_curves.insert(2, "checkpoint", checkpoint)
    return ProbeResult(
        predictions=pd.concat(prediction_frames, ignore_index=True),
        selections=pd.DataFrame(selection_rows),
        layer_curves=layer_curves,
    )
