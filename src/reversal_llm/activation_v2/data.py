"""Fail-closed alignment of fold-local model-v2 targets and activations."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from reversal_llm.artifact_paths import BaselineArtifacts


CONTROLLERS = ("mbr", "mfr", "mbc", "mfc")
SPLITS = ("train", "test")
CHECKPOINTS = {
    "cot": ("assistant", "think_end", "im_end"),
    "nocot": ("assistant", "im_end"),
}
RUN_CELL_NAMES = {
    "qwen3_14b": "hosted_vllm_qwen3-14b",
    "gemma4_12b": "hosted_vllm_gemma-4-12b-it",
    "glm47_flash": "hosted_vllm_glm-4.7-flash",
    "qwen35_35b_a3b": "hosted_vllm_qwen3.5-35b-a3b",
}


@dataclass(frozen=True)
class TargetSplit:
    """One behavioral outer-fold split, flattened to trial rows."""

    model_key: str
    condition: str
    outer_fold: int
    split: str
    source: Path
    frame: pd.DataFrame


@dataclass(frozen=True)
class AlignedSession:
    """One checkpoint aligned one-to-one with behavioral target rows."""

    model_key: str
    condition: str
    checkpoint: str
    global_session_index: int
    environment_seed: int
    frame: pd.DataFrame
    activations: np.ndarray
    layers: np.ndarray


def _target_file(
    run_root: Path,
    model_key: str,
    condition: str,
    outer_fold: int,
    split: str,
) -> Path:
    if model_key not in RUN_CELL_NAMES:
        raise ValueError(f"Unknown model key {model_key!r}")
    if condition not in CHECKPOINTS:
        raise ValueError(f"Unknown condition {condition!r}")
    if outer_fold not in range(5):
        raise ValueError("outer_fold must be in 0,...,4")
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}")
    cell = run_root / "cells" / f"{RUN_CELL_NAMES[model_key]}__{condition}"
    matches = sorted(
        (cell / f"outer_{outer_fold}" / "full").glob(
            f"K*/outer_refit/activation_targets_{split}.npz"
        )
    )
    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected exactly one full target file for {model_key} {condition} "
            f"outer {outer_fold} {split}; found {len(matches)}"
        )
    return matches[0]


def _constant_session_vector(values: np.ndarray, *, name: str) -> np.ndarray:
    if values.ndim != 2:
        raise ValueError(f"{name} must have session x trial shape")
    if not np.all(values == values[:, :1]):
        raise ValueError(f"{name} changes within a session")
    return values[:, 0]


def load_target_split(
    run_root: str | Path,
    model_key: str,
    condition: str,
    outer_fold: int,
    split: Literal["train", "test"],
    *,
    sessions_per_cell: int = 50,
    trials_per_session: int = 250,
) -> TargetSplit:
    """Load and validate one frozen fold-local activation-target payload."""

    source = _target_file(Path(run_root), model_key, condition, outer_fold, split)
    with np.load(source, allow_pickle=False) as archive:
        required = {
            "global_session_index",
            "environment_seed",
            "round",
            "a1",
            "s2",
            "a2",
            "reward",
            "d1",
            "d2",
            "advice1_scaled",
            "effective_contribution1",
            "q2_prechoice",
            "stage1_choice_probability_positive",
            "canonical_mapping_code",
        }
        missing = required.difference(archive.files)
        if missing:
            raise ValueError(f"Target payload lacks fields: {sorted(missing)}")
        arrays = {key: np.asarray(archive[key]) for key in required}

    expected_sessions = sessions_per_cell // 5
    if split == "train":
        expected_sessions = sessions_per_cell - expected_sessions
    base_shape = (expected_sessions, trials_per_session)
    for name in ("global_session_index", "environment_seed", "round", "a1", "s2", "a2", "reward", "d1", "d2", "stage1_choice_probability_positive", "canonical_mapping_code"):
        if arrays[name].shape != base_shape:
            raise ValueError(f"{name} has shape {arrays[name].shape}; expected {base_shape}")
    for name in ("advice1_scaled", "effective_contribution1"):
        if arrays[name].shape != (*base_shape, 4):
            raise ValueError(f"{name} has shape {arrays[name].shape}; expected {(*base_shape, 4)}")
    if arrays["q2_prechoice"].shape != (*base_shape, 2, 2):
        raise ValueError("q2_prechoice must have session x trial x state x action shape")
    if any(not np.isfinite(value).all() for value in arrays.values()):
        raise ValueError("Target payload contains nonfinite values")

    global_sessions = _constant_session_vector(
        arrays["global_session_index"], name="global_session_index"
    ).astype(int)
    environment_seeds = _constant_session_vector(
        arrays["environment_seed"], name="environment_seed"
    ).astype(int)
    if len(np.unique(global_sessions)) != expected_sessions:
        raise ValueError("Target payload contains duplicate global sessions")
    expected_test = global_sessions % 5 == outer_fold
    if split == "test" and not expected_test.all():
        raise ValueError("Outer-test target payload violates frozen modulo-5 assignment")
    if split == "train" and expected_test.any():
        raise ValueError("Outer-training target payload contains outer-test sessions")
    expected_rounds = np.arange(1, trials_per_session + 1)
    if not np.all(arrays["round"] == expected_rounds[None, :]):
        raise ValueError("Target rounds are not complete and ordered 1,...,T")
    if not np.isin(arrays["a1"], (0, 1)).all():
        raise ValueError("a1 must be coded KIP=0, LUM=1")
    if not np.isin(arrays["d1"], (-1, 1)).all():
        raise ValueError("d1 must be a signed display-position indicator")

    rows: dict[str, np.ndarray] = {
        "global_session_index": arrays["global_session_index"].reshape(-1),
        "environment_seed": arrays["environment_seed"].reshape(-1),
        "round": arrays["round"].reshape(-1),
        "a1": arrays["a1"].reshape(-1),
        "s2": arrays["s2"].reshape(-1),
        "a2": arrays["a2"].reshape(-1),
        "reward": arrays["reward"].reshape(-1),
        "d1": arrays["d1"].reshape(-1),
        "d2": arrays["d2"].reshape(-1),
        "stage1_choice_probability_positive": arrays[
            "stage1_choice_probability_positive"
        ].reshape(-1),
        "canonical_mapping_code": arrays["canonical_mapping_code"].reshape(-1),
    }
    for index, controller in enumerate(CONTROLLERS):
        rows[f"advice_{controller}"] = arrays["advice1_scaled"][..., index].reshape(-1)
        rows[f"effective_{controller}"] = arrays["effective_contribution1"][
            ..., index
        ].reshape(-1)
    q2 = arrays["q2_prechoice"]
    rows["q2_state0_contrast"] = (q2[..., 0, 1] - q2[..., 0, 0]).reshape(-1)
    rows["q2_state1_contrast"] = (q2[..., 1, 1] - q2[..., 1, 0]).reshape(-1)
    frame = pd.DataFrame(rows).sort_values(
        ["global_session_index", "round"], ignore_index=True
    )
    if frame.duplicated(["global_session_index", "round"]).any():
        raise ValueError("Target payload has duplicate session-round keys")
    return TargetSplit(model_key, condition, outer_fold, split, source, frame)


def _activation_paths(
    baseline: BaselineArtifacts,
    model_key: str,
    condition: str,
    global_session_index: int,
) -> tuple[Path, Path]:
    root = baseline.activations(model_key, condition) / condition
    stem = f"session_{global_session_index:03d}"
    return root / f"{stem}.npz", root / f"{stem}_rows.csv"


def audit_activation_row_catalog(
    baseline: BaselineArtifacts,
    model_key: str,
    condition: str,
    *,
    sessions_per_cell: int = 50,
    trials_per_session: int = 250,
) -> pd.DataFrame:
    """Validate checkpoint coverage without loading the large activation arrays."""

    rows = []
    for session_id in range(sessions_per_cell):
        npz_path, rows_path = _activation_paths(
            baseline, model_key, condition, session_id
        )
        if not npz_path.is_file() or not rows_path.is_file():
            raise FileNotFoundError(f"Missing activation pair: {npz_path}, {rows_path}")
        frame = pd.read_csv(rows_path)
        required = {
            "row_index",
            "condition",
            "global_session_index",
            "phase",
            "round",
            "step",
            "choice",
            "valid_response",
            "target_token_type",
        }
        missing = required.difference(frame.columns)
        if missing:
            raise ValueError(f"Activation row table lacks columns: {sorted(missing)}")
        if frame["row_index"].duplicated().any() or not np.array_equal(
            np.sort(frame["row_index"].to_numpy(dtype=int)), np.arange(len(frame))
        ):
            raise ValueError("Activation row_index must cover the array rows exactly")
        if not frame["condition"].eq(condition).all():
            raise ValueError("Activation row condition disagrees with its catalog cell")
        if not frame["global_session_index"].eq(session_id).all():
            raise ValueError("Activation row global session disagrees with its filename")
        if not frame["phase"].eq("train").all() or not frame[
            "valid_response"
        ].astype(bool).all():
            raise ValueError("Activation catalog contains a non-training or invalid row")
        for stage in ("first", "second"):
            stage_rows = frame.loc[frame["step"].eq(stage)]
            expected_choices = {"KIP", "LUM"} if stage == "first" else {
                "DAX",
                "FEN",
                "MOP",
                "ZIG",
            }
            if not set(stage_rows["choice"]).issubset(expected_choices):
                raise ValueError(f"Activation catalog contains an unknown {stage} choice")
            for checkpoint in CHECKPOINTS[condition]:
                checkpoint_rows = stage_rows.loc[
                    stage_rows["target_token_type"].eq(checkpoint)
                ]
                if len(checkpoint_rows) != trials_per_session:
                    raise ValueError(
                        f"{model_key} {condition} session {session_id} {stage} "
                        f"{checkpoint} has {len(checkpoint_rows)} rows"
                    )
                if set(checkpoint_rows["round"].astype(int)) != set(
                    range(1, trials_per_session + 1)
                ):
                    raise ValueError("Activation checkpoint rounds are incomplete")
                rows.append(
                    {
                        "model_key": model_key,
                        "condition": condition,
                        "global_session_index": session_id,
                        "stage": stage,
                        "checkpoint": checkpoint,
                        "n_rows": len(checkpoint_rows),
                    }
                )
    return pd.DataFrame(rows)


def align_activation_session(
    baseline: BaselineArtifacts,
    targets: TargetSplit,
    global_session_index: int,
    checkpoint: str,
) -> AlignedSession:
    """Load one activation file and require exact Stage-1 target alignment."""

    if checkpoint not in CHECKPOINTS[targets.condition]:
        raise ValueError(
            f"Checkpoint {checkpoint!r} is unavailable for {targets.condition}"
        )
    target_rows = targets.frame.loc[
        targets.frame["global_session_index"].eq(global_session_index)
    ].copy()
    if target_rows.empty:
        raise ValueError(f"Session {global_session_index} is not in this target split")
    npz_path, rows_path = _activation_paths(
        baseline,
        targets.model_key,
        targets.condition,
        global_session_index,
    )
    if not npz_path.is_file() or not rows_path.is_file():
        raise FileNotFoundError(f"Missing activation pair: {npz_path}, {rows_path}")
    activation_rows = pd.read_csv(rows_path)
    required = {
        "row_index",
        "condition",
        "global_session_index",
        "phase",
        "round",
        "step",
        "choice",
        "valid_response",
        "target_token_type",
        "token_position",
        "sequence_length",
    }
    missing = required.difference(activation_rows.columns)
    if missing:
        raise ValueError(f"Activation row table lacks columns: {sorted(missing)}")
    if activation_rows["row_index"].duplicated().any():
        raise ValueError("Activation row_index is not unique")
    keep = (
        activation_rows["condition"].eq(targets.condition)
        & activation_rows["global_session_index"].eq(global_session_index)
        & activation_rows["phase"].eq("train")
        & activation_rows["step"].eq("first")
        & activation_rows["target_token_type"].eq(checkpoint)
        & activation_rows["valid_response"].astype(bool)
    )
    selected = activation_rows.loc[keep].copy().sort_values("round")
    if len(selected) != len(target_rows):
        raise ValueError(
            f"Activation checkpoint has {len(selected)} rows; expected {len(target_rows)}"
        )
    if selected.duplicated(["global_session_index", "round"]).any():
        raise ValueError("Activation rows duplicate a session-round key")
    selected_choice = selected["choice"].map({"KIP": 0, "LUM": 1})
    if selected_choice.isna().any():
        raise ValueError("Activation rows contain an unknown Stage-1 choice label")

    merged = target_rows.merge(
        selected[
            [
                "global_session_index",
                "round",
                "row_index",
                "token_position",
                "sequence_length",
                "choice",
            ]
        ],
        on=["global_session_index", "round"],
        how="outer",
        validate="one_to_one",
        indicator=True,
    )
    if not merged["_merge"].eq("both").all():
        raise ValueError("Activation and target session-round keys do not match exactly")
    merged = merged.drop(columns="_merge").sort_values("round", ignore_index=True)
    mapped_choice = merged["choice"].map({"KIP": 0, "LUM": 1}).to_numpy(dtype=int)
    if not np.array_equal(mapped_choice, merged["a1"].to_numpy(dtype=int)):
        raise ValueError("Activation choice labels disagree with behavioral targets")

    with np.load(npz_path, allow_pickle=False) as archive:
        if set(("activations", "layers")).difference(archive.files):
            raise ValueError("Activation NPZ lacks activations or layers")
        all_activations = np.asarray(archive["activations"])
        layers = np.asarray(archive["layers"], dtype=int)
    if len(activation_rows) != all_activations.shape[0]:
        raise ValueError("Activation array and row table lengths differ")
    if all_activations.ndim != 3 or all_activations.shape[1] != len(layers):
        raise ValueError("Activation array must have row x layer x hidden shape")
    take = merged["row_index"].to_numpy(dtype=int)
    if (take < 0).any() or (take >= len(all_activations)).any():
        raise ValueError("Activation row_index is out of bounds")
    activations = np.asarray(all_activations[take])
    if not np.isfinite(activations).all():
        raise ValueError("Aligned activations contain nonfinite values")
    seeds = merged["environment_seed"].unique()
    if len(seeds) != 1:
        raise ValueError("Environment seed changes within aligned session")
    return AlignedSession(
        targets.model_key,
        targets.condition,
        checkpoint,
        global_session_index,
        int(seeds[0]),
        merged,
        activations,
        layers,
    )


def build_nuisance_design(frame: pd.DataFrame, *, trials_per_session: int = 250) -> pd.DataFrame:
    """Build prespecified current-trial nuisance regressors without fitting."""

    required = {"a1", "d1", "round", "token_position", "sequence_length"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Nuisance design lacks source columns: {sorted(missing)}")
    round_value = frame["round"].to_numpy(dtype=float)
    if ((round_value < 1) | (round_value > trials_per_session)).any():
        raise ValueError("round is outside the prespecified session range")
    round_unit = (round_value - 1.0) / (trials_per_session - 1.0)
    return pd.DataFrame(
        {
            "intercept": np.ones(len(frame)),
            "display_stage1": frame["d1"].to_numpy(dtype=float),
            "choice_stage1": 2.0 * frame["a1"].to_numpy(dtype=float) - 1.0,
            "round_linear": round_unit,
            "round_quadratic": round_unit**2,
            "round_log": np.log1p(round_value) / np.log1p(trials_per_session),
            "token_position": frame["token_position"].to_numpy(dtype=float),
            "sequence_length": frame["sequence_length"].to_numpy(dtype=float),
        },
        index=frame.index,
    )


def _pretrial_ewma(values: np.ndarray, half_life: int) -> np.ndarray:
    decay = 0.5 ** (1.0 / float(half_life))
    output = np.zeros_like(values, dtype=float)
    trace = 0.0
    for index, value in enumerate(values):
        output[index] = trace
        trace = decay * trace + (1.0 - decay) * float(value)
    return output


def build_history_design(
    frame: pd.DataFrame,
    *,
    lags: tuple[int, ...] = (1, 2, 3, 4, 5),
    half_lives: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64),
) -> pd.DataFrame:
    """Build history-only features separately within every complete session."""

    required = {"global_session_index", "round", "a1", "s2", "a2", "reward"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"History design lacks source columns: {sorted(missing)}")
    if not lags or min(lags) < 1 or not half_lives or min(half_lives) < 1:
        raise ValueError("lags and half_lives must contain positive integers")
    pieces: list[pd.DataFrame] = []
    for _, session in frame.groupby("global_session_index", sort=True):
        session = session.sort_values("round")
        rounds = session["round"].to_numpy(dtype=int)
        if len(np.unique(rounds)) != len(rounds) or not np.all(np.diff(rounds) == 1):
            raise ValueError("History features require complete consecutive rounds")
        a1 = 2.0 * session["a1"].to_numpy(dtype=float) - 1.0
        s2 = 2.0 * session["s2"].to_numpy(dtype=float) - 1.0
        a2 = 2.0 * session["a2"].to_numpy(dtype=float) - 1.0
        reward = 2.0 * session["reward"].to_numpy(dtype=float) - 1.0
        transition_match = np.where(
            session["a1"].to_numpy(dtype=int) == session["s2"].to_numpy(dtype=int),
            1.0,
            -1.0,
        )
        signals = {
            "a1": a1,
            "s2": s2,
            "a2": a2,
            "reward": reward,
            "transition_match": transition_match,
            "reward_x_a1": reward * a1,
            "reward_x_transition": reward * transition_match,
        }
        columns: dict[str, np.ndarray] = {}
        for lag in lags:
            for name, values in signals.items():
                shifted = np.zeros_like(values)
                shifted[lag:] = values[:-lag]
                columns[f"lag{lag}_{name}"] = shifted
        for half_life in half_lives:
            for name, values in signals.items():
                columns[f"ewma{half_life}_{name}"] = _pretrial_ewma(values, half_life)
        pieces.append(pd.DataFrame(columns, index=session.index))
    design = pd.concat(pieces).sort_index()
    if len(design) != len(frame) or not design.index.equals(frame.index):
        raise ValueError("History design did not preserve trial rows")
    return design
