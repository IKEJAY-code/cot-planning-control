"""Mechanical evaluation of the frozen state-reporting gates."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import combinations
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .alignment import (
    PROFILE_FIELDS,
    audit_restart_alignment,
    canonical_order,
    controller_profiles,
    normalized_profiles,
)
from .config import load_yaml
from .data import TrialDataset
from .fit import FitResult


@dataclass(frozen=True)
class FoldStateGate:
    outer_fold: int
    k: int
    canonical_permutation: tuple[int, ...]
    stable_restart_fraction: float
    restart_gate_pass: bool


@dataclass(frozen=True)
class CellStateGate:
    pass_gate: bool
    recovery_pass: bool
    same_k_pass: bool
    restart_pass: bool
    cross_fold_profile_pass: bool
    minimum_cross_fold_cosine: float | None
    folds: tuple[FoldStateGate, ...]
    canonical_profiles: tuple[np.ndarray, ...]

    def serializable(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["canonical_profiles"] = [profile.tolist() for profile in self.canonical_profiles]
        return payload


@dataclass(frozen=True)
class CrossModelProfileComparison:
    condition: str
    outer_fold: int
    state_rank: int
    first_model: str
    second_model: str
    cosine: float


@dataclass(frozen=True)
class CrossModelSemanticGate:
    pass_gate: bool
    complete_design_pass: bool
    prerequisite_gates_pass: bool
    fixed_k_pass: bool
    required_k: int
    minimum_required_cosine: float
    rank_pass: tuple[bool, ...]
    minimum_cosine_by_rank: tuple[float | None, ...]
    comparisons: tuple[CrossModelProfileComparison, ...]
    failures: tuple[str, ...]

    def serializable(self) -> dict[str, Any]:
        return asdict(self)


def _recovery_pass(metrics: dict[str, Any], acceptance: dict[str, Any]) -> bool:
    return bool(
        metrics.get("ari", -np.inf) >= float(acceptance["state_ari_min"])
        and metrics.get("occupancy_mae", np.inf) <= float(acceptance["occupancy_mae_max"])
        and metrics.get("self_transition_mae", np.inf)
        <= float(acceptance["self_transition_mae_max"])
        and metrics.get("valid_replicate_fraction", 0.0)
        >= float(acceptance["minimum_valid_replicate_fraction"])
    )


def evaluate_cell_state_gate(
    fits: list[FitResult],
    training_datasets: list[TrialDataset],
    *,
    recovery_by_signal: dict[str, dict[str, Any]],
    acceptance: dict[str, Any],
    minimum_profile_cosine: float = 0.95,
    minimum_restart_path_ari: float = 0.80,
) -> CellStateGate:
    if len(fits) != 5 or len(training_datasets) != 5:
        raise ValueError("A frozen cell gate requires all five outer-training fits")
    recovery_pass = all(
        _recovery_pass(recovery_by_signal.get(signal, {}), acceptance)
        for signal in ("moderate", "strong")
    )
    same_k_pass = len({fit.k for fit in fits}) == 1
    fold_rows: list[FoldStateGate] = []
    profile_rows: list[np.ndarray] = []
    for outer, (fit, dataset) in enumerate(zip(fits, training_datasets, strict=True)):
        audit = audit_restart_alignment(
            fit,
            dataset,
            minimum_cosine=minimum_profile_cosine,
            minimum_path_ari=minimum_restart_path_ari,
        )
        stable_fraction = sum(row.stable for row in audit) / len(fit.restarts)
        profiles = controller_profiles(fit)
        order = canonical_order(profiles)
        canonical = normalized_profiles(profiles[order])
        profile_rows.append(canonical)
        fold_rows.append(
            FoldStateGate(
                outer_fold=outer,
                k=fit.k,
                canonical_permutation=tuple(int(value) for value in order),
                stable_restart_fraction=float(stable_fraction),
                restart_gate_pass=stable_fraction >= 0.80,
            )
        )
    restart_pass = all(row.restart_gate_pass for row in fold_rows)
    cross_fold_cosines: list[float] = []
    if same_k_pass:
        for first, second in combinations(profile_rows, 2):
            cross_fold_cosines.extend(np.sum(first * second, axis=1).tolist())
    minimum_cross_fold = min(cross_fold_cosines) if cross_fold_cosines else None
    cross_fold_pass = bool(
        same_k_pass
        and minimum_cross_fold is not None
        and minimum_cross_fold >= minimum_profile_cosine
    )
    return CellStateGate(
        pass_gate=recovery_pass and same_k_pass and restart_pass and cross_fold_pass,
        recovery_pass=recovery_pass,
        same_k_pass=same_k_pass,
        restart_pass=restart_pass,
        cross_fold_profile_pass=cross_fold_pass,
        minimum_cross_fold_cosine=minimum_cross_fold,
        folds=tuple(fold_rows),
        canonical_profiles=tuple(profile_rows),
    )


def evaluate_condition_alignment_gate(
    first: CellStateGate,
    second: CellStateGate,
    *,
    minimum_profile_cosine: float = 0.95,
) -> dict[str, Any]:
    same_k = {fold.k for fold in first.folds} == {fold.k for fold in second.folds}
    matched_fold_cosines: list[float] = []
    if first.pass_gate and second.pass_gate and same_k:
        for profile_first, profile_second in zip(
            first.canonical_profiles, second.canonical_profiles, strict=True
        ):
            matched_fold_cosines.extend(
                np.sum(profile_first * profile_second, axis=1).tolist()
            )
    minimum = min(matched_fold_cosines) if matched_fold_cosines else None
    passed = bool(
        first.pass_gate
        and second.pass_gate
        and same_k
        and minimum is not None
        and minimum >= minimum_profile_cosine
    )
    return {
        "pass_gate": passed,
        "both_cell_gates_pass": first.pass_gate and second.pass_gate,
        "same_k_pass": same_k,
        "minimum_matched_outer_fold_profile_cosine": minimum,
        "minimum_required_cosine": minimum_profile_cosine,
    }


def _canonical_profiles_by_outer_fold(gate: CellStateGate) -> dict[int, np.ndarray]:
    if len(gate.folds) != len(gate.canonical_profiles):
        raise ValueError("Fold records and canonical profiles must have equal length")
    profiles: dict[int, np.ndarray] = {}
    for fold, profile in zip(gate.folds, gate.canonical_profiles, strict=True):
        if fold.outer_fold in profiles:
            raise ValueError(f"Duplicate outer fold {fold.outer_fold} in cell state gate")
        profiles[fold.outer_fold] = np.asarray(profile, dtype=np.float64)
    return profiles


def evaluate_cross_model_semantic_alignment_gate(
    gates_by_model: dict[str, dict[str, CellStateGate]],
    *,
    required_models: Sequence[str],
    required_conditions: Sequence[str] = ("cot", "nocot"),
    required_outer_folds: Sequence[int] = (0, 1, 2, 3, 4),
    required_k: int = 5,
    minimum_profile_cosine: float = 0.95,
) -> CrossModelSemanticGate:
    """Gate shared state semantics without selecting a cross-model reference.

    The function compares the same independently assigned canonical rank for
    every unordered model pair, separately within condition and matched outer
    fold. It never averages profiles and never rematches states across models.
    """

    models = tuple(required_models)
    conditions = tuple(required_conditions)
    outer_folds = tuple(int(value) for value in required_outer_folds)
    failures: list[str] = []

    if len(models) < 2 or len(set(models)) != len(models):
        raise ValueError("required_models must contain at least two unique models")
    if not conditions or len(set(conditions)) != len(conditions):
        raise ValueError("required_conditions must be non-empty and unique")
    if not outer_folds or len(set(outer_folds)) != len(outer_folds):
        raise ValueError("required_outer_folds must be non-empty and unique")
    if required_k < 2:
        raise ValueError("The cross-model semantic gate requires K >= 2")

    complete_design = set(gates_by_model) == set(models)
    if not complete_design:
        failures.append("model_set_mismatch")

    cells: dict[tuple[str, str], CellStateGate] = {}
    for model in models:
        by_condition = gates_by_model.get(model, {})
        if set(by_condition) != set(conditions):
            complete_design = False
            failures.append(f"condition_set_mismatch:{model}")
            continue
        for condition in conditions:
            cells[(model, condition)] = by_condition[condition]

    profiles_by_cell: dict[tuple[str, str], dict[int, np.ndarray]] = {}
    fixed_k_pass = complete_design
    prerequisite_pass = complete_design
    if complete_design:
        for key, gate in cells.items():
            prerequisite_pass = prerequisite_pass and gate.pass_gate
            try:
                profiles = _canonical_profiles_by_outer_fold(gate)
            except ValueError as error:
                complete_design = False
                failures.append(f"invalid_fold_profiles:{key[0]}:{key[1]}:{error}")
                continue
            profiles_by_cell[key] = profiles
            if set(profiles) != set(outer_folds):
                complete_design = False
                failures.append(f"outer_fold_set_mismatch:{key[0]}:{key[1]}")
            cell_ks = {fold.k for fold in gate.folds}
            if cell_ks != {required_k}:
                fixed_k_pass = False
                failures.append(f"required_k_mismatch:{key[0]}:{key[1]}")
            for outer_fold, profile in profiles.items():
                if profile.shape != (required_k, 4) or not np.all(np.isfinite(profile)):
                    complete_design = False
                    failures.append(
                        f"invalid_profile_shape_or_value:{key[0]}:{key[1]}:{outer_fold}"
                    )
                elif not np.allclose(
                    np.linalg.norm(profile, axis=1), 1.0, rtol=0.0, atol=1e-8
                ):
                    complete_design = False
                    failures.append(
                        f"invalid_profile_normalization:{key[0]}:{key[1]}:{outer_fold}"
                    )

        if complete_design:
            for model in models:
                first = cells[(model, conditions[0])]
                for condition in conditions[1:]:
                    condition_gate = evaluate_condition_alignment_gate(
                        first,
                        cells[(model, condition)],
                        minimum_profile_cosine=minimum_profile_cosine,
                    )
                    if not condition_gate["pass_gate"]:
                        prerequisite_pass = False
                        failures.append(f"condition_alignment_failed:{model}:{condition}")

    comparisons: list[CrossModelProfileComparison] = []
    minimum_by_rank: list[float | None] = [None] * required_k
    if complete_design and fixed_k_pass:
        cosine_by_rank: list[list[float]] = [[] for _ in range(required_k)]
        for condition in conditions:
            for outer_fold in outer_folds:
                for first_model, second_model in combinations(models, 2):
                    first = profiles_by_cell[(first_model, condition)][outer_fold]
                    second = profiles_by_cell[(second_model, condition)][outer_fold]
                    cosines = np.sum(first * second, axis=1)
                    for state_rank, cosine in enumerate(cosines, start=1):
                        value = float(cosine)
                        cosine_by_rank[state_rank - 1].append(value)
                        comparisons.append(
                            CrossModelProfileComparison(
                                condition=condition,
                                outer_fold=outer_fold,
                                state_rank=state_rank,
                                first_model=first_model,
                                second_model=second_model,
                                cosine=value,
                            )
                        )
        minimum_by_rank = [min(values) if values else None for values in cosine_by_rank]

    rank_pass = tuple(
        bool(
            complete_design
            and prerequisite_pass
            and fixed_k_pass
            and value is not None
            and value >= minimum_profile_cosine
        )
        for value in minimum_by_rank
    )
    for state_rank, passed in enumerate(rank_pass, start=1):
        if not passed:
            failures.append(f"state_rank_failed:{state_rank}")

    return CrossModelSemanticGate(
        pass_gate=all(rank_pass),
        complete_design_pass=complete_design,
        prerequisite_gates_pass=prerequisite_pass,
        fixed_k_pass=fixed_k_pass,
        required_k=required_k,
        minimum_required_cosine=minimum_profile_cosine,
        rank_pass=rank_pass,
        minimum_cosine_by_rank=tuple(minimum_by_rank),
        comparisons=tuple(comparisons),
        failures=tuple(dict.fromkeys(failures)),
    )


def evaluate_frozen_cross_model_semantic_alignment_gate(
    gates_by_model: dict[str, dict[str, CellStateGate]],
    contract_path: str | Path = "configs/model_v2_cross_model_semantic_alignment.yaml",
) -> CrossModelSemanticGate:
    """Evaluate the issue-24 paper gate from its tracked immutable contract."""

    contract = load_yaml(contract_path)
    if (
        contract.get("contract") != "model_v2_cross_model_semantic_alignment"
        or contract.get("status") != "frozen_for_validation"
        or contract.get("issue") != 24
    ):
        raise ValueError("The selected file is not the frozen issue-24 alignment contract")
    design = contract["required_design"]
    profile = contract["profile"]
    comparison = contract["cross_model_comparison"]
    if tuple(profile["fields"]) != PROFILE_FIELDS:
        raise ValueError("Cross-model contract changed the frozen controller profile fields")
    expected_rules = {
        "model_status": "equal_no_reference_model",
        "candidate": "full",
    }
    if any(design.get(field) != value for field, value in expected_rules.items()):
        raise ValueError("Cross-model contract changed the equal-model full-fit scope")
    if (
        comparison.get("pairing") != "all_six_unordered_model_pairs"
        or comparison.get("state_matching")
        != "same_canonical_rank_without_cross_model_rematching"
        or comparison.get("profile_averaging_before_comparison") != "forbidden"
        or comparison.get("reference_model") != "none"
    ):
        raise ValueError("Cross-model contract changed a frozen anti-rematching rule")
    return evaluate_cross_model_semantic_alignment_gate(
        gates_by_model,
        required_models=tuple(design["models"]),
        required_conditions=tuple(design["conditions"]),
        required_outer_folds=tuple(design["outer_folds"]),
        required_k=int(design["k"]),
        minimum_profile_cosine=float(comparison["minimum_cosine"]),
    )


def materialize_activation_state_targets(
    raw_diagnostic_path: str | Path,
    output_path: str | Path,
    *,
    gate: CellStateGate,
    outer_fold: int,
) -> None:
    """Create predictive state targets only after the frozen gate has passed."""

    if not gate.pass_gate:
        raise PermissionError("State-probability activation targets are blocked by the state gate")
    matching_folds = [fold for fold in gate.folds if fold.outer_fold == outer_fold]
    if len(matching_folds) != 1 or not matching_folds[0].restart_gate_pass:
        raise ValueError(f"Cell state gate has no passing record for outer fold {outer_fold}")
    canonical_permutation = matching_folds[0].canonical_permutation
    raw = np.load(raw_diagnostic_path)
    predictive = raw["predictive_state_probability"][:, :, list(canonical_permutation)]
    np.savez_compressed(
        output_path,
        global_session_index=raw["global_session_index"],
        environment_seed=raw["environment_seed"],
        round=raw["round"],
        predictive_canonical_state_probability=predictive,
        state_target_scope=np.asarray("prechoice_predictive_probability"),
    )
