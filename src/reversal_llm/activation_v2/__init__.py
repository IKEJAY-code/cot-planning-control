"""Leakage-safe activation encoding for model-v2 behavioral quantities."""

from .data import (
    CONTROLLERS,
    AlignedSession,
    TargetSplit,
    align_activation_session,
    audit_activation_row_catalog,
    build_history_design,
    build_nuisance_design,
    load_target_split,
)
from .choice_control import ChoiceControlResult, run_choice_control_outer_fold
from .probe import ProbeResult, activation_residual_pca, run_outer_fold_probe
from .summary import (
    audit_complete_oof,
    bootstrap_cell_means,
    matched_checkpoint_contrasts,
    session_partial_r2,
)

__all__ = [
    "CONTROLLERS",
    "ChoiceControlResult",
    "AlignedSession",
    "TargetSplit",
    "align_activation_session",
    "audit_activation_row_catalog",
    "build_history_design",
    "build_nuisance_design",
    "load_target_split",
    "ProbeResult",
    "activation_residual_pca",
    "run_outer_fold_probe",
    "audit_complete_oof",
    "bootstrap_cell_means",
    "matched_checkpoint_contrasts",
    "session_partial_r2",
    "run_choice_control_outer_fold",
]
