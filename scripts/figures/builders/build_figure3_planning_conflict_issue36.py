"""Build the frozen panel-level source package for Issue #36 Figure 3."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "paper/source_data/nmi_figures/fig3_planning_conflict_issue36"
ANALYSIS_RELATIVE = Path(
    "model-v2-planning-conflict-analyses/20260908_36_planning-conflict_699ff51"
)
VALIDATION_RELATIVE = Path(
    "model-v2-planning-conflict-validations/20260908_36_planning-conflict_9e16666"
)
EXPECTED_ANALYSIS_MANIFEST_SHA256 = (
    "46c940cf797911d92342284ab7ad6b6e37bc41018fd40b03aaa001113d3c85ad"
)
EXPECTED_VALIDATION_JSON_SHA256 = (
    "099318cea98c08bd6e4e52c021625d1c44783cb617f924740c471a2296041725"
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _artifact_root() -> Path:
    value = os.environ.get("ARTIFACT_ROOT")
    if not value:
        raise RuntimeError("ARTIFACT_ROOT is required to resolve validated Issue #36 artifacts")
    return Path(value).resolve()


def _verify_checksums(root: Path) -> None:
    for line in (root / "checksums.sha256").read_text().splitlines():
        expected, relative = line.split("  ", maxsplit=1)
        path = root / relative
        if not path.exists() or _sha256(path) != expected:
            raise RuntimeError(f"Artifact checksum mismatch: {path}")


def _select(bootstrap: pd.DataFrame, estimands: list[str]) -> pd.DataFrame:
    selected = bootstrap[
        (bootstrap["contrast"] == "cot") & bootstrap["estimand"].isin(estimands)
    ].copy()
    expected = len(estimands) * 5
    if len(selected) != expected:
        raise RuntimeError(f"Expected {expected} CoT source rows, found {len(selected)}")
    return selected.sort_values(["estimand", "scope", "model"], kind="mergesort")


def build() -> Path:
    artifact_root = _artifact_root()
    analysis = artifact_root / ANALYSIS_RELATIVE
    validation = artifact_root / VALIDATION_RELATIVE
    _verify_checksums(analysis)
    _verify_checksums(validation)
    if _sha256(analysis / "checksums.sha256") != EXPECTED_ANALYSIS_MANIFEST_SHA256:
        raise RuntimeError("Issue #36 analysis artifact identity changed")
    if (
        _sha256(validation / "independent_validation.json")
        != EXPECTED_VALIDATION_JSON_SHA256
    ):
        raise RuntimeError("Issue #36 validation artifact identity changed")
    validation_payload = json.loads((validation / "independent_validation.json").read_text())
    if validation_payload.get("status") != "validated":
        raise RuntimeError("Issue #36 independent validation did not pass")

    bootstrap = pd.read_csv(analysis / "matched_cluster_bootstrap.csv")
    sessions = pd.read_csv(analysis / "session_planning_conflict.csv")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    frames = {
        "panel_a_conflict_prevalence.csv": _select(
            bootstrap, ["conflict_trial_fraction"]
        ),
        "panel_b_probability_pull.csv": _select(
            bootstrap,
            [
                "p_planning_action_no_mbr",
                "p_planning_action_full",
                "delta_p_planning_action",
            ],
        ),
        "panel_c_observed_choice.csv": _select(
            bootstrap, ["observed_planning_choice_rate"]
        ),
        "panel_d_predicted_decisions.csv": _select(
            bootstrap,
            [
                "stable_non_planning_prediction_rate",
                "stable_planning_prediction_rate",
                "planning_takeover_rate",
                "counter_direction_flip_rate",
                "exact_probability_tie_rate",
            ],
        ),
        "secondary_condition_results.csv": bootstrap[
            bootstrap["contrast"].isin(["nocot", "cot_minus_nocot"])
        ].sort_values(
            ["estimand", "contrast", "scope", "model"], kind="mergesort"
        ),
        "sample_counts.csv": sessions.groupby(["model", "condition"], as_index=False).agg(
            sessions=("global_session_index", "size"),
            trials=("n_trials", "sum"),
            conflict_trials=("conflict_trial_count", "sum"),
        ),
    }
    for name, frame in frames.items():
        frame.to_csv(OUTPUT / name, index=False)

    dictionary = {
        "figure": 3,
        "issue": 36,
        "figure_level_claim": (
            "When planning and other learned strategies disagree, planning shifts fitted "
            "choice probability toward its recommendation but usually does not control "
            "the final choice."
        ),
        "primary_condition": "cot",
        "input_topology": "independently inner-selected and refitted selected-K OOF fits",
        "panels": {
            "a": {
                "estimand": "fraction of CoT trials with opposite signed MBr and combined non-MBr contributions",
                "unit": "held-out Stage-1 trial",
            },
            "b": {
                "estimand": "OOF probability assigned to the MBr-recommended action under full and no-MBr architectures; paired difference",
                "unit": "held-out conflict trial",
            },
            "c": {
                "estimand": "fraction of observed choices following the MBr recommendation",
                "unit": "held-out conflict trial",
            },
            "d": {
                "estimand": "mutually exclusive full/no-MBr predicted-decision categories",
                "unit": "held-out conflict trial",
            },
        },
        "aggregation": "pooled conditional estimand within model, then equal mean of four models",
        "uncertainty": "10,000-replicate matched global-session/environment-seed cluster percentile bootstrap",
        "independent_unit": "matched global-session/environment-seed cluster",
        "model_refitting_performed": False,
        "exclusions": {"trials_before": 100000, "trials_after": 100000},
    }
    (OUTPUT / "data_dictionary.json").write_text(json.dumps(dictionary, indent=2) + "\n")

    files = {
        path.name: _sha256(path)
        for path in sorted(OUTPUT.iterdir())
        if path.name != "provenance.json"
    }
    provenance = {
        "schema_version": 1,
        "issue": 36,
        "status": "frozen",
        "rendering_source_gate": "pass",
        "analysis_artifact": (
            "external://llm-two-step-policy-dynamics/" + str(ANALYSIS_RELATIVE)
        ),
        "analysis_checksums_sha256": EXPECTED_ANALYSIS_MANIFEST_SHA256,
        "validation_artifact": (
            "external://llm-two-step-policy-dynamics/" + str(VALIDATION_RELATIVE)
        ),
        "validation_json_sha256": EXPECTED_VALIDATION_JSON_SHA256,
        "model_refitting_performed": False,
        "primary_condition": "cot",
        "no_cot_role": "secondary",
        "files": files,
    }
    (OUTPUT / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    return OUTPUT


if __name__ == "__main__":
    print(build())

