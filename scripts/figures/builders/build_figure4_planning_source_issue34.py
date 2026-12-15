"""Build the frozen, figure-specific source package for Issue #34.

This is a lossless selection and deterministic derivation from the validated
Issue #33 source package.  It performs no model refitting and no observation
exclusion.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
UPSTREAM = ROOT / "paper/source_data/analyses/issue33_planning_source"
OUTPUT = ROOT / "paper/source_data/nmi_figures/fig4_planning_source_issue34"

CONTROLLERS = ("MBr", "MFr", "MBc", "MFc")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _verify_upstream() -> dict[str, object]:
    manifest = json.loads((UPSTREAM / "source_data_manifest.json").read_text())
    if manifest.get("status") != "frozen":
        raise RuntimeError("Issue #33 source package is not frozen")
    for name, expected in manifest["files"].items():
        path = UPSTREAM / name
        if _sha256(path) != expected:
            raise RuntimeError(f"Issue #33 checksum mismatch: {name}")
    return manifest


def _panel_a_source() -> pd.DataFrame:
    states = pd.read_csv(UPSTREAM / "local_state_host_profiles.csv")
    states = states[(states["topology"] == "selected_k") & (states["condition"] == "cot")].copy()
    other_columns = [f"{name}_training_functional_abs_logit" for name in CONTROLLERS if name != "MBr"]
    states["strongest_other_abs_logit"] = states[other_columns].max(axis=1)
    states["planning_margin"] = (
        states["MBr_training_functional_abs_logit"] - states["strongest_other_abs_logit"]
    )
    columns = [
        "model",
        "condition",
        "outer_fold",
        "selected_k",
        "local_state",
        "host_archetype",
        "MBr_training_functional_abs_logit",
        "strongest_other_abs_logit",
        "planning_margin",
        *[f"{name}_training_functional_abs_logit" for name in CONTROLLERS],
    ]
    result = states[columns].sort_values(
        ["model", "outer_fold", "local_state"], kind="mergesort"
    )
    counts = result.groupby(["model", "outer_fold"], sort=False).size()
    selected = result.groupby(["model", "outer_fold"], sort=False)["selected_k"].first()
    if len(counts) != 20 or not counts.equals(selected.astype(int)):
        raise RuntimeError("Selected-K local-state coverage does not match the 20 outer fits")
    if len(result) != 97:
        raise RuntimeError(f"Unexpected selected-K CoT local-state count: {len(result)}")
    if (result["planning_margin"] >= 0).any():
        raise RuntimeError("Issue #34 claim changed: a selected-K CoT state is planning-led")
    return result


def _select_bootstrap(estimands: list[str]) -> pd.DataFrame:
    bootstrap = pd.read_csv(UPSTREAM / "matched_cluster_bootstrap.csv")
    selected = bootstrap[
        (bootstrap["topology"] == "selected_k")
        & (bootstrap["estimand"].isin(estimands))
        & (bootstrap["contrast"] == "cot")
    ].copy()
    return selected.sort_values(["scope", "model", "estimand"], kind="mergesort")


def _panel_b_source() -> pd.DataFrame:
    estimands = [f"mbr_host_{name}_fraction_of_mbr" for name in CONTROLLERS]
    result = _select_bootstrap(estimands)
    expected = 4 * (4 + 1)
    if len(result) != expected:
        raise RuntimeError(f"Unexpected panel-b row count: {len(result)}")
    return result


def _panel_c_source() -> pd.DataFrame:
    estimands = [
        *[f"mbr_rank_{rank}_trial_fraction" for rank in range(1, 5)],
        *[
            f"mbr_rank_{rank}_delta_cvll_contribution_per_all_trial"
            for rank in range(1, 5)
        ],
    ]
    result = _select_bootstrap(estimands)
    expected = 8 * (4 + 1)
    if len(result) != expected:
        raise RuntimeError(f"Unexpected panel-c row count: {len(result)}")
    return result


def build() -> Path:
    upstream_manifest = _verify_upstream()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    frames = {
        "panel_a_cot_local_states.csv": _panel_a_source(),
        "panel_b_mbr_host_fraction.csv": _panel_b_source(),
        "panel_c_mbr_rank_attribution.csv": _panel_c_source(),
    }
    for name, frame in frames.items():
        frame.to_csv(OUTPUT / name, index=False)

    dictionary = {
        "figure": 4,
        "issue": 34,
        "figure_level_claim": (
            "Planning is not a discrete dominant policy mode; its limited predictive value "
            "is concentrated on a minority of trials inside modes led by other controllers."
        ),
        "topology": "nested-CV selected K, separately selected within each outer training fold",
        "panel_a": {
            "unit": "fit-local HMM state",
            "x": "MBr training functional mean absolute Stage-1 logit contribution",
            "y": "maximum corresponding contribution among MFr, MBc and MFc",
            "scope": "CoT only; all four models and five outer fits",
            "inference": "descriptive state geometry; points are not independent replicates",
        },
        "panel_b": {
            "unit": "held-out trial, aggregated equally across model families",
            "estimand": "fraction of total absolute MBr logit contribution occurring while each other controller leads",
            "uncertainty": "matched global-session/environment-seed cluster bootstrap",
        },
        "panel_c": {
            "unit": "held-out trial, aggregated equally across model families",
            "frequency": "fraction of CoT trials on which MBr ranks first, second, third or fourth by absolute logit contribution",
            "predictive_value": "rank-specific contribution to full-minus-no-MBr held-out Stage-1 log likelihood per all trials",
            "uncertainty": "matched global-session/environment-seed cluster bootstrap",
        },
        "exclusions": {"selected_k_trials_before": 100000, "selected_k_trials_after": 100000},
    }
    (OUTPUT / "data_dictionary.json").write_text(json.dumps(dictionary, indent=2) + "\n")

    files = {
        path.name: _sha256(path)
        for path in sorted(OUTPUT.iterdir())
        if path.name != "provenance.json"
    }
    provenance = {
        "schema_version": 1,
        "issue": 34,
        "status": "frozen",
        "rendering_source_gate": "pass",
        "upstream_issue": 33,
        "upstream_source": "paper/source_data/analyses/issue33_planning_source",
        "upstream_manifest_sha256": _sha256(UPSTREAM / "source_data_manifest.json"),
        "upstream_external_artifact": upstream_manifest["source_analysis"],
        "model_refitting_performed": False,
        "cross_model_state_identity_used": False,
        "files": files,
    }
    (OUTPUT / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    return OUTPUT


if __name__ == "__main__":
    print(build())
