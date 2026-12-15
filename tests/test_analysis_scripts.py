"""Unit tests for deterministic CoT transcript mining & 20-bin thought progression."""

from __future__ import annotations

import importlib.util
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_miner():
    mod_path = REPO_ROOT / "scripts" / "analysis" / "mine_cot_transcripts.py"
    spec = importlib.util.spec_from_file_location("mine_cot_transcripts", mod_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_lexical_detectors_on_verbatim_style_traces() -> None:
    m = _load_miner()

    planning_trace = (
        "Wait, let's check the rooms. KIP usually leads to RED (70%) and LUM mostly "
        "leads to BLUE. DAX in RED has 15/24 = 62.5%. Actually, let's reconsider and "
        "pick KIP instead of stick with LUM."
    )
    assert m.RE_TRANS.search(planning_trace)
    assert m.RE_ROOM_MAP.search(planning_trace)
    assert m.RE_RULE_KIP_RED.search(planning_trace)
    assert m.RE_RULE_LUM_BLUE.search(planning_trace)
    assert len(m.RE_FLIP_WORD.findall(planning_trace)) >= 3
    assert len(m.RE_MATH.findall(planning_trace)) == 3  # 70%, 15/24, 62.5%

    tents = [x.upper() for x in m.RE_TENTATIVE.findall(planning_trace)]
    assert "KIP" in tents and "LUM" in tents


def test_thought_progression_detects_mid_thought_collapse() -> None:
    m = _load_miner()
    # Model proposes planning action (KIP) early, then collapses back to stay action (LUM) at end
    prefix = "Analyzing the recent history and room transition statistics carefully. " * 3
    mid = "KIP seems better because KIP leads to RED. "
    filler = "However let us check the most recent round outcome again. " * 3
    suffix = "Actually LUM is safer, I will stick with LUM. Final answer: LUM."
    trace = prefix + mid + filler + suffix

    bins = m.compute_thought_progression_bins(trace, plan_action="KIP", n_bins=20)
    assert bins["ever_plan"] == 1
    assert bins["n_plan"] >= 1
    assert bins["n_stay"] >= 1
    assert bins["n_flips"] >= 1
    assert 0.0 < bins["first_plan_pos"] < 0.7
    # Final bin must reflect late collapse to stay (-1.0)
    assert bins["b19"] == -1.0
