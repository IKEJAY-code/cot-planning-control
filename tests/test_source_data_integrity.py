"""Integrity tests for frozen paper/source_data, derived CSVs, and icon assets."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
SOURCE_DATA = REPO_ROOT / "paper" / "source_data"
DERIVED_DIR = REPO_ROOT / "paper" / "cot_trace_examples"
ICON_DIR = REPO_ROOT / "assets" / "icons"

# External binary hosted on Hugging Face (not tracked in Git)
EXTERNAL_HF_FILES = {"figure2v2_bootstrap_draws.npz"}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def test_frozen_source_data_checksums() -> None:
    manifest_files = sorted(SOURCE_DATA.rglob("checksums.sha256"))
    assert len(manifest_files) >= 5, "Expected SHA-256 manifests for frozen source_data folders"

    verified = 0
    for mf in manifest_files:
        base_dir = mf.parent
        for line in mf.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            expected, rel_name = line.split(None, 1)
            rel_name = rel_name.strip().lstrip("*")
            target = base_dir / rel_name
            if Path(rel_name).name in EXTERNAL_HF_FILES and not target.exists():
                continue
            assert target.exists(), f"Missing frozen source file: {target}"
            assert _sha256(target) == expected, f"Checksum mismatch for {target}"
            verified += 1
    assert verified >= 30


def test_committed_derived_cot_tables_match_manuscript_counts() -> None:
    desc = pd.read_csv(DERIVED_DIR / "cot_stage1_descriptive_50k.csv.gz")
    assert len(desc) == 50_000

    verb = pd.read_csv(DERIVED_DIR / "cot_verbal_audit_50k.csv.gz")
    assert len(verb) == 49_800
    assert 83.5 < verb["verbal_struct"].mean() * 100 < 84.5  # 84.1% in manuscript

    deep = pd.read_csv(DERIVED_DIR / "cot_deep_mining_50k.csv.gz")
    assert len(deep) == 49_800

    prog = pd.read_csv(DERIVED_DIR / "cot_thought_progression_20bin.csv.gz")
    assert len(prog) == 7_391
    assert all(f"b{i:02d}" in prog.columns for i in range(20))

    dwell = pd.read_csv(DERIVED_DIR / "moa_hmm_fold_dwell_stats.csv")
    assert len(dwell) == 40


def test_lucide_svg_icons_present() -> None:
    required = [
        "brain-circuit.svg",
        "git-branch.svg",
        "message-square-quote.svg",
        "network.svg",
        "LICENSE",
    ]
    for name in required:
        p = ICON_DIR / name
        assert p.exists() and p.stat().st_size > 100, f"Missing icon asset: {p}"
