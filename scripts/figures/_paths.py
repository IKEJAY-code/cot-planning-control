"""Shared relative-path resolver for all figure rendering scripts.

All paths resolve relative to the repository root and can be overridden via
environment variables (set automatically by ``scripts/reproduce_all_figures.py``):

- ``NMI_DATA_DIR``: directory containing ``nmi_model_and_probe_results.zip``
  and ``nmi_raw_trajectories.zip`` (default: ``<repo>/data_local``)
- ``NMI_DERIVED_DIR``: directory containing derived CSV tables produced by
  ``scripts/analysis/mine_cot_transcripts.py`` and
  ``scripts/analysis/extract_hmm_dynamics.py``
  (default: ``<repo>/paper/cot_trace_examples``)
- ``NMI_OUT_DIR``: output directory for rendered PDF, SVG, and PNG figures
  (default: ``<repo>/outputs/figures``)
"""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT: Path = Path(__file__).resolve().parents[2]
SOURCE_DATA_DIR: Path = REPO_ROOT / "paper" / "source_data"
DATA_DIR: Path = Path(os.environ.get("NMI_DATA_DIR", str(REPO_ROOT / "data_local")))
DERIVED_DIR: Path = Path(os.environ.get("NMI_DERIVED_DIR", str(REPO_ROOT / "paper" / "cot_trace_examples")))
OUT_DIR: Path = Path(os.environ.get("NMI_OUT_DIR", str(REPO_ROOT / "outputs" / "figures")))
ICON_DIR: Path = REPO_ROOT / "assets" / "icons"
