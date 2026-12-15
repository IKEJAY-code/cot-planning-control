#!/usr/bin/env python3
"""One-command reproduction of all 11 manuscript figures (Figs. 1-6 + ED Figs. 1-5).

Outputs vector PDF, Illustrator-editable SVG, and 300-DPI PNG files into
``--out-dir`` (default: ``outputs/figures``).

Modes:
  - Default (full): Renders all 11 figures. Automatically extracts
    ``moa_hmm_trial_dynamics_100k.csv.gz`` from
    ``<data-dir>/nmi_model_and_probe_results.zip`` if it is not already cached
    in ``--derived-dir``.
  - ``--offline-only``: Renders Figures 1-3 and Extended Data Figures 1-5 using
    only the lightweight frozen CSVs committed inside this repository (~4 MB,
    no Hugging Face download required).

Usage:
    python scripts/reproduce_all_figures.py --out-dir outputs/figures
    python scripts/reproduce_all_figures.py --offline-only --out-dir outputs/figures
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import List, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
FIG_SCRIPTS_DIR = REPO_ROOT / "scripts" / "figures"

OFFLINE_JOBS: List[Tuple[str, str]] = [
    ("Figure 1", "render_fig1.py"),
    ("Figure 2", "render_fig2.py"),
    ("Figure 3", "render_fig3.py"),
    ("Extended Data Figures 1-4", "render_ed1_to_ed4.py"),
    ("Extended Data Figure 5", "render_ed5.py"),
]

ARCHIVE_JOBS: List[Tuple[str, str]] = [
    ("Figure 4", "render_fig4.py"),
    ("Figure 5", "render_fig5.py"),
    ("Figure 6", "render_fig6.py"),
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=REPO_ROOT / "data_local",
        help="Directory containing nmi_model_and_probe_results.zip (default: data_local/)",
    )
    parser.add_argument(
        "--derived-dir",
        type=Path,
        default=REPO_ROOT / "paper" / "cot_trace_examples",
        help="Directory containing derived CoT & HMM CSV tables (default: paper/cot_trace_examples/)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "outputs" / "figures",
        help="Output directory for rendered PDF, SVG, and PNG figures",
    )
    parser.add_argument(
        "--offline-only",
        action="store_true",
        help="Render only Figures 1-3 and Extended Data Figures 1-5 (no Hugging Face archive needed)",
    )
    args = parser.parse_args()

    out_dir = args.out_dir.resolve()
    data_dir = args.data_dir.resolve()
    derived_dir = args.derived_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["NMI_DATA_DIR"] = str(data_dir)
    env["NMI_DERIVED_DIR"] = str(derived_dir)
    env["NMI_OUT_DIR"] = str(out_dir)
    env["MPLBACKEND"] = "Agg"

    jobs = list(OFFLINE_JOBS)
    if not args.offline_only:
        model_zip = data_dir / "nmi_model_and_probe_results.zip"
        hmm_csv = derived_dir / "moa_hmm_trial_dynamics_100k.csv.gz"
        if not model_zip.exists():
            raise SystemExit(
                f"Missing {model_zip} required for Figures 4-6.\n"
                "Either:\n"
                "  1. Download it via: python scripts/download_hf_data.py --figures-only\n"
                "  2. Or pass --offline-only to render Figures 1-3 & Extended Data Figures 1-5 immediately."
            )
        if not hmm_csv.exists():
            print(f"[setup] {hmm_csv.name} not cached; extracting from {model_zip.name} ...")
            subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "analysis" / "extract_hmm_dynamics.py"),
                    "--zip",
                    str(model_zip),
                    "--out-dir",
                    str(derived_dir),
                ],
                check=True,
                env=env,
            )
        jobs.extend(ARCHIVE_JOBS)

    t0 = time.time()
    for label, script_name in jobs:
        script_path = FIG_SCRIPTS_DIR / script_name
        print(f"Rendering {label} ({script_name}) ...")
        ts = time.time()
        subprocess.run([sys.executable, str(script_path)], check=True, env=env)
        print(f"  [OK] {label} finished in {time.time() - ts:.1f}s")

    pdfs = sorted(out_dir.glob("*.pdf"))
    print(f"\nDone in {time.time() - t0:.1f}s. Generated {len(pdfs)} PDF figures in {out_dir}:")
    for p in pdfs:
        print(f"  - {p.name} ({p.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
