#!/usr/bin/env python3
"""Download frozen dataset archives from Hugging Face Hub for full reproduction.

Downloads the companion Hugging Face dataset artifacts into ``data_local/`` and
(optionally) ``paper/cot_trace_examples/``, then verifies SHA-256 checksums.

Usage:
    # Minimal download needed to reproduce all 11 figures (228 MB):
    python scripts/download_hf_data.py --figures-only

    # Full download including raw 200,000-call JSONL trajectories (~1.05 GB):
    python scripts/download_hf_data.py
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
from pathlib import Path
from typing import Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]

FIGURE_FILES: List[Tuple[str, Path]] = [
    ("archives/nmi_model_and_probe_results.zip", Path("data_local/nmi_model_and_probe_results.zip")),
    (
        "derived/moa_hmm_trial_dynamics_100k.csv.gz",
        Path("paper/cot_trace_examples/moa_hmm_trial_dynamics_100k.csv.gz"),
    ),
]

FULL_EXTRA_FILES: List[Tuple[str, Path]] = [
    ("archives/nmi_raw_trajectories.zip", Path("data_local/nmi_raw_trajectories.zip")),
    (
        "archives/nmi_fixed_k_robustness_results.zip",
        Path("data_local/nmi_fixed_k_robustness_results.zip"),
    ),
    (
        "derived/figure2v2_bootstrap_draws.npz",
        Path("paper/source_data/nmi_figures/fig2_model_v2_dominance_20260902/figure2v2_bootstrap_draws.npz"),
    ),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_checksums(path: Path) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        digest, fname = line.split(None, 1)
        out[fname.strip().lstrip("*")] = digest.strip()
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo-id",
        default="IKEJAY/cot-planning-control",
        help="Hugging Face dataset repo ID (default: IKEJAY/cot-planning-control)",
    )
    parser.add_argument(
        "--revision",
        default="main",
        help="Dataset git revision/tag (default: main)",
    )
    parser.add_argument(
        "--figures-only",
        action="store_true",
        help="Download only the ~228 MB required to render Figures 4-6 (skip 770 MB raw JSONL archive)",
    )
    parser.add_argument(
        "--skip-verify",
        action="store_true",
        help="Skip SHA-256 verification against SHA256SUMS.txt",
    )
    args = parser.parse_args()

    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise SystemExit(
            "huggingface_hub is required. Install with: uv pip install huggingface_hub"
        ) from exc

    targets = list(FIGURE_FILES)
    if not args.figures_only:
        targets.extend(FULL_EXTRA_FILES)

    checksums: Dict[str, str] = {}
    if not args.skip_verify:
        try:
            cs_path = Path(
                hf_hub_download(
                    repo_id=args.repo_id,
                    repo_type="dataset",
                    revision=args.revision,
                    filename="SHA256SUMS.txt",
                )
            )
            checksums = parse_checksums(cs_path)
        except Exception as err:
            print(f"[warn] Could not download SHA256SUMS.txt ({err}); continuing without verification.")

    for remote_path, local_rel in targets:
        dest = REPO_ROOT / local_rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists() and remote_path in checksums:
            existing_sha = sha256_file(dest)
            if existing_sha == checksums[remote_path]:
                print(f"Skipping {local_rel} (already present & SHA-256 verified: {existing_sha[:12]}...)")
                continue
        print(f"Downloading {remote_path} -> {local_rel} ...")
        cached = Path(
            hf_hub_download(
                repo_id=args.repo_id,
                repo_type="dataset",
                revision=args.revision,
                filename=remote_path,
            )
        )
        shutil.copy2(cached, dest)
        if remote_path in checksums:
            actual = sha256_file(dest)
            expected = checksums[remote_path]
            if actual != expected:
                raise RuntimeError(
                    f"SHA-256 mismatch for {remote_path}: expected {expected}, got {actual}"
                )
            print(f"  [OK] SHA-256 verified ({actual[:12]}...)")

    print("All requested Hugging Face dataset files are ready.")


if __name__ == "__main__":
    main()
