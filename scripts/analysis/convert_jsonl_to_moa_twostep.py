#!/usr/bin/env python3
"""Convert two-step JSONL logs to MoA-HMM-compatible trial CSV files."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from reversal_llm.moa_adapter import convert_jsonl_to_moa_tables


DEFAULT_OUTPUT = ROOT / "outputs/moa_hmm_adapter/qwen3_14b_v1"
DEFAULT_INPUTS = [
    (
        ROOT / "outputs/two_step_devaluation/nocot_drift_aware_50s/qwen3_14b.jsonl",
        "Qwen3-14B",
        "NoCoT",
        "qwen3_14b_nocot",
    ),
    (
        ROOT / "outputs/two_step_devaluation/cot_drift_aware_50s/qwen3_14b.jsonl",
        "Qwen3-14B",
        "CoT",
        "qwen3_14b_cot",
    ),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summaries = []
    for jsonl_path, model, condition, stem in DEFAULT_INPUTS:
        print(f"Converting {condition}: {jsonl_path}")
        _, summary = convert_jsonl_to_moa_tables(
            jsonl_path,
            model=model,
            condition=condition,
            out_dir=args.out_dir,
            stem=stem,
        )
        summaries.append(summary)

    all_summary = pd.DataFrame(summaries)
    all_summary_path = args.out_dir / "conversion_summary.csv"
    all_summary.to_csv(all_summary_path, index=False)
    print(f"Wrote {all_summary_path}")


if __name__ == "__main__":
    main()
