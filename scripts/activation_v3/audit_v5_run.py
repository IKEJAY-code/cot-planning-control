#!/usr/bin/env python3
"""Run the independent Issue #32 v5-r1 output audit."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from reversal_llm.activation_v3.independent_audit import run_independent_audit


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_root", type=Path)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional output directory (useful when independent_audit_v5_r2 already exists).",
    )
    arguments = parser.parse_args()
    result = run_independent_audit(arguments.run_root, output_dir=arguments.output_dir)
    print(json.dumps(result.validation, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
