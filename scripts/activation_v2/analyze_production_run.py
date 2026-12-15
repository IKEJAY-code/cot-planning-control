#!/usr/bin/env python3
"""Generate Issue #17 paper-candidate result tables and figures."""

from __future__ import annotations

import argparse
from pathlib import Path

from reversal_llm.activation_v2.scientific_analysis import run_scientific_analysis


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_root", type=Path)
    arguments = parser.parse_args()
    print(run_scientific_analysis(arguments.run_root))


if __name__ == "__main__":
    main()
