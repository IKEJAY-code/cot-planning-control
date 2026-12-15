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
    arguments = parser.parse_args()
    result = run_independent_audit(arguments.run_root)
    print(json.dumps(result.validation, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
