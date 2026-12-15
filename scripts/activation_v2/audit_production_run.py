#!/usr/bin/env python3
"""Run the independent Issue #17 production-output audit."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from reversal_llm.activation_v2.independent_audit import run_independent_audit


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_root", type=Path)
    arguments = parser.parse_args()
    result = run_independent_audit(arguments.run_root)
    print(json.dumps(result.validation, indent=2))


if __name__ == "__main__":
    main()
