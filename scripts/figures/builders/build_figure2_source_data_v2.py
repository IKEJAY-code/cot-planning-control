from __future__ import annotations

import argparse
import json
from pathlib import Path

from reversal_llm.figure_data.figure2_v2 import build_figure2_v2_source_data


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--artifact-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    metadata = build_figure2_v2_source_data(
        config_path=args.config,
        artifact_root=args.artifact_root,
        output_dir=args.output_dir,
        repo_root=args.repo_root,
    )
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()

