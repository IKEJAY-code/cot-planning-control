#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path

from reversal_llm.artifact_paths import BaselineArtifacts, MODEL_KEYS


def main() -> None:
    artifacts = BaselineArtifacts.from_environment()
    missing = artifacts.validate()
    collections: list[dict[str, object]] = []

    for model_key in MODEL_KEYS:
        for condition in ("cot", "nocot"):
            activation_dir = artifacts.activations(model_key, condition)
            collections.append(
                {
                    "model_key": model_key,
                    "condition": condition,
                    "behavior_bytes": artifacts.behavior(model_key, condition).stat().st_size,
                    "moa_trials_bytes": artifacts.moa_trials(model_key, condition).stat().st_size,
                    "activation_npz_files": len(list(activation_dir.rglob("session_*.npz"))),
                    "activation_row_files": len(
                        list(activation_dir.rglob("session_*_rows.csv"))
                    ),
                    "activation_manifest": (activation_dir / "manifest.json").exists(),
                    "activation_index": (activation_dir / "index.csv").exists(),
                }
            )

    invalid = [
        collection
        for collection in collections
        if collection["activation_npz_files"] != 50
        or collection["activation_row_files"] != 50
        or not collection["activation_manifest"]
        or not collection["activation_index"]
    ]
    report = {
        "artifact_root": str(artifacts.root),
        "missing_paths": missing,
        "invalid_activation_collections": invalid,
        "collections": collections,
        "valid": not missing and not invalid,
    }
    print(json.dumps(report, indent=2))
    if not report["valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
