from pathlib import Path

import pytest
import yaml

from reversal_llm.model_v2.config import RunConfig
from reversal_llm.model_v2.provenance import verify_checksums, write_checksums, write_run_manifest


def _write_smoke_config(tmp_path: Path, *, output_root: str, workers: int = 1) -> Path:
    frozen = Path("configs/model_v2_frozen.yaml").resolve()
    payload = {
        "model_version": "model-v2",
        "issue": 5,
        "artifact_id": "baseline-v1",
        "frozen_config": str(frozen),
        "output_root": output_root,
        "execution": {"profile": "smoke", "workers": workers},
        "cells": [
            {"model": "toy", "condition": "cot", "input_jsonl": "inputs/toy.jsonl"}
        ],
    }
    path = tmp_path / "run.yaml"
    path.write_text(yaml.safe_dump(payload))
    return path


def test_run_paths_resolve_relative_to_yaml_not_process_cwd(tmp_path):
    path = _write_smoke_config(tmp_path, output_root="outputs")
    run = RunConfig.load(path)
    assert run.output_root == (tmp_path / "outputs").resolve()
    assert run.cells[0].input_jsonl == (tmp_path / "inputs/toy.jsonl").resolve()


def test_run_config_rejects_unresolved_environment_variable(tmp_path, monkeypatch):
    monkeypatch.delenv("MODEL_V2_TEST_ROOT", raising=False)
    path = _write_smoke_config(tmp_path, output_root="${MODEL_V2_TEST_ROOT}/outputs")
    with pytest.raises(ValueError, match="Unresolved environment"):
        RunConfig.load(path)


def test_run_config_rejects_nonpositive_workers(tmp_path):
    path = _write_smoke_config(tmp_path, output_root="outputs", workers=0)
    with pytest.raises(ValueError, match="workers"):
        RunConfig.load(path)


def test_run_manifest_snapshots_exact_configs(tmp_path):
    run_path = _write_smoke_config(tmp_path, output_root="outputs")
    frozen_path = Path("configs/model_v2_frozen.yaml").resolve()
    output = tmp_path / "artifact" / "run_manifest.json"
    write_run_manifest(
        output,
        issue=5,
        command=["model-v2", "run"],
        run_config_path=run_path,
        run_config_sha256="run-sha",
        frozen_config_path=frozen_path,
        frozen_config_sha256="frozen-sha",
        artifact_id="baseline-v1",
        profile="smoke",
        paper_eligible=False,
        git={"commit": "abc", "short_commit": "abc", "dirty": False},
    )
    assert (output.parent / "run_config.snapshot.yaml").read_bytes() == run_path.read_bytes()
    assert (output.parent / "frozen_config.snapshot.yaml").read_bytes() == frozen_path.read_bytes()


def test_completed_output_checksum_verification_fails_closed(tmp_path):
    artifact = tmp_path / "artifact"
    artifact.mkdir()
    payload = artifact / "result.txt"
    payload.write_text("original")
    write_checksums(artifact)
    verify_checksums(artifact)
    payload.write_text("changed")
    with pytest.raises(RuntimeError, match="checksum mismatch"):
        verify_checksums(artifact)
