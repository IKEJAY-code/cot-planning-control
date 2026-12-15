from pathlib import Path

import pytest

from reversal_llm.artifact_paths import BaselineArtifacts, MODEL_KEYS


def _materialize_minimal_catalog(root: Path) -> None:
    for model_key in MODEL_KEYS:
        for condition in ("cot", "nocot"):
            behavior = root / "behavior" / condition / f"{model_key}.jsonl"
            behavior.parent.mkdir(parents=True, exist_ok=True)
            behavior.touch()

            activations = root / "activations" / f"{model_key}_{condition}"
            activations.mkdir(parents=True, exist_ok=True)

            trials = (
                root
                / "model_inputs"
                / "moa_adapter"
                / f"{model_key}_v1"
                / f"{model_key}_{condition}_moa_twostep_trials.csv"
            )
            trials.parent.mkdir(parents=True, exist_ok=True)
            trials.touch()


def test_baseline_catalog_resolves_all_frozen_inputs(tmp_path):
    root = tmp_path / "baseline-v1"
    _materialize_minimal_catalog(root)
    artifacts = BaselineArtifacts(root)

    assert artifacts.validate() == []
    assert artifacts.behavior("qwen3_14b", "cot") == root / "behavior/cot/qwen3_14b.jsonl"
    assert artifacts.activations("glm47_flash", "nocot") == (
        root / "activations/glm47_flash_nocot"
    )


def test_baseline_catalog_rejects_unknown_model(tmp_path):
    with pytest.raises(ValueError, match="Unknown model key"):
        BaselineArtifacts(tmp_path).behavior("unknown", "cot")


def test_baseline_catalog_reads_artifact_root(monkeypatch, tmp_path):
    monkeypatch.setenv("ARTIFACT_ROOT", str(tmp_path))

    assert BaselineArtifacts.from_environment().root == tmp_path / "baseline-v1"
