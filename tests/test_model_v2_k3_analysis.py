from pathlib import Path

import pytest
import yaml

from reversal_llm.model_v2.k3_analysis import FixedK3AnalysisConfig


def test_k3_analysis_config_freezes_issue35_design(tmp_path, monkeypatch):
    monkeypatch.setenv("ARTIFACT_ROOT", str(tmp_path))
    config = FixedK3AnalysisConfig.load("configs/model_v2_fixed_k3_analysis.yaml")
    assert config.refit.k == 3
    assert config.primary_threshold == 1e-4
    assert config.thresholds == (1e-4, 5e-4, 1e-3)
    assert config.minimum_profile_cosine == 0.95
    assert config.minimum_path_ari == 0.80
    assert config.bootstrap_replicates == 10_000
    assert config.fixed_run_root == (
        tmp_path / "model-v2-fixed-k3-runs/20260908_35_fixed-k3_302ef96"
    )


def test_k3_analysis_rejects_shared_state_identity(tmp_path, monkeypatch):
    monkeypatch.setenv("ARTIFACT_ROOT", str(tmp_path))
    raw = yaml.safe_load(Path("configs/model_v2_fixed_k3_analysis.yaml").read_text())
    raw["state_archetype"]["shared_state_identity"] = "allowed"
    raw["fixed_k_refit_config"] = str(Path("configs/model_v2_fixed_k3_refits.yaml").resolve())
    path = tmp_path / "invalid.yaml"
    path.write_text(yaml.safe_dump(raw, sort_keys=False))
    with pytest.raises(ValueError, match="semantic boundary"):
        FixedK3AnalysisConfig.load(path)
