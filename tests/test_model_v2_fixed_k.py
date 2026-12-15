from pathlib import Path

import pytest
import yaml

from reversal_llm.model_v2.fixed_k import FixedKRefitConfig, _seal_completed_output
from reversal_llm.model_v2.provenance import verify_checksums


def test_fixed_k5_config_freezes_full_four_model_design(tmp_path, monkeypatch):
    monkeypatch.setenv("ARTIFACT_ROOT", str(tmp_path))
    config = FixedKRefitConfig.load("configs/model_v2_fixed_k5_refits.yaml")
    assert config.issue == 24
    assert config.k == 5
    assert config.candidate == "full"
    assert config.starts == 50
    assert config.outer_folds == (0, 1, 2, 3, 4)
    assert config.workers == 8
    assert len(config.cells) == 8
    assert {cell.condition for cell in config.cells} == {"cot", "nocot"}
    assert config.output_root == tmp_path / "model-v2-fixed-k5-runs"


def test_fixed_k5_config_rejects_posthoc_k_change(tmp_path, monkeypatch):
    monkeypatch.setenv("ARTIFACT_ROOT", str(tmp_path))
    source = Path("configs/model_v2_fixed_k5_refits.yaml")
    raw = yaml.safe_load(source.read_text())
    raw["fit"]["k"] = 4
    raw["frozen_config"] = str(Path("configs/model_v2_frozen.yaml").resolve())
    raw["semantic_contract"] = str(
        Path("configs/model_v2_cross_model_semantic_alignment.yaml").resolve()
    )
    altered = tmp_path / "altered.yaml"
    altered.write_text(yaml.safe_dump(raw, sort_keys=False))
    with pytest.raises(ValueError, match="differ from the frozen K5 anatomy contract"):
        FixedKRefitConfig.load(altered)


def test_fixed_k5_seals_final_progress_snapshot_before_checksums(tmp_path):
    class ProgressThatWritesOnClose:
        def close(self):
            (tmp_path / "progress.json").write_text('{"status":"complete"}\n')

    (tmp_path / "run_manifest.json").write_text('{"status":"completed"}\n')
    _seal_completed_output(tmp_path, ProgressThatWritesOnClose())
    verify_checksums(tmp_path)
    assert (tmp_path / "_SUCCESS").read_text() == "complete\n"
