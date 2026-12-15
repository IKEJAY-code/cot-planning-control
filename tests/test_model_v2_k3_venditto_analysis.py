from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from reversal_llm.model_v2.k3_venditto_analysis import (
    VendittoK3AnalysisConfig,
    _matched_cluster_bootstrap,
    venditto_canonical_order,
)


def test_venditto_order_uses_initial_probability_then_remaining_mbr():
    order = venditto_canonical_order(
        np.array([0.10, 0.80, 0.10]),
        np.array([2.00, 4.00, 1.00]),
        tie_tolerance=1e-8,
    )
    assert order.tolist() == [1, 0, 2]


def test_venditto_order_rejects_pi_and_remaining_mbr_ties():
    with pytest.raises(ValueError, match="Initial-state probability tie"):
        venditto_canonical_order(
            np.array([0.45, 0.45, 0.10]),
            np.array([1.00, 2.00, 3.00]),
            tie_tolerance=1e-8,
        )
    with pytest.raises(ValueError, match="Remaining-state MBr tie"):
        venditto_canonical_order(
            np.array([0.80, 0.10, 0.10]),
            np.array([3.00, 1.00, 1.00]),
            tie_tolerance=1e-8,
        )


def test_venditto_config_freezes_paper_style_order(tmp_path, monkeypatch):
    monkeypatch.setenv("ARTIFACT_ROOT", str(tmp_path))
    config = VendittoK3AnalysisConfig.load(
        "configs/model_v2_fixed_k3_venditto_analysis.yaml"
    )
    assert config.refit.k == 3
    assert config.temporal_bins == {
        "early": (1, 83),
        "middle": (84, 167),
        "late": (168, 250),
    }
    assert config.fixed_run_root == (
        tmp_path / "model-v2-fixed-k3-runs/20260908_35_fixed-k3_302ef96"
    )


def test_venditto_config_rejects_weakened_reporting_boundary(tmp_path, monkeypatch):
    monkeypatch.setenv("ARTIFACT_ROOT", str(tmp_path))
    raw = yaml.safe_load(
        Path("configs/model_v2_fixed_k3_venditto_analysis.yaml").read_text()
    )
    raw["fixed_k_refit_config"] = str(
        Path("configs/model_v2_fixed_k3_refits.yaml").resolve()
    )
    raw["reporting"]["folds_are_not_independent_replicates"] = False
    path = tmp_path / "invalid.yaml"
    path.write_text(yaml.safe_dump(raw, sort_keys=False))
    with pytest.raises(ValueError, match="reporting boundary"):
        VendittoK3AnalysisConfig.load(path)


def test_venditto_bootstrap_uses_matched_clusters_and_equal_model_weight():
    rows = []
    for cluster in range(50):
        for model in ("a", "b", "c", "d"):
            for condition, offset in (("nocot", 0.0), ("cot", 0.1)):
                for rank, state in enumerate(("S1", "S2", "S3"), start=1):
                    value = 0.1 * rank + offset
                    rows.append(
                        {
                            "global_session_index": cluster,
                            "environment_seed": 1000 + cluster,
                            "model": model,
                            "condition": condition,
                            "canonical_state": state,
                            "smoothed_occupancy": value,
                            "temporal_center_round": 100 + value,
                            "viterbi_occupancy": value,
                            "early_occupancy": value,
                            "middle_occupancy": value,
                            "late_occupancy": value,
                        }
                    )
    result = _matched_cluster_bootstrap(pd.DataFrame(rows), replicates=100, seed=7)
    assert len(result) == 18
    assert np.allclose(result["cot_minus_nocot"], 0.1)
    assert (result["bootstrap_replicates"] == 100).all()
    assert (result["n_clusters"] == 50).all()
