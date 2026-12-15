from reversal_llm.activation_v3 import ANALYSIS_VERSION, V3_ANALYSIS_VERSION
from reversal_llm.activation_v3.cli import _upper_alpha_boundary_policy


def test_v5_upper_alpha_boundary_is_diagnostic_only() -> None:
    assert _upper_alpha_boundary_policy(ANALYSIS_VERSION) == "diagnostic_only"


def test_legacy_boundary_policy_is_not_retroactively_changed() -> None:
    assert _upper_alpha_boundary_policy(V3_ANALYSIS_VERSION) == "fail_validation"
