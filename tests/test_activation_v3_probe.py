from __future__ import annotations

import numpy as np
import pandas as pd

from reversal_llm.activation_v2.data import AlignedSession
from reversal_llm.activation_v3.probe import (
    _absolute_components,
    _circular_shift_within_sessions,
    _select_alpha_or_null_single,
    build_baseline_design,
    build_conditioned_design,
    run_paired_reasoning_probe,
    run_paired_reasoning_probe_v3,
    run_single_checkpoint_probe,
)


def _session_pair(
    *, test_fold: int, trials: int = 40
) -> tuple[
    list[AlignedSession],
    list[AlignedSession],
    list[AlignedSession],
    list[AlignedSession],
]:
    pre_sessions = []
    post_sessions = []
    rng = np.random.default_rng(32)
    for session_id in range(10):
        rounds = np.arange(1, trials + 1)
        a1 = (rounds + session_id) % 2
        latent = rng.normal(size=trials)
        frame = pd.DataFrame(
            {
                "global_session_index": session_id,
                "environment_seed": 1000 + session_id,
                "round": rounds,
                "a1": a1,
                "s2": (rounds // 2 + session_id) % 2,
                "a2": (rounds // 3 + session_id) % 2,
                "reward": (rounds + session_id) % 3 == 0,
                "d1": np.where(a1, 1, -1),
                "d2": np.where(a1, -1, 1),
                "token_position": 50 + rounds,
                "sequence_length": 100 + rounds,
                "advice_mbr": latent,
                "advice_mfr": rng.normal(size=trials),
                "advice_mbc": rng.normal(size=trials),
                "advice_mfc": rng.normal(size=trials),
            }
        )
        pre_frame = frame.copy()
        post_frame = frame.copy()
        post_frame["token_position"] += 20
        post_frame["sequence_length"] += 25
        pre_layer0 = rng.normal(size=(trials, 8))
        pre_layer1 = rng.normal(size=(trials, 8))
        pre_layer1[:, 0] = 0.25 * latent + rng.normal(scale=0.9, size=trials)
        post_layer0 = rng.normal(size=(trials, 8))
        post_layer1 = rng.normal(size=(trials, 8))
        post_layer1[:, 0] = latent + rng.normal(scale=0.05, size=trials)
        pre_sessions.append(
            AlignedSession(
                "qwen3_14b",
                "cot",
                "assistant",
                session_id,
                1000 + session_id,
                pre_frame,
                np.stack([pre_layer0, pre_layer1], axis=1).astype(np.float32),
                np.array([1, 2]),
            )
        )
        post_sessions.append(
            AlignedSession(
                "qwen3_14b",
                "cot",
                "think_end",
                session_id,
                1000 + session_id,
                post_frame,
                np.stack([post_layer0, post_layer1], axis=1).astype(np.float32),
                np.array([1, 2]),
            )
        )
    pre_train = [s for s in pre_sessions if s.global_session_index % 5 != test_fold]
    pre_test = [s for s in pre_sessions if s.global_session_index % 5 == test_fold]
    post_train = [s for s in post_sessions if s.global_session_index % 5 != test_fold]
    post_test = [s for s in post_sessions if s.global_session_index % 5 == test_fold]
    return pre_train, pre_test, post_train, post_test


def test_absolute_increment_is_normalized_by_target_variance() -> None:
    y = np.array([-1.0, 1.0, -1.0, 1.0])
    baseline = y + 1e-4
    extended = y + 5e-5
    parts = _absolute_components(y, baseline, extended, reference_mean=0.0)

    assert np.isclose(parts["legacy_partial_r2"], 0.75)
    assert parts["absolute_incremental_r2"] < 1e-7


def test_circular_shift_preserves_values_within_each_session() -> None:
    values = np.arange(24, dtype=float)
    sessions = np.repeat([0, 1], 12)
    shifted = _circular_shift_within_sessions(
        values,
        sessions,
        seed=7,
        minimum_shift=2,
        maximum_shift=10,
    )

    for session in (0, 1):
        np.testing.assert_array_equal(
            np.sort(shifted[sessions == session]), np.sort(values[sessions == session])
        )
        assert not np.array_equal(shifted[sessions == session], values[sessions == session])


def test_conditioned_design_excludes_target_and_includes_other_controllers() -> None:
    train, _, post_train, _ = _session_pair(test_fold=0)
    frame = pd.concat([session.frame for session in train], ignore_index=True)
    post = pd.concat([session.frame for session in post_train], ignore_index=True)
    design = build_conditioned_design(
        frame, target="advice_mbr", paired_post_frame=post
    )

    assert "advice_mbr" not in design
    assert {"advice_mfr", "advice_mbc", "advice_mfc"}.issubset(design)
    assert {
        "pre_token_position",
        "pre_sequence_length",
        "post_token_position",
        "post_sequence_length",
    }.issubset(design)


def test_v4_baselines_exclude_current_choice_and_controller_outputs() -> None:
    train, _, post_train, _ = _session_pair(test_fold=0)
    frame = pd.concat([session.frame for session in train], ignore_index=True)
    post = pd.concat([session.frame for session in post_train], ignore_index=True)

    technical = build_baseline_design(
        frame,
        target="advice_mbr",
        baseline_profile="technical_temporal",
        paired_post_frame=post,
    )
    history = build_baseline_design(
        frame,
        target="advice_mbr",
        baseline_profile="history_rich",
        paired_post_frame=post,
    )

    for design in (technical, history):
        assert "choice_stage1" not in design
        assert not any(column.startswith("advice_") for column in design)
    assert not any(column.startswith("lag") for column in technical)
    assert any(column.startswith("lag") for column in history)
    assert {
        "pre_token_position",
        "pre_sequence_length",
        "post_token_position",
        "post_sequence_length",
    }.issubset(technical)


def test_history_rich_baseline_removes_an_exact_history_explanation() -> None:
    train_sessions = []
    test_sessions = []
    rng = np.random.default_rng(3208)
    for session_id in range(50):
        trials = 60
        rounds = np.arange(1, trials + 1)
        reward = rng.integers(0, 2, size=trials)
        signed_reward = 2.0 * reward - 1.0
        lagged_reward = np.zeros(trials)
        lagged_reward[1:] = signed_reward[:-1]
        a1 = rng.integers(0, 2, size=trials)
        frame = pd.DataFrame(
            {
                "global_session_index": session_id,
                "environment_seed": 3000 + session_id,
                "round": rounds,
                "a1": a1,
                "s2": rng.integers(0, 2, size=trials),
                "a2": rng.integers(0, 2, size=trials),
                "reward": reward,
                "d1": np.where(a1, 1, -1),
                "d2": np.where(a1, -1, 1),
                "token_position": 50 + rounds,
                "sequence_length": 100 + rounds,
                "advice_mbr": lagged_reward,
                "advice_mfr": rng.normal(size=trials),
                "advice_mbc": rng.normal(size=trials),
                "advice_mfc": rng.normal(size=trials),
            }
        )
        activations = rng.normal(scale=0.2, size=(trials, 1, 8))
        activations[:, 0, 0] = lagged_reward + rng.normal(scale=0.03, size=trials)
        session = AlignedSession(
            "qwen3_14b",
            "cot",
            "assistant",
            session_id,
            3000 + session_id,
            frame,
            activations.astype(np.float32),
            np.array([1]),
        )
        (test_sessions if session_id % 5 == 0 else train_sessions).append(session)

    common = dict(
        outer_fold=0,
        alphas=(0.01, 0.1, 1.0, 10.0),
        pca_components=6,
        pca_power_iterations=2,
        seed=19,
        negative_controls=("none",),
        minimum_shift=2,
        maximum_shift=30,
        allow_baseline_only=True,
    )
    technical = run_single_checkpoint_probe(
        train_sessions,
        test_sessions,
        baseline_profile="technical_temporal",
        **common,
    ).selections.iloc[0]
    history = run_single_checkpoint_probe(
        train_sessions,
        test_sessions,
        baseline_profile="history_rich",
        **common,
    ).selections.iloc[0]

    assert technical["absolute_incremental_r2"] > 0.4
    assert history["selected_model"] == "baseline_only"
    assert np.isclose(history["absolute_incremental_r2"], 0.0)


def test_single_probe_recovers_injected_planning_signal() -> None:
    _, _, train, test = _session_pair(test_fold=0)
    result = run_single_checkpoint_probe(
        train,
        test,
        outer_fold=0,
        baseline_profile="technical_temporal",
        alphas=(0.01, 0.1, 1.0),
        pca_components=6,
        pca_power_iterations=2,
        seed=9,
        negative_controls=("none",),
        minimum_shift=2,
        maximum_shift=30,
    )

    selection = result.selections.iloc[0]
    assert selection["selected_layer"] == 2
    assert selection["absolute_incremental_r2"] > 0.05
    assert len(result.predictions) == 80


def test_paired_probe_detects_post_reasoning_increment() -> None:
    pre_train, pre_test, post_train, post_test = _session_pair(test_fold=0)
    result = run_paired_reasoning_probe(
        pre_train,
        pre_test,
        post_train,
        post_test,
        outer_fold=0,
        alphas=(0.01, 0.1, 1.0),
        pca_components_per_checkpoint=6,
        pca_power_iterations=2,
        seed=11,
        negative_controls=("none",),
        minimum_shift=2,
        maximum_shift=30,
    )

    selection = result.selections.iloc[0]
    assert selection["layer"] == 2
    assert selection["outer_direct_reasoning_r2"] > 0.2
    assert len(result.predictions) == 80


def test_exact_null_candidate_beats_a_zero_activation_design() -> None:
    # Mimic one outer-training split: all four inner folds are present, while
    # the held-out fold (session_id % 5 == 0) is absent.
    sessions = np.repeat(np.array([1, 2, 3, 4, 6, 7, 8, 9]), 20)
    frame = pd.DataFrame({"global_session_index": sessions})
    design = np.ones((len(frame), 1), dtype=float)
    y = np.tile(np.array([-1.0, 1.0]), len(frame) // 2)
    scores = np.zeros((len(frame), 3), dtype=float)

    alpha, score = _select_alpha_or_null_single(
        scores,
        frame,
        design,
        y,
        (0.1, 1.0, 10.0),
        control="none",
        seed=3,
        minimum_shift=2,
        maximum_shift=18,
    )

    assert alpha is None
    assert score == 0.0


def _complementary_session_pair(
    *, test_fold: int, trials: int = 60
) -> tuple[
    list[AlignedSession],
    list[AlignedSession],
    list[AlignedSession],
    list[AlignedSession],
]:
    pre_sessions = []
    post_sessions = []
    rng = np.random.default_rng(3207)
    # Fifty sessions keep the nuisance-only baseline well determined and make
    # the synthetic recovery test exercise the same 40/10 outer split as the
    # frozen experiment.
    for session_id in range(50):
        rounds = np.arange(1, trials + 1)
        a1 = rng.integers(0, 2, size=trials)
        pre_signal = rng.normal(size=trials)
        post_signal = rng.normal(size=trials)
        target = pre_signal + post_signal
        frame = pd.DataFrame(
            {
                "global_session_index": session_id,
                "environment_seed": 2000 + session_id,
                "round": rounds,
                "a1": a1,
                "s2": rng.integers(0, 2, size=trials),
                "a2": rng.integers(0, 2, size=trials),
                "reward": rng.integers(0, 2, size=trials),
                "d1": np.where(a1, 1, -1),
                "d2": np.where(a1, -1, 1),
                "token_position": 50 + rounds,
                "sequence_length": 100 + rounds,
                "advice_mbr": target,
                "advice_mfr": rng.normal(size=trials),
                "advice_mbc": rng.normal(size=trials),
                "advice_mfc": rng.normal(size=trials),
            }
        )
        post_frame = frame.copy()
        post_frame["token_position"] += 20
        post_frame["sequence_length"] += 25
        pre_layer_1 = rng.normal(size=(trials, 8))
        pre_layer_1[:, 0] = pre_signal + rng.normal(scale=0.03, size=trials)
        pre_layer_2 = rng.normal(size=(trials, 8))
        post_layer_1 = rng.normal(size=(trials, 8))
        post_layer_2 = rng.normal(size=(trials, 8))
        post_layer_2[:, 0] = post_signal + rng.normal(scale=0.03, size=trials)
        pre_sessions.append(
            AlignedSession(
                "qwen3_14b",
                "cot",
                "assistant",
                session_id,
                2000 + session_id,
                frame,
                np.stack([pre_layer_1, pre_layer_2], axis=1).astype(np.float32),
                np.array([1, 2]),
            )
        )
        post_sessions.append(
            AlignedSession(
                "qwen3_14b",
                "cot",
                "think_end",
                session_id,
                2000 + session_id,
                post_frame,
                np.stack([post_layer_1, post_layer_2], axis=1).astype(np.float32),
                np.array([1, 2]),
            )
        )
    return (
        [s for s in pre_sessions if s.global_session_index % 5 != test_fold],
        [s for s in pre_sessions if s.global_session_index % 5 == test_fold],
        [s for s in post_sessions if s.global_session_index % 5 != test_fold],
        [s for s in post_sessions if s.global_session_index % 5 == test_fold],
    )


def test_v3_conditions_post_on_the_best_pre_layer() -> None:
    pre_train, pre_test, post_train, post_test = _complementary_session_pair(
        test_fold=0
    )
    result = run_paired_reasoning_probe_v3(
        pre_train,
        pre_test,
        post_train,
        post_test,
        outer_fold=0,
        baseline_profile="technical_temporal",
        alphas=(0.01, 0.1, 1.0, 10.0, 100.0),
        pca_components_per_checkpoint=6,
        pca_power_iterations=2,
        seed=17,
        negative_controls=("none",),
        minimum_shift=2,
        maximum_shift=30,
    )

    selection = result.selections.iloc[0]
    assert selection["selection_method"] == "best_pre_then_post_residual"
    assert selection["baseline_profile"] == "technical_temporal"
    assert selection["selected_pre_layer"] == 1
    assert selection["selected_post_layer"] == 2
    assert selection["outer_pre_absolute_incremental_r2"] > 0.25
    assert selection["outer_joint_absolute_incremental_r2"] > 0.65
    assert selection["outer_direct_reasoning_r2"] > 0.25
    assert len(result.predictions) == 600
