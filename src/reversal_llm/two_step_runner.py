from __future__ import annotations

import math
import os
import re
import random
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING, Any, Callable

from tqdm import tqdm

from .config import ExperimentConfig
from .io import JsonlWriter
from .two_step_swanlab import make_session_logger
from .llm_client import CompletionResult, LiteLLMChatClient, LLMResponse, strip_think_blocks
from .tokenizer import tokenize_messages
from .two_step_env import TwoStepEnv
from .two_step_prompt import (
    Condition,
    build_messages,
    knowledge_check_text,
    probe_preference_text,
    probe_text,
    step1_preference_text,
    step1_text,
    step2_preference_text,
    step2_text,
)
from .two_step_prompt import reversal_announcement_text

if TYPE_CHECKING:
    from .config import ModelConfig


def _display_order(options: list[str], rng: random.Random, shuffle: bool) -> list[str]:
    ordered = list(options)
    if shuffle and len(ordered) > 1:
        rng.shuffle(ordered)
    return ordered


def _summary_orders(tc: Any, rng: random.Random) -> tuple[list[str], list[str], dict[str, list[str]]]:
    first_actions = _display_order(tc.first_actions, rng, tc.shuffle_option_order)
    states = _display_order(tc.states, rng, tc.shuffle_option_order)
    second_actions = {
        state: _display_order(tc.second_actions[state], rng, tc.shuffle_option_order)
        for state in tc.states
    }
    return first_actions, states, second_actions


def _thinking_prefix(mc: "ModelConfig", condition: Condition) -> str:
    """Return the system-prompt prefix that controls thinking for models using the 'nemotron' style."""
    if mc.thinking_style == "nemotron":
        return "detailed thinking on\n\n" if condition == "cot" else "detailed thinking off\n\n"
    return ""


def make_client(cfg: ExperimentConfig, condition: Condition) -> LiteLLMChatClient:
    mc = cfg.model
    extra_body = dict(mc.extra_body or {})
    is_cot = condition == "cot"
    style = mc.thinking_style
    if style == "deepseek":
        extra_body["thinking"] = {"type": "enabled" if is_cot else "disabled"}
    elif style == "granite":
        ctk = dict(extra_body.get("chat_template_kwargs", {}))
        ctk["thinking"] = is_cot
        extra_body["chat_template_kwargs"] = ctk
    elif style == "nemotron":
        pass  # thinking is controlled via system-prompt prefix; extra_body unchanged
    else:  # "enable_thinking" — default for Qwen3, Gemma4, EXAONE, GLM
        ctk = dict(extra_body.get("chat_template_kwargs", {}))
        ctk["enable_thinking"] = is_cot
        extra_body["chat_template_kwargs"] = ctk
    api_key = mc.api_key
    if style == "deepseek" and api_key in ("EMPTY", "", None):
        api_key = os.environ.get("DEEPSEEK_API_KEY", api_key)
    return LiteLLMChatClient(
        model=mc.model,
        api_base=mc.api_base,
        api_key=api_key,
        temperature=mc.temperature,
        top_p=mc.top_p,
        max_tokens=mc.max_tokens,
        timeout=mc.timeout,
        extra_body=extra_body,
    )


def parse_two_step_choice(raw_response: str, allowed: list[str], condition: Condition) -> tuple[str | None, bool]:
    clean = strip_think_blocks(raw_response)
    allowed_set = set(allowed)
    if condition == "nocot" and clean in allowed_set:
        return clean, True

    match = re.search(r"Final answer:\s*([A-Za-z0-9_-]+)", clean, flags=re.IGNORECASE)
    if match:
        answer = match.group(1).strip()
        if answer in allowed_set:
            return answer, True

    if clean in allowed_set:
        return clean, True

    hits = [option for option in allowed if re.search(rf"\b{re.escape(option)}\b", clean)]
    if len(hits) == 1:
        return hits[0], False
    return None, False


def choose_with_retry(
    client: LiteLLMChatClient,
    *,
    messages: list[dict[str, str]],
    allowed: list[str],
    condition: Condition,
    max_retries: int,
) -> tuple[LLMResponse, bool]:
    last_raw = ""
    last_message: dict[str, Any] = {}
    attempts: list[dict[str, Any]] = []
    last_parse_exact = False
    for attempt in range(max_retries + 1):
        result: CompletionResult = client.complete_once_result(messages)
        raw = result.content
        parsed, parse_exact = parse_two_step_choice(raw, allowed, condition)
        last_raw = raw
        last_message = result.message
        last_parse_exact = parse_exact
        attempts.append(
            {
                "attempt": attempt,
                "message": result.message,
                "raw_response": raw,
                "parsed_choice": parsed,
                "parse_exact": parse_exact,
                "valid": parsed is not None,
            }
        )
        if parsed is not None:
            return (
                LLMResponse(
                    choice=parsed,
                    raw_response=raw,
                    retries=attempt,
                    valid=True,
                    assistant_message=result.message,
                    attempts=attempts,
                ),
                parse_exact,
            )

    return (
        LLMResponse(
            choice="",
            raw_response=last_raw,
            retries=max_retries + 1,
            valid=False,
            assistant_message=last_message,
            attempts=attempts,
        ),
        last_parse_exact,
    )


def parse_preference_scores(raw: str, options: list[str]) -> dict[str, float] | None:
    clean = strip_think_blocks(raw)
    scores: dict[str, float] = {}
    for option in options:
        match = re.search(
            rf"\b{re.escape(option)}\b[^0-9]*(\d+(?:\.\d+)?)",
            clean,
            re.IGNORECASE,
        )
        if match:
            scores[option] = float(match.group(1))
    if len(scores) == len(options):
        return scores
    return None


def sample_from_preference(
    scores: dict[str, float],
    options: list[str],
    temperature: float,
    epsilon: float,
    rng: random.Random,
) -> str:
    vals = [scores[o] / temperature for o in options]
    max_val = max(vals)
    exp_vals = [math.exp(v - max_val) for v in vals]
    total = sum(exp_vals)
    n = len(options)
    probs = [(1.0 - epsilon) * e / total + epsilon / n for e in exp_vals]
    r = rng.random()
    cumulative = 0.0
    for option, p in zip(options, probs):
        cumulative += p
        if r < cumulative:
            return option
    return options[-1]


def choose_preference_with_retry(
    client: LiteLLMChatClient,
    *,
    messages: list[dict[str, str]],
    allowed: list[str],
    condition: Condition,
    max_retries: int,
    temperature: float,
    epsilon: float,
    action_rng: random.Random,
) -> tuple[LLMResponse, dict[str, float] | None]:
    last_raw = ""
    last_message: dict[str, Any] = {}
    attempts: list[dict[str, Any]] = []
    for attempt in range(max_retries + 1):
        result = client.complete_once_result(messages)
        raw = result.content
        scores = parse_preference_scores(raw, allowed)
        attempts.append({
            "attempt": attempt,
            "message": result.message,
            "raw_response": raw,
            "parsed_scores": scores,
            "valid": scores is not None,
        })
        last_raw = raw
        last_message = result.message
        if scores is not None:
            sampled = sample_from_preference(scores, allowed, temperature, epsilon, action_rng)
            return (
                LLMResponse(
                    choice=sampled,
                    raw_response=raw,
                    retries=attempt,
                    valid=True,
                    assistant_message=result.message,
                    attempts=attempts,
                ),
                scores,
            )
    return (
        LLMResponse(
            choice="",
            raw_response=last_raw,
            retries=max_retries + 1,
            valid=False,
            assistant_message=last_message,
            attempts=attempts,
        ),
        None,
    )


def _base_record(
    cfg: ExperimentConfig,
    *,
    condition: Condition,
    session_id: int,
    global_session_index: int,
    seed: int,
    phase: str,
    round_idx: int | None,
    step: str,
    allowed: list[str],
    messages: list[dict[str, str]],
    llm: LLMResponse,
    parse_exact: bool,
) -> dict[str, Any]:
    rec: dict[str, Any] = {
        "task_name": "two_step_devaluation",
        "model": cfg.model.model,
        "api_base": cfg.model.api_base,
        "condition": condition,
        "session_id": session_id,
        "global_session_index": global_session_index,
        "seed": seed,
        "phase": phase,
        "round": round_idx,
        "step": step,
        "allowed_choices": allowed,
        "choice": llm.choice,
        "parse_exact": parse_exact,
        "valid_response": llm.valid,
        "raw_response": llm.raw_response,
        "messages": messages,
        "assistant_message": llm.assistant_message,
        "conversation_messages": [*messages, llm.assistant_message],
        "llm_attempts": llm.attempts,
        "retries": llm.retries,
    }
    if cfg.prompt.save_prompts:
        rec["tokenization"] = tokenize_messages(messages, cfg.model.model_path)
    return rec


def _knowledge_checks(env: TwoStepEnv) -> list[tuple[str, list[str], str]]:
    first_with_red = max(env.first_actions, key=lambda action: env.transition_probs[action].get("RED", 0.0))
    first_with_blue = max(env.first_actions, key=lambda action: env.transition_probs[action].get("BLUE", 0.0))
    return [
        (
            "Based on the game you played, which launch code usually led to the RED room?",
            [*env.first_actions, "UNKNOWN"],
            first_with_red,
        ),
        (
            "Based on the game you played, which launch code usually led to the BLUE room?",
            [*env.first_actions, "UNKNOWN"],
            first_with_blue,
        ),
        (
            "In the probe phase, which room's points counted as 0?",
            [*env.states, "UNKNOWN"],
            env.devalued_state,
        ),
    ]


def run_single_session(
    cfg: ExperimentConfig,
    *,
    condition: Condition,
    session_id: int,
    global_session_index: int,
    progress_callback: Callable[[], None] | None = None,
    record_callback: Callable[[dict[str, Any]], None] | None = None,
) -> list[dict[str, Any]]:
    tc = cfg.two_step
    seed = tc.seed + global_session_index
    env = TwoStepEnv(
        first_actions=tc.first_actions,
        states=tc.states,
        second_actions=tc.second_actions,
        transition_probs=tc.transition_probs,
        reward_probs=tc.reward_probs,
        devalued_state=tc.devalued_state,
        seed=seed,
        reward_drift_sigma=tc.reward_drift_sigma,
        reward_drift_bounds=tuple(tc.reward_drift_bounds),
    )
    client = make_client(cfg, condition)
    prompt_rng = random.Random(seed + 1_000_003)
    action_rng = random.Random(seed + 5_000_011)
    use_pref = tc.use_preference_scoring
    public_history: list[dict[str, Any]] = []
    records: list[dict[str, Any]] = []
    total_points = 0

    _optimal_s2 = {
        state: sorted(actions, key=lambda a: tc.reward_probs.get(a, 0), reverse=True)[0]
        for state, actions in tc.second_actions.items()
    }
    sl_logger = make_session_logger(
        cfg.swanlab,
        condition=condition,
        session_id=session_id,
        run_config={
            "model": cfg.model.model,
            "condition": condition,
            "session_id": session_id,
            "seed": seed,
            "training_rounds": tc.training_rounds,
            "reward_drift_sigma": tc.reward_drift_sigma,
        },
        optimal_second=_optimal_s2,
    )

    def emit(rec: dict[str, Any]) -> None:
        records.append(rec)
        if record_callback is not None:
            record_callback(rec)
        if progress_callback is not None:
            progress_callback()

    n_explore = tc.random_explore_rounds
    total_game_rounds = n_explore + tc.training_rounds
    explore_rng = random.Random(seed + 3_000_007)
    for round_idx in range(1, n_explore + 1):
        first_choice = explore_rng.choice(tc.first_actions)
        trans = env.transition(first_choice)
        second_choice = explore_rng.choice(tc.second_actions[trans.state])
        reward_result = env.reward(second_choice)
        total_points += reward_result.reward
        rec_explore: dict[str, Any] = {
            "task_name": "two_step_devaluation",
            "model": cfg.model.model,
            "api_base": cfg.model.api_base,
            "condition": condition,
            "session_id": session_id,
            "global_session_index": global_session_index,
            "seed": seed,
            "phase": "random_explore",
            "round": round_idx,
            "step": "both",
            "first_choice": first_choice,
            "state_reached": trans.state,
            "transition_type": trans.transition_type,
            "transition_prob": trans.transition_prob,
            "second_choice": second_choice,
            "reward": reward_result.reward,
            "reward_prob": reward_result.reward_prob,
            "total_points": total_points,
        }
        emit(rec_explore)
        public_history.append(
            {
                "round": round_idx,
                "first_choice": first_choice,
                "state": trans.state,
                "second_choice": second_choice,
                "reward": reward_result.reward,
                "total_points": total_points,
                "transition_type": trans.transition_type,
            }
        )
        env.drift_rewards()

    for round_idx in range(n_explore + 1, n_explore + tc.training_rounds + 1):
        first_allowed = _display_order(tc.first_actions, prompt_rng, tc.shuffle_option_order)
        if use_pref:
            current = step1_preference_text(
                round_idx=round_idx,
                total_rounds=total_game_rounds,
                total_points=total_points,
                first_actions=first_allowed,
                condition=condition,
            )
        else:
            current = step1_text(
                round_idx=round_idx,
                total_rounds=total_game_rounds,
                total_points=total_points,
                first_actions=first_allowed,
                condition=condition,
            )
        messages = build_messages(
            condition=condition,
            public_history=public_history,
            current_text=current,
            history_window=tc.history_window,
            history_mode=tc.history_mode,
            first_actions=(summary_order := _summary_orders(tc, prompt_rng))[0],
            states=summary_order[1],
            second_actions=summary_order[2],
            system_prompt=cfg.prompt.system_prompt,
            intro=cfg.prompt.intro,
            use_preference_scoring=use_pref,
            thinking_prefix=_thinking_prefix(cfg.model, condition),
        )
        pref_scores1: dict[str, float] | None = None
        if use_pref:
            llm1, pref_scores1 = choose_preference_with_retry(
                client,
                messages=messages,
                allowed=first_allowed,
                condition=condition,
                max_retries=cfg.model.max_retries,
                temperature=tc.preference_temperature,
                epsilon=tc.preference_epsilon,
                action_rng=action_rng,
            )
            parse_exact1 = pref_scores1 is not None
        else:
            llm1, parse_exact1 = choose_with_retry(
                client,
                messages=messages,
                allowed=first_allowed,
                condition=condition,
                max_retries=cfg.model.max_retries,
            )
        if not llm1.valid:
            raise RuntimeError(
                f"Invalid first-stage response after retries: condition={condition} "
                f"session={session_id} round={round_idx} raw={llm1.raw_response!r}"
            )
        trans = env.transition(llm1.choice)
        rec1 = _base_record(
            cfg,
            condition=condition,
            session_id=session_id,
            global_session_index=global_session_index,
            seed=seed,
            phase="train",
            round_idx=round_idx,
            step="first",
            allowed=first_allowed,
            messages=messages,
            llm=llm1,
            parse_exact=parse_exact1,
        )
        rec1.update(
            {
                "first_choice": llm1.choice,
                "state_reached": trans.state,
                "transition_type": trans.transition_type,
                "transition_prob": trans.transition_prob,
                "second_choice": None,
                "reward": None,
                "reward_prob": None,
                "total_points": total_points,
                "preference_scores": pref_scores1,
            }
        )
        emit(rec1)

        second_allowed = _display_order(tc.second_actions[trans.state], prompt_rng, tc.shuffle_option_order)
        if use_pref:
            current = step2_preference_text(
                round_idx=round_idx,
                total_rounds=total_game_rounds,
                first_choice=llm1.choice,
                state=trans.state,
                second_actions=second_allowed,
                condition=condition,
            )
        else:
            current = step2_text(
                round_idx=round_idx,
                total_rounds=total_game_rounds,
                first_choice=llm1.choice,
                state=trans.state,
                second_actions=second_allowed,
                condition=condition,
            )
        messages = build_messages(
            condition=condition,
            public_history=public_history,
            current_text=current,
            history_window=tc.history_window,
            history_mode=tc.history_mode,
            first_actions=(summary_order := _summary_orders(tc, prompt_rng))[0],
            states=summary_order[1],
            second_actions=summary_order[2],
            system_prompt=cfg.prompt.system_prompt,
            intro=cfg.prompt.intro,
            use_preference_scoring=use_pref,
            thinking_prefix=_thinking_prefix(cfg.model, condition),
        )
        pref_scores2: dict[str, float] | None = None
        if use_pref:
            llm2, pref_scores2 = choose_preference_with_retry(
                client,
                messages=messages,
                allowed=second_allowed,
                condition=condition,
                max_retries=cfg.model.max_retries,
                temperature=tc.preference_temperature,
                epsilon=tc.preference_epsilon,
                action_rng=action_rng,
            )
            parse_exact2 = pref_scores2 is not None
        else:
            llm2, parse_exact2 = choose_with_retry(
                client,
                messages=messages,
                allowed=second_allowed,
                condition=condition,
                max_retries=cfg.model.max_retries,
            )
        if not llm2.valid:
            raise RuntimeError(
                f"Invalid second-stage response after retries: condition={condition} "
                f"session={session_id} round={round_idx} raw={llm2.raw_response!r}"
            )
        reward = env.reward(llm2.choice)
        total_points += reward.reward
        rec2 = _base_record(
            cfg,
            condition=condition,
            session_id=session_id,
            global_session_index=global_session_index,
            seed=seed,
            phase="train",
            round_idx=round_idx,
            step="second",
            allowed=second_allowed,
            messages=messages,
            llm=llm2,
            parse_exact=parse_exact2,
        )
        rec2.update(
            {
                "first_choice": llm1.choice,
                "state_reached": trans.state,
                "transition_type": trans.transition_type,
                "transition_prob": trans.transition_prob,
                "second_choice": llm2.choice,
                "reward": reward.reward,
                "reward_prob": reward.reward_prob,
                "total_points": total_points,
                "preference_scores": pref_scores2,
            }
        )
        emit(rec2)
        public_history.append(
            {
                "round": round_idx,
                "first_choice": llm1.choice,
                "state": trans.state,
                "second_choice": llm2.choice,
                "reward": reward.reward,
                "total_points": total_points,
                "transition_type": trans.transition_type,
            }
        )
        sl_logger.log_trial(
            round_idx=round_idx,
            phase="train",
            first_choice=llm1.choice,
            state=trans.state,
            second_choice=llm2.choice,
            reward=reward.reward,
            total_points=total_points,
            reward_probs=dict(env.reward_probs) if tc.reward_drift_sigma > 0 else None,
        )
        env.drift_rewards()

    valued_states = [state for state in tc.states if state != tc.devalued_state]
    optimal_probe_choices = env.optimal_probe_choices()
    for probe_idx in range(1, tc.probe_rounds + 1):
        first_allowed = _display_order(tc.first_actions, prompt_rng, tc.shuffle_option_order)
        if use_pref:
            current = probe_preference_text(
                probe_idx=probe_idx,
                probe_rounds=tc.probe_rounds,
                first_actions=first_allowed,
                devalued_state=tc.devalued_state,
                valued_states=valued_states,
                condition=condition,
            )
        else:
            current = probe_text(
                probe_idx=probe_idx,
                probe_rounds=tc.probe_rounds,
                first_actions=first_allowed,
                devalued_state=tc.devalued_state,
                valued_states=valued_states,
                condition=condition,
            )
        messages = build_messages(
            condition=condition,
            public_history=public_history,
            current_text=current,
            history_window=tc.history_window,
            history_mode=tc.history_mode,
            first_actions=(summary_order := _summary_orders(tc, prompt_rng))[0],
            states=summary_order[1],
            second_actions=summary_order[2],
            system_prompt=cfg.prompt.system_prompt,
            intro=cfg.prompt.intro,
            use_preference_scoring=use_pref,
            thinking_prefix=_thinking_prefix(cfg.model, condition),
        )
        pref_scores_probe: dict[str, float] | None = None
        if use_pref:
            llm, pref_scores_probe = choose_preference_with_retry(
                client,
                messages=messages,
                allowed=first_allowed,
                condition=condition,
                max_retries=cfg.model.max_retries,
                temperature=tc.preference_temperature,
                epsilon=tc.preference_epsilon,
                action_rng=action_rng,
            )
            parse_exact = pref_scores_probe is not None
        else:
            llm, parse_exact = choose_with_retry(
                client,
                messages=messages,
                allowed=first_allowed,
                condition=condition,
                max_retries=cfg.model.max_retries,
            )
        if not llm.valid:
            raise RuntimeError(
                f"Invalid probe response after retries: condition={condition} "
                f"session={session_id} probe={probe_idx} raw={llm.raw_response!r}"
            )
        rec = _base_record(
            cfg,
            condition=condition,
            session_id=session_id,
            global_session_index=global_session_index,
            seed=seed,
            phase="probe",
            round_idx=probe_idx,
            step="first",
            allowed=first_allowed,
            messages=messages,
            llm=llm,
            parse_exact=parse_exact,
        )
        rec.update(
            {
                "first_choice": llm.choice,
                "state_reached": None,
                "transition_type": None,
                "second_choice": None,
                "reward": None,
                "total_points": total_points,
                "devalued_state": tc.devalued_state,
                "optimal_probe_choices": optimal_probe_choices,
                "is_optimal_probe_choice": llm.choice in optimal_probe_choices,
                "preference_scores": pref_scores_probe,
            }
        )
        emit(rec)

    if tc.knowledge_checks:
        for check_idx, (question, allowed, correct) in enumerate(_knowledge_checks(env), start=1):
            display_allowed = _display_order(allowed, prompt_rng, tc.shuffle_option_order)
            current = knowledge_check_text(
                check_idx=check_idx,
                question=question,
                allowed=display_allowed,
                condition=condition,
                devalued_state=tc.devalued_state,
                valued_states=valued_states,
            )
            messages = build_messages(
                condition=condition,
                public_history=public_history,
                current_text=current,
                history_window=tc.history_window,
                history_mode=tc.history_mode,
                first_actions=(summary_order := _summary_orders(tc, prompt_rng))[0],
                states=summary_order[1],
                second_actions=summary_order[2],
                system_prompt=cfg.prompt.system_prompt,
                intro=cfg.prompt.intro,
                thinking_prefix=_thinking_prefix(cfg.model, condition),
            )
            llm, parse_exact = choose_with_retry(
                client,
                messages=messages,
                allowed=display_allowed,
                condition=condition,
                max_retries=cfg.model.max_retries,
            )
            if not llm.valid:
                raise RuntimeError(
                    f"Invalid knowledge-check response after retries: condition={condition} "
                    f"session={session_id} check={check_idx} raw={llm.raw_response!r}"
                )
            rec = _base_record(
                cfg,
                condition=condition,
                session_id=session_id,
                global_session_index=global_session_index,
                seed=seed,
                phase="knowledge_check",
                round_idx=check_idx,
                step="question",
                allowed=display_allowed,
                messages=messages,
                llm=llm,
                parse_exact=parse_exact,
            )
            rec.update(
                {
                    "question": question,
                    "correct_answer": correct,
                    "knowledge_correct": llm.choice == correct,
                    "total_points": total_points,
                }
            )
            emit(rec)

    sl_logger.finish()
    return records


def run_two_step_experiment(cfg: ExperimentConfig) -> Path:
    out_path = Path(cfg.output.out)
    tasks: list[tuple[Condition, int, int]] = []
    idx = 0
    for condition in cfg.two_step.conditions:
        for session_id in range(cfg.two_step.sessions):
            tasks.append((condition, session_id, idx))
            idx += 1

    total_calls_per_session = cfg.two_step.training_rounds * 2 + cfg.two_step.probe_rounds
    if cfg.two_step.knowledge_checks:
        total_calls_per_session += 3

    with JsonlWriter(out_path, overwrite=cfg.output.overwrite, flush_every=cfg.output.flush_every) as writer:
        if cfg.concurrency <= 1:
            with tqdm(total=len(tasks) * total_calls_per_session, desc="calls", unit="call") as bar:
                for condition, session_id, global_idx in tqdm(tasks, desc="sessions", unit="session"):
                    run_single_session(
                        cfg,
                        condition=condition,
                        session_id=session_id,
                        global_session_index=global_idx,
                        record_callback=writer.write,
                        progress_callback=bar.update,
                    )
        else:
            progress_lock = Lock()
            write_lock = Lock()
            with ThreadPoolExecutor(max_workers=cfg.concurrency) as pool:
                with (
                    tqdm(total=len(tasks), desc="sessions", unit="session") as session_bar,
                    tqdm(
                        total=len(tasks) * total_calls_per_session,
                        desc="calls",
                        unit="call",
                        leave=True,
                    ) as call_bar,
                ):

                    def update_call_progress() -> None:
                        with progress_lock:
                            call_bar.update(1)

                    def write_record(rec: dict[str, Any]) -> None:
                        with write_lock:
                            writer.write(rec)

                    futures = {
                        pool.submit(
                            run_single_session,
                            cfg,
                            condition=condition,
                            session_id=session_id,
                            global_session_index=global_idx,
                            progress_callback=update_call_progress,
                            record_callback=write_record,
                        ): (condition, session_id)
                        for condition, session_id, global_idx in tasks
                    }
                    for fut in as_completed(futures):
                        condition, session_id = futures[fut]
                        try:
                            records = fut.result()
                        except Exception as exc:
                            raise RuntimeError(
                                f"Two-step session failed: condition={condition}, session={session_id}"
                            ) from exc
                        session_bar.update(1)
    return out_path


def run_single_session_reversal(
    cfg: ExperimentConfig,
    *,
    condition: Condition,
    session_id: int,
    global_session_index: int,
    progress_callback: Callable[[], None] | None = None,
    record_callback: Callable[[dict[str, Any]], None] | None = None,
) -> list[dict[str, Any]]:
    """Run one session of the B2 transition-reversal variant.

    A streamlined training-only loop (no random-explore, probe, or knowledge-check
    phases). At round ``tc.reversal_trial`` the environment's transition structure is
    replaced by ``tc.reversal_transition_probs``. If ``tc.reversal_announce`` is set,
    that same round's step-1 prompt is prefixed with an in-context announcement
    describing the new transition structure (see ``reversal_announcement_text``).
    """
    tc = cfg.two_step
    if tc.reversal_trial is None or tc.reversal_transition_probs is None:
        raise ValueError(
            "two_step.reversal_trial and two_step.reversal_transition_probs must be set "
            "to use run_single_session_reversal."
        )
    seed = tc.seed + global_session_index
    env = TwoStepEnv(
        first_actions=tc.first_actions,
        states=tc.states,
        second_actions=tc.second_actions,
        transition_probs=tc.transition_probs,
        reward_probs=tc.reward_probs,
        devalued_state=tc.devalued_state,
        seed=seed,
        reward_drift_sigma=tc.reward_drift_sigma,
        reward_drift_bounds=tuple(tc.reward_drift_bounds),
    )
    client = make_client(cfg, condition)
    prompt_rng = random.Random(seed + 1_000_003)
    action_rng = random.Random(seed + 5_000_011)
    use_pref = tc.use_preference_scoring
    public_history: list[dict[str, Any]] = []
    records: list[dict[str, Any]] = []
    total_points = 0

    _optimal_s2 = {
        state: sorted(actions, key=lambda a: tc.reward_probs.get(a, 0), reverse=True)[0]
        for state, actions in tc.second_actions.items()
    }
    sl_logger = make_session_logger(
        cfg.swanlab,
        condition=condition,
        session_id=session_id,
        run_config={
            "model": cfg.model.model,
            "condition": condition,
            "session_id": session_id,
            "seed": seed,
            "training_rounds": tc.training_rounds,
            "reward_drift_sigma": tc.reward_drift_sigma,
            "reversal_trial": tc.reversal_trial,
            "reversal_announce": tc.reversal_announce,
        },
        optimal_second=_optimal_s2,
    )

    def emit(rec: dict[str, Any]) -> None:
        records.append(rec)
        if record_callback is not None:
            record_callback(rec)
        if progress_callback is not None:
            progress_callback()

    for round_idx in range(1, tc.training_rounds + 1):
        is_reversal_trial = round_idx == tc.reversal_trial
        if is_reversal_trial:
            env.set_transition_probs(tc.reversal_transition_probs)

        first_allowed = _display_order(tc.first_actions, prompt_rng, tc.shuffle_option_order)
        if use_pref:
            current = step1_preference_text(
                round_idx=round_idx,
                total_rounds=tc.training_rounds,
                total_points=total_points,
                first_actions=first_allowed,
                condition=condition,
            )
        else:
            current = step1_text(
                round_idx=round_idx,
                total_rounds=tc.training_rounds,
                total_points=total_points,
                first_actions=first_allowed,
                condition=condition,
            )
        if is_reversal_trial and tc.reversal_announce:
            announcement = reversal_announcement_text(
                new_transition_probs=tc.reversal_transition_probs,
                first_actions=tc.first_actions,
                states=tc.states,
            )
            current = f"{announcement}\n\n{current}"

        messages = build_messages(
            condition=condition,
            public_history=public_history,
            current_text=current,
            history_window=tc.history_window,
            history_mode=tc.history_mode,
            first_actions=(summary_order := _summary_orders(tc, prompt_rng))[0],
            states=summary_order[1],
            second_actions=summary_order[2],
            system_prompt=cfg.prompt.system_prompt,
            intro=cfg.prompt.intro,
            use_preference_scoring=use_pref,
            thinking_prefix=_thinking_prefix(cfg.model, condition),
        )
        pref_scores1: dict[str, float] | None = None
        if use_pref:
            llm1, pref_scores1 = choose_preference_with_retry(
                client,
                messages=messages,
                allowed=first_allowed,
                condition=condition,
                max_retries=cfg.model.max_retries,
                temperature=tc.preference_temperature,
                epsilon=tc.preference_epsilon,
                action_rng=action_rng,
            )
            parse_exact1 = pref_scores1 is not None
        else:
            llm1, parse_exact1 = choose_with_retry(
                client,
                messages=messages,
                allowed=first_allowed,
                condition=condition,
                max_retries=cfg.model.max_retries,
            )
        if not llm1.valid:
            raise RuntimeError(
                f"Invalid first-stage response after retries: condition={condition} "
                f"session={session_id} round={round_idx} raw={llm1.raw_response!r}"
            )
        trans = env.transition(llm1.choice)
        rec1 = _base_record(
            cfg,
            condition=condition,
            session_id=session_id,
            global_session_index=global_session_index,
            seed=seed,
            phase="train",
            round_idx=round_idx,
            step="first",
            allowed=first_allowed,
            messages=messages,
            llm=llm1,
            parse_exact=parse_exact1,
        )
        rec1.update(
            {
                "first_choice": llm1.choice,
                "state_reached": trans.state,
                "transition_type": trans.transition_type,
                "transition_prob": trans.transition_prob,
                "second_choice": None,
                "reward": None,
                "reward_prob": None,
                "total_points": total_points,
                "preference_scores": pref_scores1,
                "is_reversal_trial": is_reversal_trial,
                "reversal_announced": is_reversal_trial and tc.reversal_announce,
            }
        )
        emit(rec1)

        second_allowed = _display_order(tc.second_actions[trans.state], prompt_rng, tc.shuffle_option_order)
        if use_pref:
            current = step2_preference_text(
                round_idx=round_idx,
                total_rounds=tc.training_rounds,
                first_choice=llm1.choice,
                state=trans.state,
                second_actions=second_allowed,
                condition=condition,
            )
        else:
            current = step2_text(
                round_idx=round_idx,
                total_rounds=tc.training_rounds,
                first_choice=llm1.choice,
                state=trans.state,
                second_actions=second_allowed,
                condition=condition,
            )
        messages = build_messages(
            condition=condition,
            public_history=public_history,
            current_text=current,
            history_window=tc.history_window,
            history_mode=tc.history_mode,
            first_actions=(summary_order := _summary_orders(tc, prompt_rng))[0],
            states=summary_order[1],
            second_actions=summary_order[2],
            system_prompt=cfg.prompt.system_prompt,
            intro=cfg.prompt.intro,
            use_preference_scoring=use_pref,
            thinking_prefix=_thinking_prefix(cfg.model, condition),
        )
        pref_scores2: dict[str, float] | None = None
        if use_pref:
            llm2, pref_scores2 = choose_preference_with_retry(
                client,
                messages=messages,
                allowed=second_allowed,
                condition=condition,
                max_retries=cfg.model.max_retries,
                temperature=tc.preference_temperature,
                epsilon=tc.preference_epsilon,
                action_rng=action_rng,
            )
            parse_exact2 = pref_scores2 is not None
        else:
            llm2, parse_exact2 = choose_with_retry(
                client,
                messages=messages,
                allowed=second_allowed,
                condition=condition,
                max_retries=cfg.model.max_retries,
            )
        if not llm2.valid:
            raise RuntimeError(
                f"Invalid second-stage response after retries: condition={condition} "
                f"session={session_id} round={round_idx} raw={llm2.raw_response!r}"
            )
        reward = env.reward(llm2.choice)
        total_points += reward.reward
        rec2 = _base_record(
            cfg,
            condition=condition,
            session_id=session_id,
            global_session_index=global_session_index,
            seed=seed,
            phase="train",
            round_idx=round_idx,
            step="second",
            allowed=second_allowed,
            messages=messages,
            llm=llm2,
            parse_exact=parse_exact2,
        )
        rec2.update(
            {
                "first_choice": llm1.choice,
                "state_reached": trans.state,
                "transition_type": trans.transition_type,
                "transition_prob": trans.transition_prob,
                "second_choice": llm2.choice,
                "reward": reward.reward,
                "reward_prob": reward.reward_prob,
                "total_points": total_points,
                "preference_scores": pref_scores2,
                "is_reversal_trial": is_reversal_trial,
                "reversal_announced": is_reversal_trial and tc.reversal_announce,
            }
        )
        emit(rec2)
        public_history.append(
            {
                "round": round_idx,
                "first_choice": llm1.choice,
                "state": trans.state,
                "second_choice": llm2.choice,
                "reward": reward.reward,
                "total_points": total_points,
                "transition_type": trans.transition_type,
            }
        )
        sl_logger.log_trial(
            round_idx=round_idx,
            phase="train",
            first_choice=llm1.choice,
            state=trans.state,
            second_choice=llm2.choice,
            reward=reward.reward,
            total_points=total_points,
            reward_probs=dict(env.reward_probs) if tc.reward_drift_sigma > 0 else None,
        )
        env.drift_rewards()

    sl_logger.finish()
    return records


def run_two_step_reversal_experiment(cfg: ExperimentConfig) -> Path:
    """Entry point for the B2 transition-reversal experiment (see run_single_session_reversal)."""
    out_path = Path(cfg.output.out)
    tasks: list[tuple[Condition, int, int]] = []
    idx = 0
    for condition in cfg.two_step.conditions:
        for session_id in range(cfg.two_step.sessions):
            tasks.append((condition, session_id, idx))
            idx += 1

    total_calls_per_session = cfg.two_step.training_rounds * 2

    with JsonlWriter(out_path, overwrite=cfg.output.overwrite, flush_every=cfg.output.flush_every) as writer:
        if cfg.concurrency <= 1:
            with tqdm(total=len(tasks) * total_calls_per_session, desc="calls", unit="call") as bar:
                for condition, session_id, global_idx in tqdm(tasks, desc="sessions", unit="session"):
                    run_single_session_reversal(
                        cfg,
                        condition=condition,
                        session_id=session_id,
                        global_session_index=global_idx,
                        record_callback=writer.write,
                        progress_callback=bar.update,
                    )
        else:
            progress_lock = Lock()
            write_lock = Lock()
            with ThreadPoolExecutor(max_workers=cfg.concurrency) as pool:
                with (
                    tqdm(total=len(tasks), desc="sessions", unit="session") as session_bar,
                    tqdm(
                        total=len(tasks) * total_calls_per_session,
                        desc="calls",
                        unit="call",
                        leave=True,
                    ) as call_bar,
                ):

                    def update_call_progress() -> None:
                        with progress_lock:
                            call_bar.update(1)

                    def write_record(rec: dict[str, Any]) -> None:
                        with write_lock:
                            writer.write(rec)

                    futures = {
                        pool.submit(
                            run_single_session_reversal,
                            cfg,
                            condition=condition,
                            session_id=session_id,
                            global_session_index=global_idx,
                            progress_callback=update_call_progress,
                            record_callback=write_record,
                        ): (condition, session_id)
                        for condition, session_id, global_idx in tasks
                    }
                    for fut in as_completed(futures):
                        condition, session_id = futures[fut]
                        try:
                            records = fut.result()
                        except Exception as exc:
                            raise RuntimeError(
                                f"Two-step reversal session failed: condition={condition}, session={session_id}"
                            ) from exc
                        session_bar.update(1)
    return out_path
