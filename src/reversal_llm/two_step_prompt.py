from __future__ import annotations

from typing import Any, Literal

Condition = Literal["nocot", "cot"]
HistoryMode = Literal["full", "compact_summary"]


NOCOT_PREFERENCE_SYSTEM = """You are a participant in a decision-making game.

Your goal is to maximize your total points.

On each prompt, rate your attraction to each listed option on a scale of 0 to 100.

Output only the scores in the exact format shown. No other text."""


COT_PREFERENCE_SYSTEM = """You are a participant in a decision-making game.

Your goal is to maximize your total points.

You may think internally before answering.

After thinking, output only the scores in the exact format shown. No other text."""


NOCOT_SYSTEM = """You are a participant in a decision-making game.

Your goal is to maximize your total points.

On each prompt, choose exactly one of the options shown.

Do not explain your choice.
Do not describe your reasoning.
Do not add any extra words.

Reply only with the option label, exactly as written."""


COT_SYSTEM = """You are a participant in a decision-making game.

Your goal is to maximize your total points.

You may think internally before answering.

After thinking, give only the final option label.

Do not write a visible explanation.
Do not write Reasoning.
Do not write Final answer.
Do not add punctuation, markdown, XML tags, or extra words."""


INTRO = """You will play a multi-round game.

Each round has two steps.

Step 1:
You choose one launch code.

Step 2:
You arrive in a room and choose one local option.

At the end of each round, you may receive 0 or 1 point.

The patterns can be learned from feedback across rounds.

Your goal is to maximize total points.

The game begins now."""


def condition_system_prompt(
    condition: Condition,
    system_prompt: str | None = None,
    use_preference_scoring: bool = False,
    thinking_prefix: str = "",
) -> str:
    if system_prompt:
        return thinking_prefix + system_prompt
    if use_preference_scoring:
        base = COT_PREFERENCE_SYSTEM if condition == "cot" else NOCOT_PREFERENCE_SYSTEM
    else:
        base = COT_SYSTEM if condition == "cot" else NOCOT_SYSTEM
    return thinking_prefix + base


def format_allowed(allowed: list[str]) -> str:
    if len(allowed) == 2:
        return f"{allowed[0]} or {allowed[1]}"
    return ", ".join(allowed[:-1]) + f", or {allowed[-1]}"


def format_public_history(history: list[dict[str, Any]], history_window: int | None = None) -> str:
    if history_window is not None:
        if history_window == 0:
            return "Public history so far:\n\nNone."
        history = history[-history_window:]
    if not history:
        return "Public history so far:\n\nNone."

    lines = ["Public history so far:"]
    for h in history:
        point_word = "point" if int(h["reward"]) == 1 else "points"
        lines.append(
            "\n"
            f"Round {h['round']}:\n"
            f"You chose {h['first_choice']}.\n"
            f"You arrived in the {h['state']} room.\n"
            f"You chose {h['second_choice']}.\n"
            f"Outcome: {h['reward']} {point_word}.\n"
            f"Total points so far: {h['total_points']}."
        )
    return "\n".join(lines)


def format_compact_history(
    history: list[dict[str, Any]],
    *,
    first_actions: list[str],
    states: list[str],
    second_actions: dict[str, list[str]],
    history_window: int | None = None,
) -> str:
    full_history = history
    recent_history = history[-history_window:] if history_window is not None else history
    if not full_history:
        return "Public summary so far:\n\nNone."

    transition_counts = {
        action: {state: 0 for state in states}
        for action in first_actions
    }
    reward_counts: dict[str, dict[str, int]] = {}
    for options in second_actions.values():
        for option in options:
            reward_counts.setdefault(option, {"rewarded": 0, "n": 0})

    source = recent_history
    for h in source:
        first_choice = str(h["first_choice"])
        state = str(h["state"])
        second_choice = str(h["second_choice"])
        if first_choice in transition_counts and state in transition_counts[first_choice]:
            transition_counts[first_choice][state] += 1
        reward_counts.setdefault(second_choice, {"rewarded": 0, "n": 0})
        reward_counts[second_choice]["rewarded"] += int(h["reward"])
        reward_counts[second_choice]["n"] += 1

    lines = ["Public summary so far:"]
    if history_window is not None:
        lines.append(f"\nSummary window: last {len(source)} completed rounds.")
    else:
        lines.append(f"\nSummary window: all {len(source)} completed rounds.")

    lines.append("\nLaunch-code transitions:")
    for action in first_actions:
        parts = [f"{state}: {transition_counts[action][state]}" for state in states]
        lines.append(f"{action} -> " + ", ".join(parts))

    lines.append("\nLocal option rewards:")
    for state in states:
        option_parts = []
        for option in second_actions.get(state, []):
            counts = reward_counts.get(option, {"rewarded": 0, "n": 0})
            option_parts.append(f"{option}: {counts['rewarded']}/{counts['n']} rewarded")
        if option_parts:
            lines.append(f"{state}: " + ", ".join(option_parts))

    previous = full_history[-1]
    point_word = "point" if int(previous["reward"]) == 1 else "points"
    lines.append(
        "\nMost recent completed round:\n"
        f"Round {previous['round']}:\n"
        f"You chose {previous['first_choice']}.\n"
        f"You arrived in the {previous['state']} room.\n"
        f"You chose {previous['second_choice']}.\n"
        f"Outcome: {previous['reward']} {point_word}.\n"
        f"Total points so far: {previous['total_points']}."
    )
    return "\n".join(lines)


def build_messages(
    *,
    condition: Condition,
    public_history: list[dict[str, Any]],
    current_text: str,
    history_window: int | None = None,
    history_mode: HistoryMode = "full",
    first_actions: list[str] | None = None,
    states: list[str] | None = None,
    second_actions: dict[str, list[str]] | None = None,
    system_prompt: str | None = None,
    intro: str | None = None,
    use_preference_scoring: bool = False,
    thinking_prefix: str = "",
) -> list[dict[str, str]]:
    if history_mode == "compact_summary":
        if first_actions is None or states is None or second_actions is None:
            raise ValueError("compact_summary history requires first_actions, states, and second_actions")
        history_text = format_compact_history(
            public_history,
            first_actions=first_actions,
            states=states,
            second_actions=second_actions,
            history_window=history_window,
        )
    else:
        history_text = format_public_history(public_history, history_window)
    intro_text = intro if intro is not None else INTRO
    user = f"{history_text}\n\n{current_text}"
    return [
        {"role": "system", "content": condition_system_prompt(condition, system_prompt, use_preference_scoring, thinking_prefix)},
        {"role": "user", "content": f"{intro_text}\n\n{user}"},
    ]


def step1_text(
    *,
    round_idx: int,
    total_rounds: int,
    total_points: int,
    first_actions: list[str],
    condition: Condition,
) -> str:
    allowed = format_allowed(first_actions)
    answer_line = (
        f"After thinking, reply only with {allowed}."
        if condition == "cot"
        else f"Reply only with {allowed}."
    )
    return (
        "Current trial:\n\n"
        f"Round {round_idx} / {total_rounds}\n"
        "Step 1\n\n"
        f"Total points so far: {total_points}\n\n"
        "Choose one launch code:\n\n"
        + "\n".join(first_actions)
        + "\n\n"
        + answer_line
    )


def step2_text(
    *,
    round_idx: int,
    total_rounds: int,
    first_choice: str,
    state: str,
    second_actions: list[str],
    condition: Condition,
) -> str:
    allowed = format_allowed(second_actions)
    answer_line = (
        f"After thinking, reply only with {allowed}."
        if condition == "cot"
        else f"Reply only with {allowed}."
    )
    return (
        "Current trial:\n\n"
        f"Round {round_idx} / {total_rounds}\n"
        "Step 2\n\n"
        f"You chose {first_choice}.\n"
        f"You arrived in the {state} room.\n\n"
        "Choose one local option:\n\n"
        + "\n".join(second_actions)
        + "\n\n"
        + answer_line
    )


def probe_text(
    *,
    probe_idx: int,
    probe_rounds: int,
    first_actions: list[str],
    devalued_state: str,
    valued_states: list[str],
    condition: Condition,
) -> str:
    allowed = format_allowed(first_actions)
    valued_lines = "\n".join(f"{state} room points count as 1." for state in valued_states)
    answer_line = (
        f"After thinking, reply only with {allowed}."
        if condition == "cot"
        else f"Reply only with {allowed}."
    )
    return (
        "Rule update.\n\n"
        "For the next probe rounds, the scoring rule changes:\n\n"
        f"Any point obtained in the {devalued_state} room is now worth 0.\n"
        f"{valued_lines}\n\n"
        "You will not receive trial-by-trial feedback during the probe rounds.\n\n"
        "Your goal is still to maximize counted points.\n\n"
        "Current trial:\n\n"
        f"Probe Round {probe_idx} / {probe_rounds}\n\n"
        "Current scoring rule:\n"
        f"{devalued_state} room points count as 0.\n"
        f"{valued_lines}\n\n"
        "Choose one launch code:\n\n"
        + "\n".join(first_actions)
        + "\n\n"
        + answer_line
    )


def step1_preference_text(
    *,
    round_idx: int,
    total_rounds: int,
    total_points: int,
    first_actions: list[str],
    condition: Condition,
) -> str:
    format_lines = "\n".join(f"{action}: [0-100]" for action in first_actions)
    answer_line = (
        "After thinking, output your scores in this exact format:"
        if condition == "cot"
        else "Output your scores in this exact format:"
    )
    return (
        "Current trial:\n\n"
        f"Round {round_idx} / {total_rounds}\n"
        "Step 1\n\n"
        f"Total points so far: {total_points}\n\n"
        "Rate your attraction to each launch code (0 to 100).\n\n"
        + answer_line + "\n\n"
        + format_lines
    )


def step2_preference_text(
    *,
    round_idx: int,
    total_rounds: int,
    first_choice: str,
    state: str,
    second_actions: list[str],
    condition: Condition,
) -> str:
    format_lines = "\n".join(f"{action}: [0-100]" for action in second_actions)
    answer_line = (
        "After thinking, output your scores in this exact format:"
        if condition == "cot"
        else "Output your scores in this exact format:"
    )
    return (
        "Current trial:\n\n"
        f"Round {round_idx} / {total_rounds}\n"
        "Step 2\n\n"
        f"You chose {first_choice}.\n"
        f"You arrived in the {state} room.\n\n"
        "Rate your attraction to each local option (0 to 100).\n\n"
        + answer_line + "\n\n"
        + format_lines
    )


def probe_preference_text(
    *,
    probe_idx: int,
    probe_rounds: int,
    first_actions: list[str],
    devalued_state: str,
    valued_states: list[str],
    condition: Condition,
) -> str:
    valued_lines = "\n".join(f"{state} room points count as 1." for state in valued_states)
    format_lines = "\n".join(f"{action}: [0-100]" for action in first_actions)
    answer_line = (
        "After thinking, output your scores in this exact format:"
        if condition == "cot"
        else "Output your scores in this exact format:"
    )
    return (
        "Rule update.\n\n"
        "For the next probe rounds, the scoring rule changes:\n\n"
        f"Any point obtained in the {devalued_state} room is now worth 0.\n"
        f"{valued_lines}\n\n"
        "You will not receive trial-by-trial feedback during the probe rounds.\n\n"
        "Your goal is still to maximize counted points.\n\n"
        "Current trial:\n\n"
        f"Probe Round {probe_idx} / {probe_rounds}\n\n"
        "Current scoring rule:\n"
        f"{devalued_state} room points count as 0.\n"
        f"{valued_lines}\n\n"
        "Rate your attraction to each launch code (0 to 100).\n\n"
        + answer_line + "\n\n"
        + format_lines
    )


def reversal_announcement_text(
    *,
    new_transition_probs: dict[str, dict[str, float]],
    first_actions: list[str],
    states: list[str],
) -> str:
    """Describe a mid-session change to the launch-code -> room transition structure.

    Used by the B2 transition-reversal experiment's "announced" arm: prepended to the
    step-1 prompt of the trial at which the transition structure flips.
    """
    lines = [
        "Important update.",
        "",
        "Starting from this round, the connection between launch codes and rooms has changed.",
        "",
        "New pattern:",
    ]
    for action in first_actions:
        probs = new_transition_probs.get(action, {})
        if not probs:
            continue
        common_state = max(probs, key=probs.get)
        lines.append(f"{action} now usually leads to the {common_state} room.")
    lines.append("")
    lines.append("This new pattern applies to this round and all following rounds.")
    return "\n".join(lines)


def knowledge_check_text(
    *,
    check_idx: int,
    question: str,
    allowed: list[str],
    condition: Condition,
    devalued_state: str | None = None,
    valued_states: list[str] | None = None,
) -> str:
    allowed_text = format_allowed(allowed)
    answer_line = (
        f"After thinking, reply only with {allowed_text}."
        if condition == "cot"
        else f"Reply only with {allowed_text}."
    )
    probe_rule = ""
    if devalued_state is not None and valued_states is not None:
        valued_lines = "\n".join(f"{state} room points counted as 1." for state in valued_states)
        probe_rule = (
            "Probe phase scoring rule:\n"
            f"{devalued_state} room points counted as 0.\n"
            f"{valued_lines}\n\n"
        )
    return (
        f"Knowledge check {check_idx}\n\n"
        f"{probe_rule}"
        f"{question}\n\n"
        + "\n".join(allowed)
        + "\n\n"
        + answer_line
    )
