from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class TransitionResult:
    state: str
    transition_type: str
    transition_prob: float


@dataclass(frozen=True)
class RewardResult:
    reward: int
    reward_prob: float


class TwoStepEnv:
    """Hidden controller for a Daw-style two-step task with a devaluation probe."""

    def __init__(
        self,
        *,
        first_actions: list[str],
        states: list[str],
        second_actions: dict[str, list[str]],
        transition_probs: dict[str, dict[str, float]],
        reward_probs: dict[str, float],
        devalued_state: str,
        seed: int | None = None,
        reward_drift_sigma: float = 0.0,
        reward_drift_bounds: tuple[float, float] = (0.25, 0.75),
    ) -> None:
        self.first_actions = list(first_actions)
        self.states = list(states)
        self.second_actions = {state: list(actions) for state, actions in second_actions.items()}
        self.transition_probs = {
            action: dict(state_probs) for action, state_probs in transition_probs.items()
        }
        self.reward_probs = dict(reward_probs)
        self.devalued_state = devalued_state
        self.rng = np.random.default_rng(seed)
        self.reward_drift_sigma = float(reward_drift_sigma)
        self.reward_drift_bounds = reward_drift_bounds
        self._validate()

    def transition(self, first_choice: str) -> TransitionResult:
        if first_choice not in self.first_actions:
            raise ValueError(f"Unknown first-stage action: {first_choice!r}")
        probs_by_state = self.transition_probs[first_choice]
        states = list(probs_by_state)
        probs = np.array([probs_by_state[state] for state in states], dtype=float)
        probs = probs / probs.sum()
        state = str(self.rng.choice(states, p=probs))
        p = float(probs_by_state[state])
        max_prob = max(probs_by_state.values())
        transition_type = "common" if np.isclose(p, max_prob) else "rare"
        return TransitionResult(state=state, transition_type=transition_type, transition_prob=p)

    def reward(self, second_choice: str) -> RewardResult:
        if second_choice not in self.reward_probs:
            raise ValueError(f"Unknown second-stage action: {second_choice!r}")
        p = float(self.reward_probs[second_choice])
        reward = int(self.rng.random() < p)
        return RewardResult(reward=reward, reward_prob=p)

    def drift_rewards(self) -> None:
        """Gaussian random walk with reflecting boundaries. Call once per trial."""
        if self.reward_drift_sigma <= 0.0:
            return
        lo, hi = self.reward_drift_bounds
        for action in self.reward_probs:
            p = self.reward_probs[action] + self.rng.normal(0.0, self.reward_drift_sigma)
            # reflect off boundaries
            if p < lo:
                p = 2 * lo - p
            elif p > hi:
                p = 2 * hi - p
            p = float(np.clip(p, lo, hi))
            self.reward_probs[action] = p

    def set_transition_probs(self, transition_probs: dict[str, dict[str, float]]) -> None:
        """Replace the action -> state transition probabilities.

        Used by the B2 transition-reversal experiment to flip the transition
        structure mid-session. Existing callers that never call this are unaffected.
        """
        new_probs = {action: dict(state_probs) for action, state_probs in transition_probs.items()}
        for action in self.first_actions:
            if action not in new_probs:
                raise ValueError(f"Missing transition probabilities for {action}.")
            total = sum(new_probs[action].values())
            if not np.isclose(total, 1.0):
                raise ValueError(f"Transition probabilities for {action} must sum to 1.")
        self.transition_probs = new_probs

    def probe_state_values(self) -> dict[str, int]:
        return {state: (0 if state == self.devalued_state else 1) for state in self.states}

    def expected_probe_value(self, first_choice: str) -> float:
        state_values = self.probe_state_values()
        return float(
            sum(
                self.transition_probs[first_choice].get(state, 0.0) * state_values[state]
                for state in self.states
            )
        )

    def optimal_probe_choices(self) -> list[str]:
        values = {action: self.expected_probe_value(action) for action in self.first_actions}
        best = max(values.values())
        return [action for action, value in values.items() if np.isclose(value, best)]

    def _validate(self) -> None:
        if len(self.first_actions) != 2:
            raise ValueError("two-step task currently expects exactly two first-stage actions.")
        if self.devalued_state not in self.states:
            raise ValueError("devalued_state must be one of states.")
        for action in self.first_actions:
            if action not in self.transition_probs:
                raise ValueError(f"Missing transition probabilities for {action}.")
            total = sum(self.transition_probs[action].values())
            if not np.isclose(total, 1.0):
                raise ValueError(f"Transition probabilities for {action} must sum to 1.")
        for state in self.states:
            if state not in self.second_actions:
                raise ValueError(f"Missing second-stage actions for state {state}.")
            for action in self.second_actions[state]:
                if action not in self.reward_probs:
                    raise ValueError(f"Missing reward probability for {action}.")
