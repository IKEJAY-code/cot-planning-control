"""
Bayesian ideal-observer reference policies for the two-step task (A4).

Simulates two reference agents that share the same Bayesian belief-updating
dynamics (leaky Beta-Bernoulli reward beliefs Q2, Dirichlet transition beliefs
T_hat, TD(lambda) model-free values Q_MF) used by the SSV-HMM, but make
stage-1 choices using only ONE value function:

  - "MF": stage-1 choice driven purely by Q_MF (model-free reward tracking)
  - "MB": stage-1 choice driven purely by Q_MB = sum_o T_hat(o|a1) * max_a2 Q2(o,a2)

Both agents use the same softmax temperatures and operate in the identical
drifting two-step environment as the LLM sessions, so their Daw 2x2
stay-probability signatures serve as canonical "ideal-MF" / "ideal-MB"
references against which empirical behaviour can be compared.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.special import softmax

from .two_step_ssvhmm import TrialData

# Task constants (must match two_step_env.py / two_step_fit.py)
# a1=0 (KIP) -> room 0 (RED) common (p=0.70); a1=1 (LUM) -> room 1 (BLUE) common (p=0.70)
COMMON_ROOM = {0: 0, 1: 1}
P_COMMON = 0.70
# room -> a2 reward-prob initial values: RED:{DAX:0.60,FEN:0.30}, BLUE:{MOP:0.40,ZIG:0.70}
INIT_REWARD_PROBS = np.array([[0.60, 0.30], [0.40, 0.70]])  # (room, a2)
DRIFT_SIGMA = 0.05
DRIFT_BOUNDS = (0.25, 0.75)


@dataclass
class IdealObserverParams:
    """Belief-updating dynamics (shared with SSV-HMM) + choice temperatures."""
    phi: float
    alpha1: float
    lam: float
    beta1: float = 8.0
    beta2: float = 10.0
    eps1: float = 0.0
    eps2: float = 0.0


def simulate_pure_policy(
    policy: str,
    params: IdealObserverParams,
    n_sessions: int = 50,
    n_trials: int = 250,
    seed: int = 0,
    per_stay_prob: float = 0.95,
) -> dict[int, list[TrialData]]:
    """Simulate `n_sessions` sessions of a pure-MF, pure-MB, or pure-PER agent.

    policy: "MF" (stage-1 driven by Q_MF), "MB" (driven by Q_MB), or
    "PER" (repeats the previous stage-1 action with probability
    `per_stay_prob`, independent of reward/transition history; stage-2
    choice is uniform random). PER serves as a reference for the
    near-ceiling, reward/transition-insensitive NoCoT pattern.
    """
    if policy not in ("MF", "MB", "PER"):
        raise ValueError(f"policy must be 'MF', 'MB', or 'PER', got {policy!r}")

    sessions: dict[int, list[TrialData]] = {}
    for sid in range(n_sessions):
        rng = np.random.default_rng(seed * 100_003 + sid)
        true_probs = INIT_REWARD_PROBS.copy()
        S = np.zeros((2, 2))
        F = np.zeros((2, 2))
        Q_MF = np.array([0.5, 0.5])
        N_trans = np.ones((2, 2))  # (a1, room) Dirichlet counts, pseudocount=1

        prev_a1: int | None = None
        trials: list[TrialData] = []
        for _ in range(n_trials):
            # Bayesian beliefs BEFORE this trial's outcome
            Q2 = (1.0 + S) / (2.0 + S + F)            # (room, a2)
            T_hat = N_trans / N_trans.sum(axis=1, keepdims=True)  # (a1, room)
            Q_MB = T_hat[:, 0] * Q2[0].max() + T_hat[:, 1] * Q2[1].max()  # (a1,)

            if policy == "PER":
                if prev_a1 is None:
                    a1 = int(rng.integers(2))
                elif rng.random() < per_stay_prob:
                    a1 = prev_a1
                else:
                    a1 = 1 - prev_a1
            else:
                Qval = Q_MF if policy == "MF" else Q_MB
                probs1 = softmax(params.beta1 * Qval)
                probs1 = (1 - params.eps1) * probs1 + params.eps1 / 2
                a1 = int(rng.choice(2, p=probs1))
            prev_a1 = a1

            # transition
            common_room = COMMON_ROOM[a1]
            o = common_room if rng.random() < P_COMMON else 1 - common_room

            # stage-2 choice
            if policy == "PER":
                a2 = int(rng.integers(2))
            else:
                probs2 = softmax(params.beta2 * Q2[o])
                probs2 = (1 - params.eps2) * probs2 + params.eps2 / 2
                a2 = int(rng.choice(2, p=probs2))

            # reward
            r = int(rng.random() < true_probs[o, a2])
            trials.append(TrialData(a1=a1, o=o, a2=a2, r=r))

            # belief updates
            q2_chosen = Q2[o, a2]
            delta_R = r - q2_chosen
            delta2 = q2_chosen - Q_MF[a1]
            Q_MF[a1] = Q_MF[a1] + params.alpha1 * (delta2 + params.lam * delta_R)

            S *= params.phi
            F *= params.phi
            S[o, a2] += r
            F[o, a2] += 1.0 - r

            N_trans[a1, o] += 1.0

            # drift true reward probabilities (Gaussian RW, reflecting bounds)
            lo, hi = DRIFT_BOUNDS
            noise = rng.normal(0.0, DRIFT_SIGMA, size=true_probs.shape)
            true_probs = true_probs + noise
            below = true_probs < lo
            above = true_probs > hi
            true_probs[below] = 2 * lo - true_probs[below]
            true_probs[above] = 2 * hi - true_probs[above]
            true_probs = np.clip(true_probs, lo, hi)

        sessions[sid] = trials

    return sessions


def transition_type(a1: int, o: int) -> str:
    return "common" if o == COMMON_ROOM[a1] else "rare"


def daw_2x2_session_stats(trials: list[TrialData]) -> dict[str, float]:
    """Per-session Daw 2x2 stay probabilities + reward/interaction effects.

    `stay_after_trial[t]` = 1 if a1[t+1] == a1[t], conditioned on trial t's
    reward and transition type (matches two_step_metrics.add_two_step_metrics).
    """
    a1 = np.array([t.a1 for t in trials])
    r = np.array([t.r for t in trials])
    is_common = np.array([transition_type(t.a1, t.o) == "common" for t in trials])

    stay = (a1[1:] == a1[:-1]).astype(float)
    r_t = r[:-1]
    common_t = is_common[:-1]

    def m(mask):
        return float(stay[mask].mean()) if mask.sum() else float("nan")

    src = m((r_t == 1) & common_t)
    sru = m((r_t == 1) & ~common_t)
    nrc = m((r_t == 0) & common_t)
    nru = m((r_t == 0) & ~common_t)

    return {
        "stay_rewarded_common": src,
        "stay_rewarded_rare": sru,
        "stay_unrewarded_common": nrc,
        "stay_unrewarded_rare": nru,
        "reward_effect": 0.5 * (src + sru) - 0.5 * (nrc + nru),
        "interaction_effect": (src - nrc) - (sru - nru),
    }


def daw_2x2_table(sessions: dict[int, list[TrialData]]) -> pd.DataFrame:
    rows = []
    for sid, trials in sessions.items():
        row = {"session_id": sid}
        row.update(daw_2x2_session_stats(trials))
        rows.append(row)
    return pd.DataFrame(rows)
