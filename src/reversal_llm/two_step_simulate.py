"""
Simulate-fit-recover validation for the SSV-HMM (A2).

Generates synthetic two-step task sessions directly from the SSV-HMM
generative model under five distinct latent-state regimes ("agent
profiles"). Each profile is defined by a 4x4 state-transition probability
matrix P (covariate weights b are set to zero, so P is a stationary Markov
chain over the four latent states {MB, MF, EXP, PER}) and shares the same 15
emission parameters (phi, alpha1, lam, beta_*, eta_*, rho_*, eps_*) taken
from the fitted CoT model. Re-fitting the full 4-state SSV-HMM on each
synthetic dataset (random initializations, blind to the ground-truth state
sequence and generative A/pi0) tests whether the posterior state occupancies
and the shared emission parameters can be recovered.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .two_step_ssvhmm import (
    ALPHA_T,
    GAMMA_C,
    N_A1,
    N_A2,
    N_ROOMS,
    N_STATES,
    TrialData,
)

# Task constants (must match two_step_env.py / two_step_ideal_observer.py)
COMMON_ROOM = {0: 0, 1: 1}
P_COMMON = 0.70
INIT_REWARD_PROBS = np.array([[0.60, 0.30], [0.40, 0.70]])  # (room, a2)
DRIFT_SIGMA = 0.05
DRIFT_BOUNDS = (0.25, 0.75)

EMISSION_KEYS = [
    "phi", "alpha1", "lam",
    "beta_mb1", "beta_mf1", "beta_exp1",
    "beta_mb2", "beta_mf2", "beta_exp2",
    "eta1", "eta2", "rho1", "rho2", "eps1", "eps2",
]

# Profile-specific 4x4 row-stochastic state-transition matrices
# (rows/cols ordered MB, MF, EXP, PER). With b=0, softmax(log(P[j,:]))==P[j,:],
# so A_logits = log(P) reproduces these transition probabilities exactly.
AGENT_PROFILES: dict[str, np.ndarray] = {
    "pure_PER": np.array([
        [0.500, 0.150, 0.150, 0.200],
        [0.050, 0.450, 0.050, 0.450],
        [0.050, 0.050, 0.450, 0.450],
        [0.005, 0.005, 0.005, 0.985],
    ]),
    "MF_dominant": np.array([
        [0.30, 0.50, 0.10, 0.10],
        [0.05, 0.92, 0.01, 0.02],
        [0.10, 0.50, 0.30, 0.10],
        [0.05, 0.50, 0.05, 0.40],
    ]),
    "MB_dominant": np.array([
        [0.85, 0.05, 0.05, 0.05],
        [0.30, 0.40, 0.10, 0.20],
        [0.30, 0.20, 0.40, 0.10],
        [0.30, 0.30, 0.10, 0.30],
    ]),
    "MF_PER_mixed": np.array([
        [0.05, 0.45, 0.05, 0.45],
        [0.02, 0.55, 0.03, 0.40],
        [0.05, 0.45, 0.05, 0.45],
        [0.02, 0.40, 0.03, 0.55],
    ]),
    "EXP_rich": np.array([
        [0.20, 0.20, 0.40, 0.20],
        [0.10, 0.30, 0.40, 0.20],
        [0.10, 0.10, 0.60, 0.20],
        [0.10, 0.20, 0.40, 0.30],
    ]),
}


def stationary_distribution(P: np.ndarray, n_iter: int = 10_000) -> np.ndarray:
    """Stationary distribution of a row-stochastic transition matrix via power iteration."""
    pi = np.full(P.shape[0], 1.0 / P.shape[0])
    for _ in range(n_iter):
        pi_next = pi @ P
        if np.allclose(pi_next, pi, atol=1e-14):
            pi = pi_next
            break
        pi = pi_next
    return pi / pi.sum()


def _softmax(x: np.ndarray) -> np.ndarray:
    x = x - x.max()
    e = np.exp(x)
    return e / e.sum()


@dataclass
class GenerativeParams:
    emission: dict          # 15 shared scalar emission parameters
    A_logits: np.ndarray    # (4, 4) = log(P), b is implicitly 0
    pi0: np.ndarray         # (4,) initial-state distribution
    z_params: dict          # exploration-bonus z-score normalization (from real data)


def make_generative_params(
    emission_params: dict, profile: str, z_params: dict
) -> GenerativeParams:
    P = AGENT_PROFILES[profile]
    A_logits = np.log(np.clip(P, 1e-6, 1.0))
    pi0 = stationary_distribution(P)
    return GenerativeParams(
        emission={k: emission_params[k] for k in EMISSION_KEYS},
        A_logits=A_logits,
        pi0=pi0,
        z_params=z_params,
    )


def simulate_session(
    gp: GenerativeParams, n_trials: int, rng: np.random.Generator
) -> tuple[list[TrialData], np.ndarray]:
    """Generate one session forward in time. Returns (trials, ground-truth z sequence)."""
    p = gp.emission
    mu_lt1, sig_lt1 = gp.z_params["log1p_tau1"]
    mu_lt2, sig_lt2 = gp.z_params["log1p_tau2"]
    mu_s, sig_s = gp.z_params["sigma"]

    S = np.zeros((N_ROOMS, N_A2))
    F = np.zeros((N_ROOMS, N_A2))
    Q_MF = np.array([0.5, 0.5])
    N_trans = np.ones((N_A1, N_ROOMS)) * ALPHA_T
    last_a1 = np.full(N_A1, -1, dtype=int)
    last_a2 = np.full((N_ROOMS, N_A2), -1, dtype=int)
    c1_trace = np.zeros(N_A1)
    c2_trace = np.zeros((N_ROOMS, N_A2))
    true_probs = INIT_REWARD_PROBS.copy()
    rewards: list[int] = []

    z_seq = np.zeros(n_trials, dtype=int)
    trials: list[TrialData] = []

    delta_R_prev = 0.0
    z_prev = -1

    for t in range(n_trials):
        # ── beliefs BEFORE this trial ──
        Q2 = (1.0 + S) / (2.0 + S + F)
        var = (1.0 + S) * (1.0 + F) / ((2.0 + S + F) ** 2 * (3.0 + S + F))
        sigma = np.sqrt(var)
        T_hat = N_trans / N_trans.sum(axis=1, keepdims=True)
        Q_MB = T_hat[:, 0] * Q2[0].max() + T_hat[:, 1] * Q2[1].max()
        Q_HYB = 0.5 * Q_MB + 0.5 * Q_MF

        tau1 = np.array(
            [t - last_a1[a] if last_a1[a] >= 0 else 0 for a in range(N_A1)],
            dtype=float,
        )
        tau2 = np.array(
            [[t - last_a2[o, a] if last_a2[o, a] >= 0 else 0 for a in range(N_A2)]
             for o in range(N_ROOMS)],
            dtype=float,
        )
        C1 = c1_trace.copy()
        C2 = c2_trace.copy()

        # exploration bonus (z-score normalization taken from real CoT data)
        log1p_tau2_z = (np.log1p(tau2) - mu_lt2) / sig_lt2
        sigma_z = (sigma - mu_s) / sig_s
        U2 = log1p_tau2_z + sigma_z
        log1p_tau1_z = (np.log1p(tau1) - mu_lt1) / sig_lt1
        U1 = log1p_tau1_z + (T_hat * U2.max(axis=1)).sum(axis=1)

        # ── sample latent state (b=0: transition depends only on z_prev) ──
        if t == 0:
            probs_z = gp.pi0
        else:
            probs_z = _softmax(gp.A_logits[z_prev, :])
        z = int(rng.choice(N_STATES, p=probs_z))
        z_seq[t] = z

        # ── stage-1 choice ──
        def ctr(x: np.ndarray) -> np.ndarray:
            return x - x.mean()

        Q_MB_c, Q_MF_c, Q_HYB_c, U1_c, C1_c = (ctr(x) for x in (Q_MB, Q_MF, Q_HYB, U1, C1))
        V1 = {
            0: p["beta_mb1"] * Q_MB_c,
            1: p["beta_mf1"] * Q_MF_c,
            2: p["beta_exp1"] * Q_HYB_c + p["eta1"] * U1_c,
            3: p["rho1"] * C1_c,
        }[z]
        probs1 = _softmax(V1)
        probs1 = (1 - p["eps1"]) * probs1 + p["eps1"] / N_A1
        a1 = int(rng.choice(N_A1, p=probs1))

        # ── transition ──
        common_room = COMMON_ROOM[a1]
        o = common_room if rng.random() < P_COMMON else 1 - common_room

        # ── stage-2 choice ──
        Q2_c, U2_c, C2_c = (ctr(x) for x in (Q2[o], U2[o], C2[o]))
        V2 = {
            0: p["beta_mb2"] * Q2_c,
            1: p["beta_mf2"] * Q2_c,
            2: p["beta_exp2"] * Q2_c + p["eta2"] * U2_c,
            3: p["rho2"] * C2_c,
        }[z]
        probs2 = _softmax(V2)
        probs2 = (1 - p["eps2"]) * probs2 + p["eps2"] / N_A2
        a2 = int(rng.choice(N_A2, p=probs2))

        r = int(rng.random() < true_probs[o, a2])
        trials.append(TrialData(a1=a1, o=o, a2=a2, r=r))
        rewards.append(r)

        # ── belief updates for next trial ──
        q2_chosen = Q2[o, a2]
        delta_R = r - q2_chosen
        delta2 = q2_chosen - Q_MF[a1]
        Q_MF[a1] = Q_MF[a1] + p["alpha1"] * (delta2 + p["lam"] * delta_R)

        S *= p["phi"]
        F *= p["phi"]
        S[o, a2] += r
        F[o, a2] += 1.0 - r

        N_trans[a1, o] += 1.0

        last_a1[a1] = t
        last_a2[o, a2] = t
        c1_trace = c1_trace * GAMMA_C
        c1_trace[a1] += 1.0
        c2_trace = c2_trace * GAMMA_C
        c2_trace[o, a2] += 1.0

        # drift true reward probabilities (Gaussian RW, reflecting bounds)
        lo, hi = DRIFT_BOUNDS
        noise = rng.normal(0.0, DRIFT_SIGMA, size=true_probs.shape)
        true_probs = true_probs + noise
        below = true_probs < lo
        above = true_probs > hi
        true_probs[below] = 2 * lo - true_probs[below]
        true_probs[above] = 2 * hi - true_probs[above]
        true_probs = np.clip(true_probs, lo, hi)

        delta_R_prev = delta_R
        z_prev = z

    return trials, z_seq


def simulate_sessions(
    gp: GenerativeParams, n_sessions: int, n_trials: int, seed: int
) -> tuple[dict[int, list[TrialData]], dict[int, np.ndarray]]:
    sessions: dict[int, list[TrialData]] = {}
    z_seqs: dict[int, np.ndarray] = {}
    for sid in range(n_sessions):
        rng = np.random.default_rng(seed * 100_003 + sid)
        trials, z_seq = simulate_session(gp, n_trials, rng)
        sessions[sid] = trials
        z_seqs[sid] = z_seq
    return sessions, z_seqs
