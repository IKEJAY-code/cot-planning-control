"""Frozen model-v2 parameter layout, transforms, priors, and initializers."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import betaln, gammaln

jax.config.update("jax_enable_x64", True)


class Candidate(str, Enum):
    FULL = "full"
    NO_MBR = "no_mbr"


LEARNING_NAMES = ("alpha1", "alpha2", "lambda", "alpha_c1", "alpha_o", "alpha_c2")
SIGNED_SHARED_NAMES = ("beta_c2", "rho1", "rho2")


def softplus_inverse(value: float) -> float:
    return float(np.log(np.expm1(value)))


def _simplex_from_free(raw: jax.Array, size: int) -> jax.Array:
    if size == 1:
        return jnp.ones((1,), dtype=jnp.float64)
    return jax.nn.softmax(jnp.concatenate((raw, jnp.zeros((1,), dtype=raw.dtype))))


def _free_from_simplex(probability: np.ndarray) -> np.ndarray:
    if len(probability) == 1:
        return np.empty(0, dtype=np.float64)
    return np.log(probability[:-1]) - np.log(probability[-1])


@dataclass(frozen=True)
class ParameterLayout:
    k: int
    candidate: Candidate
    slices: dict[str, slice]
    size: int

    @classmethod
    def create(cls, k: int, candidate: Candidate | str = Candidate.FULL) -> "ParameterLayout":
        candidate = Candidate(candidate)
        if not 1 <= k <= 6:
            raise ValueError("model-v2 supports K=1,...,6")
        cursor = 0
        slices: dict[str, slice] = {}

        def add(name: str, width: int) -> None:
            nonlocal cursor
            slices[name] = slice(cursor, cursor + width)
            cursor += width

        add("learning_raw", len(LEARNING_NAMES))
        if candidate is Candidate.FULL:
            add("beta_mbr_raw", k)
        add("beta_mfr_raw", k)
        add("beta_mbc", k)
        add("beta_mfc", k)
        add("bias1", k)
        add("beta_r2_raw", 1)
        add("beta_c2", 1)
        add("bias2", 2)
        add("rho1", 1)
        add("rho2", 1)
        if k > 1:
            add("pi_free", k - 1)
            add("q_raw", k)
            for row in range(k):
                add(f"v_free_{row}", k - 2)
        return cls(k=k, candidate=candidate, slices=slices, size=cursor)

    def get(self, vector: jax.Array, name: str) -> jax.Array:
        return vector[self.slices[name]]

    def unpack(self, vector: jax.Array) -> dict[str, jax.Array]:
        raw_learning = self.get(vector, "learning_raw")
        learning = jax.nn.sigmoid(raw_learning)
        params: dict[str, jax.Array] = {
            name: learning[index] for index, name in enumerate(LEARNING_NAMES)
        }
        if self.candidate is Candidate.FULL:
            params["beta_mbr"] = jax.nn.softplus(self.get(vector, "beta_mbr_raw"))
        else:
            params["beta_mbr"] = jnp.zeros((self.k,), dtype=jnp.float64)
        params.update(
            {
                "beta_mfr": jax.nn.softplus(self.get(vector, "beta_mfr_raw")),
                "beta_mbc": self.get(vector, "beta_mbc"),
                "beta_mfc": self.get(vector, "beta_mfc"),
                "bias1": self.get(vector, "bias1"),
                "beta_r2": jax.nn.softplus(self.get(vector, "beta_r2_raw"))[0],
                "beta_c2": self.get(vector, "beta_c2")[0],
                "bias2": self.get(vector, "bias2"),
                "rho1": self.get(vector, "rho1")[0],
                "rho2": self.get(vector, "rho2")[0],
            }
        )
        if self.k == 1:
            params["pi"] = jnp.ones((1,), dtype=jnp.float64)
            params["transition"] = jnp.ones((1, 1), dtype=jnp.float64)
            params["q"] = jnp.ones((1,), dtype=jnp.float64)
            return params

        pi = _simplex_from_free(self.get(vector, "pi_free"), self.k)
        q = jax.nn.sigmoid(self.get(vector, "q_raw"))
        transition = jnp.zeros((self.k, self.k), dtype=jnp.float64)
        for row in range(self.k):
            destinations = [col for col in range(self.k) if col != row]
            v = _simplex_from_free(self.get(vector, f"v_free_{row}"), self.k - 1)
            transition = transition.at[row, row].set(q[row])
            transition = transition.at[row, jnp.asarray(destinations)].set((1.0 - q[row]) * v)
        params["pi"] = pi
        params["q"] = q
        params["transition"] = transition
        return params

    def log_prior(self, vector: jax.Array) -> jax.Array:
        """Log prior in the frozen constrained MAP measure (no transform Jacobian)."""

        learning = self.get(vector, "learning_raw")
        total = -0.5 * jnp.sum((learning / 1.5) ** 2) - learning.size * jnp.log(
            1.5 * jnp.sqrt(2.0 * jnp.pi)
        )
        normal_raw_names = [
            "beta_mfr_raw",
            "beta_mbc",
            "beta_mfc",
            "bias1",
            "beta_r2_raw",
            "beta_c2",
            "bias2",
            "rho1",
            "rho2",
        ]
        if self.candidate is Candidate.FULL:
            normal_raw_names.append("beta_mbr_raw")
        for name in normal_raw_names:
            values = self.get(vector, name)
            total = total - 0.5 * jnp.sum((values / 3.0) ** 2) - values.size * jnp.log(
                3.0 * jnp.sqrt(2.0 * jnp.pi)
            )
        if self.k == 1:
            return total
        constrained = self.unpack(vector)
        pi = constrained["pi"]
        alpha_pi = jnp.full((self.k,), 1.0 + 2.0 / self.k)
        total = total + _dirichlet_logpdf(pi, alpha_pi)
        q = constrained["q"]
        total = total + jnp.sum((9.0 - 1.0) * jnp.log(q) + (3.0 - 1.0) * jnp.log1p(-q) - betaln(9.0, 3.0))
        alpha_v = jnp.full((self.k - 1,), 1.0 + 2.0 / (self.k - 1))
        transition = constrained["transition"]
        for row in range(self.k):
            v = jnp.delete(transition[row], row) / (1.0 - q[row])
            total = total + _dirichlet_logpdf(v, alpha_v)
        return total

    def neutral_vector(self) -> np.ndarray:
        vector = np.zeros(self.size, dtype=np.float64)
        nonnegative = ["beta_mfr_raw", "beta_r2_raw"]
        if self.candidate is Candidate.FULL:
            nonnegative.append("beta_mbr_raw")
        for name in nonnegative:
            vector[self.slices[name]] = softplus_inverse(1.0)
        if self.k > 1:
            vector[self.slices["pi_free"]] = 0.0
            vector[self.slices["q_raw"]] = np.log(0.8 / 0.2)
            for row in range(self.k):
                vector[self.slices[f"v_free_{row}"]] = 0.0
        return vector

    def random_vector(self, seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        vector = np.empty(self.size, dtype=np.float64)
        vector[self.slices["learning_raw"]] = rng.normal(0.0, 0.5, len(LEARNING_NAMES))
        signed = ["beta_mbc", "beta_mfc", "bias1", "beta_c2", "bias2", "rho1", "rho2"]
        for name in signed:
            width = self.slices[name].stop - self.slices[name].start
            vector[self.slices[name]] = rng.normal(0.0, 0.5, width)
        nonnegative = ["beta_mfr_raw", "beta_r2_raw"]
        if self.candidate is Candidate.FULL:
            nonnegative.append("beta_mbr_raw")
        for name in nonnegative:
            width = self.slices[name].stop - self.slices[name].start
            vector[self.slices[name]] = rng.normal(softplus_inverse(1.0), 0.5, width)
        if self.k > 1:
            pi = rng.dirichlet(np.full(self.k, 1.0 + 2.0 / self.k))
            vector[self.slices["pi_free"]] = _free_from_simplex(pi)
            q = rng.beta(9.0, 3.0, self.k)
            vector[self.slices["q_raw"]] = np.log(q) - np.log1p(-q)
            for row in range(self.k):
                v = rng.dirichlet(np.full(self.k - 1, 1.0 + 2.0 / (self.k - 1)))
                vector[self.slices[f"v_free_{row}"]] = _free_from_simplex(v)
        return vector

    def constrained_numpy(self, vector: np.ndarray) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in self.unpack(jnp.asarray(vector)).items():
            array = np.asarray(value)
            result[key] = float(array) if array.ndim == 0 else array.tolist()
        return result


def _dirichlet_logpdf(value: jax.Array, alpha: jax.Array) -> jax.Array:
    return gammaln(jnp.sum(alpha)) - jnp.sum(gammaln(alpha)) + jnp.sum(
        (alpha - 1.0) * jnp.log(value)
    )
