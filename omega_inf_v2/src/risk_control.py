"""Mod E: Uncertainty-aware budget affordability and heavy-tail risk controls.

Per Proposition 5 & Section 13, ex-ante affordability checks observe realized billing c_t
strictly post-call and therefore cannot promise deterministic probability-1 cumulative caps
under unbounded heavy-tailed reasoning bills. These guards provide causal risk control
aimed at reducing empirical upper-tail budget breaches (max_br, p99_br, pct_gt_105).
"""
from __future__ import annotations

from typing import Optional

import numpy as np


class BaseRiskGuard:
    """Ex-ante reserve multiplier over c_eff inside the affordability check."""

    name: str = "NoGuard"

    def __init__(self, n_models: int) -> None:
        self.n_models = int(n_models)

    def get_guard_mult(self) -> np.ndarray:
        """Return (M,) multiplicative reserve factor >= 1.0 for affordability gating."""
        return np.ones(self.n_models, dtype=np.float64)

    def update(self, m_t: int, c_t: float, c_eff_chosen: float) -> None:
        return None


class IdentityRiskGuard(BaseRiskGuard):
    name = "NoGuard"


class StaticMultRiskGuard(BaseRiskGuard):
    """Static multiplicative guard (e.g., train-only p99 residual ratio)."""

    def __init__(self, n_models: int, mult: float | np.ndarray, label: str = "Train-p99Guard") -> None:
        super().__init__(n_models)
        self.name = label
        arr = np.asarray(mult, dtype=np.float64)
        if arr.ndim == 0:
            self.mult = np.full(self.n_models, float(np.clip(arr, 1.0, 10.0)), dtype=np.float64)
        else:
            self.mult = np.clip(arr, 1.0, 10.0)

    def get_guard_mult(self) -> np.ndarray:
        return self.mult


class ACIQuantileGuard(BaseRiskGuard):
    """Online Adaptive Conformal Inference (ACI / pinball) per-arm quantile guard.

    Maintains a per-arm non-negative log-residual upper quantile q_{m, tau} on
    e_t = clip(log(c_t / c_eff_chosen), -3.0, 3.0):
      - miss = 1 if e_t >= q_{m_t, tau} else 0
      - q_{m_t, tau} <- clip(q_{m_t, tau} + eta_q * (miss - (1 - tau)), 0.0, q_max)
    Equivalently: increases by eta_q * tau on tail exceedances and decays by eta_q * (1 - tau)
    when realized bills stay inside the guard buffer.
    """

    def __init__(
        self,
        n_models: int,
        tau: float = 0.90,
        eta_q: float = 0.08,
        q_init: float = 0.0,
        q_max: float = 2.30,
        init_mult: Optional[np.ndarray] = None,
    ) -> None:
        super().__init__(n_models)
        self.tau = float(tau)
        self.eta_q = float(eta_q)
        self.q_max = float(q_max)
        if init_mult is not None:
            q0 = np.clip(np.log(np.maximum(np.asarray(init_mult, dtype=np.float64), 1.0)), 0.0, self.q_max)
            self.q_tau = q0.copy()
        else:
            self.q_tau = np.full(self.n_models, float(np.clip(q_init, 0.0, self.q_max)), dtype=np.float64)
        self.name = f"ACI-Q{int(round(100 * self.tau))}"
        self.n_exceed = 0

    def get_guard_mult(self) -> np.ndarray:
        return np.exp(np.clip(self.q_tau, 0.0, self.q_max))

    def update(self, m_t: int, c_t: float, c_eff_chosen: float) -> None:
        e_t = float(np.clip(np.log(max(float(c_t), 1e-8) / max(float(c_eff_chosen), 1e-8)), -3.0, 3.0))
        exceed = 1.0 if e_t >= self.q_tau[m_t] else 0.0
        if exceed > 0.0:
            self.n_exceed += 1
        # Pinball / ACI update: tau - 1[e_t < q] == exceed - (1 - tau)
        self.q_tau[m_t] = float(
            np.clip(self.q_tau[m_t] + self.eta_q * (exceed - (1.0 - self.tau)), 0.0, self.q_max)
        )


def compute_train_p99_guard(
    C_train: np.ndarray,
    C_hat_train: np.ndarray,
    per_model: bool = False,
    quantile: float = 0.99,
) -> np.ndarray | float:
    """Compute strictly train-only multiplicative p99 cost-ratio guard."""
    ratios = np.maximum(C_train, 1e-8) / np.maximum(C_hat_train, 1e-8)
    if per_model:
        q = np.quantile(ratios, quantile, axis=0)
        return np.clip(q, 1.0, 10.0)
    return float(np.clip(np.quantile(ratios, quantile), 1.0, 10.0))
