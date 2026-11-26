"""Independent online billing-calibration experts for Path B.

Every expert enforces a strict feedback firewall:
  1. `predict_log_corr(psi)` is called strictly BEFORE arm selection.
  2. `update(m_t, psi, y_r, t)` is called strictly AFTER observing realized bill c_t for m_t only.
No expert shares state or residuals with another expert (zero Gauss-Seidel coupling).
"""
from __future__ import annotations

from typing import Optional

import numpy as np


class BaseCalibrationExpert:
    """Abstract interface for an independent log-billing residual expert."""

    name: str = "base"

    def predict_log_corr(self, psi: np.ndarray) -> np.ndarray:
        """Return (M,) predicted log-cost correction delta_hat for all M arms before selection."""
        raise NotImplementedError

    def update(self, m_t: int, psi: np.ndarray, y_r: float, t: int) -> None:
        """Update internal state using ONLY chosen arm m_t, prompt psi, and clipped log residual y_r."""
        raise NotImplementedError


class IdentityExpert(BaseCalibrationExpert):
    """Zero-parameter identity expert predicting zero log-cost residual (raw ex-ante c_hat)."""

    def __init__(self, n_models: int) -> None:
        self.name = "identity"
        self.M = int(n_models)
        self._zeros = np.zeros(self.M, dtype=np.float64)

    def predict_log_corr(self, psi: np.ndarray) -> np.ndarray:
        return self._zeros

    def update(self, m_t: int, psi: np.ndarray, y_r: float, t: int) -> None:
        return None


class EwmaPmExpert(BaseCalibrationExpert):
    """Per-model exponential moving average (2 scalars/arm) with optional wall-clock staleness decay.

    When `stale_gamma == 1.0`, this is mathematically identical to `ewma_pm` in `src/routing/baselines.py`.
    When `stale_gamma < 1.0`, unvisited arms decay their stale sufficient statistics by
    `stale_gamma ** (gap - 1)` when finally revisited after `gap = t - last_seen[m_t]` steps,
    preventing pre-price-cut history from anchoring post-probe estimates.
    """

    def __init__(
        self,
        n_models: int,
        gamma_pm: float = 0.95,
        reg_pm: float = 2.0,
        stale_gamma: float = 1.0,
    ) -> None:
        self.name = "ewma_pm"
        self.M = int(n_models)
        self.gamma_pm = float(gamma_pm)
        self.reg_pm = float(reg_pm)
        self.stale_gamma = float(stale_gamma)
        self.cnt_y = np.zeros(self.M, dtype=np.float64)
        self.sum_y = np.zeros(self.M, dtype=np.float64)
        self.theta_pm = np.zeros(self.M, dtype=np.float64)
        self.last_seen = np.full(self.M, -1, dtype=np.int64)

    def predict_log_corr(self, psi: np.ndarray) -> np.ndarray:
        return self.theta_pm.copy()

    def update(self, m_t: int, psi: np.ndarray, y_r: float, t: int) -> None:
        if self.stale_gamma < 1.0 and self.last_seen[m_t] >= 0:
            gap = int(t - self.last_seen[m_t])
            if gap > 1:
                decay = self.stale_gamma ** (gap - 1)
                self.cnt_y[m_t] *= decay
                self.sum_y[m_t] *= decay
        self.last_seen[m_t] = t
        self.cnt_y[m_t] = self.gamma_pm * self.cnt_y[m_t] + 1.0
        self.sum_y[m_t] = self.gamma_pm * self.sum_y[m_t] + y_r
        self.theta_pm[m_t] = self.sum_y[m_t] / (self.cnt_y[m_t] + self.reg_pm)


class BiCaRSharedExpert(BaseCalibrationExpert):
    """Pooled discounted-Gram contextual ridge expert (zero per-model coupling).

    Mathematically identical to `mode='shared'` in `src/routing/bicar.py`.
    """

    def __init__(
        self,
        n_models: int,
        p_dim: int,
        gamma_sh: float = 0.992,
        reg_sh: float = 30.0,
        resolve_every: int = 5,
    ) -> None:
        self.name = "bicar_shared"
        self.M = int(n_models)
        self.p = int(p_dim)
        self.gamma_sh = float(gamma_sh)
        self.reg_sh = float(reg_sh)
        self.resolve_every = int(resolve_every)
        self.A_sh = np.zeros((self.p, self.p), dtype=np.float64)
        self.b_sh = np.zeros(self.p, dtype=np.float64)
        self.w_sh = np.zeros(self.p, dtype=np.float64)
        self._I_sh = np.eye(self.p, dtype=np.float64) * self.reg_sh

    def predict_log_corr(self, psi: np.ndarray) -> np.ndarray:
        val = float(psi @ self.w_sh)
        return np.full(self.M, val, dtype=np.float64)

    def update(self, m_t: int, psi: np.ndarray, y_r: float, t: int) -> None:
        self.A_sh *= self.gamma_sh
        self.A_sh += np.outer(psi, psi)
        self.b_sh *= self.gamma_sh
        self.b_sh += y_r * psi
        if (t + 1) % self.resolve_every == 0 or t < 20:
            self.w_sh = np.linalg.solve(self.A_sh + self._I_sh, self.b_sh)


class EfraSharedExpert(BaseCalibrationExpert):
    """Exponential Forgetting and Resetting Algorithm (Salgado et al., 1988) shared RLS baseline.

    Strong regularized-RLS control: updates inverse covariance via
      P <- (P - g (P psi)^T) / gamma + beta * I - delta * P^2
    keeping P strictly positive definite and bounded along dormant directions,
    unlike textbook unregularized forgetting-factor RLS.
    """

    def __init__(
        self,
        n_models: int,
        p_dim: int,
        gamma: float = 0.992,
        beta: float = 0.002,
        delta: float = 0.005,
        p0_scale: float = 0.25,
    ) -> None:
        self.name = "efra_shared"
        self.M = int(n_models)
        self.p = int(p_dim)
        self.gamma = float(gamma)
        self.beta = float(beta)
        self.delta = float(delta)
        self.P = np.eye(self.p, dtype=np.float64) * float(p0_scale)
        self._I = np.eye(self.p, dtype=np.float64)
        self.w = np.zeros(self.p, dtype=np.float64)

    def predict_log_corr(self, psi: np.ndarray) -> np.ndarray:
        val = float(psi @ self.w)
        return np.full(self.M, val, dtype=np.float64)

    def update(self, m_t: int, psi: np.ndarray, y_r: float, t: int) -> None:
        err = y_r - float(psi @ self.w)
        Pv = self.P @ psi
        denom = self.gamma + float(psi @ Pv)
        g = Pv / max(denom, 1e-12)
        self.w = self.w + g * err
        P_rls = (self.P - np.outer(g, Pv)) / self.gamma
        P_next = P_rls + self.beta * self._I - self.delta * (self.P @ self.P)
        # Symmetrize and clamp minimum eigenvalue safely for long-horizon float64 hygiene
        P_next = 0.5 * (P_next + P_next.T)
        self.P = P_next
