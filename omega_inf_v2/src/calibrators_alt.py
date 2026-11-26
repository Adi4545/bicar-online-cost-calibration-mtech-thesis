"""Lightweight, strictly receipt-only online billing calibrators for Omega Absolute ∞.

Strictly enforces the 100% quality-label-free receipt-only firewall:
  - Ex-ante pre-selection: `predict_log_corr(psi)` depends only on prompt features
    and state from steps 0..t-1.
  - Post-call update: `update(m_t, psi, y_r, t, ...)` observes ONLY selected arm m_t's
    clipped log-billing residual y_r (plus strictly ex-ante decision margin mu_norm
    when testing Mod F).
"""
from __future__ import annotations

from typing import Optional

import numpy as np


class BaseOnlineCalibrator:
    """Common interface for single-thread online log-billing calibrators."""

    name: str = "Base"

    def __init__(self, n_models: int, clip_corr_lo: float = -2.2, clip_corr_hi: float = 2.5) -> None:
        self.n_models = int(n_models)
        self.clip_corr_lo = float(clip_corr_lo)
        self.clip_corr_hi = float(clip_corr_hi)

    def predict_log_corr(self, psi: np.ndarray) -> np.ndarray:
        """Return shape (M,) predicted additive log-cost adjustment before selection."""
        raise NotImplementedError

    def update(self, m_t: int, psi: np.ndarray, y_r: float, t: int, mu_norm: float = 0.0) -> None:
        """Update calibrator state after observing selected arm m_t's realized residual y_r."""
        raise NotImplementedError


class IdentityCalibrator(BaseOnlineCalibrator):
    """Zero online billing correction (PD-Base baseline)."""

    name = "PD-Base"

    def predict_log_corr(self, psi: np.ndarray) -> np.ndarray:
        return np.zeros(self.n_models, dtype=np.float64)

    def update(self, m_t: int, psi: np.ndarray, y_r: float, t: int, mu_norm: float = 0.0) -> None:
        return None


class RunningAvgPmCalibrator(BaseOnlineCalibrator):
    """Per-model cumulative mean with empirical-Bayes shrinkage reg_pm."""

    name = "RunningAvg-PM"

    def __init__(self, n_models: int, reg_pm: float = 2.0, **kwargs) -> None:
        super().__init__(n_models, **kwargs)
        self.reg_pm = float(reg_pm)
        self.cnt = np.zeros(self.n_models, dtype=np.float64)
        self.sum = np.zeros(self.n_models, dtype=np.float64)
        self.theta = np.zeros(self.n_models, dtype=np.float64)

    def predict_log_corr(self, psi: np.ndarray) -> np.ndarray:
        return np.clip(self.theta, self.clip_corr_lo, self.clip_corr_hi)

    def update(self, m_t: int, psi: np.ndarray, y_r: float, t: int, mu_norm: float = 0.0) -> None:
        self.cnt[m_t] += 1.0
        self.sum[m_t] += float(y_r)
        self.theta[m_t] = self.sum[m_t] / (self.cnt[m_t] + self.reg_pm)


class EwmaPmCalibrator(BaseOnlineCalibrator):
    """Per-model exponentially weighted moving average (gamma_pm=0.95, reg_pm=2.0)."""

    name = "EWMA-PM"

    def __init__(self, n_models: int, gamma_pm: float = 0.95, reg_pm: float = 2.0, **kwargs) -> None:
        super().__init__(n_models, **kwargs)
        self.gamma_pm = float(gamma_pm)
        self.reg_pm = float(reg_pm)
        self.cnt = np.zeros(self.n_models, dtype=np.float64)
        self.sum = np.zeros(self.n_models, dtype=np.float64)
        self.theta = np.zeros(self.n_models, dtype=np.float64)

    def predict_log_corr(self, psi: np.ndarray) -> np.ndarray:
        return np.clip(self.theta, self.clip_corr_lo, self.clip_corr_hi)

    def update(self, m_t: int, psi: np.ndarray, y_r: float, t: int, mu_norm: float = 0.0) -> None:
        self.cnt[m_t] = self.gamma_pm * self.cnt[m_t] + 1.0
        self.sum[m_t] = self.gamma_pm * self.sum[m_t] + float(y_r)
        self.theta[m_t] = self.sum[m_t] / (self.cnt[m_t] + self.reg_pm)


class BiCaRSharedCalibrator(BaseOnlineCalibrator):
    """Bounded-Gram shared contextual ridge calibrator (`BiCaR-Shared`)."""

    name = "BiCaR-Shared"

    def __init__(
        self,
        n_models: int,
        p_dim: int,
        gamma_sh: float = 0.992,
        reg_sh: float = 30.0,
        resolve_every: int = 5,
        **kwargs,
    ) -> None:
        super().__init__(n_models, **kwargs)
        self.p_dim = int(p_dim)
        self.gamma_sh = float(gamma_sh)
        self.reg_sh = float(reg_sh)
        self.resolve_every = int(resolve_every)
        self.A = np.zeros((self.p_dim, self.p_dim), dtype=np.float64)
        self.b = np.zeros(self.p_dim, dtype=np.float64)
        self.w = np.zeros(self.p_dim, dtype=np.float64)
        self.I_reg = np.eye(self.p_dim, dtype=np.float64) * self.reg_sh

    def predict_log_corr(self, psi: np.ndarray) -> np.ndarray:
        val = float(np.clip(float(psi @ self.w), self.clip_corr_lo, self.clip_corr_hi))
        return np.full(self.n_models, val, dtype=np.float64)

    def update(self, m_t: int, psi: np.ndarray, y_r: float, t: int, mu_norm: float = 0.0) -> None:
        self.A *= self.gamma_sh
        self.A += np.outer(psi, psi)
        self.b *= self.gamma_sh
        self.b += float(y_r) * psi
        if (t + 1) % self.resolve_every == 0 or t < 20:
            self.w = np.linalg.solve(self.A + self.I_reg, self.b)


class EfraSharedCalibrator(BaseOnlineCalibrator):
    """EFRA-Shared (Salgado et al., 1988) regularized RLS shared contextual calibrator."""

    name = "EFRA-Shared"

    def __init__(
        self,
        n_models: int,
        p_dim: int,
        gamma: float = 0.992,
        beta: float = 0.002,
        delta: float = 0.005,
        **kwargs,
    ) -> None:
        super().__init__(n_models, **kwargs)
        self.p_dim = int(p_dim)
        self.gamma = float(gamma)
        self.beta = float(beta)
        self.delta = float(delta)
        self.P = np.eye(self.p_dim, dtype=np.float64) / 30.0
        self.w = np.zeros(self.p_dim, dtype=np.float64)
        self.I_p = np.eye(self.p_dim, dtype=np.float64)

    def predict_log_corr(self, psi: np.ndarray) -> np.ndarray:
        val = float(np.clip(float(psi @ self.w), self.clip_corr_lo, self.clip_corr_hi))
        return np.full(self.n_models, val, dtype=np.float64)

    def update(self, m_t: int, psi: np.ndarray, y_r: float, t: int, mu_norm: float = 0.0) -> None:
        Pv = self.P @ psi
        denom = self.gamma + float(psi @ Pv)
        gain = Pv / denom
        err = float(y_r) - float(psi @ self.w)
        self.w = self.w + gain * err
        P_new = (self.P - np.outer(gain, Pv)) / self.gamma
        P_new = P_new + self.beta * self.I_p - self.delta * (P_new @ P_new)
        self.P = 0.5 * (P_new + P_new.T)


# ---------------------------------------------------------------------------
# Family B — Lightweight Online Learning
# ---------------------------------------------------------------------------

class OnlineSgdCalibrator(BaseOnlineCalibrator):
    """Per-model (or shared contextual) SGD with squared or Huber loss."""

    def __init__(
        self,
        n_models: int,
        p_dim: int = 1,
        eta: float = 0.08,
        l2: float = 0.01,
        huber: bool = False,
        delta: float = 1.0,
        shared: bool = False,
        **kwargs,
    ) -> None:
        super().__init__(n_models, **kwargs)
        self.eta = float(eta)
        self.l2 = float(l2)
        self.huber = bool(huber)
        self.delta = float(delta)
        self.shared = bool(shared)
        if self.shared:
            self.w = np.zeros(p_dim, dtype=np.float64)
            self.name = "Online-SGD-Huber-Shared" if self.huber else "Online-SGD-Sq-Shared"
        else:
            self.theta = np.zeros(self.n_models, dtype=np.float64)
            self.name = "Online-SGD-Huber" if self.huber else "Online-SGD-Sq"

    def predict_log_corr(self, psi: np.ndarray) -> np.ndarray:
        if self.shared:
            val = float(np.clip(float(psi @ self.w), self.clip_corr_lo, self.clip_corr_hi))
            return np.full(self.n_models, val, dtype=np.float64)
        return np.clip(self.theta, self.clip_corr_lo, self.clip_corr_hi)

    def update(self, m_t: int, psi: np.ndarray, y_r: float, t: int, mu_norm: float = 0.0) -> None:
        if self.shared:
            err = float(y_r) - float(psi @ self.w)
            grad = float(np.clip(err, -self.delta, self.delta)) if self.huber else err
            # Normalize step weakly by 1 + ||psi||^2/20 to keep shared update Lipschitz-safe
            step = self.eta / (1.0 + 0.05 * float(np.dot(psi, psi)))
            self.w = (1.0 - self.eta * self.l2) * self.w + step * grad * psi
        else:
            err = float(y_r) - float(self.theta[m_t])
            grad = float(np.clip(err, -self.delta, self.delta)) if self.huber else err
            self.theta[m_t] = (1.0 - self.eta * self.l2) * self.theta[m_t] + self.eta * grad


class OnlinePaCalibrator(BaseOnlineCalibrator):
    """Online Passive-Aggressive Regression (PA-I, Crammer et al. 2006) on bicar_ctx."""

    name = "Online-PA"

    def __init__(
        self,
        n_models: int,
        p_dim: int,
        eps_pa: float = 0.10,
        C_pa: float = 0.15,
        **kwargs,
    ) -> None:
        super().__init__(n_models, **kwargs)
        self.p_dim = int(p_dim)
        self.eps_pa = float(eps_pa)
        self.C_pa = float(C_pa)
        self.w = np.zeros(self.p_dim, dtype=np.float64)

    def predict_log_corr(self, psi: np.ndarray) -> np.ndarray:
        val = float(np.clip(float(psi @ self.w), self.clip_corr_lo, self.clip_corr_hi))
        return np.full(self.n_models, val, dtype=np.float64)

    def update(self, m_t: int, psi: np.ndarray, y_r: float, t: int, mu_norm: float = 0.0) -> None:
        err = float(y_r) - float(psi @ self.w)
        loss = abs(err) - self.eps_pa
        if loss > 0.0:
            norm2 = max(float(np.dot(psi, psi)), 1e-8)
            tau = min(self.C_pa, loss / norm2)
            self.w += tau * (1.0 if err >= 0.0 else -1.0) * psi


class NlmsCalibrator(BaseOnlineCalibrator):
    """Normalized Least Mean Squares (NLMS) on bicar_ctx."""

    name = "NLMS"

    def __init__(self, n_models: int, p_dim: int, mu: float = 0.20, eps0: float = 5.0, **kwargs) -> None:
        super().__init__(n_models, **kwargs)
        self.p_dim = int(p_dim)
        self.mu = float(mu)
        self.eps0 = float(eps0)
        self.w = np.zeros(self.p_dim, dtype=np.float64)

    def predict_log_corr(self, psi: np.ndarray) -> np.ndarray:
        val = float(np.clip(float(psi @ self.w), self.clip_corr_lo, self.clip_corr_hi))
        return np.full(self.n_models, val, dtype=np.float64)

    def update(self, m_t: int, psi: np.ndarray, y_r: float, t: int, mu_norm: float = 0.0) -> None:
        err = float(y_r) - float(psi @ self.w)
        step = self.mu / (self.eps0 + float(np.dot(psi, psi)))
        self.w += step * err * psi


class SlidingWindowRidgeCalibrator(BaseOnlineCalibrator):
    """Exact FIFO sliding-window ridge regression on bicar_ctx (W=60, reg=15.0)."""

    name = "SlidingWindow-Ridge"

    def __init__(
        self,
        n_models: int,
        p_dim: int,
        window: int = 60,
        reg: float = 15.0,
        resolve_every: int = 5,
        **kwargs,
    ) -> None:
        super().__init__(n_models, **kwargs)
        self.p_dim = int(p_dim)
        self.W = int(window)
        self.reg = float(reg)
        self.resolve_every = int(resolve_every)
        self.buf_x = np.zeros((self.W, self.p_dim), dtype=np.float64)
        self.buf_y = np.zeros(self.W, dtype=np.float64)
        self.ptr = 0
        self.n_fill = 0
        self.A = np.zeros((self.p_dim, self.p_dim), dtype=np.float64)
        self.b = np.zeros(self.p_dim, dtype=np.float64)
        self.w = np.zeros(self.p_dim, dtype=np.float64)
        self.I_reg = np.eye(self.p_dim, dtype=np.float64) * self.reg

    def predict_log_corr(self, psi: np.ndarray) -> np.ndarray:
        val = float(np.clip(float(psi @ self.w), self.clip_corr_lo, self.clip_corr_hi))
        return np.full(self.n_models, val, dtype=np.float64)

    def update(self, m_t: int, psi: np.ndarray, y_r: float, t: int, mu_norm: float = 0.0) -> None:
        idx = self.ptr % self.W
        if self.n_fill >= self.W:
            old_x = self.buf_x[idx]
            old_y = self.buf_y[idx]
            self.A -= np.outer(old_x, old_x)
            self.b -= old_y * old_x
        self.buf_x[idx] = psi
        self.buf_y[idx] = float(y_r)
        self.ptr += 1
        self.n_fill = min(self.n_fill + 1, self.W)
        self.A += np.outer(psi, psi)
        self.b += float(y_r) * psi
        if self.ptr % 500 == 0:
            sub_x = self.buf_x[: self.n_fill]
            sub_y = self.buf_y[: self.n_fill]
            self.A = sub_x.T @ sub_x
            self.b = sub_x.T @ sub_y
        if self.ptr % self.resolve_every == 0 or self.ptr < 20:
            self.w = np.linalg.solve(self.A + self.I_reg, self.b)


class SlidingWindowMedianPmCalibrator(BaseOnlineCalibrator):
    """Per-model FIFO sliding-window median with empirical-Bayes shrinkage."""

    name = "SlidingWindow-Median-PM"

    def __init__(self, n_models: int, window: int = 40, reg_pm: float = 2.0, **kwargs) -> None:
        super().__init__(n_models, **kwargs)
        self.W = int(window)
        self.reg_pm = float(reg_pm)
        self.buf = np.zeros((self.n_models, self.W), dtype=np.float64)
        self.ptr = np.zeros(self.n_models, dtype=np.int64)
        self.theta = np.zeros(self.n_models, dtype=np.float64)

    def predict_log_corr(self, psi: np.ndarray) -> np.ndarray:
        return np.clip(self.theta, self.clip_corr_lo, self.clip_corr_hi)

    def update(self, m_t: int, psi: np.ndarray, y_r: float, t: int, mu_norm: float = 0.0) -> None:
        idx = int(self.ptr[m_t] % self.W)
        self.buf[m_t, idx] = float(y_r)
        self.ptr[m_t] += 1
        n_m = int(min(self.ptr[m_t], self.W))
        med = float(np.median(self.buf[m_t, :n_m]))
        self.theta[m_t] = (n_m / (n_m + self.reg_pm)) * med


# ---------------------------------------------------------------------------
# Mod A — Adaptive Forgetting
# ---------------------------------------------------------------------------

class AdaptiveEwmaPmCalibrator(BaseOnlineCalibrator):
    """Trigg-Leach normalized tracking-signal adaptive forgetting EWMA-PM."""

    name = "Adaptive-EWMA-PM"

    def __init__(
        self,
        n_models: int,
        gamma_min: float = 0.70,
        gamma_max: float = 0.96,
        beta: float = 0.20,
        reg_pm: float = 2.0,
        **kwargs,
    ) -> None:
        super().__init__(n_models, **kwargs)
        self.gamma_min = float(gamma_min)
        self.gamma_max = float(gamma_max)
        self.beta = float(beta)
        self.reg_pm = float(reg_pm)
        self.cnt = np.zeros(self.n_models, dtype=np.float64)
        self.sum = np.zeros(self.n_models, dtype=np.float64)
        self.theta = np.zeros(self.n_models, dtype=np.float64)
        self.s = np.zeros(self.n_models, dtype=np.float64)
        self.v = np.zeros(self.n_models, dtype=np.float64)

    def predict_log_corr(self, psi: np.ndarray) -> np.ndarray:
        return np.clip(self.theta, self.clip_corr_lo, self.clip_corr_hi)

    def update(self, m_t: int, psi: np.ndarray, y_r: float, t: int, mu_norm: float = 0.0) -> None:
        e = float(y_r) - float(self.theta[m_t])
        self.s[m_t] = (1.0 - self.beta) * self.s[m_t] + self.beta * e
        self.v[m_t] = (1.0 - self.beta) * self.v[m_t] + self.beta * abs(e)
        ratio = abs(self.s[m_t]) / (self.v[m_t] + 0.05)
        gamma_t = self.gamma_max - (self.gamma_max - self.gamma_min) * min(1.0, ratio * ratio)
        self.cnt[m_t] = gamma_t * self.cnt[m_t] + 1.0
        self.sum[m_t] = gamma_t * self.sum[m_t] + float(y_r)
        self.theta[m_t] = self.sum[m_t] / (self.cnt[m_t] + self.reg_pm)


# ---------------------------------------------------------------------------
# Mod B — Change-Point-Triggered Recalibration
# ---------------------------------------------------------------------------

class CusumEwmaPmCalibrator(BaseOnlineCalibrator):
    """Two-sided CUSUM partial reset over EWMA-PM."""

    name = "CUSUM-EWMA-PM"

    def __init__(
        self,
        n_models: int,
        k: float = 0.25,
        h: float = 1.50,
        rho_reset: float = 0.10,
        gamma_pm: float = 0.95,
        reg_pm: float = 2.0,
        **kwargs,
    ) -> None:
        super().__init__(n_models, **kwargs)
        self.k = float(k)
        self.h = float(h)
        self.rho_reset = float(rho_reset)
        self.gamma_pm = float(gamma_pm)
        self.reg_pm = float(reg_pm)
        self.cnt = np.zeros(self.n_models, dtype=np.float64)
        self.sum = np.zeros(self.n_models, dtype=np.float64)
        self.theta = np.zeros(self.n_models, dtype=np.float64)
        self.gp = np.zeros(self.n_models, dtype=np.float64)
        self.gm = np.zeros(self.n_models, dtype=np.float64)
        self.n_resets = 0

    def predict_log_corr(self, psi: np.ndarray) -> np.ndarray:
        return np.clip(self.theta, self.clip_corr_lo, self.clip_corr_hi)

    def update(self, m_t: int, psi: np.ndarray, y_r: float, t: int, mu_norm: float = 0.0) -> None:
        e = float(y_r) - float(self.theta[m_t])
        self.gp[m_t] = max(0.0, self.gp[m_t] + e - self.k)
        self.gm[m_t] = max(0.0, self.gm[m_t] - e - self.k)
        if self.gp[m_t] > self.h or self.gm[m_t] > self.h:
            self.cnt[m_t] *= self.rho_reset
            self.sum[m_t] *= self.rho_reset
            self.gp[m_t] = 0.0
            self.gm[m_t] = 0.0
            self.n_resets += 1
        self.cnt[m_t] = self.gamma_pm * self.cnt[m_t] + 1.0
        self.sum[m_t] = self.gamma_pm * self.sum[m_t] + float(y_r)
        self.theta[m_t] = self.sum[m_t] / (self.cnt[m_t] + self.reg_pm)


class PageHinkleyEwmaPmCalibrator(BaseOnlineCalibrator):
    """Two-sided Page-Hinkley partial reset over EWMA-PM."""

    name = "PageHinkley-EWMA-PM"

    def __init__(
        self,
        n_models: int,
        delta_ph: float = 0.15,
        lam_ph: float = 1.50,
        rho_reset: float = 0.10,
        gamma_pm: float = 0.95,
        reg_pm: float = 2.0,
        **kwargs,
    ) -> None:
        super().__init__(n_models, **kwargs)
        self.delta_ph = float(delta_ph)
        self.lam_ph = float(lam_ph)
        self.rho_reset = float(rho_reset)
        self.gamma_pm = float(gamma_pm)
        self.reg_pm = float(reg_pm)
        self.cnt = np.zeros(self.n_models, dtype=np.float64)
        self.sum = np.zeros(self.n_models, dtype=np.float64)
        self.theta = np.zeros(self.n_models, dtype=np.float64)
        self.ebar = np.zeros(self.n_models, dtype=np.float64)
        self.Up = np.zeros(self.n_models, dtype=np.float64)
        self.mp = np.zeros(self.n_models, dtype=np.float64)
        self.Um = np.zeros(self.n_models, dtype=np.float64)
        self.Mm = np.zeros(self.n_models, dtype=np.float64)
        self.n_resets = 0

    def predict_log_corr(self, psi: np.ndarray) -> np.ndarray:
        return np.clip(self.theta, self.clip_corr_lo, self.clip_corr_hi)

    def update(self, m_t: int, psi: np.ndarray, y_r: float, t: int, mu_norm: float = 0.0) -> None:
        e = float(y_r) - float(self.theta[m_t])
        self.ebar[m_t] = 0.9 * self.ebar[m_t] + 0.1 * e
        diff = e - self.ebar[m_t]
        self.Up[m_t] += diff - self.delta_ph
        self.mp[m_t] = min(self.mp[m_t], self.Up[m_t])
        self.Um[m_t] += diff + self.delta_ph
        self.Mm[m_t] = max(self.Mm[m_t], self.Um[m_t])
        if (self.Up[m_t] - self.mp[m_t] > self.lam_ph) or (self.Mm[m_t] - self.Um[m_t] > self.lam_ph):
            self.cnt[m_t] *= self.rho_reset
            self.sum[m_t] *= self.rho_reset
            self.ebar[m_t] = 0.0
            self.Up[m_t] = 0.0
            self.mp[m_t] = 0.0
            self.Um[m_t] = 0.0
            self.Mm[m_t] = 0.0
            self.n_resets += 1
        self.cnt[m_t] = self.gamma_pm * self.cnt[m_t] + 1.0
        self.sum[m_t] = self.gamma_pm * self.sum[m_t] + float(y_r)
        self.theta[m_t] = self.sum[m_t] / (self.cnt[m_t] + self.reg_pm)


# ---------------------------------------------------------------------------
# Mod C — Robust Billing Residuals
# ---------------------------------------------------------------------------

class HuberEwmaPmCalibrator(BaseOnlineCalibrator):
    """1-step IRLS Huber weighting on EWMA-PM."""

    name = "Huber-EWMA-PM"

    def __init__(
        self,
        n_models: int,
        delta_h: float = 0.75,
        gamma_pm: float = 0.95,
        reg_pm: float = 2.0,
        **kwargs,
    ) -> None:
        super().__init__(n_models, **kwargs)
        self.delta_h = float(delta_h)
        self.gamma_pm = float(gamma_pm)
        self.reg_pm = float(reg_pm)
        self.cnt = np.zeros(self.n_models, dtype=np.float64)
        self.sum = np.zeros(self.n_models, dtype=np.float64)
        self.theta = np.zeros(self.n_models, dtype=np.float64)

    def predict_log_corr(self, psi: np.ndarray) -> np.ndarray:
        return np.clip(self.theta, self.clip_corr_lo, self.clip_corr_hi)

    def update(self, m_t: int, psi: np.ndarray, y_r: float, t: int, mu_norm: float = 0.0) -> None:
        e = float(y_r) - float(self.theta[m_t])
        w_t = min(1.0, self.delta_h / max(abs(e), 1e-8))
        self.cnt[m_t] = self.gamma_pm * self.cnt[m_t] + w_t
        self.sum[m_t] = self.gamma_pm * self.sum[m_t] + w_t * float(y_r)
        self.theta[m_t] = self.sum[m_t] / (self.cnt[m_t] + self.reg_pm)


class RobustCusumEwmaPmCalibrator(BaseOnlineCalibrator):
    """Huber-weighted EWMA + winsorized two-sided CUSUM partial reset."""

    name = "Robust-CUSUM-EWMA"

    def __init__(
        self,
        n_models: int,
        delta_h: float = 1.00,
        delta_c: float = 1.00,
        k: float = 0.25,
        h: float = 1.50,
        rho_reset: float = 0.10,
        gamma_pm: float = 0.95,
        reg_pm: float = 2.0,
        **kwargs,
    ) -> None:
        super().__init__(n_models, **kwargs)
        self.delta_h = float(delta_h)
        self.delta_c = float(delta_c)
        self.k = float(k)
        self.h = float(h)
        self.rho_reset = float(rho_reset)
        self.gamma_pm = float(gamma_pm)
        self.reg_pm = float(reg_pm)
        self.cnt = np.zeros(self.n_models, dtype=np.float64)
        self.sum = np.zeros(self.n_models, dtype=np.float64)
        self.theta = np.zeros(self.n_models, dtype=np.float64)
        self.gp = np.zeros(self.n_models, dtype=np.float64)
        self.gm = np.zeros(self.n_models, dtype=np.float64)
        self.n_resets = 0

    def predict_log_corr(self, psi: np.ndarray) -> np.ndarray:
        return np.clip(self.theta, self.clip_corr_lo, self.clip_corr_hi)

    def update(self, m_t: int, psi: np.ndarray, y_r: float, t: int, mu_norm: float = 0.0) -> None:
        e = float(y_r) - float(self.theta[m_t])
        e_win = float(np.clip(e, -self.delta_c, self.delta_c))
        self.gp[m_t] = max(0.0, self.gp[m_t] + e_win - self.k)
        self.gm[m_t] = max(0.0, self.gm[m_t] - e_win - self.k)
        if self.gp[m_t] > self.h or self.gm[m_t] > self.h:
            self.cnt[m_t] *= self.rho_reset
            self.sum[m_t] *= self.rho_reset
            self.gp[m_t] = 0.0
            self.gm[m_t] = 0.0
            self.n_resets += 1
        w_t = min(1.0, self.delta_h / max(abs(e), 1e-8))
        self.cnt[m_t] = self.gamma_pm * self.cnt[m_t] + w_t
        self.sum[m_t] = self.gamma_pm * self.sum[m_t] + w_t * float(y_r)
        self.theta[m_t] = self.sum[m_t] / (self.cnt[m_t] + self.reg_pm)


# ---------------------------------------------------------------------------
# Mod F — Decision-Boundary / Margin-Weighted Calibration
# ---------------------------------------------------------------------------

class MarginWeightedEwmaPmCalibrator(BaseOnlineCalibrator):
    """Ex-ante decision-margin-weighted EWMA-PM."""

    name = "MarginWeighted-EWMA"

    def __init__(
        self,
        n_models: int,
        tau_m: float = 0.15,
        w_min: float = 0.20,
        gamma_pm: float = 0.95,
        reg_pm: float = 2.0,
        **kwargs,
    ) -> None:
        super().__init__(n_models, **kwargs)
        self.tau_m = float(tau_m)
        self.w_min = float(w_min)
        self.gamma_pm = float(gamma_pm)
        self.reg_pm = float(reg_pm)
        self.cnt = np.zeros(self.n_models, dtype=np.float64)
        self.sum = np.zeros(self.n_models, dtype=np.float64)
        self.theta = np.zeros(self.n_models, dtype=np.float64)

    def predict_log_corr(self, psi: np.ndarray) -> np.ndarray:
        return np.clip(self.theta, self.clip_corr_lo, self.clip_corr_hi)

    def update(self, m_t: int, psi: np.ndarray, y_r: float, t: int, mu_norm: float = 0.0) -> None:
        w_m = max(self.w_min, float(np.exp(-max(0.0, mu_norm) / self.tau_m)))
        self.cnt[m_t] = self.gamma_pm * self.cnt[m_t] + w_m
        self.sum[m_t] = self.gamma_pm * self.sum[m_t] + w_m * float(y_r)
        self.theta[m_t] = self.sum[m_t] / (self.cnt[m_t] + self.reg_pm)


class MarginWeightedBiCaRSharedCalibrator(BaseOnlineCalibrator):
    """Ex-ante decision-margin-weighted BiCaR-Shared contextual ridge."""

    name = "MarginWeighted-BiCaR"

    def __init__(
        self,
        n_models: int,
        p_dim: int,
        tau_m: float = 0.15,
        w_min: float = 0.20,
        gamma_sh: float = 0.992,
        reg_sh: float = 30.0,
        resolve_every: int = 5,
        **kwargs,
    ) -> None:
        super().__init__(n_models, **kwargs)
        self.p_dim = int(p_dim)
        self.tau_m = float(tau_m)
        self.w_min = float(w_min)
        self.gamma_sh = float(gamma_sh)
        self.reg_sh = float(reg_sh)
        self.resolve_every = int(resolve_every)
        self.A = np.zeros((self.p_dim, self.p_dim), dtype=np.float64)
        self.b = np.zeros(self.p_dim, dtype=np.float64)
        self.w = np.zeros(self.p_dim, dtype=np.float64)
        self.I_reg = np.eye(self.p_dim, dtype=np.float64) * self.reg_sh

    def predict_log_corr(self, psi: np.ndarray) -> np.ndarray:
        val = float(np.clip(float(psi @ self.w), self.clip_corr_lo, self.clip_corr_hi))
        return np.full(self.n_models, val, dtype=np.float64)

    def update(self, m_t: int, psi: np.ndarray, y_r: float, t: int, mu_norm: float = 0.0) -> None:
        w_m = max(self.w_min, float(np.exp(-max(0.0, mu_norm) / self.tau_m)))
        self.A *= self.gamma_sh
        self.A += w_m * np.outer(psi, psi)
        self.b *= self.gamma_sh
        self.b += (w_m * float(y_r)) * psi
        if (t + 1) % self.resolve_every == 0 or t < 20:
            self.w = np.linalg.solve(self.A + self.I_reg, self.b)


# ---------------------------------------------------------------------------
# Mod G — Independent Discovery: Sign-Run Concordance Reset
# ---------------------------------------------------------------------------

class SignRunEwmaPmCalibrator(BaseOnlineCalibrator):
    """Non-parametric sign-run concordance resetter over EWMA-PM (Mod G discovery)."""

    name = "SignRun-EWMA"

    def __init__(
        self,
        n_models: int,
        k_run: int = 4,
        delta0: float = 0.25,
        rho_reset: float = 0.25,
        gamma_pm: float = 0.95,
        reg_pm: float = 2.0,
        **kwargs,
    ) -> None:
        super().__init__(n_models, **kwargs)
        self.k_run = int(k_run)
        self.delta0 = float(delta0)
        self.rho_reset = float(rho_reset)
        self.gamma_pm = float(gamma_pm)
        self.reg_pm = float(reg_pm)
        self.cnt = np.zeros(self.n_models, dtype=np.float64)
        self.sum = np.zeros(self.n_models, dtype=np.float64)
        self.theta = np.zeros(self.n_models, dtype=np.float64)
        self.run_sign = np.zeros(self.n_models, dtype=np.int64)
        self.run_cnt = np.zeros(self.n_models, dtype=np.int64)
        self.n_resets = 0

    def predict_log_corr(self, psi: np.ndarray) -> np.ndarray:
        return np.clip(self.theta, self.clip_corr_lo, self.clip_corr_hi)

    def update(self, m_t: int, psi: np.ndarray, y_r: float, t: int, mu_norm: float = 0.0) -> None:
        e = float(y_r) - float(self.theta[m_t])
        if abs(e) <= self.delta0:
            self.run_cnt[m_t] = 0
        else:
            sgn = 1 if e > 0.0 else -1
            if sgn == self.run_sign[m_t]:
                self.run_cnt[m_t] += 1
            else:
                self.run_sign[m_t] = sgn
                self.run_cnt[m_t] = 1
            if self.run_cnt[m_t] >= self.k_run:
                self.cnt[m_t] *= self.rho_reset
                self.sum[m_t] *= self.rho_reset
                self.run_cnt[m_t] = 0
                self.n_resets += 1
        self.cnt[m_t] = self.gamma_pm * self.cnt[m_t] + 1.0
        self.sum[m_t] = self.gamma_pm * self.sum[m_t] + float(y_r)
        self.theta[m_t] = self.sum[m_t] / (self.cnt[m_t] + self.reg_pm)


def build_calibrator(name: str, n_models: int, p_dim: int = 19) -> BaseOnlineCalibrator:
    """Factory constructing a named online calibrator with frozen principled defaults."""
    key = name.strip()
    if key == "PD-Base":
        return IdentityCalibrator(n_models)
    if key == "RunningAvg-PM":
        return RunningAvgPmCalibrator(n_models)
    if key == "EWMA-PM":
        return EwmaPmCalibrator(n_models)
    if key == "BiCaR-Shared":
        return BiCaRSharedCalibrator(n_models, p_dim=p_dim)
    if key == "EFRA-Shared":
        return EfraSharedCalibrator(n_models, p_dim=p_dim)
    if key == "Online-SGD-Sq":
        return OnlineSgdCalibrator(n_models, p_dim=1, huber=False, shared=False)
    if key == "Online-SGD-Huber":
        return OnlineSgdCalibrator(n_models, p_dim=1, huber=True, shared=False)
    if key == "Online-SGD-Huber-Shared":
        return OnlineSgdCalibrator(n_models, p_dim=p_dim, huber=True, shared=True)
    if key == "Online-PA":
        return OnlinePaCalibrator(n_models, p_dim=p_dim)
    if key == "NLMS":
        return NlmsCalibrator(n_models, p_dim=p_dim)
    if key == "SlidingWindow-Ridge":
        return SlidingWindowRidgeCalibrator(n_models, p_dim=p_dim)
    if key == "SlidingWindow-Median-PM":
        return SlidingWindowMedianPmCalibrator(n_models)
    if key == "Adaptive-EWMA-PM":
        return AdaptiveEwmaPmCalibrator(n_models)
    if key == "CUSUM-EWMA-PM":
        return CusumEwmaPmCalibrator(n_models)
    if key == "PageHinkley-EWMA-PM":
        return PageHinkleyEwmaPmCalibrator(n_models)
    if key == "Huber-EWMA-PM":
        return HuberEwmaPmCalibrator(n_models)
    if key == "Robust-CUSUM-EWMA":
        return RobustCusumEwmaPmCalibrator(n_models)
    if key == "MarginWeighted-EWMA":
        return MarginWeightedEwmaPmCalibrator(n_models)
    if key == "MarginWeighted-BiCaR":
        return MarginWeightedBiCaRSharedCalibrator(n_models, p_dim=p_dim)
    if key == "SignRun-EWMA":
        return SignRunEwmaPmCalibrator(n_models)
    raise ValueError(f"Unknown calibrator name: {name!r}")
