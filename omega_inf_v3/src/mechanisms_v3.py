"""Lightweight mechanisms, controllers, risk guards, and dollar-savings metrics for omega_inf_v3.

Strictly segregates the 0%-label receipt-only mechanisms from the sparse delayed-label track:
  - B4 Controllers: pd_base (eta=0.02), pd_damped (eta=0.005), mirror_exp (Dual Mirror Descent eta=0.05)
  - B1 Label-Free Length-Residual Monitor & Calibrator (uses ONLY realized out_tok vs hat_log_out)
  - B3 Sparse Delayed-Label Calibrator & Alert-Triggered Budget-Capped Labeler (strictly quarantined)
  - B5 Per-Model & Global TrainP99 Guard (strictly train-only multiplicative reserve factor)
  - B2 Convex Cost Bias transform
  - A3 Matched-Quality Dollar Savings metric ($/query, %, $/1k queries)
"""
from __future__ import annotations

from collections import deque
from typing import Deque, Dict, Optional, Tuple

import numpy as np


def step_controller_v3(
    controller: str,
    lam: float,
    c_t: float,
    target_b: float,
    scale_b: float,
    eta: float,
    lam_max: float,
    lam_floor: Optional[float] = None,
) -> float:
    """Single-step budget controller update for pd_base, pd_damped, and mirror_exp."""
    diff_norm = (float(c_t) - float(target_b)) / max(float(scale_b), 1e-12)
    if controller in ("pd_base", "pd_damped"):
        step = (float(eta) / max(float(scale_b), 1e-12)) * diff_norm
        return float(np.clip(float(lam) + step, 0.0, float(lam_max)))
    if controller == "mirror_exp":
        fl = float(lam_floor) if lam_floor is not None else 1e-4 / max(float(scale_b), 1e-6)
        base_lam = max(float(lam), fl)
        mult = float(np.exp(float(eta) * float(np.clip(diff_norm, -5.0, 5.0))))
        return float(np.clip(base_lam * mult, fl, float(lam_max)))
    raise ValueError(f"Unsupported controller: {controller!r}")


def apply_convex_cost_bias(
    c_eff: np.ndarray,
    target_b: float,
    beta: float = 0.0,
) -> np.ndarray:
    """Routing-aware super-linear cost scaling (no-op when beta == 0)."""
    if beta == 0.0:
        return c_eff
    ratio = np.clip(c_eff / max(float(target_b), 1e-8), 0.1, 10.0)
    return c_eff * (ratio ** float(beta))


class LengthResidMonitor:
    """Label-free passive EWMA monitor over unexpected log output length residuals.

    Tracks per-model ewma_lr[m] of clipped log(1 + out_tok) - hat_log_out(x, m).
    Never reads Y_true/Q_true.
    """

    def __init__(
        self,
        n_models: int,
        alpha: float = 0.15,
        tau: float = 0.60,
        min_obs: int = 3,
        clip_lr: float = 3.0,
    ) -> None:
        self.n_models = int(n_models)
        self.alpha = float(alpha)
        self.tau = float(tau)
        self.min_obs = int(min_obs)
        self.clip_lr = float(clip_lr)
        self.ewma_lr = np.zeros(self.n_models, dtype=np.float64)
        self.obs_cnt = np.zeros(self.n_models, dtype=np.int64)
        self.alerted_step = np.full(self.n_models, -1, dtype=np.int64)

    def update(self, m_t: int, out_tok_t: float, hat_log_out_t: float, t: int) -> Tuple[bool, float]:
        """Observe realized output tokens for selected arm m_t and emit (is_alert, lr)."""
        lr = float(np.log1p(max(float(out_tok_t), 0.0)) - float(hat_log_out_t))
        lr_clip = float(np.clip(lr, -self.clip_lr, self.clip_lr))
        self.obs_cnt[m_t] += 1
        a = self.alpha
        self.ewma_lr[m_t] = (1.0 - a) * self.ewma_lr[m_t] + a * lr_clip
        is_alert = (self.obs_cnt[m_t] >= self.min_obs) and (abs(self.ewma_lr[m_t]) > self.tau)
        if is_alert and self.alerted_step[m_t] < 0:
            self.alerted_step[m_t] = int(t)
        return bool(is_alert), lr_clip


class LengthResidQCal:
    """Label-free online quality-score adjustment from past length residuals (ZERO Q_true)."""

    def __init__(
        self,
        n_models: int,
        alpha: float = 0.15,
        gain: float = 0.08,
        max_pen: float = 0.25,
        mode: str = "neg_only",
        tau_deadzone: float = 0.0,
        shuffle_seed: Optional[int] = None,
    ) -> None:
        if mode not in ("neg_only", "two_sided_cautious"):
            raise ValueError(f"Unknown LengthResidQCal mode: {mode!r}")
        self.n_models = int(n_models)
        self.alpha = float(alpha)
        self.gain = float(gain)
        self.max_pen = float(max_pen)
        self.mode = mode
        self.tau_deadzone = float(tau_deadzone)
        self.monitor = LengthResidMonitor(n_models=n_models, alpha=alpha, tau=0.60, min_obs=3)
        self.rng = np.random.default_rng(shuffle_seed) if shuffle_seed is not None else None
        self.lr_history: list[float] = []
        self.delta_q = np.zeros(self.n_models, dtype=np.float64)

    def predict_delta_q(self) -> np.ndarray:
        """Return (M,) additive adjustment to Q_hat before arm selection."""
        return self.delta_q.copy()

    def update(self, m_t: int, out_tok_t: float, hat_log_out_t: float, t: int) -> None:
        lr = float(np.clip(np.log1p(max(float(out_tok_t), 0.0)) - float(hat_log_out_t), -3.0, 3.0))
        if self.rng is not None:
            self.lr_history.append(lr)
            idx = int(self.rng.integers(0, len(self.lr_history)))
            lr_used = self.lr_history[idx]
            # Feed shuffled residual into monitor state
            self.monitor.obs_cnt[m_t] += 1
            self.monitor.ewma_lr[m_t] = (1.0 - self.alpha) * self.monitor.ewma_lr[m_t] + self.alpha * lr_used
        else:
            self.monitor.update(m_t=m_t, out_tok_t=out_tok_t, hat_log_out_t=hat_log_out_t, t=t)

        val = float(self.monitor.ewma_lr[m_t])
        if self.mode == "neg_only":
            excess = max(0.0, val - self.tau_deadzone)
        else:
            excess = max(0.0, abs(val) - self.tau_deadzone)
        self.delta_q[m_t] = -float(np.clip(self.gain * excess, 0.0, self.max_pen))


class SparseDelayedQCal:
    """Strictly segregated sparse delayed-label online quality residual EWMA calibrator."""

    def __init__(
        self,
        n_models: int,
        sample_rate: float = 0.05,
        delay: int = 0,
        gamma_q: float = 0.92,
        reg_q: float = 2.0,
        clip_dq: float = 0.40,
        seed: int = 0,
    ) -> None:
        self.n_models = int(n_models)
        self.sample_rate = float(sample_rate)
        self.delay = int(delay)
        self.gamma_q = float(gamma_q)
        self.reg_q = float(reg_q)
        self.clip_dq = float(clip_dq)
        self.rng = np.random.default_rng(seed)
        self.num = np.zeros(self.n_models, dtype=np.float64)
        self.den = np.zeros(self.n_models, dtype=np.float64)
        self.delta_q = np.zeros(self.n_models, dtype=np.float64)
        self.queue: Deque[Tuple[int, int, float]] = deque()
        self.labels_requested = 0
        self.labels_applied = 0

    def predict_delta_q(self) -> np.ndarray:
        """Return (M,) additive quality correction based solely on revealed labels <= t."""
        return self.delta_q.copy()

    def _reveal_ready(self, t: int) -> None:
        while self.queue and self.queue[0][0] <= t:
            _, m_obs, err_obs = self.queue.popleft()
            self.num[m_obs] = self.gamma_q * self.num[m_obs] + float(err_obs)
            self.den[m_obs] = self.gamma_q * self.den[m_obs] + 1.0
            self.delta_q[m_obs] = float(
                np.clip(self.num[m_obs] / (self.den[m_obs] + self.reg_q), -self.clip_dq, self.clip_dq)
            )
            self.labels_applied += 1

    def reveal_before_step(self, t: int) -> None:
        """Reveal any queued labels whose reveal time <= t before step t selection."""
        self._reveal_ready(t=t)

    def should_request_label(
        self,
        m_t: int,
        t: int,
        out_tok_t: Optional[float] = None,
        hat_log_out_t: Optional[float] = None,
    ) -> bool:
        return bool(self.rng.random() < self.sample_rate)

    def record_observation(
        self,
        t: int,
        m_t: int,
        q_true_t: float,
        q_hat_t: float,
        out_tok_t: Optional[float] = None,
        hat_log_out_t: Optional[float] = None,
    ) -> None:
        """Post-selection hook: optionally sample q_true_t and enqueue at t + delay."""
        if self.should_request_label(m_t=m_t, t=t, out_tok_t=out_tok_t, hat_log_out_t=hat_log_out_t):
            self.labels_requested += 1
            err = float(q_true_t) - float(q_hat_t)
            self.queue.append((int(t + self.delay), int(m_t), err))
        if self.delay == 0:
            self._reveal_ready(t=t)


class AlertTriggeredSparseQCal(SparseDelayedQCal):
    """Alert-triggered burst labeling strictly capped at <= max_label_frac of stream T."""

    def __init__(
        self,
        n_models: int,
        stream_T: int = 1000,
        max_label_frac: float = 0.01,
        burst_k: int = 8,
        tau_alert: float = 0.60,
        alpha_lr: float = 0.15,
        delay: int = 0,
        gamma_q: float = 0.85,
        reg_q: float = 1.0,
        clip_dq: float = 0.45,
        seed: int = 0,
    ) -> None:
        super().__init__(
            n_models=n_models,
            sample_rate=0.0,
            delay=delay,
            gamma_q=gamma_q,
            reg_q=reg_q,
            clip_dq=clip_dq,
            seed=seed,
        )
        self.max_labels = 0 if float(max_label_frac) <= 0.0 else max(1, int(round(float(max_label_frac) * int(stream_T))))
        self.burst_k = int(burst_k)
        self.monitor = LengthResidMonitor(n_models=n_models, alpha=alpha_lr, tau=tau_alert, min_obs=3)
        self.burst_rem = np.zeros(self.n_models, dtype=np.int64)
        self.cooldown_until = np.zeros(self.n_models, dtype=np.int64)

    def should_request_label(
        self,
        m_t: int,
        t: int,
        out_tok_t: Optional[float] = None,
        hat_log_out_t: Optional[float] = None,
    ) -> bool:
        if out_tok_t is not None and hat_log_out_t is not None:
            is_alert, _ = self.monitor.update(m_t=m_t, out_tok_t=out_tok_t, hat_log_out_t=hat_log_out_t, t=t)
            if is_alert and self.burst_rem[m_t] == 0 and t >= self.cooldown_until[m_t]:
                self.burst_rem[m_t] = self.burst_k
                self.cooldown_until[m_t] = int(t) + 100
        if self.labels_requested >= self.max_labels:
            return False
        if self.burst_rem[m_t] > 0:
            self.burst_rem[m_t] -= 1
            return True
        return False


def compute_train_p99_per_model_guard(
    C_true_tr: np.ndarray,
    C_hat_tr: np.ndarray,
    quantile: float = 0.99,
    min_mult: float = 1.0,
    max_mult: float = 5.0,
    min_valid: int = 20,
) -> np.ndarray:
    """Strictly train-only per-model upper quantile multiplier over C_true / C_hat."""
    ratios = np.maximum(np.asarray(C_true_tr, dtype=np.float64), 1e-8) / np.maximum(
        np.asarray(C_hat_tr, dtype=np.float64), 1e-8
    )
    M = ratios.shape[1]
    finite_all = ratios[np.isfinite(ratios)]
    global_q = float(np.quantile(finite_all, quantile)) if len(finite_all) > 0 else 1.0
    out = np.empty(M, dtype=np.float64)
    for m in range(M):
        col = ratios[:, m]
        col = col[np.isfinite(col)]
        q_m = float(np.quantile(col, quantile)) if len(col) >= min_valid else global_q
        out[m] = float(np.clip(q_m, min_mult, max_mult))
    return out


def matched_quality_dollar_savings(
    costs_cand: np.ndarray,
    quals_cand: np.ndarray,
    costs_ref: np.ndarray,
    quals_ref: np.ndarray,
    n_grid: int = 200,
) -> Dict[str, float]:
    """Compute realized dollar and % cost savings of candidate vs reference at equal quality."""
    def _upper_hull_cost_fn(c: np.ndarray, q: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        c_arr = np.asarray(c, dtype=np.float64)
        q_arr = np.asarray(q, dtype=np.float64)
        order = np.lexsort((-q_arr, c_arr))
        c_s = c_arr[order]
        q_s = np.maximum.accumulate(q_arr[order])
        # Keep strictly non-decreasing unique quality knot points with minimum cost per level
        uniq_q, inv = np.unique(q_s, return_inverse=True)
        min_c = np.array([c_s[inv == k].min() for k in range(len(uniq_q))], dtype=np.float64)
        return min_c, uniq_q

    cc, qc = np.asarray(costs_cand, dtype=np.float64), np.asarray(quals_cand, dtype=np.float64)
    cr, qr = np.asarray(costs_ref, dtype=np.float64), np.asarray(quals_ref, dtype=np.float64)
    m_c = np.isfinite(cc) & np.isfinite(qc)
    m_r = np.isfinite(cr) & np.isfinite(qr)
    if m_c.sum() < 2 or m_r.sum() < 2:
        return {"mean_cost_saved_usd": float("nan"), "pct_cost_saved": float("nan"), "usd_saved_per_1k": float("nan"), "q_overlap_span": 0.0}

    c1, q1 = _upper_hull_cost_fn(cc[m_c], qc[m_c])
    c2, q2 = _upper_hull_cost_fn(cr[m_r], qr[m_r])
    q_lo = max(float(q1[0]), float(q2[0]))
    q_hi = min(float(q1[-1]), float(q2[-1]))
    if len(q1) < 2 or len(q2) < 2 or q_hi <= q_lo + 1e-9:
        return {"mean_cost_saved_usd": float("nan"), "pct_cost_saved": float("nan"), "usd_saved_per_1k": float("nan"), "q_overlap_span": 0.0}

    grid = np.linspace(q_lo, q_hi, int(n_grid))
    cost_c_interp = np.interp(grid, q1, c1)
    cost_r_interp = np.interp(grid, q2, c2)
    mean_c_cand = float(np.mean(cost_c_interp))
    mean_c_ref = float(np.mean(cost_r_interp))
    saved = mean_c_ref - mean_c_cand
    return {
        "mean_cost_saved_usd": float(saved),
        "pct_cost_saved": float(100.0 * saved / max(mean_c_ref, 1e-12)),
        "usd_saved_per_1k": float(1000.0 * saved),
        "q_overlap_span": float(q_hi - q_lo),
    }
