"""Minimal standalone pure-NumPy reference implementation (~160 lines) verifying core math (A6).

Implements from scratch: PD-Base, EWMA-PM, BiCaR-Shared, SignRun-EWMA, DampedPD/MirrorExp
controllers, TrainP99 guard, and SparseQ-EWMA (on the explicitly separated sparse track).
"""
from __future__ import annotations

from collections import deque
from typing import Deque, Dict, Optional, Tuple
import numpy as np


def run_reference_core(
    Q_hat: np.ndarray,
    C_hat: np.ndarray,
    Q_true: np.ndarray,
    C_true: np.ndarray,
    X_ctx: np.ndarray,
    target_b: float,
    cheapest_idx: int,
    prior_c_fallback: float,
    lambda_init: float,
    cost_mode: str = "EWMA-PM",
    controller: str = "pd_base",
    eta: float = 0.02,
    k_run: int = 4,
    guard_mult: Optional[np.ndarray] = None,
    sparse_sample_mask: Optional[np.ndarray] = None,
    sparse_delay: int = 0,
    gamma_q: float = 0.92,
    reg_q: float = 2.0,
    clip_dq: float = 0.40,
) -> Dict[str, object]:
    """Minimal textbook implementation of the core online routing + calibration algorithms."""
    if cost_mode not in ("PD-Base", "EWMA-PM", "SignRun-EWMA", "BiCaR-Shared"):
        raise ValueError(f"Unsupported cost_mode: {cost_mode!r}")
    if controller not in ("pd_base", "pd_damped", "mirror_exp"):
        raise ValueError(f"Unsupported controller: {controller!r}")
    T, M = Q_hat.shape
    p = X_ctx.shape[1] + 1
    Psi = np.column_stack([np.ones(T, dtype=np.float64), X_ctx])
    scale_b = max(float(target_b), 1e-6)
    lam_max = 100.0 / scale_b
    lam_fl = 1e-4 / scale_b
    lam = float(np.clip(max(float(lambda_init), lam_fl), lam_fl, lam_max)) if controller == "mirror_exp" else float(np.clip(float(lambda_init), 0.0, lam_max))
    total_budget = float(target_b * T)
    cum_cost = 0.0

    # Cost-calibrator states
    cnt, s_y, theta = np.zeros(M), np.zeros(M), np.zeros(M)
    r_sign, r_cnt = np.zeros(M, dtype=np.int64), np.zeros(M, dtype=np.int64)
    A_sh, b_sh, w_sh = np.zeros((p, p)), np.zeros(p), np.zeros(p)
    I_sh = np.eye(p) * 30.0
    g_mult = np.ones(M) if guard_mult is None else np.asarray(guard_mult, dtype=np.float64)

    # Segregated sparse-label state
    q_num, q_den, d_q = np.zeros(M), np.zeros(M), np.zeros(M)
    q_queue: Deque[Tuple[int, int, float]] = deque()

    chosen = np.empty(T, dtype=np.int64)
    c_real = np.empty(T, dtype=np.float64)
    q_real = np.empty(T, dtype=np.float64)
    lam_trace = np.empty(T, dtype=np.float64)

    for t in range(T):
        while q_queue and q_queue[0][0] <= t:
            _, m_o, e_o = q_queue.popleft()
            q_num[m_o] = gamma_q * q_num[m_o] + e_o
            q_den[m_o] = gamma_q * q_den[m_o] + 1.0
            d_q[m_o] = float(np.clip(q_num[m_o] / (q_den[m_o] + reg_q), -clip_dq, clip_dq))

        lam_trace[t] = lam
        rem_steps, rem_budget = T - t, total_budget - cum_cost
        psi = Psi[t]

        if cost_mode == "PD-Base":
            d_c = np.zeros(M)
        elif cost_mode == "BiCaR-Shared":
            d_c = np.full(M, float(np.clip(float(psi @ w_sh), -2.2, 2.5)))
        else:
            d_c = np.clip(theta, -2.2, 2.5)

        c_eff = C_hat[t] * np.exp(d_c)
        q_eff = Q_hat[t] + d_q

        if rem_budget <= (rem_steps - 1) * prior_c_fallback + 0.5 * prior_c_fallback:
            m_t = int(cheapest_idx)
        else:
            scores = q_eff - lam * c_eff
            max_aff = max(rem_budget - (rem_steps - 1) * prior_c_fallback, prior_c_fallback)
            aff = (c_eff * g_mult) <= max_aff * 1.15
            m_t = int(np.argmax(np.where(aff, scores, -1e18) if aff.any() else scores))

        c_t, q_t = float(C_true[t, m_t]), float(Q_true[t, m_t])
        chosen[t], c_real[t], q_real[t] = m_t, c_t, q_t
        cum_cost += c_t
        y_r = float(np.clip(np.log(max(c_t, 1e-8) / max(float(C_hat[t, m_t]), 1e-8)), -3.0, 3.0))

        if cost_mode == "EWMA-PM":
            cnt[m_t] = 0.95 * cnt[m_t] + 1.0
            s_y[m_t] = 0.95 * s_y[m_t] + y_r
            theta[m_t] = s_y[m_t] / (cnt[m_t] + 2.0)
        elif cost_mode == "SignRun-EWMA":
            e = y_r - float(theta[m_t])
            if abs(e) <= 0.25:
                r_cnt[m_t] = 0
            else:
                sgn = 1 if e > 0.0 else -1
                r_cnt[m_t] = r_cnt[m_t] + 1 if sgn == r_sign[m_t] else 1
                r_sign[m_t] = sgn
                if r_cnt[m_t] >= k_run:
                    cnt[m_t] *= 0.25
                    s_y[m_t] *= 0.25
                    r_cnt[m_t] = 0
            cnt[m_t] = 0.95 * cnt[m_t] + 1.0
            s_y[m_t] = 0.95 * s_y[m_t] + y_r
            theta[m_t] = s_y[m_t] / (cnt[m_t] + 2.0)
        elif cost_mode == "BiCaR-Shared":
            A_sh = 0.992 * A_sh + np.outer(psi, psi)
            b_sh = 0.992 * b_sh + y_r * psi
            if (t + 1) % 5 == 0 or t < 20:
                w_sh = np.linalg.solve(A_sh + I_sh, b_sh)

        if sparse_sample_mask is not None and bool(sparse_sample_mask[t]):
            q_queue.append((int(t + sparse_delay), m_t, q_t - float(Q_hat[t, m_t])))
            if sparse_delay == 0:
                while q_queue and q_queue[0][0] <= t:
                    _, m_o, e_o = q_queue.popleft()
                    q_num[m_o] = gamma_q * q_num[m_o] + e_o
                    q_den[m_o] = gamma_q * q_den[m_o] + 1.0
                    d_q[m_o] = float(np.clip(q_num[m_o] / (q_den[m_o] + reg_q), -clip_dq, clip_dq))

        diff = (c_t - target_b) / scale_b
        if controller in ("pd_base", "pd_damped"):
            lam = float(np.clip(lam + (eta / scale_b) * diff, 0.0, lam_max))
        else:
            lam = float(np.clip(max(lam, lam_fl) * np.exp(eta * float(np.clip(diff, -5.0, 5.0))), lam_fl, lam_max))

    return {
        "chosen": chosen,
        "c_real": c_real,
        "q_real": q_real,
        "mean_quality": float(q_real.mean()),
        "mean_cost": float(c_real.mean()),
        "budget_ratio": float(c_real.mean() / max(target_b, 1e-12)),
        "std_lambda": float(np.std(lam_trace)),
    }
