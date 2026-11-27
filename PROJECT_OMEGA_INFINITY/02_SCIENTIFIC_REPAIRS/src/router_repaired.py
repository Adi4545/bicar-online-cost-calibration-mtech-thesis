#!/usr/bin/env python3
"""
Repaired Minimal Budget-Paced Router (P0 Gate A / C / G / Section K-L).
Core 5-equation design:
1. Choice: m_t = argmax_{m in E_t} (q_hat_{t,m} - lam_t * c_tilde_{t,m})
2. Dual Pacer: lam_{t+1} = clip(lam_t + (eta / max(b, 1e-6)**2) * (c_t - b), 0, lam_max)
3. Receipt Calibration (identity | ewma_pm): r_t = clip(log(c_t / c_hat_t), -3, 3);
   S_m <- gamma * S_m + r_t; N_m <- gamma * N_m + 1; factor_m = exp(clip(S_m / (N_m + reg), -3, 3))
4. Reserve Guard: running_min_c tracks min_{m} E[cheapest observed/prior feasible reserve];
   aff_t = remaining_budget - max(T - 1 - t, 0) * reserve_unit_cost * (1 - slack)
   If no model has guarded_c <= aff_t: fallback selects lowest guarded_c (NEVER silent unconstrained index 0).
5. Frozen-State Action-Switch Mechanism Logger (on exact pre-decision (lam_t, aff_t, c_hat_t, c_tilde_t)):
   Counts score-driven switches, eligibility-driven switches, and fallback events vs uncorrected c_hat.
"""
from __future__ import annotations

from typing import Dict, Optional
import numpy as np


def permute_object_array_deterministic(arr: np.ndarray, perm: np.ndarray) -> np.ndarray:
    """Fix U18: coerce to object dtype before indexing so Arrow/pandas string backends match numpy."""
    obj = np.asarray(arr, dtype=object)
    return obj[perm]


class PerModelEWMA:
    """Receipt-only exponentially weighted multiplicative log-cost residual calibrator."""

    def __init__(self, n_models: int, gamma: float = 0.95, reg: float = 2.0, log_clip: float = 3.0) -> None:
        self.n_models = int(n_models)
        self.gamma = float(gamma)
        self.reg = float(reg)
        self.log_clip = float(log_clip)
        self.S = np.zeros(self.n_models, dtype=np.float64)
        self.N = np.zeros(self.n_models, dtype=np.float64)

    def factors(self) -> np.ndarray:
        denom = np.where(self.N > 0.0, np.maximum(self.N + self.reg, 1e-12), 1.0)
        adj = np.where(self.N > 0.0, self.S / denom, 0.0)
        adj = np.clip(adj, -self.log_clip, self.log_clip)
        return np.exp(adj)

    def predict(self, c_hat_row: np.ndarray) -> np.ndarray:
        return np.asarray(c_hat_row, dtype=np.float64) * self.factors()

    def update(self, arm: int, c_hat_m: float, c_true_m: float) -> None:
        r = float(np.clip(np.log(max(float(c_true_m), 1e-12) / max(float(c_hat_m), 1e-12)), -self.log_clip, self.log_clip))
        self.S[arm] = self.gamma * self.S[arm] + r
        self.N[arm] = self.gamma * self.N[arm] + 1.0


def _pick_on_state(
    q_row: np.ndarray,
    c_eff: np.ndarray,
    c_guard: np.ndarray,
    lam: float,
    aff_t: float,
) -> tuple[int, np.ndarray, bool]:
    eligible = c_guard <= aff_t + 1e-15
    if np.any(eligible):
        scores = np.where(eligible, q_row - float(lam) * c_eff, -np.inf)
        max_s = np.max(scores)
        tied = eligible & (np.abs(scores - max_s) <= 1e-12)
        arm = int(np.argmin(np.where(tied, c_eff, np.inf)))
        return arm, eligible, False
    # Explicitly select cheapest guarded arm on fallback
    arm = int(np.argmin(c_guard))
    return arm, eligible, True


def run_repaired_router(
    q_hat: np.ndarray,
    c_hat: np.ndarray,
    c_true: np.ndarray,
    q_true: np.ndarray,
    target_avg_budget: float,
    eta: float = 0.002,
    lambda_init: float = 0.0,
    calibrator_mode: str = "ewma_pm",
    gamma_pm: float = 0.95,
    reg_pm: float = 2.0,
    use_reserve_guard: bool = True,
    reserve_mode: str = "running_cheapest",
    guard_mult: Optional[np.ndarray] = None,
    guard_slack: float = 0.0,
    prior_c_min: Optional[float] = None,
    track_action_switches: bool = True,
) -> Dict[str, object]:
    """
    Causal, zero-online-quality-label budget-paced router.
    Strictly uses C_true only for selected arm after decision; q_true only for offline evaluation metrics.
    """
    Q_h = np.asarray(q_hat, dtype=np.float64)
    C_h = np.asarray(c_hat, dtype=np.float64)
    C_t = np.asarray(c_true, dtype=np.float64)
    Q_t = np.asarray(q_true, dtype=np.float64)
    if Q_h.ndim != 2 or Q_h.shape[0] == 0 or Q_h.shape != C_h.shape or C_h.shape != C_t.shape or C_t.shape != Q_t.shape:
        raise ValueError(f"Invalid shapes or empty stream: {Q_h.shape}")
    if not (np.all(np.isfinite(Q_h)) and np.all(np.isfinite(C_h)) and np.all(np.isfinite(C_t))):
        raise ValueError("Non-finite values in q_hat, c_hat, or c_true.")
    if np.any(C_h <= 0.0) or np.any(C_t <= 0.0):
        raise ValueError("All predicted and true costs must be strictly positive (U18 fix).")
    if calibrator_mode not in {"identity", "none", "ewma_pm"}:
        raise ValueError(f"Unsupported calibrator_mode={calibrator_mode!r}; use 'identity' or 'ewma_pm'.")
    b = float(target_avg_budget)
    if not np.isfinite(b) or b <= 0.0 or b > 1e12:
        raise ValueError(f"Invalid target_avg_budget={target_avg_budget}")

    T, M = Q_h.shape
    total_budget = b * T
    lam_max = 100.0 / max(b, 1e-6)
    lam = float(np.clip(lambda_init, 0.0, lam_max))

    min_possible_total = float(np.sum(np.min(C_t, axis=1)))
    budget_feasible = bool(min_possible_total <= total_budget + 1e-12)

    cal = PerModelEWMA(M, gamma=gamma_pm, reg=reg_pm) if calibrator_mode == "ewma_pm" else None
    g_mult = np.ones(M, dtype=np.float64) if guard_mult is None else np.asarray(guard_mult, dtype=np.float64)

    # Initial running cheapest cost estimate strictly from pre-run prior or initial C_hat min (no C_true!)
    running_cheapest_c = float(prior_c_min) if prior_c_min is not None else float(np.min(C_h[0]))
    seen_min_realized = np.inf

    cum_cost = 0.0
    q_real = np.empty(T, dtype=np.float64)
    c_real = np.empty(T, dtype=np.float64)
    lams = np.empty(T, dtype=np.float64)
    fallbacks = 0
    score_switches = 0
    elig_switches = 0
    fb_switches = 0
    total_switches = 0

    for t in range(T):
        c_hat_row = C_h[t]
        c_tilde = cal.predict(c_hat_row) if cal is not None else c_hat_row
        c_guard_cal = c_tilde * g_mult
        c_guard_raw = c_hat_row * g_mult

        if use_reserve_guard:
            if reserve_mode == "running_cheapest":
                res_unit = min(running_cheapest_c, seen_min_realized) if np.isfinite(seen_min_realized) else running_cheapest_c
                res_unit = max(res_unit, 0.0)
            else:
                res_unit = float(np.min(c_tilde))
            reserve = max(T - 1 - t, 0) * res_unit * (1.0 - float(guard_slack))
            aff_t = (total_budget - cum_cost) - reserve
        else:
            aff_t = np.inf

        arm_cal, elig_cal, fb_cal = _pick_on_state(Q_h[t], c_tilde, c_guard_cal, lam, aff_t)
        if track_action_switches and cal is not None:
            arm_uncal, elig_uncal, fb_uncal = _pick_on_state(Q_h[t], c_hat_row, c_guard_raw, lam, aff_t)
            if arm_cal != arm_uncal:
                total_switches += 1
                if fb_cal or fb_uncal:
                    fb_switches += 1
                elif not np.array_equal(elig_cal, elig_uncal):
                    elig_switches += 1
                else:
                    score_switches += 1

        if fb_cal:
            fallbacks += 1

        # Observe ONLY selected arm's realized cost (and offline evaluation quality)
        cost_t = float(C_t[t, arm_cal])
        qual_t = float(Q_t[t, arm_cal])
        q_real[t] = qual_t
        c_real[t] = cost_t
        lams[t] = lam
        cum_cost += cost_t

        if cost_t < seen_min_realized:
            seen_min_realized = cost_t
        running_cheapest_c = min(running_cheapest_c, float(np.min(c_tilde)))

        lam = float(np.clip(lam + (float(eta) / max(b, 1e-6) ** 2) * (cost_t - b), 0.0, lam_max))
        if cal is not None:
            cal.update(arm_cal, float(c_hat_row[arm_cal]), cost_t)

    mean_cost = float(np.mean(c_real))
    br = float(cum_cost / max(total_budget, 1e-15))
    return {
        "mean_quality": float(np.mean(q_real)),
        "mean_cost": mean_cost,
        "total_cost": float(cum_cost),
        "target_total_budget": float(total_budget),
        "budget_ratio": br,
        "overrun_gt_100": bool(br > 1.0 + 1e-9),
        "overrun_gt_105": bool(br > 1.05),
        "underutil_lt_90": bool(br < 0.90),
        "budget_feasible": budget_feasible,
        "min_possible_mean_cost": float(min_possible_total / T),
        "fallback_rate": float(fallbacks / T),
        "std_lambda": float(np.std(lams)),
        "total_switch_rate": float(total_switches / T),
        "score_switch_rate": float(score_switches / T),
        "elig_switch_rate": float(elig_switches / T),
        "fb_switch_rate": float(fb_switches / T),
    }
