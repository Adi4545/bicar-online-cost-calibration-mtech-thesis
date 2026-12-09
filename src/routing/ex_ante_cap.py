"""Deployable ex-ante budget cap (review fix 2026-12-09, issue #5).

The X5v2 "hard stop" (`run_x5_v2_clean.run_hard_stop_router`) reads the realised bill
`c_true[t, arm]` of the proposed call and refuses the call *before charging it* if it would
exceed the budget.  A live system only learns that bill after paying, so that simulator is a
**hindsight-admission diagnostic**, not a deployable cap.

`run_ex_ante_cap_router` below decides admission using only information available before the
call:

* a calibrated point forecast ``c_eff`` (identity or receipt-only per-model EWMA), and
* a per-model multiplicative upper-bound factor ``ub_mult`` estimated on a *validation* split
  (e.g. the 95th/99th percentile, or the maximum, of realised/predicted cost ratios).

An arm is admissible at step t iff ``c_eff[m] * ub_mult[m] <= remaining budget``.  Among
admissible arms the usual primal-dual score ``q_hat - lambda * c_eff`` is maximised (ties go to
the cheaper arm).  If no arm is admissible the request is **abstained** (quality 0, no charge)
and routing continues with the next request (no global halt).  The realised bill is observed
only *after* the admitted call has been charged, exactly as in deployment.  Consequently the
budget can still be exceeded whenever a realised bill exceeds its pre-call upper bound; this
module reports that honestly (``overrun`` / ``max budget ratio``) instead of hiding it.
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np


class _PerModelEWMA:
    """Receipt-only multiplicative log-residual EWMA (same update rule as router_repaired.PerModelEWMA)."""

    def __init__(self, n_models: int, gamma: float = 0.95, reg: float = 2.0, log_clip: float = 3.0) -> None:
        self.gamma, self.reg, self.log_clip = float(gamma), float(reg), float(log_clip)
        self.S = np.zeros(int(n_models))
        self.N = np.zeros(int(n_models))

    def predict(self, c_hat_row: np.ndarray) -> np.ndarray:
        denom = np.where(self.N > 0.0, np.maximum(self.N + self.reg, 1e-12), 1.0)
        adj = np.clip(np.where(self.N > 0.0, self.S / denom, 0.0), -self.log_clip, self.log_clip)
        return np.asarray(c_hat_row, dtype=np.float64) * np.exp(adj)

    def update(self, arm: int, c_hat_m: float, c_true_m: float) -> None:
        r = float(np.clip(np.log(max(c_true_m, 1e-12) / max(c_hat_m, 1e-12)), -self.log_clip, self.log_clip))
        self.S[arm] = self.gamma * self.S[arm] + r
        self.N[arm] = self.gamma * self.N[arm] + 1.0


def upper_bound_multipliers(c_true_val: np.ndarray, c_hat_val: np.ndarray, quantile: float) -> np.ndarray:
    """Per-model factor u_m such that P_val(c_true/c_hat <= u_m) = quantile (quantile=1.0 -> max).

    Estimated only on a validation split, never on the test stream.  Floored at 1.0 so the
    bound is never below the point forecast."""
    ratio = np.asarray(c_true_val, dtype=np.float64) / np.maximum(np.asarray(c_hat_val, dtype=np.float64), 1e-12)
    u = np.max(ratio, axis=0) if quantile >= 1.0 else np.quantile(ratio, quantile, axis=0)
    return np.maximum(u, 1.0)


def run_ex_ante_cap_router(
    q_hat: np.ndarray,
    c_hat: np.ndarray,
    c_true: np.ndarray,
    q_true: np.ndarray,
    target_avg_budget: float,
    eta: float,
    ub_mult: np.ndarray,
    calibrator_mode: str = "identity",
    gamma_pm: float = 0.95,
    reg_pm: float = 2.0,
) -> Dict[str, float]:
    """Route a stream under a deployable pre-call cap. See module docstring."""
    q_hat = np.asarray(q_hat, dtype=np.float64)
    c_hat = np.asarray(c_hat, dtype=np.float64)
    T, M = q_hat.shape
    b = float(target_avg_budget)
    B_total = b * T
    lam_max = 100.0 / max(b, 1e-6)
    ub_mult = np.asarray(ub_mult, dtype=np.float64).reshape(M)
    cal: Optional[_PerModelEWMA] = _PerModelEWMA(M, gamma_pm, reg_pm) if calibrator_mode == "ewma_pm" else None

    lam = 0.0
    spent = 0.0
    q_sum = 0.0
    n_served = 0
    n_abstain = 0
    n_bound_violations = 0  # realised bill > pre-call upper bound of the admitted arm
    first_overrun_t = -1
    for t in range(T):
        c_eff = cal.predict(c_hat[t]) if cal is not None else c_hat[t]
        ub = c_eff * ub_mult
        rem = B_total - spent
        eligible = ub <= rem + 1e-15
        if not np.any(eligible):
            n_abstain += 1
            # no call, no charge; pacing still sees a zero-spend step
            lam = float(np.clip(lam + (eta / (max(b, 1e-6) ** 2)) * (0.0 - b), 0.0, lam_max))
            continue
        scores = np.where(eligible, q_hat[t] - lam * c_eff, -np.inf)
        smax = np.max(scores)
        tied = eligible & (np.abs(scores - smax) <= 1e-12)
        arm = int(np.argmin(np.where(tied, c_eff, np.inf)))
        # --- decision is final here; only now is the realised bill revealed and charged ---
        c_t = float(c_true[t, arm])
        if c_t > ub[arm] + 1e-15:
            n_bound_violations += 1
        spent += c_t
        if spent > B_total + 1e-12 and first_overrun_t < 0:
            first_overrun_t = t
        q_sum += float(q_true[t, arm])
        n_served += 1
        lam = float(np.clip(lam + (eta / (max(b, 1e-6) ** 2)) * (c_t - b), 0.0, lam_max))
        if cal is not None:
            cal.update(arm, float(c_hat[t, arm]), c_t)

    return {
        "quality": q_sum / T,
        "completion_rate": n_served / T,
        "abstain_rate": n_abstain / T,
        "budget_ratio": (spent / T) / b,
        "overrun": int(spent > B_total + 1e-12),
        "bound_violation_rate": n_bound_violations / max(n_served, 1),
        "first_overrun_t": first_overrun_t,
    }


def run_hindsight_admission_router(
    q_hat: np.ndarray,
    c_hat: np.ndarray,
    c_true: np.ndarray,
    q_true: np.ndarray,
    target_avg_budget: float,
    eta: float,
    calibrator_mode: str = "identity",
) -> Dict[str, float]:
    """Reference copy of the legacy X5v2 'hard stop' WITHOUT the reserve guard details.

    DIAGNOSTIC ONLY: it inspects c_true[t, arm] before deciding to accept the call, which no
    live system can do.  Kept for tests that demonstrate the leak."""
    T, M = np.asarray(q_hat).shape
    b = float(target_avg_budget)
    B_total = b * T
    lam_max = 100.0 / max(b, 1e-6)
    cal = _PerModelEWMA(M) if calibrator_mode == "ewma_pm" else None
    lam = spent = q_sum = 0.0
    n = 0
    for t in range(T):
        c_eff = cal.predict(c_hat[t]) if cal is not None else np.asarray(c_hat[t], dtype=np.float64)
        arm = int(np.argmax(q_hat[t] - lam * c_eff))
        c_t = float(c_true[t, arm])
        if spent + c_t > B_total + 1e-12:  # <-- reads the realised bill before admitting
            break
        spent += c_t
        q_sum += float(q_true[t, arm])
        n += 1
        lam = float(np.clip(lam + (eta / (max(b, 1e-6) ** 2)) * (c_t - b), 0.0, lam_max))
        if cal is not None:
            cal.update(arm, float(c_hat[t, arm]), c_t)
    return {"quality": q_sum / T, "completion_rate": n / T, "budget_ratio": (spent / T) / b}
