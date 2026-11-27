#!/usr/bin/env python3
"""
Minimal 5-Equation Budget-Paced Router (Occam's Razor Final Architecture).
1. Choice (Eq. 1): argmax_{m in E_t} (q_hat_{t,m} - lam_t * c_tilde_{t,m}) with 1e-12 tie-band
   minimizing c_tilde and explicit argmin(c_guard) fallback (never silent index 0).
2. Dual Pacer (Eq. 2): lam_{t+1} = clip(lam_t + (eta / max(b,1e-6)^2) * (c_t - b), 0, 100/max(b,1e-6)).
3. Receipt Calibration (Eq. 3): Causal PerModelEWMA log-cost residual calibrator on selected arm.
4. Reserve Guard (Eq. 4): aff_t = (B_total - cum_cost) - max(T-1-t, 0) * res_unit * (1 - slack).
5. Switch Attribution (Eq. 5): Frozen-state 3-way decomposition (fallback / eligibility / score).
"""
from __future__ import annotations

from typing import Dict, Optional
import numpy as np


class PerModelEWMA:
    """Eq. (3): Receipt-only exponentially weighted multiplicative log-cost calibrator."""

    def __init__(self, n_models: int, gamma: float = 0.95, reg: float = 2.0, log_clip: float = 3.0) -> None:
        self.n_models, self.gamma, self.reg, self.log_clip = int(n_models), float(gamma), float(reg), float(log_clip)
        self.S = np.zeros(self.n_models, dtype=np.float64)
        self.N = np.zeros(self.n_models, dtype=np.float64)

    def factors(self) -> np.ndarray:
        denom = np.where(self.N > 0.0, np.maximum(self.N + self.reg, 1e-12), 1.0)
        adj = np.clip(np.where(self.N > 0.0, self.S / denom, 0.0), -self.log_clip, self.log_clip)
        return np.exp(adj)

    def predict(self, c_hat_row: np.ndarray) -> np.ndarray:
        return np.asarray(c_hat_row, dtype=np.float64) * self.factors()

    def update(self, arm: int, c_hat_m: float, c_true_m: float) -> None:
        r = float(np.clip(np.log(max(float(c_true_m), 1e-12) / max(float(c_hat_m), 1e-12)), -self.log_clip, self.log_clip))
        self.S[arm] = self.gamma * self.S[arm] + r
        self.N[arm] = self.gamma * self.N[arm] + 1.0


def _pick_on_state(
    q_row: np.ndarray, c_eff: np.ndarray, c_guard: np.ndarray, lam: float, aff_t: float
) -> tuple[int, np.ndarray, bool]:
    """Eq. (1): Eligible budget-paced argmax with 1e-12 tie-band and cheapest-guarded fallback."""
    eligible = c_guard <= aff_t + 1e-15
    if np.any(eligible):
        scores = np.where(eligible, q_row - float(lam) * c_eff, -np.inf)
        tied = eligible & (np.abs(scores - np.max(scores)) <= 1e-12)
        return int(np.argmin(np.where(tied, c_eff, np.inf))), eligible, False
    return int(np.argmin(c_guard)), eligible, True


def run_minimal_router(
    q_hat: np.ndarray, c_hat: np.ndarray, c_true: np.ndarray, q_true: np.ndarray,
    target_avg_budget: float, eta: float = 0.002, lambda_init: float = 0.0,
    calibrator_mode: str = "ewma_pm", gamma_pm: float = 0.95, reg_pm: float = 2.0,
    use_reserve_guard: bool = True, guard_mult: Optional[np.ndarray] = None,
    guard_slack: float = 0.0, prior_c_min: Optional[float] = None,
) -> Dict[str, object]:
    """Causal, zero-online-quality-label budget-paced router implementing Eqs. (1)-(5)."""
    Q_h, C_h = np.asarray(q_hat, dtype=np.float64), np.asarray(c_hat, dtype=np.float64)
    C_t, Q_t = np.asarray(c_true, dtype=np.float64), np.asarray(q_true, dtype=np.float64)
    if Q_h.ndim != 2 or Q_h.shape[0] == 0 or not (Q_h.shape == C_h.shape == C_t.shape == Q_t.shape):
        raise ValueError(f"Invalid shapes or empty stream: {Q_h.shape}")
    if not (np.all(np.isfinite(Q_h)) and np.all(np.isfinite(C_h)) and np.all(np.isfinite(C_t))):
        raise ValueError("Non-finite values in q_hat, c_hat, or c_true.")
    if np.any(C_h <= 0.0) or np.any(C_t <= 0.0):
        raise ValueError("All predicted and true costs must be strictly positive.")
    if calibrator_mode not in {"identity", "none", "ewma_pm"}:
        raise ValueError(f"Unsupported calibrator_mode={calibrator_mode!r}.")
    b = float(target_avg_budget)
    if not np.isfinite(b) or b <= 0.0 or b > 1e12:
        raise ValueError(f"Invalid target_avg_budget={target_avg_budget}")

    T, M = Q_h.shape
    total_budget, lam_max = b * T, 100.0 / max(b, 1e-6)
    lam = float(np.clip(lambda_init, 0.0, lam_max))
    cal = PerModelEWMA(M, gamma=gamma_pm, reg=reg_pm) if calibrator_mode == "ewma_pm" else None
    g_mult = np.ones(M, dtype=np.float64) if guard_mult is None else np.asarray(guard_mult, dtype=np.float64)
    running_cheapest_c = float(prior_c_min) if prior_c_min is not None else float(np.min(C_h[0]))
    seen_min_realized, cum_cost = np.inf, 0.0
    q_real, c_real, lams = np.empty(T), np.empty(T), np.empty(T)
    fallbacks = score_switches = elig_switches = fb_switches = total_switches = 0

    for t in range(T):
        c_hat_row = C_h[t]
        c_tilde = cal.predict(c_hat_row) if cal is not None else c_hat_row
        if use_reserve_guard:
            res_u = min(running_cheapest_c, seen_min_realized) if np.isfinite(seen_min_realized) else running_cheapest_c
            aff_t = (total_budget - cum_cost) - max(T - 1 - t, 0) * max(res_u, 0.0) * (1.0 - float(guard_slack))
        else:
            aff_t = np.inf

        arm_cal, elig_cal, fb_cal = _pick_on_state(Q_h[t], c_tilde, c_tilde * g_mult, lam, aff_t)
        if cal is not None:
            arm_raw, elig_raw, fb_raw = _pick_on_state(Q_h[t], c_hat_row, c_hat_row * g_mult, lam, aff_t)
            if arm_cal != arm_raw:
                total_switches += 1
                if fb_cal or fb_raw:
                    fb_switches += 1
                elif not (elig_cal[arm_raw] and elig_raw[arm_cal]):
                    elig_switches += 1
                else:
                    score_switches += 1
        fallbacks += int(fb_cal)

        cost_t = float(C_t[t, arm_cal])
        q_real[t], c_real[t], lams[t] = float(Q_t[t, arm_cal]), cost_t, lam
        cum_cost += cost_t
        seen_min_realized = min(seen_min_realized, cost_t)
        running_cheapest_c = min(running_cheapest_c, float(np.min(c_tilde)))
        lam = float(np.clip(lam + (float(eta) / max(b, 1e-6) ** 2) * (cost_t - b), 0.0, lam_max))
        if cal is not None:
            cal.update(arm_cal, float(c_hat_row[arm_cal]), cost_t)

    br = float(cum_cost / max(total_budget, 1e-15))
    return {
        "mean_quality": float(np.mean(q_real)), "mean_cost": float(np.mean(c_real)),
        "total_cost": float(cum_cost), "target_total_budget": float(total_budget),
        "budget_ratio": br, "overrun_gt_105": bool(br > 1.05), "underutil_lt_90": bool(br < 0.90),
        "fallback_rate": float(fallbacks / T), "final_lambda": float(lam), "std_lambda": float(np.std(lams)),
        "total_switch_rate": float(total_switches / T), "score_switch_rate": float(score_switches / T),
        "elig_switch_rate": float(elig_switches / T), "fb_switch_rate": float(fb_switches / T),
    }


run_repaired_router = run_minimal_router

if __name__ == "__main__":
    # 1. Explicit cheapest-guarded fallback (never silent index 0)
    arm_fb, elig_fb, is_fb = _pick_on_state(
        np.array([0.9, 0.4, 0.7]), np.array([5.0, 2.0, 3.0]), np.array([5.0, 2.0, 3.0]), lam=0.1, aff_t=1.0
    )
    assert is_fb and not np.any(elig_fb) and arm_fb == 1

    # 2. PerModelEWMA causal update & unselected invariance
    ewma = PerModelEWMA(3, gamma=0.95, reg=2.0, log_clip=3.0)
    assert np.allclose(ewma.factors(), 1.0)
    for _ in range(10):
        ewma.update(1, c_hat_m=1.0, c_true_m=4.0)
    f = ewma.factors()
    assert f[1] > 2.5 and f[0] == 1.0 and f[2] == 1.0

    # 3. Budget pacing & uniform-kappa scale invariance (Eqs. 2 & 4)
    T = 400
    Q, C = np.tile([0.55, 0.90], (T, 1)), np.tile([0.20, 1.00], (T, 1))
    r_base = run_minimal_router(Q, C, C, Q, target_avg_budget=0.50, eta=0.02, calibrator_mode="identity")
    r_kap = run_minimal_router(Q, 10.0 * C, 10.0 * C, Q, target_avg_budget=5.00, eta=0.02, calibrator_mode="identity")
    assert 0.95 <= r_base["budget_ratio"] <= 1.02 and r_base["std_lambda"] > 0.0
    assert np.isclose(r_kap["mean_quality"], r_base["mean_quality"])
    assert np.isclose(r_kap["total_cost"], 10.0 * r_base["total_cost"])
    assert np.isclose(r_kap["final_lambda"], r_base["final_lambda"] / 10.0)

    # 4. Zero-switch polytope invariance (Eq. 5 / Obs 2)
    Q_p = np.tile([0.95, 0.50], (100, 1))
    C_hp, C_tp = np.tile([0.40, 0.30], (100, 1)), np.tile([0.48, 0.30], (100, 1))
    r_cal = run_minimal_router(Q_p, C_hp, C_tp, Q_p, target_avg_budget=0.60, eta=0.02, calibrator_mode="ewma_pm")
    r_raw = run_minimal_router(Q_p, C_hp, C_tp, Q_p, target_avg_budget=0.60, eta=0.02, calibrator_mode="identity")
    assert r_cal["total_switch_rate"] == 0.0
    assert r_cal["mean_quality"] == r_raw["mean_quality"] and r_cal["total_cost"] == r_raw["total_cost"]

    # 5. Reserve-guard fallback under tight realized cost shock
    r_shock = run_minimal_router(Q[:20], C[:20], np.tile([0.35, 1.00], (20, 1)), Q[:20], target_avg_budget=0.21, eta=0.02)
    assert r_shock["fallback_rate"] > 0.5 and np.isclose(r_shock["mean_cost"], 0.35), r_shock

    print("minimal_final_router.py self-test PASSED: pacing, EWMA, fallback, scale & zero-switch invariance verified.")
