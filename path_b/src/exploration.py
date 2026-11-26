"""Budget-aware stale-model exploration for detecting unobserved price cuts.

Important safety disclaimer:
  Ex-ante exploration checks rely on predicted costs c_eff and remaining budget reserves,
  so this module provides *budget-aware / risk-controlled* exploration — NOT a strict
  almost-sure hard-budget guarantee (which is impossible under heavy-tailed post-call
  billing without provider-side `max_tokens` enforcement).
"""
from __future__ import annotations

from typing import Optional

import numpy as np


class StaleArmExplorer:
    """Tracks arm staleness and selects occasional budget-aware exploratory probes."""

    def __init__(
        self,
        n_models: int,
        explore_mode: str = "none",
        eps: float = 0.02,
        stale_threshold: int = 80,
        min_gap: int = 25,
        probe_period: int = 40,
        warmup_steps: int = 30,
        min_q_upside: float = 0.0,
        max_exp_frac: float = 0.03,
        probe_cost_cap: float = 3.0,
        reserve_margin: float = 2.0,
        pace_slack: float = 5.0,
        priority: str = "stalest",
        seed: int = 42,
    ) -> None:
        assert explore_mode in ("none", "fixed_eps", "periodic_stale", "budget_aware_stale")
        assert priority in ("stalest", "upside_stale")
        self.M = int(n_models)
        self.explore_mode = explore_mode
        self.eps = float(eps)
        self.stale_threshold = int(stale_threshold)
        self.min_gap = int(min_gap)
        self.probe_period = int(probe_period)
        self.warmup_steps = int(warmup_steps)
        self.min_q_upside = float(min_q_upside)
        self.max_exp_frac = float(max_exp_frac)
        self.probe_cost_cap = float(probe_cost_cap)
        self.reserve_margin = float(reserve_margin)
        self.pace_slack = float(pace_slack)
        self.priority = priority
        self.rng = np.random.default_rng(seed)

        self.last_seen = np.full(self.M, -1, dtype=np.int64)
        self.visit_counts = np.zeros(self.M, dtype=np.int64)
        self.last_probe_step = -10_000
        self.n_probes = 0
        self.probe_cost_usd = 0.0
        self.probe_q_delta_sum = 0.0
        self.probe_steps: list[int] = []
        self.probe_arms: list[int] = []

    def maybe_probe(
        self,
        t: int,
        greedy_m: int,
        q_hat_row: np.ndarray,
        c_eff_row: np.ndarray,
        rem_budget: float,
        rem_steps: int,
        cum_cost: float,
        target_b: float,
        total_budget: float,
        c_fallback: float,
        affordable_mask: Optional[np.ndarray] = None,
    ) -> tuple[int, bool]:
        """Decide whether to override greedy_m with an exploratory probe (strictly ex-ante).

        Returns (chosen_m, is_probe).
        """
        if self.explore_mode == "none" or t < self.warmup_steps:
            return greedy_m, False

        # Never probe if remaining budget cannot safely absorb fallback + reserve margin
        min_future_reserve = (rem_steps - 1) * c_fallback + self.reserve_margin * target_b
        if rem_budget <= min_future_reserve:
            return greedy_m, False

        if self.explore_mode == "fixed_eps":
            if self.rng.random() >= self.eps:
                return greedy_m, False
            candidates = [m for m in range(self.M) if m != greedy_m]
            if affordable_mask is not None:
                candidates = [m for m in candidates if affordable_mask[m]]
            if not candidates:
                return greedy_m, False
            m_p = int(self.rng.choice(candidates))
            return m_p, True

        if self.explore_mode == "periodic_stale":
            if (t - self.last_probe_step) < self.probe_period:
                return greedy_m, False
            candidates = []
            for m in range(self.M):
                if m == greedy_m:
                    continue
                if affordable_mask is not None and not affordable_mask[m]:
                    continue
                if (rem_budget - c_eff_row[m]) < (rem_steps - 1) * c_fallback + self.reserve_margin * target_b:
                    continue
                if q_hat_row[m] > q_hat_row[greedy_m] + self.min_q_upside:
                    gap = t - (self.last_seen[m] if self.last_seen[m] >= 0 else -1)
                    candidates.append((gap, m))
            if not candidates:
                return greedy_m, False
            candidates.sort(reverse=True)
            self.last_probe_step = t
            return int(candidates[0][1]), True

        # budget_aware_stale:
        if (t - self.last_probe_step) < self.min_gap:
            return greedy_m, False
        # Do not probe when cumulative spend is already running hot above pace
        if cum_cost > (t + self.pace_slack) * target_b:
            return greedy_m, False
        # Hard cap on cumulative exploratory expenditure as fraction of total budget B
        if self.probe_cost_usd >= self.max_exp_frac * total_budget:
            return greedy_m, False

        best_score = -1.0
        best_arm = -1
        for m in range(self.M):
            if m == greedy_m:
                continue
            if affordable_mask is not None and not affordable_mask[m]:
                continue
            gap = t - self.last_seen[m] if self.last_seen[m] >= 0 else (t + 1)
            if gap < self.stale_threshold:
                continue
            q_upside = float(q_hat_row[m] - q_hat_row[greedy_m])
            if q_upside <= self.min_q_upside:
                continue
            c_est = float(c_eff_row[m])
            if c_est > self.probe_cost_cap * target_b:
                continue
            if (rem_budget - c_est) < (rem_steps - 1) * c_fallback + self.reserve_margin * target_b:
                continue
            if (self.probe_cost_usd + c_est) > self.max_exp_frac * total_budget:
                continue

            if self.priority == "stalest":
                score = float(gap)
            else:
                score = float(gap) * max(q_upside, 1e-4)
            if score > best_score:
                best_score = score
                best_arm = m

        if best_arm >= 0:
            self.last_probe_step = t
            return best_arm, True
        return greedy_m, False

    def record_outcome(self, t: int, m_t: int, is_probe: bool, c_t: float, q_t: float, q_greedy_true: float) -> None:
        self.last_seen[m_t] = t
        self.visit_counts[m_t] += 1
        if is_probe:
            self.n_probes += 1
            self.probe_cost_usd += float(c_t)
            self.probe_q_delta_sum += float(q_t - q_greedy_true)
            self.probe_steps.append(int(t))
            self.probe_arms.append(int(m_t))
