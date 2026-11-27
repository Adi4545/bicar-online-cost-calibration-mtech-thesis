#!/usr/bin/env python3
"""
Repaired Offline Fractional LP Oracle (P0 Issue U13 / Section 4 Gate B).
Fixes:
1. Explicit feasibility checking when sum_t min_m c_{t,m} > B_total (no silent infeasible allocation).
2. Cost-aware primal tie-breaking when lambda_star == 0 (or any equal-score cost tie) via 2-stage
   exact lexicographic LP:
     Stage 1: Maximize sum_t sum_m q_{t,m} x_{t,m} s.t. sum_t sum_m c_{t,m} x_{t,m} <= B_total, sum_m x_{t,m} = 1, x >= 0
     Stage 2: Minimize sum_t sum_m c_{t,m} x_{t,m} s.t. sum_t sum_m q_{t,m} x_{t,m} >= Q_opt - tol, sum_m x_{t,m} = 1, x >= 0
3. Equal-cost maximum-quality tie-breaking at minimum feasible budget and all interior kinks.
"""
from __future__ import annotations

from typing import Dict, Tuple
import numpy as np
from scipy.optimize import linprog


def solve_fractional_lp_exact(
    qualities: np.ndarray,
    costs: np.ndarray,
    target_avg_budget: float,
    tol: float = 0.0,
) -> Dict[str, object]:
    """Solve exact fractional LP with cost-aware tie-breaking via SciPy HiGHS."""
    q = np.asarray(qualities, dtype=np.float64)
    c = np.asarray(costs, dtype=np.float64)
    if q.shape != c.shape or q.ndim != 2 or q.shape[0] == 0:
        raise ValueError(f"Invalid shape: qualities={q.shape}, costs={c.shape}")
    if not (np.all(np.isfinite(q)) and np.all(np.isfinite(c))):
        raise ValueError("Non-finite entries in qualities or costs.")
    T, M = q.shape
    B_total = float(target_avg_budget) * T

    min_per_row = np.min(c, axis=1)
    min_total_cost = float(np.sum(min_per_row))
    if min_total_cost > B_total + 1e-12:
        # Infeasible nominal budget: return explicit feasible=False plus min-cost highest-Q diagnostic
        best_rows = np.zeros((T, M), dtype=np.float64)
        for t in range(T):
            min_c = min_per_row[t]
            tied = np.where(np.isclose(c[t], min_c, rtol=0.0, atol=1e-12))[0]
            best_m = tied[int(np.argmax(q[t, tied]))]
            best_rows[t, best_m] = 1.0
        return {
            "feasible": False,
            "status": "infeasible_below_min_cost",
            "mean_quality": float("nan"),
            "mean_cost": float("nan"),
            "min_feasible_mean_cost": float(min_total_cost / T),
            "min_cost_max_q": float(np.mean(np.sum(best_rows * q, axis=1))),
            "budget_ratio": float("nan"),
            "weights": None,
        }

    n_vars = T * M
    # Equality constraints: sum_m x_{t,m} = 1 for each t in 0..T-1
    rows_idx = np.repeat(np.arange(T), M)
    cols_idx = np.arange(n_vars)
    from scipy.sparse import csr_matrix
    A_eq = csr_matrix((np.ones(n_vars, dtype=np.float64), (rows_idx, cols_idx)), shape=(T, n_vars))
    b_eq = np.ones(T, dtype=np.float64)
    A_ub = csr_matrix((c.reshape(-1), (np.zeros(n_vars, dtype=int), cols_idx)), shape=(1, n_vars))
    b_ub = np.array([B_total], dtype=np.float64)

    res1 = linprog(
        c=-q.reshape(-1),
        A_ub=A_ub,
        b_ub=b_ub,
        A_eq=A_eq,
        b_eq=b_eq,
        bounds=(0.0, 1.0),
        method="highs",
    )
    if not res1.success:
        return {
            "feasible": False,
            "status": f"highs_stage1_failed:{res1.status}",
            "mean_quality": float("nan"),
            "mean_cost": float("nan"),
            "min_feasible_mean_cost": float(min_total_cost / T),
            "min_cost_max_q": float("nan"),
            "budget_ratio": float("nan"),
            "weights": None,
        }

    q_total_opt = float(np.dot(q.reshape(-1), res1.x))
    # Stage 2: minimize total cost subject to achieving optimal quality within tol
    A_ub2 = csr_matrix(
        (
            np.concatenate([c.reshape(-1), -q.reshape(-1)]),
            (
                np.concatenate([np.zeros(n_vars, dtype=int), np.ones(n_vars, dtype=int)]),
                np.concatenate([cols_idx, cols_idx]),
            ),
        ),
        shape=(2, n_vars),
    )
    b_ub2 = np.array([B_total, -(q_total_opt - tol * max(1.0, abs(q_total_opt)))], dtype=np.float64)
    res2 = linprog(
        c=c.reshape(-1),
        A_ub=A_ub2,
        b_ub=b_ub2,
        A_eq=A_eq,
        b_eq=b_eq,
        bounds=(0.0, 1.0),
        method="highs",
    )
    x_opt = (res2.x if res2.success else res1.x).reshape(T, M)
    realized_q = float(np.mean(np.sum(x_opt * q, axis=1)))
    realized_c = float(np.mean(np.sum(x_opt * c, axis=1)))
    br = float(realized_c / max(float(target_avg_budget), 1e-15))
    return {
        "feasible": True,
        "status": "optimal",
        "mean_quality": realized_q,
        "mean_cost": realized_c,
        "min_feasible_mean_cost": float(min_total_cost / T),
        "budget_ratio": br,
        "weights": x_opt,
    }


def eval_threshold_policy_cost_tiebreak(
    q_select: np.ndarray,
    c_select: np.ndarray,
    q_true: np.ndarray,
    c_true: np.ndarray,
    lam: float,
) -> Tuple[float, float, np.ndarray]:
    """Deterministic score policy with min-c_select then min-index tie-breaking."""
    scores = q_select - float(lam) * c_select
    max_s = np.max(scores, axis=1, keepdims=True)
    tied = np.abs(scores - max_s) <= 1e-12
    masked_c = np.where(tied, c_select, np.inf)
    idx = np.argmin(masked_c, axis=1)
    rows = np.arange(len(idx))
    return float(np.mean(q_true[rows, idx])), float(np.mean(c_true[rows, idx])), idx
