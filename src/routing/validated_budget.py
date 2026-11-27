"""Validation and replay helpers that leave historical experiment results intact."""

from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix


@dataclass(frozen=True)
class StaticValidationChoice:
    lambda_value: Optional[float]
    mean_cost: Optional[float]
    mean_quality: Optional[float]

    @property
    def feasible(self) -> bool:
        return self.lambda_value is not None


def select_validation_lambda(q_hat, c_hat, c_real, target, candidates=None):
    """Select the smallest feasible score penalty on a fixed validation grid.

    Realized validation spend need not be monotone in the score penalty.
    Infeasibility refers to this grid, not to every possible routing policy.
    """
    q_hat, c_hat, c_real = _matrices(q_hat, c_hat, c_real)
    _check_budget(target)
    if np.any(c_hat < 0) or np.any(c_real < 0):
        raise ValueError("costs must be nonnegative")
    if candidates is None:
        scale = float(np.max(c_hat))
        candidates = np.r_[0.0, np.geomspace(1e-5, 100.0, 101) / (scale or 1.0)]
    candidates = np.asarray(candidates, dtype=float)
    if candidates.ndim != 1 or candidates.size == 0 or not np.isfinite(candidates).all() or (candidates < 0).any():
        raise ValueError("provide a finite, nonnegative one-dimensional penalty grid")
    rows = np.arange(len(q_hat))
    for penalty in np.unique(candidates):
        chosen = np.argmax(q_hat - penalty * c_hat, axis=1)
        cost = float(c_real[rows, chosen].mean())
        if cost <= target:
            return StaticValidationChoice(float(penalty), cost, float(q_hat[rows, chosen].mean()))
    return StaticValidationChoice(None, None, None)


@dataclass(frozen=True)
class FractionalReplayBound:
    allocation: Optional[np.ndarray]
    selected_quality: Optional[float]
    evaluation_quality: Optional[float]
    mean_cost: Optional[float]
    minimum_cost: float

    @property
    def feasible(self) -> bool:
        return self.allocation is not None


def fractional_replay_bound(q_select, costs, target, *, q_evaluate=None):
    """Recover a feasible allocation for the hindsight fractional optimization.

    The selected objective is an upper bound only on the matching logged
    objective and constraint set. Scoring another outcome matrix on this
    allocation is a privileged information diagnostic.
    """
    q_select, costs, q_eval = _matrices(q_select, costs, q_select if q_evaluate is None else q_evaluate)
    _check_budget(target)
    if (costs < 0).any():
        raise ValueError("costs must be nonnegative")
    rows, models = q_select.shape
    ids = np.arange(rows)
    min_cost = costs.min(axis=1)
    min_mean = float(min_cost.mean())
    if target < min_mean:
        return FractionalReplayBound(None, None, None, None, min_mean)

    cheap_best = np.argmax(np.where(costs == min_cost[:, None], q_select, -np.inf), axis=1)
    quality_best = q_select == q_select.max(axis=1, keepdims=True)
    best_cheap = np.argmin(np.where(quality_best, costs, np.inf), axis=1)
    chosen = cheap_best if target == min_mean else best_cheap
    if float(costs[ids, chosen].mean()) <= target:
        allocation = np.zeros_like(q_select)
        allocation[ids, chosen] = 1
    else:
        row_constraints = csr_matrix(
            (np.ones(rows * models), (np.repeat(ids, models), np.arange(rows * models))),
            shape=(rows, rows * models),
        )
        # Remove each row's fixed cheapest cost before scaling the budget row.
        increments = costs - min_cost[:, None]
        scale = max(float(increments.max()), target - min_mean)
        outcome = linprog(
            -q_select.ravel(),
            A_ub=csr_matrix((increments / scale).reshape(1, -1)),
            b_ub=[rows * (target - min_mean) / scale],
            A_eq=row_constraints,
            b_eq=np.ones(rows),
            bounds=(0, 1),
            method="highs",
            options={"primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9},
        )
        if not outcome.success:
            raise RuntimeError(f"fractional replay optimization failed: {outcome.message}")
        allocation = outcome.x.reshape(rows, models)
    cost = float(np.sum(allocation * costs, axis=1).mean())
    if not np.allclose(allocation.sum(axis=1), 1.0, atol=1e-9, rtol=0) or cost > target + 1e-9 * max(float(costs.max()), target):
        raise RuntimeError("fractional allocation failed feasibility verification")
    return FractionalReplayBound(
        allocation,
        float(np.sum(allocation * q_select, axis=1).mean()),
        float(np.sum(allocation * q_eval, axis=1).mean()),
        cost,
        min_mean,
    )


def _matrices(*values):
    matrices = tuple(np.asarray(value, dtype=float) for value in values)
    shape = matrices[0].shape
    if len(shape) != 2 or min(shape) == 0 or any(m.shape != shape or not np.isfinite(m).all() for m in matrices):
        raise ValueError("expected aligned, nonempty, finite prompt-by-model matrices")
    return matrices


def _check_budget(target):
    if not np.isfinite(target) or target < 0:
        raise ValueError("budget must be finite and nonnegative")
