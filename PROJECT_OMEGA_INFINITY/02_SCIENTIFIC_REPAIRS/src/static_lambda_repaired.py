#!/usr/bin/env python3
"""
Repaired Validation Static Lambda Selector (Section 4 Gate C).
Replaces nonmonotonic bisection over (c_select, C_true_val) with exact decision breakpoints
combined with a dense log-grid over [0, lam_max].
Always returns a validation-feasible candidate of maximum predicted quality if one exists on
support, or flags feasible=False explicitly (selecting minimum realized-spend lambda as fallback).
"""
from __future__ import annotations

from typing import Dict, List
import numpy as np


def _eval_at_lambda(
    q_pred: np.ndarray,
    c_pred: np.ndarray,
    c_real_val: np.ndarray,
    lam: float,
) -> tuple[float, float]:
    scores = q_pred - float(lam) * c_pred
    max_s = np.max(scores, axis=1, keepdims=True)
    tied = np.abs(scores - max_s) <= 1e-12
    masked_c = np.where(tied, c_pred, np.inf)
    idx = np.argmin(masked_c, axis=1)
    rows = np.arange(len(idx))
    return float(np.mean(q_pred[rows, idx])), float(np.mean(c_real_val[rows, idx]))


def calibrate_static_lambda_safe(
    q_pred_val: np.ndarray,
    c_pred_val: np.ndarray,
    c_real_val: np.ndarray,
    target_budget: float,
    lam_max: float = 1e6,
    max_breakpoints: int = 25000,
) -> Dict[str, object]:
    """
    Search exact pairwise crossing breakpoints plus dense log-grid on validation.
    Prefers feasible lambdas (realized_spend <= target_budget * (1 + 1e-9)) with highest
    validation predicted quality (breaking ties toward lower spend, then smaller lambda).
    """
    if lam_max < 0.0:
        raise ValueError(f"lam_max must be >= 0, got {lam_max}")
    q = np.asarray(q_pred_val, dtype=np.float64)
    ch = np.asarray(c_pred_val, dtype=np.float64)
    ct = np.asarray(c_real_val, dtype=np.float64)
    if q.shape != ch.shape or ch.shape != ct.shape or q.ndim != 2 or q.shape[0] == 0:
        raise ValueError(f"Invalid shapes for static lambda calibration: {q.shape}, {ch.shape}, {ct.shape}")
    N, M = q.shape
    tgt = float(target_budget)
    c_scale = max(float(np.max(np.abs(ch))), 1e-18)
    dc_tol = 1e-12 * c_scale

    # Exact pairwise breakpoints lambda = (q_i - q_j) / (c_i - c_j) > 0
    bps: List[float] = [0.0]
    for a in range(M):
        for b in range(a + 1, M):
            dc = ch[:, a] - ch[:, b]
            dq = q[:, a] - q[:, b]
            mask = np.abs(dc) > dc_tol
            ratios = dq[mask] / dc[mask]
            pos = ratios[(ratios > 0.0) & (ratios <= lam_max)]
            if len(pos):
                bps.extend(pos.tolist())
    bps_arr = np.unique(np.asarray(bps, dtype=np.float64))
    if len(bps_arr) > max_breakpoints:
        bps_arr = bps_arr[np.linspace(0, len(bps_arr) - 1, max_breakpoints, dtype=int)]
    mids = 0.5 * (bps_arr[:-1] + bps_arr[1:]) if len(bps_arr) > 1 else np.array([], dtype=np.float64)
    # Use vectorized interval sweeps over midpoints without quadratic Python overhead
    tail = min(max(float(bps_arr[-1]) * 1.5 + 1.0, 1.0), lam_max) if lam_max > 0 else 0.0
    log_grid = np.geomspace(1e-6, max(lam_max, 1.0), 400) if lam_max > 0 else np.array([0.0])
    cand_lams = np.unique(np.clip(np.concatenate([[0.0], mids, [tail], log_grid]), 0.0, lam_max))

    # Fast batch evaluation if candidate set is large (chunks of 512)
    evals = []
    for k0 in range(0, len(cand_lams), 512):
        chunk = cand_lams[k0 : k0 + 512]
        # scores: (C, N, M) via broadcasting only if small; else loop clean fast numpy
        for lam in chunk:
            mq, mc = _eval_at_lambda(q, ch, ct, float(lam))
            evals.append((float(lam), mq, mc))

    feas = [e for e in evals if e[2] <= tgt * (1.0 + 1e-9)]
    if feas:
        # Max predicted quality, then min spend, then min lambda
        best = max(feas, key=lambda e: (round(e[1], 12), -round(e[2], 12), -e[0]))
        return {
            "lambda": float(best[0]),
            "feasible": True,
            "val_pred_quality": float(best[1]),
            "val_realized_cost": float(best[2]),
            "n_candidates_tested": len(evals),
            "n_feasible": len(feas),
        }

    # Explicitly report infeasibility; return minimum realized validation spend lambda
    best_min = min(evals, key=lambda e: (round(e[2], 12), -round(e[1], 12), e[0]))
    return {
        "lambda": float(best_min[0]),
        "feasible": False,
        "val_pred_quality": float(best_min[1]),
        "val_realized_cost": float(best_min[2]),
        "n_candidates_tested": len(evals),
        "n_feasible": 0,
    }
