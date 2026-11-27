"""Budget-paired cached replay components for a future audited confirmation panel.

Callers freeze data IDs, validation choices, order seeds, and shift timing
before exposing test outcomes to this module. No model API calls are made.
"""

from dataclasses import dataclass

import numpy as np

from omega_inf_v4.src.controllers.horizon_pacing import run_horizon_policy
from src.routing.policies import StreamBatch
from src.routing.validated_budget import select_validation_lambda


@dataclass(frozen=True)
class FrozenPriceShift:
    model_index: int
    step: int
    multiplier: float


def choose_training_hike(q_train, c_train, *, step, multiplier):
    """Use the project's shock-arm rule on source training rows only."""
    q_mean = np.asarray(q_train, dtype=float).mean(axis=0)
    c_mean = np.asarray(c_train, dtype=float).mean(axis=0)
    best = int(np.argmax(q_mean))
    model = best if c_mean[best] >= np.median(c_mean) else int(np.argmax(c_mean))
    return FrozenPriceShift(model, step, multiplier)


def audit_exposure(cohorts, historical_roles):
    """Screen canonical prompt keys against prior row roles and across test panels.

    Callers supply keys from the same canonicalization and independently verify
    the coverage of historical_roles. Empty or incomplete archives cannot prove
    freshness; this helper only detects overlap on the records it is given.
    """
    prior = set(historical_roles)
    if not prior:
        raise ValueError("provide a verified prior fit/tune/evaluation index")
    seen = set()
    findings = {}
    for family, keys in cohorts.items():
        unique = set(keys)
        if not unique or "" in unique:
            raise ValueError(f"missing canonical keys for {family}")
        findings[family] = {
            "unique_keys": len(unique),
            "prior_role_overlap": len(unique & prior),
            "earlier_candidate_overlap": len(unique & seen),
        }
        seen.update(unique)
    return findings


def evaluate_cached_pair(
    *, q_val, cost_val_estimate, cost_val_real, q_eval_estimate,
    cost_eval_estimate, q_eval_real, cost_eval_real, context, prior_cost,
    target_budgets, order, eta, shift=None, public_tariff_multiplier=None,
):
    """Run identity/EWMA on the exact same cached prompts and spend targets.

    `order` is fixed before outcome inspection and reused across all comparisons.
    Costs in `shift` alter logged outcomes as a counterfactual. Only pass an
    ex-ante public price multiplier to the separately labelled known-rate track.
    """
    order = np.asarray(order)
    if order.ndim != 1 or not np.issubdtype(order.dtype, np.integer) or not len(order):
        raise ValueError("order must be nonempty integer evaluation row indices")
    if order.min() < 0 or order.max() >= len(q_eval_estimate):
        raise ValueError("order references rows outside the evaluation panel")
    q = np.asarray(q_eval_real, dtype=float)[order]
    cost = np.asarray(cost_eval_real, dtype=float)[order].copy()
    q_hat = np.asarray(q_eval_estimate, dtype=float)[order]
    c_hat = np.asarray(cost_eval_estimate, dtype=float)[order]
    context = np.asarray(context)[order]
    if q.ndim != 2 or any(matrix.shape != q.shape for matrix in (cost, q_hat, c_hat)):
        raise ValueError("the evaluation predictor estimates and logged matrices must align")
    if any(not np.isfinite(value).all() for value in (q, cost, q_hat, c_hat, context)) or (cost <= 0).any() or (c_hat <= 0).any():
        raise ValueError("require finite cached values and positive billing costs")
    prior = np.asarray(prior_cost, dtype=float)
    if prior.shape != (q.shape[1],) or not np.isfinite(prior).all() or (prior <= 0).any():
        raise ValueError("require positive train-only per-model fallback priors")
    cheapest = int(np.argmin(prior))
    if shift is not None:
        if not (0 <= shift.model_index < q.shape[1] and 0 <= shift.step < len(order)
                and np.isfinite(shift.multiplier) and shift.multiplier > 0):
            raise ValueError("invalid frozen tariff shift")
        cost[shift.step:, shift.model_index] *= shift.multiplier
    if public_tariff_multiplier is not None:
        public_tariff_multiplier = np.asarray(public_tariff_multiplier, dtype=float)
        if (public_tariff_multiplier.shape != q.shape
                or not np.isfinite(public_tariff_multiplier).all() or (public_tariff_multiplier <= 0).any()):
            raise ValueError("public tariff schedule must be positive and aligned to replay order")

    stream = StreamBatch(order, np.zeros(len(order), dtype=bool), q, cost, q_hat, c_hat,
                         np.zeros(len(order)), np.zeros_like(q), "paired_cached", 0.0, 0)
    rows = []
    for target in target_budgets:
        choice = select_validation_lambda(q_val, cost_val_estimate, cost_val_real, target)
        methods = [("identity", "PD-Base", None), ("EWMA-PM", "EWMA-PM", None)]
        if public_tariff_multiplier is not None:
            methods.append(("announced_tariff", "PD-Base", public_tariff_multiplier))
        for label, calibrator, tariff in methods:
            record = {"method": label, "target_b": float(target), "validation_feasible": choice.feasible,
                      "lambda_init": choice.lambda_value}
            if choice.feasible:
                replay = run_horizon_policy(
                    stream, context, target, cheapest, prior, choice.lambda_value,
                    cost_calibrator_name=calibrator, controller="pd_fixed_tuned", eta=eta,
                    receipt_reserve=True, tariff_mult_sched=tariff,
                )
                record.update({field: replay[field] for field in (
                    "mean_quality", "mean_cost", "budget_ratio", "budget_exceeded",
                    "budget_exceeded_105", "trace_budget_feasible", "fallback_rate",
                    "empty_affordability_rate", "chosen",
                )})
            rows.append(record)
    return rows
