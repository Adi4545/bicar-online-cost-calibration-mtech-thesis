"""Tests for the deployable ex-ante cap (review fix 2026-12-09, issue #5)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.routing.ex_ante_cap import (  # noqa: E402
    run_ex_ante_cap_router,
    run_hindsight_admission_router,
    upper_bound_multipliers,
)


def _two_streams_same_precall_info():
    """Two streams identical in everything the router can see before the call; only the hidden
    realised bill of the last request differs (0.60 vs 1.20) - the examiner's witness."""
    T = 3
    q_hat = np.array([[0.0, 1.0]] * T)
    c_hat = np.array([[0.01, 0.60]] * T)
    q_true = np.array([[0.0, 1.0]] * T)
    c_lo = np.array([[0.01, 0.20], [0.01, 0.20], [0.01, 0.60]])
    c_hi = np.array([[0.01, 0.20], [0.01, 0.20], [0.01, 1.20]])
    return q_hat, c_hat, q_true, c_lo, c_hi


def test_hindsight_admission_decision_depends_on_hidden_bill():
    q_hat, c_hat, q_true, c_lo, c_hi = _two_streams_same_precall_info()
    b = 1.0 / 3.0  # B_total = 1.0
    lo = run_hindsight_admission_router(q_hat, c_hat, c_lo, q_true, b, eta=0.0)
    hi = run_hindsight_admission_router(q_hat, c_hat, c_hi, q_true, b, eta=0.0)
    # identical pre-call information, different decision -> the legacy rule peeks at the bill
    assert lo["completion_rate"] == 1.0
    assert hi["completion_rate"] < 1.0


def test_ex_ante_decision_is_independent_of_hidden_bill():
    q_hat, c_hat, q_true, c_lo, c_hi = _two_streams_same_precall_info()
    b = 1.0 / 3.0
    ub = np.array([1.0, 1.0])
    lo = run_ex_ante_cap_router(q_hat, c_hat, c_lo, q_true, b, eta=0.0, ub_mult=ub)
    hi = run_ex_ante_cap_router(q_hat, c_hat, c_hi, q_true, b, eta=0.0, ub_mult=ub)
    # same admissions / abstentions on both streams (decisions use only pre-call information)
    assert lo["completion_rate"] == hi["completion_rate"]
    assert lo["abstain_rate"] == hi["abstain_rate"]
    # ... and the overrun caused by a bill above its bound is reported, not hidden
    assert hi["overrun"] == 1 and hi["bound_violation_rate"] > 0
    assert lo["overrun"] == 0


def test_ex_ante_cap_never_overruns_when_bounds_hold():
    rng = np.random.default_rng(0)
    T, M = 400, 4
    c_hat = rng.uniform(0.1, 1.0, size=(T, M))
    c_true = c_hat * rng.uniform(0.5, 2.0, size=(T, M))  # true/predicted ratio <= 2
    q = rng.uniform(size=(T, M))
    for b in [0.15, 0.3, 0.6]:
        r = run_ex_ante_cap_router(q, c_hat, c_true, q, b, eta=0.01, ub_mult=np.full(M, 2.0))
        assert r["overrun"] == 0 and r["budget_ratio"] <= 1.0 + 1e-12
        assert r["bound_violation_rate"] == 0.0
        assert abs(r["completion_rate"] + r["abstain_rate"] - 1.0) < 1e-12


def test_upper_bound_multipliers_quantile_and_floor():
    c_hat = np.ones((100, 2))
    c_true = np.column_stack([np.linspace(0.1, 0.5, 100), np.linspace(1.0, 3.0, 100)])
    u_max = upper_bound_multipliers(c_true, c_hat, 1.0)
    u_95 = upper_bound_multipliers(c_true, c_hat, 0.95)
    assert np.allclose(u_max, [1.0, 3.0])  # first arm floored at 1.0
    assert u_95[1] < u_max[1] and u_95[0] == 1.0


def test_abstain_when_no_arm_fits():
    q = np.array([[1.0, 2.0]] * 5)
    c = np.array([[10.0, 20.0]] * 5)
    r = run_ex_ante_cap_router(q, c, c, q, target_avg_budget=1.0, eta=0.0, ub_mult=np.ones(2))
    assert r["abstain_rate"] == 1.0 and r["budget_ratio"] == 0.0 and r["quality"] == 0.0
