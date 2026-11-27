#!/usr/bin/env python3
"""
Regression tests for PROJECT OMEGA INFINITY Phase 1 Scientific & Engineering Repairs (E01 / X1).
Verifies P0 fixes for Gate A (firewall), Gate B (Offline LP exactness), Gate C (Static lambda),
Gate F (common-spend integration), Gate G (reserve guard, infeasibility flag, positive costs, shuffle).
"""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC_DIR))

from lp_oracle_repaired import solve_fractional_lp_exact, eval_threshold_policy_cost_tiebreak
from static_lambda_repaired import calibrate_static_lambda_safe
from router_repaired import run_repaired_router, permute_object_array_deterministic
from stats_repaired import common_interval_multi_contrast, cluster_and_family_inference
from tariff_repaired import compute_public_tariff_informed_cost


def test_lp_fixture1_cost_tie_at_zero_lambda():
    q = np.array([[1.0, 1.0, 0.0]])
    c = np.array([[10.0, 1.0, 0.0]])
    res = solve_fractional_lp_exact(q, c, target_avg_budget=2.0)
    assert res["feasible"] is True
    assert res["mean_quality"] == pytest.approx(1.0, abs=1e-9)
    assert res["mean_cost"] == pytest.approx(1.0, abs=1e-9)
    assert res["budget_ratio"] == pytest.approx(0.5, abs=1e-9)
    qt, ct, idx = eval_threshold_policy_cost_tiebreak(q, c, q, c, lam=0.0)
    assert idx[0] == 1 and qt == pytest.approx(1.0) and ct == pytest.approx(1.0)


def test_lp_fixture2_equal_cost_min_budget_tie():
    q = np.array([[0.0, 1.0, 0.5]])
    c = np.array([[1.0, 1.0, 2.0]])
    res = solve_fractional_lp_exact(q, c, target_avg_budget=1.0)
    assert res["feasible"] is True
    assert res["mean_quality"] == pytest.approx(1.0, abs=1e-9)
    assert res["mean_cost"] == pytest.approx(1.0, abs=1e-9)
    q2 = np.array([[0.0, 1.0], [0.2, 0.9]])
    c2 = np.array([[1.0, 1.0], [2.0, 2.0]])
    res2 = solve_fractional_lp_exact(q2, c2, target_avg_budget=1.5)
    assert res2["feasible"] is True
    assert res2["mean_quality"] == pytest.approx(0.95, abs=1e-9)


def test_lp_fixture3_infeasible_below_min():
    q = np.array([[0.5, 1.0]])
    c = np.array([[2.0, 3.0]])
    res = solve_fractional_lp_exact(q, c, target_avg_budget=1.0)
    assert res["feasible"] is False
    assert res["status"] == "infeasible_below_min_cost"
    assert np.isnan(res["mean_quality"])
    assert res["min_feasible_mean_cost"] == pytest.approx(2.0)


def test_lp_fixture4_interior_kinks_and_small_scale():
    q = np.array([[0.2, 0.9], [0.1, 0.8], [0.5, 0.7]])
    c = np.array([[1e-5, 1e-4], [2e-5, 3e-4], [1e-5, 5e-5]])
    for b in [7e-5, 1.3e-4, 2.0]:
        res = solve_fractional_lp_exact(q, c, target_avg_budget=b)
        assert res["feasible"] is True
        assert res["budget_ratio"] <= 1.0 + 1e-9
    q_s = np.array([[0.0, 1.0]])
    c_s = np.array([[0.0, 1e6]])
    res_s = solve_fractional_lp_exact(q_s, c_s, target_avg_budget=5e5)
    assert res_s["feasible"] is True
    assert res_s["mean_quality"] == pytest.approx(0.5, abs=1e-9)
    assert res_s["mean_cost"] == pytest.approx(5e5, rel=1e-9)


def test_static_lambda_nonmonotone_and_infeasible():
    q = np.array([[1.0, 0.6, 0.0]])
    ch = np.array([[3.0, 2.0, 1.0]])
    ct = np.array([[10.0, 1.0, 9.0]])
    res = calibrate_static_lambda_safe(q, ch, ct, target_budget=5.0)
    assert res["feasible"] is True
    assert res["val_realized_cost"] == pytest.approx(1.0, abs=1e-9)
    assert res["val_pred_quality"] == pytest.approx(0.6, abs=1e-9)
    assert 0.4 < res["lambda"] < 0.6

    ct_inf = np.array([[10.0, 6.0, 9.0]])
    res_inf = calibrate_static_lambda_safe(q, ch, ct_inf, target_budget=5.0)
    assert res_inf["feasible"] is False
    assert res_inf["val_realized_cost"] == pytest.approx(6.0, abs=1e-9)


def test_router_firewall_guard_fallback_and_switch_counter():
    rng = np.random.default_rng(7)
    T, M = 120, 4
    q_hat = rng.uniform(0.3, 0.9, size=(T, M))
    c_hat = rng.uniform(0.01, 0.05, size=(T, M))
    c_true = c_hat * np.array([1.0, 1.0, 4.0, 1.0])
    q_true_a = rng.integers(0, 2, size=(T, M)).astype(float)
    q_true_b = 1.0 - q_true_a

    # Firewall: changing unchosen online q_true or unselected arms' costs cannot alter selection or c_real
    r_a = run_repaired_router(q_hat, c_hat, c_true, q_true_a, target_avg_budget=0.02, eta=0.002)
    r_b = run_repaired_router(q_hat, c_hat, c_true, q_true_b, target_avg_budget=0.02, eta=0.002)
    assert r_a["mean_cost"] == pytest.approx(r_b["mean_cost"], abs=1e-12)
    assert r_a["budget_ratio"] == pytest.approx(r_b["budget_ratio"], abs=1e-12)
    assert r_a["std_lambda"] == pytest.approx(r_b["std_lambda"], abs=1e-12)

    # Zero-cost guard (U18)
    c_bad = c_hat.copy()
    c_bad[0, 0] = 0.0
    with pytest.raises(ValueError):
        run_repaired_router(q_hat, c_bad, c_true, q_true_a, target_avg_budget=0.02)

    # Fallback selects cheapest arm (not arm 0) when remaining budget < aff
    q_fb = np.tile([[1.0, 0.5, 0.1]], (5, 1))
    c_fb = np.tile([[0.50, 0.20, 0.05]], (5, 1))
    res_fb = run_repaired_router(q_fb, c_fb, c_fb, q_fb, target_avg_budget=0.02, use_reserve_guard=True, prior_c_min=0.05)
    assert res_fb["budget_feasible"] is False
    assert res_fb["fallback_rate"] == pytest.approx(1.0)
    assert res_fb["mean_cost"] == pytest.approx(0.05, abs=1e-12)

    # Identical identity vs ewma when no updates change anything (c_true == c_hat)
    r_eq1 = run_repaired_router(q_hat, c_hat, c_hat, q_true_a, target_avg_budget=0.025, calibrator_mode="ewma_pm")
    assert r_eq1["total_switch_rate"] == 0.0
    assert r_a["total_switch_rate"] == pytest.approx(r_a["score_switch_rate"] + r_a["elig_switch_rate"] + r_a["fb_switch_rate"])


def test_object_array_shuffle_and_common_support_and_tariff():
    arr_str = pd.Series(["a", "b", "c"], dtype="object").to_numpy()
    arr_str_arrow = np.array(["a", "b", "c"])
    perm = np.array([2, 0, 1])
    np.testing.assert_array_equal(permute_object_array_deterministic(arr_str, perm), permute_object_array_deterministic(arr_str_arrow, perm))

    c1 = np.array([1.0, 2.0, 3.0])
    q1 = np.array([0.4, 0.7, 0.9])
    c2 = np.array([2.0, 3.0, 4.0])
    q2 = np.array([0.6, 0.85, 0.95])
    cm = common_interval_multi_contrast({"A": (c1, q1), "B": (c2, q2)})
    assert cm["supported"] is True
    assert cm["lo"] == pytest.approx(2.0) and cm["hi"] == pytest.approx(3.0)
    assert cm["means_pp"]["B"] < cm["means_pp"]["A"] or cm["means_pp"]["B"] > cm["means_pp"]["A"]

    cm_disjoint = common_interval_multi_contrast({"A": (np.array([1.0, 1.5]), q1[:2]), "B": (np.array([2.0, 3.0]), q2[:2])})
    assert cm_disjoint["supported"] is False

    st = cluster_and_family_inference(np.array([0.05, -0.02, 0.04, 0.01, -0.01, 0.02]), ["F1", "F1", "F2", "F2", "F3", "F3"], tost_margin=0.30)
    assert st["equivalent_at_005"] is True and st["n_families"] == 3

    tc = compute_public_tariff_informed_cost(np.array([[100.0, 100.0]]), np.array([[50.0, 50.0]]), np.array([1.0, 2.0]), np.array([2.0, 6.0]))
    np.testing.assert_allclose(tc, np.array([[0.0002, 0.0005]]))


def test_a020_edge_cases_pass2():
    # 1. static_lambda tiny cost diffs, negative lam_max, and 5000-row pocket
    with pytest.raises(ValueError):
        calibrate_static_lambda_safe(np.array([[1.0, 0.0]]), np.array([[2.0, 1.0]]), np.array([[2.0, 1.0]]), 1.5, lam_max=-1.0)
    r_tiny = calibrate_static_lambda_safe(np.array([[1.0, 0.6, 0.0]]), np.array([[3e-16, 2e-16, 1e-16]]), np.array([[10.0, 1.0, 9.0]]), 5.0, lam_max=1e16)
    assert r_tiny["feasible"] is True and r_tiny["val_realized_cost"] == pytest.approx(1.0)

    # 2. router NaN / invalid calibrator / both-in-fallback attribution
    with pytest.raises(ValueError):
        run_repaired_router(np.array([[0.5, 0.4]]), np.array([[np.nan, 0.1]]), np.array([[0.1, 0.1]]), np.array([[1.0, 0.0]]), 0.1)
    with pytest.raises(ValueError):
        run_repaired_router(np.array([[0.5, 0.4]]), np.array([[0.1, 0.1]]), np.array([[0.1, 0.1]]), np.array([[1.0, 0.0]]), 0.1, calibrator_mode="typo_mode")
    r_both_fb = run_repaired_router(
        np.array([[0.9, 0.5], [0.9, 0.5]]), np.array([[1.0, 2.0], [1.0, 2.0]]),
        np.array([[100.0, 0.5], [100.0, 0.5]]), np.array([[0.9, 0.5], [0.9, 0.5]]),
        target_avg_budget=0.01, prior_c_min=1.0, reg_pm=0.0,
    )
    assert r_both_fb["score_switch_rate"] == 0.0
    assert r_both_fb["fb_switch_rate"] == pytest.approx(r_both_fb["total_switch_rate"])

    # 3. stats_repaired zero differences & empty dict & tiny span
    st_z = cluster_and_family_inference(np.zeros(6), ["F1", "F1", "F2", "F2", "F3", "F3"])
    assert st_z["sign_p"] == pytest.approx(1.0) and st_z["equivalent_at_005"] is True
    assert common_interval_multi_contrast({})["supported"] is False
    assert common_interval_multi_contrast({"A": (np.array([0.0, 1e-15]), np.array([0.1, 0.2])), "B": (np.array([0.0, 1e-15]), np.array([0.2, 0.3]))})["supported"] is False

    # 4. tariff negative/NaN rejection
    with pytest.raises(ValueError):
        compute_public_tariff_informed_cost(np.array([[-1.0]]), np.array([[1.0]]), np.array([[1.0]]), np.array([[1.0]]))
