"""Regression fixtures for the defects confirmed in the Omega audits."""

import unittest

import numpy as np
import pandas as pd
from scipy.optimize import linprog

from omega_inf_v4.experiments.analyze_repaired_evidence import retrospective_tost, shared_spend_contrast
from omega_inf_v4.experiments.validated_replay import audit_exposure, choose_training_hike, evaluate_cached_pair
from omega_inf_v4.src.controllers.horizon_pacing import run_horizon_policy
from src.routing.policies import StreamBatch
from src.routing.validated_budget import fractional_replay_bound, select_validation_lambda


class BudgetTests(unittest.TestCase):
    def test_slack_lp_breaks_quality_tie_by_cost(self):
        result = fractional_replay_bound([[1, 1, 0]], [[10, 1, 0]], 2)
        self.assertTrue(result.feasible)
        self.assertEqual((result.mean_cost, result.selected_quality), (1, 1))
        np.testing.assert_array_equal(result.allocation, [[0, 1, 0]])

    def test_lp_minimum_cost_tie_and_infeasibility(self):
        result = fractional_replay_bound([[0, 1]], [[1, 1]], 1, q_evaluate=[[1, 0]])
        self.assertEqual((result.mean_cost, result.selected_quality, result.evaluation_quality), (1, 1, 0))
        failure = fractional_replay_bound([[0, 1]], [[1, 1]], 0.5)
        self.assertFalse(failure.feasible)
        self.assertIsNone(failure.mean_cost)
        self.assertEqual(failure.minimum_cost, 1)

    def test_binding_lp_matches_independent_formulation(self):
        rng = np.random.default_rng(42)
        q = rng.uniform(0, 1, size=(8, 4))
        c = rng.uniform(0.001, 0.01, size=q.shape)
        target = (c.min(axis=1).mean() + c.max(axis=1).mean()) / 2
        result = fractional_replay_bound(q, c, target)
        reference = linprog(-q.ravel(), A_ub=[c.ravel()], b_ub=[8 * target],
                            A_eq=np.kron(np.eye(8), np.ones((1, 4))),
                            b_eq=np.ones(8), bounds=(0, 1), method="highs-ipm")
        self.assertTrue(reference.success)
        self.assertLessEqual(result.mean_cost, target + 1e-12)
        self.assertAlmostEqual(result.selected_quality, -reference.fun / 8, places=11)

    def test_fractional_cost_and_objective(self):
        result = fractional_replay_bound([[0, 1]], [[0.001, 0.005]], 0.003)
        self.assertAlmostEqual(result.mean_cost, 0.003)
        self.assertAlmostEqual(result.selected_quality, 0.5)

    def test_nonmonotone_validation_spend(self):
        q, c_hat, c = [[1, .6, 0]], [[3, 2, 1]], [[10, 1, 9]]
        result = select_validation_lambda(q, c_hat, c, 5, [0, .5, 1])
        self.assertEqual((result.lambda_value, result.mean_cost), (.5, 1))
        self.assertTrue(select_validation_lambda(q, c_hat, c, 5).feasible)
        failure = select_validation_lambda(q, c_hat, c, 5, [0, 1])
        self.assertFalse(failure.feasible)
        self.assertIsNone(failure.lambda_value)


class ReplayTests(unittest.TestCase):
    @staticmethod
    def run_policy(q_true, c_true, receipt_reserve):
        q_hat = np.array([[0., 1.], [0., 1.]])
        c_hat = np.array([[0.4, 0.5], [0.4, 0.5]])
        stream = StreamBatch(np.arange(2), np.zeros(2, dtype=bool), np.asarray(q_true), np.asarray(c_true),
                             q_hat, c_hat, np.zeros(2), np.zeros_like(q_hat), "fixture", 0., 1)
        return run_horizon_policy(stream, np.zeros((2, 1)), 0.25, 0, 0.2, 0.,
                                  cost_calibrator_name="EWMA-PM", controller="pd_base",
                                  receipt_reserve=receipt_reserve)

    def test_guard_handles_empty_mask_and_remains_soft(self):
        old = self.run_policy([[0., 1.], [0., 1.]], [[0.6, 1.], [0.6, 1.]], False)
        new = self.run_policy([[0., 1.], [0., 1.]], [[0.6, 1.], [0.6, 1.]], True)
        self.assertEqual(old["chosen"][0], 1)
        self.assertEqual(new["chosen"].tolist(), [0, 0])
        self.assertEqual(new["empty_affordability_rate"], .5)
        self.assertTrue(new["budget_exceeded_105"])
        self.assertTrue(new["initial_reserve_feasible"])
        self.assertFalse(new["trace_budget_feasible"])

    def test_router_ignores_logged_quality_and_unselected_bills(self):
        ref = self.run_policy([[0., 1.], [0., 1.]], [[0.6, 1.], [0.6, 1.]], True)
        changed = self.run_policy([[1., 0.], [1., 0.]], [[0.6, 0.001], [0.6, 0.001]], True)
        np.testing.assert_array_equal(ref["chosen"], changed["chosen"])
        np.testing.assert_array_equal(ref["lam_trace"], changed["lam_trace"])
        self.assertNotEqual(ref["mean_quality"], changed["mean_quality"])
        self.assertNotEqual(ref["trace_budget_feasible"], changed["trace_budget_feasible"])

    def test_cached_pair_uses_supplied_order_and_frozen_train_shock(self):
        q = np.tile([.2, .9], (5, 1))
        c = np.tile([.01, .02], (5, 1))
        shock = choose_training_hike(q, c, step=2, multiplier=2)
        self.assertEqual(shock.model_index, 1)
        rows = evaluate_cached_pair(q_val=q, cost_val_estimate=c, cost_val_real=c,
                                    q_eval_estimate=q, cost_eval_estimate=c, q_eval_real=q,
                                    cost_eval_real=c, context=np.zeros((5, 1)), prior_cost=c[0],
                                    target_budgets=[.005, .01, .02, .04], order=[3, 0, 2, 1],
                                    eta=.002, shift=shock)
        self.assertEqual(len(rows), 8)
        self.assertFalse(rows[0]["validation_feasible"])
        self.assertNotIn("mean_quality", rows[0])
        self.assertTrue(all(len(r["chosen"]) == 4 for r in rows[2:]))
        np.testing.assert_array_equal(c, np.tile([.01, .02], (5, 1)))

    def test_exposure_gate_requires_prior_index_and_detects_overlap(self):
        cohorts = {"a": ["x", "z"], "b": ["z", "q"]}
        with self.assertRaises(ValueError):
            audit_exposure(cohorts, {})
        result = audit_exposure(cohorts, {"x": ["fit"]})
        self.assertEqual(result["a"]["prior_role_overlap"], 1)
        self.assertEqual(result["b"]["earlier_candidate_overlap"], 1)


class EvidenceTests(unittest.TestCase):
    def test_interaction_on_common_support(self):
        frame = pd.DataFrame([("a", 1, .3), ("a", 5, .7), ("b", 2, .2), ("b", 4, .2),
                              ("c", 2.5, .4), ("c", 5, .4), ("d", 1, .3), ("d", 3.5, .3)],
                             columns=["method", "mean_cost", "mean_quality"])
        result = shared_spend_contrast(frame, {"a": 1, "b": -1, "c": -1, "d": 1})
        self.assertEqual((result["spend_low"], result["spend_high"]), (2.5, 3.5))
        self.assertAlmostEqual(result["effect_pp"], 20.)

    def test_no_common_support_is_missing(self):
        frame = pd.DataFrame([("a", 1, .3), ("a", 2, .4), ("b", 2, .2), ("b", 3, .2)],
                             columns=["method", "mean_cost", "mean_quality"])
        self.assertIsNone(shared_spend_contrast(frame, {"a": 1, "b": -1}))

    def test_tost_requires_precision_and_keeps_nonsignificant_distinct(self):
        self.assertTrue(retrospective_tost([.02, -.02, 0., -.03, .03])["within_margin_under_model"])
        self.assertFalse(retrospective_tost([-.8, .8, -.4, .4])["within_margin_under_model"])
        self.assertEqual(retrospective_tost([0., np.nan])["n"], 1)


if __name__ == "__main__":
    unittest.main()
