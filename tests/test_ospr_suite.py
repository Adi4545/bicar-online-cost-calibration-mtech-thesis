"""Comprehensive unit and mathematical invariant test suite for BiCaR & multi-LLM routing."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.loaders import RoutingDataset, make_lodo_splits
from src.evaluation.metrics import auroc_ood, holm_bonferroni, paired_wilcoxon_test
from src.features.featurizer import PromptFeaturizer
from src.models.ood import CosineKNNOOD, LengthOnlyOOD, MahalanobisOOD
from src.models.predictors import ExAnteRoutingPredictors
from src.routing.bicar import extract_fast_prompt_meta, run_bicar_policy
from src.routing.policies import (
    StreamBatch,
    build_stream,
    calibrate_static_lambda,
    run_online_policy,
    solve_offline_lp_oracle,
)
from src.theory.hijacking_theory import verify_bicar_theorems_numerically


def _make_toy_dataset(n: int = 300, m: int = 4, seed: int = 0) -> RoutingDataset:
    rng = np.random.default_rng(seed)
    domains = np.array(["DOM_A"] * (n // 3) + ["DOM_B"] * (n // 3) + ["DOM_OOD"] * (n - 2 * (n // 3)))
    prompts = np.array(
        [
            f"domain {d} question {i} "
            + ("calculate x + y = 5 " if d == "DOM_A" else ("write python def f(x): return x " if d == "DOM_B" else "中文测试 quantum biology theorem "))
            * (1 + i % 3)
            for i, d in enumerate(domains)
        ]
    )
    prompts[1] = prompts[0]
    prompts[2] = prompts[0]
    hashes = np.array([f"h_{hash(p) & 0xffffffff:08x}" for p in prompts])
    base_costs = np.array([0.001, 0.004, 0.012, 0.030])[:m]
    C = base_costs[None, :] * rng.uniform(0.7, 1.3, size=(n, m))
    Q = np.clip(np.linspace(0.45, 0.85, m)[None, :] + rng.normal(0, 0.1, size=(n, m)), 0.0, 1.0)
    return RoutingDataset(
        name="ToyDS",
        prompts=prompts,
        prompt_hashes=hashes,
        domains=domains,
        subdatasets=domains,
        Q=Q,
        C=C,
        model_names=[f"m{j}" for j in range(m)],
        sample_ids=np.arange(n).astype(str),
    )


def test_lodo_zero_prompt_overlap():
    ds = _make_toy_dataset()
    splits = make_lodo_splits(ds, ood_domain="DOM_OOD", seed=123)
    h_sets = [set(ds.prompt_hashes[idx]) for idx in splits.values()]
    for i in range(len(h_sets)):
        for j in range(i + 1, len(h_sets)):
            assert len(h_sets[i] & h_sets[j]) == 0
    assert all(ds.domains[i] == "DOM_OOD" for i in splits["ood_test"])


def test_ex_ante_cost_strict_isolation():
    ds = _make_toy_dataset(n=240, m=4, seed=7)
    splits = make_lodo_splits(ds, ood_domain="DOM_OOD", seed=7)
    feat = PromptFeaturizer(max_features=500, svd_dim=16, random_state=7).fit(ds.prompts[splits["id_train"]])
    f_tr = feat.transform_all(ds.prompts[splits["id_train"]])
    f_te = feat.transform_all(ds.prompts[splits["id_test"]])
    pred = ExAnteRoutingPredictors(backbone="ridge_dense", n_ensemble=3, random_state=7)
    pred.fit(f_tr, ds.Q[splits["id_train"]], ds.C[splits["id_train"]])
    c1 = pred.predict_cost(f_te)
    c2 = pred.predict_cost(f_te)
    assert np.array_equal(c1, c2) and np.all(c1 > 0)


def test_fast_prompt_meta_detects_non_ascii_and_code():
    prompts = np.array(["Hello world?", "def foo(x):\n    return x + 1", "你好世界这是一个测试"])
    F = extract_fast_prompt_meta(prompts)
    assert F.shape == (3, 10)
    assert F[2, 3] > 0.9 and F[0, 3] == 0.0  # non-ASCII ratio
    assert F[1, 6] > F[0, 6]                 # code markers


def test_offline_lp_oracle_matches_scipy_linprog():
    rng = np.random.default_rng(11)
    T, M = 40, 4
    Q = rng.uniform(0.3, 0.95, size=(T, M))
    C = np.array([0.001, 0.005, 0.015, 0.04])[None, :] * rng.uniform(0.8, 1.2, size=(T, M))
    b = 0.010
    dual_res = solve_offline_lp_oracle(Q, C, b)

    c_obj = -(Q.ravel() / T)
    A_eq = np.zeros((T, T * M))
    for t in range(T):
        A_eq[t, t * M : (t + 1) * M] = 1.0
    lp = linprog(c_obj, A_ub=(C.ravel() / T)[None, :], b_ub=np.array([b]), A_eq=A_eq, b_eq=np.ones(T), bounds=(0, 1), method="highs")
    assert lp.success
    assert abs(dual_res["quality"] - (-float(lp.fun))) < 1e-4


def test_bicar_none_mode_bit_identical_to_base_pacers():
    """Verify mode='none' in run_bicar_policy is BIT-IDENTICAL to PD-Base, EMA, and Pathwise."""
    rng = np.random.default_rng(23)
    T, M = 200, 4
    Q_hat = rng.uniform(0.4, 0.9, size=(T, M))
    Q_true = np.clip(Q_hat + rng.normal(0, 0.05, size=(T, M)), 0, 1)
    C_true = np.array([0.001, 0.005, 0.015, 0.04])[None, :] * rng.uniform(0.8, 1.2, size=(T, M))
    C_hat = C_true * rng.uniform(0.9, 1.1, size=(T, M))
    X_ctx = rng.normal(0, 1, size=(T, 10))
    prior_q = np.array([0.45, 0.60, 0.72, 0.80])
    prior_c = np.array([0.001, 0.005, 0.015, 0.04])
    st = StreamBatch(np.arange(T), np.zeros(T, dtype=bool), Q_true, C_true, Q_hat, C_hat, np.zeros(T), np.zeros((T, M)), "id_only", 0.0, 23)
    lam0 = calibrate_static_lambda(Q_hat, C_hat, C_true, 0.008, 0)

    for pacer, eta in [("pd_base", 0.02), ("ema", 0.05), ("pathwise", 0.02)]:
        r_base = run_online_policy(st, 0.008, 0, 3, prior_q, prior_c, lam0, policy_type=pacer, eta=eta)
        r_none = run_bicar_policy(st, X_ctx, 0.008, 0, prior_c, lam0, pacer=pacer, eta=eta, mode="none")
        assert np.array_equal(r_base["chosen"], r_none["chosen"]), f"Mismatch on {pacer}"
        assert abs(r_base["mean_quality"] - r_none["mean_quality"]) == 0.0


def test_bicar_learns_price_shock_and_reduces_cost_mae():
    """Verify BiCaR-Hier learns an unannounced 6x single-model price shock, evades it, & cuts domain shift log-cost MAE."""
    rng = np.random.default_rng(77)
    T, M = 600, 3
    # Model 1 is the sweet spot initially (q=0.80, c=0.002), Model 2 is close (q=0.81, c=0.0035), Model 0 cheap (q=0.50, c=0.0005)
    Q_true = np.tile([0.50, 0.80, 0.81], (T, 1)) + rng.normal(0, 0.02, size=(T, M))
    Q_true = np.clip(Q_true, 0, 1)
    C_hat = np.tile([0.0005, 0.002, 0.0035], (T, 1)) * rng.uniform(0.95, 1.05, size=(T, M))
    C_true = C_hat.copy()
    # At t=100, Model 1 suffers a sudden 6x API price hike (now costs 0.012 > Model 2's 0.0035!)
    C_true[100:, 1] *= 6.0
    is_shock = np.zeros(T, dtype=bool); is_shock[100:] = True
    X_ctx = rng.normal(0, 0.5, size=(T, 8))
    st = StreamBatch(np.arange(T), is_shock, Q_true, C_true, Q_true, C_hat, np.zeros(T), np.zeros((T, M)), "price_shock", 0.83, 77)
    prior_q = np.array([0.50, 0.80, 0.81]); prior_c = np.array([0.0005, 0.002, 0.0035])
    b = 0.0032
    lam0 = calibrate_static_lambda(Q_true[:100], C_hat[:100], C_true[:100], b, 0)

    r_pd = run_online_policy(st, b, 0, 2, prior_q, prior_c, lam0, policy_type="pd_base", eta=0.02)
    r_bc = run_bicar_policy(st, X_ctx, b, 0, prior_c, lam0, pacer="pd_base", eta=0.02, mode="hier")
    # BiCaR learns Model 1's positive price hike, evades Model 1 (<5% vs PD's >20%), and gains >+8% accuracy!
    assert r_bc["mean_quality"] > r_pd["mean_quality"] + 0.08
    assert r_bc["w_m_final"][1, 0] > 0.4
    assert float((r_bc["chosen"][150:] == 1).mean()) < 0.05
    assert r_bc["budget_ratio"] <= 1.05

    # Also test persistent domain-wide 3x shift where every model shifts -> calibrated log-cost MAE collapses >70%
    C_shift = C_hat * 3.0
    st2 = StreamBatch(np.arange(T), np.ones(T, dtype=bool), Q_true, C_shift, Q_true, C_hat, np.zeros(T), np.zeros((T, M)), "shift", 1.0, 77)
    r_bc2 = run_bicar_policy(st2, X_ctx, b * 3.0, 0, prior_c, lam0, pacer="pd_base", eta=0.02, mode="hier")
    assert r_bc2["log_cost_mae_cal_post_warmup"] < r_bc2["log_cost_mae_raw_post_warmup"] * 0.25


def test_bicar_theorems_1_2_3_numerical_verification():
    res = verify_bicar_theorems_numerically(seed=42, n_mc=40000)
    # Theorem 1a: Uniform 3x shift has near-zero KKT gap and lambda scales by ~3x
    assert res["thm1a_uniform_kkt_gap"] < 1e-3
    assert abs(res["thm1a_lambda_scale_ratio"] - 3.0) < 0.05
    # Theorem 1b & 2a: Heterogeneous shift induces positive KKT gap & ID starvation recovered by calibration
    assert res["thm1b_het_kkt_gap"] > 0.015
    assert res["thm2a_lam_het_uncalibrated"] > res["thm2a_lam_idonly"]
    assert res["thm2a_id_recovery_by_calibration"] > 0.015
    # Theorem 3: Bounded-Gram strictly satisfies analytical upper bound while unbounded RLS explodes
    assert res["thm3_bounded_gram_max_norm"] <= res["thm3_theoretical_upper_bound"]
    assert res["thm3_unbounded_rls_max_eig_after_1000"] > 1000.0


def test_stats_helpers():
    adj = holm_bonferroni([0.01, 0.04, 0.03, 0.20])
    assert all(0.0 <= p <= 1.0 for p in adj) and adj[0] == 0.04
    res = paired_wilcoxon_test(np.array([1.0, 2.0, 3.0, 4.0, 5.0]), np.array([0.5, 1.5, 2.5, 3.5, 4.5]))
    assert res["mean_diff"] == 0.5 and res["win_rate"] == 1.0
    assert auroc_ood(np.array([0.1, 0.2, 0.3]), np.array([0.8, 0.9, 1.0])) == 1.0
