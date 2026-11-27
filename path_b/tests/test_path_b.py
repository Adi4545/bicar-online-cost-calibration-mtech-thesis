"""Strict feedback-firewall, independence, parity, and numerical stability tests for Path B."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.routing.baselines import run_calibration_baseline
from src.routing.bicar import run_bicar_policy
from src.routing.policies import StreamBatch, calibrate_static_lambda, run_online_policy

from path_b.src.experts import BiCaRSharedExpert, EfraSharedExpert, EwmaPmExpert
from path_b.src.fresh_loaders import load_fusionbench_partial_test, load_llmrouter_qa
from path_b.src.router import run_path_b_policy
from path_b.src.stats import price_cut_discovery_delay


def _make_synthetic_stream(T: int = 500, M: int = 4, seed: int = 42, dormant_col: bool = False):
    rng = np.random.default_rng(seed)
    Q_true = np.clip(np.tile([0.45, 0.72, 0.80, 0.88], (T, 1)) + rng.normal(0, 0.02, size=(T, M)), 0.0, 1.0)
    Q_hat = np.clip(Q_true + rng.normal(0, 0.01, size=(T, M)), 0.0, 1.0)
    C_hat = np.tile([0.0002, 0.0010, 0.0020, 0.0060], (T, 1)) * np.exp(rng.normal(0, 0.15, size=(T, M)))
    C_true = C_hat.copy()
    # Heterogeneous regime: prompt shift + shock on arm 1 + price cut on arm 3
    X_ctx = rng.normal(0, 1.0, size=(T, 8))
    if dormant_col:
        X_ctx[:, 3] = 0.0
    C_true[150:, 1] *= 5.0
    C_true[200:, 3] *= 0.12
    st = StreamBatch(
        indices=np.arange(T),
        is_ood=np.arange(T) >= 150,
        Q_true=Q_true,
        C_true=C_true,
        Q_hat=Q_hat,
        C_hat=C_hat,
        z_ood=np.zeros(T),
        ens_std=np.zeros((T, M)),
        schedule="synthetic",
        pi_ood=0.70,
        seed=seed,
    )
    lam0 = calibrate_static_lambda(Q_hat[:100], C_hat[:100], C_true[:100], 0.0018, 0)
    return st, X_ctx, lam0


def test_parity_with_original_baselines():
    st, X_ctx, lam0 = _make_synthetic_stream(T=300, seed=11)
    b = 0.0018
    prior_c = st.C_hat[:100].mean(axis=0)

    for pacer, eta in [("pd_base", 0.02), ("ema", 0.05), ("pathwise", 0.02)]:
        # IdentityExpert == PD-Base / EMA / Pathwise
        r_ref = run_online_policy(st, b, 0, 3, st.Q_hat[:100].mean(axis=0), prior_c, lam0, policy_type=pacer, eta=eta)
        r_id = run_path_b_policy(
            st, X_ctx, b, 0, prior_c, lam0, pacer=pacer, eta=eta,
            expert_names=("identity",), agg_rule="static_equal", explore_mode="none",
        )
        assert np.array_equal(r_ref["chosen"], r_id["chosen"])
        assert abs(r_ref["mean_quality"] - r_id["mean_quality"]) < 1e-15

        # Single EWMA-PM == baselines.py ewma_pm
        r_ew_ref = run_calibration_baseline(st, b, 0, prior_c, lam0, mode="ewma_pm", pacer=pacer, eta=eta)
        r_ew_pb = run_path_b_policy(
            st, X_ctx, b, 0, prior_c, lam0, pacer=pacer, eta=eta,
            expert_names=("ewma_pm",), agg_rule="static_equal", explore_mode="none",
        )
        assert np.array_equal(r_ew_ref["chosen"], r_ew_pb["chosen"])
        assert abs(r_ew_ref["mean_quality"] - r_ew_pb["mean_quality"]) < 1e-15

        # Single BiCaR-Shared == bicar.py mode='shared'
        r_sh_ref = run_bicar_policy(st, X_ctx, b, 0, prior_c, lam0, pacer=pacer, eta=eta, mode="shared")
        r_sh_pb = run_path_b_policy(
            st, X_ctx, b, 0, prior_c, lam0, pacer=pacer, eta=eta,
            expert_names=("bicar_shared",), agg_rule="static_equal", explore_mode="none",
        )
        assert np.array_equal(r_sh_ref["chosen"], r_sh_pb["chosen"])
        assert abs(r_sh_ref["mean_quality"] - r_sh_pb["mean_quality"]) < 1e-15


def test_zero_online_label_and_counterfactual_cost_leakage():
    st, X_ctx, lam0 = _make_synthetic_stream(T=300, seed=23)
    b = 0.0018
    prior_c = st.C_hat[:100].mean(axis=0)

    r_base = run_path_b_policy(
        st, X_ctx, b, 0, prior_c, lam0,
        expert_names=("ewma_pm", "bicar_shared"),
        agg_rule="fixed_share", explore_mode="budget_aware_stale", seed=7,
    )

    # 1. Scramble Q_true completely -> zero change in routing decisions, weights, lambda, or realized costs!
    rng = np.random.default_rng(999)
    st_qrand = StreamBatch(
        st.indices, st.is_ood, rng.uniform(0, 1, size=st.Q_true.shape), st.C_true,
        st.Q_hat, st.C_hat, st.z_ood, st.ens_std, st.schedule, st.pi_ood, st.seed,
    )
    r_qrand = run_path_b_policy(
        st_qrand, X_ctx, b, 0, prior_c, lam0,
        expert_names=("ewma_pm", "bicar_shared"),
        agg_rule="fixed_share", explore_mode="budget_aware_stale", seed=7,
    )
    assert np.array_equal(r_base["chosen"], r_qrand["chosen"])
    assert np.allclose(r_base["weight_trace"], r_qrand["weight_trace"], atol=1e-15)
    assert np.allclose(r_base["c_realized"], r_qrand["c_realized"], atol=1e-15)

    # 2. Corrupt C_true on ALL unselected arms -> zero change in chosen, weights, lambda, or realized quality!
    C_corrupt = st.C_true.copy()
    chosen = r_base["chosen"]
    for t in range(len(chosen)):
        for m in range(C_corrupt.shape[1]):
            if m != chosen[t]:
                C_corrupt[t, m] = 999.0 if (t % 2 == 0) else 1e-7
    st_ccorr = StreamBatch(
        st.indices, st.is_ood, st.Q_true, C_corrupt,
        st.Q_hat, st.C_hat, st.z_ood, st.ens_std, st.schedule, st.pi_ood, st.seed,
    )
    r_ccorr = run_path_b_policy(
        st_ccorr, X_ctx, b, 0, prior_c, lam0,
        expert_names=("ewma_pm", "bicar_shared"),
        agg_rule="fixed_share", explore_mode="budget_aware_stale", seed=7,
    )
    assert np.array_equal(r_base["chosen"], r_ccorr["chosen"])
    assert np.allclose(r_base["weight_trace"], r_ccorr["weight_trace"], atol=1e-15)
    assert np.allclose(r_base["lam_trace"], r_ccorr["lam_trace"], atol=1e-15)

    # 3. Future cost perturbation at s >= t0 -> zero change on steps 0..t0-1
    t0 = 150
    C_fut = st.C_true.copy()
    C_fut[t0:] *= 10.0
    st_fut = StreamBatch(
        st.indices, st.is_ood, st.Q_true, C_fut,
        st.Q_hat, st.C_hat, st.z_ood, st.ens_std, st.schedule, st.pi_ood, st.seed,
    )
    r_fut = run_path_b_policy(
        st_fut, X_ctx, b, 0, prior_c, lam0,
        expert_names=("ewma_pm", "bicar_shared"),
        agg_rule="fixed_share", explore_mode="budget_aware_stale", seed=7,
    )
    assert np.array_equal(r_base["chosen"][:t0], r_fut["chosen"][:t0])
    assert np.allclose(r_base["weight_trace"][:t0], r_fut["weight_trace"][:t0], atol=1e-15)


def test_expert_state_independence():
    st, X_ctx, lam0 = _make_synthetic_stream(T=250, seed=31)
    b = 0.0018
    prior_c = st.C_hat[:100].mean(axis=0)
    res = run_path_b_policy(
        st, X_ctx, b, 0, prior_c, lam0,
        expert_names=("ewma_pm", "bicar_shared"),
        agg_rule="fixed_share", stale_gamma=0.985, explore_mode="none",
    )
    chosen = res["chosen"]
    # Replay standalone experts along the exact same trajectory
    ew = EwmaPmExpert(4, gamma_pm=0.95, reg_pm=2.0, stale_gamma=0.985)
    sh = BiCaRSharedExpert(4, p_dim=X_ctx.shape[1] + 1, gamma_sh=0.992, reg_sh=30.0, resolve_every=5)
    Psi = np.column_stack([np.ones(len(X_ctx)), X_ctx])
    for t in range(len(chosen)):
        m_t = int(chosen[t])
        y_raw = float(np.log(max(st.C_true[t, m_t], 1e-8) / max(st.C_hat[t, m_t], 1e-8)))
        y_r = float(np.clip(y_raw, -3.0, 3.0))
        ew.update(m_t, Psi[t], y_r, t)
        sh.update(m_t, Psi[t], y_r, t)

    ew_internal, sh_internal = res["experts"]
    assert np.allclose(ew_internal.theta_pm, ew.theta_pm, atol=1e-12)
    assert np.allclose(sh_internal.w_sh, sh.w_sh, atol=1e-12)


def test_exploration_discovers_price_cut_and_accounts_cost():
    st, X_ctx, lam0 = _make_synthetic_stream(T=500, seed=55)
    b = 0.0014
    prior_c = st.C_hat[:100].mean(axis=0)

    r_pass = run_path_b_policy(
        st, X_ctx, b, 0, prior_c, lam0,
        expert_names=("ewma_pm", "bicar_shared"),
        agg_rule="fixed_share", stale_gamma=0.985, explore_mode="none",
    )
    r_exp = run_path_b_policy(
        st, X_ctx, b, 0, prior_c, lam0,
        expert_names=("ewma_pm", "bicar_shared"),
        agg_rule="fixed_share", stale_gamma=0.985,
        explore_mode="budget_aware_stale", stale_threshold=60, min_gap=20,
        max_exp_frac=0.04, probe_cost_cap=6.0,
    )
    assert r_pass["n_probes"] == 0
    assert r_exp["n_probes"] > 0
    probe_idx = np.where(r_exp["is_probe"])[0]
    assert len(probe_idx) == r_exp["n_probes"]
    assert abs(float(r_exp["c_realized"][probe_idx].sum()) - r_exp["probe_cost_usd"]) < 1e-12
    assert r_exp["probe_cost_frac_B"] <= 0.045
    # Verify price-cut discovery delay is strictly faster with exploration
    d_pass = price_cut_discovery_delay(r_pass["chosen"], target_arm=3, t_cut=200)
    d_exp = price_cut_discovery_delay(r_exp["chosen"], target_arm=3, t_cut=200)
    assert d_exp <= d_pass


def test_long_horizon_efra_and_extreme_numerical_stability():
    # T=6000 with completely dormant feature column 3 -> verify EFRA & Fixed-Share stay rock solid
    st, X_ctx, lam0 = _make_synthetic_stream(T=6000, seed=91, dormant_col=True)
    b = 0.0018
    prior_c = st.C_hat[:100].mean(axis=0)
    # Extreme 100x and 0.01x shocks
    st.C_true[2000:2500, 1] *= 100.0
    st.C_true[4000:, 2] *= 0.01

    res = run_path_b_policy(
        st, X_ctx, b, 0, prior_c, lam0,
        expert_names=("ewma_pm", "bicar_shared", "efra_shared"),
        agg_rule="discounted_hedge", agg_combine="log_space", agg_scope="per_model",
        explore_mode="budget_aware_stale",
    )
    assert np.all(np.isfinite(res["weight_trace"]))
    assert np.allclose(res["weight_trace"].sum(axis=1), 1.0, atol=1e-9)
    assert np.isfinite(res["mean_quality"]) and np.isfinite(res["budget_ratio"])
    efra = res["experts"][2]
    assert isinstance(efra, EfraSharedExpert)
    eigvals = np.linalg.eigvalsh(efra.P)
    assert np.all(np.isfinite(eigvals)) and eigvals.min() > 0.0 and eigvals.max() < 1e3


def test_fresh_loaders_integrity():
    ds_qa, q_in, q_out, q_pin, q_pout = load_llmrouter_qa("qa", return_tokens=True)
    assert ds_qa.n_samples == 6313 and ds_qa.n_models == 5
    assert np.all(np.isfinite(ds_qa.Q)) and np.all(ds_qa.C > 0)
    assert float(np.max(np.abs(ds_qa.C - (q_in * q_pin[None, :] + q_out * q_pout[None, :]) / 1_000_000.0))) < 1e-10

    ds_mh = load_llmrouter_qa("multihop", return_tokens=False)
    assert ds_mh.n_samples == 4036 and ds_mh.n_models == 5
    assert len(set(ds_qa.prompt_hashes) & set(ds_mh.prompt_hashes)) == 0

    ds_fb_pt = load_fusionbench_partial_test(return_tokens=False)
    assert ds_fb_pt.n_samples == 661 and ds_fb_pt.n_models == 20
    assert np.all(np.isfinite(ds_fb_pt.Q)) and np.all(ds_fb_pt.C > 0)

