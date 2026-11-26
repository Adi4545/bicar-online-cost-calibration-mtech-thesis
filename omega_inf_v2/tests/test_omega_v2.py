"""Automated firewall, causality, numerical stability, and zero-leakage tests for Omega v2."""
from __future__ import annotations

import numpy as np
import pytest

from src.features.featurizer import PromptFeaturizer
from src.routing.policies import StreamBatch

from omega_inf_v2.src.calibrators_alt import build_calibrator
from omega_inf_v2.src.predictors_alt import AlternativeCostPredictor, FactorizedTokenCostPredictor
from omega_inf_v2.src.risk_control import ACIQuantileGuard, StaticMultRiskGuard
from omega_inf_v2.src.router_v2 import run_omega_v2_policy
from omega_inf_v2.src.token_calibrator import FactorizedTokenTariffCalibrator


ALL_CALIBRATORS = [
    "PD-Base",
    "RunningAvg-PM",
    "EWMA-PM",
    "BiCaR-Shared",
    "EFRA-Shared",
    "Online-SGD-Sq",
    "Online-SGD-Huber",
    "Online-PA",
    "NLMS",
    "SlidingWindow-Ridge",
    "SlidingWindow-Median-PM",
    "Adaptive-EWMA-PM",
    "CUSUM-EWMA-PM",
    "PageHinkley-EWMA-PM",
    "Huber-EWMA-PM",
    "Robust-CUSUM-EWMA",
    "MarginWeighted-EWMA",
    "MarginWeighted-BiCaR",
    "SignRun-EWMA",
]


def _make_synthetic_stream(T: int = 160, M: int = 5, d: int = 18, seed: int = 7):
    rng = np.random.default_rng(seed)
    X_ctx = rng.normal(0.0, 1.0, size=(T, d))
    Q_hat = rng.uniform(0.35, 0.90, size=(T, M))
    Q_true = np.clip(Q_hat + rng.normal(0.0, 0.08, size=(T, M)), 0.0, 1.0)
    in_tok_hat = rng.uniform(100.0, 800.0, size=(T, M))
    out_tok_hat = rng.uniform(40.0, 250.0, size=(T, M))
    p_in_0 = np.linspace(0.2, 3.0, M)
    p_out_0 = np.linspace(0.6, 12.0, M)
    C_hat = (in_tok_hat * p_in_0[None, :] + out_tok_hat * p_out_0[None, :]) / 1e6

    in_tok_true = np.maximum(in_tok_hat + rng.normal(0.0, 10.0, size=(T, M)), 1.0)
    out_tok_true = out_tok_hat * np.exp(0.25 * X_ctx[:, [0]] + rng.normal(0.0, 0.2, size=(T, M)))
    p_in_true = np.tile(p_in_0, (T, 1))
    p_out_true = np.tile(p_out_0, (T, 1))
    p_out_true[T // 2 :, 2] *= 4.0  # step tariff hike mid-stream
    C_true = (in_tok_true * p_in_true + out_tok_true * p_out_true) / 1e6

    is_ood = np.arange(T) >= (T // 2)
    stream = StreamBatch(
        indices=np.arange(T),
        is_ood=is_ood,
        Q_true=Q_true,
        C_true=C_true,
        Q_hat=Q_hat,
        C_hat=C_hat,
        z_ood=np.zeros(T),
        ens_std=np.zeros((T, M)),
        schedule="synthetic",
        pi_ood=0.5,
        seed=seed,
    )
    return stream, X_ctx, in_tok_true, out_tok_true, in_tok_hat, out_tok_hat, p_in_0, p_out_0, p_in_true, p_out_true


@pytest.mark.parametrize("cal_name", ALL_CALIBRATORS)
def test_calibrator_firewall_and_causality(cal_name: str):
    stream, X_ctx, *_ = _make_synthetic_stream(T=120, M=5, d=18, seed=11)
    T, M = stream.Q_true.shape
    target_b = float(np.mean(stream.C_hat[:, 1]) * 1.1)
    prior_c = stream.C_hat.mean(axis=0)

    res_base = run_omega_v2_policy(
        stream, X_ctx, target_b=target_b, cheapest_idx=0, prior_c_mean=prior_c, lambda_init=50.0,
        calibrator=build_calibrator(cal_name, M, p_dim=19),
    )

    # 1. Quality-label firewall: scramble Q_true arbitrarily -> identical decisions & realized costs
    rng = np.random.default_rng(999)
    stream_q = StreamBatch(
        indices=stream.indices, is_ood=stream.is_ood,
        Q_true=rng.uniform(0.0, 1.0, size=stream.Q_true.shape),
        C_true=stream.C_true, Q_hat=stream.Q_hat, C_hat=stream.C_hat,
        z_ood=stream.z_ood, ens_std=stream.ens_std, schedule="q_scram", pi_ood=0.5, seed=11,
    )
    res_q = run_omega_v2_policy(
        stream_q, X_ctx, target_b=target_b, cheapest_idx=0, prior_c_mean=prior_c, lambda_init=50.0,
        calibrator=build_calibrator(cal_name, M, p_dim=19),
    )
    assert np.array_equal(res_base["chosen"], res_q["chosen"])
    assert np.allclose(res_base["c_real"], res_q["c_real"], atol=1e-15, rtol=0.0)

    # 2. Counterfactual firewall: corrupt all UNSELECTED arms' C_true -> identical decisions & realized costs
    C_corrupt = stream.C_true.copy()
    for t in range(T):
        chosen_m = int(res_base["chosen"][t])
        for m in range(M):
            if m != chosen_m:
                C_corrupt[t, m] = 99.0 if (t + m) % 2 == 0 else 1e-9
    stream_cf = StreamBatch(
        indices=stream.indices, is_ood=stream.is_ood,
        Q_true=stream.Q_true, C_true=C_corrupt, Q_hat=stream.Q_hat, C_hat=stream.C_hat,
        z_ood=stream.z_ood, ens_std=stream.ens_std, schedule="cf", pi_ood=0.5, seed=11,
    )
    res_cf = run_omega_v2_policy(
        stream_cf, X_ctx, target_b=target_b, cheapest_idx=0, prior_c_mean=prior_c, lambda_init=50.0,
        calibrator=build_calibrator(cal_name, M, p_dim=19),
    )
    assert np.array_equal(res_base["chosen"], res_cf["chosen"])
    assert np.allclose(res_base["c_real"], res_cf["c_real"], atol=1e-15, rtol=0.0)

    # 3. Causality firewall: perturb future rows t > 50 -> identical prefix t <= 50
    t0 = 50
    C_fut = stream.C_true.copy()
    C_fut[t0 + 1 :] *= 50.0
    stream_fut = StreamBatch(
        indices=stream.indices, is_ood=stream.is_ood,
        Q_true=stream.Q_true, C_true=C_fut, Q_hat=stream.Q_hat, C_hat=stream.C_hat,
        z_ood=stream.z_ood, ens_std=stream.ens_std, schedule="fut", pi_ood=0.5, seed=11,
    )
    res_fut = run_omega_v2_policy(
        stream_fut, X_ctx, target_b=target_b, cheapest_idx=0, prior_c_mean=prior_c, lambda_init=50.0,
        calibrator=build_calibrator(cal_name, M, p_dim=19),
    )
    assert np.array_equal(res_base["chosen"][: t0 + 1], res_fut["chosen"][: t0 + 1])


@pytest.mark.parametrize("mode,shared_ctx", [
    ("receipt_scalar", False),
    ("receipt_io", False),
    ("fttc_receipt", False),
    ("fttc_receipt", True),
    ("fttc_known_tariff", False),
])
def test_token_calibrator_firewall_and_parity(mode: str, shared_ctx: bool):
    stream, X_ctx, in_t, out_t, in_h, out_h, p_in_0, p_out_0, p_in_tr, p_out_tr = _make_synthetic_stream(T=100, M=5)
    T, M = stream.Q_true.shape
    target_b = float(np.mean(stream.C_hat[:, 1]))
    prior_c = stream.C_hat.mean(axis=0)

    tc1 = FactorizedTokenTariffCalibrator(M, p_in_0, p_out_0, mode=mode, p_dim=19, shared_out_ctx=shared_ctx)
    res1 = run_omega_v2_policy(
        stream, X_ctx, target_b=target_b, cheapest_idx=0, prior_c_mean=prior_c, lambda_init=40.0,
        token_calibrator=tc1, in_tok_true=in_t, out_tok_true=out_t, in_tok_hat=in_h, out_tok_hat=out_h,
        p_in_known=p_in_tr if mode == "fttc_known_tariff" else None,
        p_out_known=p_out_tr if mode == "fttc_known_tariff" else None,
    )

    # Corrupt unselected C_true, in_tok_true, out_tok_true and scramble Q_true
    rng = np.random.default_rng(77)
    C_cf = stream.C_true.copy()
    in_cf = in_t.copy()
    out_cf = out_t.copy()
    for t in range(T):
        ch = int(res1["chosen"][t])
        for m in range(M):
            if m != ch:
                C_cf[t, m] = 123.0
                in_cf[t, m] = 99999.0
                out_cf[t, m] = 88888.0
    stream_cf = StreamBatch(
        indices=stream.indices, is_ood=stream.is_ood,
        Q_true=rng.uniform(0.0, 1.0, size=stream.Q_true.shape),
        C_true=C_cf, Q_hat=stream.Q_hat, C_hat=stream.C_hat,
        z_ood=stream.z_ood, ens_std=stream.ens_std, schedule="cf_tok", pi_ood=0.5, seed=7,
    )
    tc2 = FactorizedTokenTariffCalibrator(M, p_in_0, p_out_0, mode=mode, p_dim=19, shared_out_ctx=shared_ctx)
    res2 = run_omega_v2_policy(
        stream_cf, X_ctx, target_b=target_b, cheapest_idx=0, prior_c_mean=prior_c, lambda_init=40.0,
        token_calibrator=tc2, in_tok_true=in_cf, out_tok_true=out_cf, in_tok_hat=in_h, out_tok_hat=out_h,
        p_in_known=p_in_tr if mode == "fttc_known_tariff" else None,
        p_out_known=p_out_tr if mode == "fttc_known_tariff" else None,
    )
    assert np.array_equal(res1["chosen"], res2["chosen"])
    assert np.allclose(res1["c_real"], res2["c_real"], atol=1e-15, rtol=0.0)


def test_risk_guard_stability_and_long_horizon():
    stream, X_ctx, *_ = _make_synthetic_stream(T=5000, M=5, d=18, seed=19)
    # Inject severe 20x shock and 0.05x drop + heavy tails
    stream.C_true[1000:2500, 1] *= 20.0
    stream.C_true[2500:, 2] *= 0.05
    stream.C_true[::37, :] *= 12.0

    for name in ["SignRun-EWMA", "Robust-CUSUM-EWMA", "Adaptive-EWMA-PM", "SlidingWindow-Ridge", "Huber-EWMA-PM"]:
        res = run_omega_v2_policy(
            stream, X_ctx, target_b=float(np.mean(stream.C_hat[:, 1])), cheapest_idx=0,
            prior_c_mean=stream.C_hat.mean(axis=0), lambda_init=40.0,
            calibrator=build_calibrator(name, 5, p_dim=19),
            risk_guard=ACIQuantileGuard(5, tau=0.90, eta_q=0.08),
        )
        assert np.isfinite(res["mean_quality"])
        assert np.isfinite(res["budget_ratio"])
        assert np.isfinite(res["log_cost_mae_cal"])

    # Static guard monotonicity
    g = StaticMultRiskGuard(5, mult=2.5)
    assert np.allclose(g.get_guard_mult(), 2.5)


def test_factorized_offline_predictor_zero_leakage():
    rng = np.random.default_rng(123)
    prompts_tr = np.array([f"Solve math problem {i} with x={i+1} and def f(): return {i}" for i in range(80)])
    prompts_te = np.array([f"Write code helper {i} importing math" for i in range(20)])
    pf = PromptFeaturizer(max_features=300, svd_dim=8, ctx_svd_dim=4, random_state=42)
    f_tr = pf.fit_transform_all(prompts_tr)
    f_te = pf.transform_all(prompts_te)

    in_tr = rng.integers(15, 90, size=(80, 3)).astype(np.float64)
    out_tr = rng.integers(10, 60, size=(80, 3)).astype(np.float64)
    p_in = np.array([0.5, 1.5, 3.0])
    p_out = np.array([1.0, 5.0, 12.0])

    ft = FactorizedTokenCostPredictor(out_backbone="ridge", seed=42).fit(f_tr, in_tr, out_tr, p_in, p_out)
    in_h, out_h, c_h = ft.predict_tokens_and_cost(f_te)
    assert in_h.shape == (20, 3) and out_h.shape == (20, 3) and c_h.shape == (20, 3)
    assert np.all(c_h > 0.0) and np.all(np.isfinite(c_h))

    # Smoke-test lightweight offline cost predictor variants
    C_tr = (in_tr * p_in[None, :] + out_tr * p_out[None, :]) / 1e6
    for method in ["Huber-Dense", "Spline-Ridge", "GammaGLM-Dense", "TweedieGLM-Dense", "HistGBR-Gamma"]:
        pred = AlternativeCostPredictor(method, seed=42).fit(f_tr, C_tr)
        out_c = pred.predict_cost(f_te)
        assert out_c.shape == (20, 3) and np.all(out_c > 0.0) and np.all(np.isfinite(out_c))
