"""Automated firewall, causality, reference-core parity, and stability tests for omega_inf_v3."""
from __future__ import annotations

import numpy as np
import pytest

from src.routing.policies import StreamBatch
from omega_inf_v2.src.risk_control import StaticMultRiskGuard

from omega_inf_v3.src.historical_tariffs_v3 import build_historical_tariff_stream, load_verified_tariffs
from omega_inf_v3.src.mechanisms_v3 import (
    AlertTriggeredSparseQCal,
    LengthResidMonitor,
    LengthResidQCal,
    SparseDelayedQCal,
    compute_train_p99_per_model_guard,
    matched_quality_dollar_savings,
)
from omega_inf_v3.src.reference_core_v3 import run_reference_core
from omega_inf_v3.src.router_v3 import run_v3_policy


def _make_stream(T: int = 180, M: int = 4, d: int = 5, seed: int = 7):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(T, d))
    Q_hat = np.clip(0.45 + 0.12 * np.arange(M)[None, :] + 0.05 * rng.normal(size=(T, M)), 0.05, 0.95)
    Q_true = (rng.random((T, M)) < Q_hat).astype(np.float64)
    base_c = np.array([0.001, 0.004, 0.012, 0.030], dtype=np.float64)[:M]
    C_hat = base_c[None, :] * np.exp(0.15 * rng.normal(size=(T, M)))
    C_true = C_hat * np.exp(0.25 * rng.normal(size=(T, M)))
    out_hat = 120.0 * np.exp(0.2 * rng.normal(size=(T, M)))
    out_true = out_hat * np.exp(0.35 * rng.normal(size=(T, M)))
    stream = StreamBatch(
        indices=np.arange(T),
        is_ood=np.zeros(T, dtype=bool),
        Q_true=Q_true,
        C_true=C_true,
        Q_hat=Q_hat,
        C_hat=C_hat,
        z_ood=np.zeros(T, dtype=np.float64),
        ens_std=np.zeros((T, M), dtype=np.float64),
        schedule="id_only",
        pi_ood=0.0,
        seed=seed,
    )
    return stream, X, out_true, out_hat


@pytest.mark.parametrize("controller", ["pd_base", "pd_damped", "mirror_exp"])
@pytest.mark.parametrize("cost_cal", ["PD-Base", "EWMA-PM", "SignRun-EWMA", "BiCaR-Shared"])
def test_quality_label_firewall_zero_label_track(controller: str, cost_cal: str) -> None:
    stream_a, X, out_true, out_hat = _make_stream()
    rng = np.random.default_rng(99)
    stream_b = StreamBatch(
        indices=stream_a.indices,
        is_ood=stream_a.is_ood,
        Q_true=rng.permutation(stream_a.Q_true.ravel()).reshape(stream_a.Q_true.shape),
        C_true=stream_a.C_true,
        Q_hat=stream_a.Q_hat,
        C_hat=stream_a.C_hat,
        z_ood=stream_a.z_ood,
        ens_std=stream_a.ens_std,
        schedule=stream_a.schedule,
        pi_ood=stream_a.pi_ood,
        seed=stream_a.seed,
    )
    eta = 0.005 if controller == "pd_damped" else (0.05 if controller == "mirror_exp" else 0.02)
    qcal_a = LengthResidQCal(n_models=4)
    qcal_b = LengthResidQCal(n_models=4)
    res_a = run_v3_policy(
        stream_a, X, 0.006, 0, float(stream_a.C_hat[:, 0].mean()), 0.5,
        cost_calibrator_name=cost_cal, controller=controller, eta=eta,
        label_free_q_cal=qcal_a, out_tok_true=out_true, out_tok_hat=out_hat,
    )
    res_b = run_v3_policy(
        stream_b, X, 0.006, 0, float(stream_b.C_hat[:, 0].mean()), 0.5,
        cost_calibrator_name=cost_cal, controller=controller, eta=eta,
        label_free_q_cal=qcal_b, out_tok_true=out_true, out_tok_hat=out_hat,
    )
    assert np.array_equal(res_a["chosen"], res_b["chosen"])
    assert np.allclose(res_a["c_real"], res_b["c_real"], atol=1e-15)
    assert np.allclose(qcal_a.delta_q, qcal_b.delta_q, atol=1e-15)


def test_counterfactual_cost_and_token_firewall() -> None:
    stream_a, X, out_true_a, out_hat = _make_stream()
    res_a = run_v3_policy(
        stream_a, X, 0.006, 0, float(stream_a.C_hat[:, 0].mean()), 0.5,
        cost_calibrator_name="SignRun-EWMA", controller="pd_damped", eta=0.005,
        label_free_q_cal=LengthResidQCal(n_models=4), out_tok_true=out_true_a, out_tok_hat=out_hat,
    )
    chosen_a = res_a["chosen"]
    C_true_b = stream_a.C_true * 99.0
    out_true_b = out_true_a * 50.0
    for t, m_t in enumerate(chosen_a):
        C_true_b[t, m_t] = stream_a.C_true[t, m_t]
        out_true_b[t, m_t] = out_true_a[t, m_t]
    stream_b = StreamBatch(**{**stream_a.__dict__, "C_true": C_true_b})
    res_b = run_v3_policy(
        stream_b, X, 0.006, 0, float(stream_b.C_hat[:, 0].mean()), 0.5,
        cost_calibrator_name="SignRun-EWMA", controller="pd_damped", eta=0.005,
        label_free_q_cal=LengthResidQCal(n_models=4), out_tok_true=out_true_b, out_tok_hat=out_hat,
    )
    assert np.array_equal(chosen_a, res_b["chosen"])
    assert np.allclose(res_a["c_real"], res_b["c_real"], atol=1e-15)


def test_temporal_and_sparse_delay_firewall() -> None:
    stream_a, X, out_true, out_hat = _make_stream(T=150)
    with pytest.raises(ValueError):
        run_v3_policy(
            stream_a, X, 0.006, 0, float(stream_a.C_hat[:, 0].mean()), 0.5,
            sparse_q_cal=SparseDelayedQCal(4), allow_sparse_labels=False,
        )

    # Future steps > 40 cannot alter decisions <= 40
    C_fut = stream_a.C_true.copy()
    Q_fut = stream_a.Q_true.copy()
    C_fut[41:, :] *= 12.0
    Q_fut[41:, :] = 1.0 - Q_fut[41:, :]
    stream_fut = StreamBatch(**{**stream_a.__dict__, "C_true": C_fut, "Q_true": Q_fut})
    r1 = run_v3_policy(
        stream_a, X, 0.006, 0, float(stream_a.C_hat[:, 0].mean()), 0.5,
        sparse_q_cal=SparseDelayedQCal(4, sample_rate=0.25, delay=20, seed=5), allow_sparse_labels=True,
    )
    r2 = run_v3_policy(
        stream_fut, X, 0.006, 0, float(stream_fut.C_hat[:, 0].mean()), 0.5,
        sparse_q_cal=SparseDelayedQCal(4, sample_rate=0.25, delay=20, seed=5), allow_sparse_labels=True,
    )
    assert np.array_equal(r1["chosen"][:41], r2["chosen"][:41])

    # Delay=25 means altering Q_true at t<=40 changes ZERO decisions before t=41? Wait: altering t=20 changes nothing for t <= 45
    Q_del = stream_a.Q_true.copy()
    Q_del[20, :] = 1.0 - Q_del[20, :]
    stream_del = StreamBatch(**{**stream_a.__dict__, "Q_true": Q_del})
    r_d1 = run_v3_policy(
        stream_a, X, 0.006, 0, float(stream_a.C_hat[:, 0].mean()), 0.5,
        sparse_q_cal=SparseDelayedQCal(4, sample_rate=1.0, delay=25, seed=1), allow_sparse_labels=True,
    )
    r_d2 = run_v3_policy(
        stream_del, X, 0.006, 0, float(stream_del.C_hat[:, 0].mean()), 0.5,
        sparse_q_cal=SparseDelayedQCal(4, sample_rate=1.0, delay=25, seed=1), allow_sparse_labels=True,
    )
    assert np.array_equal(r_d1["chosen"][:45], r_d2["chosen"][:45])


@pytest.mark.parametrize("cost_mode,ctrl,eta", [
    ("PD-Base", "pd_base", 0.02),
    ("EWMA-PM", "pd_damped", 0.005),
    ("SignRun-EWMA", "pd_damped", 0.005),
    ("SignRun-EWMA", "mirror_exp", 0.05),
    ("BiCaR-Shared", "pd_base", 0.02),
])
def test_reference_core_exact_parity_a6(cost_mode: str, ctrl: str, eta: float) -> None:
    stream, X, _, _ = _make_stream(T=200)
    g_arr = compute_train_p99_per_model_guard(stream.C_true[:60], stream.C_hat[:60])
    prior_fb = float(stream.C_hat[:, 0].mean())

    sq = SparseDelayedQCal(4, sample_rate=0.10, delay=5, seed=11)
    res_main = run_v3_policy(
        stream, X, 0.006, 0, prior_fb, 0.5,
        cost_calibrator_name=cost_mode, controller=ctrl, eta=eta,
        risk_guard=StaticMultRiskGuard(4, g_arr),
        sparse_q_cal=sq, allow_sparse_labels=True,
    )
    rng_mask = np.random.default_rng(11).random(len(stream.Q_hat)) < 0.10
    res_ref = run_reference_core(
        stream.Q_hat, stream.C_hat, stream.Q_true, stream.C_true, X,
        0.006, 0, prior_fb, 0.5,
        cost_mode=cost_mode, controller=ctrl, eta=eta,
        guard_mult=g_arr, sparse_sample_mask=rng_mask, sparse_delay=5,
    )
    assert np.array_equal(res_main["chosen"], res_ref["chosen"])
    assert abs(res_main["mean_quality"] - res_ref["mean_quality"]) <= 1e-12
    assert abs(res_main["mean_cost"] - res_ref["mean_cost"]) <= 1e-12
    assert abs(res_main["std_lambda"] - res_ref["std_lambda"]) <= 1e-12


def test_a3_dollar_savings_a1_tariffs_and_stability() -> None:
    costs_ref = np.array([0.001, 0.002, 0.004, 0.008])
    quals_ref = np.array([0.50, 0.60, 0.70, 0.80])
    # Exact 25% cheaper at identical quality curve
    sav = matched_quality_dollar_savings(0.75 * costs_ref, quals_ref, costs_ref, quals_ref)
    assert abs(sav["pct_cost_saved"] - 25.0) < 1e-6

    tar = load_verified_tariffs()
    assert len(tar["verified_price_change_events"]) == 10
    models = ["openai-gpt-4o", "openai-o3-mini", "deepseek-v3", "gemini-2.5-flash"]
    T = 120
    in_tok = np.full((T, 4), 1000.0)
    out_tok = np.full((T, 4), 500.0)
    C0 = np.full((T, 4), 0.01)
    C1, meta = build_historical_tariff_stream("SPROUT_Hist_Aug2024_GPT4o_Cut", models, C0, in_tok, out_tok)
    assert np.allclose(C1[T // 3:, 0], 2.5 * 1000e-6 + 10.0 * 500e-6)
    assert meta["events_applied"] == ["OPENAI_GPT4O_2024_08_06"]

    # AlertTriggeredSparseQCal strict <= 1% cap and 5,000-step stability
    stream, X, out_true, out_hat = _make_stream(T=5000, M=4, seed=42)
    out_true[1000:, 2] *= 15.0  # persistent verbosity regime shift on arm 2
    alert_cal = AlertTriggeredSparseQCal(4, stream_T=5000, max_label_frac=0.01, burst_k=8, seed=3)
    res_5k = run_v3_policy(
        stream, X, 0.005, 0, float(stream.C_hat[:, 0].mean()), 0.5,
        cost_calibrator_name="SignRun-EWMA", controller="mirror_exp", eta=0.05,
        risk_guard=StaticMultRiskGuard(4, compute_train_p99_per_model_guard(stream.C_true[:500], stream.C_hat[:500])),
        sparse_q_cal=alert_cal, allow_sparse_labels=True,
        out_tok_true=out_true, out_tok_hat=out_hat,
    )
    assert np.isfinite(res_5k["mean_quality"]) and np.isfinite(res_5k["std_lambda"])
    assert res_5k["labels_used"] <= 50 and res_5k["label_rate_realized"] <= 0.01 + 1e-12
