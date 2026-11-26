"""Unit tests for rescue online baselines, token-receipt trackers, and clipped-residual BiCaR."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.loaders import load_autobench_contextual, load_fusionbench, load_sprout_with_tokens
from src.routing.baselines import run_calibration_baseline
from src.routing.bicar import run_bicar_policy
from src.routing.policies import StreamBatch, calibrate_static_lambda


def _make_shock_stream(seed: int = 77):
    rng = np.random.default_rng(seed)
    T, M = 600, 3
    Q_true = np.clip(np.tile([0.50, 0.80, 0.81], (T, 1)) + rng.normal(0, 0.02, size=(T, M)), 0, 1)
    in_tok = rng.integers(100, 500, size=(T, M)).astype(np.float64)
    out_tok = rng.integers(80, 600, size=(T, M)).astype(np.float64)
    p_in_0 = np.array([1.0, 2.0, 4.0], dtype=np.float64)
    p_out_0 = np.array([2.0, 4.0, 7.0], dtype=np.float64)
    C_hat = (in_tok * p_in_0[None, :] + out_tok * p_out_0[None, :]) / 1_000_000.0
    C_true = C_hat.copy()
    # Sudden 6x price hike on arm 1 (now costs 6x more than before, surpassing arm 2!)
    C_true[100:, 1] *= 6.0
    is_shock = np.zeros(T, dtype=bool)
    is_shock[100:] = True
    X_ctx = rng.normal(0, 0.5, size=(T, 8))
    st = StreamBatch(np.arange(T), is_shock, Q_true, C_true, Q_true, C_hat, np.zeros(T), np.zeros((T, M)), "shock", 0.83, seed)
    lam0 = calibrate_static_lambda(Q_true[:100], C_hat[:100], C_true[:100], 0.0028, 0)
    return st, X_ctx, in_tok, out_tok, p_in_0, p_out_0, lam0


def test_baseline_none_matches_bicar_none():
    st, X_ctx, _, _, _, _, lam0 = _make_shock_stream(19)
    prior_c = st.C_hat[:100].mean(axis=0)
    for pacer, eta in [("pd_base", 0.02), ("ema", 0.05), ("pathwise", 0.02)]:
        r_ref = run_bicar_policy(st, X_ctx, 0.0028, 0, prior_c, lam0, pacer=pacer, eta=eta, mode="none")
        r_new = run_calibration_baseline(st, 0.0028, 0, prior_c[0], lam0, mode="none", pacer=pacer, eta=eta)
        assert np.array_equal(r_ref["chosen"], r_new["chosen"])
        assert abs(r_ref["mean_quality"] - r_new["mean_quality"]) == 0.0


def test_ewma_pm_and_receipt_baselines_adapt_to_price_shock():
    st, X_ctx, in_tok, out_tok, p_in_0, p_out_0, lam0 = _make_shock_stream(77)
    prior_c = float(st.C_hat[:100, 0].mean())
    b = 0.0028
    r_none = run_calibration_baseline(st, b, 0, prior_c, lam0, mode="none")
    r_avg = run_calibration_baseline(st, b, 0, prior_c, lam0, mode="running_avg_pm")
    r_ewma = run_calibration_baseline(st, b, 0, prior_c, lam0, mode="ewma_pm")
    r_rc = run_calibration_baseline(
        st, b, 0, prior_c, lam0, mode="receipt_scalar",
        in_tok_true=in_tok, out_tok_true=out_tok, p_in_0=p_in_0, p_out_0=p_out_0,
    )
    r_clip = run_calibration_baseline(st, b, 0, prior_c, lam0, mode="bicar_hier_clipped", X_ctx=X_ctx)

    for res in (r_avg, r_ewma, r_rc, r_clip):
        assert res["mean_quality"] > r_none["mean_quality"] + 0.04
        assert res["budget_ratio"] <= 1.05
    # Clipped-residual BiCaR satisfies Theorem 2 uniform norm guarantees strictly
    assert r_clip["max_w_sh_norm"] < 270.0
    assert r_clip["max_w_m_norm"] < 70.0


def test_receipt_io_recovers_asymmetric_output_price_shock():
    rng = np.random.default_rng(105)
    T, M = 600, 3
    Q_true = np.clip(np.tile([0.50, 0.80, 0.81], (T, 1)) + rng.normal(0, 0.015, size=(T, M)), 0, 1)
    # Vary input vs output token mix widely across prompts
    in_tok = rng.uniform(50, 800, size=(T, M))
    out_tok = rng.uniform(50, 800, size=(T, M))
    p_in_0 = np.array([1.0, 2.0, 3.0])
    p_out_0 = np.array([2.0, 3.0, 5.0])
    C_hat = (in_tok * p_in_0 + out_tok * p_out_0) / 1_000_000.0
    # Asymmetric 5x output-only price hike on arm 1 (input rate stays 1x)
    p_out_new = np.array([2.0, 15.0, 5.0])
    C_true = C_hat.copy()
    C_true[100:, :] = (in_tok[100:] * p_in_0 + out_tok[100:] * p_out_new) / 1_000_000.0

    st = StreamBatch(np.arange(T), np.arange(T) >= 100, Q_true, C_true, Q_true, C_hat, np.zeros(T), np.zeros((T, M)), "asym", 0.83, 105)
    lam0 = calibrate_static_lambda(Q_true[:100], C_hat[:100], C_true[:100], 0.0022, 0)
    r_none = run_calibration_baseline(st, 0.0022, 0, float(C_hat[:100, 0].mean()), lam0, mode="none")
    r_io = run_calibration_baseline(
        st, 0.0022, 0, float(C_hat[:100, 0].mean()), lam0, mode="receipt_io",
        in_tok_true=in_tok, out_tok_true=out_tok, p_in_0=p_in_0, p_out_0=p_out_0,
        in_tok_hat=in_tok, out_tok_hat=out_tok,
    )
    assert r_io["mean_quality"] > r_none["mean_quality"] + 0.04
    assert r_io["log_cost_mae_cal_post_warmup"] < r_io["log_cost_mae_raw_post_warmup"] * 0.65


def test_rescue_loaders_schema_and_token_exactness():
    ds_sp, in_tok, out_tok, p_in, p_out = load_sprout_with_tokens()
    recon = (in_tok * p_in[None, :] + out_tok * p_out[None, :]) / 1_000_000.0
    assert ds_sp.n_samples == 43012 and ds_sp.n_models == 14
    assert float(np.max(np.abs(ds_sp.C - recon))) < 1e-12

    ds_fb, fb_in, fb_out, fb_pin, fb_pout = load_fusionbench(return_tokens=True)
    assert ds_fb.n_samples == 6286 and ds_fb.n_models == 20
    assert np.all(np.isfinite(ds_fb.Q)) and np.all(ds_fb.C > 0)
    assert ds_fb.C.min() > 1e-7 and ds_fb.C.max() < 1.0
    assert float(np.max(np.abs(ds_fb.C[:, 0] - (fb_in[:, 0] * fb_pin[0] + fb_out[:, 0] * fb_pout[0]) / 1_000_000.0))) < 1e-12
    assert len(set(ds_fb.prompt_hashes) & set(ds_sp.prompt_hashes)) == 0
    assert fb_in.shape == ds_fb.C.shape and fb_out.shape == ds_fb.C.shape
    assert np.all(fb_pin >= 0) and np.all(fb_pout >= 0)

    ds_ab = load_autobench_contextual()
    assert ds_ab.n_samples == 201 and ds_ab.n_models == 20
    assert np.all(np.isfinite(ds_ab.Q)) and np.all(ds_ab.C > 0)
    assert all(len(p.strip()) > 20 for p in ds_ab.prompts)


def test_receipt_scalar_blind_to_pure_token_volume_shift():
    """Verify Receipt-Scalar stays at 1.0x identically when prices are constant and only token lengths shift."""
    rng = np.random.default_rng(2026)
    T, M = 300, 3
    Q_true = np.clip(np.tile([0.45, 0.78, 0.85], (T, 1)) + rng.normal(0, 0.02, size=(T, M)), 0, 1)
    in_tok = rng.uniform(100, 200, size=(T, M))
    out_tok = rng.uniform(100, 200, size=(T, M))
    p_in_0 = np.array([1.0, 2.0, 4.0])
    p_out_0 = np.array([2.0, 4.0, 8.0])
    C_hat = (in_tok * p_in_0 + out_tok * p_out_0) / 1_000_000.0
    # Prompt domain shift inflates true output tokens 4x while tariff p_in_0/p_out_0 is unchanged!
    in_tok_shift = in_tok.copy()
    out_tok_shift = out_tok.copy()
    out_tok_shift[100:, :] *= 4.0
    C_true = (in_tok_shift * p_in_0 + out_tok_shift * p_out_0) / 1_000_000.0
    st = StreamBatch(np.arange(T), np.arange(T) >= 100, Q_true, C_true, Q_true, C_hat, np.zeros(T), np.zeros((T, M)), "tok_shift", 0.67, 2026)
    lam0 = calibrate_static_lambda(Q_true[:100], C_hat[:100], C_true[:100], 0.0025, 0)
    r_none = run_calibration_baseline(st, 0.0025, 0, float(C_hat[:100, 0].mean()), lam0, mode="none")
    r_rc = run_calibration_baseline(
        st, 0.0025, 0, float(C_hat[:100, 0].mean()), lam0, mode="receipt_scalar",
        in_tok_true=in_tok_shift, out_tok_true=out_tok_shift, p_in_0=p_in_0, p_out_0=p_out_0,
    )
    assert np.array_equal(r_none["chosen"], r_rc["chosen"])
    assert abs(r_rc["log_cost_mae_cal_post_warmup"] - r_rc["log_cost_mae_raw_post_warmup"]) < 1e-12
