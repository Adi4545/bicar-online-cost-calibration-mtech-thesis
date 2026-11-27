"""Comprehensive firewall, determinism, parity, and stability tests for omega_inf_v4."""
from __future__ import annotations

import numpy as np
import pytest

from src.routing.policies import StreamBatch
from omega_inf_v4.src.consolidated_router import (
    PromptStream,
    ShrunkProbeAdapter,
    TrainOnlyQCPredictor,
    compute_train_p99_guard,
    matched_quality_dollar_savings,
    matched_spend_pareto_delta,
    resolve_controller_eta,
    run_consolidated_router,
)
from omega_inf_v4.src.controllers.horizon_pacing import run_horizon_policy
from omega_inf_v4.src.minimal_reference_v4 import (
    PromptStreamRef,
    fit_probe_adapter_ref,
    fit_train_only_qc_ridge,
    fit_train_p99,
    matched_pareto_and_dollar_metrics,
    run_reference_v4,
)


def _make_synthetic_episode(T: int = 200, M: int = 4, d: int = 6, seed: int = 13):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(T, d))
    Q_hat = np.clip(0.42 + 0.13 * np.arange(M)[None, :] + 0.06 * rng.normal(size=(T, M)), 0.05, 0.95)
    Q_true = (rng.random((T, M)) < Q_hat).astype(np.float64)
    base_c = np.array([0.001, 0.004, 0.012, 0.030], dtype=np.float64)[:M]
    C_hat = base_c[None, :] * np.exp(0.15 * rng.normal(size=(T, M)))
    C_true = C_hat * np.exp(0.25 * rng.normal(size=(T, M)))
    is_ood = np.zeros(T, dtype=bool)
    is_ood[T // 2 :] = True
    indices = np.arange(T, dtype=np.int64)
    stream = PromptStream(Q_hat=Q_hat, C_hat=C_hat, Q_true=Q_true, C_true=C_true, is_ood=is_ood, indices=indices)
    ref_stream = PromptStreamRef(Q_hat=Q_hat, C_hat=C_hat, Q_true=Q_true, C_true=C_true, indices=indices)
    batch = StreamBatch(
        indices=indices,
        is_ood=is_ood,
        Q_true=Q_true,
        C_true=C_true,
        Q_hat=Q_hat,
        C_hat=C_hat,
        z_ood=np.zeros(T, dtype=np.float64),
        ens_std=np.zeros((T, M), dtype=np.float64),
        schedule="id_ood",
        pi_ood=0.5,
        seed=seed,
    )
    return stream, ref_stream, batch, X


@pytest.mark.parametrize(
    "controller",
    ["pd_base", "pd_damped", "pd_fixed_tuned", "horizon_sqrt", "anytime_decay", "pathwise", "mirror_exp"],
)
@pytest.mark.parametrize("cost_cal", ["None", "EWMA-PM", "SignRun-EWMA", "BiCaR-Shared"])
def test_zero_label_firewall(controller: str, cost_cal: str) -> None:
    """Permuting Q_true arbitrarily must produce bit-identical routing choices & realized costs."""
    stream_a, _, _, X = _make_synthetic_episode(T=180, M=4, seed=11)
    rng = np.random.default_rng(77)
    stream_b = PromptStream(
        Q_hat=stream_a.Q_hat,
        C_hat=stream_a.C_hat,
        Q_true=rng.permutation(stream_a.Q_true.ravel()).reshape(stream_a.Q_true.shape),
        C_true=stream_a.C_true,
        is_ood=stream_a.is_ood,
        indices=stream_a.indices,
    )
    prior_fb = float(stream_a.C_hat[:, 0].mean())
    res_a = run_consolidated_router(
        stream_a, X, 0.006, 0, prior_fb, 0.5, cost_calibrator_name=cost_cal, controller=controller
    )
    res_b = run_consolidated_router(
        stream_b, X, 0.006, 0, prior_fb, 0.5, cost_calibrator_name=cost_cal, controller=controller
    )
    assert np.array_equal(res_a["chosen"], res_b["chosen"])
    assert np.allclose(res_a["c_real"], res_b["c_real"], atol=1e-15)
    assert np.allclose(res_a["lam_trace"], res_b["lam_trace"], atol=1e-15)


@pytest.mark.parametrize("cost_cal", ["None", "EWMA-PM", "SignRun-EWMA", "BiCaR-Shared"])
def test_counterfactual_cost_firewall(cost_cal: str) -> None:
    """Corrupting unselected arms' C_true by 99x must never alter chosen trajectory or costs."""
    stream_a, _, _, X = _make_synthetic_episode(T=180, M=4, seed=19)
    prior_fb = float(stream_a.C_hat[:, 0].mean())
    res_a = run_consolidated_router(
        stream_a, X, 0.006, 0, prior_fb, 0.5, cost_calibrator_name=cost_cal, controller="horizon_sqrt"
    )
    C_true_b = stream_a.C_true * 99.0
    for t, m_t in enumerate(res_a["chosen"]):
        C_true_b[t, m_t] = stream_a.C_true[t, m_t]
    stream_b = PromptStream(
        Q_hat=stream_a.Q_hat,
        C_hat=stream_a.C_hat,
        Q_true=stream_a.Q_true,
        C_true=C_true_b,
        is_ood=stream_a.is_ood,
        indices=stream_a.indices,
    )
    res_b = run_consolidated_router(
        stream_b, X, 0.006, 0, prior_fb, 0.5, cost_calibrator_name=cost_cal, controller="horizon_sqrt"
    )
    assert np.array_equal(res_a["chosen"], res_b["chosen"])
    assert np.allclose(res_a["c_real"], res_b["c_real"], atol=1e-15)
    assert np.allclose(res_a["lam_trace"], res_b["lam_trace"], atol=1e-15)


def test_temporal_causality_and_horizon_pacing_determinism() -> None:
    """Verify frozen c=0.08/0.002/0.12-50 defaults, future-step invariance, and run determinism."""
    assert abs(resolve_controller_eta("horizon_sqrt", t=0, T=400) - 0.004) < 1e-15
    assert abs(resolve_controller_eta("anytime_decay", t=50, T=400) - 0.012) < 1e-15
    assert abs(resolve_controller_eta("pd_fixed_tuned", t=0, T=400) - 0.002) < 1e-15
    assert abs(resolve_controller_eta("pd_damped", t=0, T=400) - 0.005) < 1e-15
    assert abs(resolve_controller_eta("pd_base", t=0, T=400) - 0.02) < 1e-15
    assert abs(resolve_controller_eta("pathwise", t=0, T=400) - 0.02) < 1e-15

    stream_a, _, _, X = _make_synthetic_episode(T=160, M=4, seed=23)
    C_fut = stream_a.C_true.copy()
    Q_fut = stream_a.Q_true.copy()
    C_fut[65:, :] *= 15.0
    Q_fut[65:, :] = 1.0 - Q_fut[65:, :]
    stream_fut = PromptStream(
        Q_hat=stream_a.Q_hat,
        C_hat=stream_a.C_hat,
        Q_true=Q_fut,
        C_true=C_fut,
        is_ood=stream_a.is_ood,
        indices=stream_a.indices,
    )
    prior_fb = float(stream_a.C_hat[:, 0].mean())
    r1 = run_consolidated_router(
        stream_a, X, 0.006, 0, prior_fb, 0.5, cost_calibrator_name="EWMA-PM", controller="anytime_decay"
    )
    r2 = run_consolidated_router(
        stream_fut, X, 0.006, 0, prior_fb, 0.5, cost_calibrator_name="EWMA-PM", controller="anytime_decay"
    )
    r3 = run_consolidated_router(
        stream_a, X, 0.006, 0, prior_fb, 0.5, cost_calibrator_name="EWMA-PM", controller="anytime_decay"
    )
    assert np.array_equal(r1["chosen"][:65], r2["chosen"][:65])
    assert np.allclose(r1["lam_trace"][:65], r2["lam_trace"][:65], atol=1e-15)
    assert np.array_equal(r1["chosen"], r3["chosen"])
    assert np.allclose(r1["lam_trace"], r3["lam_trace"], atol=1e-15)


def test_probe_eval_strict_zero_overlap_guard() -> None:
    """Probe adapter must reject any overlap between probe and evaluation prompt indices."""
    rng = np.random.default_rng(5)
    Q_p_t = rng.integers(0, 2, size=(20, 4)).astype(np.float64)
    Q_p_h = rng.uniform(0.2, 0.8, size=(20, 4))
    C_p_t = rng.uniform(0.001, 0.02, size=(20, 4))
    probe_idx = np.arange(0, 20)
    eval_idx_bad = np.arange(15, 60)
    eval_idx_good = np.arange(20, 60)

    adapter = ShrunkProbeAdapter(k=5.0)
    with pytest.raises(ValueError, match="Firewall violation"):
        adapter.fit(Q_p_t, Q_p_h, C_p_t, probe_indices=probe_idx, eval_indices=eval_idx_bad)

    adapter.fit(Q_p_t, Q_p_h, C_p_t, probe_indices=probe_idx, eval_indices=eval_idx_good, c_ann_per_label=0.01)
    with pytest.raises(ValueError, match="Firewall violation"):
        adapter.predict_delta_q(eval_indices=eval_idx_bad)

    dq = adapter.predict_delta_q(eval_indices=eval_idx_good)
    expected_w = 20.0 / 25.0
    assert np.allclose(dq, expected_w * np.mean(Q_p_t - Q_p_h, axis=0), atol=1e-12)
    assert abs(adapter.total_probe_cost_usd - (float(C_p_t.sum()) + 20 * 4 * 0.01)) <= 1e-12

    # Unclipped clip_01=False preserves negative/positive shifts without [0,1] saturation collapse
    q_extreme = np.full((3, 4), 0.99)
    q_trans = adapter.transform_quality(q_extreme, eval_indices=eval_idx_good[:3])
    assert np.allclose(q_trans, q_extreme + dq[None, :], atol=1e-12)

    with pytest.raises(ValueError, match="overlap"):
        fit_probe_adapter_ref(Q_p_t, Q_p_h, C_p_t, probe_indices=probe_idx, eval_indices=eval_idx_bad)


def test_quality_predictor_train_only_firewall() -> None:
    """Altering held-out/target Q and indices cannot affect train-only predictor weights or eval predictions."""
    rng = np.random.default_rng(31)
    N, d, M = 160, 6, 4
    X = rng.normal(size=(N, d))
    Q = np.clip(0.5 + 0.1 * X[:, :M] + 0.05 * rng.normal(size=(N, M)), 0.0, 1.0)
    C = np.exp(-5.0 + 0.2 * X[:, :M])
    tr_idx = np.arange(0, 100)
    ev_idx = np.arange(100, 160)

    pred_a = TrainOnlyQCPredictor().fit(X[tr_idx], Q[tr_idx], C[tr_idx], train_indices=tr_idx, forbidden_indices=ev_idx)
    q_a, c_a = pred_a.predict(X[ev_idx], eval_indices=ev_idx)

    # Corrupt target Q completely outside train_idx and assert predictions on unchanged X_eval stay bit-identical
    Q_corrupted = Q.copy()
    Q_corrupted[ev_idx] = 1.0 - Q_corrupted[ev_idx]
    pred_b = TrainOnlyQCPredictor().fit(
        X[tr_idx], Q_corrupted[tr_idx], C[tr_idx], train_indices=tr_idx, forbidden_indices=ev_idx
    )
    q_b, c_b = pred_b.predict(X[ev_idx], eval_indices=ev_idx)
    assert np.allclose(q_a, q_b, atol=1e-15)
    assert np.allclose(c_a, c_b, atol=1e-15)

    # TournamentQualityPredictor (ExtraTreesRegressor) also obeys strict train-only firewall
    from scipy import sparse as sp_sparse

    feats_tr = {"dense": X[tr_idx], "sparse": sp_sparse.csr_matrix(X[tr_idx])}
    feats_ev = {"dense": X[ev_idx], "sparse": sp_sparse.csr_matrix(X[ev_idx])}
    et_a = TrainOnlyQCPredictor(q_method="ExtraTreesRegressor").fit(
        feats_tr, Q[tr_idx], C[tr_idx], train_indices=tr_idx, forbidden_indices=ev_idx
    )
    et_b = TrainOnlyQCPredictor(q_method="ExtraTreesRegressor").fit(
        feats_tr, Q_corrupted[tr_idx], C[tr_idx], train_indices=tr_idx, forbidden_indices=ev_idx
    )
    qa_et, _ = et_a.predict(feats_ev, eval_indices=ev_idx)
    qb_et, _ = et_b.predict(feats_ev, eval_indices=ev_idx)
    assert np.allclose(qa_et, qb_et, atol=1e-15)

    with pytest.raises(ValueError, match="Firewall violation"):
        TrainOnlyQCPredictor().fit(X[tr_idx], Q[tr_idx], C[tr_idx], train_indices=tr_idx, forbidden_indices=np.arange(90, 120))
    with pytest.raises(ValueError, match="Firewall violation"):
        pred_a.predict(X[ev_idx], eval_indices=np.arange(95, 160))

    q_ref, c_ref, _ = fit_train_only_qc_ridge(X[tr_idx], Q[tr_idx], C[tr_idx], X[ev_idx])
    assert np.all((q_ref >= 0.0) & (q_ref <= 1.0)) and np.all(c_ref > 0.0)


@pytest.mark.parametrize(
    "cost_mode,ctrl,probe_method",
    [
        ("None", "pd_base", "shrunk_residual"),
        ("EWMA-PM", "pd_damped", "shrunk_residual"),
        ("EWMA-PM", "pd_fixed_tuned", "shrunk_residual"),
        ("EWMA-PM", "horizon_sqrt", "shrunk_residual"),
        ("EWMA-PM", "anytime_decay", "direct_probe_mean"),
        ("SignRun-EWMA", "pd_damped", "shrunk_residual"),
        ("SignRun-EWMA", "mirror_exp", "shrunk_residual"),
        ("BiCaR-Shared", "horizon_sqrt", "shrunk_residual"),
        ("BiCaR-Shared", "pathwise", "shrunk_residual"),
    ],
)
def test_minimal_reference_bit_exact_parity(cost_mode: str, ctrl: str, probe_method: str) -> None:
    """minimal_reference_v4 and horizon_pacing.py must match consolidated_router within <= 1e-12."""
    stream, ref_stream, batch, X = _make_synthetic_episode(T=220, M=4, seed=41)
    g_val = compute_train_p99_guard(stream.C_true[:60], stream.C_hat[:60], per_model=False)
    g_ref = fit_train_p99(stream.C_true[:60], stream.C_hat[:60])
    assert abs(float(g_val) - g_ref) <= 1e-12

    rng = np.random.default_rng(101)
    Q_p_t = rng.integers(0, 2, size=(15, 4)).astype(np.float64)
    Q_p_h = rng.uniform(0.3, 0.8, size=(15, 4))
    C_p_t = rng.uniform(0.001, 0.01, size=(15, 4))
    probe_idx = np.arange(1000, 1015)

    adapter = ShrunkProbeAdapter(k=5.0, method=probe_method).fit(
        Q_p_t, Q_p_h, C_p_t, probe_indices=probe_idx, eval_indices=stream.indices, c_ann_per_label=0.01
    )
    dq_ref, pcost_ref = fit_probe_adapter_ref(
        Q_p_t, Q_p_h, C_p_t, k=5.0, method=probe_method, c_ann=0.01, probe_indices=probe_idx, eval_indices=stream.indices
    )
    assert abs(adapter.total_probe_cost_usd - pcost_ref) <= 1e-15

    prior_fb = float(stream.C_hat[:, 0].mean())
    res_main = run_consolidated_router(
        stream, X, 0.006, 0, prior_fb, 0.5,
        cost_calibrator_name=cost_mode, controller=ctrl,
        guard_mult=g_val, probe_adapter=adapter,
    )
    res_ref = run_reference_v4(
        ref_stream, X, 0.006, 0, prior_fb, 0.5,
        cost_mode=cost_mode, controller=ctrl,
        guard_mult=g_ref, probe_delta_q=dq_ref, probe_method=probe_method, probe_cost_usd=pcost_ref,
    )
    assert np.array_equal(res_main["chosen"], res_ref["chosen"])
    assert abs(res_main["mean_quality"] - res_ref["mean_quality"]) <= 1e-12
    assert abs(res_main["mean_cost"] - res_ref["mean_cost"]) <= 1e-12
    assert abs(res_main["net_mean_cost"] - res_ref["net_mean_cost"]) <= 1e-12
    assert abs(res_main["std_lambda"] - res_ref["std_lambda"]) <= 1e-12
    assert np.allclose(res_main["lam_trace"], res_ref["lam_trace"], atol=1e-12)

    # Also verify bit-exact parity against ctrl-scientist's horizon_pacing.run_horizon_policy (no probe)
    if ctrl != "mirror_exp":
        cal_hp = "PD-Base" if cost_mode == "None" else cost_mode
        r_cons = run_consolidated_router(
            stream, X, 0.006, 0, prior_fb, 0.5,
            cost_calibrator_name=cost_mode, controller=ctrl, guard_mult=g_val,
        )
        r_hp = run_horizon_policy(
            batch, X, 0.006, 0, prior_fb, 0.5,
            cost_calibrator_name=cal_hp, controller=ctrl, train_p99_mult=g_val,
        )
        assert np.array_equal(r_cons["chosen"], r_hp["chosen"])
        assert np.allclose(r_cons["lam_trace"], r_hp["lam_trace"], atol=1e-12)


def test_long_horizon_stability_and_metrics() -> None:
    """5,000-step heavy-tail stability + exact matched-spend Pareto & dollar-savings parity."""
    stream, _, _, X = _make_synthetic_episode(T=5000, M=4, seed=99)
    stream.C_true[1500:, 2] *= 10.0
    g_val = compute_train_p99_guard(stream.C_true[:500], stream.C_hat[:500], per_model=False)
    res = run_consolidated_router(
        stream, X, 0.006, 0, float(stream.C_hat[:, 0].mean()), 0.5,
        cost_calibrator_name="SignRun-EWMA", controller="horizon_sqrt", guard_mult=g_val,
    )
    assert np.isfinite(res["mean_quality"]) and np.isfinite(res["std_lambda"])
    assert 0.0 < res["budget_ratio"] < 2.0

    costs_ref = np.array([0.001, 0.002, 0.004, 0.008])
    quals_ref = np.array([0.50, 0.60, 0.70, 0.80])
    costs_cand = 0.80 * costs_ref
    sav = matched_quality_dollar_savings(costs_cand, quals_ref, costs_ref, quals_ref)
    par = matched_spend_pareto_delta(costs_cand, quals_ref, costs_ref, quals_ref)
    m_ref = matched_pareto_and_dollar_metrics(costs_cand, quals_ref, costs_ref, quals_ref)
    assert abs(sav["pct_cost_saved"] - 20.0) <= 1e-6
    assert abs(sav["pct_cost_saved"] - m_ref["pct_cost_saved"]) <= 1e-12
    assert abs(par * 100.0 - m_ref["pareto_dq_pp"]) <= 1e-12
