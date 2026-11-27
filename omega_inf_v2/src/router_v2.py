"""Unified Omega Absolute ∞ receipt-only streaming router and clean latency profiler."""
from __future__ import annotations

import time
import tracemalloc
from typing import Callable, Dict, Optional

import numpy as np

from src.routing.baselines import _step_pacer
from src.routing.policies import StreamBatch

from omega_inf_v2.src.calibrators_alt import BaseOnlineCalibrator, build_calibrator
from omega_inf_v2.src.risk_control import BaseRiskGuard, IdentityRiskGuard
from omega_inf_v2.src.stats_v2 import budget_tail_summary
from omega_inf_v2.src.token_calibrator import FactorizedTokenTariffCalibrator


def run_omega_v2_policy(
    stream: StreamBatch,
    X_ctx: np.ndarray,
    target_b: float,
    cheapest_idx: int,
    prior_c_mean: np.ndarray | float,
    lambda_init: float,
    calibrator: Optional[BaseOnlineCalibrator] = None,
    calibrator_name: str = "EWMA-PM",
    token_calibrator: Optional[FactorizedTokenTariffCalibrator] = None,
    in_tok_true: Optional[np.ndarray] = None,
    out_tok_true: Optional[np.ndarray] = None,
    in_tok_hat: Optional[np.ndarray] = None,
    out_tok_hat: Optional[np.ndarray] = None,
    p_in_known: Optional[np.ndarray] = None,
    p_out_known: Optional[np.ndarray] = None,
    risk_guard: Optional[BaseRiskGuard] = None,
    pacer: str = "pd_base",
    eta: float = 0.02,
    ema_beta: float = 0.10,
    enforce_reserve_guard: bool = True,
    clip_y: float = 3.0,
) -> Dict[str, object]:
    """Execute a causal, strictly quality-label-free online routing stream."""
    T, M = stream.Q_true.shape
    X_arr = np.asarray(X_ctx, dtype=np.float64)
    p_dim = X_arr.shape[1] + 1
    Psi = np.empty((T, p_dim), dtype=np.float64)
    Psi[:, 0] = 1.0
    Psi[:, 1:] = X_arr

    cal = calibrator if calibrator is not None else build_calibrator(calibrator_name, n_models=M, p_dim=p_dim)
    guard = risk_guard if risk_guard is not None else IdentityRiskGuard(n_models=M)

    Q_hat_arr = stream.Q_hat
    C_hat_arr = stream.C_hat
    Q_true_arr = stream.Q_true
    C_true_arr = stream.C_true

    total_budget = float(target_b * T)
    if np.ndim(prior_c_mean) > 0:
        c_fallback = float(np.asarray(prior_c_mean, dtype=np.float64)[cheapest_idx])
    else:
        c_fallback = float(prior_c_mean) if float(prior_c_mean) > 0 else float(np.mean(C_hat_arr[:, cheapest_idx]))

    scale_b = max(float(target_b), 1e-6)
    lam_max = 100.0 / scale_b
    lam = float(np.clip(lambda_init, 0.0, lam_max))
    ema_excess = 0.0
    cum_cost = 0.0

    chosen = np.empty(T, dtype=np.int64)
    q_real = np.empty(T, dtype=np.float64)
    c_real = np.empty(T, dtype=np.float64)
    lam_trace = np.empty(T, dtype=np.float64)
    forced_fb = np.zeros(T, dtype=bool)
    log_err_raw = np.empty(T, dtype=np.float64)
    log_err_cal = np.empty(T, dtype=np.float64)
    dollar_err_cal = np.empty(T, dtype=np.float64)

    for t in range(T):
        lam_trace[t] = lam
        rem_steps = T - t
        rem_budget = total_budget - cum_cost
        psi = Psi[t]

        if token_calibrator is not None:
            assert in_tok_hat is not None and out_tok_hat is not None
            p_in_k = p_in_known[t] if p_in_known is not None else None
            p_out_k = p_out_known[t] if p_out_known is not None else None
            c_eff = token_calibrator.predict_cost_row(
                c_hat_row=C_hat_arr[t],
                in_tok_hat_row=in_tok_hat[t],
                out_tok_hat_row=out_tok_hat[t],
                psi=psi,
                p_in_known_row=p_in_k,
                p_out_known_row=p_out_k,
            )
        else:
            delta_pred = cal.predict_log_corr(psi)
            c_eff = C_hat_arr[t] * np.exp(delta_pred)

        if enforce_reserve_guard and rem_budget <= (rem_steps - 1) * c_fallback + 0.5 * c_fallback:
            m_t = cheapest_idx
            forced_fb[t] = True
            c_eff_chosen = float(C_hat_arr[t, cheapest_idx])
            mu_norm = 1.0
        else:
            if pacer == "pathwise":
                b_rem = max(rem_budget / max(rem_steps, 1), 1e-8)
                lam_eff = float(np.clip(lam * ((target_b / b_rem) ** 1.5), 0.0, lam_max))
                scores = Q_hat_arr[t] - lam_eff * c_eff
            else:
                scores = Q_hat_arr[t] - lam * c_eff

            guard_mult = guard.get_guard_mult()
            if enforce_reserve_guard:
                max_aff = max(rem_budget - (rem_steps - 1) * c_fallback, c_fallback)
                aff_mask = (c_eff * guard_mult) <= max_aff * 1.15
                if aff_mask.any():
                    scores_masked = np.where(aff_mask, scores, -1e18)
                    valid_scores = scores[aff_mask]
                else:
                    scores_masked = scores
                    valid_scores = scores
            else:
                scores_masked = scores
                valid_scores = scores

            m_t = int(np.argmax(scores_masked))
            c_eff_chosen = float(c_eff[m_t])

            if len(valid_scores) >= 2:
                s_sorted = np.sort(valid_scores)
                gap = float(s_sorted[-1] - s_sorted[-2])
                mu_norm = gap / max(abs(float(Q_hat_arr[t, m_t])), 1e-3)
            else:
                mu_norm = 0.0

        # Strictly observe selected arm m_t's realized cost & (eval-only) quality
        c_t = float(C_true_arr[t, m_t])
        q_t = float(Q_true_arr[t, m_t])
        chosen[t] = m_t
        c_real[t] = c_t
        q_real[t] = q_t
        cum_cost += c_t

        c_hat_m = float(C_hat_arr[t, m_t])
        y_raw = float(np.log(max(c_t, 1e-8) / max(c_hat_m, 1e-8)))
        y_r = float(np.clip(y_raw, -clip_y, clip_y))

        log_err_raw[t] = abs(y_raw)
        log_err_cal[t] = abs(float(np.log(max(c_t, 1e-8) / max(c_eff_chosen, 1e-8))))
        dollar_err_cal[t] = abs(c_t - c_eff_chosen)

        # Post-call online updates (ZERO access to Q_true or unselected C_true!)
        if token_calibrator is not None:
            assert in_tok_true is not None and out_tok_true is not None
            assert in_tok_hat is not None and out_tok_hat is not None
            token_calibrator.update(
                t=t,
                m_t=m_t,
                c_t=c_t,
                in_tok_t=float(in_tok_true[t, m_t]),
                out_tok_t=float(out_tok_true[t, m_t]),
                in_tok_hat_m=float(in_tok_hat[t, m_t]),
                out_tok_hat_m=float(out_tok_hat[t, m_t]),
                psi=psi,
            )
        else:
            cal.update(m_t=m_t, psi=psi, y_r=y_r, t=t, mu_norm=mu_norm)

        guard.update(m_t=m_t, c_t=c_t, c_eff_chosen=c_eff_chosen)

        lam, ema_excess = _step_pacer(
            pacer=pacer,
            lam=lam,
            ema_excess=ema_excess,
            c_t=c_t,
            target_b=target_b,
            scale_b=scale_b,
            eta=eta,
            ema_beta=ema_beta,
            total_budget=total_budget,
            cum_cost=cum_cost,
            T=T,
            t=t,
            lam_max=lam_max,
        )

    id_mask = ~stream.is_ood
    ood_mask = stream.is_ood
    mean_c = float(c_real.mean())
    return {
        "mean_quality": float(q_real.mean()),
        "id_quality": float(q_real[id_mask].mean()) if id_mask.any() else float("nan"),
        "ood_quality": float(q_real[ood_mask].mean()) if ood_mask.any() else float("nan"),
        "mean_cost": mean_c,
        "target_b": float(target_b),
        "budget_ratio": float(mean_c / max(target_b, 1e-12)),
        "log_cost_mae_raw": float(log_err_raw.mean()),
        "log_cost_mae_cal": float(log_err_cal.mean()),
        "dollar_mae_cal": float(dollar_err_cal.mean()),
        "hard_cap_fallback_rate": float(forced_fb.mean()),
        "mean_lambda": float(lam_trace.mean()),
        "final_lambda": float(lam_trace[-1]),
        "chosen": chosen,
        "c_real": c_real,
        "q_real": q_real,
    }


def benchmark_step_latency_and_memory(
    runner_fn: Callable[[], Dict[str, object]],
    n_steps: int,
    n_repeats: int = 5,
) -> Dict[str, float]:
    """Two-pass profiler: Pass 1 measures clean CPU time (no tracemalloc); Pass 2 measures peak KB."""
    _ = runner_fn()  # warmup
    times = []
    for _ in range(n_repeats):
        t0 = time.perf_counter()
        _ = runner_fn()
        times.append((time.perf_counter() - t0) * 1000.0 / max(n_steps, 1))

    tracemalloc.start()
    _ = runner_fn()
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    return {
        "ms_per_q_median": float(np.median(times)),
        "ms_per_q_mean": float(np.mean(times)),
        "peak_kb": float(peak / 1024.0),
    }
