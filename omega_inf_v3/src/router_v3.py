"""Unified streaming router for omega_inf_v3 with strict 0%-label and sparse-label isolation."""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np

from src.routing.policies import StreamBatch
from omega_inf_v2.src.calibrators_alt import BaseOnlineCalibrator, build_calibrator
from omega_inf_v2.src.risk_control import BaseRiskGuard, IdentityRiskGuard

from omega_inf_v3.src.mechanisms_v3 import (
    LengthResidQCal,
    SparseDelayedQCal,
    apply_convex_cost_bias,
    step_controller_v3,
)


def run_v3_policy(
    stream: StreamBatch,
    X_ctx: np.ndarray,
    target_b: float,
    cheapest_idx: int,
    prior_c_mean: np.ndarray | float,
    lambda_init: float,
    cost_calibrator: Optional[BaseOnlineCalibrator] = None,
    cost_calibrator_name: str = "EWMA-PM",
    controller: str = "pd_base",
    eta: float = 0.02,
    lam_floor: Optional[float] = None,
    convex_beta: float = 0.0,
    risk_guard: Optional[BaseRiskGuard] = None,
    label_free_q_cal: Optional[LengthResidQCal] = None,
    sparse_q_cal: Optional[SparseDelayedQCal] = None,
    allow_sparse_labels: bool = False,
    out_tok_true: Optional[np.ndarray] = None,
    out_tok_hat: Optional[np.ndarray] = None,
    enforce_reserve_guard: bool = True,
    clip_y: float = 3.0,
) -> Dict[str, object]:
    """Execute one causal online routing episode with explicit sparse-label firewall."""
    if sparse_q_cal is not None and not allow_sparse_labels:
        raise ValueError("Firewall violation: sparse_q_cal passed with allow_sparse_labels=False.")

    T, M = stream.Q_true.shape
    X_arr = np.asarray(X_ctx, dtype=np.float64)
    p_dim = X_arr.shape[1] + 1
    Psi = np.empty((T, p_dim), dtype=np.float64)
    Psi[:, 0] = 1.0
    Psi[:, 1:] = X_arr

    cal = (
        cost_calibrator
        if cost_calibrator is not None
        else build_calibrator(cost_calibrator_name, n_models=M, p_dim=p_dim)
    )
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
    lam_fl = float(lam_floor) if lam_floor is not None else (1e-4 / scale_b)
    if controller == "mirror_exp":
        lam = float(np.clip(max(float(lambda_init), lam_fl), lam_fl, lam_max))
    else:
        lam = float(np.clip(float(lambda_init), 0.0, lam_max))
    cum_cost = 0.0

    hat_log_out_arr = np.log1p(np.maximum(out_tok_hat, 0.0)) if out_tok_hat is not None else None

    chosen = np.empty(T, dtype=np.int64)
    q_real = np.empty(T, dtype=np.float64)
    c_real = np.empty(T, dtype=np.float64)
    lam_trace = np.empty(T, dtype=np.float64)
    forced_fb = np.zeros(T, dtype=bool)
    log_err_raw = np.empty(T, dtype=np.float64)
    log_err_cal = np.empty(T, dtype=np.float64)
    q_err_cal = np.empty(T, dtype=np.float64)

    for t in range(T):
        if sparse_q_cal is not None:
            sparse_q_cal.reveal_before_step(t)

        lam_trace[t] = lam
        rem_steps = T - t
        rem_budget = total_budget - cum_cost
        psi = Psi[t]

        delta_pred = cal.predict_log_corr(psi)
        c_eff = C_hat_arr[t] * np.exp(delta_pred)
        c_score = apply_convex_cost_bias(c_eff, target_b=target_b, beta=convex_beta)

        q_eff = Q_hat_arr[t].copy()
        if label_free_q_cal is not None:
            q_eff = q_eff + label_free_q_cal.predict_delta_q()
        if sparse_q_cal is not None:
            q_eff = q_eff + sparse_q_cal.predict_delta_q()

        if enforce_reserve_guard and rem_budget <= (rem_steps - 1) * c_fallback + 0.5 * c_fallback:
            m_t = int(cheapest_idx)
            forced_fb[t] = True
            c_eff_chosen = float(c_eff[m_t])
            mu_norm = 1.0
        else:
            scores = q_eff - lam * c_score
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

        # Realized post-selection observations (selected arm m_t ONLY)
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
        q_err_cal[t] = abs(q_t - float(q_eff[m_t]))

        cal.update(m_t=m_t, psi=psi, y_r=y_r, t=t, mu_norm=mu_norm)
        guard.update(m_t=m_t, c_t=c_t, c_eff_chosen=c_eff_chosen)

        out_t = float(out_tok_true[t, m_t]) if out_tok_true is not None else None
        hat_l_t = float(hat_log_out_arr[t, m_t]) if hat_log_out_arr is not None else None

        if label_free_q_cal is not None:
            assert out_t is not None and hat_l_t is not None
            label_free_q_cal.update(m_t=m_t, out_tok_t=out_t, hat_log_out_t=hat_l_t, t=t)

        if sparse_q_cal is not None:
            sparse_q_cal.record_observation(
                t=t,
                m_t=m_t,
                q_true_t=q_t,
                q_hat_t=float(Q_hat_arr[t, m_t]),
                out_tok_t=out_t,
                hat_log_out_t=hat_l_t,
            )

        lam = step_controller_v3(
            controller=controller,
            lam=lam,
            c_t=c_t,
            target_b=target_b,
            scale_b=scale_b,
            eta=eta,
            lam_max=lam_max,
            lam_floor=lam_fl,
        )

    id_mask = ~stream.is_ood
    ood_mask = stream.is_ood
    mean_c = float(c_real.mean())
    labels_used = int(sparse_q_cal.labels_requested) if sparse_q_cal is not None else 0
    return {
        "mean_quality": float(q_real.mean()),
        "id_quality": float(q_real[id_mask].mean()) if id_mask.any() else float("nan"),
        "ood_quality": float(q_real[ood_mask].mean()) if ood_mask.any() else float("nan"),
        "mean_cost": mean_c,
        "target_b": float(target_b),
        "budget_ratio": float(mean_c / max(target_b, 1e-12)),
        "log_cost_mae_raw": float(log_err_raw.mean()),
        "log_cost_mae_cal": float(log_err_cal.mean()),
        "q_mae_cal": float(q_err_cal.mean()),
        "hard_cap_fallback_rate": float(forced_fb.mean()),
        "std_lambda": float(np.std(lam_trace)),
        "mean_lambda": float(lam_trace.mean()),
        "final_lambda": float(lam_trace[-1]),
        "labels_used": labels_used,
        "label_rate_realized": float(labels_used / max(T, 1)),
        "chosen": chosen,
        "c_real": c_real,
        "q_real": q_real,
    }
