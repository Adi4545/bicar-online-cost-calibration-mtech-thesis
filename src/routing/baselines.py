"""Minimal online billing-calibration baselines & clipped-residual BiCaR-Hier variant.

Implements lightweight baselines required to test against BiCaR without complexity bloat:
  - none:                Uncalibrated base pacer control.
  - running_avg_pm:      Per-model cumulative arithmetic mean of clipped log-cost ratios.
  - ewma_pm:             Per-model exponentially weighted moving average (p_m=1 Bounded-Gram).
  - receipt_scalar:      Post-call token-receipt scalar price-multiplier tracker.
  - receipt_io:          Post-call token-receipt 2-parameter (p_in, p_out) rate tracker.
  - bicar_hier_clipped:  Bounded-Gram BiCaR-Hier with 1-line cross-residual clipping to
                         [-clip_y, clip_y], closing Theorem 2's uniform norm bound unconditionally.
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np

from src.routing.policies import StreamBatch

SUPPORTED_MODES = (
    "none",
    "running_avg_pm",
    "ewma_pm",
    "receipt_scalar",
    "receipt_io",
    "bicar_hier_clipped",
)


def _step_pacer(
    pacer: str,
    lam: float,
    ema_excess: float,
    c_t: float,
    target_b: float,
    scale_b: float,
    eta: float,
    ema_beta: float,
    total_budget: float,
    cum_cost: float,
    T: int,
    t: int,
    lam_max: float,
) -> Tuple[float, float]:
    if pacer == "pd_base":
        step = (eta / scale_b) * ((c_t - target_b) / scale_b)
        lam = float(np.clip(lam + step, 0.0, lam_max))
    elif pacer == "ema":
        ema_excess = (1.0 - ema_beta) * ema_excess + ema_beta * ((c_t - target_b) / scale_b)
        step = (eta / scale_b) * ema_excess
        lam = float(np.clip(lam + step, 0.0, lam_max))
    elif pacer == "pathwise":
        b_rem_next = max((total_budget - cum_cost) / max(T - t - 1, 1), 1e-8)
        step = (eta / scale_b) * ((c_t - b_rem_next) / scale_b)
        lam = float(np.clip(lam + step, 0.0, lam_max))
    else:
        raise ValueError(f"Unsupported pacer: {pacer}")
    return lam, ema_excess


def run_calibration_baseline(
    stream: StreamBatch,
    target_b: float,
    cheapest_idx: int,
    prior_c_mean: float,
    lambda_init: float,
    mode: str = "ewma_pm",
    pacer: str = "pd_base",
    eta: float = 0.02,
    ema_beta: float = 0.10,
    gamma_pm: float = 0.95,
    reg_pm: float = 2.0,
    clip_y: float = 3.0,
    clip_corr_lo: float = -2.2,
    clip_corr_hi: float = 2.5,
    enforce_hard_cap: bool = True,
    # Token-receipt inputs (SPROUT / FusionBench counterfactual & rate-shift experiments)
    in_tok_true: Optional[np.ndarray] = None,
    out_tok_true: Optional[np.ndarray] = None,
    p_in_0: Optional[np.ndarray] = None,
    p_out_0: Optional[np.ndarray] = None,
    in_tok_hat: Optional[np.ndarray] = None,
    out_tok_hat: Optional[np.ndarray] = None,
    # Hierarchical BiCaR inputs
    X_ctx: Optional[np.ndarray] = None,
    pm_cols: Tuple[int, ...] = (3,),
    gamma_sh: float = 0.992,
    gamma_m: float = 0.985,
    reg_sh: float = 30.0,
    reg_m: float = 15.0,
    resolve_every: int = 5,
) -> Dict[str, object]:
    """Unified streaming runner for simple calibration baselines and clipped-residual BiCaR."""
    if mode not in SUPPORTED_MODES:
        raise ValueError(f"Unknown mode {mode!r}; expected one of {SUPPORTED_MODES}")

    T, M = stream.Q_true.shape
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

    # Per-model scalar trackers (running_avg_pm & ewma_pm)
    sum_y = np.zeros(M, dtype=np.float64)
    cnt_y = np.zeros(M, dtype=np.float64)
    theta_pm = np.zeros(M, dtype=np.float64)

    # Receipt trackers (receipt_scalar & receipt_io)
    has_receipts = (
        in_tok_true is not None
        and out_tok_true is not None
        and p_in_0 is not None
        and p_out_0 is not None
    )
    if mode in ("receipt_scalar", "receipt_io") and not has_receipts:
        raise ValueError(f"mode={mode!r} requires in_tok_true, out_tok_true, p_in_0, p_out_0")

    p_in_0_arr = np.asarray(p_in_0, dtype=np.float64) if p_in_0 is not None else np.zeros(M)
    p_out_0_arr = np.asarray(p_out_0, dtype=np.float64) if p_out_0 is not None else np.zeros(M)
    r_mult = np.ones(M, dtype=np.float64)
    r_w_sum = np.zeros(M, dtype=np.float64)
    p_in_hat = p_in_0_arr.copy()
    p_out_hat = p_out_0_arr.copy()
    A_io = np.zeros((M, 2, 2), dtype=np.float64)
    b_io = np.zeros((M, 2), dtype=np.float64)
    # Weak ridge prior centered at baseline tariff p_0 so underdetermined 2x2 collapses cleanly to p_0
    reg_io = 1e-4

    # BiCaR-Hier-Clipped state
    use_bicar = mode == "bicar_hier_clipped"
    w_sh = np.zeros(1, dtype=np.float64)
    w_m = np.zeros((M, 1), dtype=np.float64)
    w_sh_norm = np.zeros(T, dtype=np.float64)
    w_m_norm = np.zeros(T, dtype=np.float64)
    if use_bicar:
        if X_ctx is None:
            raise ValueError("mode='bicar_hier_clipped' requires X_ctx")
        X_ctx_arr = np.asarray(X_ctx, dtype=np.float64)
        d = X_ctx_arr.shape[1]
        p_sh = d + 1
        Psi = np.empty((T, p_sh), dtype=np.float64)
        Psi[:, 0] = 1.0
        Psi[:, 1:] = X_ctx_arr
        pm = 1 + len(pm_cols)
        Psi_m = np.empty((T, pm), dtype=np.float64)
        Psi_m[:, 0] = 1.0
        for k, col_idx in enumerate(pm_cols, start=1):
            Psi_m[:, k] = X_ctx_arr[:, col_idx] if col_idx < d else 0.0

        A_sh = np.zeros((p_sh, p_sh), dtype=np.float64)
        b_sh = np.zeros(p_sh, dtype=np.float64)
        I_sh = reg_sh * np.eye(p_sh, dtype=np.float64)
        w_sh = np.zeros(p_sh, dtype=np.float64)

        A_m = np.zeros((M, pm, pm), dtype=np.float64)
        b_m = np.zeros((M, pm), dtype=np.float64)
        I_m = reg_m * np.eye(pm, dtype=np.float64)
        w_m = np.zeros((M, pm), dtype=np.float64)

    chosen = np.zeros(T, dtype=np.int64)
    q_real = np.zeros(T, dtype=np.float64)
    c_real = np.zeros(T, dtype=np.float64)
    lam_trace = np.zeros(T, dtype=np.float64)
    forced_fb = np.zeros(T, dtype=bool)
    log_err_raw = np.zeros(T, dtype=np.float64)
    log_err_cal = np.zeros(T, dtype=np.float64)

    for t in range(T):
        lam_trace[t] = lam
        if use_bicar:
            w_sh_norm[t] = float(np.linalg.norm(w_sh))
            w_m_norm[t] = float(np.linalg.norm(w_m, axis=1).max())
            psi = Psi[t]
            psi_m = Psi_m[t]

        rem_budget = total_budget - cum_cost
        rem_steps = T - t

        if enforce_hard_cap and rem_budget <= (rem_steps - 1) * c_fallback + 0.5 * c_fallback:
            m_t = cheapest_idx
            forced_fb[t] = True
            c_eff_chosen = float(C_hat_arr[t, cheapest_idx])
        else:
            if mode == "none":
                c_eff = C_hat_arr[t]
            elif mode in ("running_avg_pm", "ewma_pm"):
                c_eff = C_hat_arr[t] * np.exp(np.clip(theta_pm, clip_corr_lo, clip_corr_hi))
            elif mode == "receipt_scalar":
                c_eff = C_hat_arr[t] * r_mult
            elif mode == "receipt_io":
                if in_tok_hat is not None and out_tok_hat is not None:
                    base_bill = np.maximum(
                        (in_tok_hat[t] * p_in_0_arr + out_tok_hat[t] * p_out_0_arr) / 1_000_000.0,
                        1e-9,
                    )
                    new_bill = np.maximum(
                        (in_tok_hat[t] * p_in_hat + out_tok_hat[t] * p_out_hat) / 1_000_000.0,
                        1e-9,
                    )
                    c_eff = C_hat_arr[t] * (new_bill / base_bill)
                else:
                    c_eff = C_hat_arr[t] * (0.5 * (p_in_hat / np.maximum(p_in_0_arr, 1e-9)) + 0.5 * (p_out_hat / np.maximum(p_out_0_arr, 1e-9)))
            else:
                sh_corr = float(psi @ w_sh)
                mod_corr = w_m @ psi_m
                tot_corr = np.clip(sh_corr + mod_corr, clip_corr_lo, clip_corr_hi)
                c_eff = C_hat_arr[t] * np.exp(tot_corr)

            if pacer == "pathwise":
                b_rem = max(rem_budget / max(rem_steps, 1), 1e-8)
                lam_eff = float(np.clip(lam * ((target_b / b_rem) ** 1.5), 0.0, lam_max))
                scores = Q_hat_arr[t] - lam_eff * c_eff
            else:
                scores = Q_hat_arr[t] - lam * c_eff

            if enforce_hard_cap:
                max_aff = max(rem_budget - (rem_steps - 1) * c_fallback, c_fallback)
                aff = c_eff <= max_aff * 1.15
                if aff.any():
                    scores = np.where(aff, scores, -1e18)

            m_t = int(np.argmax(scores))
            c_eff_chosen = float(c_eff[m_t])

        c_t = float(C_true_arr[t, m_t])
        q_t = float(Q_true_arr[t, m_t])
        chosen[t] = m_t
        c_real[t] = c_t
        q_real[t] = q_t
        cum_cost += c_t

        y_raw = float(np.log(max(c_t, 1e-8) / max(C_hat_arr[t, m_t], 1e-8)))
        y_r = float(np.clip(y_raw, -clip_y, clip_y))
        log_err_raw[t] = abs(y_raw)
        log_err_cal[t] = abs(float(np.log(max(c_t, 1e-8) / max(c_eff_chosen, 1e-8))))

        if mode == "running_avg_pm":
            cnt_y[m_t] += 1.0
            sum_y[m_t] += y_r
            theta_pm[m_t] = sum_y[m_t] / cnt_y[m_t]
        elif mode == "ewma_pm":
            cnt_y[m_t] = gamma_pm * cnt_y[m_t] + 1.0
            sum_y[m_t] = gamma_pm * sum_y[m_t] + y_r
            theta_pm[m_t] = sum_y[m_t] / (cnt_y[m_t] + reg_pm)
        elif mode == "receipt_scalar":
            assert in_tok_true is not None and out_tok_true is not None
            b0_t = float((in_tok_true[t, m_t] * p_in_0_arr[m_t] + out_tok_true[t, m_t] * p_out_0_arr[m_t]) / 1_000_000.0)
            kappa_t = float(np.clip(c_t / max(b0_t, 1e-9), 0.05, 20.0))
            # Fast EWMA on exact receipt price ratio (0.60 retention adapts in 2-3 hits per arm)
            g_rc = 0.60
            r_w_sum[m_t] = g_rc * r_w_sum[m_t] + 1.0
            alpha_rc = 1.0 / max(r_w_sum[m_t], 1.0)
            r_mult[m_t] = (1.0 - alpha_rc) * r_mult[m_t] + alpha_rc * kappa_t
        elif mode == "receipt_io":
            assert in_tok_true is not None and out_tok_true is not None
            g_io = 0.70
            x_tok = np.array([in_tok_true[t, m_t] / 1000.0, out_tok_true[t, m_t] / 1000.0], dtype=np.float64)
            bill_k = c_t * 1000.0  # since (in/1e3)*p_in + (out/1e3)*p_out = bill_usd * 1e3
            p0_vec = np.array([max(p_in_0_arr[m_t], 1e-6), max(p_out_0_arr[m_t], 1e-6)], dtype=np.float64)
            A_io[m_t] = g_io * A_io[m_t] + np.outer(x_tok, x_tok)
            b_io[m_t] = g_io * b_io[m_t] + x_tok * bill_k
            # Solve (A + reg*diag(1/p0^2)) (p - p0) = b - A p0
            P_prior = np.diag(reg_io / np.maximum(p0_vec ** 2, 1e-6))
            delta_p = np.linalg.solve(A_io[m_t] + P_prior, b_io[m_t] - A_io[m_t] @ p0_vec)
            p_upd = np.clip(p0_vec + delta_p, 0.05 * p0_vec, 20.0 * p0_vec)
            p_in_hat[m_t], p_out_hat[m_t] = float(p_upd[0]), float(p_upd[1])
        elif use_bicar:
            # 1-line cross-residual clipping guarantees |target_sh|, |rem_y| <= clip_y unconditionally
            target_sh = float(np.clip(y_r - float(w_m[m_t] @ psi_m), -clip_y, clip_y))
            A_sh *= gamma_sh
            A_sh += np.outer(psi, psi)
            b_sh *= gamma_sh
            b_sh += target_sh * psi
            if (t + 1) % resolve_every == 0 or t < 20:
                w_sh = np.linalg.solve(A_sh + I_sh, b_sh)

            rem_y = float(np.clip(y_r - float(psi @ w_sh), -clip_y, clip_y))
            Am = A_m[m_t]
            bm = b_m[m_t]
            Am *= gamma_m
            bm *= gamma_m
            if pm == 2:
                v0, v1 = psi_m[0], psi_m[1]
                Am[0, 0] += v0 * v0
                Am[0, 1] += v0 * v1
                Am[1, 0] += v1 * v0
                Am[1, 1] += v1 * v1
                bm[0] += rem_y * v0
                bm[1] += rem_y * v1
                a00 = Am[0, 0] + reg_m
                a01 = Am[0, 1]
                a11 = Am[1, 1] + reg_m
                inv_det = 1.0 / (a00 * a11 - a01 * a01)
                w_m[m_t, 0] = (a11 * bm[0] - a01 * bm[1]) * inv_det
                w_m[m_t, 1] = (-a01 * bm[0] + a00 * bm[1]) * inv_det
            else:
                Am += np.outer(psi_m, psi_m)
                bm += rem_y * psi_m
                w_m[m_t] = np.linalg.solve(Am + I_m, bm)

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
    q_mean = float(q_real.mean())
    c_mean = float(c_real.mean())
    return {
        "mean_quality": q_mean,
        "id_quality": float(q_real[id_mask].mean()) if id_mask.any() else float("nan"),
        "ood_quality": float(q_real[ood_mask].mean()) if ood_mask.any() else float("nan"),
        "mean_cost": c_mean,
        "id_cost": float(c_real[id_mask].mean()) if id_mask.any() else float("nan"),
        "ood_cost": float(c_real[ood_mask].mean()) if ood_mask.any() else float("nan"),
        "target_b": float(target_b),
        "budget_ratio": float(c_mean / max(target_b, 1e-12)),
        "budget_violation_pct": float(max(0.0, (c_mean - target_b) / max(target_b, 1e-12)) * 100.0),
        "hard_cap_fallback_rate": float(forced_fb.mean()),
        "mean_lambda": float(lam_trace.mean()),
        "max_lambda": float(lam_trace.max()),
        "log_cost_mae_raw_post_warmup": float(log_err_raw[T // 5 :].mean()),
        "log_cost_mae_cal_post_warmup": float(log_err_cal[T // 5 :].mean()),
        "max_w_sh_norm": float(w_sh_norm.max()),
        "max_w_m_norm": float(w_m_norm.max()),
        "chosen": chosen,
        "lam_trace": lam_trace,
        "c_realized": c_real,
        "q_realized": q_real,
    }
