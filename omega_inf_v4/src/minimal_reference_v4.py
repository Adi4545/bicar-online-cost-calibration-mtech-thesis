"""Minimal standalone educational reference implementation (~210 lines) for omega_inf_v4.

Covers from scratch: Prompt interface, train-only Ridge Q/C predictors, routing score,
horizon/damped controllers (frozen dev constants: c=0.08, fixed=0.002, anytime=0.12/50),
optional EWMA/SignRun/BiCaR cost calibration, optional TrainP99, optional n/(n+k)
disjoint probe adapter (frozen k*=5.0), and matched-spend Pareto + dollar savings metrics.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple
import numpy as np


@dataclass
class PromptStreamRef:
    """Minimal prompt-routing episode container."""
    Q_hat: np.ndarray
    C_hat: np.ndarray
    Q_true: np.ndarray
    C_true: np.ndarray
    indices: Optional[np.ndarray] = None


def fit_train_only_qc_ridge(
    X_train: np.ndarray, Q_train: np.ndarray, C_train: np.ndarray, X_eval: np.ndarray,
    alpha_q: float = 3.0, alpha_c: float = 3.0, eps: float = 1e-7,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Closed-form train-only Ridge Q and log-C predictors (never touches eval/target labels)."""
    Xtr = np.column_stack([np.ones(len(X_train)), np.asarray(X_train, dtype=np.float64)])
    Xev = np.column_stack([np.ones(len(X_eval)), np.asarray(X_eval, dtype=np.float64)])
    p = Xtr.shape[1]
    reg_eye = np.diag([0.0] + [1.0] * (p - 1))
    Wq = np.linalg.solve(Xtr.T @ Xtr + alpha_q * reg_eye, Xtr.T @ Q_train)
    logC = np.log(np.maximum(C_train, 0.0) + eps)
    Wc = np.linalg.solve(Xtr.T @ Xtr + alpha_c * reg_eye, Xtr.T @ logC)
    q_hat = np.clip(Xev @ Wq, 0.0, 1.0)
    c_hat = np.maximum(np.exp(np.clip(Xev @ Wc, -20.0, 10.0)) - eps, 1e-8)
    return q_hat, c_hat, np.mean(C_train, axis=0)


def fit_train_p99(C_true_tr: np.ndarray, C_hat_tr: np.ndarray, q: float = 0.99) -> float:
    """Train-only global upper-quantile cost multiplier guard."""
    ratios = np.maximum(C_true_tr, 1e-8) / np.maximum(C_hat_tr, 1e-8)
    return float(np.clip(np.quantile(ratios, q), 1.0, 10.0))


def fit_probe_adapter_ref(
    Q_probe_true: np.ndarray, Q_probe_hat: np.ndarray, C_probe_true: np.ndarray,
    k: float = 5.0, method: str = "shrunk_residual", c_ann: float = 0.0,
    probe_indices: Optional[Sequence[int]] = None, eval_indices: Optional[Sequence[int]] = None,
) -> Tuple[np.ndarray, float]:
    """Few-shot labelled domain probe adapter with n/(n+k) shrinkage and disjointness check."""
    if probe_indices is not None and eval_indices is not None:
        overlap = set(np.asarray(probe_indices).tolist()) & set(np.asarray(eval_indices).tolist())
        if overlap:
            raise ValueError(f"Probe/eval overlap forbidden: {len(overlap)} shared indices.")
    n, M = Q_probe_true.shape
    if n == 0 or method == "no_adapt":
        return np.zeros(M, dtype=np.float64), 0.0
    probe_cost = float(np.sum(C_probe_true) + n * M * max(float(c_ann), 0.0))
    if method == "direct_probe_mean":
        return np.mean(Q_probe_true, axis=0), probe_cost
    w = 1.0 if (method == "unshrunk_residual" or k == 0.0) else float(n) / float(n + max(k, 0.0))
    return w * np.mean(Q_probe_true - Q_probe_hat, axis=0), probe_cost


def _eta_at_step(controller: str, t: int, T: int, eta: Optional[float], c_h: Optional[float], t0: float) -> float:
    if controller in ("pd_base", "pathwise"):
        return float(0.02 if eta is None else eta)
    if controller == "pd_damped":
        return float(0.005 if eta is None else eta)
    if controller == "pd_fixed_tuned":
        return float(0.002 if eta is None else eta)
    if controller == "horizon_sqrt":
        return float(0.08 if c_h is None else c_h) / float(np.sqrt(max(T, 1)))
    if controller == "anytime_decay":
        return float(0.12 if c_h is None else c_h) / float(np.sqrt(float(t) + max(t0, 1.0)))
    if controller == "mirror_exp":
        return float(0.05 if eta is None else eta)
    raise ValueError(f"Unsupported controller: {controller!r}")


def run_reference_v4(
    stream: PromptStreamRef, X_ctx: np.ndarray, target_b: float, cheapest_idx: int,
    prior_c_fallback: float, lambda_init: float, cost_mode: str = "EWMA-PM",
    controller: str = "horizon_sqrt", eta: Optional[float] = None, c_horizon: Optional[float] = None,
    t0: float = 50.0, k_run: int = 4, guard_mult: Optional[np.ndarray | float] = None,
    probe_delta_q: Optional[np.ndarray] = None, probe_method: str = "shrunk_residual",
    probe_cost_usd: float = 0.0, enforce_reserve_guard: bool = True,
) -> Dict[str, object]:
    """Standalone causal router matching consolidated_router bit-for-bit."""
    if cost_mode not in ("None", "PD-Base", "EWMA-PM", "SignRun-EWMA", "BiCaR-Shared"):
        raise ValueError(f"Unsupported cost_mode: {cost_mode!r}")
    Q_hat, C_hat, Q_true, C_true = stream.Q_hat, stream.C_hat, stream.Q_true, stream.C_true
    T, M = Q_hat.shape
    Psi = np.column_stack([np.ones(T, dtype=np.float64), np.asarray(X_ctx, dtype=np.float64)])
    p = Psi.shape[1]
    scale_b = max(float(target_b), 1e-6)
    lam_max, lam_fl = 100.0 / scale_b, 1e-4 / scale_b
    lam = float(np.clip(max(float(lambda_init), lam_fl), lam_fl, lam_max)) if controller == "mirror_exp" else float(np.clip(float(lambda_init), 0.0, lam_max))
    total_budget, cum_cost = float(target_b * T), 0.0
    c_fb = float(prior_c_fallback) if float(prior_c_fallback) > 0.0 else float(np.mean(C_hat[:, cheapest_idx]))

    cnt, s_y, theta = np.zeros(M), np.zeros(M), np.zeros(M)
    r_sign, r_cnt = np.zeros(M, dtype=np.int64), np.zeros(M, dtype=np.int64)
    A_sh, b_sh, w_sh, I_sh = np.zeros((p, p)), np.zeros(p), np.zeros(p), np.eye(p) * 30.0
    g_mult = np.ones(M) if guard_mult is None else np.clip(np.broadcast_to(np.asarray(guard_mult, dtype=np.float64), (M,)), 1.0, 10.0)
    if probe_delta_q is None:
        Q_eff_all = Q_hat
    elif probe_method == "direct_probe_mean":
        Q_eff_all = np.broadcast_to(np.asarray(probe_delta_q, dtype=np.float64)[None, :], (T, M))
    else:
        Q_eff_all = Q_hat + np.asarray(probe_delta_q, dtype=np.float64)[None, :]

    chosen, c_real, q_real, lam_trace = np.empty(T, dtype=np.int64), np.empty(T), np.empty(T), np.empty(T)
    for t in range(T):
        lam_trace[t] = lam
        rem_steps, rem_budget = T - t, total_budget - cum_cost
        psi = Psi[t]
        if cost_mode in ("None", "PD-Base"):
            d_c = np.zeros(M)
        elif cost_mode == "BiCaR-Shared":
            d_c = np.full(M, float(np.clip(float(psi @ w_sh), -2.2, 2.5)))
        else:
            d_c = np.clip(theta, -2.2, 2.5)
        c_eff, q_eff = C_hat[t] * np.exp(d_c), Q_eff_all[t]

        if enforce_reserve_guard and rem_budget <= (rem_steps - 1) * c_fb + 0.5 * c_fb:
            m_t = int(cheapest_idx)
        else:
            lam_eff = float(np.clip(lam * ((float(target_b) / max(rem_budget / max(rem_steps, 1), 1e-8)) ** 1.5), 0.0, lam_max)) if controller == "pathwise" else lam
            scores = q_eff - lam_eff * c_eff
            if enforce_reserve_guard:
                max_aff = max(rem_budget - (rem_steps - 1) * c_fb, c_fb)
                aff = (c_eff * g_mult) <= max_aff * 1.15
                scores = np.where(aff, scores, -1e18) if aff.any() else scores
            m_t = int(np.argmax(scores))

        c_t, q_t = float(C_true[t, m_t]), float(Q_true[t, m_t])
        chosen[t], c_real[t], q_real[t] = m_t, c_t, q_t
        cum_cost += c_t
        y_r = float(np.clip(np.log(max(c_t, 1e-8) / max(float(C_hat[t, m_t]), 1e-8)), -3.0, 3.0))

        if cost_mode == "EWMA-PM":
            cnt[m_t] = 0.95 * cnt[m_t] + 1.0
            s_y[m_t] = 0.95 * s_y[m_t] + y_r
            theta[m_t] = s_y[m_t] / (cnt[m_t] + 2.0)
        elif cost_mode == "SignRun-EWMA":
            e = y_r - float(theta[m_t])
            if abs(e) <= 0.25:
                r_cnt[m_t] = 0
            else:
                sgn = 1 if e > 0.0 else -1
                r_cnt[m_t] = r_cnt[m_t] + 1 if sgn == r_sign[m_t] else 1
                r_sign[m_t] = sgn
                if r_cnt[m_t] >= k_run:
                    cnt[m_t] *= 0.25
                    s_y[m_t] *= 0.25
                    r_cnt[m_t] = 0
            cnt[m_t] = 0.95 * cnt[m_t] + 1.0
            s_y[m_t] = 0.95 * s_y[m_t] + y_r
            theta[m_t] = s_y[m_t] / (cnt[m_t] + 2.0)
        elif cost_mode == "BiCaR-Shared":
            A_sh = 0.992 * A_sh + np.outer(psi, psi)
            b_sh = 0.992 * b_sh + y_r * psi
            if (t + 1) % 5 == 0 or t < 20:
                w_sh = np.linalg.solve(A_sh + I_sh, b_sh)

        eta_t = _eta_at_step(controller, t, T, eta, c_horizon, t0)
        if controller == "mirror_exp":
            diff = (c_t - target_b) / scale_b
            lam = float(np.clip(max(lam, lam_fl) * np.exp(eta_t * float(np.clip(diff, -5.0, 5.0))), lam_fl, lam_max))
        elif controller == "pathwise":
            b_next = max((total_budget - cum_cost) / max(T - t - 1, 1), 1e-8)
            lam = float(np.clip(lam + (eta_t / scale_b) * ((c_t - b_next) / scale_b), 0.0, lam_max))
        else:
            lam = float(np.clip(lam + (eta_t / scale_b) * ((c_t - target_b) / scale_b), 0.0, lam_max))

    mean_c = float(c_real.mean())
    net_c = mean_c + float(probe_cost_usd) / max(T, 1)
    return {
        "chosen": chosen, "c_real": c_real, "q_real": q_real, "lam_trace": lam_trace,
        "mean_quality": float(q_real.mean()), "mean_cost": mean_c, "net_mean_cost": net_c,
        "budget_ratio": float(mean_c / max(target_b, 1e-12)),
        "net_budget_ratio": float(net_c / max(target_b, 1e-12)), "std_lambda": float(np.std(lam_trace)),
    }


def matched_pareto_and_dollar_metrics(
    spend_cand: np.ndarray, q_cand: np.ndarray, spend_ref: np.ndarray, q_ref: np.ndarray, n_grid: int = 200,
) -> Dict[str, float]:
    """Compute matched-spend Pareto delta (pp) and matched-quality dollar/% cost savings."""
    oc, or_ = np.argsort(spend_cand), np.argsort(spend_ref)
    sc, qc, sr, qr = spend_cand[oc], q_cand[oc], spend_ref[or_], q_ref[or_]
    lo_s, hi_s = max(float(sc[0]), float(sr[0])), min(float(sc[-1]), float(sr[-1]))
    pareto_pp = float(np.mean(np.interp(np.linspace(lo_s, hi_s, 50), sc, qc) - np.interp(np.linspace(lo_s, hi_s, 50), sr, qr)) * 100.0) if hi_s > lo_s + 1e-12 else float("nan")

    def _hull(c: np.ndarray, q: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        idx = np.lexsort((-q, c))
        cs, qs = c[idx], np.maximum.accumulate(q[idx])
        uq, inv = np.unique(qs, return_inverse=True)
        return np.array([cs[inv == j].min() for j in range(len(uq))]), uq

    c1, q1 = _hull(np.asarray(spend_cand, dtype=np.float64), np.asarray(q_cand, dtype=np.float64))
    c2, q2 = _hull(np.asarray(spend_ref, dtype=np.float64), np.asarray(q_ref, dtype=np.float64))
    lo_q, hi_q = max(float(q1[0]), float(q2[0])), min(float(q1[-1]), float(q2[-1]))
    if len(q1) < 2 or len(q2) < 2 or hi_q <= lo_q + 1e-9:
        return {"pareto_dq_pp": pareto_pp, "pct_cost_saved": float("nan"), "usd_saved_per_1k": float("nan")}
    grid = np.linspace(lo_q, hi_q, int(n_grid))
    mc, mr = float(np.mean(np.interp(grid, q1, c1))), float(np.mean(np.interp(grid, q2, c2)))
    return {"pareto_dq_pp": pareto_pp, "pct_cost_saved": float(100.0 * (mr - mc) / max(mr, 1e-12)), "usd_saved_per_1k": float(1000.0 * (mr - mc))}
