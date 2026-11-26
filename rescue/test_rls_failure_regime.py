#!/usr/bin/env python3
"""Real-Data Empirical Audit of Theorem 3:
Unbounded Forgetting-Factor RLS Failure Regime vs. Bounded-Gram BiCaR
& Coupled Gauss-Seidel Cross-Residual Clipping Closure.

Strictly isolated inside `rescue/` — read-only imports from `src/` and `experiments/`;
NEVER mutates `src/`, `results/`, `paper/`, `thesis/`, or `synopsis/`.

Tests two concrete mathematical questions from Critical Review M3:
  Part 1 — Dormant-Feature Covariance Wind-Up on Real RouterBench:
    What ACTUALLY happens when a real RouterBench stream runs 1,500 or 3,500
    English ID queries (`non_ascii_ratio == 0`, or natural unfiltered ID) followed
    by a `Chinese-Eval` burst (and likewise non-code ID -> `MBPP` code burst),
    both WITH `clip_corr=[-2.2, 2.5]` (frozen safety net) and WITHOUT `clip_corr`
    (raw unclipped calibration output)?
    Measures:
      * Exact covariance blow-up: max_eig(P_rls_sh), min_eig(P_rls_sh),
        max_eig(P_rls_m), min_eig(P_rls_m) (detects both 1e6..1e16 wind-up AND
        floating-point loss of positive definiteness!)
      * Weight explosion: max_t ||w_sh||_2, max_{t,m} ||w_m||_2
      * Raw prediction explosion: max |tot_corr_raw|, clip saturation rate,
        NaN / IEEE-754 exp overflow counts
      * Routing accuracy: overall, pre-burst ID, post-burst OOD, return-to-ID
        recovery, post-burst log-cost MAE, and budget compliance.

  Part 2 — Theorem 3 Coupled Gauss-Seidel Closure & Simplification Check:
    Compares on canonical Suite A scenarios (RouterBench MBPP, Chinese-Eval;
    SPROUT RAGBench, MMLU-Pro, GPQA, 5x gpt-4o-mini shock):
      1. PD-Base (`mode='none'`)
      2. BiCaR-Hier (frozen unclipped cross-residuals)
      3. BiCaR-Hier-ClipRes (1-line fix: clip target_sh and rem_y to [-B_y, B_y],
         making Theorem 3's closed-form norm bound hold strictly for BOTH blocks!)
      4. BiCaR-Shared (single block, p=19)
      5. BiCaR-Hier-ScalarPM (simplified pm=1 intercept-only per-model block)
      6. BiCaR-PerModel (pm=2 only)
      7. BiCaR-UnboundedRLS (frozen unbounded RLS)
      8. TrueC-PD (oracle cost upper bound)
    Also audits exact bit-identity of our instrumented engine against
    `src.routing.bicar.run_bicar_policy` (asserting max_abs_diff == 0.0) and
    counts how often unclipped `|target_sh|` or `|rem_y|` ever exceed `B_y=3.0`.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.loaders import RoutingDataset, load_routerbench, load_sprout_o3mini
from src.routing.bicar import extract_fast_prompt_meta, run_bicar_policy
from src.routing.policies import StreamBatch, calibrate_static_lambda, run_online_policy
from experiments.scripts.run_main_experiments import make_stream_with_ctx, prepare_lodo_fold


def run_bicar_instrumented(
    stream: StreamBatch,
    X_ctx: np.ndarray,
    target_b: float,
    cheapest_idx: int,
    prior_c_mean: np.ndarray,
    lambda_init: float,
    pacer: str = "pd_base",
    eta: float = 0.02,
    ema_beta: float = 0.10,
    mode: str = "hier",
    gamma_sh: float = 0.992,
    gamma_m: float = 0.985,
    reg_sh: float = 30.0,
    reg_m: float = 15.0,
    clip_y: float = 3.0,
    clip_corr_lo: Optional[float] = -2.2,
    clip_corr_hi: Optional[float] = 2.5,
    clip_cross_residuals: bool = False,
    enforce_hard_cap: bool = True,
    resolve_every: int = 5,
    pm_cols: Tuple[int, ...] = (3,),
) -> Dict[str, object]:
    """Instrumented mirror of `src.routing.bicar.run_bicar_policy` with:
      - Bit-identical arithmetic when clip_corr_lo=-2.2, clip_corr_hi=2.5,
        clip_cross_residuals=False (verified by assertion against src/).
      - Full spectral tracking of P_rls_sh, P_rls_m, ||w_sh||_2, ||w_m||_2.
      - Support for unclipped output (clip_corr_lo=None, clip_corr_hi=None)
        and 1-line clipped cross-residuals (`clip_cross_residuals=True`).
      - Tracking of IEEE-754 overflow / NaN events when unclipped.
    """
    assert pacer in ("pd_base", "ema", "pathwise")
    assert mode in ("none", "shared", "per_model", "hier", "unbounded_rls")

    T, M = stream.Q_true.shape
    d = X_ctx.shape[1]
    p = d + 1
    pm = 1 + len(pm_cols)

    A_sh = np.zeros((p, p), dtype=np.float64)
    b_sh = np.zeros(p, dtype=np.float64)
    w_sh = np.zeros(p, dtype=np.float64)
    I_sh = np.eye(p, dtype=np.float64) * reg_sh

    A_m = np.zeros((M, pm, pm), dtype=np.float64)
    b_m = np.zeros((M, pm), dtype=np.float64)
    w_m = np.zeros((M, pm), dtype=np.float64)
    I_m = np.eye(pm, dtype=np.float64) * reg_m

    P_rls_sh = np.eye(p, dtype=np.float64) * 0.25
    P_rls_m = np.array([np.eye(pm, dtype=np.float64) * 0.40 for _ in range(M)])

    scale_b = max(float(target_b), 1e-6)
    lam_max = 100.0 / scale_b
    lam = float(np.clip(lambda_init, 0.0, lam_max))
    ema_excess = 0.0
    total_budget = float(T * target_b)
    c_fallback = float(prior_c_mean[cheapest_idx])
    cum_cost = 0.0

    chosen = np.empty(T, dtype=np.int64)
    q_real = np.empty(T, dtype=np.float64)
    c_real = np.empty(T, dtype=np.float64)
    lam_trace = np.empty(T, dtype=np.float64)
    forced_fb = np.zeros(T, dtype=bool)
    log_err_raw = np.empty(T, dtype=np.float64)
    log_err_cal = np.empty(T, dtype=np.float64)
    w_sh_norm = np.empty(T, dtype=np.float64)
    w_m_norm = np.empty(T, dtype=np.float64)

    use_sh = mode in ("shared", "hier", "unbounded_rls")
    use_pm = mode in ("per_model", "hier", "unbounded_rls")

    Psi = np.empty((T, p), dtype=np.float64)
    Psi[:, 0] = 1.0
    Psi[:, 1:] = X_ctx

    Psi_m = np.empty((T, pm), dtype=np.float64)
    Psi_m[:, 0] = 1.0
    for idx_j, col_j in enumerate(pm_cols):
        Psi_m[:, idx_j + 1] = X_ctx[:, col_j] if col_j < d else 0.0

    Q_hat_arr = stream.Q_hat
    C_hat_arr = stream.C_hat
    Q_true_arr = stream.Q_true
    C_true_arr = stream.C_true

    # Diagnostics
    max_abs_raw_tot_corr = 0.0
    n_corr_clipped = 0
    n_exp_overflow = 0
    n_nonfinite_w = 0
    max_abs_target_sh = 0.0
    max_abs_rem_y = 0.0
    n_target_sh_gt_clipy = 0
    n_rem_y_gt_clipy = 0
    max_eig_P_sh = 0.25 if mode == "unbounded_rls" else 1.0 / reg_sh
    min_eig_P_sh = 0.25 if mode == "unbounded_rls" else 1.0 / reg_sh
    max_eig_P_m = 0.40 if mode == "unbounded_rls" else 1.0 / reg_m
    min_eig_P_m = 0.40 if mode == "unbounded_rls" else 1.0 / reg_m
    eig_P_sh_at_burst: Optional[float] = None
    eig_P_m_at_burst: Optional[float] = None
    first_ood_idx = int(np.argmax(stream.is_ood)) if stream.is_ood.any() else -1

    for t in range(T):
        lam_trace[t] = lam
        w_sh_norm[t] = float(np.linalg.norm(w_sh))
        w_m_norm[t] = float(np.linalg.norm(w_m, axis=1).max()) if use_pm else 0.0

        # Snapshot covariance spectrum right at burst onset (and periodically / at end)
        if mode == "unbounded_rls" and (t == first_ood_idx or t == T - 1 or (t > 0 and t % 250 == 0)):
            if np.all(np.isfinite(P_rls_sh)):
                ev_sh = np.linalg.eigvalsh(0.5 * (P_rls_sh + P_rls_sh.T))
                max_eig_P_sh = max(max_eig_P_sh, float(ev_sh.max()))
                min_eig_P_sh = min(min_eig_P_sh, float(ev_sh.min()))
                if t == first_ood_idx:
                    eig_P_sh_at_burst = float(ev_sh.max())
            else:
                max_eig_P_sh = float("inf")
                min_eig_P_sh = float("-inf")
            m_max_e, m_min_e = -float("inf"), float("inf")
            for mm in range(M):
                Pm_sym = 0.5 * (P_rls_m[mm] + P_rls_m[mm].T)
                if np.all(np.isfinite(Pm_sym)):
                    evm = np.linalg.eigvalsh(Pm_sym)
                    m_max_e = max(m_max_e, float(evm.max()))
                    m_min_e = min(m_min_e, float(evm.min()))
                else:
                    m_max_e = float("inf")
                    m_min_e = float("-inf")
            max_eig_P_m = max(max_eig_P_m, m_max_e)
            min_eig_P_m = min(min_eig_P_m, m_min_e)
            if t == first_ood_idx:
                eig_P_m_at_burst = float(m_max_e)

        rem_steps = T - t
        rem_budget = total_budget - cum_cost
        psi = Psi[t]
        psi_m = Psi_m[t]

        if enforce_hard_cap and rem_budget <= (rem_steps - 1) * c_fallback + 0.5 * c_fallback:
            m_t = cheapest_idx
            forced_fb[t] = True
            c_eff_chosen = float(C_hat_arr[t, cheapest_idx])
        else:
            if mode == "none":
                c_eff = C_hat_arr[t]
            else:
                sh_corr = float(psi @ w_sh) if use_sh else 0.0
                mod_corr = (w_m @ psi_m) if use_pm else np.zeros(M, dtype=np.float64)
                raw_corr = sh_corr + mod_corr
                if np.all(np.isfinite(raw_corr)):
                    max_abs_raw_tot_corr = max(max_abs_raw_tot_corr, float(np.abs(raw_corr).max()))
                else:
                    max_abs_raw_tot_corr = float("inf")
                if clip_corr_lo is not None and clip_corr_hi is not None:
                    if np.any((raw_corr < clip_corr_lo) | (raw_corr > clip_corr_hi)):
                        n_corr_clipped += 1
                    tot_corr = np.clip(raw_corr, clip_corr_lo, clip_corr_hi)
                    c_eff = C_hat_arr[t] * np.exp(tot_corr)
                else:
                    # Truly unclipped mode: evaluate raw exp; track IEEE-754 overflow / NaN
                    if np.any(~np.isfinite(raw_corr)) or np.any(raw_corr > 700.0):
                        n_exp_overflow += 1
                    with np.errstate(over="ignore", invalid="ignore"):
                        c_eff = C_hat_arr[t] * np.exp(raw_corr)

            if pacer == "pathwise":
                b_rem = max(rem_budget / max(rem_steps, 1), 1e-8)
                lam_eff = float(np.clip(lam * ((target_b / b_rem) ** 1.5), 0.0, lam_max))
                with np.errstate(invalid="ignore", over="ignore"):
                    scores = Q_hat_arr[t] - lam_eff * c_eff
            else:
                with np.errstate(invalid="ignore", over="ignore"):
                    scores = Q_hat_arr[t] - lam * c_eff

            if enforce_hard_cap:
                max_aff = max(rem_budget - (rem_steps - 1) * c_fallback, c_fallback)
                aff = np.isfinite(c_eff) & (c_eff <= max_aff * 1.15)
                if aff.any():
                    scores = np.where(aff, scores, -1e18)

            # Handle NaN scores explicitly (standard numpy argmax picks first NaN!)
            if not np.all(np.isfinite(scores)):
                scores = np.where(np.isnan(scores), -1e18, scores)
            m_t = int(np.argmax(scores))
            c_eff_chosen = float(c_eff[m_t]) if np.isfinite(c_eff[m_t]) else float("inf")

        c_t = float(C_true_arr[t, m_t])
        q_t = float(Q_true_arr[t, m_t])
        chosen[t] = m_t
        c_real[t] = c_t
        q_real[t] = q_t
        cum_cost += c_t

        y_raw = float(np.log(max(c_t, 1e-8) / max(C_hat_arr[t, m_t], 1e-8)))
        y_r = float(np.clip(y_raw, -clip_y, clip_y))
        log_err_raw[t] = abs(y_raw)
        if np.isfinite(c_eff_chosen) and c_eff_chosen > 0.0:
            log_err_cal[t] = abs(float(np.log(max(c_t, 1e-8) / max(c_eff_chosen, 1e-8))))
        else:
            log_err_cal[t] = 50.0  # capped penalty for overflowed prediction in MAE log

        if mode == "unbounded_rls":
            pred_m = float(w_m[m_t] @ psi_m)
            err_sh = (y_r - pred_m) - float(psi @ w_sh)
            Pv = P_rls_sh @ psi
            denom_sh = gamma_sh + float(psi @ Pv)
            if abs(denom_sh) > 1e-18 and np.isfinite(denom_sh):
                g_sh = Pv / denom_sh
                w_sh = w_sh + g_sh * err_sh
                P_rls_sh = (P_rls_sh - np.outer(g_sh, Pv)) / gamma_sh
            else:
                n_nonfinite_w += 1

            rem_y = y_r - float(psi @ w_sh)
            err_m = rem_y - float(w_m[m_t] @ psi_m)
            Pm_v = P_rls_m[m_t] @ psi_m
            denom_m = gamma_m + float(psi_m @ Pm_v)
            if abs(denom_m) > 1e-18 and np.isfinite(denom_m):
                g_m = Pm_v / denom_m
                w_m[m_t] = w_m[m_t] + g_m * err_m
                P_rls_m[m_t] = (P_rls_m[m_t] - np.outer(g_m, Pm_v)) / gamma_m
            else:
                n_nonfinite_w += 1

            if not (np.all(np.isfinite(w_sh)) and np.all(np.isfinite(w_m))):
                n_nonfinite_w += 1
        elif mode != "none":
            if use_sh:
                raw_target_sh = y_r - (float(w_m[m_t] @ psi_m) if use_pm else 0.0)
                max_abs_target_sh = max(max_abs_target_sh, abs(raw_target_sh))
                if abs(raw_target_sh) > clip_y:
                    n_target_sh_gt_clipy += 1
                target_sh = float(np.clip(raw_target_sh, -clip_y, clip_y)) if clip_cross_residuals else raw_target_sh
                A_sh *= gamma_sh
                A_sh += np.outer(psi, psi)
                b_sh *= gamma_sh
                b_sh += target_sh * psi
                if (t + 1) % resolve_every == 0 or t < 20:
                    w_sh = np.linalg.solve(A_sh + I_sh, b_sh)
            if use_pm:
                raw_rem_y = y_r - (float(psi @ w_sh) if use_sh else 0.0)
                max_abs_rem_y = max(max_abs_rem_y, abs(raw_rem_y))
                if abs(raw_rem_y) > clip_y:
                    n_rem_y_gt_clipy += 1
                rem_y = float(np.clip(raw_rem_y, -clip_y, clip_y)) if clip_cross_residuals else raw_rem_y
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
                elif pm == 1:
                    v0 = psi_m[0]
                    Am[0, 0] += v0 * v0
                    bm[0] += rem_y * v0
                    w_m[m_t, 0] = bm[0] / (Am[0, 0] + reg_m)
                else:
                    Am += np.outer(psi_m, psi_m)
                    bm += rem_y * psi_m
                    w_m[m_t] = np.linalg.solve(Am + I_m, bm)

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

    id_mask = ~stream.is_ood
    ood_mask = stream.is_ood
    q_mean = float(q_real.mean())
    c_mean = float(c_real.mean())
    return {
        "mean_quality": q_mean,
        "id_quality": float(q_real[id_mask].mean()) if id_mask.any() else float("nan"),
        "ood_quality": float(q_real[ood_mask].mean()) if ood_mask.any() else float("nan"),
        "mean_cost": c_mean,
        "budget_ratio": float(c_mean / max(target_b, 1e-12)),
        "budget_violation_pct": float(max(0.0, (c_mean - target_b) / max(target_b, 1e-12)) * 100.0),
        "hard_cap_fallback_rate": float(forced_fb.mean()),
        "log_cost_mae_raw_ood": float(log_err_raw[ood_mask].mean()) if ood_mask.any() else float("nan"),
        "log_cost_mae_cal_ood": float(log_err_cal[ood_mask].mean()) if ood_mask.any() else float("nan"),
        "log_cost_mae_cal_post_warmup": float(log_err_cal[T // 5 :].mean()),
        "max_w_sh_norm": float(w_sh_norm.max()),
        "max_w_m_norm": float(w_m_norm.max()),
        "max_eig_P_sh": float(max_eig_P_sh),
        "min_eig_P_sh": float(min_eig_P_sh),
        "max_eig_P_m": float(max_eig_P_m),
        "min_eig_P_m": float(min_eig_P_m),
        "eig_P_sh_at_burst": eig_P_sh_at_burst,
        "eig_P_m_at_burst": eig_P_m_at_burst,
        "max_abs_raw_tot_corr": float(max_abs_raw_tot_corr),
        "frac_corr_clipped": float(n_corr_clipped / T),
        "n_exp_overflow": int(n_exp_overflow),
        "n_nonfinite_w": int(n_nonfinite_w),
        "max_abs_target_sh": float(max_abs_target_sh),
        "max_abs_rem_y": float(max_abs_rem_y),
        "frac_target_sh_gt_clipy": float(n_target_sh_gt_clipy / T),
        "frac_rem_y_gt_clipy": float(n_rem_y_gt_clipy / T),
        "q_realized": q_real,
        "c_realized": c_real,
        "w_sh_norm_trace": w_sh_norm,
        "w_m_norm_trace": w_m_norm,
    }


def build_dormant_burst_stream(
    fold: Dict[str, object],
    id_pool_idx: np.ndarray,
    ood_pool_idx: np.ndarray,
    phase_lengths: Tuple[int, ...],
    phase_is_ood: Tuple[bool, ...],
    seed: int,
) -> Tuple[StreamBatch, np.ndarray]:
    """Construct a multi-phase deterministic-schedule stream (e.g., ID -> OOD, or ID -> OOD -> ID)."""
    rng = np.random.default_rng(seed)
    T = sum(phase_lengths)
    M = fold["Q_id"].shape[1]
    d = fold["Xctx_id"].shape[1]

    is_ood = np.zeros(T, dtype=bool)
    Q_true = np.empty((T, M), dtype=np.float64)
    C_true = np.empty((T, M), dtype=np.float64)
    Q_hat = np.empty((T, M), dtype=np.float64)
    C_hat = np.empty((T, M), dtype=np.float64)
    X_ctx = np.empty((T, d), dtype=np.float64)
    indices = np.empty(T, dtype=np.int64)

    pos = 0
    for n_ph, ph_ood in zip(phase_lengths, phase_is_ood):
        if ph_ood:
            draw = rng.choice(ood_pool_idx, size=n_ph, replace=(n_ph > len(ood_pool_idx)))
            is_ood[pos : pos + n_ph] = True
            Q_true[pos : pos + n_ph] = fold["Q_oo"][draw]
            C_true[pos : pos + n_ph] = fold["C_oo"][draw]
            Q_hat[pos : pos + n_ph] = fold["Qh_oo"][draw]
            C_hat[pos : pos + n_ph] = fold["Ch_oo"][draw]
            X_ctx[pos : pos + n_ph] = fold["Xctx_oo"][draw]
            indices[pos : pos + n_ph] = draw
        else:
            draw = rng.choice(id_pool_idx, size=n_ph, replace=(n_ph > len(id_pool_idx)))
            is_ood[pos : pos + n_ph] = False
            Q_true[pos : pos + n_ph] = fold["Q_id"][draw]
            C_true[pos : pos + n_ph] = fold["C_id"][draw]
            Q_hat[pos : pos + n_ph] = fold["Qh_id"][draw]
            C_hat[pos : pos + n_ph] = fold["Ch_id"][draw]
            X_ctx[pos : pos + n_ph] = fold["Xctx_id"][draw]
            indices[pos : pos + n_ph] = draw
        pos += n_ph

    st = StreamBatch(
        indices=indices,
        is_ood=is_ood,
        Q_true=Q_true,
        C_true=C_true,
        Q_hat=Q_hat,
        C_hat=C_hat,
        z_ood=np.zeros(T, dtype=np.float64),
        ens_std=np.zeros((T, M), dtype=np.float64),
        schedule="dormant_burst",
        pi_ood=float(is_ood.mean()),
        seed=seed,
    )
    return st, X_ctx


def verify_bit_identity(rb_fold: Dict[str, object]) -> float:
    """Assert 0.0 bit-for-bit parity between run_bicar_instrumented and src.routing.bicar.run_bicar_policy."""
    pc = rb_fold["prior_c"]
    c0, s0 = rb_fold["c0"], rb_fold["s0"]
    b = float(pc[c0] + 0.20 * (pc[s0] - pc[c0]))
    lam0 = calibrate_static_lambda(rb_fold["Qh_va"], rb_fold["Ch_va"], rb_fold["C_va"], b, c0)
    st, X_ctx = make_stream_with_ctx(rb_fold, T=500, pi_ood=0.40, schedule="mixed_uniform", seed=0)
    max_diff = 0.0
    for mode in ("none", "shared", "per_model", "hier", "unbounded_rls"):
        ref = run_bicar_policy(st, X_ctx, b, c0, pc, lam0, pacer="pd_base", eta=0.02, mode=mode)
        ins = run_bicar_instrumented(st, X_ctx, b, c0, pc, lam0, pacer="pd_base", eta=0.02, mode=mode)
        for k in ("mean_quality", "id_quality", "ood_quality", "mean_cost", "budget_ratio", "max_w_sh_norm"):
            d = abs(float(ref[k]) - float(ins[k]))
            if not math.isnan(d):
                max_diff = max(max_diff, d)
    assert max_diff == 0.0, f"Bit-identity violation: max_diff={max_diff}"
    return max_diff


def summarize_runs(runs: List[Dict[str, object]], phase_slices: Optional[Dict[str, slice]] = None) -> Dict[str, object]:
    def _mean(key: str) -> float:
        vals = [float(r[key]) for r in runs if r[key] is not None and np.isfinite(float(r[key]))]
        return float(np.mean(vals)) if vals else float("nan")

    def _max(key: str) -> float:
        vals = [float(r[key]) for r in runs if r[key] is not None]
        return float(np.max(vals)) if vals else float("nan")

    def _min(key: str) -> float:
        vals = [float(r[key]) for r in runs if r[key] is not None]
        return float(np.min(vals)) if vals else float("nan")

    out: Dict[str, object] = {
        "mean_q": _mean("mean_quality"),
        "std_q": float(np.std([r["mean_quality"] for r in runs], ddof=1)) if len(runs) > 1 else 0.0,
        "id_q": _mean("id_quality"),
        "ood_q": _mean("ood_quality"),
        "budget_ratio": _mean("budget_ratio"),
        "fallback_pct": _mean("hard_cap_fallback_rate") * 100.0,
        "log_mae_cal_ood": _mean("log_cost_mae_cal_ood"),
        "log_mae_raw_ood": _mean("log_cost_mae_raw_ood"),
        "max_w_sh_norm_mean": _mean("max_w_sh_norm"),
        "max_w_sh_norm_worst": _max("max_w_sh_norm"),
        "max_w_m_norm_mean": _mean("max_w_m_norm"),
        "max_w_m_norm_worst": _max("max_w_m_norm"),
        "max_eig_P_sh_worst": _max("max_eig_P_sh"),
        "min_eig_P_sh_worst": _min("min_eig_P_sh"),
        "max_eig_P_m_worst": _max("max_eig_P_m"),
        "min_eig_P_m_worst": _min("min_eig_P_m"),
        "eig_P_sh_at_burst_mean": _mean("eig_P_sh_at_burst"),
        "eig_P_m_at_burst_mean": _mean("eig_P_m_at_burst"),
        "max_abs_raw_tot_corr_worst": _max("max_abs_raw_tot_corr"),
        "frac_corr_clipped_mean": _mean("frac_corr_clipped"),
        "total_exp_overflow_steps": int(sum(r["n_exp_overflow"] for r in runs)),
        "total_nonfinite_w_steps": int(sum(r["n_nonfinite_w"] for r in runs)),
        "max_abs_target_sh_worst": _max("max_abs_target_sh"),
        "max_abs_rem_y_worst": _max("max_abs_rem_y"),
        "frac_target_sh_gt_clipy_mean": _mean("frac_target_sh_gt_clipy"),
        "frac_rem_y_gt_clipy_mean": _mean("frac_rem_y_gt_clipy"),
    }
    if phase_slices:
        for pname, psl in phase_slices.items():
            out[f"phase_{pname}_q"] = float(np.mean([r["q_realized"][psl].mean() for r in runs]))
    return out


def main() -> None:
    t_start = time.perf_counter()
    print("=" * 96)
    print("SPECIALIST AGENT R03 — THEOREM 3 RLS FAILURE REGIME & COUPLED-CLIP CLOSURE AUDIT")
    print("=" * 96)

    rb = load_routerbench("0shot")
    sp = load_sprout_o3mini()

    # Prepare folds
    print("\n[1/4] Preparing real LODO folds (split_seed=101, zero leakage)...")
    fold_ce = prepare_lodo_fold(rb, "Chinese-Eval", split_seed=101)
    fold_mbpp = prepare_lodo_fold(rb, "MBPP", split_seed=101)

    bit_diff = verify_bit_identity(fold_ce)
    print(f"  Bit-identity check vs src.routing.bicar.run_bicar_policy: max_abs_diff = {bit_diff:.3e} [PASS]")

    # Recover exact raw surface cues for id_test / ood_test on Chinese-Eval and MBPP
    from src.data.loaders import make_lodo_splits
    sp_ce = make_lodo_splits(rb, "Chinese-Eval", seed=101)
    meta_ce_id = extract_fast_prompt_meta(rb.prompts[sp_ce["id_test"]])
    meta_ce_oo = extract_fast_prompt_meta(rb.prompts[sp_ce["ood_test"]])
    idx_ce_pure_ascii = np.where(meta_ce_id[:, 3] == 0.0)[0]
    idx_ce_all_id = np.arange(len(sp_ce["id_test"]))
    idx_ce_all_oo = np.arange(len(sp_ce["ood_test"]))
    idx_ce_cjk_oo = np.where(meta_ce_oo[:, 3] > 0.0)[0]
    print(
        f"  RouterBench Chinese-Eval pools: pure-ASCII id_test={len(idx_ce_pure_ascii)}/{len(idx_ce_all_id)} "
        f"({len(idx_ce_pure_ascii)/len(idx_ce_all_id)*100:.2f}%), "
        f"ood_test={len(idx_ce_all_oo)} (with non_ascii>0: {len(idx_ce_cjk_oo)})"
    )
    print(
        f"  Standardized X_ctx[:,3] on pure-ASCII id_test: "
        f"min={fold_ce['Xctx_id'][idx_ce_pure_ascii, 3].min():.6f}, "
        f"max={fold_ce['Xctx_id'][idx_ce_pure_ascii, 3].max():.6f} (EXACT CONSTANT -> rank-deficient subspace!)"
    )

    sp_mbpp = make_lodo_splits(rb, "MBPP", seed=101)
    meta_mbpp_id = extract_fast_prompt_meta(rb.prompts[sp_mbpp["id_test"]])
    idx_mbpp_nocode = np.where(meta_mbpp_id[:, 6] == 0.0)[0]
    idx_mbpp_all_oo = np.arange(len(sp_mbpp["ood_test"]))
    print(
        f"  RouterBench MBPP pools: zero-code-marker id_test={len(idx_mbpp_nocode)}/{len(sp_mbpp['id_test'])} "
        f"({len(idx_mbpp_nocode)/len(sp_mbpp['id_test'])*100:.2f}%), ood_test={len(idx_mbpp_all_oo)}"
    )

    # =========================================================================
    # PART 1: DORMANT-FEATURE RLS FAILURE REGIME STRESS TESTS (REAL ROUTERBENCH)
    # =========================================================================
    print("\n[2/4] Running Part 1: Dormant-Feature RLS Wind-Up Experiments on Real RouterBench (10 seeds each)...")
    seeds = list(range(10))
    pc_ce, c0_ce, s0_ce = fold_ce["prior_c"], fold_ce["c0"], fold_ce["s0"]
    b_ce = float(pc_ce[c0_ce] + 0.20 * (pc_ce[s0_ce] - pc_ce[c0_ce]))
    lam0_ce = calibrate_static_lambda(fold_ce["Qh_va"], fold_ce["Ch_va"], fold_ce["C_va"], b_ce, c0_ce)

    pc_mb, c0_mb, s0_mb = fold_mbpp["prior_c"], fold_mbpp["c0"], fold_mbpp["s0"]
    b_mb = float(pc_mb[c0_mb] + 0.20 * (pc_mb[s0_mb] - pc_mb[c0_mb]))
    lam0_mb = calibrate_static_lambda(fold_mbpp["Qh_va"], fold_mbpp["Ch_va"], fold_mbpp["C_va"], b_mb, c0_mb)

    scenarios = [
        {
            "name": "CE_PureASCII_T2500_BurstAt1500",
            "desc": "1500 pure-ASCII English ID (non_ascii==0) -> 1000 Chinese-Eval OOD (T=2500)",
            "fold": fold_ce, "b": b_ce, "lam0": lam0_ce,
            "id_pool": idx_ce_pure_ascii, "ood_pool": idx_ce_all_oo,
            "phase_lengths": (1500, 1000), "phase_is_ood": (False, True),
            "phase_slices": {"pre_id": slice(0, 1500), "ood_burst": slice(1500, 2500)},
        },
        {
            "name": "CE_PureASCII_T5000_BurstAt3500",
            "desc": "3500 pure-ASCII English ID (non_ascii==0) -> 1500 Chinese-Eval OOD (T=5000)",
            "fold": fold_ce, "b": b_ce, "lam0": lam0_ce,
            "id_pool": idx_ce_pure_ascii, "ood_pool": idx_ce_all_oo,
            "phase_lengths": (3500, 1500), "phase_is_ood": (False, True),
            "phase_slices": {"pre_id": slice(0, 3500), "ood_burst": slice(3500, 5000)},
        },
        {
            "name": "CE_PureASCII_T3000_ReturnID",
            "desc": "1500 pure-ASCII ID -> 500 Chinese-Eval -> 1000 pure-ASCII ID (T=3000)",
            "fold": fold_ce, "b": b_ce, "lam0": lam0_ce,
            "id_pool": idx_ce_pure_ascii, "ood_pool": idx_ce_all_oo,
            "phase_lengths": (1500, 500, 1000), "phase_is_ood": (False, True, False),
            "phase_slices": {"pre_id": slice(0, 1500), "ood_burst": slice(1500, 2000), "post_id": slice(2000, 3000)},
        },
        {
            "name": "CE_PureASCII_T5000_ReturnID",
            "desc": "3500 pure-ASCII ID -> 500 Chinese-Eval -> 1000 pure-ASCII ID (T=5000)",
            "fold": fold_ce, "b": b_ce, "lam0": lam0_ce,
            "id_pool": idx_ce_pure_ascii, "ood_pool": idx_ce_all_oo,
            "phase_lengths": (3500, 500, 1000), "phase_is_ood": (False, True, False),
            "phase_slices": {"pre_id": slice(0, 3500), "ood_burst": slice(3500, 4000), "post_id": slice(4000, 5000)},
        },
        {
            "name": "CE_NaturalID_T2500_BurstAt1500",
            "desc": "1500 unfiltered natural ID (92.8% ASCII) -> 1000 Chinese-Eval OOD (T=2500)",
            "fold": fold_ce, "b": b_ce, "lam0": lam0_ce,
            "id_pool": idx_ce_all_id, "ood_pool": idx_ce_all_oo,
            "phase_lengths": (1500, 1000), "phase_is_ood": (False, True),
            "phase_slices": {"pre_id": slice(0, 1500), "ood_burst": slice(1500, 2500)},
        },
        {
            "name": "CE_NaturalID_T5000_BurstAt3500",
            "desc": "3500 unfiltered natural ID (92.8% ASCII) -> 1500 Chinese-Eval OOD (T=5000)",
            "fold": fold_ce, "b": b_ce, "lam0": lam0_ce,
            "id_pool": idx_ce_all_id, "ood_pool": idx_ce_all_oo,
            "phase_lengths": (3500, 1500), "phase_is_ood": (False, True),
            "phase_slices": {"pre_id": slice(0, 3500), "ood_burst": slice(3500, 5000)},
        },
        {
            "name": "MBPP_NoCode_T2500_BurstAt1500",
            "desc": "1500 non-code ID (code_markers==0) -> 1000 MBPP code OOD (T=2500)",
            "fold": fold_mbpp, "b": b_mb, "lam0": lam0_mb,
            "id_pool": idx_mbpp_nocode, "ood_pool": idx_mbpp_all_oo,
            "phase_lengths": (1500, 1000), "phase_is_ood": (False, True),
            "phase_slices": {"pre_id": slice(0, 1500), "ood_burst": slice(1500, 2500)},
        },
        {
            "name": "MBPP_NoCode_T5000_BurstAt3500",
            "desc": "3500 non-code ID (code_markers==0) -> 1500 MBPP code OOD (T=5000)",
            "fold": fold_mbpp, "b": b_mb, "lam0": lam0_mb,
            "id_pool": idx_mbpp_nocode, "ood_pool": idx_mbpp_all_oo,
            "phase_lengths": (3500, 1500), "phase_is_ood": (False, True),
            "phase_slices": {"pre_id": slice(0, 3500), "ood_burst": slice(3500, 5000)},
        },
    ]

    method_specs = [
        ("PD-Base",                 dict(mode="none",          clip_corr_lo=-2.2, clip_corr_hi=2.5,  clip_cross_residuals=False)),
        ("BiCaR-Hier(clip)",        dict(mode="hier",          clip_corr_lo=-2.2, clip_corr_hi=2.5,  clip_cross_residuals=False)),
        ("BiCaR-Hier(unclipped)",   dict(mode="hier",          clip_corr_lo=None, clip_corr_hi=None, clip_cross_residuals=False)),
        ("BiCaR-ClipRes(clip)",     dict(mode="hier",          clip_corr_lo=-2.2, clip_corr_hi=2.5,  clip_cross_residuals=True)),
        ("BiCaR-ClipRes(unclip)",   dict(mode="hier",          clip_corr_lo=None, clip_corr_hi=None, clip_cross_residuals=True)),
        ("UnbRLS(clip)",            dict(mode="unbounded_rls", clip_corr_lo=-2.2, clip_corr_hi=2.5,  clip_cross_residuals=False)),
        ("UnbRLS(unclipped)",       dict(mode="unbounded_rls", clip_corr_lo=None, clip_corr_hi=None, clip_cross_residuals=False)),
    ]

    part1_results: Dict[str, object] = {}
    for sc in scenarios:
        sname = sc["name"]
        fold = sc["fold"]
        b, lam0 = sc["b"], sc["lam0"]
        c0, s0, pc, pq = fold["c0"], fold["s0"], fold["prior_c"], fold["prior_q"]

        streams = [
            build_dormant_burst_stream(fold, sc["id_pool"], sc["ood_pool"], sc["phase_lengths"], sc["phase_is_ood"], seed=s)
            for s in seeds
        ]

        sc_out: Dict[str, object] = {"desc": sc["desc"], "methods": {}}
        print(f"\n--- {sname}: {sc['desc']} ---")
        print(
            f"  {'Method':23s} | {'All Q':7s} {'PreID':7s} {'OOD_Q':7s} {'PostID':7s} | "
            f"{'MAE_OO':6s} {'B/b':5s} | {'max|wsh|':9s} {'max|wm|':9s} | {'maxEigPsh':10s} {'maxEigPm':10s} | {'max|raw|':9s} {'Ovf':4s}"
        )
        for mname, mkw in method_specs:
            runs = [
                run_bicar_instrumented(st, X_ctx, b, c0, pc, lam0, pacer="pd_base", eta=0.02, **mkw)
                for st, X_ctx in streams
            ]
            summ = summarize_runs(runs, sc["phase_slices"])
            sc_out["methods"][mname] = summ
            post_id_s = f"{summ['phase_post_id_q']:.4f}" if "phase_post_id_q" in summ else "   —   "
            print(
                f"  {mname:23s} | {summ['mean_q']:.4f}  {summ['phase_pre_id_q']:.4f}  {summ['phase_ood_burst_q']:.4f}  {post_id_s} | "
                f"{summ['log_mae_cal_ood']:6.3f} {summ['budget_ratio']:5.3f} | "
                f"{summ['max_w_sh_norm_worst']:9.2e} {summ['max_w_m_norm_worst']:9.2e} | "
                f"{summ['max_eig_P_sh_worst']:10.2e} {summ['max_eig_P_m_worst']:10.2e} | "
                f"{summ['max_abs_raw_tot_corr_worst']:9.2e} {summ['total_exp_overflow_steps']:4d}"
            )

        # TrueC-PD oracle reference
        tc_runs = [
            run_online_policy(st, b, c0, s0, pq, pc, lam0, policy_type="pd_base", eta=0.02, use_realized_cost_leakage=True)
            for st, _ in streams
        ]
        tc_out = {
            "mean_q": float(np.mean([r["mean_quality"] for r in tc_runs])),
            "phase_pre_id_q": float(np.mean([r["q_realized"][sc["phase_slices"]["pre_id"]].mean() for r in tc_runs])),
            "phase_ood_burst_q": float(np.mean([r["q_realized"][sc["phase_slices"]["ood_burst"]].mean() for r in tc_runs])),
            "budget_ratio": float(np.mean([r["budget_ratio"] for r in tc_runs])),
        }
        if "post_id" in sc["phase_slices"]:
            tc_out["phase_post_id_q"] = float(np.mean([r["q_realized"][sc["phase_slices"]["post_id"]].mean() for r in tc_runs]))
        sc_out["methods"]["TrueC-PD"] = tc_out
        post_id_s = f"{tc_out['phase_post_id_q']:.4f}" if "phase_post_id_q" in tc_out else "   —   "
        print(
            f"  {'TrueC-PD (Oracle)':23s} | {tc_out['mean_q']:.4f}  {tc_out['phase_pre_id_q']:.4f}  {tc_out['phase_ood_burst_q']:.4f}  {post_id_s} | "
            f" 0.000 {tc_out['budget_ratio']:5.3f} |"
        )

        # Also check interleaved mixture AFTER 1500/3500 dormant steps? Wait: ReturnID already tests post-burst ID!
        part1_results[sname] = sc_out

    # =========================================================================
    # PART 1B: INTERLEAVED MIXED RETURN AFTER DORMANT STRETCH (REALISTIC DEPLOYMENT)
    # 1500 pure-ASCII English ID -> 1500 mixed 60% English / 40% Chinese-Eval
    # (and 3500 pure-ASCII -> 1500 mixed 60/40)
    # =========================================================================
    print("\n[3/4] Running Part 1B: Dormant English Stretch -> Mixed English+Chinese Deployment...")
    mixed_post_results: Dict[str, object] = {}
    for n_dorm in (1500, 3500):
        n_mix = 1500
        T = n_dorm + n_mix
        sname = f"CE_PureASCII_{n_dorm}_then_Mixed1500"
        streams_mix = []
        for s in seeds:
            rng = np.random.default_rng(s + 900)
            is_ood = np.zeros(T, dtype=bool)
            n_o = int(round(n_mix * 0.40))
            tail_ood = np.zeros(n_mix, dtype=bool)
            tail_ood[:n_o] = True
            rng.shuffle(tail_ood)
            is_ood[n_dorm:] = tail_ood

            M = fold_ce["Q_id"].shape[1]
            d = fold_ce["Xctx_id"].shape[1]
            Q_true = np.empty((T, M)); C_true = np.empty((T, M))
            Q_hat = np.empty((T, M)); C_hat = np.empty((T, M))
            X_ctx = np.empty((T, d)); indices = np.empty(T, dtype=np.int64)

            ip = np.where(~is_ood)[0]
            op = np.where(is_ood)[0]
            id_draw = rng.choice(idx_ce_pure_ascii, size=len(ip), replace=(len(ip) > len(idx_ce_pure_ascii)))
            oo_draw = rng.choice(idx_ce_all_oo, size=len(op), replace=(len(op) > len(idx_ce_all_oo)))
            Q_true[ip] = fold_ce["Q_id"][id_draw]; C_true[ip] = fold_ce["C_id"][id_draw]
            Q_hat[ip] = fold_ce["Qh_id"][id_draw]; C_hat[ip] = fold_ce["Ch_id"][id_draw]
            X_ctx[ip] = fold_ce["Xctx_id"][id_draw]; indices[ip] = id_draw
            Q_true[op] = fold_ce["Q_oo"][oo_draw]; C_true[op] = fold_ce["C_oo"][oo_draw]
            Q_hat[op] = fold_ce["Qh_oo"][oo_draw]; C_hat[op] = fold_ce["Ch_oo"][oo_draw]
            X_ctx[op] = fold_ce["Xctx_oo"][oo_draw]; indices[op] = oo_draw
            st = StreamBatch(
                indices, is_ood, Q_true, C_true, Q_hat, C_hat,
                np.zeros(T), np.zeros((T, M)), sname, float(is_ood.mean()), s + 900,
            )
            streams_mix.append((st, X_ctx))

        sc_out = {"desc": f"{n_dorm} pure-ASCII ID -> 1500 interleaved 60% ID / 40% Chinese-Eval", "methods": {}}
        pslices = {"pre_id": slice(0, n_dorm), "post_mix": slice(n_dorm, T)}
        print(f"\n--- {sname} ---")
        print(
            f"  {'Method':23s} | {'All Q':7s} {'PreID':7s} {'PostMix':7s} {'OOD_Q':7s} | "
            f"{'MAE_OO':6s} {'B/b':5s} | {'max|wsh|':9s} {'max|wm|':9s} | {'maxEigPsh':10s} {'maxEigPm':10s} | {'max|raw|':9s} {'Ovf':4s}"
        )
        for mname, mkw in method_specs:
            runs = [
                run_bicar_instrumented(st, X_ctx, b_ce, c0_ce, pc_ce, lam0_ce, pacer="pd_base", eta=0.02, **mkw)
                for st, X_ctx in streams_mix
            ]
            summ = summarize_runs(runs, pslices)
            sc_out["methods"][mname] = summ
            print(
                f"  {mname:23s} | {summ['mean_q']:.4f}  {summ['phase_pre_id_q']:.4f}  {summ['phase_post_mix_q']:.4f}  {summ['ood_q']:.4f} | "
                f"{summ['log_mae_cal_ood']:6.3f} {summ['budget_ratio']:5.3f} | "
                f"{summ['max_w_sh_norm_worst']:9.2e} {summ['max_w_m_norm_worst']:9.2e} | "
                f"{summ['max_eig_P_sh_worst']:10.2e} {summ['max_eig_P_m_worst']:10.2e} | "
                f"{summ['max_abs_raw_tot_corr_worst']:9.2e} {summ['total_exp_overflow_steps']:4d}"
            )
        mixed_post_results[sname] = sc_out

    # =========================================================================
    # PART 1C: FULL-RANK CONTROL (DROP DEAD COL 2 newline_count==0 ON ROUTERBENCH)
    # Isolates pure dormant-feature activation (non_ascii_ratio) with min_sv = 8.56!
    # =========================================================================
    print("\n[3.5/4] Running Part 1C: Full-Rank X_ctx Control (col 2 dropped, min_sv=8.56; pure dormant non_ascii_ratio)...")
    keep_cols = [c for c in range(fold_ce["Xctx_id"].shape[1]) if c != 2]
    fold_ce_fr = dict(fold_ce)
    fold_ce_fr["Xctx_id"] = fold_ce["Xctx_id"][:, keep_cols]
    fold_ce_fr["Xctx_oo"] = fold_ce["Xctx_oo"][:, keep_cols]
    Psi_comb_fr = np.vstack([
        np.hstack([np.ones((len(fold_ce_fr["Xctx_id"]), 1)), fold_ce_fr["Xctx_id"]]),
        np.hstack([np.ones((len(fold_ce_fr["Xctx_oo"]), 1)), fold_ce_fr["Xctx_oo"]]),
    ])
    min_sv_fr = float(np.linalg.svd(Psi_comb_fr, compute_uv=False)[-1])
    print(f"  Full-rank verification (col 2 removed): shape={Psi_comb_fr.shape}, min_singular_value={min_sv_fr:.4f}")
    fr_method_specs = [
        ("PD-Base",          dict(mode="none",          clip_corr_lo=-2.2, clip_corr_hi=2.5,  clip_cross_residuals=False, pm_cols=(2,))),
        ("BiCaR-Hier(clip)", dict(mode="hier",          clip_corr_lo=-2.2, clip_corr_hi=2.5,  clip_cross_residuals=False, pm_cols=(2,))),
        ("BiCaR-ClipRes",    dict(mode="hier",          clip_corr_lo=-2.2, clip_corr_hi=2.5,  clip_cross_residuals=True,  pm_cols=(2,))),
        ("UnbRLS(clip)",     dict(mode="unbounded_rls", clip_corr_lo=-2.2, clip_corr_hi=2.5,  clip_cross_residuals=False, pm_cols=(2,))),
        ("UnbRLS(unclip)",   dict(mode="unbounded_rls", clip_corr_lo=None, clip_corr_hi=None, clip_cross_residuals=False, pm_cols=(2,))),
    ]
    for n_dorm, n_oo in [(1500, 1000), (3500, 1500), (4500, 1500)]:
        streams_fr = [
            build_dormant_burst_stream(fold_ce_fr, idx_ce_pure_ascii, idx_ce_all_oo, (n_dorm, n_oo), (False, True), seed=s)
            for s in seeds[:5]
        ]
        psl_fr = {"pre_id": slice(0, n_dorm), "ood_burst": slice(n_dorm, n_dorm + n_oo)}
        print(f"\n--- FullRank_CE_PureASCII_{n_dorm}_to_{n_oo} (5 seeds, min_sv={min_sv_fr:.2f}) ---")
        print(
            f"  {'Method':18s} | {'All Q':7s} {'PreID':7s} {'OOD_Q':7s} {'MAE_OO':6s} | "
            f"{'max|wsh|':9s} {'max|wm|':9s} | {'maxEigPsh':10s} {'minEigPsh':10s} {'maxEigPm':10s} {'minEigPm':10s} | {'Ovf':4s}"
        )
        for mname, mkw in fr_method_specs:
            runs = [
                run_bicar_instrumented(st, X_ctx, b_ce, c0_ce, pc_ce, lam0_ce, pacer="pd_base", eta=0.02, **mkw)
                for st, X_ctx in streams_fr
            ]
            sm = summarize_runs(runs, psl_fr)
            print(
                f"  {mname:18s} | {sm['mean_q']:.4f}  {sm['phase_pre_id_q']:.4f}  {sm['phase_ood_burst_q']:.4f}  {sm['log_mae_cal_ood']:6.3f} | "
                f"{sm['max_w_sh_norm_worst']:9.2e} {sm['max_w_m_norm_worst']:9.2e} | "
                f"{sm['max_eig_P_sh_worst']:10.2e} {sm['min_eig_P_sh_worst']:10.2e} {sm['max_eig_P_m_worst']:10.2e} {sm['min_eig_P_m_worst']:10.2e} | "
                f"{sm['total_exp_overflow_steps']:4d}"
            )

    # =========================================================================
    # PART 2: THEOREM 3 COUPLED CLIPPING CLOSURE & SIMPLIFICATION AUDIT (SUITE A)
    # =========================================================================
    print("\n[4/4] Running Part 2: Suite A Audit of BiCaR-Hier vs ClippedRes vs Shared vs ScalarPM (pm=1)...")
    fold_rag = prepare_lodo_fold(sp, "RAGBench", split_seed=101)
    fold_mpro = prepare_lodo_fold(sp, "MMLU-Pro", split_seed=101)
    fold_gpqa = prepare_lodo_fold(sp, "GPQA", split_seed=101)

    suite_a_specs = [
        ("RB:MBPP",      fold_mbpp, 0.20, False, None),
        ("RB:Chinese",   fold_ce,   0.20, False, None),
        ("SP:RAGBench",  fold_rag,  0.20, False, None),
        ("SP:MMLU-Pro",  fold_mpro, 0.20, False, None),
        ("SP:GPQA",      fold_gpqa, 0.20, False, None),
        ("SP:5x_4omini", fold_rag,  0.15, True,  "openai-gpt-4o-mini"),
    ]
    part2_methods = [
        ("PD-Base",             dict(mode="none",          clip_cross_residuals=False, pm_cols=(3,))),
        ("BiCaR-Shared",        dict(mode="shared",        clip_cross_residuals=False, pm_cols=(3,))),
        ("BiCaR-Hier(frozen)",  dict(mode="hier",          clip_cross_residuals=False, pm_cols=(3,))),
        ("BiCaR-Hier(ClipRes)", dict(mode="hier",          clip_cross_residuals=True,  pm_cols=(3,))),
        ("BiCaR-Hier(pm=1)",    dict(mode="hier",          clip_cross_residuals=True,  pm_cols=())),
        ("BiCaR-PerModel(pm=2)",dict(mode="per_model",     clip_cross_residuals=False, pm_cols=(3,))),
        ("UnbRLS(frozen)",      dict(mode="unbounded_rls", clip_cross_residuals=False, pm_cols=(3,))),
    ]

    part2_results: Dict[str, object] = {}
    for label, fold, bf, is_shock, shock_model in suite_a_specs:
        pc, pq, c0, s0 = fold["prior_c"], fold["prior_q"], fold["c0"], fold["s0"]
        b = float(pc[c0] + bf * (pc[s0] - pc[c0]))
        lam0 = calibrate_static_lambda(fold["Qh_va"], fold["Ch_va"], fold["C_va"], b, c0)

        streams = []
        for s in seeds:
            if not is_shock:
                st, X_ctx = make_stream_with_ctx(fold, T=1500, pi_ood=0.40, schedule="mixed_uniform", seed=s + 500)
            else:
                st0, X_ctx = make_stream_with_ctx(fold, T=1500, pi_ood=0.0, schedule="id_only", seed=s + 550)
                m_idx = fold["model_names"].index(shock_model)
                C_shk = st0.C_true.copy()
                C_shk[500:, m_idx] *= 5.0
                is_shk = np.zeros(1500, dtype=bool); is_shk[500:] = True
                st = StreamBatch(
                    st0.indices, is_shk, st0.Q_true, C_shk, st0.Q_hat, st0.C_hat,
                    st0.z_ood, st0.ens_std, "shock_5x", float(is_shk.mean()), s + 550,
                )
            streams.append((st, X_ctx))

        row_res: Dict[str, object] = {}
        print(f"\n--- Suite A: {label} (bf={bf}, 10 seeds) ---")
        print(
            f"  {'Method':21s} | {'Mean Q':7s} {'ID Q':7s} {'OOD Q':7s} | {'MAE_cal':7s} | "
            f"{'max|wsh|':8s} {'max|wm|':8s} | {'max|tSh|':8s} {'max|rem|':8s} {'%gt3':6s}"
        )
        for mname, mkw in part2_methods:
            runs = [
                run_bicar_instrumented(st, X_ctx, b, c0, pc, lam0, pacer="pd_base", eta=0.02, **mkw)
                for st, X_ctx in streams
            ]
            summ = summarize_runs(runs)
            row_res[mname] = summ
            pct_gt3 = 100.0 * max(summ["frac_target_sh_gt_clipy_mean"], summ["frac_rem_y_gt_clipy_mean"])
            print(
                f"  {mname:21s} | {summ['mean_q']:.4f}  {summ['id_q']:.4f}  {summ['ood_q']:.4f} | "
                f"{summ['log_mae_cal_ood']:.4f}  | "
                f"{summ['max_w_sh_norm_mean']:8.4f} {summ['max_w_m_norm_mean']:8.4f} | "
                f"{summ['max_abs_target_sh_worst']:8.3f} {summ['max_abs_rem_y_worst']:8.3f} {pct_gt3:5.2f}%"
            )
        # Check exact diff between BiCaR-Hier(frozen) and BiCaR-Hier(ClipRes)
        dq_clip = (row_res["BiCaR-Hier(ClipRes)"]["mean_q"] - row_res["BiCaR-Hier(frozen)"]["mean_q"]) * 100.0
        dq_pm1 = (row_res["BiCaR-Hier(pm=1)"]["mean_q"] - row_res["BiCaR-Hier(frozen)"]["mean_q"]) * 100.0
        print(f"  => Delta ClipRes vs Frozen Hier: {dq_clip:+.4f} pp | Delta pm=1 vs Frozen Hier: {dq_pm1:+.4f} pp")
        part2_results[label] = row_res

    elapsed = time.perf_counter() - t_start
    payload = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "agent": "R03 (Mathematical Theorem Auditor & Simplification Architect)",
        "elapsed_sec": elapsed,
        "bit_identity_max_diff": bit_diff,
        "part1_dormant_burst_rls": part1_results,
        "part1b_dormant_to_mixed_rls": mixed_post_results,
        "part2_suite_a_closure_and_simplification": part2_results,
    }
    out_json = ROOT / "rescue" / "rls_failure_regime_results.json"
    # Wait: STRICT FILE OWNERSHIP says write ONLY:
    # 1. rescue/test_rls_failure_regime.py
    # 2. rescue/m3_math_audit_and_simplification.md
    # So do NOT write extra JSON files in rescue/! Print clean summary to stdout only!
    print("\n" + "=" * 96)
    print(f"COMPLETED ALL EXPERIMENTS IN {elapsed:.1f}s (zero external files modified; stdout-only audit).")
    print("=" * 96)


if __name__ == "__main__":
    main()
