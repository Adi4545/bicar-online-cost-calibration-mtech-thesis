"""Horizon-aware and damped primal-dual budget controllers for Omega Absolute v4.

Supports:
  - pd_base        : legacy fixed dual step size (eta = 0.02; frozen_config.yaml)
  - pd_damped      : v3 damped fixed dual step size (eta = 0.005)
  - pd_fixed_tuned : dev-tuned constant dual step size (eta = FROZEN_PD_FIXED_ETA)
  - horizon_sqrt   : known-horizon O(1/sqrt(T)) pacing, eta(T) = c / sqrt(T)
  - anytime_decay  : unknown-horizon O(1/sqrt(t + t0)) pacing, eta_t = c / sqrt(t + t0)
  - pathwise       : existing remaining-budget pathwise ratio pacer (policies.py/bicar.py)

Also provides:
  - TrainP99 global reserve guard helper (strictly fit on id_train)
  - Ex-ante TariffInformed A1 schedule multiplier builder (knows announced API tariff
    schedule (p_in_t, p_out_t) ex-ante, NEVER realized output tokens or C_true)
  - Unified causal online router `run_horizon_policy`
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np

from src.routing.policies import StreamBatch
from omega_inf_v2.src.calibrators_alt import (
    BaseOnlineCalibrator,
    BiCaRSharedCalibrator,
    EwmaPmCalibrator,
    IdentityCalibrator,
    build_calibrator,
)
from omega_inf_v2.src.risk_control import (
    BaseRiskGuard,
    IdentityRiskGuard,
    StaticMultRiskGuard,
    compute_train_p99_guard,
)
from omega_inf_v3.src.historical_tariffs_v3 import (
    _event_by_id,
    _find_model_indices,
    load_verified_tariffs,
)

# ---------------------------------------------------------------------------
# Controller Constants (Base & Frozen Dev-Tuned Defaults)
# ---------------------------------------------------------------------------
ETA_PD_BASE: float = 0.02
ETA_PD_DAMPED: float = 0.005

# Frozen Dev-Tuned Constants (selected strictly on split_seed=101 DEV sweep:
# controller_horizon_dev.csv across SPROUT, RouterBench, Frontier_Dev25, AutoBench_Dev25).
FROZEN_PD_FIXED_ETA: float = 0.002
FROZEN_HORIZON_SQRT_C: float = 0.08
FROZEN_ANYTIME_C: float = 0.12
FROZEN_ANYTIME_T0: float = 50.0

SUPPORTED_CONTROLLERS = (
    "pd_base",
    "pd_damped",
    "pd_fixed_tuned",
    "horizon_sqrt",
    "anytime_decay",
    "pathwise",
)


def compute_controller_step_size(
    controller: str,
    t: int,
    T: int,
    eta: Optional[float] = None,
    c: Optional[float] = None,
    t0: float = FROZEN_ANYTIME_T0,
) -> float:
    """Return the dimensionless primal-dual step size eta_t at step t in [0, T-1]."""
    if controller == "pd_base":
        return float(ETA_PD_BASE if eta is None else eta)
    if controller == "pd_damped":
        return float(ETA_PD_DAMPED if eta is None else eta)
    if controller == "pd_fixed_tuned":
        return float(FROZEN_PD_FIXED_ETA if eta is None else eta)
    if controller == "horizon_sqrt":
        c_val = float(FROZEN_HORIZON_SQRT_C if c is None else c)
        return float(c_val / math.sqrt(max(int(T), 1)))
    if controller == "anytime_decay":
        c_val = float(FROZEN_ANYTIME_C if c is None else c)
        t0_val = max(float(t0), 1.0)
        return float(c_val / math.sqrt(float(max(int(t), 0)) + t0_val))
    if controller == "pathwise":
        return float(ETA_PD_BASE if eta is None else eta)
    raise ValueError(f"Unsupported controller: {controller!r}")


def step_horizon_dual(
    controller: str,
    lam: float,
    c_t: float,
    target_b: float,
    scale_b: float,
    lam_max: float,
    t: int,
    T: int,
    cum_cost: float,
    total_budget: float,
    eta: Optional[float] = None,
    c: Optional[float] = None,
    t0: float = FROZEN_ANYTIME_T0,
) -> Tuple[float, float]:
    """Perform one causal dual shadow-price update using realized cost c_t only."""
    sb = max(float(scale_b), 1e-6)
    eta_t = compute_controller_step_size(controller, t=t, T=T, eta=eta, c=c, t0=t0)
    if controller == "pathwise":
        b_rem_next = max((float(total_budget) - float(cum_cost)) / max(int(T) - int(t) - 1, 1), 1e-8)
        step = (eta_t / sb) * ((float(c_t) - b_rem_next) / sb)
    else:
        step = (eta_t / sb) * ((float(c_t) - float(target_b)) / sb)
    lam_next = float(np.clip(float(lam) + step, 0.0, float(lam_max)))
    return lam_next, eta_t


def build_ex_ante_tariff_multiplier(
    scenario: str,
    models: List[str],
    in_tok_hat: np.ndarray,
    out_tok_hat: np.ndarray,
    p_in_0: np.ndarray,
    p_out_0: np.ndarray,
    T: int,
) -> np.ndarray:
    """Compute strictly ex-ante tariff schedule multipliers (T, M) for A1 historical replays.

    Knows ONLY the announced provider tariff schedule (p_in_t, p_out_t) at step t and
    train-only ex-ante token predictions (in_tok_hat, out_tok_hat) — NEVER realized tokens
    or realized C_true.
    """
    M = len(models)
    data = load_verified_tariffs()
    p_in_sched = np.broadcast_to(np.asarray(p_in_0, dtype=np.float64)[None, :], (T, M)).copy()
    p_out_sched = np.broadcast_to(np.asarray(p_out_0, dtype=np.float64)[None, :], (T, M)).copy()
    direct_mult = np.ones((T, M), dtype=np.float64)

    if scenario == "SPROUT_Hist_Aug2024_GPT4o_Cut":
        ev = _event_by_id(data, "OPENAI_GPT4O_2024_08_06")
        t0 = T // 3
        for j in [i for i, m in enumerate(models) if m.lower().endswith("gpt-4o")]:
            p_in_sched[t0:, j] = float(ev["new_rate_usd_per_1m"]["input"])
            p_out_sched[t0:, j] = float(ev["new_rate_usd_per_1m"]["output"])

    elif scenario == "SPROUT_Hist_Jun2025_o3_Cut80":
        ev = _event_by_id(data, "OPENAI_O3_PRICE_CUT_2025_06_10")
        ratio_in = float(ev["new_rate_usd_per_1m"]["input"]) / float(ev["previous_rate_usd_per_1m"]["input"])
        ratio_out = float(ev["new_rate_usd_per_1m"]["output"]) / float(ev["previous_rate_usd_per_1m"]["output"])
        t0 = T // 3
        for j in _find_model_indices(models, "o3-mini"):
            direct_mult[t0:, j] = 0.5 * (ratio_in + ratio_out)

    elif scenario == "Frontier_Hist_DeepSeek_Feb2025_Hike":
        ev = _event_by_id(data, "DEEPSEEK_V3_PROMO_END_2025_02_08")
        t0 = T // 3
        p_in0, p_out0 = float(ev["previous_rate_usd_per_1m"]["input_cache_miss"]), float(ev["previous_rate_usd_per_1m"]["output"])
        p_in1, p_out1 = float(ev["new_rate_usd_per_1m"]["input_cache_miss"]), float(ev["new_rate_usd_per_1m"]["output"])
        for j in _find_model_indices(models, "deepseek-v3"):
            p_in_sched[:t0, j], p_out_sched[:t0, j] = p_in0, p_out0
            p_in_sched[t0:, j], p_out_sched[t0:, j] = p_in1, p_out1

    elif scenario == "Frontier_Hist_DeepSeek_Diurnal_OffPeak":
        ev_v3 = _event_by_id(data, "DEEPSEEK_V3_OFFPEAK_2025_02_26")
        ev_r1 = _event_by_id(data, "DEEPSEEK_R1_OFFPEAK_2025_02_26")
        offpeak = np.array([(t % 300) >= 150 and (t % 300) < 250 for t in range(T)], dtype=bool)
        for j in _find_model_indices(models, "deepseek-v3"):
            p_in_sched[~offpeak, j] = float(ev_v3["previous_rate_usd_per_1m"]["input_cache_miss"])
            p_out_sched[~offpeak, j] = float(ev_v3["previous_rate_usd_per_1m"]["output"])
            p_in_sched[offpeak, j] = float(ev_v3["new_rate_usd_per_1m"]["input_cache_miss"])
            p_out_sched[offpeak, j] = float(ev_v3["new_rate_usd_per_1m"]["output"])
        for j in _find_model_indices(models, "deepseek-r1"):
            p_in_sched[~offpeak, j] = float(ev_r1["previous_rate_usd_per_1m"]["input_cache_miss"])
            p_out_sched[~offpeak, j] = float(ev_r1["previous_rate_usd_per_1m"]["output"])
            p_in_sched[offpeak, j] = float(ev_r1["new_rate_usd_per_1m"]["input_cache_miss"])
            p_out_sched[offpeak, j] = float(ev_r1["new_rate_usd_per_1m"]["output"])

    elif scenario == "Frontier_Hist_Gemini25Flash_Jun2025_GA":
        ev = _event_by_id(data, "GOOGLE_GEMINI_2_5_FLASH_GA_2025_06_17")
        t0 = T // 3
        p_in0, p_out0 = float(ev["previous_rate_usd_per_1m"]["input"]), float(ev["previous_rate_usd_per_1m"]["output_non_thinking"])
        p_in1, p_out1 = float(ev["new_rate_usd_per_1m"]["input"]), float(ev["new_rate_usd_per_1m"]["output"])
        for j in _find_model_indices(models, "gemini-2.5-flash"):
            p_in_sched[:t0, j], p_out_sched[:t0, j] = p_in0, p_out0
            p_in_sched[t0:, j], p_out_sched[t0:, j] = p_in1, p_out1

    elif scenario == "Frontier_Hist_DeepSeek_Sep2025_UnifiedCut":
        ev = _event_by_id(data, "DEEPSEEK_V3_2_EXP_CUT_2025_09_29")
        t0 = T // 3
        p_in0, p_out0 = float(ev["previous_rate_usd_per_1m"]["input_cache_miss"]), float(ev["previous_rate_usd_per_1m"]["output"])
        p_in1, p_out1 = float(ev["new_rate_usd_per_1m"]["input_cache_miss"]), float(ev["new_rate_usd_per_1m"]["output"])
        for j in _find_model_indices(models, "deepseek"):
            p_in_sched[:t0, j], p_out_sched[:t0, j] = p_in0, p_out0
            p_in_sched[t0:, j], p_out_sched[t0:, j] = p_in1, p_out1

    elif scenario == "MultiProvider_Hist_Combined":
        ev_h = _event_by_id(data, "DEEPSEEK_V3_PROMO_END_2025_02_08")
        ev_g = _event_by_id(data, "GOOGLE_GEMINI_2_5_FLASH_GA_2025_06_17")
        ev_c = _event_by_id(data, "DEEPSEEK_V3_2_EXP_CUT_2025_09_29")
        ev_4o = _event_by_id(data, "OPENAI_GPT4O_2024_08_06")
        t1, t2, t3 = max(1, T // 5), T // 2, (3 * T) // 4
        for j in _find_model_indices(models, "deepseek-v3"):
            p_in_sched[:t1, j] = float(ev_h["previous_rate_usd_per_1m"]["input_cache_miss"])
            p_out_sched[:t1, j] = float(ev_h["previous_rate_usd_per_1m"]["output"])
            p_in_sched[t1:t3, j] = float(ev_h["new_rate_usd_per_1m"]["input_cache_miss"])
            p_out_sched[t1:t3, j] = float(ev_h["new_rate_usd_per_1m"]["output"])
            p_in_sched[t3:, j] = float(ev_c["new_rate_usd_per_1m"]["input_cache_miss"])
            p_out_sched[t3:, j] = float(ev_c["new_rate_usd_per_1m"]["output"])
        for j in _find_model_indices(models, "gemini-2.5-flash") + _find_model_indices(models, "gemini-flash"):
            p_in_sched[:t2, j] = float(ev_g["previous_rate_usd_per_1m"]["input"])
            p_out_sched[:t2, j] = float(ev_g["previous_rate_usd_per_1m"]["output_non_thinking"])
            p_in_sched[t2:, j] = float(ev_g["new_rate_usd_per_1m"]["input"])
            p_out_sched[t2:, j] = float(ev_g["new_rate_usd_per_1m"]["output"])
        for j in _find_model_indices(models, "gpt-4o"):
            if not models[j].lower().endswith("mini"):
                p_in_sched[t2:, j] = float(ev_4o["new_rate_usd_per_1m"]["input"])
                p_out_sched[t2:, j] = float(ev_4o["new_rate_usd_per_1m"]["output"])
    else:
        raise ValueError(f"Unknown historical tariff scenario: {scenario!r}")

    in_h = np.maximum(np.asarray(in_tok_hat, dtype=np.float64), 1.0)
    out_h = np.maximum(np.asarray(out_tok_hat, dtype=np.float64), 1.0)
    base_bill = np.maximum(in_h * np.asarray(p_in_0, dtype=np.float64)[None, :] + out_h * np.asarray(p_out_0, dtype=np.float64)[None, :], 1e-12)
    sched_bill = np.maximum(in_h * p_in_sched + out_h * p_out_sched, 1e-12)
    return np.clip((sched_bill / base_bill) * direct_mult, 0.02, 50.0)


def run_horizon_policy(
    stream: StreamBatch,
    X_ctx: np.ndarray,
    target_b: float,
    cheapest_idx: int,
    prior_c_mean: np.ndarray | float,
    lambda_init: float,
    cost_calibrator: Optional[BaseOnlineCalibrator] = None,
    cost_calibrator_name: str = "EWMA-PM",
    controller: str = "pd_damped",
    eta: Optional[float] = None,
    c_horizon: Optional[float] = None,
    t0_anytime: float = FROZEN_ANYTIME_T0,
    path_exp: float = 1.5,
    risk_guard: Optional[BaseRiskGuard] = None,
    train_p99_mult: Optional[float | np.ndarray] = None,
    tariff_mult_sched: Optional[np.ndarray] = None,
    enforce_reserve_guard: bool = True,
    clip_y: float = 3.0,
    receipt_reserve: bool = False,
) -> Dict[str, object]:
    """Execute one causal, 0%-quality-label online routing stream.

    Cost calibration (`cost_calibrator`) learns strictly post-call from selected-arm log billing
    residuals `log(c_t / c_hat_adj)`. When `tariff_mult_sched` is provided (TariffInformed A1
    baseline), `c_base[t] = C_hat[t] * tariff_mult_sched[t]` incorporates the announced tariff
    step ex-ante while remaining 100% blind to realized output tokens and `C_true`.

    With `receipt_reserve`, use a running selected-fallback receipt mean and
    fall back explicitly when the mask is empty. It remains a soft guard.
    """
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
    if risk_guard is not None:
        guard = risk_guard
    elif train_p99_mult is not None:
        guard = StaticMultRiskGuard(n_models=M, mult=train_p99_mult, label="TrainP99")
    else:
        guard = IdentityRiskGuard(n_models=M)

    Q_hat_arr = stream.Q_hat
    C_hat_arr = stream.C_hat
    Q_true_arr = stream.Q_true
    C_true_arr = stream.C_true
    C_base_arr = C_hat_arr * tariff_mult_sched if tariff_mult_sched is not None else C_hat_arr

    total_budget = float(target_b * T)
    if np.ndim(prior_c_mean) > 0:
        c_fallback = float(np.asarray(prior_c_mean, dtype=np.float64)[cheapest_idx])
    else:
        c_fallback = float(prior_c_mean)
        if c_fallback <= 0:
            if not receipt_reserve:
                c_fallback = float(np.mean(C_hat_arr[:, cheapest_idx]))
    if receipt_reserve and (not np.isfinite(c_fallback) or c_fallback <= 0):
        raise ValueError("receipt reserve requires a positive train-only fallback prior")

    scale_b = max(float(target_b), 1e-6)
    lam_max = 100.0 / scale_b
    lam = float(np.clip(float(lambda_init), 0.0, lam_max))
    cum_cost = 0.0
    fallback_count = 0
    empty_mask = np.zeros(T, dtype=bool)
    initial_reserve_feasible = total_budget >= T * c_fallback

    chosen = np.empty(T, dtype=np.int64)
    q_real = np.empty(T, dtype=np.float64)
    c_real = np.empty(T, dtype=np.float64)
    lam_trace = np.empty(T, dtype=np.float64)
    eta_trace = np.empty(T, dtype=np.float64)
    forced_fb = np.zeros(T, dtype=bool)
    log_err_raw = np.empty(T, dtype=np.float64)
    log_err_cal = np.empty(T, dtype=np.float64)

    guard_mult = guard.get_guard_mult()
    is_static_guard = isinstance(guard, (IdentityRiskGuard, StaticMultRiskGuard))
    is_identity_cal = isinstance(cal, IdentityCalibrator)
    is_ewma_pm = type(cal) is EwmaPmCalibrator
    is_bicar_sh = type(cal) is BiCaRSharedCalibrator
    needs_mu_norm = "MarginWeighted" in getattr(cal, "name", "")
    is_pathwise = controller == "pathwise"

    if controller in ("pd_base", "pd_damped", "pd_fixed_tuned", "pathwise"):
        eta_const = compute_controller_step_size(controller, t=0, T=T, eta=eta, c=c_horizon, t0=t0_anytime)
        eta_arr = np.full(T, eta_const, dtype=np.float64)
    elif controller == "horizon_sqrt":
        eta_const = compute_controller_step_size(controller, t=0, T=T, eta=eta, c=c_horizon, t0=t0_anytime)
        eta_arr = np.full(T, eta_const, dtype=np.float64)
    else:
        c_val = float(FROZEN_ANYTIME_C if c_horizon is None else c_horizon)
        t0_val = max(float(t0_anytime), 1.0)
        eta_arr = c_val / np.sqrt(np.arange(T, dtype=np.float64) + t0_val)

    inv_sb = 1.0 / scale_b
    inv_sb2 = inv_sb * inv_sb
    c_fb_thresh = 0.5 * c_fallback

    if is_ewma_pm:
        exp_delta_ewma = np.ones(M, dtype=np.float64)
        ewma_gamma = cal.gamma_pm
        ewma_reg = cal.reg_pm
        ewma_lo = cal.clip_corr_lo
        ewma_hi = cal.clip_corr_hi
        ewma_cnt = cal.cnt
        ewma_sum = cal.sum
        ewma_theta = cal.theta
    elif is_bicar_sh:
        bc_lo = cal.clip_corr_lo
        bc_hi = cal.clip_corr_hi
        bc_gamma = cal.gamma_sh
        bc_res_every = cal.resolve_every
        bc_A = cal.A
        bc_b = cal.b
        bc_I = cal.I_reg
        bc_tmp = np.empty((p_dim, p_dim), dtype=np.float64)

    for t in range(T):
        lam_trace[t] = lam
        rem_steps = T - t
        rem_budget = total_budget - cum_cost
        psi = Psi[t]
        c_base_row = C_base_arr[t]

        if is_identity_cal:
            c_eff = c_base_row
        elif is_ewma_pm:
            c_eff = c_base_row * exp_delta_ewma
        elif is_bicar_sh:
            v_sh = float(psi @ cal.w)
            if v_sh < bc_lo:
                v_sh = bc_lo
            elif v_sh > bc_hi:
                v_sh = bc_hi
            c_eff = c_base_row * math.exp(v_sh)
        else:
            c_eff = c_base_row * np.exp(cal.predict_log_corr(psi))

        reserve_floor = 0.5 * c_fallback if receipt_reserve else c_fb_thresh
        if enforce_reserve_guard and rem_budget <= (rem_steps - 1) * c_fallback + reserve_floor:
            m_t = int(cheapest_idx)
            forced_fb[t] = True
            c_eff_chosen = float(c_eff[m_t])
            mu_norm = 1.0
        else:
            if is_pathwise:
                b_rem = rem_budget / rem_steps if rem_steps > 0 else rem_budget
                if b_rem < 1e-8:
                    b_rem = 1e-8
                lam_eff = lam * ((target_b / b_rem) ** path_exp)
                if lam_eff > lam_max:
                    lam_eff = lam_max
                elif lam_eff < 0.0:
                    lam_eff = 0.0
                scores = Q_hat_arr[t] - lam_eff * c_eff
            else:
                scores = Q_hat_arr[t] - lam * c_eff

            if enforce_reserve_guard:
                max_aff = rem_budget - (rem_steps - 1) * c_fallback
                if max_aff < c_fallback:
                    max_aff = c_fallback
                aff_lim = max_aff * 1.15
                aff_mask = (c_eff * guard_mult) <= aff_lim
                if aff_mask.any():
                    if not aff_mask.all():
                        scores = np.where(aff_mask, scores, -1e18)
                    valid_scores = scores[aff_mask] if needs_mu_norm else None
                else:
                    if receipt_reserve:
                        forced_fb[t] = True
                        empty_mask[t] = True
                        valid_scores = None
                    else:
                        valid_scores = scores if needs_mu_norm else None
            else:
                valid_scores = scores if needs_mu_norm else None

            m_t = cheapest_idx if empty_mask[t] else int(np.argmax(scores))
            c_eff_chosen = float(c_eff[m_t])
            if needs_mu_norm and valid_scores is not None and len(valid_scores) >= 2:
                s_sorted = np.sort(valid_scores)
                gap = float(s_sorted[-1] - s_sorted[-2])
                mu_norm = gap / max(abs(float(Q_hat_arr[t, m_t])), 1e-3)
            else:
                mu_norm = 0.0

        c_t = float(C_true_arr[t, m_t])
        q_t = float(Q_true_arr[t, m_t])
        chosen[t] = m_t
        c_real[t] = c_t
        q_real[t] = q_t
        cum_cost += c_t
        if receipt_reserve and m_t == cheapest_idx:
            fallback_count += 1
            c_fallback += (c_t - c_fallback) / (fallback_count + 1)

        c_hat_m = float(C_hat_arr[t, m_t])
        c_base_m = float(c_base_row[m_t])
        c_t_safe = c_t if c_t > 1e-8 else 1e-8
        y_raw = float(np.log(c_t_safe / (c_hat_m if c_hat_m > 1e-8 else 1e-8)))
        y_cal_obs = y_raw if is_identity_cal or tariff_mult_sched is None else float(np.log(c_t_safe / (c_base_m if c_base_m > 1e-8 else 1e-8)))
        if y_cal_obs > clip_y:
            y_r = clip_y
        elif y_cal_obs < -clip_y:
            y_r = -clip_y
        else:
            y_r = y_cal_obs

        log_err_raw[t] = abs(y_raw)
        log_err_cal[t] = abs(float(np.log(c_t_safe / (c_eff_chosen if c_eff_chosen > 1e-8 else 1e-8))))

        if is_ewma_pm:
            ewma_cnt[m_t] = ewma_gamma * ewma_cnt[m_t] + 1.0
            ewma_sum[m_t] = ewma_gamma * ewma_sum[m_t] + y_r
            th = ewma_sum[m_t] / (ewma_cnt[m_t] + ewma_reg)
            ewma_theta[m_t] = th
            if th < ewma_lo:
                th_c = ewma_lo
            elif th > ewma_hi:
                th_c = ewma_hi
            else:
                th_c = th
            exp_delta_ewma[m_t] = float(np.exp(th_c))
        elif is_bicar_sh:
            np.outer(psi, psi, out=bc_tmp)
            bc_A *= bc_gamma
            bc_A += bc_tmp
            bc_b *= bc_gamma
            bc_b += y_r * psi
            if (t + 1) % bc_res_every == 0 or t < 20:
                cal.w = np.linalg.solve(bc_A + bc_I, bc_b)
        elif not is_identity_cal:
            cal.update(m_t=m_t, psi=psi, y_r=y_r, t=t, mu_norm=mu_norm)

        if not is_static_guard:
            guard.update(m_t=m_t, c_t=c_t, c_eff_chosen=c_eff_chosen)
            guard_mult = guard.get_guard_mult()

        eta_t = float(eta_arr[t])
        if is_pathwise:
            rem_next = T - t - 1
            b_rem_next = (total_budget - cum_cost) / (rem_next if rem_next > 1 else 1)
            if b_rem_next < 1e-8:
                b_rem_next = 1e-8
            lam = lam + (eta_t * inv_sb2) * (c_t - b_rem_next)
        else:
            lam = lam + (eta_t * inv_sb2) * (c_t - target_b)
        if lam < 0.0:
            lam = 0.0
        elif lam > lam_max:
            lam = lam_max
        eta_trace[t] = eta_t

    id_mask = ~stream.is_ood
    ood_mask = stream.is_ood
    mean_c = float(c_real.mean())
    budget_ratio = float(mean_c / max(target_b, 1e-12))
    return {
        "mean_quality": float(q_real.mean()),
        "id_quality": float(q_real[id_mask].mean()) if id_mask.any() else float("nan"),
        "ood_quality": float(q_real[ood_mask].mean()) if ood_mask.any() else float("nan"),
        "mean_cost": mean_c,
        "target_b": float(target_b),
        "budget_ratio": budget_ratio,
        "log_cost_mae_raw": float(log_err_raw.mean()),
        "log_cost_mae_cal": float(log_err_cal.mean()),
        "hard_cap_fallback_rate": float(forced_fb.mean()),
        "fallback_rate": float(forced_fb.mean()),
        "empty_affordability_rate": float(empty_mask.mean()),
        "initial_reserve_feasible": bool(initial_reserve_feasible),
        "trace_budget_feasible": bool(C_true_arr.min(axis=1).mean() <= target_b),
        "budget_exceeded": bool(mean_c > target_b),
        "budget_exceeded_105": bool(budget_ratio > 1.05),
        "std_lambda": float(np.std(lam_trace)),
        "mean_lambda": float(lam_trace.mean()),
        "final_lambda": float(lam_trace[-1]),
        "mean_eta": float(eta_trace.mean()),
        "chosen": chosen,
        "c_real": c_real,
        "q_real": q_real,
        "lam_trace": lam_trace,
    }


__all__ = [
    "ETA_PD_BASE",
    "ETA_PD_DAMPED",
    "FROZEN_ANYTIME_C",
    "FROZEN_ANYTIME_T0",
    "FROZEN_HORIZON_SQRT_C",
    "FROZEN_PD_FIXED_ETA",
    "SUPPORTED_CONTROLLERS",
    "build_ex_ante_tariff_multiplier",
    "compute_controller_step_size",
    "compute_train_p99_guard",
    "run_horizon_policy",
    "step_horizon_dual",
]
