"""Unified Path B online budget-paced routing engine with strict feedback firewall."""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.routing.baselines import _step_pacer
from src.routing.policies import StreamBatch

from path_b.src.aggregation import ExpertAggregator
from path_b.src.experts import (
    BaseCalibrationExpert,
    BiCaRSharedExpert,
    EfraSharedExpert,
    EwmaPmExpert,
    IdentityExpert,
)
from path_b.src.exploration import StaleArmExplorer


def build_expert_pool(
    expert_names: Sequence[str],
    n_models: int,
    p_dim: int,
    gamma_pm: float = 0.95,
    reg_pm: float = 2.0,
    stale_gamma: float = 1.0,
    gamma_sh: float = 0.992,
    reg_sh: float = 30.0,
    resolve_every: int = 5,
    efra_gamma: float = 0.992,
    efra_beta: float = 0.002,
    efra_delta: float = 0.005,
) -> List[BaseCalibrationExpert]:
    experts: List[BaseCalibrationExpert] = []
    for name in expert_names:
        if name == "identity":
            experts.append(IdentityExpert(n_models))
        elif name == "ewma_pm":
            experts.append(EwmaPmExpert(n_models, gamma_pm=gamma_pm, reg_pm=reg_pm, stale_gamma=stale_gamma))
        elif name == "bicar_shared":
            experts.append(BiCaRSharedExpert(n_models, p_dim=p_dim, gamma_sh=gamma_sh, reg_sh=reg_sh, resolve_every=resolve_every))
        elif name == "efra_shared":
            experts.append(EfraSharedExpert(n_models, p_dim=p_dim, gamma=efra_gamma, beta=efra_beta, delta=efra_delta))
        else:
            raise ValueError(f"Unknown expert: {name!r}")
    return experts


def run_path_b_policy(
    stream: StreamBatch,
    X_ctx: np.ndarray,
    target_b: float,
    cheapest_idx: int,
    prior_c_mean: np.ndarray | float,
    lambda_init: float,
    pacer: str = "pd_base",
    eta: float = 0.02,
    ema_beta: float = 0.10,
    expert_names: Sequence[str] = ("ewma_pm", "bicar_shared"),
    agg_rule: str = "fixed_share",
    agg_combine: str = "log_space",
    agg_scope: str = "global",
    eta_w: float = 2.0,
    alpha_share: float = 0.02,
    gamma_w: float = 0.97,
    w_floor: float = 0.02,
    gamma_pm: float = 0.95,
    reg_pm: float = 2.0,
    stale_gamma: float = 1.0,
    gamma_sh: float = 0.992,
    reg_sh: float = 30.0,
    resolve_every: int = 5,
    explore_mode: str = "none",
    eps: float = 0.02,
    stale_threshold: int = 80,
    min_gap: int = 25,
    probe_period: int = 40,
    warmup_steps: int = 30,
    min_q_upside: float = 0.0,
    max_exp_frac: float = 0.03,
    probe_cost_cap: float = 3.0,
    reserve_margin: float = 2.0,
    pace_slack: float = 5.0,
    priority: str = "stalest",
    enforce_reserve_guard: bool = True,
    reserve_c_mult: float = 1.0,
    clip_y: float = 3.0,
    clip_corr_lo: float = -2.2,
    clip_corr_hi: float = 2.5,
    seed: int = 42,
) -> Dict[str, object]:
    """Run Path B online calibration + aggregation + optional budget-aware exploration."""
    T, M = stream.Q_true.shape
    X_arr = np.asarray(X_ctx, dtype=np.float64)
    d = X_arr.shape[1]
    p_dim = d + 1
    Psi = np.empty((T, p_dim), dtype=np.float64)
    Psi[:, 0] = 1.0
    Psi[:, 1:] = X_arr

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

    experts = build_expert_pool(
        expert_names=expert_names,
        n_models=M,
        p_dim=p_dim,
        gamma_pm=gamma_pm,
        reg_pm=reg_pm,
        stale_gamma=stale_gamma,
        gamma_sh=gamma_sh,
        reg_sh=reg_sh,
        resolve_every=resolve_every,
    )
    K = len(experts)
    agg = ExpertAggregator(
        n_experts=K,
        n_models=M,
        rule=agg_rule,
        combine=agg_combine,
        scope=agg_scope,
        eta_w=eta_w,
        alpha_share=alpha_share,
        gamma_w=gamma_w,
        w_floor=w_floor,
        clip_corr_lo=clip_corr_lo,
        clip_corr_hi=clip_corr_hi,
        clip_loss=clip_y,
    )
    explorer = StaleArmExplorer(
        n_models=M,
        explore_mode=explore_mode,
        eps=eps,
        stale_threshold=stale_threshold,
        min_gap=min_gap,
        probe_period=probe_period,
        warmup_steps=warmup_steps,
        min_q_upside=min_q_upside,
        max_exp_frac=max_exp_frac,
        probe_cost_cap=probe_cost_cap,
        reserve_margin=reserve_margin,
        pace_slack=pace_slack,
        priority=priority,
        seed=seed,
    )

    chosen = np.empty(T, dtype=np.int64)
    q_real = np.empty(T, dtype=np.float64)
    c_real = np.empty(T, dtype=np.float64)
    lam_trace = np.empty(T, dtype=np.float64)
    forced_fb = np.zeros(T, dtype=bool)
    is_probe_arr = np.zeros(T, dtype=bool)
    log_err_raw = np.empty(T, dtype=np.float64)
    log_err_cal = np.empty(T, dtype=np.float64)
    dollar_err_raw = np.empty(T, dtype=np.float64)
    dollar_err_cal = np.empty(T, dtype=np.float64)
    weight_trace = np.empty((T, K), dtype=np.float64)

    for t in range(T):
        lam_trace[t] = lam
        weight_trace[t] = agg.get_global_weights()
        rem_steps = T - t
        rem_budget = total_budget - cum_cost
        psi = Psi[t]

        # Step 1: Strictly BEFORE selection, ask each independent expert for its log-correction
        expert_deltas = np.vstack([exp.predict_log_corr(psi) for exp in experts])  # (K, M)
        c_eff, expert_c_preds = agg.combine_predictions(C_hat_arr[t], expert_deltas)

        is_probe = False
        if enforce_reserve_guard and rem_budget <= (rem_steps - 1) * c_fallback + 0.5 * c_fallback:
            m_t = cheapest_idx
            greedy_m = cheapest_idx
            forced_fb[t] = True
            c_eff_chosen = float(C_hat_arr[t, cheapest_idx])
        else:
            if pacer == "pathwise":
                b_rem = max(rem_budget / max(rem_steps, 1), 1e-8)
                lam_eff = float(np.clip(lam * ((target_b / b_rem) ** 1.5), 0.0, lam_max))
                scores = Q_hat_arr[t] - lam_eff * c_eff
            else:
                scores = Q_hat_arr[t] - lam * c_eff

            aff_mask: Optional[np.ndarray] = None
            if enforce_reserve_guard:
                max_aff = max(rem_budget - (rem_steps - 1) * c_fallback, c_fallback)
                aff_mask = (c_eff * reserve_c_mult) <= max_aff * 1.15
                if aff_mask.any():
                    scores = np.where(aff_mask, scores, -1e18)

            greedy_m = int(np.argmax(scores))
            m_t, is_probe = explorer.maybe_probe(
                t=t,
                greedy_m=greedy_m,
                q_hat_row=Q_hat_arr[t],
                c_eff_row=c_eff,
                rem_budget=rem_budget,
                rem_steps=rem_steps,
                cum_cost=cum_cost,
                target_b=target_b,
                total_budget=total_budget,
                c_fallback=c_fallback,
                affordable_mask=aff_mask,
            )
            c_eff_chosen = float(c_eff[m_t])

        # Step 2: Observe ONLY selected arm's realized bill c_t and quality q_t
        c_t = float(C_true_arr[t, m_t])
        q_t = float(Q_true_arr[t, m_t])
        chosen[t] = m_t
        c_real[t] = c_t
        q_real[t] = q_t
        is_probe_arr[t] = is_probe
        cum_cost += c_t

        # Record exploration accounting (greedy counterfactual Q_true used strictly for post-hoc metric logging)
        explorer.record_outcome(
            t=t, m_t=m_t, is_probe=is_probe, c_t=c_t, q_t=q_t, q_greedy_true=float(Q_true_arr[t, greedy_m])
        )

        # Step 3: Strictly AFTER selection, compute receipt log-residual & update mixture weights + independent experts
        c_hat_chosen = float(C_hat_arr[t, m_t])
        y_raw = float(np.log(max(c_t, 1e-8) / max(c_hat_chosen, 1e-8)))
        y_r = float(np.clip(y_raw, -clip_y, clip_y))

        log_err_raw[t] = abs(y_raw)
        log_err_cal[t] = abs(float(np.log(max(c_t, 1e-8) / max(c_eff_chosen, 1e-8))))
        dollar_err_raw[t] = abs(c_t - c_hat_chosen)
        dollar_err_cal[t] = abs(c_t - c_eff_chosen)

        # Evaluate experts on their PRE-SELECTION predictions for m_t, then update independently
        agg.update(m_t=m_t, c_t=c_t, expert_c_preds=expert_c_preds)
        for exp in experts:
            exp.update(m_t=m_t, psi=psi, y_r=y_r, t=t)

        # Step 4: Dual shadow-price update (exact parity with baselines.py & bicar.py)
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
    w_start = T // 5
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
        "log_cost_mae_raw_post_warmup": float(log_err_raw[w_start:].mean()),
        "log_cost_mae_cal_post_warmup": float(log_err_cal[w_start:].mean()),
        "dollar_mae_raw_post_warmup": float(dollar_err_raw[w_start:].mean()),
        "dollar_mae_cal_post_warmup": float(dollar_err_cal[w_start:].mean()),
        "dollar_rmse_cal_post_warmup": float(np.sqrt(np.mean(dollar_err_cal[w_start:] ** 2))),
        "n_probes": int(explorer.n_probes),
        "probe_cost_usd": float(explorer.probe_cost_usd),
        "probe_cost_frac_B": float(explorer.probe_cost_usd / max(total_budget, 1e-12)),
        "probe_q_delta_sum": float(explorer.probe_q_delta_sum),
        "probe_q_loss_avg": float(-explorer.probe_q_delta_sum / explorer.n_probes) if explorer.n_probes > 0 else 0.0,
        "final_weights": agg.get_global_weights(),
        "weight_trace": weight_trace,
        "is_probe": is_probe_arr,
        "chosen": chosen,
        "lam_trace": lam_trace,
        "c_realized": c_real,
        "q_realized": q_real,
        "experts": experts,
    }
