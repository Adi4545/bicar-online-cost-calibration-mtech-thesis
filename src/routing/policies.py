"""Label-free online multi-LLM routing policies, stream simulator, and exact LP oracle."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import minimize_scalar


@dataclass
class StreamBatch:
    """Ordered online evaluation stream of length T."""
    indices: np.ndarray        # indices into combined test arrays
    is_ood: np.ndarray         # bool array (T,)
    Q_true: np.ndarray         # (T, M) true quality
    C_true: np.ndarray         # (T, M) true realized dollar cost
    Q_hat: np.ndarray          # (T, M) ex-ante predicted quality
    C_hat: np.ndarray          # (T, M) ex-ante predicted cost (zero leakage)
    z_ood: np.ndarray          # (T,) standardized OOD excess score >= 0 for OOD
    ens_std: np.ndarray        # (T, M) per-model epistemic std
    schedule: str
    pi_ood: float
    seed: int


def build_stream(
    Q_true_id: np.ndarray,
    C_true_id: np.ndarray,
    Q_hat_id: np.ndarray,
    C_hat_id: np.ndarray,
    z_ood_id: np.ndarray,
    ens_std_id: np.ndarray,
    Q_true_ood: np.ndarray,
    C_true_ood: np.ndarray,
    Q_hat_ood: np.ndarray,
    C_hat_ood: np.ndarray,
    z_ood_ood: np.ndarray,
    ens_std_ood: np.ndarray,
    T: int = 1000,
    pi_ood: float = 0.25,
    schedule: str = "mixed_uniform",
    seed: int = 0,
) -> StreamBatch:
    """Construct a reproducible non-stationary or i.i.d. mixed ID+OOD online query stream."""
    rng = np.random.default_rng(seed)
    n_id = len(Q_true_id)
    n_ood = len(Q_true_ood)
    assert n_id > 0 and (pi_ood == 0.0 or n_ood > 0)

    if schedule == "id_only" or pi_ood <= 0.0:
        is_ood = np.zeros(T, dtype=bool)
    elif schedule == "mixed_uniform":
        n_o = int(round(T * pi_ood))
        is_ood = np.zeros(T, dtype=bool)
        is_ood[:n_o] = True
        rng.shuffle(is_ood)
    elif schedule == "ood_front_burst":
        n_o = int(round(T * pi_ood))
        is_ood = np.zeros(T, dtype=bool)
        is_ood[:n_o] = True
    elif schedule == "ood_mid_burst":
        n_o = int(round(T * pi_ood))
        start = max(0, (T - n_o) // 2)
        is_ood = np.zeros(T, dtype=bool)
        is_ood[start : start + n_o] = True
    elif schedule == "alternating_bursts":
        # 4 bursts evenly spaced
        n_o = int(round(T * pi_ood))
        is_ood = np.zeros(T, dtype=bool)
        n_bursts = 4
        b_len = max(1, n_o // n_bursts)
        stride = max(1, T // n_bursts)
        placed = 0
        for b in range(n_bursts):
            s = b * stride + stride // 4
            e = min(T, s + b_len)
            if placed + (e - s) > n_o:
                e = s + (n_o - placed)
            is_ood[s:e] = True
            placed += max(0, e - s)
    else:
        raise ValueError(f"Unknown schedule: {schedule}")

    n_need_ood = int(is_ood.sum())
    n_need_id = T - n_need_ood

    id_draw = rng.choice(n_id, size=n_need_id, replace=(n_need_id > n_id))
    ood_draw = rng.choice(n_ood, size=n_need_ood, replace=(n_need_ood > n_ood)) if n_need_ood > 0 else np.array([], dtype=np.int64)

    M = Q_true_id.shape[1]
    Q_true = np.empty((T, M), dtype=np.float64)
    C_true = np.empty((T, M), dtype=np.float64)
    Q_hat = np.empty((T, M), dtype=np.float64)
    C_hat = np.empty((T, M), dtype=np.float64)
    z_ood = np.empty(T, dtype=np.float64)
    ens_std = np.empty((T, M), dtype=np.float64)
    indices = np.empty(T, dtype=np.int64)

    id_pos = np.where(~is_ood)[0]
    ood_pos = np.where(is_ood)[0]

    Q_true[id_pos] = Q_true_id[id_draw]
    C_true[id_pos] = C_true_id[id_draw]
    Q_hat[id_pos] = Q_hat_id[id_draw]
    C_hat[id_pos] = C_hat_id[id_draw]
    z_ood[id_pos] = z_ood_id[id_draw]
    ens_std[id_pos] = ens_std_id[id_draw]
    indices[id_pos] = id_draw

    if n_need_ood > 0:
        Q_true[ood_pos] = Q_true_ood[ood_draw]
        C_true[ood_pos] = C_true_ood[ood_draw]
        Q_hat[ood_pos] = Q_hat_ood[ood_draw]
        C_hat[ood_pos] = C_hat_ood[ood_draw]
        z_ood[ood_pos] = z_ood_ood[ood_draw]
        ens_std[ood_pos] = ens_std_ood[ood_draw]
        indices[ood_pos] = ood_draw

    return StreamBatch(
        indices=indices,
        is_ood=is_ood,
        Q_true=Q_true,
        C_true=C_true,
        Q_hat=Q_hat,
        C_hat=C_hat,
        z_ood=z_ood,
        ens_std=ens_std,
        schedule=schedule,
        pi_ood=float(n_need_ood / T),
        seed=seed,
    )


def solve_offline_lp_oracle(Q_true: np.ndarray, C_true: np.ndarray, target_b: float) -> Dict[str, float]:
    """Exact clairvoyant fractional LP upper bound via 1D convex Lagrangian dual:
       OPT(b) = min_{lam >= 0} [ lam * b + (1/T) sum_t max_m (Q_{t,m} - lam * C_{t,m}) ].
    Returns optimal quality, dual shadow price lam*, and primal realized average cost.
    """
    min_possible_cost = float(C_true.min(axis=1).mean())
    if target_b <= min_possible_cost + 1e-12:
        idx = np.argmin(C_true, axis=1)
        q_opt = float(Q_true[np.arange(len(Q_true)), idx].mean())
        c_opt = float(C_true[np.arange(len(C_true)), idx].mean())
        return {"quality": q_opt, "cost": c_opt, "lambda_star": float("inf")}

    max_q_idx = np.argmax(Q_true, axis=1)
    max_q_cost = float(C_true[np.arange(len(Q_true)), max_q_idx].mean())
    if target_b >= max_q_cost:
        return {"quality": float(Q_true.max(axis=1).mean()), "cost": max_q_cost, "lambda_star": 0.0}

    # Upper bracket for lambda: max quality diff / min positive cost diff
    c_span = max(float(C_true.max() - C_true.min()), 1e-9)
    lam_hi = 10.0 / max(target_b - min_possible_cost, 1e-7)
    lam_hi = min(max(lam_hi, 1.0 / c_span * 100.0), 1e9)

    def dual_obj(log_lam: float) -> float:
        lam = np.exp(log_lam)
        return float(lam * target_b + np.mean(np.max(Q_true - lam * C_true, axis=1)))

    # Coarse grid + Brent refinement in log-lambda space for guaranteed global optimum
    grid = np.linspace(-10.0, np.log(lam_hi), 120)
    vals = [dual_obj(g) for g in grid]
    best_i = int(np.argmin(vals))
    lo = grid[max(0, best_i - 2)]
    hi = grid[min(len(grid) - 1, best_i + 2)]
    res = minimize_scalar(dual_obj, bounds=(lo, hi), method="bounded", options={"xatol": 1e-7})
    lam_star = float(np.exp(res.x))
    opt_val = float(res.fun)
    # Check lambda=0 boundary too
    val0 = float(np.mean(np.max(Q_true, axis=1)))
    if val0 < opt_val:
        lam_star = 0.0
        opt_val = val0
    return {"quality": opt_val, "cost": target_b, "lambda_star": lam_star}


def calibrate_static_lambda(
    Q_hat_val: np.ndarray,
    C_hat_val: np.ndarray,
    C_true_val: np.ndarray,
    target_b: float,
    cheapest_idx: int,
) -> float:
    """Find static shadow price lambda* on ID_val so mean realized cost on ID_val <= target_b."""
    min_c = float(C_true_val[:, cheapest_idx].mean())
    if target_b <= min_c:
        return 1e8

    # Check lambda = 0
    m0 = np.argmax(Q_hat_val, axis=1)
    if float(C_true_val[np.arange(len(Q_hat_val)), m0].mean()) <= target_b:
        return 0.0

    # Bisection in lambda >= 0 (average cost is monotonically non-increasing in lambda for fixed C_hat)
    lo = 0.0
    hi = 1.0 / max(target_b, 1e-7) * 50.0
    for _ in range(30):
        m_hi = np.argmax(Q_hat_val - hi * C_hat_val, axis=1)
        if float(C_true_val[np.arange(len(Q_hat_val)), m_hi].mean()) <= target_b:
            break
        hi *= 4.0
        if hi > 1e9:
            break

    for _ in range(45):
        mid = 0.5 * (lo + hi)
        chosen = np.argmax(Q_hat_val - mid * C_hat_val, axis=1)
        avg_c = float(C_true_val[np.arange(len(Q_hat_val)), chosen].mean())
        if avg_c > target_b:
            lo = mid
        else:
            hi = mid
    return float(hi)


def compute_effective_q_hat(
    Q_hat: np.ndarray,
    prior_q_mean: np.ndarray,
    cheapest_idx: int,
    z_ood: np.ndarray,
    ens_std: np.ndarray,
    shrink_mode: str = "none",
    tau: float = 0.0,
    shrink_target: str = "prior_mean",
    gate_threshold: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute effective quality scores Q_eff and per-query shrinkage weights alpha in [0, 1].

    Decomposes predicted quality relative to cheapest anchor m0:
      Delta_hat(x, m) = Q_hat(x, m) - Q_hat(x, m0)
      Delta_eff(x, m) = alpha(x, m) * Delta_hat(x, m) + (1 - alpha(x, m)) * Delta_target(m)
      Q_eff(x, m)     = Q_hat(x, m0) + Delta_eff(x, m)

    Notice:
      - Adding Q_hat(x, m0) is constant across m for fixed x, so argmax_m [Q_eff(x, m) - lam * C_hat(x, m)]
        depends strictly on Delta_eff(x, m) - lam * (C_hat(x, m) - C_hat(x, m0)).
      - When tau == 0 or shrink_mode == "none", alpha == 1 everywhere => Q_eff == Q_hat identically!
      - When z_ood(x) == 0 (typical ID query below q90), alpha == 1 => ID predictions 100% unchanged!
    """
    T, M = Q_hat.shape
    if shrink_mode == "none" or tau <= 0.0:
        return Q_hat.copy(), np.ones(T, dtype=np.float64)

    base_anchor = Q_hat[:, [cheapest_idx]]
    delta_hat = Q_hat - base_anchor  # (T, M), 0 at cheapest_idx

    if shrink_target == "prior_mean":
        delta_target = (prior_q_mean - prior_q_mean[cheapest_idx])[None, :]
    elif shrink_target == "zero":
        delta_target = np.zeros((1, M), dtype=np.float64)
    elif shrink_target == "cheapest":
        # Conservative negative bias on non-cheapest models (equivalent to routing OOD to cheapest)
        delta_target = np.full((1, M), -1.0, dtype=np.float64)
        delta_target[0, cheapest_idx] = 0.0
    else:
        raise ValueError(f"Unknown shrink_target: {shrink_target}")

    if shrink_mode == "smooth_dist":
        z_pos = np.maximum(0.0, z_ood)
        alpha = 1.0 / (1.0 + tau * z_pos)          # (T,)
        delta_eff = alpha[:, None] * delta_hat + (1.0 - alpha[:, None]) * delta_target
        return base_anchor + delta_eff, alpha
    elif shrink_mode == "hard_gate":
        is_flagged = z_ood > gate_threshold
        alpha = np.where(is_flagged, 0.0, 1.0)
        delta_eff = alpha[:, None] * delta_hat + (1.0 - alpha[:, None]) * delta_target
        return base_anchor + delta_eff, alpha
    elif shrink_mode == "ens_var":
        # Normalize per-model epistemic std relative to median scale (~0.02-0.10)
        alpha_mat = 1.0 / (1.0 + tau * np.maximum(0.0, ens_std) ** 2 * 100.0)  # (T, M)
        delta_eff = alpha_mat * delta_hat + (1.0 - alpha_mat) * delta_target
        return base_anchor + delta_eff, alpha_mat.mean(axis=1)
    else:
        raise ValueError(f"Unknown shrink_mode: {shrink_mode}")


def run_online_policy(
    stream: StreamBatch,
    target_b: float,
    cheapest_idx: int,
    strongest_idx: int,
    prior_q_mean: np.ndarray,
    prior_c_mean: np.ndarray,
    lambda_init: float,
    policy_type: str = "pd_base",
    eta: float = 0.25,
    ema_beta: float = 0.10,
    shrink_mode: str = "none",
    tau: float = 0.0,
    shrink_target: str = "prior_mean",
    gate_threshold: float = 1.0,
    enforce_hard_cap: bool = True,
    use_realized_cost_leakage: bool = False,
    online_label_oracle: bool = False,
) -> Dict[str, object]:
    """Execute an online routing policy over `stream` under target per-query budget `target_b`.

    Strictly ex-ante cost selection unless `use_realized_cost_leakage=True` (for H4 audit only).
    Strictly label-free online unless `online_label_oracle=True` (upper-bound diagnostic only).
    """
    T, M = stream.Q_true.shape
    total_budget = float(T * target_b)
    c_fallback = float(prior_c_mean[cheapest_idx])
    # Scale step size inversely to target_b^2 so dual updates are dimensionless across dollar scales
    scale_b = max(target_b, 1e-6)
    lam_max = 100.0 / scale_b

    Q_eff, alphas = compute_effective_q_hat(
        stream.Q_hat,
        prior_q_mean=prior_q_mean,
        cheapest_idx=cheapest_idx,
        z_ood=stream.z_ood,
        ens_std=stream.ens_std,
        shrink_mode=shrink_mode,
        tau=tau,
        shrink_target=shrink_target,
        gate_threshold=gate_threshold,
    )
    C_select = stream.C_true if use_realized_cost_leakage else stream.C_hat

    chosen = np.empty(T, dtype=np.int64)
    q_realized = np.empty(T, dtype=np.float64)
    c_realized = np.empty(T, dtype=np.float64)
    lam_trace = np.empty(T, dtype=np.float64)
    forced_fallback = np.zeros(T, dtype=bool)

    lam = float(np.clip(lambda_init, 0.0, lam_max))
    ema_excess = 0.0
    cum_cost = 0.0
    # For online_label_oracle upper bound: running online bias correction on OOD vs ID per model
    bias_corr = np.zeros((2, M), dtype=np.float64)
    bias_cnt = np.zeros((2, M), dtype=np.float64)

    for t in range(T):
        lam_trace[t] = lam
        rem_steps = T - t
        rem_budget = total_budget - cum_cost

        # Hard pathwise budget guard: keep enough reserve to serve remaining queries via cheapest model
        if enforce_hard_cap and policy_type not in ("cheapest", "strongest"):
            reserve_needed = (rem_steps - 1) * c_fallback
            if rem_budget <= reserve_needed + c_fallback * 0.5:
                m_t = cheapest_idx
                forced_fallback[t] = True
            else:
                m_t = -1
        else:
            m_t = -1

        if m_t == -1:
            if policy_type == "cheapest":
                m_t = cheapest_idx
            elif policy_type == "strongest":
                m_t = strongest_idx
            else:
                q_row = Q_eff[t].copy()
                if online_label_oracle:
                    grp = 1 if stream.is_ood[t] else 0
                    # Empirical-Bayes shrunk online residual correction using observed y_t
                    shr = bias_cnt[grp] / (bias_cnt[grp] + 5.0)
                    q_row = np.clip(q_row + shr * bias_corr[grp], 0.0, 1.0)

                if policy_type == "pathwise":
                    # Remaining-budget dynamic penalty (label-free adaptation of ADP-HT pacing)
                    b_rem = max(rem_budget / max(rem_steps, 1), 1e-8)
                    # Ratio pressure: when remaining budget per step < target_b, scale lambda up smoothly
                    pressure = target_b / b_rem
                    lam_eff = float(np.clip(lam * (pressure ** 1.5), 0.0, lam_max))
                    scores = q_row - lam_eff * C_select[t]
                else:
                    scores = q_row - lam * C_select[t]

                # If hard cap is enabled, avoid choosing a model whose predicted cost blatantly blows remaining budget
                if enforce_hard_cap and policy_type not in ("static",):
                    max_affordable = max(rem_budget - (rem_steps - 1) * c_fallback, c_fallback)
                    # Only mask if at least one model is affordable
                    afford = C_select[t] <= max_affordable * 1.15
                    if afford.any():
                        scores = np.where(afford, scores, -1e18)
                m_t = int(np.argmax(scores))

        c_t = float(stream.C_true[t, m_t])
        q_t = float(stream.Q_true[t, m_t])
        chosen[t] = m_t
        c_realized[t] = c_t
        q_realized[t] = q_t
        cum_cost += c_t

        # Online label oracle update (only active for diagnostic upper bound!)
        if online_label_oracle:
            grp = 1 if stream.is_ood[t] else 0
            err = q_t - stream.Q_hat[t, m_t]
            bias_cnt[grp, m_t] += 1.0
            bias_corr[grp, m_t] += (err - bias_corr[grp, m_t]) / bias_cnt[grp, m_t]

        # Label-free dual shadow-price update using ONLY realized dollar cost c_t!
        if policy_type == "pd_base":
            # Normalized subgradient: (c_t - b) / b scaled by eta / b
            step = (eta / scale_b) * ((c_t - target_b) / scale_b)
            lam = float(np.clip(lam + step, 0.0, lam_max))
        elif policy_type == "ema":
            # ParetoBandit-style EMA-smoothed cost excess pacing (label-free)
            ema_excess = (1.0 - ema_beta) * ema_excess + ema_beta * ((c_t - target_b) / scale_b)
            step = (eta / scale_b) * ema_excess
            lam = float(np.clip(lam + step, 0.0, lam_max))
        elif policy_type == "pathwise":
            # Pathwise pacing adjusts lam gently using instantaneous remaining-budget drift
            b_rem_next = max((total_budget - cum_cost) / max(T - t - 1, 1), 1e-8)
            step = (eta / scale_b) * ((c_t - b_rem_next) / scale_b)
            lam = float(np.clip(lam + step, 0.0, lam_max))
        # static, cheapest, strongest keep lam fixed

    id_mask = ~stream.is_ood
    ood_mask = stream.is_ood
    mean_q = float(q_realized.mean())
    mean_c = float(c_realized.mean())
    id_q = float(q_realized[id_mask].mean()) if id_mask.any() else float("nan")
    ood_q = float(q_realized[ood_mask].mean()) if ood_mask.any() else float("nan")
    id_c = float(c_realized[id_mask].mean()) if id_mask.any() else float("nan")
    ood_c = float(c_realized[ood_mask].mean()) if ood_mask.any() else float("nan")

    return {
        "mean_quality": mean_q,
        "id_quality": id_q,
        "ood_quality": ood_q,
        "mean_cost": mean_c,
        "id_cost": id_c,
        "ood_cost": ood_c,
        "target_b": float(target_b),
        "budget_ratio": float(mean_c / max(target_b, 1e-12)),
        "budget_violation_pct": float(max(0.0, (mean_c - target_b) / max(target_b, 1e-12)) * 100.0),
        "hard_cap_fallback_rate": float(forced_fallback.mean()),
        "mean_lambda": float(lam_trace.mean()),
        "max_lambda": float(lam_trace.max()),
        "final_lambda": float(lam_trace[-1]),
        "mean_alpha_id": float(alphas[id_mask].mean()) if id_mask.any() else float("nan"),
        "mean_alpha_ood": float(alphas[ood_mask].mean()) if ood_mask.any() else float("nan"),
        "chosen": chosen,
        "lam_trace": lam_trace,
        "c_realized": c_realized,
        "q_realized": q_realized,
    }
