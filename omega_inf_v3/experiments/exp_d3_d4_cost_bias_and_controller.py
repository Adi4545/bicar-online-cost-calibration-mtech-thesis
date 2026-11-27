#!/usr/bin/env python3
"""D3 (Routing-Aware Cost Calibration) & D4 (Budget Controller) Dev-Only Investigation.

STRICT QUARANTINE & DEV-ONLY SCOPE:
  - Uses ONLY split_seed=101 dev folds:
      * SPROUT-o3mini (RAGBench LODO, split 101)
      * RouterBench-0shot (MBPP LODO, split 101)
      * LLMRouterBench-Frontier (HLE LODO + dev25 ID, split 101)
      * AutoBench-2026-10 (Dev25 fold, split 101)
  - Never accesses {202, 303} or sealed folds.
  - Writes strictly inside omega_inf_v3/results/:
      * d3_cost_bias_dev.csv
      * d4_controller_dev.csv
"""
from __future__ import annotations

import os
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rescue.run_rescue_experiments import (
    build_id_stream_for_bb,
    build_lodo_stream_for_bb,
    prepare_fold_multi_backbone,
)
from src.data.loaders import (
    load_autobench_contextual,
    load_routerbench,
    load_sprout_with_tokens,
)
from src.features.featurizer import PromptFeaturizer
from src.models.predictors import ExAnteRoutingPredictors
from src.routing.policies import (
    StreamBatch,
    build_stream,
    calibrate_static_lambda,
    solve_offline_lp_oracle,
)
from path_b.src.stats import price_cut_discovery_delay, shock_recovery_steps

from omega_inf_v2.src.calibrators_alt import BaseOnlineCalibrator, build_calibrator
from omega_inf_v2.src.fresh_loaders_v2 import load_llmrouterbench_frontier
from omega_inf_v2.src.router_v2 import run_omega_v2_policy
from omega_inf_v2.src.stats_v2 import budget_tail_summary, matched_spend_pareto_delta

OUT_DIR = ROOT / "omega_inf_v3" / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def run_d3_d4_policy(
    stream: StreamBatch,
    X_ctx: np.ndarray,
    target_b: float,
    cheapest_idx: int,
    prior_c_mean: np.ndarray | float,
    lambda_init: float,
    calibrator: Optional[BaseOnlineCalibrator] = None,
    calibrator_name: str = "EWMA-PM",
    # D3 routing-aware cost transform
    cost_transform: str = "none",
    cost_param: float = 0.0,
    var_gamma: float = 0.95,
    var_reg: float = 2.0,
    # D4 budget controller parameters
    pacer: str = "pd_base",
    eta: float = 0.02,
    ema_beta: float = 0.10,
    path_exp: float = 1.5,
    horizon_damp: float = 25.0,
    lam_scale: float = 1.0,
    lam0_mult: float = 1.0,
    warmup: int = 0,
    warmup_mode: str = "freeze_lam_guard",
    enforce_reserve_guard: bool = True,
    clip_y: float = 3.0,
) -> Dict[str, object]:
    """Unified causal, quality-label-free online router supporting D3 cost transforms and D4 pacers.

    When called with defaults (cost_transform='none', pacer='pd_base', eta=0.02, lam_scale=1.0,
    lam0_mult=1.0, warmup=0), this matches `run_omega_v2_policy` bit-for-bit.
    """
    T, M = stream.Q_true.shape
    X_arr = np.asarray(X_ctx, dtype=np.float64)
    p_dim = X_arr.shape[1] + 1
    Psi = np.empty((T, p_dim), dtype=np.float64)
    Psi[:, 0] = 1.0
    Psi[:, 1:] = X_arr

    cal = calibrator if calibrator is not None else build_calibrator(calibrator_name, n_models=M, p_dim=p_dim)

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
    lam_max = (100.0 / scale_b) * lam_scale
    lam_min = 0.001 / scale_b if pacer == "mirror_descent_exp" else 0.0
    lam = float(np.clip(lambda_init * lam0_mult * lam_scale, lam_min, lam_max))
    ema_excess = 0.0
    cum_cost = 0.0

    # Online per-model variance tracker of clipped log-cost residuals (for D3 var_inflate)
    var_cnt = np.zeros(M, dtype=np.float64)
    var_sum = np.zeros(M, dtype=np.float64)
    s2_m = np.zeros(M, dtype=np.float64)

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

        in_warmup = t < warmup
        if in_warmup and warmup_mode == "freeze_cal_guard":
            delta_pred = np.zeros(M, dtype=np.float64)
        else:
            delta_pred = cal.predict_log_corr(psi)
        c_eff = C_hat_arr[t] * np.exp(delta_pred)

        # D3 Routing-Aware Cost Transform (strictly ex-ante; only affects decision scoring)
        if cost_transform == "none":
            c_adj = c_eff
        elif cost_transform == "uniform_mult":
            c_adj = (1.0 + cost_param) * c_eff
        elif cost_transform == "expensive_step":
            med_c = float(np.median(c_eff))
            c_adj = c_eff * (1.0 + cost_param * (c_eff > med_c).astype(np.float64))
        elif cost_transform == "convex_cost":
            c_adj = c_eff * ((np.maximum(c_eff, 1e-12) / max(target_b, 1e-8)) ** cost_param)
        elif cost_transform == "close_call_qgap":
            if M >= 2:
                q_s = np.sort(Q_hat_arr[t])
                q_gap = float(q_s[-1] - q_s[-2])
            else:
                q_gap = 1.0
            if q_gap < 0.05:
                c_adj = c_eff * (1.0 + cost_param * (1.0 - q_gap / 0.05))
            else:
                c_adj = c_eff
        elif cost_transform == "close_call_score_margin":
            if M >= 2:
                s0 = Q_hat_arr[t] - lam * c_eff
                s_s = np.sort(s0)
                mu0 = float(s_s[-1] - s_s[-2]) / max(abs(float(np.max(Q_hat_arr[t]))), 1e-3)
            else:
                mu0 = 1.0
            if mu0 < 0.05:
                c_adj = c_eff * (1.0 + cost_param * (1.0 - max(mu0, 0.0) / 0.05))
            else:
                c_adj = c_eff
        elif cost_transform == "var_inflate":
            c_adj = c_eff * np.exp(cost_param * np.sqrt(s2_m))
        elif cost_transform == "var_jensen05":
            c_adj = c_eff * np.exp(cost_param * s2_m)
        elif cost_transform == "budget_pressure_uniform":
            spend_rate = (cum_cost / t) if t > 0 else target_b
            press = min(max(0.0, (spend_rate - target_b) / max(target_b, 1e-8)), 2.0)
            c_adj = c_eff * (1.0 + cost_param * press)
        elif cost_transform == "budget_pressure_expensive":
            spend_rate = (cum_cost / t) if t > 0 else target_b
            press = min(max(0.0, (spend_rate - target_b) / max(target_b, 1e-8)), 2.0)
            med_c = float(np.median(c_eff))
            c_adj = c_eff * (1.0 + cost_param * press * (c_eff > med_c).astype(np.float64))
        else:
            raise ValueError(f"Unknown cost_transform: {cost_transform!r}")

        guard_active = enforce_reserve_guard and not in_warmup
        if guard_active and rem_budget <= (rem_steps - 1) * c_fallback + 0.5 * c_fallback:
            m_t = cheapest_idx
            forced_fb[t] = True
            c_eff_chosen = float(C_hat_arr[t, cheapest_idx])
            mu_norm = 1.0
        else:
            if pacer == "pathwise":
                b_rem = max(rem_budget / max(rem_steps, 1), 1e-8)
                lam_eff = float(np.clip(lam * ((target_b / b_rem) ** path_exp), 0.0, lam_max))
                scores = Q_hat_arr[t] - lam_eff * c_adj
            else:
                scores = Q_hat_arr[t] - lam * c_adj

            if guard_active:
                max_aff = max(rem_budget - (rem_steps - 1) * c_fallback, c_fallback)
                aff_mask = c_eff <= max_aff * 1.15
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

        # Update online variance tracker using ex-ante log prediction residual
        e_var = y_r - float(delta_pred[m_t])
        var_cnt[m_t] = var_gamma * var_cnt[m_t] + 1.0
        var_sum[m_t] = var_gamma * var_sum[m_t] + e_var * e_var
        s2_m[m_t] = var_sum[m_t] / (var_cnt[m_t] + var_reg)

        cal.update(m_t=m_t, psi=psi, y_r=y_r, t=t, mu_norm=mu_norm)

        # D4 Budget Controller / Pacer step
        if not in_warmup:
            if pacer == "pd_base":
                step = (eta * lam_scale / scale_b) * ((c_t - target_b) / scale_b)
                lam = float(np.clip(lam + step, 0.0, lam_max))
            elif pacer == "static_lam":
                pass
            elif pacer == "ema":
                ema_excess = (1.0 - ema_beta) * ema_excess + ema_beta * ((c_t - target_b) / scale_b)
                step = (eta / scale_b) * ema_excess
                lam = float(np.clip(lam + step, 0.0, lam_max))
            elif pacer == "pathwise":
                b_rem_next = max((total_budget - cum_cost) / max(T - t - 1, 1), 1e-8)
                step = (eta / scale_b) * ((c_t - b_rem_next) / scale_b)
                lam = float(np.clip(lam + step, 0.0, lam_max))
            elif pacer == "mirror_descent_exp":
                exponent = float(np.clip(eta * ((c_t - target_b) / scale_b), -10.0, 10.0))
                lam = float(np.clip(lam * np.exp(exponent), lam_min, lam_max))
            elif pacer == "horizon_aware_pd":
                b_rem_damped = float(
                    np.clip(
                        target_b - (cum_cost - (t + 1) * target_b) / (max(T - t - 1, 0) + horizon_damp),
                        0.25 * target_b,
                        2.0 * target_b,
                    )
                )
                step = (eta / scale_b) * ((c_t - b_rem_damped) / scale_b)
                lam = float(np.clip(lam + step, 0.0, lam_max))
            else:
                raise ValueError(f"Unknown pacer: {pacer!r}")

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
        "std_lambda": float(np.std(lam_trace)),
        "max_lambda": float(np.max(lam_trace)),
        "lam_range": float(np.max(lam_trace) - np.min(lam_trace)),
        "chosen": chosen,
        "c_real": c_real,
        "q_real": q_real,
        "lam_trace": lam_trace,
    }


def solve_oracle_static_lambda_for_router(
    stream: StreamBatch,
    X_ctx: np.ndarray,
    target_b: float,
    cheapest_idx: int,
    prior_c_mean: np.ndarray,
    calibrator_name: str,
) -> float:
    """Clairvoyant constant lambda* found via bisection on the stream with eta=0."""
    M = stream.Q_true.shape[1]
    p_dim = X_ctx.shape[1] + 1
    if calibrator_name == "PD-Base":
        # Exact vectorized check when calibrator is identity
        return calibrate_static_lambda(stream.Q_hat, stream.C_hat, stream.C_true, target_b, cheapest_idx)

    # Check lam = 0
    res0 = run_d3_d4_policy(
        stream, X_ctx, target_b, cheapest_idx, prior_c_mean,
        lambda_init=0.0, calibrator=build_calibrator(calibrator_name, M, p_dim),
        pacer="static_lam", eta=0.0,
    )
    if res0["mean_cost"] <= target_b:
        return 0.0

    lo = 0.0
    hi = 50.0 / max(target_b, 1e-6)
    for _ in range(8):
        res_hi = run_d3_d4_policy(
            stream, X_ctx, target_b, cheapest_idx, prior_c_mean,
            lambda_init=hi, calibrator=build_calibrator(calibrator_name, M, p_dim),
            pacer="static_lam", eta=0.0,
        )
        if res_hi["mean_cost"] <= target_b:
            break
        hi *= 4.0
        if hi > 1e8:
            break

    for _ in range(18):
        mid = 0.5 * (lo + hi)
        res_m = run_d3_d4_policy(
            stream, X_ctx, target_b, cheapest_idx, prior_c_mean,
            lambda_init=mid, calibrator=build_calibrator(calibrator_name, M, p_dim),
            pacer="static_lam", eta=0.0,
        )
        if res_m["mean_cost"] > target_b:
            lo = mid
        else:
            hi = mid
    return float(hi)


def _prepare_frontier_dev25_fold(sp_seed: int = 101) -> Dict[str, object]:
    """Prepare strictly dev25 split=101 on LLMRouterBench-Frontier (HLE LODO + 50/25/25 ID split)."""
    ds = load_llmrouterbench_frontier()
    ood_mask = ds.domains == "hle"
    id_idx = np.where(~ood_mask)[0]
    ood_idx = np.where(ood_mask)[0]

    rng = np.random.default_rng(sp_seed)
    id_hashes = pd.Series(ds.prompt_hashes[id_idx]).unique()
    rng.shuffle(id_hashes)
    n_u = len(id_hashes)
    n_tr_all = int(round(0.50 * n_u))
    n_dv = int(round(0.25 * n_u))
    n_tr = int(round(0.80 * n_tr_all))

    h_tr = set(id_hashes[:n_tr])
    h_va = set(id_hashes[n_tr:n_tr_all])
    h_dv = set(id_hashes[n_tr_all : n_tr_all + n_dv])
    used_h = set(id_hashes)

    tr = np.array([i for i in id_idx if ds.prompt_hashes[i] in h_tr], dtype=np.int64)
    va = np.array([i for i in id_idx if ds.prompt_hashes[i] in h_va], dtype=np.int64)
    te_id = np.array([i for i in id_idx if ds.prompt_hashes[i] in h_dv], dtype=np.int64)
    te_oo = np.array([i for i in ood_idx if ds.prompt_hashes[i] not in used_h], dtype=np.int64)

    assert len(set(ds.prompt_hashes[tr]) & set(ds.prompt_hashes[te_id])) == 0
    assert len(set(ds.prompt_hashes[va]) & set(ds.prompt_hashes[te_id])) == 0

    pf = PromptFeaturizer(max_features=10000, svd_dim=48, ctx_svd_dim=8, ngram_range=(1, 2), random_state=sp_seed)
    f_tr = pf.fit_transform_all(ds.prompts[tr])
    f_va = pf.transform_all(ds.prompts[va])
    f_id = pf.transform_all(ds.prompts[te_id])
    f_oo = pf.transform_all(ds.prompts[te_oo])

    prior_q = ds.Q[tr].mean(axis=0)
    prior_c = ds.C[tr].mean(axis=0)
    c0, s0 = int(np.argmin(prior_c)), int(np.argmax(prior_q))

    preds_by_bb: Dict[str, Dict[str, np.ndarray]] = {}
    for bb in ("ridge_dense", "hgb"):
        pred = ExAnteRoutingPredictors(backbone=bb, alpha_q=3.0, alpha_c=3.0, n_ensemble=1, random_state=sp_seed)
        pred.fit(f_tr, ds.Q[tr], ds.C[tr])
        preds_by_bb[bb] = {
            "Qh_va": pred.predict_quality(f_va),
            "Ch_va": pred.predict_cost(f_va),
            "Qh_id": pred.predict_quality(f_id),
            "Ch_id": pred.predict_cost(f_id),
            "Qh_oo": pred.predict_quality(f_oo),
            "Ch_oo": pred.predict_cost(f_oo),
        }

    return {
        "dataset": ds.name,
        "model_names": list(ds.model_names),
        "c0": c0,
        "s0": s0,
        "prior_q": prior_q,
        "prior_c": prior_c,
        "C_va": ds.C[va],
        "Q_id": ds.Q[te_id],
        "C_id": ds.C[te_id],
        "Xctx_id": f_id["bicar_ctx"],
        "Q_oo": ds.Q[te_oo],
        "C_oo": ds.C[te_oo],
        "Xctx_oo": f_oo["bicar_ctx"],
        "preds_by_bb": preds_by_bb,
    }


def _prepare_autobench_dev25_fold(sp_seed: int = 101) -> Dict[str, object]:
    """Prepare strictly Dev25 split=101 on AutoBench-2026-10 (matching stage2/stage3b)."""
    ds_ab = load_autobench_contextual()
    rng = np.random.default_rng(sp_seed)
    perm = rng.permutation(ds_ab.n_samples)
    n_tr = int(round(0.50 * ds_ab.n_samples))
    n_dv = int(round(0.25 * ds_ab.n_samples))
    ab_tr_all = perm[:n_tr]
    ab_tr = ab_tr_all[: int(round(0.8 * len(ab_tr_all)))]
    ab_va = ab_tr_all[int(round(0.8 * len(ab_tr_all))) :]
    ab_dev = perm[n_tr : n_tr + n_dv]

    feat = PromptFeaturizer(max_features=5000, svd_dim=32, ctx_svd_dim=8, random_state=sp_seed)
    f_tr = feat.fit_transform_all(ds_ab.prompts[ab_tr])
    f_va = feat.transform_all(ds_ab.prompts[ab_va])
    f_dv = feat.transform_all(ds_ab.prompts[ab_dev])

    prior_c = ds_ab.C[ab_tr].mean(axis=0)
    prior_q = ds_ab.Q[ab_tr].mean(axis=0)
    c0, s0 = int(np.argmin(prior_c)), int(np.argmax(prior_q))

    preds_by_bb: Dict[str, Dict[str, np.ndarray]] = {}
    for bb in ("ridge_dense", "hgb"):
        pred = ExAnteRoutingPredictors(backbone=bb, alpha_q=10.0, alpha_c=10.0, n_ensemble=1, random_state=sp_seed)
        pred.fit(f_tr, ds_ab.Q[ab_tr], ds_ab.C[ab_tr])
        preds_by_bb[bb] = {
            "Qh_va": pred.predict_quality(f_va),
            "Ch_va": pred.predict_cost(f_va),
            "Qh_id": pred.predict_quality(f_dv),
            "Ch_id": pred.predict_cost(f_dv),
            "Qh_oo": pred.predict_quality(f_dv),
            "Ch_oo": pred.predict_cost(f_dv),
        }

    return {
        "dataset": ds_ab.name,
        "model_names": list(ds_ab.model_names),
        "c0": c0,
        "s0": s0,
        "prior_q": prior_q,
        "prior_c": prior_c,
        "C_va": ds_ab.C[ab_va],
        "Q_id": ds_ab.Q[ab_dev],
        "C_id": ds_ab.C[ab_dev],
        "Xctx_id": f_dv["bicar_ctx"],
        "Q_oo": ds_ab.Q[ab_dev],
        "C_oo": ds_ab.C[ab_dev],
        "Xctx_oo": f_dv["bicar_ctx"],
        "preds_by_bb": preds_by_bb,
    }


def _build_d3_configs() -> List[Dict[str, object]]:
    """Build D3 / B2 routing-aware cost calibration sweep configurations."""
    cfgs: List[Dict[str, object]] = [
        {"config_name": "PD-Base", "cal": "PD-Base", "family": "Baseline", "param_str": "base", "cost_transform": "none", "cost_param": 0.0, "eta": 0.02, "lam_scale": 1.0},
        {"config_name": "EWMA-PM", "cal": "EWMA-PM", "family": "Baseline", "param_str": "base", "cost_transform": "none", "cost_param": 0.0, "eta": 0.02, "lam_scale": 1.0},
        {"config_name": "SignRun-EWMA", "cal": "SignRun-EWMA", "family": "Baseline", "param_str": "base", "cost_transform": "none", "cost_param": 0.0, "eta": 0.02, "lam_scale": 1.0},
        # Lambda / eta tuning controls on EWMA-PM
        {"config_name": "EWMA-PM|lam_eta_x0.85", "cal": "EWMA-PM", "family": "LamEtaTuned_Control", "param_str": "scale=0.85", "cost_transform": "none", "cost_param": 0.0, "eta": 0.02, "lam_scale": 0.85},
        {"config_name": "EWMA-PM|lam_eta_x1.20", "cal": "EWMA-PM", "family": "LamEtaTuned_Control", "param_str": "scale=1.20", "cost_transform": "none", "cost_param": 0.0, "eta": 0.02, "lam_scale": 1.20},
        {"config_name": "EWMA-PM|eta_0.005", "cal": "EWMA-PM", "family": "LamEtaTuned_Control", "param_str": "eta=0.005", "cost_transform": "none", "cost_param": 0.0, "eta": 0.005, "lam_scale": 1.0},
        {"config_name": "EWMA-PM|eta_0.05", "cal": "EWMA-PM", "family": "LamEtaTuned_Control", "param_str": "eta=0.05", "cost_transform": "none", "cost_param": 0.0, "eta": 0.05, "lam_scale": 1.0},
    ]

    for base_cal in ("EWMA-PM", "SignRun-EWMA"):
        # 1. Uniform multiplier control: alpha in {-0.15, +0.10, +0.20, +0.30} (0.0 is baseline)
        for alpha in (-0.15, 0.10, 0.20, 0.30):
            cfgs.append({
                "config_name": f"{base_cal}|UnifMult({alpha:+.2f})",
                "cal": base_cal, "family": "D3_1_UniformMult", "param_str": f"alpha={alpha:+.2f}",
                "cost_transform": "uniform_mult", "cost_param": alpha, "eta": 0.02, "lam_scale": 1.0,
            })
        # 2a. Expensive-arm step penalty: alpha in {0.10, 0.20, 0.30}
        for alpha in (0.10, 0.20, 0.30):
            cfgs.append({
                "config_name": f"{base_cal}|ExpStep({alpha:.2f})",
                "cal": base_cal, "family": "D3_2a_ExpensiveStep", "param_str": f"alpha={alpha:.2f}",
                "cost_transform": "expensive_step", "cost_param": alpha, "eta": 0.02, "lam_scale": 1.0,
            })
        # 2b. Super-linear convex penalty: beta in {0.05, 0.15, 0.25}
        for beta in (0.05, 0.15, 0.25):
            cfgs.append({
                "config_name": f"{base_cal}|Convex({beta:.2f})",
                "cal": base_cal, "family": "D3_2b_ConvexCost", "param_str": f"beta={beta:.2f}",
                "cost_transform": "convex_cost", "cost_param": beta, "eta": 0.02, "lam_scale": 1.0,
            })
        # 3. Margin-sensitive close-call cost inflation
        for alpha in (0.20, 0.50):
            cfgs.append({
                "config_name": f"{base_cal}|CloseCallQGap({alpha:.2f})",
                "cal": base_cal, "family": "D3_3_CloseCallQGap", "param_str": f"alpha={alpha:.2f}",
                "cost_transform": "close_call_qgap", "cost_param": alpha, "eta": 0.02, "lam_scale": 1.0,
            })
            cfgs.append({
                "config_name": f"{base_cal}|CloseCallScore({alpha:.2f})",
                "cal": base_cal, "family": "D3_3_CloseCallScore", "param_str": f"alpha={alpha:.2f}",
                "cost_transform": "close_call_score_margin", "cost_param": alpha, "eta": 0.02, "lam_scale": 1.0,
            })
        # 4. Variance-aware cost inflation: exp(k * sqrt(s2_m)), k in {0.15, 0.30, 0.50} + Jensen 0.5*s2
        for k in (0.15, 0.30, 0.50):
            cfgs.append({
                "config_name": f"{base_cal}|VarInflate(k={k:.2f})",
                "cal": base_cal, "family": "D3_4_VarInflate", "param_str": f"k={k:.2f}",
                "cost_transform": "var_inflate", "cost_param": k, "eta": 0.02, "lam_scale": 1.0,
            })
        cfgs.append({
            "config_name": f"{base_cal}|VarJensen(0.50)",
            "cal": base_cal, "family": "D3_4_VarJensen", "param_str": "c=0.50",
            "cost_transform": "var_jensen05", "cost_param": 0.50, "eta": 0.02, "lam_scale": 1.0,
        })
        # 5. Budget-pressure cost scaling
        for alpha in (0.50, 1.00):
            cfgs.append({
                "config_name": f"{base_cal}|PressUnif({alpha:.2f})",
                "cal": base_cal, "family": "D3_5_BudgetPressUnif", "param_str": f"alpha={alpha:.2f}",
                "cost_transform": "budget_pressure_uniform", "cost_param": alpha, "eta": 0.02, "lam_scale": 1.0,
            })
            cfgs.append({
                "config_name": f"{base_cal}|PressExp({alpha:.2f})",
                "cal": base_cal, "family": "D3_5_BudgetPressExp", "param_str": f"alpha={alpha:.2f}",
                "cost_transform": "budget_pressure_expensive", "cost_param": alpha, "eta": 0.02, "lam_scale": 1.0,
            })
    return cfgs


def _build_d4_configs() -> List[Dict[str, object]]:
    """Build D4 / B4 budget controller sweep configurations (on both EWMA-PM and PD-Base)."""
    cfgs: List[Dict[str, object]] = []
    for base_cal in ("EWMA-PM", "PD-Base"):
        # 1a. pd_base across eta
        for eta in (0.002, 0.005, 0.01, 0.02, 0.05, 0.10, 0.20):
            cfgs.append({
                "config_name": f"{base_cal}|pd_base(eta={eta:g})",
                "cal": base_cal, "family": "D4_1_PDBase", "param_str": f"eta={eta:g}",
                "pacer": "pd_base", "eta": eta, "ema_beta": 0.10, "path_exp": 1.5,
                "horizon_damp": 25.0, "lam0_mult": 1.0, "warmup": 0, "warmup_mode": "freeze_lam_guard",
            })
        # 1b. static_lam & oracle_static_lam*
        cfgs.append({
            "config_name": f"{base_cal}|static_lam(val)",
            "cal": base_cal, "family": "D4_1_StaticLam", "param_str": "val_init",
            "pacer": "static_lam", "eta": 0.0, "ema_beta": 0.10, "path_exp": 1.5,
            "horizon_damp": 25.0, "lam0_mult": 1.0, "warmup": 0, "warmup_mode": "freeze_lam_guard",
        })
        cfgs.append({
            "config_name": f"{base_cal}|oracle_static_lam*",
            "cal": base_cal, "family": "D4_1_OracleStaticLam", "param_str": "clairvoyant_lam*",
            "pacer": "oracle_static_lam", "eta": 0.0, "ema_beta": 0.10, "path_exp": 1.5,
            "horizon_damp": 25.0, "lam0_mult": 1.0, "warmup": 0, "warmup_mode": "freeze_lam_guard",
        })
        # 1c. ema across ema_beta
        for beta in (0.05, 0.10, 0.25):
            cfgs.append({
                "config_name": f"{base_cal}|ema(beta={beta:.2f})",
                "cal": base_cal, "family": "D4_1_EMA", "param_str": f"beta={beta:.2f}",
                "pacer": "ema", "eta": 0.02, "ema_beta": beta, "path_exp": 1.5,
                "horizon_damp": 25.0, "lam0_mult": 1.0, "warmup": 0, "warmup_mode": "freeze_lam_guard",
            })
        # 1d. pathwise across exponents
        for pexp in (0.5, 1.0, 1.5):
            cfgs.append({
                "config_name": f"{base_cal}|pathwise(exp={pexp:.1f})",
                "cal": base_cal, "family": "D4_1_Pathwise", "param_str": f"exp={pexp:.1f}",
                "pacer": "pathwise", "eta": 0.02, "ema_beta": 0.10, "path_exp": pexp,
                "horizon_damp": 25.0, "lam0_mult": 1.0, "warmup": 0, "warmup_mode": "freeze_lam_guard",
            })
        # 1e. mirror_descent_exp
        for eta_md in (0.01, 0.02, 0.05, 0.10):
            cfgs.append({
                "config_name": f"{base_cal}|mirror_exp(eta={eta_md:g})",
                "cal": base_cal, "family": "D4_1_MirrorDescentExp", "param_str": f"eta={eta_md:g}",
                "pacer": "mirror_descent_exp", "eta": eta_md, "ema_beta": 0.10, "path_exp": 1.5,
                "horizon_damp": 25.0, "lam0_mult": 1.0, "warmup": 0, "warmup_mode": "freeze_lam_guard",
            })
        # 1f. horizon_aware_pd
        for eta_h, hd in ((0.02, 25.0), (0.05, 25.0), (0.02, 50.0)):
            cfgs.append({
                "config_name": f"{base_cal}|horizon_pd(eta={eta_h:g},H={int(hd)})",
                "cal": base_cal, "family": "D4_1_HorizonAwarePD", "param_str": f"eta={eta_h:g},H={int(hd)}",
                "pacer": "horizon_aware_pd", "eta": eta_h, "ema_beta": 0.10, "path_exp": 1.5,
                "horizon_damp": hd, "lam0_mult": 1.0, "warmup": 0, "warmup_mode": "freeze_lam_guard",
            })
        # 2a. Initial lambda_0 sensitivity (1.0 is pd_base eta=0.02)
        for lm in (0.0, 0.5, 2.0):
            cfgs.append({
                "config_name": f"{base_cal}|lam0_x{lm:g}",
                "cal": base_cal, "family": "D4_2_Lam0Sens", "param_str": f"lam0_mult={lm:g}",
                "pacer": "pd_base", "eta": 0.02, "ema_beta": 0.10, "path_exp": 1.5,
                "horizon_damp": 25.0, "lam0_mult": lm, "warmup": 0, "warmup_mode": "freeze_lam_guard",
            })
        # 2b. Warmup gating (0 is pd_base eta=0.02)
        for wm_steps in (20, 50):
            cfgs.append({
                "config_name": f"{base_cal}|warmup_lam_guard({wm_steps})",
                "cal": base_cal, "family": "D4_2_WarmupLamGuard", "param_str": f"W={wm_steps}",
                "pacer": "pd_base", "eta": 0.02, "ema_beta": 0.10, "path_exp": 1.5,
                "horizon_damp": 25.0, "lam0_mult": 1.0, "warmup": wm_steps, "warmup_mode": "freeze_lam_guard",
            })
            cfgs.append({
                "config_name": f"{base_cal}|warmup_cal_guard({wm_steps})",
                "cal": base_cal, "family": "D4_2_WarmupCalGuard", "param_str": f"W={wm_steps}",
                "pacer": "pd_base", "eta": 0.02, "ema_beta": 0.10, "path_exp": 1.5,
                "horizon_damp": 25.0, "lam0_mult": 1.0, "warmup": wm_steps, "warmup_mode": "freeze_cal_guard",
            })
    return cfgs


def _verify_equivalences(fold_sp: Dict[str, object]) -> None:
    """Verify (1) exact bit-identity with run_omega_v2_policy and (2) UniformMult == (lam0, eta, lam_max) rescaling."""
    st, X_ctx = build_lodo_stream_for_bb(fold_sp, "ridge_dense", T=400, pi_ood=0.40, schedule="mixed_uniform", seed=99)
    pc, c0, s0 = fold_sp["prior_c"], int(fold_sp["c0"]), int(fold_sp["s0"])
    b = float(pc[c0] + 0.20 * (pc[s0] - pc[c0]))
    pr = fold_sp["preds_by_bb"]["ridge_dense"]
    lam0 = calibrate_static_lambda(pr["Qh_va"], pr["Ch_va"], fold_sp["C_va"], b, c0)
    M = st.Q_true.shape[1]
    p_dim = X_ctx.shape[1] + 1

    r_v2 = run_omega_v2_policy(st, X_ctx, b, c0, pc, lam0, calibrator=build_calibrator("EWMA-PM", M, p_dim), eta=0.02)
    r_v3 = run_d3_d4_policy(st, X_ctx, b, c0, pc, lam0, calibrator=build_calibrator("EWMA-PM", M, p_dim), eta=0.02)
    assert np.max(np.abs(r_v2["q_real"] - r_v3["q_real"])) == 0.0
    assert np.max(np.abs(r_v2["c_real"] - r_v3["c_real"])) == 0.0
    assert np.array_equal(r_v2["chosen"], r_v3["chosen"])

    # Exact UniformMult(alpha) == (lam0*(1+alpha), eta*(1+alpha), lam_max*(1+alpha)) equivalence
    for alpha in (-0.15, 0.20):
        r_mult = run_d3_d4_policy(
            st, X_ctx, b, c0, pc, lam0, calibrator=build_calibrator("EWMA-PM", M, p_dim),
            cost_transform="uniform_mult", cost_param=alpha, eta=0.02, lam_scale=1.0,
        )
        r_lam = run_d3_d4_policy(
            st, X_ctx, b, c0, pc, lam0, calibrator=build_calibrator("EWMA-PM", M, p_dim),
            cost_transform="none", cost_param=0.0, eta=0.02, lam_scale=(1.0 + alpha),
        )
        q_diff = float(np.max(np.abs(r_mult["q_real"] - r_lam["q_real"])))
        c_diff = float(np.max(np.abs(r_mult["c_real"] - r_lam["c_real"])))
        assert q_diff <= 1e-12 and c_diff <= 1e-12, f"Equivalence check failed for alpha={alpha}: q_diff={q_diff}, c_diff={c_diff}"
    print("[SELF-CHECK PASS] Bit-identity with run_omega_v2_policy and exact UniformMult <-> (lam0, eta, lam_max) rescaling equivalence verified.", flush=True)


def _run_dataset_worker(ds_key: str) -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    """Build dev split 101 streams and evaluate all D3 & D4 configs for one dataset."""
    t_start = time.perf_counter()
    if ds_key == "SPROUT":
        ds = load_sprout_with_tokens()[0]
        fold = prepare_fold_multi_backbone(ds, "RAGBench", 101, backbones=("ridge_dense", "hgb"))
        bfs = (0.05, 0.10, 0.20, 0.35, 0.50)
        regimes = ("ID", "LODO", "Price_5x", "Price_Cut025", "Combined")
        T = 1000
        hike_arm = ds.model_names.index("openai-gpt-4o-mini")
        cut_arm = ds.model_names.index("openai-gpt-4o")
        seed_base = 1000
    elif ds_key == "RouterBench":
        ds = load_routerbench(variant="0shot")
        fold = prepare_fold_multi_backbone(ds, "MBPP", 101, backbones=("ridge_dense", "hgb"))
        bfs = (0.05, 0.10, 0.20, 0.35, 0.50)
        regimes = ("ID", "LODO", "Price_5x", "Price_Cut025", "Combined")
        T = 1000
        hike_arm = ds.model_names.index("zero-one-ai/Yi-34B-Chat")
        cut_arm = ds.model_names.index("gpt-4-1106-preview")
        seed_base = 2000
    elif ds_key == "Frontier_Dev25":
        fold = _prepare_frontier_dev25_fold(101)
        bfs = (0.05, 0.10, 0.20, 0.35, 0.50)
        regimes = ("ID", "LODO", "Price_5x", "Price_Cut025", "Combined")
        T = 800
        mnames = fold["model_names"]
        hike_arm = mnames.index("qwen3-235b-a22b-2507")
        cut_arm = mnames.index("gpt-5")
        seed_base = 3000
    elif ds_key == "AutoBench_Dev25":
        fold = _prepare_autobench_dev25_fold(101)
        bfs = (0.03, 0.06, 0.10, 0.20)
        regimes = ("ID", "Price_5x", "Price_Cut025")
        T = 400
        mnames = fold["model_names"]
        hike_arm = mnames.index("Deepseek-v4-flash-0731")
        cut_arm = mnames.index("Gpt-5.6-luna")
        seed_base = 4000
    else:
        raise ValueError(ds_key)

    t_shock = T // 3
    pc, c0, s0 = fold["prior_c"], int(fold["c0"]), int(fold["s0"])
    d3_cfgs = _build_d3_configs()
    d4_cfgs = _build_d4_configs()

    d3_rows: List[Dict[str, object]] = []
    d4_rows: List[Dict[str, object]] = []

    for bb in ("ridge_dense", "hgb"):
        pr = fold["preds_by_bb"][bb]
        for bf in bfs:
            target_b = float(pc[c0] + bf * (pc[s0] - pc[c0]))
            lam0 = calibrate_static_lambda(pr["Qh_va"], pr["Ch_va"], fold["C_va"], target_b, c0)
            for reg in regimes:
                for seed in (0, 1):
                    if reg in ("LODO", "Combined"):
                        st_base, X_ctx = build_lodo_stream_for_bb(fold, bb, T=T, pi_ood=0.40, schedule="mixed_uniform", seed=seed + seed_base)
                    else:
                        st_base, X_ctx = build_id_stream_for_bb(fold, bb, T=T, seed=seed + seed_base + 50)

                    C_mod = st_base.C_true.copy()
                    h_arm = c_arm = pre_post = None
                    if reg in ("Price_5x", "Combined"):
                        C_mod[t_shock:, hike_arm] *= 5.0
                        h_arm = hike_arm
                        pre_post = t_shock
                    elif reg == "Price_Cut025":
                        C_mod[t_shock:, cut_arm] *= 0.25
                        c_arm = cut_arm
                        pre_post = t_shock

                    is_ood_arr = st_base.is_ood if reg == "LODO" else (
                        st_base.is_ood if reg == "Combined" else (np.arange(T) >= t_shock if pre_post is not None else st_base.is_ood)
                    )
                    st = StreamBatch(
                        st_base.indices, is_ood_arr, st_base.Q_true, C_mod,
                        st_base.Q_hat, st_base.C_hat, st_base.z_ood, st_base.ens_std,
                        f"{ds_key}_{reg}", st_base.pi_ood, seed,
                    )
                    M = st.Q_true.shape[1]
                    p_dim = X_ctx.shape[1] + 1
                    lp_oracle = solve_offline_lp_oracle(st.Q_true, st.C_true, target_b)

                    # Cache oracle static lam* per calibrator for D4
                    oracle_lam_cache: Dict[str, float] = {}

                    meta_base = {
                        "dataset": ds_key,
                        "regime": reg,
                        "backbone": bb,
                        "budget_frac": float(bf),
                        "target_b": target_b,
                        "seed": int(seed),
                        "offline_lp_q": float(lp_oracle["quality"]),
                        "lam_init_val": float(lam0),
                    }

                    # --- PART 1: D3 Cost-Bias Sweep ---
                    for cfg in d3_cfgs:
                        cal = build_calibrator(str(cfg["cal"]), M, p_dim=p_dim)
                        res = run_d3_d4_policy(
                            st, X_ctx, target_b, c0, pc, lam0,
                            calibrator=cal,
                            cost_transform=str(cfg["cost_transform"]),
                            cost_param=float(cfg["cost_param"]),
                            pacer="pd_base",
                            eta=float(cfg["eta"]),
                            lam_scale=float(cfg["lam_scale"]),
                        )
                        qr = np.asarray(res["q_real"], dtype=np.float64)
                        chosen = np.asarray(res["chosen"], dtype=np.int64)
                        pre_q = float(qr[:pre_post].mean()) if pre_post is not None else float("nan")
                        post_q = float(qr[pre_post:].mean()) if pre_post is not None else float(res["mean_quality"])
                        rec = float("nan")
                        if h_arm is not None:
                            rec = float(shock_recovery_steps(chosen, h_arm, t_shock))
                        elif c_arm is not None:
                            rec = float(price_cut_discovery_delay(chosen, c_arm, t_shock))
                        row = dict(meta_base)
                        row.update({
                            "config_name": cfg["config_name"],
                            "calibrator": cfg["cal"],
                            "family": cfg["family"],
                            "param_str": cfg["param_str"],
                            "mean_quality": float(res["mean_quality"]),
                            "id_quality": float(res["id_quality"]),
                            "ood_quality": float(res["ood_quality"]),
                            "pre_quality": pre_q,
                            "post_quality": post_q,
                            "mean_cost": float(res["mean_cost"]),
                            "budget_ratio": float(res["budget_ratio"]),
                            "hard_cap_fallback_rate": float(res["hard_cap_fallback_rate"]),
                            "log_cost_mae_raw": float(res["log_cost_mae_raw"]),
                            "log_cost_mae_cal": float(res["log_cost_mae_cal"]),
                            "dollar_mae_cal": float(res["dollar_mae_cal"]),
                            "mean_lambda": float(res["mean_lambda"]),
                            "final_lambda": float(res["final_lambda"]),
                            "std_lambda": float(res["std_lambda"]),
                            "max_lambda": float(res["max_lambda"]),
                            "lam_range": float(res["lam_range"]),
                            "recovery_or_delay_steps": rec,
                        })
                        d3_rows.append(row)

                    # --- PART 2: D4 Controller Sweep ---
                    for cfg in d4_cfgs:
                        cal_name = str(cfg["cal"])
                        pacer = str(cfg["pacer"])
                        if pacer == "oracle_static_lam":
                            if cal_name not in oracle_lam_cache:
                                oracle_lam_cache[cal_name] = solve_oracle_static_lambda_for_router(
                                    st, X_ctx, target_b, c0, pc, cal_name
                                )
                            lam_use = oracle_lam_cache[cal_name]
                            pacer_use = "static_lam"
                        else:
                            lam_use = lam0
                            pacer_use = pacer

                        cal = build_calibrator(cal_name, M, p_dim=p_dim)
                        res = run_d3_d4_policy(
                            st, X_ctx, target_b, c0, pc, lam_use,
                            calibrator=cal,
                            cost_transform="none",
                            cost_param=0.0,
                            pacer=pacer_use,
                            eta=float(cfg["eta"]),
                            ema_beta=float(cfg["ema_beta"]),
                            path_exp=float(cfg["path_exp"]),
                            horizon_damp=float(cfg["horizon_damp"]),
                            lam0_mult=float(cfg["lam0_mult"]),
                            warmup=int(cfg["warmup"]),
                            warmup_mode=str(cfg["warmup_mode"]),
                        )
                        qr = np.asarray(res["q_real"], dtype=np.float64)
                        chosen = np.asarray(res["chosen"], dtype=np.int64)
                        pre_q = float(qr[:pre_post].mean()) if pre_post is not None else float("nan")
                        post_q = float(qr[pre_post:].mean()) if pre_post is not None else float(res["mean_quality"])
                        rec = float("nan")
                        if h_arm is not None:
                            rec = float(shock_recovery_steps(chosen, h_arm, t_shock))
                        elif c_arm is not None:
                            rec = float(price_cut_discovery_delay(chosen, c_arm, t_shock))
                        row = dict(meta_base)
                        row.update({
                            "config_name": cfg["config_name"],
                            "calibrator": cal_name,
                            "family": cfg["family"],
                            "param_str": cfg["param_str"],
                            "pacer": pacer,
                            "eta": float(cfg["eta"]),
                            "oracle_lam_star": float(oracle_lam_cache.get(cal_name, np.nan)),
                            "mean_quality": float(res["mean_quality"]),
                            "id_quality": float(res["id_quality"]),
                            "ood_quality": float(res["ood_quality"]),
                            "pre_quality": pre_q,
                            "post_quality": post_q,
                            "mean_cost": float(res["mean_cost"]),
                            "budget_ratio": float(res["budget_ratio"]),
                            "hard_cap_fallback_rate": float(res["hard_cap_fallback_rate"]),
                            "log_cost_mae_raw": float(res["log_cost_mae_raw"]),
                            "log_cost_mae_cal": float(res["log_cost_mae_cal"]),
                            "dollar_mae_cal": float(res["dollar_mae_cal"]),
                            "mean_lambda": float(res["mean_lambda"]),
                            "final_lambda": float(res["final_lambda"]),
                            "std_lambda": float(res["std_lambda"]),
                            "max_lambda": float(res["max_lambda"]),
                            "lam_range": float(res["lam_range"]),
                            "recovery_or_delay_steps": rec,
                        })
                        d4_rows.append(row)

    print(f"  [DONE {ds_key}] D3 rows={len(d3_rows)}, D4 rows={len(d4_rows)} in {time.perf_counter() - t_start:.1f}s", flush=True)
    return d3_rows, d4_rows


def _compute_pareto_table(df: pd.DataFrame, refs: Sequence[str], group_cols: Sequence[str] = ("dataset", "regime", "backbone")) -> pd.DataFrame:
    """Compute matched_spend_pareto_delta (mean_cost $/q) across budget_frac curves for each (group, config)."""
    curves = df.groupby(list(group_cols) + ["config_name", "budget_frac"], as_index=False)[["mean_cost", "mean_quality"]].mean()
    rows: List[Dict[str, object]] = []
    for gvals, sub in curves.groupby(list(group_cols), sort=False):
        gdict = dict(zip(group_cols, gvals if isinstance(gvals, tuple) else (gvals,)))
        ref_curves = {}
        for r in refs:
            rg = sub[sub["config_name"] == r].sort_values("budget_frac")
            if len(rg) >= 2:
                ref_curves[r] = (rg["mean_cost"].to_numpy(), rg["mean_quality"].to_numpy())
        for cfg in sub["config_name"].unique():
            cg = sub[sub["config_name"] == cfg].sort_values("budget_frac")
            sc, qc = cg["mean_cost"].to_numpy(), cg["mean_quality"].to_numpy()
            rec = {**gdict, "config_name": cfg}
            for r, (sr, qr) in ref_curves.items():
                dp = matched_spend_pareto_delta(sc, qc, sr, qr)
                rec[f"pareto_vs_{r}_pp"] = float(dp * 100.0) if np.isfinite(dp) else float("nan")
            rows.append(rec)
    return pd.DataFrame(rows)


def main() -> None:
    t0 = time.perf_counter()
    print("=== D3 (Cost-Bias) & D4 (Budget Controller) Dev-Only Sweep ===", flush=True)

    # Self-check bit-identity and uniform multiplier equivalence on SPROUT split 101
    ds_sp = load_sprout_with_tokens()[0]
    fold_sp = prepare_fold_multi_backbone(ds_sp, "RAGBench", 101, backbones=("ridge_dense",))
    _verify_equivalences(fold_sp)

    datasets = ("SPROUT", "RouterBench", "Frontier_Dev25", "AutoBench_Dev25")
    d3_all: List[Dict[str, object]] = []
    d4_all: List[Dict[str, object]] = []

    with ProcessPoolExecutor(max_workers=4) as ex:
        for d3_r, d4_r in ex.map(_run_dataset_worker, datasets):
            d3_all.extend(d3_r)
            d4_all.extend(d4_r)

    df_d3 = pd.DataFrame(d3_all)
    df_d4 = pd.DataFrame(d4_all)
    df_d3.to_csv(OUT_DIR / "d3_cost_bias_dev.csv", index=False)
    df_d4.to_csv(OUT_DIR / "d4_controller_dev.csv", index=False)
    print(f"[SAVED] d3_cost_bias_dev.csv ({len(df_d3)} rows), d4_controller_dev.csv ({len(df_d4)} rows) in {time.perf_counter() - t0:.1f}s", flush=True)

    # Print concise summaries for inspection
    idx_cols = ["dataset", "regime", "backbone", "budget_frac", "seed"]
    for label, df, refs in [
        ("D3", df_d3, ("PD-Base", "EWMA-PM", "SignRun-EWMA", "EWMA-PM|lam_eta_x1.20")),
        ("D4", df_d4, ("EWMA-PM|pd_base(eta=0.02)", "PD-Base|pd_base(eta=0.02)", "EWMA-PM|oracle_static_lam*")),
    ]:
        p_df = _compute_pareto_table(df, refs)
        p_agg = p_df.groupby("config_name", as_index=False).mean(numeric_only=True)
        q_agg = df.groupby(["config_name", "calibrator", "family"], as_index=False).agg(
            mean_q=("mean_quality", "mean"),
            post_q=("post_quality", "mean"),
            mean_cost=("mean_cost", "mean"),
            mean_br=("budget_ratio", "mean"),
            p99_br=("budget_ratio", lambda s: float(np.percentile(s, 99))),
            max_br=("budget_ratio", "max"),
            std_lam=("std_lambda", "mean"),
            rec_steps=("recovery_or_delay_steps", "mean"),
            fb_rate=("hard_cap_fallback_rate", "mean"),
        )
        merged = q_agg.merge(p_agg, on="config_name", how="left")
        print(f"\n=== {label} SUMMARY (mean across all dev splits/regimes/backbones) ===", flush=True)
        print(merged.round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
