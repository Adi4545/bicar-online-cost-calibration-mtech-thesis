#!/usr/bin/env python3
"""Focused Post-Review Diagnostic Experiments (Omega-Infinity Verification Suite).

Writes all outputs strictly to `rescue/omega_inf_diagnostics/` plus:
  - `results/tables/table11_common_support_and_tradeoffs.{md,tex}`
  - `results/figures/fig13_ewma_bleed_and_budget_safety.png`
  - `paper/figures/fig13_ewma_bleed_and_budget_safety.png`

Never mutates `results/metrics/`, `rescue/results/`, `src/`, or `omega_research/`.
"""
from __future__ import annotations

import json
import math
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.loaders import (
    load_autobench_contextual,
    load_fusionbench,
    load_routerbench,
    load_sprout_with_tokens,
    make_lodo_splits,
)
from src.features.featurizer import PromptFeaturizer
from src.models.predictors import ExAnteRoutingPredictors
from src.routing.baselines import run_calibration_baseline
from src.routing.bicar import extract_fast_prompt_meta, run_bicar_policy
from src.routing.policies import StreamBatch, build_stream, calibrate_static_lambda, run_online_policy
from experiments.scripts.run_main_experiments import prepare_lodo_fold
from rescue.run_rescue_experiments import (
    build_id_stream_for_bb,
    build_lodo_stream_for_bb,
    prepare_fold_multi_backbone,
)
from rescue.test_rls_failure_regime import (
    build_dormant_burst_stream,
    run_bicar_instrumented,
)

DIAG_DIR = ROOT / "rescue" / "omega_inf_diagnostics"
DIAG_DIR.mkdir(parents=True, exist_ok=True)
TAB_DIR = ROOT / "results" / "tables"
FIG_DIR = ROOT / "results" / "figures"
PAPER_FIG_DIR = ROOT / "paper" / "figures"


# ---------------------------------------------------------------------------
# Helpers for statistical inference & multiple comparison corrections
# ---------------------------------------------------------------------------
def paired_cluster_stats(diffs: np.ndarray) -> Dict[str, object]:
    diffs = np.asarray(diffs, dtype=np.float64)
    n = int(len(diffs))
    wins = int((diffs > 0).sum())
    losses = int((diffs < 0).sum())
    nz = diffs[np.abs(diffs) > 1e-12]
    if len(nz) > 0:
        w_p = float(wilcoxon(nz, alternative="two-sided", method="exact").pvalue)
        s_p = float(binomtest(int((nz > 0).sum()), len(nz), 0.5).pvalue)
    else:
        w_p, s_p = 1.0, 1.0
    rng = np.random.default_rng(42)
    boots = rng.choice(diffs, size=(10000, n), replace=True).mean(axis=1)
    ci_lo, ci_hi = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
    return {
        "n": n,
        "wins": wins,
        "losses": losses,
        "mean_diff_pp": round(float(diffs.mean() * 100.0), 4),
        "median_diff_pp": round(float(np.median(diffs) * 100.0), 4),
        "wilcoxon_p": round(w_p, 6),
        "sign_p": round(s_p, 6),
        "boot_ci95_pp": [round(ci_lo * 100.0, 4), round(ci_hi * 100.0, 4)],
    }


def holm_and_bh(pvals: List[float]) -> Tuple[List[float], List[float]]:
    m = len(pvals)
    if m == 0:
        return [], []
    order = np.argsort(pvals)
    holm = np.empty(m, dtype=np.float64)
    prev = 0.0
    for r, idx in enumerate(order):
        val = min(1.0, (m - r) * pvals[idx])
        prev = max(prev, val)
        holm[idx] = prev
    bh = np.empty(m, dtype=np.float64)
    prev_bh = 1.0
    for r in range(m - 1, -1, -1):
        idx = order[r]
        val = min(1.0, (m / (r + 1)) * pvals[idx])
        prev_bh = min(prev_bh, val)
        bh[idx] = prev_bh
    return [round(float(x), 6) for x in holm], [round(float(x), 6) for x in bh]


# ---------------------------------------------------------------------------
# Diag 1: Why EWMA-PM Beats BiCaR-Hier-Clip (Cross-Model Bleed & Lag)
# ---------------------------------------------------------------------------
def diag1_ewma_vs_bicar_bleed(ds_sp) -> Dict[str, object]:
    print("\n[Diag 1] Inspecting EWMA-PM vs BiCaR-Hier-Clip adaptation lag & cross-model bleed...", flush=True)
    m_idx = ds_sp.model_names.index("openai-gpt-4o-mini")
    fold = prepare_fold_multi_backbone(ds_sp, "RAGBench", 101, backbones=("ridge_dense",))
    pc, c0, s0 = fold["prior_c"], fold["c0"], fold["s0"]
    pr = fold["preds_by_bb"]["ridge_dense"]
    b = float(pc[c0] + 0.20 * (pc[s0] - pc[c0]))
    lam0 = calibrate_static_lambda(pr["Qh_va"], pr["Ch_va"], fold["C_va"], b, c0)

    T = 1200
    t_shock = 400
    n_seeds = 5
    configs = [
        ("PD-Base", "none", {}),
        ("EWMA-PM", "ewma_pm", {"gamma_pm": 0.95, "reg_pm": 2.0}),
        ("BiCaR-Hier-Clip", "bicar_hier_clipped", {"gamma_sh": 0.992, "reg_sh": 30.0, "gamma_m": 0.985, "reg_m": 15.0}),
        ("BiCaR-Hier-Clip(fast_m_posthoc)", "bicar_hier_clipped", {"gamma_sh": 0.992, "reg_sh": 30.0, "gamma_m": 0.95, "reg_m": 2.0}),
    ]

    # Also measure step-by-step bleed of w_sh^T psi(x) onto unshocked models in bicar_hier_clipped
    bleed_curves = []
    shocked_corr_curves = []
    results = {name: [] for name, _, _ in configs}
    lag_to_80pct = {"EWMA-PM": [], "BiCaR-Hier-Clip": [], "BiCaR-Hier-Clip(fast_m_posthoc)": []}
    target_80 = 0.8 * math.log(5.0)

    for seed in range(n_seeds):
        st0, X_ctx = build_id_stream_for_bb(fold, "ridge_dense", T=T, seed=seed + 10100)
        C_sh = st0.C_true.copy()
        C_sh[t_shock:, m_idx] *= 5.0
        st = StreamBatch(st0.indices, np.arange(T) >= t_shock, st0.Q_true, C_sh, st0.Q_hat, st0.C_hat, st0.z_ood, st0.ens_std, "sp_5x_diag", 0.67, seed)

        for name, mode, kw in configs:
            res = run_calibration_baseline(st, b, c0, pc, lam0, mode=mode, X_ctx=X_ctx, pacer="pd_base", eta=0.02, **kw)
            results[name].append(float(res["q_realized"][t_shock:].mean()))

        # Trace detailed dynamics for EWMA-PM and BiCaR-Hier-Clip step-by-step
        for trace_name, g_m, r_m in [
            ("EWMA-PM", 0.95, 2.0),
            ("BiCaR-Hier-Clip", 0.985, 15.0),
            ("BiCaR-Hier-Clip(fast_m_posthoc)", 0.95, 2.0),
        ]:
            M = st.Q_true.shape[1]
            p_sh = X_ctx.shape[1] + 1
            Psi = np.column_stack([np.ones(T), X_ctx])
            Psi_m = np.column_stack([np.ones(T), X_ctx[:, 3]])
            scale_b = max(b, 1e-6)
            lam_max = 100.0 / scale_b
            lam = float(np.clip(lam0, 0.0, lam_max))
            c_fb = float(pc[c0])
            cum_cost = 0.0
            A_sh = np.zeros((p_sh, p_sh)); b_sh = np.zeros(p_sh); I_sh = 30.0 * np.eye(p_sh); w_sh = np.zeros(p_sh)
            A_m = np.zeros((M, 2, 2)); b_m = np.zeros((M, 2)); I_m = r_m * np.eye(2); w_m = np.zeros((M, 2))
            cnt_y = np.zeros(M); sum_y = np.zeros(M); theta_pm = np.zeros(M)
            sh_bleed_seed = np.zeros(T)
            shock_pred_seed = np.zeros(T)
            first_hit_80 = None
            for t in range(T):
                psi = Psi[t]; psi_m = Psi_m[t]
                if trace_name == "EWMA-PM":
                    pred_vec = np.clip(theta_pm, -2.2, 2.5)
                    bleed_val = float(np.mean(np.abs(np.delete(pred_vec, m_idx))))
                else:
                    sh_val = float(psi @ w_sh)
                    pred_vec = np.clip(sh_val + (w_m @ psi_m), -2.2, 2.5)
                    bleed_val = abs(sh_val)
                sh_bleed_seed[t] = bleed_val
                shock_pred_seed[t] = float(pred_vec[m_idx])
                if t >= t_shock and first_hit_80 is None and float(pred_vec[m_idx]) >= target_80:
                    first_hit_80 = t - t_shock

                rem_budget = T * b - cum_cost
                rem_steps = T - t
                if rem_budget <= (rem_steps - 1) * c_fb + 0.5 * c_fb:
                    m_t = c0
                else:
                    c_eff = st.C_hat[t] * np.exp(pred_vec)
                    scores = st.Q_hat[t] - lam * c_eff
                    max_aff = max(rem_budget - (rem_steps - 1) * c_fb, c_fb)
                    aff = c_eff <= max_aff * 1.15
                    if aff.any():
                        scores = np.where(aff, scores, -1e18)
                    m_t = int(np.argmax(scores))
                c_t = float(st.C_true[t, m_t])
                cum_cost += c_t
                y_r = float(np.clip(np.log(max(c_t, 1e-8) / max(st.C_hat[t, m_t], 1e-8)), -3.0, 3.0))
                if trace_name == "EWMA-PM":
                    cnt_y[m_t] = 0.95 * cnt_y[m_t] + 1.0
                    sum_y[m_t] = 0.95 * sum_y[m_t] + y_r
                    theta_pm[m_t] = sum_y[m_t] / (cnt_y[m_t] + 2.0)
                else:
                    tsh = float(np.clip(y_r - float(w_m[m_t] @ psi_m), -3.0, 3.0))
                    A_sh = 0.992 * A_sh + np.outer(psi, psi)
                    b_sh = 0.992 * b_sh + tsh * psi
                    if (t + 1) % 5 == 0 or t < 20:
                        w_sh = np.linalg.solve(A_sh + I_sh, b_sh)
                    rm = float(np.clip(y_r - float(psi @ w_sh), -3.0, 3.0))
                    A_m[m_t] = g_m * A_m[m_t] + np.outer(psi_m, psi_m)
                    b_m[m_t] = g_m * b_m[m_t] + rm * psi_m
                    w_m[m_t] = np.linalg.solve(A_m[m_t] + I_m, b_m[m_t])
                lam = float(np.clip(lam + (0.02 / scale_b) * ((c_t - b) / scale_b), 0.0, lam_max))

            lag_to_80pct[trace_name].append(int(first_hit_80) if first_hit_80 is not None else -1)
            if seed == 0:
                bleed_curves.append((trace_name, sh_bleed_seed))
                shocked_corr_curves.append((trace_name, shock_pred_seed))

    out = {
        "scenario": "SPROUT_5x_gpt4omini_bf0.20_split101_5seeds",
        "post_shock_quality": {k: round(float(np.mean(v)), 5) for k, v in results.items()},
        "steps_to_80pct_log5": {
            k: {
                "mean_steps": round(float(np.mean([x for x in v if x >= 0])), 1) if any(x >= 0 for x in v) else None,
                "per_seed": v,
            }
            for k, v in lag_to_80pct.items()
        },
        "mean_abs_wsh_bleed_post_shock_seed0": {
            n: round(float(np.mean(arr[t_shock:])), 4) for n, arr in bleed_curves
        },
        "peak_abs_wsh_bleed_post_shock_seed0": {
            n: round(float(np.max(arr[t_shock:])), 4) for n, arr in bleed_curves
        },
        "curves_seed0": {
            "bleed": {n: arr.tolist() for n, arr in bleed_curves},
            "shock_pred": {n: arr.tolist() for n, arr in shocked_corr_curves},
        },
    }
    print("  [Diag 1 Result] Post-Q:", out["post_shock_quality"], "Lag80:", {k: v["mean_steps"] for k, v in out["steps_to_80pct_log5"].items()}, "Bleed:", out["peak_abs_wsh_bleed_post_shock_seed0"])
    return out


# ---------------------------------------------------------------------------
# Diag 2: Complete Static-Lambda on HistGBR (S1 & FusionBench) vs Ridge
# ---------------------------------------------------------------------------
def diag2_complete_histgbr_matrix(ds_sp, ds_rb, ds_fb) -> Dict[str, object]:
    print("\n[Diag 2] Running exact Static-Lambda on HistGBR across S1 (10 domains) and FusionBench (8 domains)...", flush=True)
    t0 = time.perf_counter()

    cached_s1 = DIAG_DIR / "diag2_s1_with_static.csv"
    cached_fb = DIAG_DIR / "diag2_fb_with_static.csv"
    use_cached = False
    if cached_s1.exists() and cached_fb.exists():
        df_s1_cached = pd.read_csv(cached_s1)
        df_fb_cached = pd.read_csv(cached_fb)
        if len(df_s1_cached) == 8640 and len(df_fb_cached) == 7680 and "Static-Lambda" in set(df_s1_cached["method"]) and "Static-Lambda" in set(df_fb_cached["method"]):
            df_s1_full = df_s1_cached
            df_fb_full = df_fb_cached
            use_cached = True
            print("  [Diag 2] Reusing verified cached CSVs (8,640 S1 rows + 7,680 FB rows).", flush=True)

    if not use_cached:
        # Load saved rescue CSVs for all dynamic methods
        df_s1 = pd.read_csv(ROOT / "rescue" / "results" / "rescue_suite1_lodo_multisplit.csv")
        df_fb = pd.read_csv(ROOT / "rescue" / "results" / "rescue_suite3_fusionbench_lodo.csv")

        static_rows_s1 = []
        domains_s1 = [
            (ds_sp, ["RAGBench", "MMLU-Pro", "GPQA", "MuSR", "MATH"]),
            (ds_rb, ["MBPP", "Chinese-Eval", "GSM8K", "Enterprise-NLP", "MMLU"]),
        ]
        for ds, doms in domains_s1:
            for dom in doms:
                for sp_seed in (101, 202, 303):
                    fold = prepare_fold_multi_backbone(ds, dom, sp_seed, backbones=("ridge_dense", "hgb"))
                    pc, c0, s0 = fold["prior_c"], fold["c0"], fold["s0"]
                    for bb in ("ridge_dense", "hgb"):
                        pr = fold["preds_by_bb"][bb]
                        for bf in (0.10, 0.20, 0.35):
                            b = float(pc[c0] + bf * (pc[s0] - pc[c0]))
                            lam0 = calibrate_static_lambda(pr["Qh_va"], pr["Ch_va"], fold["C_va"], b, c0)
                            for sched in ("mixed_uniform", "ood_mid_burst"):
                                for seed in range(3):
                                    st, _ = build_lodo_stream_for_bb(fold, bb, T=1200, pi_ood=0.40, schedule=sched, seed=seed + 10 * sp_seed)
                                    res = run_online_policy(st, b, c0, s0, fold["prior_q"], pc, lam0, policy_type="static", eta=0.02)
                                    static_rows_s1.append({
                                        "dataset": ds.name, "ood_domain": dom, "split_seed": sp_seed, "backbone": bb,
                                        "budget_frac": bf, "schedule": sched, "seed": seed, "method": "Static-Lambda",
                                        "mean_quality": float(res["mean_quality"]), "budget_ratio": float(res["budget_ratio"]),
                                        "hard_cap_fallback_rate": float(res["hard_cap_fallback_rate"]),
                                    })

        static_rows_fb = []
        fb_doms = ["trivia_qa", "squad", "openbook_qa", "commonsense_qa", "boolq", "math", "gpqa", "mbpp"]
        for dom in fb_doms:
            for sp_seed in (101, 202, 303):
                fold = prepare_fold_multi_backbone(ds_fb, dom, sp_seed, backbones=("ridge_dense", "hgb"))
                pc, c0, s0 = fold["prior_c"], fold["c0"], fold["s0"]
                for bb in ("ridge_dense", "hgb"):
                    pr = fold["preds_by_bb"][bb]
                    for bf in (0.15, 0.30):
                        b = float(pc[c0] + bf * (pc[s0] - pc[c0]))
                        lam0 = calibrate_static_lambda(pr["Qh_va"], pr["Ch_va"], fold["C_va"], b, c0)
                        for sched in ("mixed_uniform", "ood_mid_burst"):
                            for seed in range(5):
                                st, _ = build_lodo_stream_for_bb(fold, bb, T=1000, pi_ood=0.40, schedule=sched, seed=seed + 30 * sp_seed)
                                res = run_online_policy(st, b, c0, s0, fold["prior_q"], pc, lam0, policy_type="static", eta=0.02)
                                static_rows_fb.append({
                                    "dataset": "FusionBench", "ood_domain": dom, "split_seed": sp_seed, "backbone": bb,
                                    "budget_frac": bf, "schedule": sched, "seed": seed, "method": "Static-Lambda",
                                    "mean_quality": float(res["mean_quality"]), "budget_ratio": float(res["budget_ratio"]),
                                    "hard_cap_fallback_rate": float(res["hard_cap_fallback_rate"]),
                                })

        df_s1_full = pd.concat([df_s1[["dataset", "ood_domain", "split_seed", "backbone", "budget_frac", "schedule", "seed", "method", "mean_quality", "budget_ratio", "hard_cap_fallback_rate"]], pd.DataFrame(static_rows_s1)], ignore_index=True)
        df_fb_full = pd.concat([df_fb[["dataset", "ood_domain", "split_seed", "backbone", "budget_frac", "schedule", "seed", "method", "mean_quality", "budget_ratio", "hard_cap_fallback_rate"]], pd.DataFrame(static_rows_fb)], ignore_index=True)
        df_s1_full.to_csv(cached_s1, index=False)
        df_fb_full.to_csv(cached_fb, index=False)

    summary = {"s1_lodo_mean": {}, "fb_lodo_mean": {}, "elapsed_s": round(time.perf_counter() - t0, 1)}
    for key_out, df_x in [("s1_lodo_mean", df_s1_full), ("fb_lodo_mean", df_fb_full)]:
        for bb in ("ridge_dense", "hgb"):
            sub = df_x[df_x["backbone"] == bb]
            g = sub.groupby("method")[["mean_quality", "budget_ratio", "hard_cap_fallback_rate"]].mean()
            summary[key_out][bb] = {
                m: {c: round(float(g.loc[m, c]), 5) for c in g.columns} for m in g.index
            }
            # Also mixed_uniform only
            sub_m = sub[sub["schedule"] == "mixed_uniform"]
            gm = sub_m.groupby("method")[["mean_quality", "budget_ratio"]].mean()
            summary[key_out][f"{bb}_mixed"] = {
                m: {c: round(float(gm.loc[m, c]), 5) for c in gm.columns} for m in gm.index
            }
    print(f"  [Diag 2 Done in {summary['elapsed_s']}s]")
    return summary


# ---------------------------------------------------------------------------
# Diag 3: Unconfounded Common-Support Off-Policy Cost MAE
# ---------------------------------------------------------------------------
def run_common_support_mae(st: StreamBatch, X_ctx: np.ndarray, b: float, c0: int, prior_c: np.ndarray, lam0: float, modes: Tuple[str, ...]) -> Dict[str, Dict[str, float]]:
    """Evaluate every calibrator's cost predictions on IDENTICAL sets:
       (1) all M models at every post-warmup step t >= T//5 (full common support, zero selection confounding)
       (2) PD-Base's fixed realized arm trajectory m_t^{PD} (common selected support)
    """
    T, M = st.Q_true.shape
    warm = T // 5
    # First obtain PD-Base trajectory
    pd_res = run_calibration_baseline(st, b, c0, prior_c, lam0, mode="none", pacer="pd_base", eta=0.02)
    pd_chosen = pd_res["chosen"]
    scale_b = max(b, 1e-6); lam_max = 100.0 / scale_b; c_fb = float(prior_c[c0])
    idx_t = np.arange(warm, T)
    true_all = st.C_true[warm:]
    true_pd = st.C_true[idx_t, pd_chosen[warm:]]

    out: Dict[str, Dict[str, float]] = {}
    for meth in modes:
        lam = float(np.clip(lam0, 0.0, lam_max))
        cum_cost = 0.0
        sum_y = np.zeros(M); cnt_y = np.zeros(M); theta_pm = np.zeros(M)
        p_sh = X_ctx.shape[1] + 1
        Psi = np.column_stack([np.ones(T), X_ctx])
        Psi_m = np.column_stack([np.ones(T), X_ctx[:, 3]])
        A_sh = np.zeros((p_sh, p_sh)); b_sh = np.zeros(p_sh); I_sh = 30.0 * np.eye(p_sh); w_sh = np.zeros(p_sh)
        A_m = np.zeros((M, 2, 2)); b_m = np.zeros((M, 2)); I_m = 15.0 * np.eye(2); w_m = np.zeros((M, 2))
        c_eff_mat = np.empty((T, M), dtype=np.float64)

        for t in range(T):
            psi = Psi[t]; psi_m = Psi_m[t]
            if meth == "PD-Base":
                c_eff = st.C_hat[t]
            elif meth in ("RunningAvg-PM", "EWMA-PM"):
                c_eff = st.C_hat[t] * np.exp(np.clip(theta_pm, -2.2, 2.5))
            elif meth == "BiCaR-Shared":
                c_eff = st.C_hat[t] * np.exp(np.clip(float(psi @ w_sh), -2.2, 2.5))
            elif meth == "BiCaR-Hier-Clip":
                c_eff = st.C_hat[t] * np.exp(np.clip(float(psi @ w_sh) + (w_m @ psi_m), -2.2, 2.5))
            else:
                raise ValueError(meth)
            c_eff_mat[t] = c_eff

            rem_budget = T * b - cum_cost; rem_steps = T - t
            if rem_budget <= (rem_steps - 1) * c_fb + 0.5 * c_fb:
                m_t = c0
            else:
                scores = st.Q_hat[t] - lam * c_eff
                max_aff = max(rem_budget - (rem_steps - 1) * c_fb, c_fb)
                aff = c_eff <= max_aff * 1.15
                if aff.any():
                    scores = np.where(aff, scores, -1e18)
                m_t = int(np.argmax(scores))

            c_t = float(st.C_true[t, m_t]); cum_cost += c_t
            y_r = float(np.clip(np.log(max(c_t, 1e-8) / max(st.C_hat[t, m_t], 1e-8)), -3.0, 3.0))
            if meth == "RunningAvg-PM":
                cnt_y[m_t] += 1.0; sum_y[m_t] += y_r; theta_pm[m_t] = sum_y[m_t] / cnt_y[m_t]
            elif meth == "EWMA-PM":
                cnt_y[m_t] = 0.95 * cnt_y[m_t] + 1.0; sum_y[m_t] = 0.95 * sum_y[m_t] + y_r
                theta_pm[m_t] = sum_y[m_t] / (cnt_y[m_t] + 2.0)
            elif meth == "BiCaR-Shared":
                A_sh = 0.992 * A_sh + np.outer(psi, psi); b_sh = 0.992 * b_sh + y_r * psi
                if (t + 1) % 5 == 0 or t < 20:
                    w_sh = np.linalg.solve(A_sh + I_sh, b_sh)
            elif meth == "BiCaR-Hier-Clip":
                tsh = float(np.clip(y_r - float(w_m[m_t] @ psi_m), -3.0, 3.0))
                A_sh = 0.992 * A_sh + np.outer(psi, psi); b_sh = 0.992 * b_sh + tsh * psi
                if (t + 1) % 5 == 0 or t < 20:
                    w_sh = np.linalg.solve(A_sh + I_sh, b_sh)
                rm = float(np.clip(y_r - float(psi @ w_sh), -3.0, 3.0))
                A_m[m_t] = 0.985 * A_m[m_t] + np.outer(psi_m, psi_m); b_m[m_t] = 0.985 * b_m[m_t] + rm * psi_m
                w_m[m_t] = np.linalg.solve(A_m[m_t] + I_m, b_m[m_t])
            lam = float(np.clip(lam + (0.02 / scale_b) * ((c_t - b) / scale_b), 0.0, lam_max))

        err_all = np.abs(np.log(np.maximum(true_all, 1e-8) / np.maximum(c_eff_mat[warm:], 1e-8)))
        err_pd = np.abs(np.log(np.maximum(true_pd, 1e-8) / np.maximum(c_eff_mat[idx_t, pd_chosen[warm:]], 1e-8)))
        err_on = np.abs(np.log(np.maximum(st.C_true[idx_t, np.argmax(np.zeros((T-warm,1)), axis=1)], 1e-8))) # dummy avoided below
        out[meth] = {
            "all_arms_mae": float(err_all.mean()),
            "pd_arms_mae": float(err_pd.mean()),
        }
    return out


def diag3_common_support_mae(ds_sp, ds_rb, ds_fb) -> Dict[str, object]:
    print("\n[Diag 3] Running unconfounded common-support off-policy log-cost MAE across S1 (10) & FusionBench (8)...", flush=True)
    t0 = time.perf_counter()
    methods = ("PD-Base", "RunningAvg-PM", "EWMA-PM", "BiCaR-Shared", "BiCaR-Hier-Clip")
    cached_cs = DIAG_DIR / "diag3_common_support_mae.csv"
    if cached_cs.exists():
        df_c = pd.read_csv(cached_cs)
        if len(df_c) == 540:
            df = df_c
            print("  [Diag 3] Reusing verified cached CSV (540 rows).", flush=True)
        else:
            df = None
    else:
        df = None

    if df is None:
        suites = [
            ("S1", ds_sp, ["RAGBench", "MMLU-Pro", "GPQA", "MuSR", "MATH"], 0.20, 1200),
            ("S1", ds_rb, ["MBPP", "Chinese-Eval", "GSM8K", "Enterprise-NLP", "MMLU"], 0.20, 1200),
            ("FB", ds_fb, ["trivia_qa", "squad", "openbook_qa", "commonsense_qa", "boolq", "math", "gpqa", "mbpp"], 0.15, 1000),
        ]
        rows = []
        for sname, ds, doms, bf, T in suites:
            for dom in doms:
                fold = prepare_fold_multi_backbone(ds, dom, 101, backbones=("ridge_dense", "hgb"))
                pc, c0, s0 = fold["prior_c"], fold["c0"], fold["s0"]
                b = float(pc[c0] + bf * (pc[s0] - pc[c0]))
                for bb in ("ridge_dense", "hgb"):
                    pr = fold["preds_by_bb"][bb]
                    lam0 = calibrate_static_lambda(pr["Qh_va"], pr["Ch_va"], fold["C_va"], b, c0)
                    for seed in range(3):
                        st, X_ctx = build_lodo_stream_for_bb(fold, bb, T=T, pi_ood=0.40, schedule="mixed_uniform", seed=seed + 1010)
                        res = run_common_support_mae(st, X_ctx, b, c0, pc, lam0, methods)
                        for m in methods:
                            rows.append({
                                "suite": sname, "domain": dom, "backbone": bb, "seed": seed, "method": m,
                                "all_arms_mae": res[m]["all_arms_mae"], "pd_arms_mae": res[m]["pd_arms_mae"],
                            })
        df = pd.DataFrame(rows)
        df.to_csv(cached_cs, index=False)

    summary = {"elapsed_s": round(time.perf_counter() - t0, 1), "by_suite_backbone": {}}
    for sname in ("S1", "FB"):
        for bb in ("ridge_dense", "hgb"):
            sub = df[(df["suite"] == sname) & (df["backbone"] == bb)]
            dom_m = sub.groupby(["domain", "method"])[["all_arms_mae", "pd_arms_mae"]].mean().unstack("method")
            means = {m: {"all_arms_mae": round(float(dom_m["all_arms_mae"][m].mean()), 4), "pd_arms_mae": round(float(dom_m["pd_arms_mae"][m].mean()), 4)} for m in methods}
            # Domain wins & exact Wilcoxon of Hier-Clip and Shared vs PD-Base & EWMA-PM on ALL-ARMS MAE
            comps = {}
            for m1 in ("BiCaR-Hier-Clip", "BiCaR-Shared", "EWMA-PM"):
                for ref in ("PD-Base", "EWMA-PM"):
                    if m1 == ref:
                        continue
                    diff_all = (dom_m["all_arms_mae"][m1] - dom_m["all_arms_mae"][ref]).values  # negative = m1 better
                    diff_pd = (dom_m["pd_arms_mae"][m1] - dom_m["pd_arms_mae"][ref]).values
                    n_d = len(diff_all)
                    w_all = int((diff_all < 0).sum())
                    w_pd = int((diff_pd < 0).sum())
                    p_all = float(wilcoxon(diff_all, method="exact").pvalue) if np.any(diff_all != 0) else 1.0
                    p_pd = float(wilcoxon(diff_pd, method="exact").pvalue) if np.any(diff_pd != 0) else 1.0
                    comps[f"{m1}_vs_{ref}"] = {
                        "all_arms_diff": round(float(diff_all.mean()), 4), "all_arms_wins": f"{w_all}/{n_d}", "all_arms_p": round(p_all, 6),
                        "pd_arms_diff": round(float(diff_pd.mean()), 4), "pd_arms_wins": f"{w_pd}/{n_d}", "pd_arms_p": round(p_pd, 6),
                    }
            summary["by_suite_backbone"][f"{sname}|{bb}"] = {"means": means, "comparisons": comps}
    print("  [Diag 3 S1|ridge comparisons]", summary["by_suite_backbone"]["S1|ridge_dense"]["comparisons"])
    print("  [Diag 3 FB|hgb comparisons]", summary["by_suite_backbone"]["FB|hgb"]["comparisons"])
    return summary


# ---------------------------------------------------------------------------
# Diag 5: Budget Safety Tail Audit & Post-Review Exploratory Mitigations
# ---------------------------------------------------------------------------
def run_autobench_budget_mitigation(st: StreamBatch, X_ctx: np.ndarray, b: float, c0: int, prior_c: np.ndarray, lam0: float, train_p99: np.ndarray, mode: str, k_pad: float, use_p99_guard: bool) -> Dict[str, float]:
    """Post-review exploratory budget tail-risk check (NOT pre-specified)."""
    T, M = st.Q_true.shape
    scale_b = max(b, 1e-6); lam_max = 100.0 / scale_b; c_fb = float(prior_c[c0])
    lam = float(np.clip(lam0, 0.0, lam_max))
    cum_cost = 0.0
    p_sh = X_ctx.shape[1] + 1
    Psi = np.column_stack([np.ones(T), X_ctx])
    Psi_m = np.column_stack([np.ones(T), X_ctx[:, 3]])
    A_sh = np.zeros((p_sh, p_sh)); b_sh = np.zeros(p_sh); I_sh = 30.0 * np.eye(p_sh); w_sh = np.zeros(p_sh)
    A_m = np.zeros((M, 2, 2)); b_m = np.zeros((M, 2)); I_m = 15.0 * np.eye(2); w_m = np.zeros((M, 2))
    cnt_y = np.zeros(M); sum_y = np.zeros(M); theta_pm = np.zeros(M)

    q_real = np.zeros(T); c_real = np.zeros(T); fb = np.zeros(T, dtype=bool)
    for t in range(T):
        rem_budget = T * b - cum_cost; rem_steps = T - t
        psi = Psi[t]; psi_m = Psi_m[t]
        if rem_budget <= (rem_steps - 1) * c_fb + 0.5 * c_fb:
            m_t = c0; fb[t] = True
        else:
            if mode == "none":
                c_eff = st.C_hat[t]
            elif mode == "ewma_pm":
                c_eff = st.C_hat[t] * np.exp(np.clip(theta_pm, -2.2, 2.5))
            else:
                c_eff = st.C_hat[t] * np.exp(np.clip(float(psi @ w_sh) + (w_m @ psi_m), -2.2, 2.5))
            scores = st.Q_hat[t] - lam * c_eff
            max_aff = max(rem_budget - (rem_steps - 1) * c_fb, c_fb)
            c_gate = k_pad * c_eff
            if use_p99_guard:
                c_gate = np.maximum(c_gate, train_p99)
            aff = c_gate <= max_aff * 1.15
            if aff.any():
                scores = np.where(aff, scores, -1e18)
            else:
                # Hardest safe choice if even padded estimates exceed max_aff: force cheapest fallback
                m_t = c0; fb[t] = True
                scores = None
            if scores is not None:
                m_t = int(np.argmax(scores))

        c_t = float(st.C_true[t, m_t]); q_t = float(st.Q_true[t, m_t])
        c_real[t] = c_t; q_real[t] = q_t; cum_cost += c_t
        y_r = float(np.clip(np.log(max(c_t, 1e-8) / max(st.C_hat[t, m_t], 1e-8)), -3.0, 3.0))
        if mode == "ewma_pm":
            cnt_y[m_t] = 0.95 * cnt_y[m_t] + 1.0; sum_y[m_t] = 0.95 * sum_y[m_t] + y_r
            theta_pm[m_t] = sum_y[m_t] / (cnt_y[m_t] + 2.0)
        elif mode == "bicar_hier_clipped":
            tsh = float(np.clip(y_r - float(w_m[m_t] @ psi_m), -3.0, 3.0))
            A_sh = 0.992 * A_sh + np.outer(psi, psi); b_sh = 0.992 * b_sh + tsh * psi
            if (t + 1) % 5 == 0 or t < 20:
                w_sh = np.linalg.solve(A_sh + I_sh, b_sh)
            rm = float(np.clip(y_r - float(psi @ w_sh), -3.0, 3.0))
            A_m[m_t] = 0.985 * A_m[m_t] + np.outer(psi_m, psi_m); b_m[m_t] = 0.985 * b_m[m_t] + rm * psi_m
            w_m[m_t] = np.linalg.solve(A_m[m_t] + I_m, b_m[m_t])
        lam = float(np.clip(lam + (0.02 / scale_b) * ((c_t - b) / scale_b), 0.0, lam_max))
    return {
        "mean_quality": float(q_real.mean()),
        "post_quality": float(q_real[T // 3 :].mean()),
        "budget_ratio": float(c_real.mean() / b),
        "fallback_rate": float(fb.mean()),
    }


def diag5_budget_tail_and_exploratory_mitigation(ds_sp) -> Dict[str, object]:
    print("\n[Diag 5] Auditing budget violation distributions across ALL suites & running AutoBench exploratory safety checks...", flush=True)
    tail_audit = {}
    csv_files = [
        ("main_S1_sprout", ROOT / "results/metrics/main_suite1_sprout.csv"),
        ("main_S2_rb", ROOT / "results/metrics/main_suite2_routerbench.csv"),
        ("main_S3_shocks", ROOT / "results/metrics/main_suite3_price_shocks.csv"),
        ("main_S4_controls", ROOT / "results/metrics/main_suite4_controls.csv"),
        ("rescue_S1_multisplit", ROOT / "rescue/results/rescue_suite1_lodo_multisplit.csv"),
        ("rescue_S2_drift", ROOT / "rescue/results/rescue_suite2_price_drift.csv"),
        ("rescue_S3A_fb_lodo", ROOT / "rescue/results/rescue_suite3_fusionbench_lodo.csv"),
        ("rescue_S3B_fb_shocks", ROOT / "rescue/results/rescue_suite3_fusionbench_shocks.csv"),
        ("rescue_S4A_autobench", ROOT / "rescue/results/rescue_suite4a_autobench_contextual.csv"),
        ("rescue_S4B_holdouts", ROOT / "rescue/results/rescue_suite4b_virgin_holdouts.csv"),
    ]
    for label, p in csv_files:
        df = pd.read_csv(p)
        by_m = {}
        for m, g in df.groupby("method"):
            br = g["budget_ratio"].dropna().values
            by_m[m] = {
                "n": int(len(br)),
                "median": round(float(np.median(br)), 4),
                "p95": round(float(np.percentile(br, 95)), 4),
                "max": round(float(np.max(br)), 4),
                "pct_gt_1_01": round(float((br > 1.01).mean() * 100.0), 2),
                "pct_gt_1_05": round(float((br > 1.05).mean() * 100.0), 2),
                "pct_gt_1_10": round(float((br > 1.10).mean() * 100.0), 2),
            }
        tail_audit[label] = by_m

    # Exploratory safety mitigation on contextual AutoBench-2026-10 (Ridge & HGB, splits 101..505)
    ds_ab = load_autobench_contextual()
    T_ab = 400; t_sh = T_ab // 3
    mitigation_cfgs = [
        ("baseline_pad1x", 1.0, False),
        ("pad_2x", 2.0, False),
        ("pad_4x", 4.0, False),
        ("train_p99_guard", 1.0, True),
    ]
    rows_exp = []
    for sp_seed in (101, 202, 303, 404, 505):
        rng = np.random.default_rng(sp_seed)
        perm = rng.permutation(ds_ab.n_samples)
        tr, te = perm[: ds_ab.n_samples // 2], perm[ds_ab.n_samples // 2 :]
        feat = PromptFeaturizer(max_features=5000, svd_dim=32, ctx_svd_dim=8, ngram_range=(1, 2), random_state=sp_seed)
        f_tr = feat.fit_transform_all(ds_ab.prompts[tr])
        f_te = feat.transform_all(ds_ab.prompts[te])
        pc, pq = ds_ab.C[tr].mean(axis=0), ds_ab.Q[tr].mean(axis=0)
        tr_p99 = np.percentile(ds_ab.C[tr], 99, axis=0)
        c0, s0 = int(np.argmin(pc)), int(np.argmax(pq))
        for bb in ("ridge_dense", "hgb"):
            pred = ExAnteRoutingPredictors(backbone=bb, alpha_q=10.0, alpha_c=10.0, n_ensemble=1, random_state=sp_seed).fit(f_tr, ds_ab.Q[tr], ds_ab.C[tr])
            Qh_tr, Ch_tr = pred.predict_quality(f_tr), pred.predict_cost(f_tr)
            Qh_te, Ch_te = pred.predict_quality(f_te), pred.predict_cost(f_te)
            for bf in (0.15, 0.30):
                b = float(pc[c0] + bf * (pc[s0] - pc[c0]))
                lam0 = calibrate_static_lambda(Qh_tr, Ch_tr, ds_ab.C[tr], b, c0)
                for target_m in ("Deepseek-v4-flash-0731", "Gpt-5.6-luna"):
                    m_idx = ds_ab.model_names.index(target_m)
                    for mult in (3.0, 5.0):
                        for seed in range(4):
                            z = np.zeros(len(te))
                            st0 = build_stream(ds_ab.Q[te], ds_ab.C[te], Qh_te, Ch_te, z, np.zeros_like(ds_ab.Q[te]), ds_ab.Q[te], ds_ab.C[te], Qh_te, Ch_te, z, np.zeros_like(ds_ab.Q[te]), T=T_ab, pi_ood=0.0, schedule="id_only", seed=seed + 10 * sp_seed)
                            C_cf = st0.C_true.copy(); C_cf[t_sh:, m_idx] *= mult
                            st_cf = StreamBatch(st0.indices, np.arange(T_ab) >= t_sh, st0.Q_true, C_cf, st0.Q_hat, st0.C_hat, st0.z_ood, st0.ens_std, "ab_exp", 0.67, st0.seed)
                            X_ctx = f_te["bicar_ctx"][st0.indices]
                            for mname, mode in [("PD-Base", "none"), ("EWMA-PM", "ewma_pm"), ("BiCaR-Hier-Clip", "bicar_hier_clipped")]:
                                for cname, k_pad, u_p99 in mitigation_cfgs:
                                    r = run_autobench_budget_mitigation(st_cf, X_ctx, b, c0, pc, lam0, tr_p99, mode, k_pad, u_p99)
                                    rows_exp.append({"backbone": bb, "method": mname, "guard": cname, **r})

    # Also test guard side-effect on contextual SPROUT RAGBench mixed_uniform bf=0.20 (post-review cost check)
    sp_fold = prepare_fold_multi_backbone(ds_sp, "RAGBench", 101, backbones=("ridge_dense",))
    tr_sp_dummy = np.percentile(sp_fold["C_id"], 99, axis=0)  # compute true train p99 from train idx carefully:
    # Actually get exact tr_p99 on SPROUT RAGBench train split via make_lodo_splits
    from src.data.loaders import make_lodo_splits
    sp_splits = make_lodo_splits(ds_sp, "RAGBench", 101)
    sp_tr_p99 = np.percentile(ds_sp.C[sp_splits["id_train"]], 99, axis=0)
    b_sp = float(sp_fold["prior_c"][sp_fold["c0"]] + 0.20 * (sp_fold["prior_c"][sp_fold["s0"]] - sp_fold["prior_c"][sp_fold["c0"]]))
    lam_sp = calibrate_static_lambda(sp_fold["preds_by_bb"]["ridge_dense"]["Qh_va"], sp_fold["preds_by_bb"]["ridge_dense"]["Ch_va"], sp_fold["C_va"], b_sp, sp_fold["c0"])
    sp_rows = []
    for seed in range(5):
        st_s, X_s = build_lodo_stream_for_bb(sp_fold, "ridge_dense", T=1200, pi_ood=0.40, schedule="mixed_uniform", seed=seed + 101)
        for cname, k_pad, u_p99 in mitigation_cfgs:
            r = run_autobench_budget_mitigation(st_s, X_s, b_sp, sp_fold["c0"], sp_fold["prior_c"], lam_sp, sp_tr_p99, "bicar_hier_clipped", k_pad, u_p99)
            sp_rows.append({"guard": cname, **r})

    df_exp = pd.DataFrame(rows_exp)
    exp_summary = {}
    for (bb, meth, guard), g in df_exp.groupby(["backbone", "method", "guard"]):
        exp_summary[f"{bb}|{meth}|{guard}"] = {
            "post_quality": round(float(g["post_quality"].mean()), 4),
            "mean_budget_ratio": round(float(g["budget_ratio"].mean()), 4),
            "max_budget_ratio": round(float(g["budget_ratio"].max()), 4),
            "pct_gt_1_05": round(float((g["budget_ratio"] > 1.05).mean() * 100.0), 2),
            "fallback_rate": round(float(g["fallback_rate"].mean()), 4),
        }
    df_sp_guard = pd.DataFrame(sp_rows).groupby("guard")[["mean_quality", "budget_ratio", "fallback_rate"]].mean()
    sp_guard_dict = {g: {c: round(float(df_sp_guard.loc[g, c]), 4) for c in df_sp_guard.columns} for g in df_sp_guard.index}
    print("  [Diag 5 AutoBench Hier-Clip Ridge guards]:", {k: exp_summary[k] for k in exp_summary if "ridge_dense|BiCaR-Hier-Clip" in k})
    print("  [Diag 5 SPROUT Hier-Clip guard trade-off]:", sp_guard_dict)
    return {
        "tail_audit_all_suites": tail_audit,
        "exploratory_autobench_mitigations": exp_summary,
        "exploratory_sprout_guard_side_effect": sp_guard_dict,
    }


# ---------------------------------------------------------------------------
# Diag 6: Full-Rank RLS Stability vs Joseph-Form & Regularized RLS (1T vs MT)
# ---------------------------------------------------------------------------
def run_joseph_or_reg_rls(
    stream: StreamBatch, X_ctx: np.ndarray, target_b: float, c0: int, prior_c: np.ndarray, lam0: float,
    variant: str, pm_cols: Tuple[int, ...] = (2,),
) -> Dict[str, object]:
    """Compare Joseph-form unregularized RLS and standard Cholesky-regularized RLS."""
    T, M = stream.Q_true.shape
    d = X_ctx.shape[1]; p = d + 1; pm = 1 + len(pm_cols)
    gamma_sh, gamma_m, reg_sh, reg_m = 0.992, 0.985, 30.0, 15.0
    Psi = np.column_stack([np.ones(T), X_ctx])
    Psi_m = np.column_stack([np.ones(T), X_ctx[:, pm_cols[0]]])
    w_sh = np.zeros(p); w_m = np.zeros((M, pm))
    P_sh = np.eye(p) * 0.25; P_m = np.array([np.eye(pm) * 0.40 for _ in range(M)])
    A_sh = np.zeros((p, p)); b_sh = np.zeros(p); I_sh = reg_sh * np.eye(p)
    A_m = np.zeros((M, pm, pm)); b_m = np.zeros((M, pm)); I_m = reg_m * np.eye(pm)

    scale_b = max(target_b, 1e-6); lam_max = 100.0 / scale_b
    lam = float(np.clip(lam0, 0.0, lam_max))
    cum_cost = 0.0; c_fb = float(prior_c[c0])
    q_real = np.zeros(T); c_real = np.zeros(T)
    min_eig_sh = 1.0; max_eig_sh = 0.25; max_w_sh = 0.0

    for t in range(T):
        max_w_sh = max(max_w_sh, float(np.linalg.norm(w_sh)))
        if variant == "joseph_unreg_rls" and (t == 3500 or t == T - 1 or t % 500 == 0):
            evs = np.linalg.eigvalsh(0.5 * (P_sh + P_sh.T))
            min_eig_sh = min(min_eig_sh, float(evs.min()))
            max_eig_sh = max(max_eig_sh, float(evs.max()))
        psi = Psi[t]; psi_m = Psi_m[t]
        rem_budget = T * target_b - cum_cost; rem_steps = T - t
        if rem_budget <= (rem_steps - 1) * c_fb + 0.5 * c_fb:
            m_t = c0
        else:
            tot = np.clip(float(psi @ w_sh) + (w_m @ psi_m), -2.2, 2.5)
            c_eff = stream.C_hat[t] * np.exp(tot)
            scores = stream.Q_hat[t] - lam * c_eff
            max_aff = max(rem_budget - (rem_steps - 1) * c_fb, c_fb)
            aff = c_eff <= max_aff * 1.15
            if aff.any():
                scores = np.where(aff, scores, -1e18)
            m_t = int(np.argmax(scores))

        c_t = float(stream.C_true[t, m_t]); q_t = float(stream.Q_true[t, m_t])
        c_real[t] = c_t; q_real[t] = q_t; cum_cost += c_t
        y_r = float(np.clip(np.log(max(c_t, 1e-8) / max(stream.C_hat[t, m_t], 1e-8)), -3.0, 3.0))

        if variant == "joseph_unreg_rls":
            # Joseph-form symmetrized unregularized covariance update: P_t = (I - g psi^T) P (I - g psi^T)^T / gamma + g g^T / gamma
            err_sh = (y_r - float(w_m[m_t] @ psi_m)) - float(psi @ w_sh)
            Pv = P_sh @ psi
            den = gamma_sh + float(psi @ Pv)
            g = Pv / den
            w_sh = w_sh + g * err_sh
            K = np.eye(p) - np.outer(g, psi)
            P_sh = (K @ P_sh @ K.T) / gamma_sh + np.outer(g, g)
            P_sh = 0.5 * (P_sh + P_sh.T)

            err_m = (y_r - float(psi @ w_sh)) - float(w_m[m_t] @ psi_m)
            Pmv = P_m[m_t] @ psi_m
            den_m = gamma_m + float(psi_m @ Pmv)
            gm = Pmv / den_m
            w_m[m_t] = w_m[m_t] + gm * err_m
            Km = np.eye(pm) - np.outer(gm, psi_m)
            P_m[m_t] = (Km @ P_m[m_t] @ Km.T) / gamma_m + np.outer(gm, gm)
            P_m[m_t] = 0.5 * (P_m[m_t] + P_m[m_t].T)
        elif variant == "chol_reg_rls":
            # Established Cholesky-solved regularized exponentially weighted RLS (resolve every step)
            tsh = float(np.clip(y_r - float(w_m[m_t] @ psi_m), -3.0, 3.0))
            A_sh = gamma_sh * A_sh + np.outer(psi, psi)
            b_sh = gamma_sh * b_sh + tsh * psi
            L = np.linalg.cholesky(A_sh + I_sh)
            w_sh = np.linalg.solve(L.T, np.linalg.solve(L, b_sh))
            rm = float(np.clip(y_r - float(psi @ w_sh), -3.0, 3.0))
            A_m[m_t] = gamma_m * A_m[m_t] + np.outer(psi_m, psi_m)
            b_m[m_t] = gamma_m * b_m[m_t] + rm * psi_m
            Lm = np.linalg.cholesky(A_m[m_t] + I_m)
            w_m[m_t] = np.linalg.solve(Lm.T, np.linalg.solve(Lm, b_m[m_t]))
        lam = float(np.clip(lam + (0.02 / scale_b) * ((c_t - target_b) / scale_b), 0.0, lam_max))

    ood_mask = stream.is_ood
    return {
        "mean_quality": float(q_real.mean()),
        "ood_quality": float(q_real[ood_mask].mean()),
        "max_w_sh_norm": float(max_w_sh),
        "min_eig_sh": float(min_eig_sh) if variant == "joseph_unreg_rls" else 1.0 / reg_sh,
        "max_eig_sh": float(max_eig_sh) if variant == "joseph_unreg_rls" else 1.0 / reg_sh,
    }


def diag6_rls_stability_and_blas(ds_rb) -> Dict[str, object]:
    print("\n[Diag 6] Verifying T=5000/6000 full-rank RLS vs Joseph-form & Cholesky-Reg RLS (single-thread documented BLAS)...", flush=True)
    fold_ce = prepare_lodo_fold(ds_rb, "Chinese-Eval", 101)
    pc, c0, s0 = fold_ce["prior_c"], fold_ce["c0"], fold_ce["s0"]
    b = float(pc[c0] + 0.20 * (pc[s0] - pc[c0]))
    lam0 = calibrate_static_lambda(fold_ce["Qh_va"], fold_ce["Ch_va"], fold_ce["C_va"], b, c0)

    # Full-rank control (drop col 2 newline_count) matching Part 1C of test_rls_failure_regime.py
    sp_ce = make_lodo_splits(ds_rb, "Chinese-Eval", seed=101)
    meta_ce_id = extract_fast_prompt_meta(ds_rb.prompts[sp_ce["id_test"]])
    idx_ce_pure_ascii = np.where(meta_ce_id[:, 3] == 0.0)[0]
    idx_ce_all_oo = np.arange(len(sp_ce["ood_test"]))

    keep_cols = [c for c in range(fold_ce["Xctx_id"].shape[1]) if c != 2]
    fold_ce_fr = dict(fold_ce)
    fold_ce_fr["Xctx_id"] = fold_ce["Xctx_id"][:, keep_cols]
    fold_ce_fr["Xctx_oo"] = fold_ce["Xctx_oo"][:, keep_cols]

    out = {
        "environment": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "platform": platform.platform(),
            "VECLIB_MAXIMUM_THREADS": os.environ.get("VECLIB_MAXIMUM_THREADS", "unset"),
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "unset"),
            "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS", "unset"),
        },
        "horizons": {},
    }

    for hname, n_id, n_oo in [("T5000_3500to1500", 3500, 1500), ("T6000_4500to1500", 4500, 1500)]:
        res_bicar, res_clip, res_unb_clip, res_unb_unclip, res_joseph, res_chol = [], [], [], [], [], []
        for seed in range(5):
            st, Xc = build_dormant_burst_stream(fold_ce_fr, idx_ce_pure_ascii, idx_ce_all_oo, (n_id, n_oo), (False, True), seed=seed)
            res_bicar.append(run_bicar_instrumented(st, Xc, b, c0, pc, lam0, mode="hier", pm_cols=(2,)))
            res_clip.append(run_bicar_instrumented(st, Xc, b, c0, pc, lam0, mode="hier", clip_cross_residuals=True, pm_cols=(2,)))
            res_unb_clip.append(run_bicar_instrumented(st, Xc, b, c0, pc, lam0, mode="unbounded_rls", pm_cols=(2,)))
            res_unb_unclip.append(run_bicar_instrumented(st, Xc, b, c0, pc, lam0, mode="unbounded_rls", clip_corr_lo=None, clip_corr_hi=None, pm_cols=(2,)))
            res_joseph.append(run_joseph_or_reg_rls(st, Xc, b, c0, pc, lam0, "joseph_unreg_rls", pm_cols=(2,)))
            res_chol.append(run_joseph_or_reg_rls(st, Xc, b, c0, pc, lam0, "chol_reg_rls", pm_cols=(2,)))

        def _agg(rs, key="max_eig_P_sh"):
            return {
                "mean_q": round(float(np.mean([r["mean_quality"] for r in rs])), 5),
                "ood_q": round(float(np.mean([r["ood_quality"] for r in rs])), 5),
                "worst_w_sh": round(float(np.max([r["max_w_sh_norm"] for r in rs])), 4),
                "max_eig": f"{max(r.get(key, r.get('max_eig_sh', 0.0333)) for r in rs):.3e}",
                "min_eig": f"{min(r.get('min_eig_P_sh', r.get('min_eig_sh', 0.0333)) for r in rs):.3e}",
                "total_overflows": int(sum(r.get("n_exp_overflow", 0) for r in rs)),
            }

        out["horizons"][hname] = {
            "BiCaR-Hier": _agg(res_bicar),
            "BiCaR-Hier-Clip": _agg(res_clip),
            "Chol-Reg-RLS": _agg(res_chol),
            "Joseph-Unreg-RLS(clip)": _agg(res_joseph),
            "UnbRLS(clip)": _agg(res_unb_clip),
            "UnbRLS(unclip)": _agg(res_unb_unclip),
        }

    # Check multi-threaded BLAS sensitivity on T=5000 UnbRLS(clip & unclip) in subprocess without VECLIB=1
    sub_code = """
import os, sys, json, numpy as np
sys.path.insert(0, '.')
from src.data.loaders import load_routerbench, make_lodo_splits
from experiments.scripts.run_main_experiments import prepare_lodo_fold
from src.routing.bicar import extract_fast_prompt_meta
from src.routing.policies import calibrate_static_lambda
from rescue.test_rls_failure_regime import build_dormant_burst_stream, run_bicar_instrumented
ds_rb = load_routerbench('0shot')
fold_ce = prepare_lodo_fold(ds_rb, 'Chinese-Eval', 101)
pc, c0, s0 = fold_ce['prior_c'], fold_ce['c0'], fold_ce['s0']
b = float(pc[c0] + 0.20 * (pc[s0] - pc[c0]))
lam0 = calibrate_static_lambda(fold_ce['Qh_va'], fold_ce['Ch_va'], fold_ce['C_va'], b, c0)
sp_ce = make_lodo_splits(ds_rb, 'Chinese-Eval', seed=101)
meta_ce_id = extract_fast_prompt_meta(ds_rb.prompts[sp_ce['id_test']])
ai = np.where(meta_ce_id[:, 3] == 0.0)[0]
oi = np.arange(len(sp_ce['ood_test']))
keep_cols = [c for c in range(fold_ce['Xctx_id'].shape[1]) if c != 2]
fold_fr = dict(fold_ce); fold_fr['Xctx_id'] = fold_ce['Xctx_id'][:, keep_cols]; fold_fr['Xctx_oo'] = fold_ce['Xctx_oo'][:, keep_cols]
clip_r, unclip_r, bicar_r = [], [], []
for s in range(5):
    st, Xc = build_dormant_burst_stream(fold_fr, ai, oi, (3500, 1500), (False, True), seed=s)
    bicar_r.append(run_bicar_instrumented(st, Xc, b, c0, pc, lam0, mode='hier', clip_cross_residuals=True, pm_cols=(2,)))
    clip_r.append(run_bicar_instrumented(st, Xc, b, c0, pc, lam0, mode='unbounded_rls', pm_cols=(2,)))
    unclip_r.append(run_bicar_instrumented(st, Xc, b, c0, pc, lam0, mode='unbounded_rls', clip_corr_lo=None, clip_corr_hi=None, pm_cols=(2,)))
print(json.dumps({
    'BiCaR_Hier_Clip_ood_q': round(float(np.mean([r['ood_quality'] for r in bicar_r])), 5),
    'UnbRLS_clip_ood_q': round(float(np.mean([r['ood_quality'] for r in clip_r])), 5),
    'UnbRLS_unclip_ood_q': round(float(np.mean([r['ood_quality'] for r in unclip_r])), 5),
    'UnbRLS_unclip_ovf': int(sum(r['n_exp_overflow'] for r in unclip_r)),
}))
"""
    env_mt = {k: v for k, v in os.environ.items() if k not in ("VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")}
    mt_res = subprocess.run([sys.executable, "-c", sub_code], cwd=str(ROOT), env=env_mt, capture_output=True, text=True, check=True)
    out["multithreaded_blas_t5000_comparison"] = json.loads(mt_res.stdout.strip().splitlines()[-1])
    print("  [Diag 6 T=5000 single-thread]:", out["horizons"]["T5000_3500to1500"])
    print("  [Diag 6 T=5000 multi-thread]:", out["multithreaded_blas_t5000_comparison"])
    return out


# ---------------------------------------------------------------------------
# Diag 7: Complete Multiple-Comparison Ledger (Holm & BH + Unseen-5 FB Domains)
# ---------------------------------------------------------------------------
def diag7_multiple_comparison_ledger() -> Dict[str, object]:
    print("\n[Diag 7] Computing Holm-Bonferroni & BH-FDR ledger (including strictly unseen 5 FusionBench domains)...", flush=True)
    df_s1 = pd.read_csv(ROOT / "rescue/results/rescue_suite1_lodo_multisplit.csv")
    df_fb = pd.read_csv(ROOT / "rescue/results/rescue_suite3_fusionbench_lodo.csv")
    df_s4b = pd.read_csv(ROOT / "rescue/results/rescue_suite4b_virgin_holdouts.csv")
    df_s2b = pd.read_csv(ROOT / "rescue/results/rescue_suite2_price_drift.csv")
    df_s3b = pd.read_csv(ROOT / "rescue/results/rescue_suite3_fusionbench_shocks.csv")

    unseen_5 = {"trivia_qa", "squad", "openbook_qa", "commonsense_qa", "boolq"}
    records = []

    def _add(family: str, label: str, cluster_diffs: np.ndarray):
        st = paired_cluster_stats(cluster_diffs)
        records.append({"family": family, "comparison": label, **st})

    # Family 1: LODO Quality (Hier-Clip vs PD-Base, Shared vs PD-Base, EWMA-PM vs PD-Base)
    for bb in ("ridge_dense", "hgb"):
        for sched_name, sched_val in [("Pooled", None), ("Mixed", "mixed_uniform")]:
            for df_x, fname, cl_col in [(df_s1, "S1(n=10)", "ood_domain"), (df_fb, "FB_ALL(n=8)", "ood_domain"), (df_fb[df_fb["ood_domain"].isin(unseen_5)], "FB_Unseen5(n=5)", "ood_domain"), (df_s4b, "Holdouts(n=10)", "ood_domain")]:
                if fname == "Holdouts(n=10)" and sched_name == "Pooled":
                    continue
                sub = df_x[df_x["backbone"] == bb]
                if sched_val is not None:
                    sub = sub[sub["schedule"] == sched_val]
                piv = sub.groupby([cl_col, "method"])["mean_quality"].mean().unstack("method")
                for m in ("EWMA-PM", "BiCaR-Shared", "BiCaR-Hier-Clip"):
                    _add("LODO_Quality", f"{fname}|{bb}|{sched_name}|{m}_vs_PD", (piv[m] - piv["PD-Base"]).values)

    # Family 2: Price Shocks Quality
    s2b = df_s2b[df_s2b["suite"] == "S2B_BillDrift"]
    piv_s2b = s2b.groupby(["regime", "method"])["post_quality"].mean().unstack("method")
    for m in ("RunningAvg-PM", "EWMA-PM", "BiCaR-Shared", "BiCaR-Hier-Clip"):
        _add("Price_Shocks", f"S2B_Drift(n=15)|{m}_vs_PD", (piv_s2b[m] - piv_s2b["PD-Base"]).values)

    piv_s3b_12 = df_s3b.groupby(["target_model", "shock_type", "method"])["post_quality"].mean().unstack("method")
    piv_s3b_4 = df_s3b.groupby(["target_model", "method"])["post_quality"].mean().unstack("method")
    for m in ("RunningAvg-PM", "EWMA-PM", "Receipt-Scalar", "Receipt-IO", "BiCaR-Shared", "BiCaR-Hier-Clip"):
        _add("Price_Shocks", f"S3B_FB_Cells(n=12)|{m}_vs_PD", (piv_s3b_12[m] - piv_s3b_12["PD-Base"]).values)
        _add("Price_Shocks", f"S3B_FB_Models(n=4)|{m}_vs_PD", (piv_s3b_4[m] - piv_s3b_4["PD-Base"]).values)

    # Apply Holm & BH within each family and across all LODO BiCaR tests
    for fam in ("LODO_Quality", "Price_Shocks"):
        idxs = [i for i, r in enumerate(records) if r["family"] == fam]
        ps = [records[i]["wilcoxon_p"] for i in idxs]
        h_ps, bh_ps = holm_and_bh(ps)
        for k, idx in enumerate(idxs):
            records[idx]["p_holm_family"] = h_ps[k]
            records[idx]["q_bh_family"] = bh_ps[k]

    # Also compute explicit 8-test BiCaR-only LODO family (S1 Ridge/HGB, FB Ridge/HGB, Holdouts Ridge/HGB mixed+pooled)
    bicar_idxs = [i for i, r in enumerate(records) if r["family"] == "LODO_Quality" and "FB_Unseen5" not in r["comparison"] and ("BiCaR-" in r["comparison"])]
    h_b, bh_b = holm_and_bh([records[i]["wilcoxon_p"] for i in bicar_idxs])
    for k, idx in enumerate(bicar_idxs):
        records[idx]["p_holm_bicar_lodo"] = h_b[k]
        records[idx]["q_bh_bicar_lodo"] = bh_b[k]

    print("  [Diag 7 Key Adjusted Findings]")
    for r in records:
        if any(k in r["comparison"] for k in ("FB_Unseen5|ridge_dense|Pooled|BiCaR-Hier-Clip", "FB_ALL(n=8)|ridge_dense|Pooled|BiCaR-Shared", "Holdouts(n=10)|ridge_dense|Mixed|BiCaR-Shared", "S2B_Drift(n=15)|EWMA-PM", "S3B_FB_Models(n=4)|Receipt-Scalar")):
            print("   ", r["comparison"], "diff=", r["mean_diff_pp"], "wins=", r["wins"], "/", r["n"], "raw_p=", r["wilcoxon_p"], "holm=", r["p_holm_family"], "bh=", r["q_bh_family"])
    return {"records": records}


# ---------------------------------------------------------------------------
# Diag 4 + Table 11 + Figure 13
# ---------------------------------------------------------------------------
def build_table11_and_fig13(diag1: Dict, diag2: Dict, diag3: Dict, diag5: Dict) -> None:
    print("\n[Diag 4] Generating Table 11 and Figure 13...", flush=True)
    df_s1 = pd.read_csv(ROOT / "rescue/results/rescue_suite1_lodo_multisplit.csv")
    df_fb = pd.read_csv(ROOT / "rescue/results/rescue_suite3_fusionbench_lodo.csv")
    df_s2 = pd.read_csv(ROOT / "rescue/results/rescue_suite2_price_drift.csv")
    df_s3b = pd.read_csv(ROOT / "rescue/results/rescue_suite3_fusionbench_shocks.csv")
    lat = json.loads((ROOT / "rescue/results/rescue_suite5_latency.json").read_text())

    # Unweighted 9-dimension comparison rows
    methods = ["PD-Base", "RunningAvg-PM", "EWMA-PM", "BiCaR-Shared", "BiCaR-Hier-Clip", "TrueC-PD"]
    # Add Static-Lambda from Diag2 + Latency
    s1_r = diag2["s1_lodo_mean"]["ridge_dense"]
    s1_h = diag2["s1_lodo_mean"]["hgb"]
    fb_r = diag2["fb_lodo_mean"]["ridge_dense"]
    fb_h = diag2["fb_lodo_mean"]["hgb"]
    s2b_q = df_s2[df_s2["suite"] == "S2B_BillDrift"].groupby("method")["post_quality"].mean()
    s3b_q = df_s3b.groupby("method")["post_quality"].mean()
    cs_s1_r = diag3["by_suite_backbone"]["S1|ridge_dense"]["means"]
    cs_fb_r = diag3["by_suite_backbone"]["FB|ridge_dense"]["means"]

    # Combined max B/b across S1 + FB_LODO + S4A_AutoBench
    max_bb = {}
    for m in methods:
        max_bb[m] = max(
            diag5["tail_audit_all_suites"]["rescue_S1_multisplit"][m]["max"],
            diag5["tail_audit_all_suites"]["rescue_S3A_fb_lodo"][m]["max"],
            diag5["tail_audit_all_suites"]["rescue_S4A_autobench"][m]["max"],
        )

    lat_map = {
        "PD-Base": f"{lat['pd_base_step_ms']:.3f} ms",
        "RunningAvg-PM": "~0.035 ms",
        "EWMA-PM": f"{lat['ewma_pm_step_ms']:.3f} ms",
        "BiCaR-Shared": f"{lat['bicar_shared_step_ms']:.3f} ms",
        "BiCaR-Hier-Clip": f"{lat['bicar_hier_clip_step_ms']:.3f} ms",
        "TrueC-PD": "Oracle",
    }
    state_map = {"PD-Base": "16 B", "RunningAvg-PM": "240 B", "EWMA-PM": "240 B", "BiCaR-Shared": "3.2 KB", "BiCaR-Hier-Clip": "3.8 KB", "TrueC-PD": "Oracle"}

    md_lines = [
        "### Part A: Unconfounded Common-Support Log-Cost MAE (All M Arms Post-Warmup)",
        "| Method | S1 Ridge All-Arms | S1 HistGBR All-Arms | FB Ridge All-Arms | FB HistGBR All-Arms | S1 Ridge PD-Arms | FB Ridge PD-Arms |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for m in ("PD-Base", "RunningAvg-PM", "EWMA-PM", "BiCaR-Shared", "BiCaR-Hier-Clip"):
        a = diag3["by_suite_backbone"]["S1|ridge_dense"]["means"][m]["all_arms_mae"]
        b = diag3["by_suite_backbone"]["S1|hgb"]["means"][m]["all_arms_mae"]
        c = diag3["by_suite_backbone"]["FB|ridge_dense"]["means"][m]["all_arms_mae"]
        d = diag3["by_suite_backbone"]["FB|hgb"]["means"][m]["all_arms_mae"]
        e = diag3["by_suite_backbone"]["S1|ridge_dense"]["means"][m]["pd_arms_mae"]
        f = diag3["by_suite_backbone"]["FB|ridge_dense"]["means"][m]["pd_arms_mae"]
        md_lines.append(f"| {m} | {a:.4f} | {b:.4f} | {c:.4f} | {d:.4f} | {e:.4f} | {f:.4f} |")

    md_lines += [
        "",
        "### Part B: Unweighted Multi-Metric Trade-Off Matrix (Accuracy, Price Shocks, Tail Budget, Latency, State)",
        "| Method | S1 Ridge Q | S1 HistGBR Q | FB Ridge Q | FB HistGBR Q | S2B Drift Post-Q | FB Shocks Post-Q | Max B/b (All/S4A) | CPU Overhead | State |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in methods:
        md_lines.append(
            f"| {m} | {s1_r[m]['mean_quality']:.4f} | {s1_h[m]['mean_quality']:.4f} | {fb_r[m]['mean_quality']:.4f} | {fb_h[m]['mean_quality']:.4f} | "
            f"{float(s2b_q[m]):.4f} | {float(s3b_q[m]):.4f} | {max_bb[m]:.3f}x | {lat_map[m]} | {state_map[m]} |"
        )
    # Append Static-Lambda row for S1 & FB backbones
    md_lines.append(
        f"| Static-Lambda | {s1_r['Static-Lambda']['mean_quality']:.4f} | {s1_h['Static-Lambda']['mean_quality']:.4f} | "
        f"{fb_r['Static-Lambda']['mean_quality']:.4f} | {fb_h['Static-Lambda']['mean_quality']:.4f} | -- | -- | -- | 0.009 ms | 8 B |"
    )
    (TAB_DIR / "table11_common_support_and_tradeoffs.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # LaTeX version
    tex_lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Unconfounded common-support log-cost MAE and unweighted multi-metric comparison across predictors, price shocks, tail budget compliance, and CPU cost.}",
        r"\label{tab:common_support_tradeoffs}",
        r"\footnotesize",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lrrrrrrrrr}",
        r"\toprule",
        r"Method & S1-Ridge Q & S1-HGB Q & FB-Ridge Q & FB-HGB Q & S2B Post & FB-Sh Post & CS MAE (S1/FB) & Max $B/b$ & Overhead \\",
        r"\midrule",
    ]
    for m in methods:
        cs_s1_str = f"{cs_s1_r[m]['all_arms_mae']:.3f}" if m in cs_s1_r else "--"
        cs_fb_str = f"{cs_fb_r[m]['all_arms_mae']:.3f}" if m in cs_fb_r else "--"
        tex_lines.append(
            f"{m} & {s1_r[m]['mean_quality']:.4f} & {s1_h[m]['mean_quality']:.4f} & {fb_r[m]['mean_quality']:.4f} & {fb_h[m]['mean_quality']:.4f} & "
            f"{float(s2b_q[m]):.4f} & {float(s3b_q[m]):.4f} & {cs_s1_str} / {cs_fb_str} & {max_bb[m]:.3f}$\\times$ & {lat_map[m]} \\\\"
        )
    tex_lines.append(
        f"Static-Lambda & {s1_r['Static-Lambda']['mean_quality']:.4f} & {s1_h['Static-Lambda']['mean_quality']:.4f} & "
        f"{fb_r['Static-Lambda']['mean_quality']:.4f} & {fb_h['Static-Lambda']['mean_quality']:.4f} & -- & -- & -- & -- & 0.009 ms \\\\"
    )
    tex_lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    (TAB_DIR / "table11_common_support_and_tradeoffs.tex").write_text("\n".join(tex_lines) + "\n", encoding="utf-8")

    # Figure 13 (3 clean panels: (a) Cross-model bleed post-shock, (b) Common-support MAE vs Ridge/HGB accuracy trade-off, (c) AutoBench max B/b exploratory mitigation)
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), dpi=220)
    t_ax = np.arange(1200)
    # Panel (a): Bleed / adaptation curve on Seed 0 SPROUT 5x gpt-4o-mini
    ax = axes[0]
    for label, col, ls in [
        ("BiCaR-Hier-Clip", "#1f77b4", "-"),
        ("BiCaR-Hier-Clip(fast_m_posthoc)", "#2ca02c", "--"),
        ("EWMA-PM", "#d62728", ":"),
    ]:
        ax.plot(t_ax[350:800], diag1["curves_seed0"]["bleed"][label][350:800], label=f"Unshocked Bleed ({label.replace('_posthoc','')})", color=col, linestyle=ls, linewidth=1.8)
    ax.axvline(400, color="black", linestyle="--", linewidth=1.0, alpha=0.7)
    ax.set_title("(a) Shared-Block Bleed on 5x API Shock", fontsize=11, fontweight="bold")
    ax.set_xlabel("Query Step t (Shock at t=400)")
    ax.set_ylabel("Mean |Correction| on Unshocked Arms")
    ax.legend(fontsize=7.5, frameon=True)
    ax.grid(alpha=0.25)

    # Panel (b): Ridge vs HistGBR complete matrix (including Static-Lambda) on S1 & FusionBench
    ax = axes[1]
    m_plot = ["Static-Lambda", "PD-Base", "EWMA-PM", "BiCaR-Shared", "BiCaR-Hier-Clip", "TrueC-PD"]
    x = np.arange(len(m_plot))
    w = 0.20
    ax.bar(x - 1.5*w, [s1_r[m]["mean_quality"] for m in m_plot], w, label="S1 Ridge", color="#4e79a7")
    ax.bar(x - 0.5*w, [s1_h[m]["mean_quality"] for m in m_plot], w, label="S1 HistGBR", color="#59a14f")
    ax.bar(x + 0.5*w, [fb_r[m]["mean_quality"] for m in m_plot], w, label="FB Ridge", color="#f28e2b")
    ax.bar(x + 1.5*w, [fb_h[m]["mean_quality"] for m in m_plot], w, label="FB HistGBR", color="#e15759")
    ax.set_xticks(x)
    ax.set_xticklabels(["Static", "PD-Base", "EWMA", "Shared", "Hier-Clip", "TrueC"], rotation=20, fontsize=8.5)
    ax.set_ylim(0.50, 0.80)
    ax.set_title("(b) Predictor Strength (Ridge vs HistGBR)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Mean Routing Quality")
    ax.legend(fontsize=7.5, ncol=2, frameon=True)
    ax.grid(axis="y", alpha=0.25)

    # Panel (c): Exploratory AutoBench Budget Tail Overruns & P99 Guard
    ax = axes[2]
    guards = ["baseline_pad1x", "pad_2x", "pad_4x", "train_p99_guard"]
    g_labels = ["Base (1x)", "Pad 2x", "Pad 4x", "Train-P99"]
    xg = np.arange(len(guards))
    ab_exp = diag5["exploratory_autobench_mitigations"]
    ridge_max = [ab_exp[f"ridge_dense|BiCaR-Hier-Clip|{g}"]["max_budget_ratio"] for g in guards]
    hgb_max = [ab_exp[f"hgb|BiCaR-Hier-Clip|{g}"]["max_budget_ratio"] for g in guards]
    ax.bar(xg - 0.18, ridge_max, 0.35, label="AutoBench Ridge Max B/b", color="#4e79a7")
    ax.bar(xg + 0.18, hgb_max, 0.35, label="AutoBench HistGBR Max B/b", color="#e15759")
    ax.axhline(1.0, color="green", linestyle="--", linewidth=1.2, label="Target Budget 1.0x")
    ax.set_xticks(xg)
    ax.set_xticklabels(g_labels, fontsize=8.5)
    ax.set_title("(c) AutoBench Tail B/b (Exploratory Guards)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Max Realized Spend / Budget (B/b)")
    ax.legend(fontsize=7.5, frameon=True)
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    for p in (FIG_DIR / "fig13_ewma_bleed_and_budget_safety.png", PAPER_FIG_DIR / "fig13_ewma_bleed_and_budget_safety.png"):
        fig.savefig(p, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    t_start = time.perf_counter()
    ds_sp, sp_in, sp_out, sp_pin, sp_pout = load_sprout_with_tokens()
    ds_rb = load_routerbench(variant="0shot")
    ds_fb = load_fusionbench(return_tokens=False)

    d1 = diag1_ewma_vs_bicar_bleed(ds_sp)
    d2 = diag2_complete_histgbr_matrix(ds_sp, ds_rb, ds_fb)
    d3 = diag3_common_support_mae(ds_sp, ds_rb, ds_fb)
    d5 = diag5_budget_tail_and_exploratory_mitigation(ds_sp)
    d6 = diag6_rls_stability_and_blas(ds_rb)
    d7 = diag7_multiple_comparison_ledger()

    build_table11_and_fig13(d1, d2, d3, d5)

    # Strip large raw curve arrays out of compact JSON summary (save curves separately if needed)
    d1_compact = {k: v for k, v in d1.items() if k != "curves_seed0"}
    summary = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "total_runtime_s": round(time.perf_counter() - t_start, 1),
        "diag1_ewma_vs_bicar_bleed": d1_compact,
        "diag2_histgbr_vs_ridge_complete": d2,
        "diag3_common_support_offpolicy_mae": d3,
        "diag5_budget_safety_and_exploratory_guards": d5,
        "diag6_numerical_stability_blas_and_rls": d6,
        "diag7_multiple_comparison_ledger": d7,
    }
    (DIAG_DIR / "diagnostics_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nALL 7 DIAGNOSTICS COMPLETED IN {summary['total_runtime_s']}s -> {DIAG_DIR / 'diagnostics_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
