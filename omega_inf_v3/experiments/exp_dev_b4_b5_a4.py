#!/usr/bin/env python3
"""Dev-only investigation for B4 Controllers, A1 Historical Tariffs, B2 Orthogonality, B5 TrainP99, and A4 SignRun Sensitivity.

STRICT QUARANTINE & ISOLATION BOUNDARY:
  - Uses ONLY dev splits (split_seed=101):
      * SPROUT-o3mini (RAGBench LODO, split 101)
      * RouterBench-0shot (MBPP LODO, split 101)
      * LLMRouterBench-Frontier (Dev25 50/25/25 ID + hle LODO, split 101)
      * AutoBench-2026-10 (Dev25 50/25/25 fold, split 101)
  - NEVER accesses {202, 303}, AutoBench Sealed25, held-out 75% Frontier, FusionBench PartialTest/ThinkTest, r2bench, or xroutebench.
  - Reuses omega_inf_v3/src/{mechanisms_v3,router_v3,historical_tariffs_v3}.py.
  - Writes strictly inside omega_inf_v3/results/dev_b4_b5_a4.csv (< 4 MB).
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
    make_lodo_splits,
)
from src.features.featurizer import PromptFeaturizer
from src.models.predictors import ExAnteRoutingPredictors
from src.routing.policies import StreamBatch, calibrate_static_lambda, solve_offline_lp_oracle

from omega_inf_v2.src.calibrators_alt import BaseOnlineCalibrator, SignRunEwmaPmCalibrator, build_calibrator
from omega_inf_v2.src.fresh_loaders_v2 import load_llmrouterbench_frontier
from omega_inf_v2.src.risk_control import IdentityRiskGuard, StaticMultRiskGuard, compute_train_p99_guard
from omega_inf_v2.src.stats_v2 import (
    budget_tail_summary,
    cluster_paired_stats,
    matched_spend_pareto_delta,
    price_cut_discovery_delay,
    shock_recovery_steps,
)

from omega_inf_v3.src.historical_tariffs_v3 import build_historical_tariff_stream
from omega_inf_v3.src.mechanisms_v3 import compute_train_p99_per_model_guard, matched_quality_dollar_savings
from omega_inf_v3.src.router_v3 import run_v3_policy

OUT_DIR = ROOT / "omega_inf_v3" / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CSV_PATH = OUT_DIR / "dev_b4_b5_a4.csv"


# ---------------------------------------------------------------------------
# Strict Dev-Only Fold Preparation (split_seed = 101 ONLY)
# ---------------------------------------------------------------------------

def _prepare_sprout_dev_fold(sp_seed: int = 101) -> Dict[str, object]:
    ds, in_tok, out_tok, _, _ = load_sprout_with_tokens()
    splits = make_lodo_splits(ds, ood_domain="RAGBench", seed=sp_seed, train_frac=0.60, val_frac=0.20)
    tr, va, te_id, te_oo = splits["id_train"], splits["id_val"], splits["id_test"], splits["ood_test"]
    fold = prepare_fold_multi_backbone(ds, "RAGBench", sp_seed, backbones=("ridge_dense", "hgb"))
    fold["in_tok_id"] = in_tok[te_id]
    fold["out_tok_id"] = out_tok[te_id]
    fold["in_tok_oo"] = in_tok[te_oo]
    fold["out_tok_oo"] = out_tok[te_oo]
    return fold


def _prepare_frontier_dev25_fold(sp_seed: int = 101) -> Dict[str, object]:
    """Strictly Dev25 split=101 on LLMRouterBench-Frontier (HLE LODO + 50/25/25 ID split), plus id_train C/Ch."""
    ds, in_tok, out_tok, _, _ = load_llmrouterbench_frontier(return_tokens=True)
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
            "Ch_tr": pred.predict_cost(f_tr),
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
        "C_tr": ds.C[tr],
        "C_va": ds.C[va],
        "Q_id": ds.Q[te_id],
        "C_id": ds.C[te_id],
        "Xctx_id": f_id["bicar_ctx"],
        "in_tok_id": in_tok[te_id],
        "out_tok_id": out_tok[te_id],
        "Q_oo": ds.Q[te_oo],
        "C_oo": ds.C[te_oo],
        "Xctx_oo": f_oo["bicar_ctx"],
        "in_tok_oo": in_tok[te_oo],
        "out_tok_oo": out_tok[te_oo],
        "preds_by_bb": preds_by_bb,
    }


def _prepare_autobench_dev25_fold(sp_seed: int = 101) -> Dict[str, object]:
    """Strictly Dev25 split=101 on AutoBench-2026-10 (matching stage2/stage3b), plus id_train C/Ch."""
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
            "Ch_tr": pred.predict_cost(f_tr),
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
        "C_tr": ds_ab.C[ab_tr],
        "C_va": ds_ab.C[ab_va],
        "Q_id": ds_ab.Q[ab_dev],
        "C_id": ds_ab.C[ab_dev],
        "Xctx_id": f_dv["bicar_ctx"],
        "Q_oo": ds_ab.Q[ab_dev],
        "C_oo": ds_ab.C[ab_dev],
        "Xctx_oo": f_dv["bicar_ctx"],
        "preds_by_bb": preds_by_bb,
    }


# ---------------------------------------------------------------------------
# Stream Construction & Execution Helpers
# ---------------------------------------------------------------------------

def _make_calibrator(cal_name: str, k_run: int, M: int, p_dim: int) -> BaseOnlineCalibrator:
    if cal_name == "SignRun-EWMA":
        return SignRunEwmaPmCalibrator(n_models=M, k_run=k_run)
    return build_calibrator(cal_name, n_models=M, p_dim=p_dim)


def _build_regime_stream(
    ds_key: str,
    fold: Dict[str, object],
    bb: str,
    reg: str,
    T: int,
    seed: int,
    seed_base: int,
    hike_arm: int,
    cut_arm: int,
) -> Tuple[StreamBatch, np.ndarray, Optional[int], str, List[int]]:
    """Build stream for a regime (ID, LODO, Price_5x, Price_Cut025, Combined_LODO+Price, or A1 Historical Tariff)."""
    mnames: List[str] = list(fold["model_names"])
    t_shock = T // 3
    if reg in ("LODO", "Combined_LODO+Price"):
        st_base, X_ctx = build_lodo_stream_for_bb(fold, bb, T=T, pi_ood=0.40, schedule="mixed_uniform", seed=seed + seed_base)
    else:
        st_base, X_ctx = build_id_stream_for_bb(fold, bb, T=T, seed=seed + seed_base + 50)

    M = st_base.Q_true.shape[1]
    C_mod = st_base.C_true.copy()
    pre_post: Optional[int] = None
    rec_mode = "none"
    rec_arms: List[int] = []

    if reg in ("Price_5x", "Combined_LODO+Price"):
        C_mod[t_shock:, hike_arm] *= 5.0
        pre_post = t_shock
        rec_mode = "hike"
        rec_arms = [hike_arm]
    elif reg == "Price_Cut025":
        C_mod[t_shock:, cut_arm] *= 0.25
        pre_post = t_shock
        rec_mode = "cut"
        rec_arms = [cut_arm]
    elif reg.startswith("SPROUT_Hist_") or reg.startswith("Frontier_Hist_") or reg == "MultiProvider_Hist_Combined":
        ip = np.where(~st_base.is_ood)[0]
        op = np.where(st_base.is_ood)[0]
        in_tok_st = np.empty((T, M), dtype=np.float64)
        out_tok_st = np.empty((T, M), dtype=np.float64)
        in_tok_st[ip] = fold["in_tok_id"][st_base.indices[ip]]
        out_tok_st[ip] = fold["out_tok_id"][st_base.indices[ip]]
        if len(op) > 0:
            in_tok_st[op] = fold["in_tok_oo"][st_base.indices[op]]
            out_tok_st[op] = fold["out_tok_oo"][st_base.indices[op]]

        C_mod, _ = build_historical_tariff_stream(reg, mnames, st_base.C_true, in_tok_st, out_tok_st)
        if reg == "SPROUT_Hist_Aug2024_GPT4o_Cut":
            pre_post = t_shock
            rec_mode = "cut"
            rec_arms = [i for i, m in enumerate(mnames) if m.lower().endswith("gpt-4o")]
        elif reg == "SPROUT_Hist_Jun2025_o3_Cut80":
            pre_post = t_shock
            rec_mode = "cut"
            rec_arms = [i for i, m in enumerate(mnames) if "o3-mini" in m.lower()]
        elif reg == "Frontier_Hist_DeepSeek_Feb2025_Hike":
            pre_post = t_shock
            rec_mode = "hike"
            rec_arms = [i for i, m in enumerate(mnames) if "deepseek-v3" in m.lower()]
        elif reg == "Frontier_Hist_Gemini25Flash_Jun2025_GA":
            pre_post = t_shock
            rec_mode = "hike"
            rec_arms = [i for i, m in enumerate(mnames) if "gemini-2.5-flash" in m.lower()]
        elif reg == "Frontier_Hist_DeepSeek_Sep2025_UnifiedCut":
            pre_post = t_shock
            rec_mode = "cut"
            rec_arms = [i for i, m in enumerate(mnames) if "deepseek" in m.lower()]
        elif reg == "Frontier_Hist_DeepSeek_Diurnal_OffPeak":
            pre_post = None
            rec_mode = "none"
        elif reg == "MultiProvider_Hist_Combined":
            pre_post = max(1, T // 5)
            rec_mode = "none"

    is_ood_arr = (
        st_base.is_ood
        if reg in ("LODO", "Combined_LODO+Price")
        else (np.arange(T) >= pre_post if pre_post is not None else st_base.is_ood)
    )
    st = StreamBatch(
        st_base.indices,
        is_ood_arr,
        st_base.Q_true,
        C_mod,
        st_base.Q_hat,
        st_base.C_hat,
        st_base.z_ood,
        st_base.ens_std,
        f"{ds_key}_{reg}",
        st_base.pi_ood,
        seed,
    )
    return st, X_ctx, pre_post, rec_mode, rec_arms


def _compute_recovery_steps(chosen: np.ndarray, rec_mode: str, rec_arms: List[int], t_ev: Optional[int]) -> float:
    if t_ev is None or not rec_arms or rec_mode == "none":
        return float("nan")
    if rec_mode == "hike":
        return float(np.mean([shock_recovery_steps(chosen, arm, t_ev) for arm in rec_arms]))
    if rec_mode == "cut":
        return float(min(price_cut_discovery_delay(chosen, arm, t_ev) for arm in rec_arms))
    return float("nan")


def _eval_single_config(
    suite: str,
    st: StreamBatch,
    X_ctx: np.ndarray,
    target_b: float,
    c0: int,
    pc: np.ndarray,
    lam0: float,
    meta_base: Dict[str, object],
    cal_name: str,
    k_run: int,
    ctrl: str,
    eta: float,
    convex_beta: float,
    guard_name: str,
    guard_mult: Optional[np.ndarray | float],
    pre_post: Optional[int],
    rec_mode: str,
    rec_arms: List[int],
) -> Dict[str, object]:
    M = st.Q_true.shape[1]
    p_dim = X_ctx.shape[1] + 1
    cal = _make_calibrator(cal_name, k_run=k_run, M=M, p_dim=p_dim)
    if guard_name == "NoGuard" or guard_mult is None:
        rg = IdentityRiskGuard(M)
    else:
        rg = StaticMultRiskGuard(M, guard_mult, label=guard_name)

    res = run_v3_policy(
        st,
        X_ctx,
        target_b,
        c0,
        pc,
        lam0,
        cost_calibrator=cal,
        controller=ctrl,
        eta=eta,
        convex_beta=convex_beta,
        risk_guard=rg,
    )
    qr = np.asarray(res["q_real"], dtype=np.float64)
    chosen = np.asarray(res["chosen"], dtype=np.int64)
    pre_q = float(qr[:pre_post].mean()) if pre_post is not None else float("nan")
    post_q = float(qr[pre_post:].mean()) if pre_post is not None else float(res["mean_quality"])
    rec = _compute_recovery_steps(chosen, rec_mode, rec_arms, pre_post)
    n_resets = int(getattr(cal, "n_resets", 0))

    if cal_name == "SignRun-EWMA":
        cal_tag = f"SignRun-EWMA(k={k_run})"
    else:
        cal_tag = cal_name
    cfg_name = f"{cal_tag}|{ctrl}(eta={eta:g})"
    if convex_beta != 0.0:
        cfg_name += f"|Convex({convex_beta:.2f})"
    if guard_name != "NoGuard":
        cfg_name += f"|{guard_name}"

    row = dict(meta_base)
    row.update({
        "suite": suite,
        "config_name": cfg_name,
        "calibrator": cal_tag,
        "k_run": int(k_run) if cal_name == "SignRun-EWMA" else 0,
        "controller": ctrl,
        "eta": float(eta),
        "convex_beta": float(convex_beta),
        "risk_guard": guard_name,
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
        "mean_lambda": float(res["mean_lambda"]),
        "final_lambda": float(res["final_lambda"]),
        "std_lambda": float(res["std_lambda"]),
        "recovery_or_delay_steps": rec,
        "n_resets": n_resets,
    })
    return row


# ---------------------------------------------------------------------------
# Dataset Worker
# ---------------------------------------------------------------------------

def _run_dataset_worker(ds_key: str) -> Tuple[List[Dict[str, object]], Dict[str, object]]:
    t_start = time.perf_counter()
    guard_info: Dict[str, object] = {}

    if ds_key == "SPROUT":
        fold = _prepare_sprout_dev_fold(101)
        bfs = (0.05, 0.10, 0.20, 0.35, 0.50)
        regimes = (
            "ID",
            "LODO",
            "Price_5x",
            "Price_Cut025",
            "Combined_LODO+Price",
            "SPROUT_Hist_Aug2024_GPT4o_Cut",
            "SPROUT_Hist_Jun2025_o3_Cut80",
        )
        T = 1000
        mnames = fold["model_names"]
        hike_arm = mnames.index("openai-gpt-4o-mini")
        cut_arm = mnames.index("openai-gpt-4o")
        seed_base = 1000
        run_b5 = False
        b5_bfs = ()
    elif ds_key == "RouterBench":
        ds = load_routerbench(variant="0shot")
        fold = prepare_fold_multi_backbone(ds, "MBPP", 101, backbones=("ridge_dense", "hgb"))
        bfs = (0.05, 0.10, 0.20, 0.35, 0.50)
        regimes = ("ID", "LODO", "Price_5x", "Price_Cut025", "Combined_LODO+Price")
        T = 1000
        mnames = fold["model_names"]
        hike_arm = mnames.index("zero-one-ai/Yi-34B-Chat")
        cut_arm = mnames.index("gpt-4-1106-preview")
        seed_base = 2000
        run_b5 = False
        b5_bfs = ()
    elif ds_key == "Frontier_Dev25":
        fold = _prepare_frontier_dev25_fold(101)
        bfs = (0.05, 0.10, 0.20, 0.35, 0.50)
        regimes = (
            "ID",
            "LODO",
            "Price_5x",
            "Price_Cut025",
            "Combined_LODO+Price",
            "Frontier_Hist_DeepSeek_Feb2025_Hike",
            "Frontier_Hist_DeepSeek_Diurnal_OffPeak",
            "Frontier_Hist_Gemini25Flash_Jun2025_GA",
            "Frontier_Hist_DeepSeek_Sep2025_UnifiedCut",
            "MultiProvider_Hist_Combined",
        )
        T = 800
        mnames = fold["model_names"]
        hike_arm = mnames.index("qwen3-235b-a22b-2507")
        cut_arm = mnames.index("gpt-5")
        seed_base = 3000
        run_b5 = True
        b5_bfs = (0.05, 0.10, 0.15)
    elif ds_key == "AutoBench_Dev25":
        fold = _prepare_autobench_dev25_fold(101)
        bfs = (0.03, 0.06, 0.10, 0.20)
        regimes = ("ID", "Price_5x", "Price_Cut025")
        T = 400
        mnames = fold["model_names"]
        hike_arm = mnames.index("Deepseek-v4-flash-0731")
        cut_arm = mnames.index("Gpt-5.6-luna")
        seed_base = 4000
        run_b5 = True
        b5_bfs = (0.03, 0.06, 0.10, 0.20)
    else:
        raise ValueError(ds_key)

    pc, c0, s0 = fold["prior_c"], int(fold["c0"]), int(fold["s0"])
    controllers = (("pd_base", 0.02), ("pd_damped", 0.005), ("mirror_exp", 0.05))
    b4_cals = ("PD-Base", "EWMA-PM", "SignRun-EWMA", "BiCaR-Shared")

    rows: List[Dict[str, object]] = []

    for bb in ("ridge_dense", "hgb"):
        pr = fold["preds_by_bb"][bb]

        # Fit B5 TrainP99 guards strictly on id_train ONLY
        g_glob = None
        g_pm = None
        if run_b5:
            C_tr = fold["C_tr"]
            Ch_tr = pr["Ch_tr"]
            g_glob = float(compute_train_p99_guard(C_tr, Ch_tr, per_model=False, quantile=0.99))
            g_pm = compute_train_p99_per_model_guard(C_tr, Ch_tr, quantile=0.99, min_mult=1.0, max_mult=5.0, min_valid=20)
            guard_info[f"{ds_key}|{bb}"] = {
                "global_mult": g_glob,
                "per_model_min": float(np.min(g_pm)),
                "per_model_median": float(np.median(g_pm)),
                "per_model_max": float(np.max(g_pm)),
                "per_model_dict": {m: round(float(v), 4) for m, v in zip(mnames, g_pm)},
            }

        all_bfs = sorted(set(bfs) | set(b5_bfs))
        for bf in all_bfs:
            in_main = bf in bfs
            in_b5 = run_b5 and (bf in b5_bfs)
            target_b = float(pc[c0] + bf * (pc[s0] - pc[c0]))
            lam0 = calibrate_static_lambda(pr["Qh_va"], pr["Ch_va"], fold["C_va"], target_b, c0)

            for reg in regimes:
                for seed in (0, 1):
                    st, X_ctx, pre_post, rec_mode, rec_arms = _build_regime_stream(
                        ds_key, fold, bb, reg, T, seed, seed_base, hike_arm, cut_arm
                    )
                    lp_oracle = solve_offline_lp_oracle(st.Q_true, st.C_true, target_b)
                    meta_base = {
                        "dataset": ds_key,
                        "regime": reg,
                        "backbone": bb,
                        "budget_frac": float(bf),
                        "target_b": target_b,
                        "seed": int(seed),
                        "offline_lp_q": float(lp_oracle["quality"]),
                    }

                    if in_main:
                        # 1. B4 + A1 Minimal Pairs (12 configs)
                        for cal_name in b4_cals:
                            for ctrl, eta in controllers:
                                rows.append(
                                    _eval_single_config(
                                        "B4_A1", st, X_ctx, target_b, c0, pc, lam0, meta_base,
                                        cal_name=cal_name, k_run=4, ctrl=ctrl, eta=eta,
                                        convex_beta=0.0, guard_name="NoGuard", guard_mult=None,
                                        pre_post=pre_post, rec_mode=rec_mode, rec_arms=rec_arms,
                                    )
                                )

                        # 2. B2 Orthogonality Check (2 configs)
                        for cal_name, ctrl, eta in (
                            ("EWMA-PM", "pd_damped", 0.005),
                            ("SignRun-EWMA", "mirror_exp", 0.05),
                        ):
                            rows.append(
                                _eval_single_config(
                                    "B2_Ortho", st, X_ctx, target_b, c0, pc, lam0, meta_base,
                                    cal_name=cal_name, k_run=4, ctrl=ctrl, eta=eta,
                                    convex_beta=0.15, guard_name="NoGuard", guard_mult=None,
                                    pre_post=pre_post, rec_mode=rec_mode, rec_arms=rec_arms,
                                )
                            )

                        # 4. A4 SignRun-EWMA k_run Sensitivity (k in {2, 3, 5, 6}; k=4 & EWMA-PM are in B4_A1)
                        for k_val in (2, 3, 5, 6):
                            for ctrl, eta in controllers:
                                rows.append(
                                    _eval_single_config(
                                        "A4_SignRun", st, X_ctx, target_b, c0, pc, lam0, meta_base,
                                        cal_name="SignRun-EWMA", k_run=k_val, ctrl=ctrl, eta=eta,
                                        convex_beta=0.0, guard_name="NoGuard", guard_mult=None,
                                        pre_post=pre_post, rec_mode=rec_mode, rec_arms=rec_arms,
                                    )
                                )

                    if in_b5:
                        # 3. B5 Per-Model vs Global TrainP99 vs NoGuard (18 configs)
                        for guard_name, g_mult in (
                            ("NoGuard", None),
                            ("TrainP99-Global", g_glob),
                            ("TrainP99-PerModel", g_pm),
                        ):
                            for cal_name in ("EWMA-PM", "SignRun-EWMA"):
                                for ctrl, eta in controllers:
                                    rows.append(
                                        _eval_single_config(
                                            "B5_Guard", st, X_ctx, target_b, c0, pc, lam0, meta_base,
                                            cal_name=cal_name, k_run=4, ctrl=ctrl, eta=eta,
                                            convex_beta=0.0, guard_name=guard_name, guard_mult=g_mult,
                                            pre_post=pre_post, rec_mode=rec_mode, rec_arms=rec_arms,
                                        )
                                    )

    print(f"  [DONE {ds_key}] rows={len(rows)} in {time.perf_counter() - t_start:.1f}s", flush=True)
    return rows, guard_info


# ---------------------------------------------------------------------------
# Analysis Helpers (Pareto, A3 Dollar Savings, Cluster Tests, B5 Tails)
# ---------------------------------------------------------------------------

def _pareto_and_a3_table(
    df: pd.DataFrame,
    refs: Sequence[str],
    group_cols: Sequence[str] = ("dataset", "regime", "backbone"),
) -> pd.DataFrame:
    curves = df.groupby(list(group_cols) + ["config_name", "budget_frac"], as_index=False)[["mean_cost", "mean_quality"]].mean()
    rows: List[Dict[str, object]] = []
    for gvals, sub in curves.groupby(list(group_cols), sort=False):
        gdict = dict(zip(group_cols, gvals if isinstance(gvals, tuple) else (gvals,)))
        ref_curves: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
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
                a3 = matched_quality_dollar_savings(sc, qc, sr, qr)
                rec[f"pp_vs_{r}"] = float(dp * 100.0) if np.isfinite(dp) else float("nan")
                rec[f"pct_saved_vs_{r}"] = float(a3["pct_cost_saved"])
                rec[f"usd1k_vs_{r}"] = float(a3["usd_saved_per_1k"])
            rows.append(rec)
    return pd.DataFrame(rows)


def _summarize_and_print(df: pd.DataFrame, guard_info_all: Dict[str, object]) -> None:
    std_regimes = {"ID", "LODO", "Price_5x", "Price_Cut025", "Combined_LODO+Price"}
    hist_regimes = {
        "SPROUT_Hist_Aug2024_GPT4o_Cut",
        "SPROUT_Hist_Jun2025_o3_Cut80",
        "Frontier_Hist_DeepSeek_Feb2025_Hike",
        "Frontier_Hist_DeepSeek_Diurnal_OffPeak",
        "Frontier_Hist_Gemini25Flash_Jun2025_GA",
        "Frontier_Hist_DeepSeek_Sep2025_UnifiedCut",
        "MultiProvider_Hist_Combined",
    }

    # ---- PART 1: B4 + A1 ----
    df_b4 = df[df["suite"] == "B4_A1"].copy()
    refs_b4 = ("PD-Base|pd_base(eta=0.02)", "EWMA-PM|pd_base(eta=0.02)", "EWMA-PM|pd_damped(eta=0.005)")
    p_all = _pareto_and_a3_table(df_b4, refs_b4)
    p_std = p_all[p_all["regime"].isin(std_regimes)]
    p_hist = p_all[p_all["regime"].isin(hist_regimes)]

    agg_b4 = df_b4.groupby(["config_name", "calibrator", "controller"], as_index=False).agg(
        mean_q=("mean_quality", "mean"),
        post_q=("post_quality", "mean"),
        mean_cost=("mean_cost", "mean"),
        mean_br=("budget_ratio", "mean"),
        p99_br=("budget_ratio", lambda s: float(np.percentile(s, 99))),
        max_br=("budget_ratio", "max"),
        pct_gt_105=("budget_ratio", lambda s: float(np.mean(s > 1.05) * 100.0)),
        std_lam=("std_lambda", "mean"),
        rec_steps=("recovery_or_delay_steps", "mean"),
        fb_rate=("hard_cap_fallback_rate", "mean"),
        log_mae=("log_cost_mae_cal", "mean"),
        n_resets=("n_resets", "mean"),
    )
    m_all = agg_b4.merge(p_all.groupby("config_name", as_index=False).mean(numeric_only=True), on="config_name", how="left")
    print("\n=== PART 1A: B4 + A1 MASTER SUMMARY (ALL 50 CURVES, n=488 streams/config) ===", flush=True)
    cols1 = [
        "config_name", "mean_q", "mean_br", "max_br", "pct_gt_105", "std_lam", "rec_steps",
        "pp_vs_PD-Base|pd_base(eta=0.02)", "pp_vs_EWMA-PM|pd_base(eta=0.02)",
        "pct_saved_vs_PD-Base|pd_base(eta=0.02)", "usd1k_vs_PD-Base|pd_base(eta=0.02)",
        "pct_saved_vs_EWMA-PM|pd_base(eta=0.02)", "usd1k_vs_EWMA-PM|pd_base(eta=0.02)",
    ]
    print(m_all[cols1].round(4).to_string(index=False), flush=True)

    print("\n=== PART 1B: A1 HISTORICAL TARIFF SUBSET (14 curves) ===", flush=True)
    agg_hist = df_b4[df_b4["regime"].isin(hist_regimes)].groupby("config_name", as_index=False).agg(
        mean_q=("mean_quality", "mean"),
        post_q=("post_quality", "mean"),
        mean_br=("budget_ratio", "mean"),
        max_br=("budget_ratio", "max"),
        pct_gt_105=("budget_ratio", lambda s: float(np.mean(s > 1.05) * 100.0)),
        std_lam=("std_lambda", "mean"),
        rec_steps=("recovery_or_delay_steps", "mean"),
        log_mae=("log_cost_mae_cal", "mean"),
        n_resets=("n_resets", "mean"),
    ).merge(p_hist.groupby("config_name", as_index=False).mean(numeric_only=True), on="config_name", how="left")
    print(agg_hist[[
        "config_name", "mean_q", "post_q", "mean_br", "max_br", "std_lam", "rec_steps", "log_mae", "n_resets",
        "pp_vs_PD-Base|pd_base(eta=0.02)", "pp_vs_EWMA-PM|pd_base(eta=0.02)",
        "pct_saved_vs_EWMA-PM|pd_base(eta=0.02)", "usd1k_vs_EWMA-PM|pd_base(eta=0.02)",
    ]].round(4).to_string(index=False), flush=True)

    print("\n=== PART 1C: PER-REGIME SUMMARY FOR TOP CANDIDATES vs LEGACY EWMA(0.02) ===", flush=True)
    focus_cfgs = [
        "PD-Base|pd_base(eta=0.02)",
        "EWMA-PM|pd_base(eta=0.02)",
        "EWMA-PM|pd_damped(eta=0.005)",
        "SignRun-EWMA(k=4)|pd_damped(eta=0.005)",
        "SignRun-EWMA(k=4)|mirror_exp(eta=0.05)",
        "BiCaR-Shared|pd_damped(eta=0.005)",
        "BiCaR-Shared|mirror_exp(eta=0.05)",
    ]
    sub_reg = p_all[p_all["config_name"].isin(focus_cfgs)].groupby(["regime", "config_name"], as_index=False).mean(numeric_only=True)
    print(sub_reg[[
        "regime", "config_name", "pp_vs_PD-Base|pd_base(eta=0.02)", "pp_vs_EWMA-PM|pd_base(eta=0.02)",
        "pct_saved_vs_EWMA-PM|pd_base(eta=0.02)", "usd1k_vs_EWMA-PM|pd_base(eta=0.02)",
    ]].round(4).to_string(index=False), flush=True)

    # Paired stats vs EWMA-PM|pd_base(eta=0.02) and EWMA-PM|pd_damped(eta=0.005)
    print("\n=== PART 1D: CLUSTER PAIRED STATS (50 curves / 14 A1 curves) ===", flush=True)
    for label, tab in [("ALL_50", p_all), ("STD_36", p_std), ("HIST_14", p_hist)]:
        for cand, ref in [
            ("EWMA-PM|pd_damped(eta=0.005)", "EWMA-PM|pd_base(eta=0.02)"),
            ("SignRun-EWMA(k=4)|pd_damped(eta=0.005)", "EWMA-PM|pd_base(eta=0.02)"),
            ("SignRun-EWMA(k=4)|mirror_exp(eta=0.05)", "EWMA-PM|pd_base(eta=0.02)"),
            ("SignRun-EWMA(k=4)|pd_damped(eta=0.005)", "EWMA-PM|pd_damped(eta=0.005)"),
            ("SignRun-EWMA(k=4)|mirror_exp(eta=0.05)", "EWMA-PM|pd_damped(eta=0.005)"),
            ("BiCaR-Shared|pd_damped(eta=0.005)", "EWMA-PM|pd_damped(eta=0.005)"),
        ]:
            vals = tab[tab["config_name"] == cand][f"pp_vs_{ref}"].dropna().to_numpy()
            st_p = cluster_paired_stats(vals, np.zeros_like(vals))
            print(f"  [{label}] {cand} vs {ref}: mean={st_p['mean_diff']:+.4f} pp, 95%CI=[{st_p['ci_lo']:+.4f}, {st_p['ci_hi']:+.4f}], wins={st_p['wins']}, W_p={st_p['wilcoxon_p']:.5g}, sign_p={st_p['sign_p']:.5g}", flush=True)

    # ---- PART 2: B2 ORTHOGONALITY ----
    print("\n=== PART 2: B2 ORTHOGONALITY CHECK (Convex(0.15) stacked onto tuned controllers) ===", flush=True)
    df_b2 = df[df["suite"].isin(["B4_A1", "B2_Ortho"])].copy()
    pairs_b2 = [
        ("EWMA-PM|pd_damped(eta=0.005)|Convex(0.15)", "EWMA-PM|pd_damped(eta=0.005)"),
        ("SignRun-EWMA(k=4)|mirror_exp(eta=0.05)|Convex(0.15)", "SignRun-EWMA(k=4)|mirror_exp(eta=0.05)"),
    ]
    p_b2 = _pareto_and_a3_table(df_b2, [r for _, r in pairs_b2])
    for scope_lbl, mask in [("STD_36", p_b2["regime"].isin(std_regimes)), ("ALL_50", np.ones(len(p_b2), dtype=bool))]:
        for cand, ref in pairs_b2:
            vals = p_b2[mask & (p_b2["config_name"] == cand)][f"pp_vs_{ref}"].dropna().to_numpy()
            st_p = cluster_paired_stats(vals, np.zeros_like(vals))
            rule_d = (st_p["mean_diff"] >= 0.05) and (st_p["wilcoxon_p"] < 0.05)
            print(f"  [{scope_lbl}] {cand} vs {ref}: mean={st_p['mean_diff']:+.4f} pp, CI=[{st_p['ci_lo']:+.4f}, {st_p['ci_hi']:+.4f}], wins={st_p['wins']}, W_p={st_p['wilcoxon_p']:.5g}, perm_p={st_p['perm_p']:.5g} -> RuleD={'PASS' if rule_d else 'FAIL'}", flush=True)

    # ---- PART 3: B5 TRAINP99 ----
    print("\n=== PART 3: B5 PER-MODEL vs GLOBAL TrainP99 vs NoGuard ===", flush=True)
    for k, v in sorted(guard_info_all.items()):
        print(f"  [Guard Fit id_train ONLY] {k}: global={v['global_mult']:.4f}, per_model=[{v['per_model_min']:.4f}, med={v['per_model_median']:.4f}, max={v['per_model_max']:.4f}]", flush=True)
        print(f"    per_model map: {v['per_model_dict']}", flush=True)

    df_b5 = df[df["suite"] == "B5_Guard"].copy()
    for ds_k in ("AutoBench_Dev25", "Frontier_Dev25"):
        sub = df_b5[df_b5["dataset"] == ds_k]
        agg = sub.groupby(["risk_guard", "controller"], as_index=False).agg(
            n=("budget_ratio", "count"),
            mean_q=("mean_quality", "mean"),
            mean_cost=("mean_cost", "mean"),
            mean_br=("budget_ratio", "mean"),
            p99_br=("budget_ratio", lambda s: float(np.percentile(s, 99))),
            max_br=("budget_ratio", "max"),
            pct_gt_105=("budget_ratio", lambda s: float(np.mean(s > 1.05) * 100.0)),
            pct_gt_110=("budget_ratio", lambda s: float(np.mean(s > 1.10) * 100.0)),
            fb_rate=("hard_cap_fallback_rate", "mean"),
        )
        print(f"\n  -- B5 {ds_k} by (risk_guard, controller) --", flush=True)
        print(agg.round(5).to_string(index=False), flush=True)

        # Pooled across calibrators & controllers by risk_guard
        agg_g = sub.groupby("risk_guard", as_index=False).agg(
            n=("budget_ratio", "count"),
            mean_q=("mean_quality", "mean"),
            mean_cost=("mean_cost", "mean"),
            mean_br=("budget_ratio", "mean"),
            p99_br=("budget_ratio", lambda s: float(np.percentile(s, 99))),
            max_br=("budget_ratio", "max"),
            pct_gt_105=("budget_ratio", lambda s: float(np.mean(s > 1.05) * 100.0)),
            pct_gt_110=("budget_ratio", lambda s: float(np.mean(s > 1.10) * 100.0)),
            fb_rate=("hard_cap_fallback_rate", "mean"),
        )
        print(f"  -- B5 {ds_k} POOLED by risk_guard --", flush=True)
        print(agg_g.round(5).to_string(index=False), flush=True)

        # Paired cluster stats on max_br (lower is better) and mean_q across (regime, backbone, budget_frac, calibrator, controller)
        cl = sub.groupby(["regime", "backbone", "budget_frac", "calibrator", "controller", "risk_guard"], as_index=False).agg(
            max_br=("budget_ratio", "max"),
            mean_q=("mean_quality", "mean"),
        )
        piv_br = cl.pivot(index=["regime", "backbone", "budget_frac", "calibrator", "controller"], columns="risk_guard", values="max_br").dropna()
        piv_q = cl.pivot(index=["regime", "backbone", "budget_frac", "calibrator", "controller"], columns="risk_guard", values="mean_q").dropna()
        for ga, gb in [("TrainP99-PerModel", "NoGuard"), ("TrainP99-Global", "NoGuard"), ("TrainP99-PerModel", "TrainP99-Global")]:
            s_br = cluster_paired_stats(piv_br[ga].to_numpy(), piv_br[gb].to_numpy(), lower_is_better=True)
            s_q = cluster_paired_stats(piv_q[ga].to_numpy(), piv_q[gb].to_numpy(), lower_is_better=False)
            print(f"  [{ds_k}] {ga} vs {gb}: d_max_br={s_br['mean_diff']:+.4f} (wins={s_br['wins']}, p={s_br['wilcoxon_p']:.4g}), d_q={s_q['mean_diff']*100:+.4f} pp (wins={s_q['wins']}, p={s_q['wilcoxon_p']:.4g})", flush=True)

    # ---- PART 4: A4 SIGNRUN SENSITIVITY ----
    print("\n=== PART 4: A4 SignRun-EWMA k_run SENSITIVITY (k in {2,3,4,5,6} vs EWMA-PM) ===", flush=True)
    df_a4 = df[df["suite"].isin(["B4_A1", "A4_SignRun"])].copy()
    df_a4 = df_a4[df_a4["calibrator"].str.startswith("SignRun-EWMA") | (df_a4["calibrator"] == "EWMA-PM")].copy()
    # Compare within each controller against EWMA-PM|ctrl
    for ctrl, eta in (("pd_base", 0.02), ("pd_damped", 0.005), ("mirror_exp", 0.05)):
        sub_c = df_a4[df_a4["controller"] == ctrl]
        ref_name = f"EWMA-PM|{ctrl}(eta={eta:g})"
        p_c = _pareto_and_a3_table(sub_c, [ref_name])
        agg_c = sub_c.groupby("config_name", as_index=False).agg(
            mean_q=("mean_quality", "mean"),
            mean_br=("budget_ratio", "mean"),
            max_br=("budget_ratio", "max"),
            rec_steps=("recovery_or_delay_steps", "mean"),
            log_mae=("log_cost_mae_cal", "mean"),
            resets_all=("n_resets", "mean"),
        )
        false_resets = sub_c[sub_c["regime"].isin(["ID", "LODO"])].groupby("config_name", as_index=False).agg(
            false_resets_id_lodo=("n_resets", "mean"),
        )
        shock_resets = sub_c[~sub_c["regime"].isin(["ID", "LODO"])].groupby("config_name", as_index=False).agg(
            shock_resets=("n_resets", "mean"),
            shock_rec=("recovery_or_delay_steps", "mean"),
        )
        m_c = agg_c.merge(false_resets, on="config_name").merge(shock_resets, on="config_name").merge(
            p_c.groupby("config_name", as_index=False).mean(numeric_only=True), on="config_name", how="left"
        )
        print(f"\n  -- A4 Controller={ctrl} (ref={ref_name}, 50 curves) --", flush=True)
        print(m_c[[
            "config_name", "mean_q", "mean_br", "max_br", "log_mae", "false_resets_id_lodo",
            "shock_resets", "shock_rec", f"pp_vs_{ref_name}", f"pct_saved_vs_{ref_name}",
        ]].round(4).to_string(index=False), flush=True)

        # Print Diurnal specific slice
        diu = sub_c[sub_c["regime"] == "Frontier_Hist_DeepSeek_Diurnal_OffPeak"].groupby("config_name", as_index=False).agg(
            mean_q=("mean_quality", "mean"), log_mae=("log_cost_mae_cal", "mean"), resets=("n_resets", "mean")
        )
        print(f"  -- A4 Diurnal slice ({ctrl}) --", flush=True)
        print(diu.round(4).to_string(index=False), flush=True)


def main() -> None:
    t0 = time.perf_counter()
    print("=== omega_inf_v3 Dev Evaluation: B4 Controllers, A1 Tariffs, B2 Ortho, B5 TrainP99, A4 SignRun ===", flush=True)

    datasets = ("SPROUT", "RouterBench", "Frontier_Dev25", "AutoBench_Dev25")
    all_rows: List[Dict[str, object]] = []
    guard_info_all: Dict[str, object] = {}

    with ProcessPoolExecutor(max_workers=4) as ex:
        for ds_rows, g_info in ex.map(_run_dataset_worker, datasets):
            all_rows.extend(ds_rows)
            guard_info_all.update(g_info)

    df = pd.DataFrame(all_rows)
    # Keep CSV compact (< 4 MB) using 6 significant digits for floats
    float_cols = df.select_dtypes(include=[np.floating]).columns
    for col in float_cols:
        df[col] = df[col].map(lambda x: float(f"{x:.6g}") if np.isfinite(x) else np.nan)
    df.to_csv(CSV_PATH, index=False)
    size_mb = CSV_PATH.stat().st_size / (1024.0 * 1024.0)
    print(f"[SAVED] {CSV_PATH} ({len(df)} rows, {size_mb:.2f} MB) in {time.perf_counter() - t0:.1f}s", flush=True)
    assert size_mb < 4.0, f"CSV exceeded 4 MB limit: {size_mb:.2f} MB"

    _summarize_and_print(df, guard_info_all)


if __name__ == "__main__":
    main()
