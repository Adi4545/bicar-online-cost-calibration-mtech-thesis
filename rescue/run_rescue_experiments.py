#!/usr/bin/env python3
"""BiCaR Scientific Rescue Experiment Runner (Suites 1-5).

Strictly implements `rescue/prospective_protocol.json`:
  - Suite 1: 3-split {101, 202, 303} x {Ridge, HistGBR} LODO on SPROUT & RouterBench
             including EWMA-PM, RunningAvg-PM, BiCaR-Shared, BiCaR-Hier, BiCaR-Hier-Clip.
  - Suite 2: Rich Price Drift + SPROUT real token-table counterfactual repricing
             (uniform hikes, 1x-in/5x-out asymmetric shocks, 0.3x cuts, gradual drift,
             multi-provider revision) including Receipt-Scalar & Receipt-IO baselines.
  - Suite 3: Strictly blind prospective external validation on FusionBench (20 LLMs, 8 LODO domains
             + 4-model prospective price shocks across uniform/asymmetric/cut shifts).
  - Suite 4: Contextual AutoBench-2026-10 (using questions.csv, 5 splits, Ridge & HistGBR)
             + strict zero-overlap internal holdouts (SPROUT test & RouterBench odd [1::2]).
  - Suite 5: Multi-budget realized-spend Pareto curves & measured single-thread CPU latency.

All outputs saved incrementally under `rescue/results/`.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.loaders import (
    RoutingDataset,
    load_autobench_contextual,
    load_fusionbench,
    load_routerbench,
    load_sprout_with_tokens,
    make_lodo_splits,
)
from src.features.featurizer import PromptFeaturizer
from src.models.predictors import ExAnteRoutingPredictors
from src.routing.baselines import run_calibration_baseline
from src.routing.bicar import run_bicar_policy
from src.routing.policies import StreamBatch, build_stream, calibrate_static_lambda, run_online_policy

import os
# Configurable so reruns do not overwrite committed results (RESCUE_OUT_DIR).
OUT_DIR = Path(os.environ["RESCUE_OUT_DIR"]) if os.environ.get("RESCUE_OUT_DIR") else ROOT / "rescue" / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def fit_token_predictor(
    f_tr: Dict[str, np.ndarray],
    tok_tr: np.ndarray,
    f_eval_list: List[Dict[str, np.ndarray]],
    seed: int,
) -> List[np.ndarray]:
    """Strictly ex-ante token-count predictor fit ONLY on id_train (Duan smearing on log1p tokens)."""
    X_tr = f_tr["dense"]
    Y_tr = np.log1p(np.maximum(tok_tr, 0.0))
    reg = Ridge(alpha=10.0, random_state=seed)
    reg.fit(X_tr, Y_tr)
    resid = Y_tr - reg.predict(X_tr)
    smear = np.clip(np.mean(np.exp(np.clip(resid, -2.5, 2.5)), axis=0), 0.5, 3.0)
    preds = []
    for f_ev in f_eval_list:
        yhat = np.clip(reg.predict(f_ev["dense"]), 0.0, 12.0)
        preds.append(np.maximum(np.expm1(yhat) * smear[None, :], 1.0))
    return preds


def prepare_fold_multi_backbone(
    ds: RoutingDataset,
    ood_domain: str,
    split_seed: int,
    backbones: Tuple[str, ...] = ("ridge_dense", "hgb"),
    train_mask: Optional[np.ndarray] = None,
    eval_mask: Optional[np.ndarray] = None,
    in_tok: Optional[np.ndarray] = None,
    out_tok: Optional[np.ndarray] = None,
) -> Dict[str, object]:
    """Prepare one (dataset, ood_domain, split_seed) fold cleanly, sharing featurizer across backbones."""
    if train_mask is None and eval_mask is None:
        splits = make_lodo_splits(ds, ood_domain=ood_domain, seed=split_seed, train_frac=0.60, val_frac=0.20)
        tr, va, te_id, te_oo = splits["id_train"], splits["id_val"], splits["id_test"], splits["ood_test"]
    else:
        assert train_mask is not None and eval_mask is not None
        rng = np.random.default_rng(split_seed)
        id_tr_pool = np.where((ds.domains != ood_domain) & train_mask)[0]
        hashes_tr = pd.Series(ds.prompt_hashes[id_tr_pool]).unique()
        rng.shuffle(hashes_tr)
        n_tr = int(round(0.75 * len(hashes_tr)))
        h_tr = set(hashes_tr[:n_tr])
        h_va = set(hashes_tr[n_tr:])
        tr = np.array([i for i in id_tr_pool if ds.prompt_hashes[i] in h_tr], dtype=np.int64)
        va = np.array([i for i in id_tr_pool if ds.prompt_hashes[i] in h_va], dtype=np.int64)
        used_h = set(ds.prompt_hashes[tr]) | set(ds.prompt_hashes[va])
        te_id = np.array(
            [i for i in np.where((ds.domains != ood_domain) & eval_mask)[0] if ds.prompt_hashes[i] not in used_h],
            dtype=np.int64,
        )
        all_id_h = used_h | set(ds.prompt_hashes[te_id])
        te_oo = np.array(
            [i for i in np.where((ds.domains == ood_domain) & eval_mask)[0] if ds.prompt_hashes[i] not in all_id_h],
            dtype=np.int64,
        )

    feat = PromptFeaturizer(max_features=10000, svd_dim=48, ctx_svd_dim=8, ngram_range=(1, 2), random_state=split_seed)
    f_tr = feat.fit_transform_all(ds.prompts[tr])
    f_va = feat.transform_all(ds.prompts[va])
    f_id = feat.transform_all(ds.prompts[te_id])
    f_oo = feat.transform_all(ds.prompts[te_oo]) if len(te_oo) > 0 else f_id

    prior_q = ds.Q[tr].mean(axis=0)
    prior_c = ds.C[tr].mean(axis=0)
    c0 = int(np.argmin(prior_c))
    s0 = int(np.argmax(prior_q))

    preds_by_bb: Dict[str, Dict[str, np.ndarray]] = {}
    for bb in backbones:
        pred = ExAnteRoutingPredictors(backbone=bb, alpha_q=10.0, alpha_c=10.0, n_ensemble=1, random_state=split_seed)
        pred.fit(f_tr, ds.Q[tr], ds.C[tr])
        preds_by_bb[bb] = {
            "Qh_va": pred.predict_quality(f_va),
            "Ch_va": pred.predict_cost(f_va),
            "Qh_id": pred.predict_quality(f_id),
            "Ch_id": pred.predict_cost(f_id),
            "Qh_oo": pred.predict_quality(f_oo),
            "Ch_oo": pred.predict_cost(f_oo),
        }

    out: Dict[str, object] = {
        "dataset": ds.name,
        "ood_domain": ood_domain,
        "split_seed": int(split_seed),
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
    if in_tok is not None and out_tok is not None:
        in_id, in_oo = fit_token_predictor(f_tr, in_tok[tr], [f_id, f_oo], split_seed + 1)
        out_id, out_oo = fit_token_predictor(f_tr, out_tok[tr], [f_id, f_oo], split_seed + 2)
        out["tr_idx"] = tr
        out["in_tok_id"] = in_tok[te_id]
        out["out_tok_id"] = out_tok[te_id]
        out["in_tok_hat_id"] = in_id
        out["out_tok_hat_id"] = out_id
    return out


def build_lodo_stream_for_bb(
    fold: Dict[str, object],
    backbone: str,
    T: int,
    pi_ood: float,
    schedule: str,
    seed: int,
) -> Tuple[StreamBatch, np.ndarray]:
    pr = fold["preds_by_bb"][backbone]
    z_id = np.zeros(len(fold["Q_id"]), dtype=np.float64)
    z_oo = np.zeros(len(fold["Q_oo"]), dtype=np.float64)
    st = build_stream(
        fold["Q_id"], fold["C_id"], pr["Qh_id"], pr["Ch_id"], z_id, np.zeros_like(fold["Q_id"]),
        fold["Q_oo"], fold["C_oo"], pr["Qh_oo"], pr["Ch_oo"], z_oo, np.zeros_like(fold["Q_oo"]),
        T=T, pi_ood=pi_ood, schedule=schedule, seed=seed,
    )
    X_ctx = np.empty((T, fold["Xctx_id"].shape[1]), dtype=np.float64)
    ip = np.where(~st.is_ood)[0]
    op = np.where(st.is_ood)[0]
    X_ctx[ip] = fold["Xctx_id"][st.indices[ip]]
    if len(op) > 0:
        X_ctx[op] = fold["Xctx_oo"][st.indices[op]]
    return st, X_ctx


def build_id_stream_for_bb(
    fold: Dict[str, object],
    backbone: str,
    T: int,
    seed: int,
) -> Tuple[StreamBatch, np.ndarray]:
    pr = fold["preds_by_bb"][backbone]
    z_id = np.zeros(len(fold["Q_id"]), dtype=np.float64)
    st = build_stream(
        fold["Q_id"], fold["C_id"], pr["Qh_id"], pr["Ch_id"], z_id, np.zeros_like(fold["Q_id"]),
        fold["Q_id"], fold["C_id"], pr["Qh_id"], pr["Ch_id"], z_id, np.zeros_like(fold["Q_id"]),
        T=T, pi_ood=0.0, schedule="id_only", seed=seed,
    )
    X_ctx = fold["Xctx_id"][st.indices]
    return st, X_ctx


def eval_rescue_methods(
    st: StreamBatch,
    X_ctx: np.ndarray,
    b: float,
    fold: Dict[str, object],
    meta: Dict[str, object],
    methods: Tuple[str, ...],
    pre_post_split: Optional[int] = None,
    in_tok_true: Optional[np.ndarray] = None,
    out_tok_true: Optional[np.ndarray] = None,
    p_in_0: Optional[np.ndarray] = None,
    p_out_0: Optional[np.ndarray] = None,
    in_tok_hat: Optional[np.ndarray] = None,
    out_tok_hat: Optional[np.ndarray] = None,
) -> List[Dict[str, object]]:
    c0 = fold["c0"]
    s0 = fold["s0"]
    prior_q = fold["prior_q"]
    prior_c = fold["prior_c"]
    lam0 = float(meta["lam0"])

    rows = []
    for meth in methods:
        if meth == "PD-Base":
            res = run_online_policy(st, b, c0, s0, prior_q, prior_c, lam0, policy_type="pd_base", eta=0.02)
        elif meth == "RunningAvg-PM":
            res = run_calibration_baseline(st, b, c0, prior_c, lam0, mode="running_avg_pm", pacer="pd_base", eta=0.02)
        elif meth == "EWMA-PM":
            res = run_calibration_baseline(st, b, c0, prior_c, lam0, mode="ewma_pm", pacer="pd_base", eta=0.02, gamma_pm=0.95, reg_pm=2.0)
        elif meth == "Receipt-Scalar":
            res = run_calibration_baseline(
                st, b, c0, prior_c, lam0, mode="receipt_scalar", pacer="pd_base", eta=0.02,
                in_tok_true=in_tok_true, out_tok_true=out_tok_true, p_in_0=p_in_0, p_out_0=p_out_0,
            )
        elif meth == "Receipt-IO":
            res = run_calibration_baseline(
                st, b, c0, prior_c, lam0, mode="receipt_io", pacer="pd_base", eta=0.02,
                in_tok_true=in_tok_true, out_tok_true=out_tok_true, p_in_0=p_in_0, p_out_0=p_out_0,
                in_tok_hat=in_tok_hat, out_tok_hat=out_tok_hat,
            )
        elif meth == "BiCaR-Shared":
            res = run_bicar_policy(st, X_ctx, b, c0, prior_c, lam0, pacer="pd_base", eta=0.02, mode="shared")
        elif meth == "BiCaR-Hier":
            res = run_bicar_policy(st, X_ctx, b, c0, prior_c, lam0, pacer="pd_base", eta=0.02, mode="hier")
        elif meth == "BiCaR-Hier-Clip":
            res = run_calibration_baseline(st, b, c0, prior_c, lam0, mode="bicar_hier_clipped", X_ctx=X_ctx, pacer="pd_base", eta=0.02)
        elif meth == "TrueC-PD":
            res = run_online_policy(st, b, c0, s0, prior_q, prior_c, lam0, policy_type="pd_base", eta=0.02, use_realized_cost_leakage=True)
        else:
            raise ValueError(f"Unknown method: {meth}")

        row = {k: v for k, v in meta.items() if k != "lam0"}
        row.update({
            "method": meth,
            "mean_quality": float(res["mean_quality"]),
            "id_quality": float(res["id_quality"]),
            "ood_quality": float(res["ood_quality"]),
            "mean_cost": float(res["mean_cost"]),
            "id_cost": float(res.get("id_cost", np.nan)),
            "ood_cost": float(res.get("ood_cost", np.nan)),
            "target_b": float(b),
            "budget_ratio": float(res["budget_ratio"]),
            "hard_cap_fallback_rate": float(res["hard_cap_fallback_rate"]),
            "log_cost_mae_raw": float(res.get("log_cost_mae_raw_post_warmup", np.nan)),
            "log_cost_mae_cal": float(res.get("log_cost_mae_cal_post_warmup", np.nan)),
            "max_w_sh_norm": float(res.get("max_w_sh_norm", np.nan)),
            "max_w_m_norm": float(res.get("max_w_m_norm", np.nan)),
        })
        if pre_post_split is not None and "q_realized" in res:
            qr = np.asarray(res["q_realized"], dtype=np.float64)
            row["pre_quality"] = float(qr[:pre_post_split].mean())
            row["post_quality"] = float(qr[pre_post_split:].mean())
        rows.append(row)
    return rows


def run_suite1_multisplit_lodo(ds_sp, ds_rb) -> pd.DataFrame:
    print("\n=== RESCUE SUITE 1: Multi-Split (101,202,303) x {Ridge, HistGBR} LODO ===", flush=True)
    t0 = time.perf_counter()
    domains_map = [
        (ds_sp, ["RAGBench", "MMLU-Pro", "GPQA", "MuSR", "MATH"]),
        (ds_rb, ["MBPP", "Chinese-Eval", "GSM8K", "Enterprise-NLP", "MMLU"]),
    ]
    split_seeds = [101, 202, 303]
    backbones = ("ridge_dense", "hgb")
    budgets_frac = [0.10, 0.20, 0.35]
    schedules = ["mixed_uniform", "ood_mid_burst"]
    n_seeds = 3
    T = 1200
    methods = ("PD-Base", "RunningAvg-PM", "EWMA-PM", "BiCaR-Shared", "BiCaR-Hier", "BiCaR-Hier-Clip", "TrueC-PD")

    all_rows = []
    for ds, domains in domains_map:
        for dom in domains:
            td = time.perf_counter()
            for sp_seed in split_seeds:
                fold = prepare_fold_multi_backbone(ds, dom, sp_seed, backbones=backbones)
                pc, c0, s0 = fold["prior_c"], fold["c0"], fold["s0"]
                for bb in backbones:
                    pr = fold["preds_by_bb"][bb]
                    for bf in budgets_frac:
                        b = float(pc[c0] + bf * (pc[s0] - pc[c0]))
                        lam0 = calibrate_static_lambda(pr["Qh_va"], pr["Ch_va"], fold["C_va"], b, c0)
                        for sched in schedules:
                            for seed in range(n_seeds):
                                st, X_ctx = build_lodo_stream_for_bb(fold, bb, T=T, pi_ood=0.40, schedule=sched, seed=seed + 10 * sp_seed)
                                meta = {
                                    "suite": "S1_MultiSplit_LODO",
                                    "dataset": ds.name,
                                    "ood_domain": dom,
                                    "split_seed": sp_seed,
                                    "backbone": bb,
                                    "budget_frac": bf,
                                    "schedule": sched,
                                    "seed": seed,
                                    "lam0": lam0,
                                }
                                all_rows.extend(eval_rescue_methods(st, X_ctx, b, fold, meta, methods))
            print(f"  [{ds.name}] {dom:14s} done ({time.perf_counter()-td:.1f}s)", flush=True)
    df = pd.DataFrame(all_rows)
    df.to_csv(OUT_DIR / "rescue_suite1_lodo_multisplit.csv", index=False)
    print(f"[Suite 1] Saved {len(df)} rows in {time.perf_counter()-t0:.1f}s", flush=True)
    return df


def run_suite2_price_drift(ds_sp, sp_in, sp_out, sp_pin, sp_pout, ds_rb) -> pd.DataFrame:
    print("\n=== RESCUE SUITE 2: Rich Price Drift & Real SPROUT Token-Table Counterfactuals ===", flush=True)
    t0 = time.perf_counter()
    split_seeds = [101, 202, 303]
    n_seeds = 5
    T = 1200
    t_shock = T // 3  # 400
    bf = 0.20
    all_rows = []

    # Part 2A: Real SPROUT token-table counterfactual pricing experiments (incl. Receipt-Scalar & Receipt-IO!)
    tok_methods = (
        "PD-Base", "RunningAvg-PM", "EWMA-PM", "Receipt-Scalar", "Receipt-IO",
        "BiCaR-Shared", "BiCaR-Hier", "BiCaR-Hier-Clip", "TrueC-PD",
    )
    m_4omini = ds_sp.model_names.index("openai-gpt-4o-mini")
    m_o3 = ds_sp.model_names.index("openai-o3-mini")
    m_4o = ds_sp.model_names.index("openai-gpt-4o")
    m_claude = ds_sp.model_names.index("aws-claude-3-5-sonnet-v1")

    for sp_seed in split_seeds:
        fold = prepare_fold_multi_backbone(
            ds_sp, "RAGBench", sp_seed, backbones=("ridge_dense",), in_tok=sp_in, out_tok=sp_out,
        )
        pc, c0, s0 = fold["prior_c"], fold["c0"], fold["s0"]
        pr = fold["preds_by_bb"]["ridge_dense"]
        b = float(pc[c0] + bf * (pc[s0] - pc[c0]))
        lam0 = calibrate_static_lambda(pr["Qh_va"], pr["Ch_va"], fold["C_va"], b, c0)

        regimes = [
            "token_5x_gpt4omini",
            "token_asym_in1_out5_gpt4omini",
            "token_asym_in1_out5_o3mini",
            "token_cut_03x_gpt4o",
            "token_gradual_1to5x_gpt4omini",
            "token_multi_provider_revision",
        ]
        for seed in range(n_seeds):
            st_base, X_ctx = build_id_stream_for_bb(fold, "ridge_dense", T=T, seed=seed + 100 * sp_seed)
            idx = st_base.indices
            in_t = fold["in_tok_id"][idx]
            out_t = fold["out_tok_id"][idx]
            in_h = fold["in_tok_hat_id"][idx]
            out_h = fold["out_tok_hat_id"][idx]

            for reg in regimes:
                p_in_t = np.tile(sp_pin, (T, 1))
                p_out_t = np.tile(sp_pout, (T, 1))
                if reg == "token_5x_gpt4omini":
                    p_in_t[t_shock:, m_4omini] *= 5.0
                    p_out_t[t_shock:, m_4omini] *= 5.0
                elif reg == "token_asym_in1_out5_gpt4omini":
                    p_out_t[t_shock:, m_4omini] *= 5.0
                elif reg == "token_asym_in1_out5_o3mini":
                    p_out_t[t_shock:, m_o3] *= 5.0
                elif reg == "token_cut_03x_gpt4o":
                    p_in_t[t_shock:, m_4o] *= 0.30
                    p_out_t[t_shock:, m_4o] *= 0.30
                elif reg == "token_gradual_1to5x_gpt4omini":
                    ramp = 1.0 + 4.0 * np.clip((np.arange(T) - 200) / 800.0, 0.0, 1.0)
                    p_in_t[:, m_4omini] *= ramp
                    p_out_t[:, m_4omini] *= ramp
                elif reg == "token_multi_provider_revision":
                    p_out_t[t_shock:, m_4omini] *= 3.0
                    p_out_t[t_shock:, m_o3] *= 2.0
                    p_in_t[t_shock:, m_claude] *= 0.40
                    p_out_t[t_shock:, m_claude] *= 0.40

                C_true_cf = (in_t * p_in_t + out_t * p_out_t) / 1_000_000.0
                st_cf = StreamBatch(
                    idx, np.arange(T) >= t_shock, st_base.Q_true, C_true_cf,
                    st_base.Q_hat, st_base.C_hat, st_base.z_ood, st_base.ens_std,
                    reg, float((np.arange(T) >= t_shock).mean()), st_base.seed,
                )
                meta = {
                    "suite": "S2A_SPROUT_TokenTable",
                    "dataset": "SPROUT-o3mini",
                    "regime": reg,
                    "split_seed": sp_seed,
                    "budget_frac": bf,
                    "seed": seed,
                    "lam0": lam0,
                }
                all_rows.extend(
                    eval_rescue_methods(
                        st_cf, X_ctx, b, fold, meta, tok_methods, pre_post_split=t_shock,
                        in_tok_true=in_t, out_tok_true=out_t, p_in_0=sp_pin, p_out_0=sp_pout,
                        in_tok_hat=in_h, out_tok_hat=out_h,
                    )
                )

    # Part 2B: Multi-split rich price drift across SPROUT & RouterBench (bill-only baselines + BiCaR)
    bill_methods = ("PD-Base", "RunningAvg-PM", "EWMA-PM", "BiCaR-Shared", "BiCaR-Hier", "BiCaR-Hier-Clip", "TrueC-PD")
    drift_specs = [
        (ds_sp, "RAGBench", ["openai-gpt-4o-mini", "wxai-llama-3-3-70b-instruct", "openai-o3-mini"]),
        (ds_rb, "MBPP", ["zero-one-ai/Yi-34B-Chat", "gpt-3.5-turbo-1106"]),
    ]
    for ds, hold_dom, targets in drift_specs:
        for sp_seed in split_seeds:
            fold = prepare_fold_multi_backbone(ds, hold_dom, sp_seed, backbones=("ridge_dense",))
            pc, c0, s0 = fold["prior_c"], fold["c0"], fold["s0"]
            pr = fold["preds_by_bb"]["ridge_dense"]
            b = float(pc[c0] + bf * (pc[s0] - pc[c0]))
            lam0 = calibrate_static_lambda(pr["Qh_va"], pr["Ch_va"], fold["C_va"], b, c0)
            for target_m in targets:
                m_idx = ds.model_names.index(target_m)
                for dtype in ("5x_hike_at_T3", "0.3x_cut_at_T3", "gradual_1to5x"):
                    for seed in range(n_seeds):
                        st_base, X_ctx = build_id_stream_for_bb(fold, "ridge_dense", T=T, seed=seed + 200 * sp_seed)
                        C_sh = st_base.C_true.copy()
                        if dtype == "5x_hike_at_T3":
                            C_sh[t_shock:, m_idx] *= 5.0
                        elif dtype == "0.3x_cut_at_T3":
                            C_sh[t_shock:, m_idx] *= 0.30
                        else:
                            ramp = 1.0 + 4.0 * np.clip((np.arange(T) - 200) / 800.0, 0.0, 1.0)
                            C_sh[:, m_idx] *= ramp
                        st_cf = StreamBatch(
                            st_base.indices, np.arange(T) >= t_shock, st_base.Q_true, C_sh,
                            st_base.Q_hat, st_base.C_hat, st_base.z_ood, st_base.ens_std,
                            f"{target_m}_{dtype}", float((np.arange(T) >= t_shock).mean()), st_base.seed,
                        )
                        meta = {
                            "suite": "S2B_BillDrift",
                            "dataset": ds.name,
                            "regime": f"{target_m}|{dtype}",
                            "split_seed": sp_seed,
                            "budget_frac": bf,
                            "seed": seed,
                            "lam0": lam0,
                        }
                        all_rows.extend(eval_rescue_methods(st_cf, X_ctx, b, fold, meta, bill_methods, pre_post_split=t_shock))

    df = pd.DataFrame(all_rows)
    df.to_csv(OUT_DIR / "rescue_suite2_price_drift.csv", index=False)
    print(f"[Suite 2] Saved {len(df)} rows in {time.perf_counter()-t0:.1f}s", flush=True)
    return df


def run_suite3_fusionbench_prospective() -> Tuple[pd.DataFrame, pd.DataFrame]:
    print("\n=== RESCUE SUITE 3: Blind Prospective External Validation on FusionBench (20 LLMs) ===", flush=True)
    t0 = time.perf_counter()
    proto = json.loads((ROOT / "rescue" / "prospective_protocol.json").read_text(encoding="utf-8"))["prospective_tier_c1_fusionbench"]
    ds_fb, fb_in, fb_out, fb_pin, fb_pout = load_fusionbench(return_tokens=True)

    # 3A: Prospective 8-domain LODO
    domains = proto["lodo_domains"]
    split_seeds = proto["outer_split_seeds"]
    backbones = tuple(proto["backbones"])
    budgets_frac = proto["budget_fracs"]
    schedules = proto["schedules"]
    n_seeds = int(proto["stream_seeds_per_split_cell"])
    T = int(proto["stream_length_T"])
    pi_ood = float(proto["pi_ood"])
    methods_lodo = tuple(proto["methods"])

    rows_lodo = []
    for dom in domains:
        td = time.perf_counter()
        for sp_seed in split_seeds:
            fold = prepare_fold_multi_backbone(ds_fb, dom, sp_seed, backbones=backbones)
            pc, c0, s0 = fold["prior_c"], fold["c0"], fold["s0"]
            for bb in backbones:
                pr = fold["preds_by_bb"][bb]
                for bf in budgets_frac:
                    b = float(pc[c0] + bf * (pc[s0] - pc[c0]))
                    lam0 = calibrate_static_lambda(pr["Qh_va"], pr["Ch_va"], fold["C_va"], b, c0)
                    for sched in schedules:
                        for seed in range(n_seeds):
                            st, X_ctx = build_lodo_stream_for_bb(fold, bb, T=T, pi_ood=pi_ood, schedule=sched, seed=seed + 30 * sp_seed)
                            meta = {
                                "suite": "S3A_FusionBench_LODO",
                                "dataset": "FusionBench",
                                "ood_domain": dom,
                                "split_seed": sp_seed,
                                "backbone": bb,
                                "budget_frac": bf,
                                "schedule": sched,
                                "seed": seed,
                                "lam0": lam0,
                            }
                            rows_lodo.extend(eval_rescue_methods(st, X_ctx, b, fold, meta, methods_lodo))
        print(f"  [FusionBench LODO] {dom:15s} done ({time.perf_counter()-td:.1f}s)", flush=True)

    df_lodo = pd.DataFrame(rows_lodo)
    df_lodo.to_csv(OUT_DIR / "rescue_suite3_fusionbench_lodo.csv", index=False)

    # 3B: Prospective API Price Shocks on FusionBench (uniform, asymmetric in/out, price cut)
    sh_cfg = proto["prospective_price_shocks"]
    t_shock = T // 3
    bf_sh = float(sh_cfg["budget_frac"])
    sh_methods = tuple(sh_cfg["methods"])
    rows_sh = []
    for sp_seed in sh_cfg["split_seeds"]:
        fold = prepare_fold_multi_backbone(
            ds_fb, sh_cfg["in_domain_fold_excluding"], sp_seed, backbones=("ridge_dense",), in_tok=fb_in, out_tok=fb_out,
        )
        # Strict train-only baseline effective tariff scaling (handles any fixed discount/provider multiplier e.g. deepseek-r1)
        tr_idx = fold["tr_idx"]
        tr_bill_nom = np.maximum((fb_in[tr_idx] * fb_pin[None, :] + fb_out[tr_idx] * fb_pout[None, :]) / 1_000_000.0, 1e-12)
        eff_scale = np.median(ds_fb.C[tr_idx] / tr_bill_nom, axis=0)
        p_in_eff = fb_pin * eff_scale
        p_out_eff = fb_pout * eff_scale

        pc, c0, s0 = fold["prior_c"], fold["c0"], fold["s0"]
        pr = fold["preds_by_bb"]["ridge_dense"]
        b = float(pc[c0] + bf_sh * (pc[s0] - pc[c0]))
        lam0 = calibrate_static_lambda(pr["Qh_va"], pr["Ch_va"], fold["C_va"], b, c0)

        for target_m in sh_cfg["target_models"]:
            m_idx = ds_fb.model_names.index(target_m)
            for stype in sh_cfg["shock_types"]:
                for seed in range(int(sh_cfg["stream_seeds"])):
                    st_base, X_ctx = build_id_stream_for_bb(fold, "ridge_dense", T=T, seed=seed + 50 * sp_seed)
                    idx = st_base.indices
                    in_t = fold["in_tok_id"][idx]
                    out_t = fold["out_tok_id"][idx]
                    in_h = fold["in_tok_hat_id"][idx]
                    out_h = fold["out_tok_hat_id"][idx]
                    C_cf = st_base.C_true.copy()
                    if stype == "5x_uniform_hike_at_T3":
                        C_cf[t_shock:, m_idx] *= 5.0
                    elif stype == "1x_in_5x_out_asymmetric_at_T3":
                        new_arm_cost = (in_t[t_shock:, m_idx] * p_in_eff[m_idx] + out_t[t_shock:, m_idx] * (5.0 * p_out_eff[m_idx])) / 1_000_000.0
                        base_arm = np.maximum((in_t[t_shock:, m_idx] * p_in_eff[m_idx] + out_t[t_shock:, m_idx] * p_out_eff[m_idx]) / 1_000_000.0, 1e-12)
                        C_cf[t_shock:, m_idx] *= (new_arm_cost / base_arm)
                    elif stype == "0.3x_price_cut_at_T3":
                        C_cf[t_shock:, m_idx] *= 0.30
                    st_cf = StreamBatch(
                        idx, np.arange(T) >= t_shock, st_base.Q_true, C_cf,
                        st_base.Q_hat, st_base.C_hat, st_base.z_ood, st_base.ens_std,
                        f"{target_m}_{stype}", float((np.arange(T) >= t_shock).mean()), st_base.seed,
                    )
                    meta = {
                        "suite": "S3B_FusionBench_Shocks",
                        "dataset": "FusionBench",
                        "target_model": target_m,
                        "shock_type": stype,
                        "split_seed": sp_seed,
                        "budget_frac": bf_sh,
                        "seed": seed,
                        "lam0": lam0,
                    }
                    rows_sh.extend(
                        eval_rescue_methods(
                            st_cf, X_ctx, b, fold, meta, sh_methods, pre_post_split=t_shock,
                            in_tok_true=in_t, out_tok_true=out_t, p_in_0=p_in_eff, p_out_0=p_out_eff,
                            in_tok_hat=in_h, out_tok_hat=out_h,
                        )
                    )
    df_sh = pd.DataFrame(rows_sh)
    df_sh.to_csv(OUT_DIR / "rescue_suite3_fusionbench_shocks.csv", index=False)
    print(f"[Suite 3] Saved LODO={len(df_lodo)} rows & Shocks={len(df_sh)} rows in {time.perf_counter()-t0:.1f}s", flush=True)
    return df_lodo, df_sh


def run_suite4_autobench_and_holdouts(ds_sp, ds_rb) -> Tuple[pd.DataFrame, pd.DataFrame]:
    print("\n=== RESCUE SUITE 4: Contextual AutoBench-2026-10 & Strictly Clean Holdouts ===", flush=True)
    t0 = time.perf_counter()

    # 4A: Contextual AutoBench-2026-10
    ds_ab = load_autobench_contextual()
    proto_ab = json.loads((ROOT / "rescue" / "prospective_protocol.json").read_text(encoding="utf-8"))["prospective_tier_c2_autobench_contextual"]
    ab_methods = ("PD-Base", "RunningAvg-PM", "EWMA-PM", "BiCaR-Shared", "BiCaR-Hier", "BiCaR-Hier-Clip", "TrueC-PD")
    rows_ab = []
    T_ab = int(proto_ab["stream_length_T"])
    t_sh_ab = T_ab // 3
    for sp_seed in proto_ab["cv_split_seeds"]:
        rng = np.random.default_rng(sp_seed)
        perm = rng.permutation(ds_ab.n_samples)
        n_tr = ds_ab.n_samples // 2
        tr, va_te = perm[:n_tr], perm[n_tr:]
        feat = PromptFeaturizer(max_features=5000, svd_dim=32, ctx_svd_dim=8, ngram_range=(1, 2), random_state=sp_seed)
        f_tr = feat.fit_transform_all(ds_ab.prompts[tr])
        f_te = feat.transform_all(ds_ab.prompts[va_te])
        pc, pq = ds_ab.C[tr].mean(axis=0), ds_ab.Q[tr].mean(axis=0)
        c0, s0 = int(np.argmin(pc)), int(np.argmax(pq))
        for bb in proto_ab["backbones"]:
            pred = ExAnteRoutingPredictors(backbone=bb, alpha_q=10.0, alpha_c=10.0, n_ensemble=1, random_state=sp_seed)
            pred.fit(f_tr, ds_ab.Q[tr], ds_ab.C[tr])
            Qh_tr, Ch_tr = pred.predict_quality(f_tr), pred.predict_cost(f_tr)
            Qh_te, Ch_te = pred.predict_quality(f_te), pred.predict_cost(f_te)
            fold_stub = {"c0": c0, "s0": s0, "prior_q": pq, "prior_c": pc}
            for bf in proto_ab["budget_fracs"]:
                b = float(pc[c0] + bf * (pc[s0] - pc[c0]))
                lam0 = calibrate_static_lambda(Qh_tr, Ch_tr, ds_ab.C[tr], b, c0)
                for target_m in ("Deepseek-v4-flash-0731", "Gpt-5.6-luna"):
                    m_idx = ds_ab.model_names.index(target_m)
                    for mult in proto_ab["shock_multipliers"]:
                        for seed in range(int(proto_ab["stream_seeds"])):
                            z = np.zeros(len(va_te), dtype=np.float64)
                            st0 = build_stream(
                                ds_ab.Q[va_te], ds_ab.C[va_te], Qh_te, Ch_te, z, np.zeros_like(ds_ab.Q[va_te]),
                                ds_ab.Q[va_te], ds_ab.C[va_te], Qh_te, Ch_te, z, np.zeros_like(ds_ab.Q[va_te]),
                                T=T_ab, pi_ood=0.0, schedule="id_only", seed=seed + 10 * sp_seed,
                            )
                            C_cf = st0.C_true.copy()
                            C_cf[t_sh_ab:, m_idx] *= float(mult)
                            st_cf = StreamBatch(
                                st0.indices, np.arange(T_ab) >= t_sh_ab, st0.Q_true, C_cf,
                                st0.Q_hat, st0.C_hat, st0.z_ood, st0.ens_std,
                                f"AB_{target_m}_{mult}x", float((np.arange(T_ab) >= t_sh_ab).mean()), st0.seed,
                            )
                            X_ctx = f_te["bicar_ctx"][st0.indices]
                            meta = {
                                "suite": "S4A_AutoBench_Contextual",
                                "dataset": "AutoBench-2026-10",
                                "split_seed": sp_seed,
                                "backbone": bb,
                                "budget_frac": bf,
                                "target_model": target_m,
                                "shock_mult": float(mult),
                                "seed": seed,
                                "lam0": lam0,
                            }
                            rows_ab.extend(eval_rescue_methods(st_cf, X_ctx, b, fold_stub, meta, ab_methods, pre_post_split=t_sh_ab))
    df_ab = pd.DataFrame(rows_ab)
    df_ab.to_csv(OUT_DIR / "rescue_suite4a_autobench_contextual.csv", index=False)

    # 4B: Strict zero-overlap internal holdouts (SPROUT official_split=='test' & RouterBench [1::2])
    sp_train_mask = np.asarray(ds_sp.official_splits) != "test"
    sp_eval_mask = np.asarray(ds_sp.official_splits) == "test"
    rb_idx = np.arange(ds_rb.n_samples)
    rb_train_mask = (rb_idx % 2) == 0
    rb_eval_mask = (rb_idx % 2) == 1
    sp_virgin = {"MMLU-Pro", "MATH", "RAGBench", "GPQA"}
    rb_virgin = {"MBPP", "GSM8K", "MMLU"}

    rows_ho = []
    ho_specs = [
        (ds_sp, sp_train_mask, sp_eval_mask, ["MMLU-Pro", "MATH", "RAGBench", "MuSR", "GPQA"], sp_virgin),
        (ds_rb, rb_train_mask, rb_eval_mask, ["MBPP", "Chinese-Eval", "GSM8K", "Enterprise-NLP", "MMLU"], rb_virgin),
    ]
    for ds, tr_m, ev_m, doms, vset in ho_specs:
        for dom in doms:
            fold = prepare_fold_multi_backbone(ds, dom, split_seed=101, backbones=("ridge_dense", "hgb"), train_mask=tr_m, eval_mask=ev_m)
            pc, c0, s0 = fold["prior_c"], fold["c0"], fold["s0"]
            for bb in ("ridge_dense", "hgb"):
                pr = fold["preds_by_bb"][bb]
                for bf in (0.15, 0.30):
                    b = float(pc[c0] + bf * (pc[s0] - pc[c0]))
                    lam0 = calibrate_static_lambda(pr["Qh_va"], pr["Ch_va"], fold["C_va"], b, c0)
                    for sched in ("mixed_uniform", "ood_mid_burst"):
                        for seed in range(5):
                            st, X_ctx = build_lodo_stream_for_bb(fold, bb, T=600, pi_ood=0.40, schedule=sched, seed=seed + 900)
                            meta = {
                                "suite": "S4B_VirginHoldout",
                                "dataset": ds.name,
                                "ood_domain": dom,
                                "virgin_both_pilots": bool(dom in vset),
                                "backbone": bb,
                                "budget_frac": bf,
                                "schedule": sched,
                                "seed": seed,
                                "lam0": lam0,
                            }
                            rows_ho.extend(eval_rescue_methods(st, X_ctx, b, fold, meta, ab_methods))
    df_ho = pd.DataFrame(rows_ho)
    df_ho.to_csv(OUT_DIR / "rescue_suite4b_virgin_holdouts.csv", index=False)
    print(f"[Suite 4] Saved AutoBench={len(df_ab)} rows & Holdouts={len(df_ho)} rows in {time.perf_counter()-t0:.1f}s", flush=True)
    return df_ab, df_ho


def run_suite5_pareto_and_latency(ds_sp, ds_rb) -> Tuple[pd.DataFrame, Dict[str, float]]:
    print("\n=== RESCUE SUITE 5: Realized-Spend Pareto Curves & CPU Latency Benchmark ===", flush=True)
    t0 = time.perf_counter()
    ds_fb = load_fusionbench(return_tokens=False)
    pareto_methods = ("PD-Base", "EWMA-PM", "BiCaR-Shared", "BiCaR-Hier-Clip", "TrueC-PD")
    budgets_grid = [0.06, 0.10, 0.15, 0.20, 0.28, 0.38, 0.50]

    sp_fold = prepare_fold_multi_backbone(ds_sp, "RAGBench", 101, backbones=("ridge_dense",))
    rb_fold = prepare_fold_multi_backbone(ds_rb, "MBPP", 101, backbones=("ridge_dense",))
    fb_sq = prepare_fold_multi_backbone(ds_fb, "squad", 101, backbones=("ridge_dense",))
    fb_mb = prepare_fold_multi_backbone(ds_fb, "mbpp", 101, backbones=("ridge_dense",))

    rows_p = []
    scenarios = [
        ("SP_5x_gpt4omini", sp_fold, "shock", ds_sp.model_names.index("openai-gpt-4o-mini"), 5.0),
        ("RB_MBPP_mixed", rb_fold, "lodo_mixed", None, 1.0),
        ("FB_5x_deepseekr1", fb_sq, "shock", ds_fb.model_names.index("deepseek-r1"), 5.0),
        ("FB_MBPP_mixed", fb_mb, "lodo_mixed", None, 1.0),
    ]
    for sname, fold, stype, m_idx, mult in scenarios:
        pc, c0, s0 = fold["prior_c"], fold["c0"], fold["s0"]
        pr = fold["preds_by_bb"]["ridge_dense"]
        T = 1000
        for bf in budgets_grid:
            b = float(pc[c0] + bf * (pc[s0] - pc[c0]))
            lam0 = calibrate_static_lambda(pr["Qh_va"], pr["Ch_va"], fold["C_va"], b, c0)
            for seed in range(5):
                if stype == "lodo_mixed":
                    st, X_ctx = build_lodo_stream_for_bb(fold, "ridge_dense", T=T, pi_ood=0.40, schedule="mixed_uniform", seed=seed)
                else:
                    st0, X_ctx = build_id_stream_for_bb(fold, "ridge_dense", T=T, seed=seed)
                    C_sh = st0.C_true.copy()
                    C_sh[T // 3 :, m_idx] *= mult
                    st = StreamBatch(st0.indices, np.arange(T) >= (T // 3), st0.Q_true, C_sh, st0.Q_hat, st0.C_hat, st0.z_ood, st0.ens_std, sname, 0.67, seed)
                meta = {"suite": "S5_Pareto", "scenario": sname, "budget_frac": bf, "seed": seed, "lam0": lam0}
                rows_p.extend(eval_rescue_methods(st, X_ctx, b, fold, meta, pareto_methods))

    df_p = pd.DataFrame(rows_p)
    df_p.to_csv(OUT_DIR / "rescue_suite5_pareto.csv", index=False)

    # Measured single-query CPU latency (ms/query, Apple M1 VECLIB_MAXIMUM_THREADS=1)
    tr_idx = np.arange(min(2000, ds_sp.n_samples))
    te_idx = np.arange(2000, min(3000, ds_sp.n_samples))
    feat = PromptFeaturizer(max_features=10000, svd_dim=48, ctx_svd_dim=8, random_state=101)
    f_tr = feat.fit_transform_all(ds_sp.prompts[tr_idx])
    pred_rd = ExAnteRoutingPredictors(backbone="ridge_dense", alpha_q=10.0, alpha_c=10.0, n_ensemble=1, random_state=101).fit(f_tr, ds_sp.Q[tr_idx], ds_sp.C[tr_idx])
    pred_hg = ExAnteRoutingPredictors(backbone="hgb", n_ensemble=1, random_state=101).fit(f_tr, ds_sp.Q[tr_idx], ds_sp.C[tr_idx])

    sample_prompts = ds_sp.prompts[te_idx[:200]]
    t_f = time.perf_counter()
    for p in sample_prompts:
        _ = feat.transform_all(np.array([p]))
    ms_feat_single = (time.perf_counter() - t_f) * 1000.0 / len(sample_prompts)

    f_te_single = feat.transform_all(ds_sp.prompts[te_idx[:1]])
    t_r = time.perf_counter()
    for _ in range(200):
        _ = pred_rd.predict_quality(f_te_single)
        _ = pred_rd.predict_cost(f_te_single)
    ms_pred_ridge_single = (time.perf_counter() - t_r) * 1000.0 / 200.0

    t_h = time.perf_counter()
    for _ in range(50):
        _ = pred_hg.predict_quality(f_te_single)
        _ = pred_hg.predict_cost(f_te_single)
    ms_pred_hgb_single = (time.perf_counter() - t_h) * 1000.0 / 50.0

    # Online step latency across 5 x T=1000 streams (5,000 calls)
    st_lat, X_lat = build_lodo_stream_for_bb(sp_fold, "ridge_dense", T=1000, pi_ood=0.40, schedule="mixed_uniform", seed=0)
    b_lat = float(sp_fold["prior_c"][sp_fold["c0"]] + 0.20 * (sp_fold["prior_c"][sp_fold["s0"]] - sp_fold["prior_c"][sp_fold["c0"]]))
    lam_lat = calibrate_static_lambda(sp_fold["preds_by_bb"]["ridge_dense"]["Qh_va"], sp_fold["preds_by_bb"]["ridge_dense"]["Ch_va"], sp_fold["C_va"], b_lat, sp_fold["c0"])
    lat_stats: Dict[str, float] = {
        "featurizer_single_query_ms": round(ms_feat_single, 4),
        "ridge_predictor_single_query_ms": round(ms_pred_ridge_single, 4),
        "hgb_predictor_single_query_ms": round(ms_pred_hgb_single, 4),
    }
    for lname, fn in [
        ("pd_base_step_ms", lambda: run_online_policy(st_lat, b_lat, sp_fold["c0"], sp_fold["s0"], sp_fold["prior_q"], sp_fold["prior_c"], lam_lat, policy_type="pd_base", eta=0.02)),
        ("ewma_pm_step_ms", lambda: run_calibration_baseline(st_lat, b_lat, sp_fold["c0"], sp_fold["prior_c"], lam_lat, mode="ewma_pm", pacer="pd_base", eta=0.02)),
        ("bicar_shared_step_ms", lambda: run_bicar_policy(st_lat, X_lat, b_lat, sp_fold["c0"], sp_fold["prior_c"], lam_lat, mode="shared", pacer="pd_base", eta=0.02)),
        ("bicar_hier_step_ms", lambda: run_bicar_policy(st_lat, X_lat, b_lat, sp_fold["c0"], sp_fold["prior_c"], lam_lat, mode="hier", pacer="pd_base", eta=0.02)),
        ("bicar_hier_clip_step_ms", lambda: run_calibration_baseline(st_lat, b_lat, sp_fold["c0"], sp_fold["prior_c"], lam_lat, mode="bicar_hier_clipped", X_ctx=X_lat, pacer="pd_base", eta=0.02)),
    ]:
        t_s = time.perf_counter()
        for _ in range(5):
            fn()
        lat_stats[lname] = round((time.perf_counter() - t_s) * 1000.0 / 5000.0, 5)

    (OUT_DIR / "rescue_suite5_latency.json").write_text(json.dumps(lat_stats, indent=2), encoding="utf-8")
    print(f"[Suite 5] Saved Pareto={len(df_p)} rows & Latency={lat_stats} in {time.perf_counter()-t0:.1f}s", flush=True)
    return df_p, lat_stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suites", type=str, default="1,2,3,4,5", help="Comma-separated suites to run (e.g. '1,2,3,4,5')")
    args = ap.parse_args()
    wanted = {s.strip() for s in args.suites.split(",") if s.strip()}

    t_all = time.perf_counter()
    ds_sp, sp_in, sp_out, sp_pin, sp_pout = load_sprout_with_tokens()
    ds_rb = load_routerbench(variant="0shot")

    if "1" in wanted:
        run_suite1_multisplit_lodo(ds_sp, ds_rb)
    if "2" in wanted:
        run_suite2_price_drift(ds_sp, sp_in, sp_out, sp_pin, sp_pout, ds_rb)
    if "3" in wanted:
        run_suite3_fusionbench_prospective()
    if "4" in wanted:
        run_suite4_autobench_and_holdouts(ds_sp, ds_rb)
    if "5" in wanted:
        run_suite5_pareto_and_latency(ds_sp, ds_rb)

    print(f"\nSELECTED RESCUE SUITES ({sorted(wanted)}) COMPLETED CLEANLY IN {time.perf_counter()-t_all:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
