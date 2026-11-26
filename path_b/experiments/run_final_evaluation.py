#!/usr/bin/env python3
"""Path B Frozen Final Evaluation Across Suites PB-1 through PB-5.

Reads strictly from `path_b/config/frozen_protocol.json`.
Saves incremental CSVs under `path_b/results/` with `max_workers=4` and single-thread BLAS.
"""
from __future__ import annotations

import os
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rescue.run_rescue_experiments import (
    build_id_stream_for_bb,
    build_lodo_stream_for_bb,
    fit_token_predictor,
    prepare_fold_multi_backbone,
)
from src.data.loaders import (
    RoutingDataset,
    load_autobench_contextual,
    load_fusionbench,
    load_routerbench,
    load_sprout_with_tokens,
)
from src.features.featurizer import PromptFeaturizer
from src.models.predictors import ExAnteRoutingPredictors
from src.routing.baselines import run_calibration_baseline
from src.routing.bicar import run_bicar_policy
from src.routing.policies import StreamBatch, build_stream, calibrate_static_lambda, run_online_policy

from path_b.src.fresh_loaders import load_fusionbench_partial_test, load_llmrouter_qa
from path_b.src.router import run_path_b_policy
from path_b.src.stats import price_cut_discovery_delay, shock_recovery_steps

OUT_DIR = ROOT / "path_b" / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)
PROTO = json.loads((ROOT / "path_b" / "config" / "frozen_protocol.json").read_text(encoding="utf-8"))
SHORTLIST = PROTO["shortlisted_path_b_candidates"]


def _run_one_method(
    meth: str,
    st: StreamBatch,
    X_ctx: np.ndarray,
    b: float,
    c0: int,
    s0: int,
    prior_q: np.ndarray,
    prior_c: np.ndarray,
    lam0: float,
    in_tok_true: Optional[np.ndarray] = None,
    out_tok_true: Optional[np.ndarray] = None,
    p_in_0: Optional[np.ndarray] = None,
    p_out_0: Optional[np.ndarray] = None,
    in_tok_hat: Optional[np.ndarray] = None,
    out_tok_hat: Optional[np.ndarray] = None,
    reserve_c_mult: float = 1.0,
) -> Dict[str, object]:
    if meth == "Static-Lambda":
        return run_online_policy(st, b, c0, s0, prior_q, prior_c, lam0, policy_type="static", eta=0.02)
    if meth == "PD-Base":
        return run_online_policy(st, b, c0, s0, prior_q, prior_c, lam0, policy_type="pd_base", eta=0.02)
    if meth == "RunningAvg-PM":
        return run_calibration_baseline(st, b, c0, prior_c, lam0, mode="running_avg_pm", pacer="pd_base", eta=0.02)
    if meth == "EWMA-PM":
        return run_calibration_baseline(st, b, c0, prior_c, lam0, mode="ewma_pm", pacer="pd_base", eta=0.02, gamma_pm=0.95, reg_pm=2.0)
    if meth == "Receipt-Scalar":
        return run_calibration_baseline(
            st, b, c0, prior_c, lam0, mode="receipt_scalar", pacer="pd_base", eta=0.02,
            in_tok_true=in_tok_true, out_tok_true=out_tok_true, p_in_0=p_in_0, p_out_0=p_out_0,
        )
    if meth == "Receipt-IO":
        return run_calibration_baseline(
            st, b, c0, prior_c, lam0, mode="receipt_io", pacer="pd_base", eta=0.02,
            in_tok_true=in_tok_true, out_tok_true=out_tok_true, p_in_0=p_in_0, p_out_0=p_out_0,
            in_tok_hat=in_tok_hat, out_tok_hat=out_tok_hat,
        )
    if meth == "BiCaR-Shared":
        return run_bicar_policy(st, X_ctx, b, c0, prior_c, lam0, pacer="pd_base", eta=0.02, mode="shared")
    if meth == "BiCaR-Hier-Clip":
        return run_calibration_baseline(st, b, c0, prior_c, lam0, mode="bicar_hier_clipped", X_ctx=X_ctx, pacer="pd_base", eta=0.02)
    if meth == "Unb-RLS":
        return run_bicar_policy(st, X_ctx, b, c0, prior_c, lam0, pacer="pd_base", eta=0.02, mode="unbounded_rls")
    if meth == "EFRA-Shared":
        return run_path_b_policy(
            st, X_ctx, b, c0, prior_c, lam0, pacer="pd_base", eta=0.02,
            expert_names=("efra_shared",), agg_rule="static_equal", explore_mode="none",
            reserve_c_mult=reserve_c_mult, seed=int(st.seed),
        )
    if meth == "TrueC-PD":
        return run_online_policy(st, b, c0, s0, prior_q, prior_c, lam0, policy_type="pd_base", eta=0.02, use_realized_cost_leakage=True)
    if meth in SHORTLIST:
        kw = dict(SHORTLIST[meth])
        return run_path_b_policy(
            st, X_ctx, b, c0, prior_c, lam0, pacer="pd_base", eta=0.02,
            reserve_c_mult=reserve_c_mult, seed=int(st.seed), **kw,
        )
    raise ValueError(f"Unknown method: {meth!r}")


def eval_methods(
    st: StreamBatch,
    X_ctx: np.ndarray,
    b: float,
    fold: Dict[str, object],
    meta: Dict[str, object],
    methods: Tuple[str, ...],
    pre_post_split: Optional[int] = None,
    cut_arm: Optional[int] = None,
    cut_t: Optional[int] = None,
    hike_arm: Optional[int] = None,
    hike_t: Optional[int] = None,
    in_tok_true: Optional[np.ndarray] = None,
    out_tok_true: Optional[np.ndarray] = None,
    p_in_0: Optional[np.ndarray] = None,
    p_out_0: Optional[np.ndarray] = None,
    in_tok_hat: Optional[np.ndarray] = None,
    out_tok_hat: Optional[np.ndarray] = None,
    reserve_c_mult: float = 1.0,
) -> List[Dict[str, object]]:
    c0, s0 = int(fold["c0"]), int(fold["s0"])
    pq, pc = fold["prior_q"], fold["prior_c"]
    lam0 = float(meta["lam0"])
    rows: List[Dict[str, object]] = []
    for meth in methods:
        res = _run_one_method(
            meth, st, X_ctx, b, c0, s0, pq, pc, lam0,
            in_tok_true=in_tok_true, out_tok_true=out_tok_true,
            p_in_0=p_in_0, p_out_0=p_out_0, in_tok_hat=in_tok_hat, out_tok_hat=out_tok_hat,
            reserve_c_mult=reserve_c_mult,
        )
        row = {k: v for k, v in meta.items() if k != "lam0"}
        row.update({
            "method": meth,
            "mean_quality": float(res["mean_quality"]),
            "id_quality": float(res["id_quality"]),
            "ood_quality": float(res["ood_quality"]),
            "mean_cost": float(res["mean_cost"]),
            "target_b": float(b),
            "budget_ratio": float(res["budget_ratio"]),
            "budget_violation_pct": float(res.get("budget_violation_pct", max(0.0, (res["budget_ratio"] - 1.0) * 100.0))),
            "hard_cap_fallback_rate": float(res["hard_cap_fallback_rate"]),
            "log_cost_mae_raw": float(res.get("log_cost_mae_raw_post_warmup", np.nan)),
            "log_cost_mae_cal": float(res.get("log_cost_mae_cal_post_warmup", np.nan)),
            "dollar_mae_cal": float(res.get("dollar_mae_cal_post_warmup", np.nan)),
            "n_probes": int(res.get("n_probes", 0)),
            "probe_cost_usd": float(res.get("probe_cost_usd", 0.0)),
            "probe_cost_frac_B": float(res.get("probe_cost_frac_B", 0.0)),
            "probe_q_loss_avg": float(res.get("probe_q_loss_avg", 0.0)),
        })
        if pre_post_split is not None and "q_realized" in res:
            qr = np.asarray(res["q_realized"], dtype=np.float64)
            row["pre_quality"] = float(qr[:pre_post_split].mean())
            row["post_quality"] = float(qr[pre_post_split:].mean())
        else:
            row["pre_quality"] = np.nan
            row["post_quality"] = float(res["mean_quality"])
        chosen = np.asarray(res["chosen"], dtype=np.int64)
        row["cut_discovery_delay"] = float(price_cut_discovery_delay(chosen, cut_arm, cut_t)) if (cut_arm is not None and cut_t is not None) else np.nan
        row["hike_recovery_steps"] = float(shock_recovery_steps(chosen, hike_arm, hike_t)) if (hike_arm is not None and hike_t is not None) else np.nan
        if "final_weights" in res:
            fw = np.asarray(res["final_weights"], dtype=np.float64)
            row["w_expert0_final"] = float(fw[0])
            row["w_expert1_final"] = float(fw[1]) if len(fw) > 1 else np.nan
        else:
            row["w_expert0_final"] = np.nan
            row["w_expert1_final"] = np.nan
        rows.append(row)
    return rows


def _pb1_worker(task: Tuple[str, str, int]) -> List[Dict[str, object]]:
    ds_key, dom, sp_seed = task
    ds = load_sprout_with_tokens()[0] if ds_key == "sprout" else load_routerbench("0shot")
    fold = prepare_fold_multi_backbone(ds, dom, sp_seed, backbones=("ridge_dense", "hgb"))
    pc, c0, s0 = fold["prior_c"], fold["c0"], fold["s0"]
    methods = (
        "Static-Lambda", "PD-Base", "RunningAvg-PM", "EWMA-PM", "BiCaR-Shared", "BiCaR-Hier-Clip", "EFRA-Shared",
        "Agg-Equal-Log", "Agg-FS-Global", "Agg-FS-PerModel", "EWMA-BA-Explore", "Agg-FS-PM+Explore", "TrueC-PD",
    )
    rows: List[Dict[str, object]] = []
    for bb in ("ridge_dense", "hgb"):
        pr = fold["preds_by_bb"][bb]
        for bf in (0.10, 0.35):
            b = float(pc[c0] + bf * (pc[s0] - pc[c0]))
            lam0 = calibrate_static_lambda(pr["Qh_va"], pr["Ch_va"], fold["C_va"], b, c0)
            for sched in ("mixed_uniform", "ood_mid_burst"):
                for seed in range(2):
                    st, X_ctx = build_lodo_stream_for_bb(fold, bb, T=1000, pi_ood=0.40, schedule=sched, seed=seed + 10 * sp_seed)
                    meta = {
                        "suite": "PB1_LODO", "dataset": ds.name, "ood_domain": dom,
                        "split_seed": sp_seed, "backbone": bb, "budget_frac": bf,
                        "schedule": sched, "seed": seed, "lam0": lam0,
                    }
                    rows.extend(eval_methods(st, X_ctx, b, fold, meta, methods))
    return rows


def run_pb1_lodo_controls_horizon() -> pd.DataFrame:
    print("\n=== SUITE PB-1: Multi-Split LODO, Controls & Long-Horizon Dormant RLS ===", flush=True)
    t0 = time.perf_counter()
    tasks = (
        [("sprout", d, s) for d in ("RAGBench", "MMLU-Pro", "GPQA", "MuSR", "MATH") for s in (101, 202, 303)]
        + [("routerbench", d, s) for d in ("MBPP", "Chinese-Eval", "GSM8K", "Enterprise-NLP", "MMLU") for s in (101, 202, 303)]
    )
    all_rows: List[Dict[str, object]] = []
    with ProcessPoolExecutor(max_workers=4) as ex:
        for res_rows in ex.map(_pb1_worker, tasks):
            all_rows.extend(res_rows)

    # Pure-ID stationary controls + Uniform 0->5-shot control + Long-horizon T=5000 dormant-feature stress
    ds_sp = load_sprout_with_tokens()[0]
    ds_rb0 = load_routerbench("0shot")
    ds_rb5 = load_routerbench("5shot")
    ctrl_methods = (
        "Static-Lambda", "PD-Base", "EWMA-PM", "BiCaR-Shared", "BiCaR-Hier-Clip", "EFRA-Shared",
        "Agg-Equal-Log", "Agg-FS-Global", "Agg-FS-PerModel", "EWMA-BA-Explore", "Agg-FS-PM+Explore", "TrueC-PD",
    )
    for ds_name, ds_obj, dom in [("SPROUT-o3mini", ds_sp, "RAGBench"), ("RouterBench-0shot", ds_rb0, "MBPP")]:
        fold = prepare_fold_multi_backbone(ds_obj, dom, 202, backbones=("ridge_dense",))
        pc, c0, s0 = fold["prior_c"], fold["c0"], fold["s0"]
        pr = fold["preds_by_bb"]["ridge_dense"]
        for bf in (0.15, 0.35):
            b = float(pc[c0] + bf * (pc[s0] - pc[c0]))
            lam0 = calibrate_static_lambda(pr["Qh_va"], pr["Ch_va"], fold["C_va"], b, c0)
            for seed in range(3):
                st, X_ctx = build_id_stream_for_bb(fold, "ridge_dense", T=1000, seed=seed + 500)
                meta = {"suite": "PB1_PureID", "dataset": ds_name, "ood_domain": "PureID", "split_seed": 202, "backbone": "ridge_dense", "budget_frac": bf, "schedule": "id_only", "seed": seed, "lam0": lam0}
                all_rows.extend(eval_methods(st, X_ctx, b, fold, meta, ctrl_methods))

    # Uniform 0->5-shot control
    shifted_doms = {"ARC-Challenge", "HellaSwag", "MMLU", "Winogrande"}
    id0_map = {sid: i for i, sid in enumerate(ds_rb0.sample_ids) if ds_rb0.domains[i] in shifted_doms}
    pairs = [(id0_map[sid], j) for j, sid in enumerate(ds_rb5.sample_ids) if sid in id0_map]
    idx0 = np.array([p[0] for p in pairs], dtype=np.int64)
    idx5 = np.array([p[1] for p in pairs], dtype=np.int64)
    rng = np.random.default_rng(202)
    perm = rng.permutation(len(pairs))
    n_tr, n_va = int(0.60 * len(pairs)), int(0.20 * len(pairs))
    tr_p, va_p, te_p = perm[:n_tr], perm[n_tr:n_tr + n_va], perm[n_tr + n_va:]
    feat = PromptFeaturizer(max_features=10000, svd_dim=48, ctx_svd_dim=8, random_state=202).fit(ds_rb0.prompts[idx0[tr_p]])
    f_tr, f_va, f_te0, f_te5 = (
        feat.transform_all(ds_rb0.prompts[idx0[tr_p]]),
        feat.transform_all(ds_rb0.prompts[idx0[va_p]]),
        feat.transform_all(ds_rb0.prompts[idx0[te_p]]),
        feat.transform_all(ds_rb5.prompts[idx5[te_p]]),
    )
    pred = ExAnteRoutingPredictors(backbone="ridge_dense", alpha_q=10.0, alpha_c=10.0, n_ensemble=1, random_state=202).fit(f_tr, ds_rb0.Q[idx0[tr_p]], ds_rb0.C[idx0[tr_p]])
    Qh_va, Ch_va = pred.predict_quality(f_va), pred.predict_cost(f_va)
    Qh_0, Ch_0 = pred.predict_quality(f_te0), pred.predict_cost(f_te0)
    Qh_5, Ch_5 = pred.predict_quality(f_te5), pred.predict_cost(f_te5)
    Q0_te, C0_te = ds_rb0.Q[idx0[te_p]], ds_rb0.C[idx0[te_p]]
    Q5_te, C5_te = ds_rb5.Q[idx5[te_p]], ds_rb5.C[idx5[te_p]]
    pq, pc = ds_rb0.Q[idx0[tr_p]].mean(axis=0), ds_rb0.C[idx0[tr_p]].mean(axis=0)
    c0, s0 = int(np.argmin(pc)), int(np.argmax(pq))
    pc5 = ds_rb5.C[idx5[va_p]].mean(axis=0)
    fold_u = {"c0": c0, "s0": s0, "prior_q": pq, "prior_c": pc5}
    for vname, Qhs, Chs, Xs in [("Uniform_WrapperHidden", Qh_0, Ch_0, f_te0["bicar_ctx"]), ("Uniform_PromptVisible", Qh_5, Ch_5, f_te5["bicar_ctx"])]:
        b = float(pc5[c0] + 0.25 * (pc5[s0] - pc5[c0]))
        lam0 = calibrate_static_lambda(Qh_va, Ch_va, ds_rb0.C[idx0[va_p]], b, c0)
        for seed in range(3):
            st = build_stream(Q0_te, C0_te, Qh_0, Ch_0, np.zeros(len(te_p)), np.zeros_like(Q0_te), Q5_te, C5_te, Qhs, Chs, np.zeros(len(te_p)), np.zeros_like(Q5_te), T=1200, pi_ood=0.50, schedule="mixed_uniform", seed=seed + 900)
            Xc = np.empty((1200, Xs.shape[1]), dtype=np.float64)
            Xc[~st.is_ood] = f_te0["bicar_ctx"][st.indices[~st.is_ood]]
            Xc[st.is_ood] = Xs[st.indices[st.is_ood]]
            meta = {"suite": "PB1_Uniform5shot", "dataset": "RouterBench-0to5", "ood_domain": vname, "split_seed": 202, "backbone": "ridge_dense", "budget_frac": 0.25, "schedule": "mixed_uniform", "seed": seed, "lam0": lam0}
            all_rows.extend(eval_methods(st, Xc, b, fold_u, meta, ctrl_methods))

    # Long-horizon T=5000 dormant-feature stress test (col 3 dormant on first 3500 steps)
    rb_fold_lh = prepare_fold_multi_backbone(ds_rb0, "Chinese-Eval", 202, backbones=("ridge_dense",))
    pc, c0, s0 = rb_fold_lh["prior_c"], rb_fold_lh["c0"], rb_fold_lh["s0"]
    pr = rb_fold_lh["preds_by_bb"]["ridge_dense"]
    b = float(pc[c0] + 0.20 * (pc[s0] - pc[c0]))
    lam0 = calibrate_static_lambda(pr["Qh_va"], pr["Ch_va"], rb_fold_lh["C_va"], b, c0)
    lh_methods = ("PD-Base", "BiCaR-Shared", "EFRA-Shared", "Unb-RLS", "Agg-FS-PerModel", "Agg-FS-PM+Explore", "TrueC-PD")
    for seed in range(3):
        st_lh, X_lh = build_lodo_stream_for_bb(rb_fold_lh, "ridge_dense", T=5000, pi_ood=0.30, schedule="ood_mid_burst", seed=seed + 300)
        # First 3500 steps strictly ID (pure English); last 1500 steps mixed OOD CJK
        X_lh[:3500, 3] = 0.0
        meta = {"suite": "PB1_LongHorizon5000", "dataset": "RouterBench-0shot", "ood_domain": "Chinese-Eval_T5000", "split_seed": 202, "backbone": "ridge_dense", "budget_frac": 0.20, "schedule": "dormant_3500", "seed": seed, "lam0": lam0}
        all_rows.extend(eval_methods(st_lh, X_lh, b, rb_fold_lh, meta, lh_methods))

    df = pd.DataFrame(all_rows)
    df.to_csv(OUT_DIR / "pb1_lodo_controls_horizon.csv", index=False)
    print(f"[PB-1] Saved {len(df)} rows in {time.perf_counter()-t0:.1f}s", flush=True)
    return df


def _pb2_split_worker(sp_seed: int) -> List[Dict[str, object]]:
    ds_sp, sp_in, sp_out, sp_pin, sp_pout = load_sprout_with_tokens()
    ds_rb = load_routerbench("0shot")
    sp_fold = prepare_fold_multi_backbone(ds_sp, "RAGBench", sp_seed, backbones=("ridge_dense",), in_tok=sp_in, out_tok=sp_out)
    rb_fold = prepare_fold_multi_backbone(ds_rb, "MBPP", sp_seed, backbones=("ridge_dense",))

    T, t_shock = 1200, 400
    m_4omini = ds_sp.model_names.index("openai-gpt-4o-mini")
    m_o3 = ds_sp.model_names.index("openai-o3-mini")
    m_4o = ds_sp.model_names.index("openai-gpt-4o")
    m_claude = ds_sp.model_names.index("aws-claude-3-5-sonnet-v1")
    m_llama = ds_sp.model_names.index("wxai-llama-3-3-70b-instruct")
    m_yi = ds_rb.model_names.index("zero-one-ai/Yi-34B-Chat")

    tok_methods = (
        "Static-Lambda", "PD-Base", "RunningAvg-PM", "EWMA-PM", "Receipt-Scalar", "Receipt-IO",
        "BiCaR-Shared", "BiCaR-Hier-Clip", "EFRA-Shared",
        "Agg-Equal-Log", "Agg-FS-Global", "Agg-FS-PerModel", "EWMA-BA-Explore", "Agg-FS-PM+Explore", "EWMA-Periodic40", "TrueC-PD",
    )
    regimes = [
        ("token_5x_gpt4omini", "Single_Hike", m_4omini, t_shock, None, None),
        ("token_multi_hike", "Multi_Hike", m_4omini, t_shock, None, None),
        ("token_asym_in1_out5_o3mini", "Asym_Hike", m_o3, t_shock, None, None),
        ("token_cut_03x_gpt4o", "Single_Cut", None, None, m_4o, t_shock),
        ("token_cut_02x_rare_claude35", "Rare_Arm_Cut", None, None, m_claude, t_shock),
        ("token_multi_provider_revision", "Multi_Revision", m_4omini, t_shock, m_claude, t_shock),
        ("token_gradual_1to5x_gpt4omini", "Gradual_Drift", m_4omini, 200, None, None),
        ("token_alternating_shocks", "Alternating_Shock", m_llama, 900, m_4omini, 600),
    ]

    pc, c0, s0 = sp_fold["prior_c"], sp_fold["c0"], sp_fold["s0"]
    pr = sp_fold["preds_by_bb"]["ridge_dense"]
    b = float(pc[c0] + 0.20 * (pc[s0] - pc[c0]))
    lam0 = calibrate_static_lambda(pr["Qh_va"], pr["Ch_va"], sp_fold["C_va"], b, c0)

    rows: List[Dict[str, object]] = []
    for seed in range(3):
        st_base, X_ctx = build_id_stream_for_bb(sp_fold, "ridge_dense", T=T, seed=seed + 100 * sp_seed)
        idx = st_base.indices
        in_t, out_t = sp_fold["in_tok_id"][idx], sp_fold["out_tok_id"][idx]
        in_h, out_h = sp_fold["in_tok_hat_id"][idx], sp_fold["out_tok_hat_id"][idx]
        for rname, rtype, h_arm, h_t, c_arm, c_t in regimes:
            p_in_t = np.tile(sp_pin, (T, 1))
            p_out_t = np.tile(sp_pout, (T, 1))
            if rname == "token_5x_gpt4omini":
                p_in_t[t_shock:, m_4omini] *= 5.0; p_out_t[t_shock:, m_4omini] *= 5.0
            elif rname == "token_multi_hike":
                p_in_t[t_shock:, m_4omini] *= 4.0; p_out_t[t_shock:, m_4omini] *= 4.0
                p_in_t[t_shock:, m_llama] *= 4.0; p_out_t[t_shock:, m_llama] *= 4.0
            elif rname == "token_asym_in1_out5_o3mini":
                p_out_t[t_shock:, m_o3] *= 5.0
            elif rname == "token_cut_03x_gpt4o":
                p_in_t[t_shock:, m_4o] *= 0.30; p_out_t[t_shock:, m_4o] *= 0.30
            elif rname == "token_cut_02x_rare_claude35":
                p_in_t[t_shock:, m_claude] *= 0.20; p_out_t[t_shock:, m_claude] *= 0.20
            elif rname == "token_multi_provider_revision":
                p_out_t[t_shock:, m_4omini] *= 3.0; p_out_t[t_shock:, m_o3] *= 2.0
                p_in_t[t_shock:, m_claude] *= 0.40; p_out_t[t_shock:, m_claude] *= 0.40
            elif rname == "token_gradual_1to5x_gpt4omini":
                ramp = 1.0 + 4.0 * np.clip((np.arange(T) - 200) / 800.0, 0.0, 1.0)
                p_in_t[:, m_4omini] *= ramp; p_out_t[:, m_4omini] *= ramp
            elif rname == "token_alternating_shocks":
                p_in_t[300:600, m_4omini] *= 5.0; p_out_t[300:600, m_4omini] *= 5.0
                p_in_t[600:, m_4omini] *= 0.30; p_out_t[600:, m_4omini] *= 0.30
                p_in_t[900:, m_llama] *= 5.0; p_out_t[900:, m_llama] *= 5.0

            C_cf = (in_t * p_in_t + out_t * p_out_t) / 1_000_000.0
            split_t = 300 if rname == "token_alternating_shocks" else t_shock
            st_cf = StreamBatch(idx, np.arange(T) >= split_t, st_base.Q_true, C_cf, st_base.Q_hat, st_base.C_hat, st_base.z_ood, st_base.ens_std, rname, float((np.arange(T) >= split_t).mean()), st_base.seed)
            meta = {"suite": "PB2_TokenPriceDrift", "dataset": "SPROUT-o3mini", "regime": rname, "regime_type": rtype, "split_seed": sp_seed, "backbone": "ridge_dense", "budget_frac": 0.20, "seed": seed, "lam0": lam0}
            rows.extend(eval_methods(st_cf, X_ctx, b, sp_fold, meta, tok_methods, pre_post_split=split_t, cut_arm=c_arm, cut_t=c_t, hike_arm=h_arm, hike_t=h_t, in_tok_true=in_t, out_tok_true=out_t, p_in_0=sp_pin, p_out_0=sp_pout, in_tok_hat=in_h, out_tok_hat=out_h))

    # Combined LODO + Price Shock / Cut
    comb_methods = tuple(m for m in tok_methods if m not in ("Receipt-Scalar", "Receipt-IO"))
    pcr, c0r, s0r = rb_fold["prior_c"], rb_fold["c0"], rb_fold["s0"]
    prr = rb_fold["preds_by_bb"]["ridge_dense"]
    br = float(pcr[c0r] + 0.20 * (pcr[s0r] - pcr[c0r]))
    lam0r = calibrate_static_lambda(prr["Qh_va"], prr["Ch_va"], rb_fold["C_va"], br, c0r)
    for seed in range(3):
        st_l, X_l = build_lodo_stream_for_bb(rb_fold, "ridge_dense", T=T, pi_ood=0.40, schedule="mixed_uniform", seed=seed + 200 * sp_seed)
        C_l = st_l.C_true.copy()
        C_l[t_shock:, m_yi] *= 5.0
        st_comb = StreamBatch(st_l.indices, st_l.is_ood, st_l.Q_true, C_l, st_l.Q_hat, st_l.C_hat, st_l.z_ood, st_l.ens_std, "combined", 0.40, st_l.seed)
        meta = {"suite": "PB2_CombinedShift", "dataset": "RouterBench-0shot", "regime": "RB_MBPP_mixed+5x_Yi34B", "regime_type": "Combined_Domain_Hike", "split_seed": sp_seed, "backbone": "ridge_dense", "budget_frac": 0.20, "seed": seed, "lam0": lam0r}
        rows.extend(eval_methods(st_comb, X_l, br, rb_fold, meta, comb_methods, pre_post_split=t_shock, hike_arm=m_yi, hike_t=t_shock))

        # SPROUT RAGBench mixed + rare-arm cut on claude-3-5-sonnet
        st_s, X_s = build_lodo_stream_for_bb(sp_fold, "ridge_dense", T=T, pi_ood=0.40, schedule="mixed_uniform", seed=seed + 300 * sp_seed)
        C_s = st_s.C_true.copy()
        C_s[t_shock:, m_claude] *= 0.20
        st_comb2 = StreamBatch(st_s.indices, st_s.is_ood, st_s.Q_true, C_s, st_s.Q_hat, st_s.C_hat, st_s.z_ood, st_s.ens_std, "combined_cut", 0.40, st_s.seed)
        meta2 = {"suite": "PB2_CombinedShift", "dataset": "SPROUT-o3mini", "regime": "SP_RAGBench_mixed+02x_claude35", "regime_type": "Combined_Domain_Cut", "split_seed": sp_seed, "backbone": "ridge_dense", "budget_frac": 0.20, "seed": seed, "lam0": lam0}
        rows.extend(eval_methods(st_comb2, X_s, b, sp_fold, meta2, comb_methods, pre_post_split=t_shock, cut_arm=m_claude, cut_t=t_shock))
    return rows


def run_pb2_price_and_combined() -> pd.DataFrame:
    print("\n=== SUITE PB-2: Rich Price Drift, Cuts, Alternating & Combined Shifts ===", flush=True)
    t0 = time.perf_counter()
    all_rows: List[Dict[str, object]] = []
    with ProcessPoolExecutor(max_workers=3) as ex:
        for res_rows in ex.map(_pb2_split_worker, [101, 202, 303]):
            all_rows.extend(res_rows)
    df = pd.DataFrame(all_rows)
    df.to_csv(OUT_DIR / "pb2_price_and_combined.csv", index=False)
    print(f"[PB-2] Saved {len(df)} rows in {time.perf_counter()-t0:.1f}s", flush=True)
    return df


def _pb3_fb_worker(task: Tuple[str, int]) -> List[Dict[str, object]]:
    dom, sp_seed = task
    ds_fb = load_fusionbench(return_tokens=False)
    fold = prepare_fold_multi_backbone(ds_fb, dom, sp_seed, backbones=("ridge_dense", "hgb"))
    pc, c0, s0 = fold["prior_c"], fold["c0"], fold["s0"]
    methods = ("PD-Base", "EWMA-PM", "BiCaR-Shared", "BiCaR-Hier-Clip", "Agg-Equal-Log", "Agg-FS-Global", "Agg-FS-PerModel", "EWMA-BA-Explore", "Agg-FS-PM+Explore", "TrueC-PD")
    rows: List[Dict[str, object]] = []
    for bb in ("ridge_dense", "hgb"):
        pr = fold["preds_by_bb"][bb]
        for bf in (0.15, 0.30):
            b = float(pc[c0] + bf * (pc[s0] - pc[c0]))
            lam0 = calibrate_static_lambda(pr["Qh_va"], pr["Ch_va"], fold["C_va"], b, c0)
            for seed in range(2):
                st, X_ctx = build_lodo_stream_for_bb(fold, bb, T=1000, pi_ood=0.40, schedule="mixed_uniform", seed=seed + 30 * sp_seed)
                meta = {"suite": "PB3_FusionBenchTrain_LODO", "dataset": "FusionBench-Train", "ood_domain": dom, "split_seed": sp_seed, "backbone": bb, "budget_frac": bf, "seed": seed, "lam0": lam0}
                rows.extend(eval_methods(st, X_ctx, b, fold, meta, methods))
    return rows


def run_pb3_retrospective_fb_autobench() -> pd.DataFrame:
    print("\n=== SUITE PB-3: Second-Stage Retrospective (FusionBench-Train & Leak-Free AutoBench) ===", flush=True)
    t0 = time.perf_counter()
    fb_doms = ["trivia_qa", "squad", "openbook_qa", "commonsense_qa", "boolq", "math", "gpqa", "mbpp"]
    tasks = [(d, s) for d in fb_doms for s in (101, 202)]
    all_rows: List[Dict[str, object]] = []
    with ProcessPoolExecutor(max_workers=4) as ex:
        for r in ex.map(_pb3_fb_worker, tasks):
            all_rows.extend(r)

    # Leak-free 50/15/35 AutoBench-2026-10 + train_p99 tail guard check
    ds_ab = load_autobench_contextual()
    ab_methods = ("PD-Base", "EWMA-PM", "BiCaR-Shared", "BiCaR-Hier-Clip", "Agg-FS-PerModel", "Agg-FS-PM+Explore", "TrueC-PD")
    for sp_seed in (101, 202, 303):
        rng = np.random.default_rng(sp_seed)
        perm = rng.permutation(ds_ab.n_samples)
        n_tr = int(round(0.50 * ds_ab.n_samples))
        n_va = int(round(0.15 * ds_ab.n_samples))
        tr, va, te = perm[:n_tr], perm[n_tr:n_tr + n_va], perm[n_tr + n_va:]
        feat = PromptFeaturizer(max_features=5000, svd_dim=32, ctx_svd_dim=8, random_state=sp_seed)
        f_tr, f_va, f_te = feat.fit_transform_all(ds_ab.prompts[tr]), feat.transform_all(ds_ab.prompts[va]), feat.transform_all(ds_ab.prompts[te])
        pc, pq = ds_ab.C[tr].mean(axis=0), ds_ab.Q[tr].mean(axis=0)
        c0, s0 = int(np.argmin(pc)), int(np.argmax(pq))
        fold_stub = {"c0": c0, "s0": s0, "prior_q": pq, "prior_c": pc}
        for bb in ("ridge_dense", "hgb"):
            pred = ExAnteRoutingPredictors(backbone=bb, alpha_q=10.0, alpha_c=10.0, n_ensemble=1, random_state=sp_seed).fit(f_tr, ds_ab.Q[tr], ds_ab.C[tr])
            Qh_va, Ch_va = pred.predict_quality(f_va), pred.predict_cost(f_va)
            Qh_te, Ch_te = pred.predict_quality(f_te), pred.predict_cost(f_te)
            # Train-only p99 multiplicative overrun guard factor (strictly zero test leakage)
            Ch_tr = pred.predict_cost(f_tr)
            p99_guard = float(np.clip(np.quantile(ds_ab.C[tr] / np.maximum(Ch_tr, 1e-8), 0.99), 1.0, 10.0))
            for bf in (0.15, 0.30):
                b = float(pc[c0] + bf * (pc[s0] - pc[c0]))
                lam0 = calibrate_static_lambda(Qh_va, Ch_va, ds_ab.C[va], b, c0)
                for target_m in ("Deepseek-v4-flash-0731", "Gpt-5.6-luna"):
                    m_idx = ds_ab.model_names.index(target_m)
                    for seed in range(3):
                        z = np.zeros(len(te))
                        st0 = build_stream(ds_ab.Q[te], ds_ab.C[te], Qh_te, Ch_te, z, np.zeros_like(ds_ab.Q[te]), ds_ab.Q[te], ds_ab.C[te], Qh_te, Ch_te, z, np.zeros_like(ds_ab.Q[te]), T=400, pi_ood=0.0, schedule="id_only", seed=seed + 10 * sp_seed)
                        C_cf = st0.C_true.copy()
                        C_cf[133:, m_idx] *= 5.0
                        st_cf = StreamBatch(st0.indices, np.arange(400) >= 133, st0.Q_true, C_cf, st0.Q_hat, st0.C_hat, st0.z_ood, st0.ens_std, "ab_5x", 0.67, st0.seed)
                        meta = {"suite": "PB3_AutoBench501535", "dataset": "AutoBench-2026-10", "ood_domain": target_m, "split_seed": sp_seed, "backbone": bb, "budget_frac": bf, "seed": seed, "lam0": lam0}
                        all_rows.extend(eval_methods(st_cf, f_te["bicar_ctx"][st0.indices], b, fold_stub, meta, ab_methods, pre_post_split=133, hike_arm=m_idx, hike_t=133))
                        # Also record Agg-FS-PerModel with train_p99 guard for tail-risk comparison
                        r_g = eval_methods(st_cf, f_te["bicar_ctx"][st0.indices], b, fold_stub, {**meta, "suite": "PB3_AutoBench_p99Guard"}, ("Agg-FS-PerModel", "Agg-FS-PM+Explore"), pre_post_split=133, reserve_c_mult=p99_guard)
                        all_rows.extend(r_g)

    df = pd.DataFrame(all_rows)
    df.to_csv(OUT_DIR / "pb3_retrospective_fb_autobench.csv", index=False)
    print(f"[PB-3] Saved {len(df)} rows in {time.perf_counter()-t0:.1f}s", flush=True)
    return df


def run_pb4_fresh_external() -> pd.DataFrame:
    print("\n=== SUITE PB-4: Fresh Untouched External Benchmarks (LLMRouter-QA-Bench & FusionBench partial_test) ===", flush=True)
    t0 = time.perf_counter()
    all_rows: List[Dict[str, object]] = []
    fresh_methods = (
        "Static-Lambda", "PD-Base", "RunningAvg-PM", "EWMA-PM", "BiCaR-Shared", "BiCaR-Hier-Clip", "EFRA-Shared",
        "Agg-Equal-Log", "Agg-FS-Global", "Agg-FS-PerModel", "EWMA-BA-Explore", "Agg-FS-PM+Explore", "EWMA-Periodic40", "TrueC-PD",
    )
    tok_fresh_methods = (
        "Static-Lambda", "PD-Base", "RunningAvg-PM", "EWMA-PM", "Receipt-Scalar", "Receipt-IO",
        "BiCaR-Shared", "BiCaR-Hier-Clip", "EFRA-Shared",
        "Agg-Equal-Log", "Agg-FS-Global", "Agg-FS-PerModel", "EWMA-BA-Explore", "Agg-FS-PM+Explore", "EWMA-Periodic40", "TrueC-PD",
    )

    # 4A: LLMRouterQA-NQPopQA (6,313 x 5 LLMs, 3 domains)
    ds_qa, qa_in, qa_out, qa_pin, qa_pout = load_llmrouter_qa("qa", return_tokens=True)
    for dom in ("popqa", "nq", "hotpotqa"):
        for sp_seed in (101, 202, 303):
            fold = prepare_fold_multi_backbone(ds_qa, dom, sp_seed, backbones=("ridge_dense", "hgb"))
            pc, c0, s0 = fold["prior_c"], fold["c0"], fold["s0"]
            for bb in ("ridge_dense", "hgb"):
                pr = fold["preds_by_bb"][bb]
                for bf in (0.15, 0.35):
                    b = float(pc[c0] + bf * (pc[s0] - pc[c0]))
                    lam0 = calibrate_static_lambda(pr["Qh_va"], pr["Ch_va"], fold["C_va"], b, c0)
                    for sched in ("mixed_uniform", "ood_mid_burst"):
                        for seed in range(3):
                            st, X_ctx = build_lodo_stream_for_bb(fold, bb, T=1000, pi_ood=0.40, schedule=sched, seed=seed + 10 * sp_seed)
                            meta = {"suite": "PB4A_LLMRouterQA_LODO", "dataset": ds_qa.name, "regime": dom, "split_seed": sp_seed, "backbone": bb, "budget_frac": bf, "schedule": sched, "seed": seed, "lam0": lam0}
                            all_rows.extend(eval_methods(st, X_ctx, b, fold, meta, fresh_methods))

    # 4B: LLMRouterQA-NQPopQA Official train->test price dynamics + combined shift (using authentic token tables!)
    tr_qa = np.where(ds_qa.official_splits == "train")[0]
    te_qa = np.where(ds_qa.official_splits == "test")[0]
    # Enforce zero prompt_hash intersection between train and test
    tr_h = set(ds_qa.prompt_hashes[tr_qa])
    te_qa = np.array([i for i in te_qa if ds_qa.prompt_hashes[i] not in tr_h], dtype=np.int64)
    rng_qa = np.random.default_rng(101)
    perm_tr = rng_qa.permutation(len(tr_qa))
    n_tr_q = int(round(0.80 * len(tr_qa)))
    tr_idx, va_idx = tr_qa[perm_tr[:n_tr_q]], tr_qa[perm_tr[n_tr_q:]]

    feat_qa = PromptFeaturizer(max_features=10000, svd_dim=48, ctx_svd_dim=8, random_state=101)
    f_tr_q, f_va_q, f_te_q = feat_qa.fit_transform_all(ds_qa.prompts[tr_idx]), feat_qa.transform_all(ds_qa.prompts[va_idx]), feat_qa.transform_all(ds_qa.prompts[te_qa])
    in_hat_te, = fit_token_predictor(f_tr_q, qa_in[tr_idx], [f_te_q], 102)
    out_hat_te, = fit_token_predictor(f_tr_q, qa_out[tr_idx], [f_te_q], 103)
    pq_q, pc_q = ds_qa.Q[tr_idx].mean(axis=0), ds_qa.C[tr_idx].mean(axis=0)
    c0_q, s0_q = int(np.argmin(pc_q)), int(np.argmax(pq_q))

    # Rank models by cost to pick an active mid-cheap model for hike and an expensive rarely-picked model for cut
    cost_order = np.argsort(pc_q)
    m_cheap_mid = int(cost_order[1])
    m_mid_high = int(cost_order[2])
    m_exp = int(cost_order[-1])  # highest quality/cost frontier model (rarely selected at tight budget)

    T_q, t_sh_q = 1200, 400
    for bb in ("ridge_dense", "hgb"):
        pred_q = ExAnteRoutingPredictors(backbone=bb, alpha_q=10.0, alpha_c=10.0, n_ensemble=1, random_state=101).fit(f_tr_q, ds_qa.Q[tr_idx], ds_qa.C[tr_idx])
        Qh_va, Ch_va = pred_q.predict_quality(f_va_q), pred_q.predict_cost(f_va_q)
        Qh_te, Ch_te = pred_q.predict_quality(f_te_q), pred_q.predict_cost(f_te_q)
        fold_q = {"c0": c0_q, "s0": s0_q, "prior_q": pq_q, "prior_c": pc_q}
        b = float(pc_q[c0_q] + 0.20 * (pc_q[s0_q] - pc_q[c0_q]))
        lam0 = calibrate_static_lambda(Qh_va, Ch_va, ds_qa.C[va_idx], b, c0_q)

        qa_regimes = [
            ("QA_Stationary_Test", None, None, None, None),
            ("QA_5x_Hike", m_cheap_mid, t_sh_q, None, None),
            ("QA_Multi_Hike", m_cheap_mid, t_sh_q, None, None),
            ("QA_Asym_In1Out5", m_cheap_mid, t_sh_q, None, None),
            ("QA_02x_Cut_RareExp", None, None, m_exp, t_sh_q),
            ("QA_Multi_Prov_Rev", m_cheap_mid, t_sh_q, m_exp, t_sh_q),
            ("QA_Gradual_1to5x", m_cheap_mid, 200, None, None),
            ("QA_Alternating", m_mid_high, 900, m_cheap_mid, 600),
        ]
        for seed in range(4):
            z = np.zeros(len(te_qa))
            st0 = build_stream(ds_qa.Q[te_qa], ds_qa.C[te_qa], Qh_te, Ch_te, z, np.zeros_like(ds_qa.Q[te_qa]), ds_qa.Q[te_qa], ds_qa.C[te_qa], Qh_te, Ch_te, z, np.zeros_like(ds_qa.Q[te_qa]), T=T_q, pi_ood=0.0, schedule="id_only", seed=seed + 400)
            idx = st0.indices
            in_t, out_t = qa_in[te_qa][idx], qa_out[te_qa][idx]
            in_h, out_h = in_hat_te[idx], out_hat_te[idx]
            X_q = f_te_q["bicar_ctx"][idx]
            for rname, h_arm, h_t, c_arm, c_t in qa_regimes:
                pi_t, po_t = np.tile(qa_pout * 0 + qa_pin, (T_q, 1)), np.tile(qa_pout, (T_q, 1))
                if rname == "QA_5x_Hike":
                    pi_t[t_sh_q:, m_cheap_mid] *= 5.0; po_t[t_sh_q:, m_cheap_mid] *= 5.0
                elif rname == "QA_Multi_Hike":
                    pi_t[t_sh_q:, m_cheap_mid] *= 4.0; po_t[t_sh_q:, m_cheap_mid] *= 4.0
                    pi_t[t_sh_q:, m_mid_high] *= 4.0; po_t[t_sh_q:, m_mid_high] *= 4.0
                elif rname == "QA_Asym_In1Out5":
                    po_t[t_sh_q:, m_cheap_mid] *= 5.0
                elif rname == "QA_02x_Cut_RareExp":
                    pi_t[t_sh_q:, m_exp] *= 0.20; po_t[t_sh_q:, m_exp] *= 0.20
                elif rname == "QA_Multi_Prov_Rev":
                    po_t[t_sh_q:, m_cheap_mid] *= 4.0; po_t[t_sh_q:, m_mid_high] *= 2.5
                    pi_t[t_sh_q:, m_exp] *= 0.25; po_t[t_sh_q:, m_exp] *= 0.25
                elif rname == "QA_Gradual_1to5x":
                    ramp = 1.0 + 4.0 * np.clip((np.arange(T_q) - 200) / 800.0, 0.0, 1.0)
                    pi_t[:, m_cheap_mid] *= ramp; po_t[:, m_cheap_mid] *= ramp
                elif rname == "QA_Alternating":
                    pi_t[300:600, m_cheap_mid] *= 5.0; po_t[300:600, m_cheap_mid] *= 5.0
                    pi_t[600:, m_cheap_mid] *= 0.25; po_t[600:, m_cheap_mid] *= 0.25
                    pi_t[900:, m_mid_high] *= 5.0; po_t[900:, m_mid_high] *= 5.0

                C_cf = (in_t * pi_t + out_t * po_t) / 1_000_000.0
                split_t = 300 if rname == "QA_Alternating" else (t_sh_q if rname != "QA_Stationary_Test" else None)
                is_sh = np.zeros(T_q, dtype=bool) if split_t is None else (np.arange(T_q) >= split_t)
                st_cf = StreamBatch(idx, is_sh, st0.Q_true, C_cf, st0.Q_hat, st0.C_hat, st0.z_ood, st0.ens_std, rname, float(is_sh.mean()), st0.seed)
                meta = {"suite": "PB4B_LLMRouterQA_Price", "dataset": ds_qa.name, "regime": rname, "split_seed": 101, "backbone": bb, "budget_frac": 0.20, "schedule": "official_test", "seed": seed, "lam0": lam0}
                all_rows.extend(eval_methods(st_cf, X_q, b, fold_q, meta, tok_fresh_methods if bb == "ridge_dense" else fresh_methods, pre_post_split=split_t, cut_arm=c_arm, cut_t=c_t, hike_arm=h_arm, hike_t=h_t, in_tok_true=in_t, out_tok_true=out_t, p_in_0=qa_pin, p_out_0=qa_pout, in_tok_hat=in_h, out_tok_hat=out_h))

    # 4C: LLMRouterQA-MultiHop (4,036 x 5 LLMs, official train->test + bamboogle LODO + shocks/cuts)
    ds_mh = load_llmrouter_qa("multihop", return_tokens=False)
    for dom in ("bamboogle", "musique"):
        for sp_seed in (101, 202):
            fold = prepare_fold_multi_backbone(ds_mh, dom, sp_seed, backbones=("ridge_dense", "hgb"))
            pc, c0, s0 = fold["prior_c"], fold["c0"], fold["s0"]
            for bb in ("ridge_dense", "hgb"):
                pr = fold["preds_by_bb"][bb]
                b = float(pc[c0] + 0.20 * (pc[s0] - pc[c0]))
                lam0 = calibrate_static_lambda(pr["Qh_va"], pr["Ch_va"], fold["C_va"], b, c0)
                for seed in range(3):
                    st, X_ctx = build_lodo_stream_for_bb(fold, bb, T=1000, pi_ood=0.40, schedule="mixed_uniform", seed=seed + 10 * sp_seed)
                    meta = {"suite": "PB4C_MultiHop_LODO", "dataset": ds_mh.name, "regime": dom, "split_seed": sp_seed, "backbone": bb, "budget_frac": 0.20, "schedule": "mixed_uniform", "seed": seed, "lam0": lam0}
                    all_rows.extend(eval_methods(st, X_ctx, b, fold, meta, fresh_methods))
                    # Combined shock on MultiHop
                    m_exp_mh = int(np.argmax(pc))
                    C_comb = st.C_true.copy()
                    C_comb[400:, m_exp_mh] *= 0.20
                    st_c = StreamBatch(st.indices, st.is_ood, st.Q_true, C_comb, st.Q_hat, st.C_hat, st.z_ood, st.ens_std, "mh_comb_cut", 0.40, st.seed)
                    meta_c = {**meta, "suite": "PB4C_MultiHop_CombCut", "regime": f"{dom}+02x_rare"}
                    all_rows.extend(eval_methods(st_c, X_ctx, b, fold, meta_c, fresh_methods, pre_post_split=400, cut_arm=m_exp_mh, cut_t=400))

    # 4D: Untouched FusionBench partial_test (661 x 20 LLMs, trained on FusionBench train with 0 overlap)
    ds_fb_tr = load_fusionbench(return_tokens=False)
    ds_fb_te, fb_in, fb_out, fb_pin, fb_pout = load_fusionbench_partial_test(return_tokens=True)
    rng_fb = np.random.default_rng(101)
    perm_fb = rng_fb.permutation(ds_fb_tr.n_samples)
    n_tr_fb = int(round(0.80 * ds_fb_tr.n_samples))
    tr_fb, va_fb = perm_fb[:n_tr_fb], perm_fb[n_tr_fb:]
    feat_fb = PromptFeaturizer(max_features=10000, svd_dim=48, ctx_svd_dim=8, random_state=101)
    f_tr_fb, f_va_fb, f_te_fb = feat_fb.fit_transform_all(ds_fb_tr.prompts[tr_fb]), feat_fb.transform_all(ds_fb_tr.prompts[va_fb]), feat_fb.transform_all(ds_fb_te.prompts)
    pq_fb, pc_fb = ds_fb_tr.Q[tr_fb].mean(axis=0), ds_fb_tr.C[tr_fb].mean(axis=0)
    c0_fb, s0_fb = int(np.argmin(pc_fb)), int(np.argmax(pq_fb))
    m_dsr1 = ds_fb_te.model_names.index("deepseek-r1")
    m_l70 = ds_fb_te.model_names.index("llama-3.1-70b-instruct")
    m_mix22 = ds_fb_te.model_names.index("mixtral-8x22b-instruct-v0.1")

    for bb in ("ridge_dense", "hgb"):
        pred_fb = ExAnteRoutingPredictors(backbone=bb, alpha_q=10.0, alpha_c=10.0, n_ensemble=1, random_state=101).fit(f_tr_fb, ds_fb_tr.Q[tr_fb], ds_fb_tr.C[tr_fb])
        Qh_va_f, Ch_va_f = pred_fb.predict_quality(f_va_fb), pred_fb.predict_cost(f_va_fb)
        Qh_te_f, Ch_te_f = pred_fb.predict_quality(f_te_fb), pred_fb.predict_cost(f_te_fb)
        fold_fb = {"c0": c0_fb, "s0": s0_fb, "prior_q": pq_fb, "prior_c": pc_fb}
        b = float(pc_fb[c0_fb] + 0.20 * (pc_fb[s0_fb] - pc_fb[c0_fb]))
        lam0 = calibrate_static_lambda(Qh_va_f, Ch_va_f, ds_fb_tr.C[va_fb], b, c0_fb)
        for seed in range(4):
            z = np.zeros(ds_fb_te.n_samples)
            st0 = build_stream(ds_fb_te.Q, ds_fb_te.C, Qh_te_f, Ch_te_f, z, np.zeros_like(ds_fb_te.Q), ds_fb_te.Q, ds_fb_te.C, Qh_te_f, Ch_te_f, z, np.zeros_like(ds_fb_te.Q), T=1000, pi_ood=0.0, schedule="id_only", seed=seed + 700)
            X_f = f_te_fb["bicar_ctx"][st0.indices]
            for rname, h_arm, h_t, c_arm, c_t in [
                ("FB_PartialTest_Stationary", None, None, None, None),
                ("FB_PartialTest_5x_deepseekr1", m_dsr1, 333, None, None),
                ("FB_PartialTest_025x_cut_mix22", None, None, m_mix22, 333),
                ("FB_PartialTest_MultiRev", m_dsr1, 333, m_mix22, 333),
                ("FB_PartialTest_Alternating", m_l70, 700, m_dsr1, 500),
            ]:
                C_cf = st0.C_true.copy()
                split_t = None
                if rname == "FB_PartialTest_5x_deepseekr1":
                    C_cf[333:, m_dsr1] *= 5.0; split_t = 333
                elif rname == "FB_PartialTest_025x_cut_mix22":
                    C_cf[333:, m_mix22] *= 0.25; split_t = 333
                elif rname == "FB_PartialTest_MultiRev":
                    C_cf[333:, m_dsr1] *= 4.0; C_cf[333:, m_l70] *= 3.0; C_cf[333:, m_mix22] *= 0.25; split_t = 333
                elif rname == "FB_PartialTest_Alternating":
                    C_cf[250:500, m_dsr1] *= 5.0; C_cf[500:, m_dsr1] *= 0.25; C_cf[700:, m_l70] *= 4.0; split_t = 250
                is_sh = np.zeros(1000, dtype=bool) if split_t is None else (np.arange(1000) >= split_t)
                st_cf = StreamBatch(st0.indices, is_sh, st0.Q_true, C_cf, st0.Q_hat, st0.C_hat, st0.z_ood, st0.ens_std, rname, float(is_sh.mean()), st0.seed)
                meta = {"suite": "PB4D_FusionBench_PartialTest", "dataset": "FusionBench-PartialTest", "regime": rname, "split_seed": 101, "backbone": bb, "budget_frac": 0.20, "schedule": "official_partial_test", "seed": seed, "lam0": lam0}
                all_rows.extend(eval_methods(st_cf, X_f, b, fold_fb, meta, fresh_methods, pre_post_split=split_t, cut_arm=c_arm, cut_t=c_t, hike_arm=h_arm, hike_t=h_t))

    df = pd.DataFrame(all_rows)
    df.to_csv(OUT_DIR / "pb4_fresh_external.csv", index=False)
    print(f"[PB-4] Saved {len(df)} rows in {time.perf_counter()-t0:.1f}s", flush=True)
    return df


def run_pb5_pareto_and_latency() -> Tuple[pd.DataFrame, Dict[str, object]]:
    print("\n=== SUITE PB-5: Matched-Spend 7-Budget Pareto & Single-Thread CPU Latency / Memory ===", flush=True)
    t0 = time.perf_counter()
    ds_sp, sp_in, sp_out, sp_pin, sp_pout = load_sprout_with_tokens()
    ds_rb = load_routerbench("0shot")
    ds_qa, qa_in, qa_out, qa_pin, qa_pout = load_llmrouter_qa("qa", return_tokens=True)

    sp_fold = prepare_fold_multi_backbone(ds_sp, "RAGBench", 202, backbones=("ridge_dense",), in_tok=sp_in, out_tok=sp_out)
    rb_fold = prepare_fold_multi_backbone(ds_rb, "MBPP", 202, backbones=("ridge_dense",))
    qa_fold = prepare_fold_multi_backbone(ds_qa, "hotpotqa", 202, backbones=("ridge_dense",), in_tok=qa_in, out_tok=qa_out)

    pareto_methods = ("PD-Base", "EWMA-PM", "BiCaR-Shared", "BiCaR-Hier-Clip", "Agg-Equal-Log", "Agg-FS-Global", "Agg-FS-PerModel", "EWMA-BA-Explore", "Agg-FS-PM+Explore", "TrueC-PD")
    budgets_grid = [0.06, 0.10, 0.15, 0.20, 0.28, 0.38, 0.50]
    rows_p: List[Dict[str, object]] = []

    T = 1000
    m_4omini = ds_sp.model_names.index("openai-gpt-4o-mini")
    m_o3 = ds_sp.model_names.index("openai-o3-mini")
    m_claude = ds_sp.model_names.index("aws-claude-3-5-sonnet-v1")

    for bf in budgets_grid:
        for seed in range(4):
            # 1. RB_MBPP_mixed (split 202)
            pc, c0, s0 = rb_fold["prior_c"], rb_fold["c0"], rb_fold["s0"]
            pr = rb_fold["preds_by_bb"]["ridge_dense"]
            b = float(pc[c0] + bf * (pc[s0] - pc[c0]))
            lam0 = calibrate_static_lambda(pr["Qh_va"], pr["Ch_va"], rb_fold["C_va"], b, c0)
            st, X_ctx = build_lodo_stream_for_bb(rb_fold, "ridge_dense", T=T, pi_ood=0.40, schedule="mixed_uniform", seed=seed + 10)
            rows_p.extend(eval_methods(st, X_ctx, b, rb_fold, {"suite": "PB5_Pareto", "scenario": "RB_MBPP_mixed", "budget_frac": bf, "seed": seed, "lam0": lam0}, pareto_methods))

            # 2. SP_5x_gpt4omini (split 202)
            pc_s, c0_s, s0_s = sp_fold["prior_c"], sp_fold["c0"], sp_fold["s0"]
            pr_s = sp_fold["preds_by_bb"]["ridge_dense"]
            b_s = float(pc_s[c0_s] + bf * (pc_s[s0_s] - pc_s[c0_s]))
            lam0_s = calibrate_static_lambda(pr_s["Qh_va"], pr_s["Ch_va"], sp_fold["C_va"], b_s, c0_s)
            st0, X_s = build_id_stream_for_bb(sp_fold, "ridge_dense", T=T, seed=seed + 20)
            C_sh = st0.C_true.copy(); C_sh[T // 3 :, m_4omini] *= 5.0
            st_sh = StreamBatch(st0.indices, np.arange(T) >= (T // 3), st0.Q_true, C_sh, st0.Q_hat, st0.C_hat, st0.z_ood, st0.ens_std, "sp_5x", 0.67, seed)
            rows_p.extend(eval_methods(st_sh, X_s, b_s, sp_fold, {"suite": "PB5_Pareto", "scenario": "SP_5x_gpt4omini", "budget_frac": bf, "seed": seed, "lam0": lam0_s}, pareto_methods, pre_post_split=T // 3))

            # 3. SP_multi_prov_rev (split 202)
            idx = st0.indices
            pi_t, po_t = np.tile(sp_pin, (T, 1)), np.tile(sp_pout, (T, 1))
            po_t[T // 3 :, m_4omini] *= 3.0; po_t[T // 3 :, m_o3] *= 2.0
            pi_t[T // 3 :, m_claude] *= 0.40; po_t[T // 3 :, m_claude] *= 0.40
            C_rev = (sp_fold["in_tok_id"][idx] * pi_t + sp_fold["out_tok_id"][idx] * po_t) / 1e6
            st_rev = StreamBatch(idx, np.arange(T) >= (T // 3), st0.Q_true, C_rev, st0.Q_hat, st0.C_hat, st0.z_ood, st0.ens_std, "sp_rev", 0.67, seed)
            rows_p.extend(eval_methods(st_rev, X_s, b_s, sp_fold, {"suite": "PB5_Pareto", "scenario": "SP_multi_prov_rev", "budget_frac": bf, "seed": seed, "lam0": lam0_s}, pareto_methods, pre_post_split=T // 3))

            # 4. Fresh LLMRouterQA_hotpotqa_mixed (split 202)
            pc_q, c0_q, s0_q = qa_fold["prior_c"], qa_fold["c0"], qa_fold["s0"]
            pr_q = qa_fold["preds_by_bb"]["ridge_dense"]
            b_q = float(pc_q[c0_q] + bf * (pc_q[s0_q] - pc_q[c0_q]))
            lam0_q = calibrate_static_lambda(pr_q["Qh_va"], pr_q["Ch_va"], qa_fold["C_va"], b_q, c0_q)
            st_q, X_q = build_lodo_stream_for_bb(qa_fold, "ridge_dense", T=T, pi_ood=0.40, schedule="mixed_uniform", seed=seed + 30)
            rows_p.extend(eval_methods(st_q, X_q, b_q, qa_fold, {"suite": "PB5_Pareto", "scenario": "Fresh_LLMRouterQA_hotpotqa_mixed", "budget_frac": bf, "seed": seed, "lam0": lam0_q}, pareto_methods))

    df_p = pd.DataFrame(rows_p)
    df_p.to_csv(OUT_DIR / "pb5_pareto.csv", index=False)

    # Single-thread CPU latency & tracemalloc memory profiling on SPROUT (14 LLMs)
    st_lat, X_lat = build_lodo_stream_for_bb(sp_fold, "ridge_dense", T=1000, pi_ood=0.40, schedule="mixed_uniform", seed=0)
    b_lat = float(sp_fold["prior_c"][sp_fold["c0"]] + 0.20 * (sp_fold["prior_c"][sp_fold["s0"]] - sp_fold["prior_c"][sp_fold["c0"]]))
    lam_lat = calibrate_static_lambda(sp_fold["preds_by_bb"]["ridge_dense"]["Qh_va"], sp_fold["preds_by_bb"]["ridge_dense"]["Ch_va"], sp_fold["C_va"], b_lat, sp_fold["c0"])

    tr_idx, te_idx = np.arange(min(2000, ds_sp.n_samples)), np.arange(2000, min(2200, ds_sp.n_samples))
    feat = PromptFeaturizer(max_features=10000, svd_dim=48, ctx_svd_dim=8, random_state=101)
    f_tr = feat.fit_transform_all(ds_sp.prompts[tr_idx])
    pred_rd = ExAnteRoutingPredictors(backbone="ridge_dense", alpha_q=10.0, alpha_c=10.0, n_ensemble=1, random_state=101).fit(f_tr, ds_sp.Q[tr_idx], ds_sp.C[tr_idx])
    pred_hg = ExAnteRoutingPredictors(backbone="hgb", n_ensemble=1, random_state=101).fit(f_tr, ds_sp.Q[tr_idx], ds_sp.C[tr_idx])

    t_f = time.perf_counter()
    for p in ds_sp.prompts[te_idx]:
        _ = feat.transform_all(np.array([p]))
    ms_feat = (time.perf_counter() - t_f) * 1000.0 / len(te_idx)
    f1 = feat.transform_all(ds_sp.prompts[te_idx[:1]])
    t_r = time.perf_counter()
    for _ in range(200):
        _ = pred_rd.predict_quality(f1); _ = pred_rd.predict_cost(f1)
    ms_rd = (time.perf_counter() - t_r) * 1000.0 / 200.0
    t_h = time.perf_counter()
    for _ in range(40):
        _ = pred_hg.predict_quality(f1); _ = pred_hg.predict_cost(f1)
    ms_hg = (time.perf_counter() - t_h) * 1000.0 / 40.0

    lat_report: Dict[str, object] = {
        "featurizer_ms_per_q": round(ms_feat, 4),
        "ridge_pred_ms_per_q": round(ms_rd, 4),
        "hgb_pred_ms_per_q": round(ms_hg, 4),
        "methods_ms_per_q": {},
        "methods_peak_kb": {},
    }
    for m in ("PD-Base", "EWMA-PM", "BiCaR-Shared", "BiCaR-Hier-Clip", "EFRA-Shared", "Agg-Equal-Log", "Agg-FS-Global", "Agg-FS-PerModel", "EWMA-BA-Explore", "Agg-FS-PM+Explore"):
        tracemalloc.start()
        t_s = time.perf_counter()
        for _ in range(5):
            _run_one_method(m, st_lat, X_lat, b_lat, sp_fold["c0"], sp_fold["s0"], sp_fold["prior_q"], sp_fold["prior_c"], lam_lat)
        elapsed_ms = (time.perf_counter() - t_s) * 1000.0 / 5000.0
        _, peak_b = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        lat_report["methods_ms_per_q"][m] = round(elapsed_ms, 5)
        lat_report["methods_peak_kb"][m] = round(peak_b / 1024.0, 2)

    (OUT_DIR / "pb5_latency_memory.json").write_text(json.dumps(lat_report, indent=2), encoding="utf-8")
    print(f"[PB-5] Saved Pareto={len(df_p)} rows & Latency/Memory in {time.perf_counter()-t0:.1f}s", flush=True)
    return df_p, lat_report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suites", type=str, default="1,2,3,4,5")
    args = ap.parse_args()
    wanted = {s.strip() for s in args.suites.split(",") if s.strip()}
    t_all = time.perf_counter()
    if "1" in wanted:
        run_pb1_lodo_controls_horizon()
    if "2" in wanted:
        run_pb2_price_and_combined()
    if "3" in wanted:
        run_pb3_retrospective_fb_autobench()
    if "4" in wanted:
        run_pb4_fresh_external()
    if "5" in wanted:
        run_pb5_pareto_and_latency()
    print(f"\nPATH B EVALUATION SUITES ({sorted(wanted)}) COMPLETED IN {time.perf_counter()-t_all:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
