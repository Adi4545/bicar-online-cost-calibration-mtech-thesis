#!/usr/bin/env python3
"""Stage 2 Controlled Dev Screening: Online Calibrators (Families B & Mods A, B, C, F, G).

STRICT QUARANTINE:
  - Uses ONLY split_seed=101 of SPROUT-o3mini and RouterBench-0shot, plus deterministic
    50% train / 25% dev fold of AutoBench-2026-10.
"""
from __future__ import annotations

import os
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import sys
import time
from pathlib import Path
from typing import Dict, List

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
from src.data.loaders import load_autobench_contextual, load_routerbench, load_sprout_with_tokens
from src.features.featurizer import PromptFeaturizer
from src.models.predictors import ExAnteRoutingPredictors
from src.routing.baselines import run_calibration_baseline
from src.routing.policies import StreamBatch, build_stream, calibrate_static_lambda, run_online_policy

from path_b.src.router import run_path_b_policy
from path_b.src.stats import price_cut_discovery_delay, shock_recovery_steps

from omega_inf_v2.src.calibrators_alt import build_calibrator
from omega_inf_v2.src.router_v2 import benchmark_step_latency_and_memory, run_omega_v2_policy

OUT_DIR = ROOT / "omega_inf_v2" / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)


NEW_CALIBRATORS = (
    "Online-SGD-Sq",
    "Online-SGD-Huber",
    "Online-PA",
    "NLMS",
    "SlidingWindow-Ridge",
    "SlidingWindow-Median-PM",
    "Adaptive-EWMA-PM",
    "CUSUM-EWMA-PM",
    "PageHinkley-EWMA-PM",
    "Huber-EWMA-PM",
    "Robust-CUSUM-EWMA",
    "MarginWeighted-EWMA",
    "MarginWeighted-BiCaR",
    "SignRun-EWMA",
)

BASELINE_CALIBRATORS = (
    "PD-Base",
    "RunningAvg-PM",
    "EWMA-PM",
    "BiCaR-Shared",
    "BiCaR-Hier-Clip",
    "EFRA-Shared",
    "Agg-Equal-Log",
    "Agg-FS-PerModel",
    "TrueC-PD",
)


def run_all_methods_on_stream(
    st: StreamBatch,
    X_ctx: np.ndarray,
    b: float,
    c0: int,
    s0: int,
    pq: np.ndarray,
    pc: np.ndarray,
    lam0: float,
    meta: Dict[str, object],
    pre_post_split: int | None = None,
    cut_arm: int | None = None,
    cut_t: int | None = None,
    hike_arm: int | None = None,
    hike_t: int | None = None,
) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    M = st.Q_true.shape[1]
    p_dim = X_ctx.shape[1] + 1

    for name in BASELINE_CALIBRATORS + NEW_CALIBRATORS:
        if name == "TrueC-PD":
            res = run_online_policy(st, b, c0, s0, pq, pc, lam0, policy_type="pd_base", eta=0.02, use_realized_cost_leakage=True)
            log_cal = 0.0
            usd_cal = 0.0
        elif name == "BiCaR-Hier-Clip":
            res = run_calibration_baseline(st, b, c0, pc, lam0, mode="bicar_hier_clipped", X_ctx=X_ctx, pacer="pd_base", eta=0.02)
            log_cal = float(res.get("log_cost_mae_cal", np.nan))
            usd_cal = float("nan")
        elif name == "Agg-Equal-Log":
            res = run_path_b_policy(st, X_ctx, b, c0, pc, lam0, expert_names=("ewma_pm", "bicar_shared"), agg_rule="static_equal", agg_combine="log_space", agg_scope="global", eta=0.02)
            log_cal = float(res.get("log_cost_mae_cal_post_warmup", np.nan))
            usd_cal = float(res.get("dollar_mae_cal_post_warmup", np.nan))
        elif name == "Agg-FS-PerModel":
            res = run_path_b_policy(st, X_ctx, b, c0, pc, lam0, expert_names=("ewma_pm", "bicar_shared"), agg_rule="fixed_share", alpha_share=0.02, eta_w=2.0, agg_combine="log_space", agg_scope="per_model", eta=0.02)
            log_cal = float(res.get("log_cost_mae_cal_post_warmup", np.nan))
            usd_cal = float(res.get("dollar_mae_cal_post_warmup", np.nan))
        else:
            cal = build_calibrator(name, M, p_dim=p_dim)
            res = run_omega_v2_policy(st, X_ctx, b, c0, pc, lam0, calibrator=cal, eta=0.02)
            log_cal = float(res["log_cost_mae_cal"])
            usd_cal = float(res["dollar_mae_cal"])

        qr = np.asarray(res.get("q_real", res.get("q_realized")), dtype=np.float64)
        cr = np.asarray(res.get("c_real", res.get("c_realized")), dtype=np.float64)
        chosen = np.asarray(res["chosen"], dtype=np.int64)
        pre_q = float(qr[:pre_post_split].mean()) if pre_post_split is not None else np.nan
        post_q = float(qr[pre_post_split:].mean()) if pre_post_split is not None else float(res["mean_quality"])
        rec_steps = np.nan
        if hike_arm is not None and hike_t is not None:
            rec_steps = float(shock_recovery_steps(chosen, hike_arm, hike_t))
        elif cut_arm is not None and cut_t is not None:
            rec_steps = float(price_cut_discovery_delay(chosen, cut_arm, cut_t))

        row = dict(meta)
        row.update({
            "method": name,
            "mean_quality": float(res["mean_quality"]),
            "pre_quality": pre_q,
            "post_quality": post_q,
            "mean_cost": float(res["mean_cost"]),
            "budget_ratio": float(res["budget_ratio"]),
            "log_cost_mae_cal": log_cal,
            "dollar_mae_cal": usd_cal,
            "recovery_or_delay_steps": rec_steps,
            "hard_cap_fallback_rate": float(res.get("hard_cap_fallback_rate", 0.0)),
        })
        rows.append(row)
    return rows


def main() -> None:
    t0 = time.perf_counter()
    print("=== STAGE 2 DEV SCREENING: Online Calibrators ===", flush=True)
    ds_sp, sp_in, sp_out, sp_pin, sp_pout = load_sprout_with_tokens()
    ds_rb = load_routerbench(variant="0shot")
    T = 1000
    t_shock = T // 3
    all_rows: List[Dict[str, object]] = []

    # 1. Stationary & Domain Shift LODO (Ridge & HGB on split 101)
    for ds, dom, bbs, scheds in (
        (ds_rb, "MBPP", ("ridge_dense", "hgb"), ("mixed_uniform", "ood_mid_burst")),
        (ds_sp, "RAGBench", ("ridge_dense", "hgb"), ("mixed_uniform",)),
    ):
        fold = prepare_fold_multi_backbone(ds, dom, 101, backbones=bbs)
        pc, c0, s0, pq = fold["prior_c"], fold["c0"], fold["s0"], fold["prior_q"]
        for bb in bbs:
            pr = fold["preds_by_bb"][bb]
            b = float(pc[c0] + 0.20 * (pc[s0] - pc[c0]))
            lam0 = calibrate_static_lambda(pr["Qh_va"], pr["Ch_va"], fold["C_va"], b, c0)
            for sched in scheds:
                for seed in range(5):
                    st, X_ctx = build_lodo_stream_for_bb(fold, bb, T=T, pi_ood=0.40, schedule=sched, seed=seed)
                    meta = {"family": "LODO", "scenario": f"{ds.name}:{dom}|{sched}", "backbone": bb, "seed": seed}
                    all_rows.extend(run_all_methods_on_stream(st, X_ctx, b, c0, s0, pq, pc, lam0, meta))
            if (ds.name, dom) in (("RouterBench-0shot", "MBPP"), ("SPROUT-o3mini", "RAGBench")):
                for seed in range(5):
                    st_id, X_id = build_id_stream_for_bb(fold, bb, T=T, seed=seed + 50)
                    meta = {"family": "Stationary_ID", "scenario": f"{ds.name}:PureID", "backbone": bb, "seed": seed}
                    all_rows.extend(run_all_methods_on_stream(st_id, X_id, b, c0, s0, pq, pc, lam0, meta))

    # 2. Price Hikes, Cuts & Combined Shift (SPROUT token tables + RB_MBPP+5x)
    sp_fold = prepare_fold_multi_backbone(ds_sp, "RAGBench", 101, backbones=("ridge_dense", "hgb"), in_tok=sp_in, out_tok=sp_out)
    pc_s, c0_s, s0_s, pq_s = sp_fold["prior_c"], sp_fold["c0"], sp_fold["s0"], sp_fold["prior_q"]
    m_4omini = ds_sp.model_names.index("openai-gpt-4o-mini")
    m_o3 = ds_sp.model_names.index("openai-o3-mini")
    m_4o = ds_sp.model_names.index("openai-gpt-4o")
    m_claude = ds_sp.model_names.index("aws-claude-3-5-sonnet-v1")

    for bb in ("ridge_dense", "hgb"):
        pr_s = sp_fold["preds_by_bb"][bb]
        b_s = float(pc_s[c0_s] + 0.20 * (pc_s[s0_s] - pc_s[c0_s]))
        lam0_s = calibrate_static_lambda(pr_s["Qh_va"], pr_s["Ch_va"], sp_fold["C_va"], b_s, c0_s)
        for seed in range(5):
            st_b, X_ctx = build_id_stream_for_bb(sp_fold, bb, T=T, seed=seed + 100)
            idx = st_b.indices
            in_t, out_t = sp_fold["in_tok_id"][idx], sp_fold["out_tok_id"][idx]
            regimes = [
                ("SP_5x_gpt4omini", "Price_Hike", m_4omini, t_shock, None, None),
                ("SP_asym_5x_o3mini", "Price_Hike", m_o3, t_shock, None, None),
                ("SP_cut03_gpt4o", "Price_Cut", None, None, m_4o, t_shock),
                ("SP_cut02_rare_claude35", "Price_Cut", None, None, m_claude, t_shock),
                ("SP_multi_prov_rev", "Price_Cut", m_4omini, t_shock, m_claude, t_shock),
            ]
            for rname, fam, h_a, h_t, c_a, c_t in regimes:
                p_in_t = np.tile(sp_pin, (T, 1))
                p_out_t = np.tile(sp_pout, (T, 1))
                if rname == "SP_5x_gpt4omini":
                    p_in_t[t_shock:, m_4omini] *= 5.0
                    p_out_t[t_shock:, m_4omini] *= 5.0
                elif rname == "SP_asym_5x_o3mini":
                    p_out_t[t_shock:, m_o3] *= 5.0
                elif rname == "SP_cut03_gpt4o":
                    p_in_t[t_shock:, m_4o] *= 0.30
                    p_out_t[t_shock:, m_4o] *= 0.30
                elif rname == "SP_cut02_rare_claude35":
                    p_in_t[t_shock:, m_claude] *= 0.20
                    p_out_t[t_shock:, m_claude] *= 0.20
                elif rname == "SP_multi_prov_rev":
                    p_out_t[t_shock:, m_4omini] *= 3.0
                    p_out_t[t_shock:, m_o3] *= 2.0
                    p_in_t[t_shock:, m_claude] *= 0.40
                    p_out_t[t_shock:, m_claude] *= 0.40
                C_cf = (in_t * p_in_t + out_t * p_out_t) / 1_000_000.0
                st_cf = StreamBatch(idx, np.arange(T) >= t_shock, st_b.Q_true, C_cf, st_b.Q_hat, st_b.C_hat, st_b.z_ood, st_b.ens_std, rname, 0.67, st_b.seed)
                meta = {"family": fam, "scenario": rname, "backbone": bb, "seed": seed}
                all_rows.extend(run_all_methods_on_stream(
                    st_cf, X_ctx, b_s, c0_s, s0_s, pq_s, pc_s, lam0_s, meta,
                    pre_post_split=t_shock, cut_arm=c_a, cut_t=c_t, hike_arm=h_a, hike_t=h_t,
                ))

    rb_fold = prepare_fold_multi_backbone(ds_rb, "MBPP", 101, backbones=("ridge_dense", "hgb"))
    pc_r, c0_r, s0_r, pq_r = rb_fold["prior_c"], rb_fold["c0"], rb_fold["s0"], rb_fold["prior_q"]
    m_yi = ds_rb.model_names.index("zero-one-ai/Yi-34B-Chat")
    for bb in ("ridge_dense", "hgb"):
        pr_r = rb_fold["preds_by_bb"][bb]
        b_r = float(pc_r[c0_r] + 0.20 * (pc_r[s0_r] - pc_r[c0_r]))
        lam0_r = calibrate_static_lambda(pr_r["Qh_va"], pr_r["Ch_va"], rb_fold["C_va"], b_r, c0_r)
        for seed in range(5):
            st_c, X_c = build_lodo_stream_for_bb(rb_fold, bb, T=T, pi_ood=0.40, schedule="mixed_uniform", seed=seed + 200)
            C_c = st_c.C_true.copy()
            C_c[t_shock:, m_yi] *= 5.0
            st_comb = StreamBatch(st_c.indices, st_c.is_ood, st_c.Q_true, C_c, st_c.Q_hat, st_c.C_hat, st_c.z_ood, st_c.ens_std, "combined", 0.40, st_c.seed)
            meta = {"family": "Combined_Shift", "scenario": "RB_MBPP_mixed+5x_Yi34B", "backbone": bb, "seed": seed}
            all_rows.extend(run_all_methods_on_stream(st_comb, X_c, b_r, c0_r, s0_r, pq_r, pc_r, lam0_r, meta, pre_post_split=t_shock, hike_arm=m_yi, hike_t=t_shock))

    # 3. AutoBench-2026-10 Dev25 heavy-tail streams (strictly train+dev fold)
    ds_ab = load_autobench_contextual()
    rng = np.random.default_rng(101)
    perm = rng.permutation(ds_ab.n_samples)
    n_tr = int(round(0.50 * ds_ab.n_samples))
    n_dv = int(round(0.25 * ds_ab.n_samples))
    ab_tr_all = perm[:n_tr]
    ab_tr = ab_tr_all[: int(round(0.8 * len(ab_tr_all)))]
    ab_va = ab_tr_all[int(round(0.8 * len(ab_tr_all))) :]
    ab_dev = perm[n_tr : n_tr + n_dv]
    feat_ab = PromptFeaturizer(max_features=5000, svd_dim=32, ctx_svd_dim=8, random_state=101)
    f_tr = feat_ab.fit_transform_all(ds_ab.prompts[ab_tr])
    f_va = feat_ab.transform_all(ds_ab.prompts[ab_va])
    f_dv = feat_ab.transform_all(ds_ab.prompts[ab_dev])
    pc_a, pq_a = ds_ab.C[ab_tr].mean(axis=0), ds_ab.Q[ab_tr].mean(axis=0)
    c0_a, s0_a = int(np.argmin(pc_a)), int(np.argmax(pq_a))
    m_ds = ds_ab.model_names.index("Deepseek-v4-flash-0731")
    for bb in ("ridge_dense", "hgb"):
        pred_ab = ExAnteRoutingPredictors(backbone=bb, alpha_q=10.0, alpha_c=10.0, n_ensemble=1, random_state=101).fit(f_tr, ds_ab.Q[ab_tr], ds_ab.C[ab_tr])
        Qh_va, Ch_va = pred_ab.predict_quality(f_va), pred_ab.predict_cost(f_va)
        Qh_dv, Ch_dv = pred_ab.predict_quality(f_dv), pred_ab.predict_cost(f_dv)
        b_a = float(pc_a[c0_a] + 0.25 * (pc_a[s0_a] - pc_a[c0_a]))
        lam0_a = calibrate_static_lambda(Qh_va, Ch_va, ds_ab.C[ab_va], b_a, c0_a)
        z_a = np.zeros(len(ab_dev))
        for seed in range(5):
            st_a0 = build_stream(ds_ab.Q[ab_dev], ds_ab.C[ab_dev], Qh_dv, Ch_dv, z_a, np.zeros_like(Qh_dv), ds_ab.Q[ab_dev], ds_ab.C[ab_dev], Qh_dv, Ch_dv, z_a, np.zeros_like(Qh_dv), T=400, pi_ood=0.0, schedule="id_only", seed=seed + 300)
            X_a = f_dv["bicar_ctx"][st_a0.indices]
            all_rows.extend(run_all_methods_on_stream(st_a0, X_a, b_a, c0_a, s0_a, pq_a, pc_a, lam0_a, {"family": "HeavyTail_ID", "scenario": "AutoBench_Dev25", "backbone": bb, "seed": seed}))
            C_a5 = st_a0.C_true.copy()
            C_a5[133:, m_ds] *= 5.0
            st_a5 = StreamBatch(st_a0.indices, np.arange(400) >= 133, st_a0.Q_true, C_a5, st_a0.Q_hat, st_a0.C_hat, st_a0.z_ood, st_a0.ens_std, "ab5x", 0.67, st_a0.seed)
            all_rows.extend(run_all_methods_on_stream(st_a5, X_a, b_a, c0_a, s0_a, pq_a, pc_a, lam0_a, {"family": "HeavyTail_Hike", "scenario": "AutoBench_Dev25_5x", "backbone": bb, "seed": seed}, pre_post_split=133, hike_arm=m_ds, hike_t=133))

    df = pd.DataFrame(all_rows)

    # 4. Clean single-thread CPU latency & memory across calibrators (no tracemalloc in timing pass)
    lat_map: Dict[str, float] = {}
    mem_map: Dict[str, float] = {}
    st_lat, X_lat = build_id_stream_for_bb(sp_fold, "ridge_dense", T=1000, seed=901)
    pr_lat = sp_fold["preds_by_bb"]["ridge_dense"]
    b_lat = float(pc_s[c0_s] + 0.20 * (pc_s[s0_s] - pc_s[c0_s]))
    lam_lat = calibrate_static_lambda(pr_lat["Qh_va"], pr_lat["Ch_va"], sp_fold["C_va"], b_lat, c0_s)
    M_lat, p_lat = st_lat.Q_true.shape[1], X_lat.shape[1] + 1
    for m_name in ("PD-Base", "EWMA-PM", "BiCaR-Shared", "BiCaR-Hier-Clip", "Agg-Equal-Log", "Agg-FS-PerModel") + NEW_CALIBRATORS:
        if m_name == "BiCaR-Hier-Clip":
            fn = lambda: run_calibration_baseline(st_lat, b_lat, c0_s, pc_s, lam_lat, mode="bicar_hier_clipped", X_ctx=X_lat, pacer="pd_base", eta=0.02)
        elif m_name == "Agg-Equal-Log":
            fn = lambda: run_path_b_policy(st_lat, X_lat, b_lat, c0_s, pc_s, lam_lat, expert_names=("ewma_pm", "bicar_shared"), agg_rule="static_equal", agg_combine="log_space", agg_scope="global", eta=0.02)
        elif m_name == "Agg-FS-PerModel":
            fn = lambda: run_path_b_policy(st_lat, X_lat, b_lat, c0_s, pc_s, lam_lat, expert_names=("ewma_pm", "bicar_shared"), agg_rule="fixed_share", alpha_share=0.02, eta_w=2.0, agg_combine="log_space", agg_scope="per_model", eta=0.02)
        else:
            fn = lambda mn=m_name: run_omega_v2_policy(st_lat, X_lat, b_lat, c0_s, pc_s, lam_lat, calibrator=build_calibrator(mn, M_lat, p_dim=p_lat), eta=0.02)
        prof = benchmark_step_latency_and_memory(fn, n_steps=1000, n_repeats=5)
        lat_map[m_name] = prof["ms_per_q_median"]
        mem_map[m_name] = prof["peak_kb"]

    df["step_ms_per_q"] = df["method"].map(lat_map)
    df["peak_kb"] = df["method"].map(mem_map)
    df.to_csv(OUT_DIR / "dev_stage2_online_calibrators.csv", index=False)
    print(f"[STAGE 2] Saved {len(df)} rows in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
