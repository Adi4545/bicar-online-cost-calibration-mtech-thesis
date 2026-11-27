#!/usr/bin/env python3
"""Path B Step 4: Fast Development Tournament strictly on dev split 101 of SPROUT & RouterBench.

STRICT CONTAMINATION GUARD:
  - Uses ONLY split_seed=101 of SPROUT-o3mini and RouterBench (0-shot / 5-shot).
  - NEVER touches FusionBench, AutoBench, Tier-B holdouts, or any fresh external dataset.
"""
from __future__ import annotations

import os
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple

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
from src.data.loaders import load_routerbench, load_sprout_with_tokens
from src.features.featurizer import PromptFeaturizer
from src.models.predictors import ExAnteRoutingPredictors
from src.routing.baselines import run_calibration_baseline
from src.routing.bicar import run_bicar_policy
from src.routing.policies import StreamBatch, calibrate_static_lambda, run_online_policy

from path_b.src.router import run_path_b_policy
from path_b.src.stats import price_cut_discovery_delay, shock_recovery_steps

OUT_DIR = ROOT / "path_b" / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def get_dev_candidates() -> List[Tuple[str, Dict[str, object]]]:
    """Comprehensive but minimal grid of existing baselines + Path B candidate designs."""
    return [
        # Existing Baselines
        ("PD-Base", {"kind": "pd_base"}),
        ("EWMA-PM", {"kind": "ewma_pm"}),
        ("EWMA-PM-Stale985", {"kind": "path_b", "expert_names": ("ewma_pm",), "agg_rule": "static_equal", "stale_gamma": 0.985, "explore_mode": "none"}),
        ("BiCaR-Shared", {"kind": "bicar_shared"}),
        ("BiCaR-Hier-Clip", {"kind": "bicar_hier_clip"}),
        ("EFRA-Shared", {"kind": "path_b", "expert_names": ("efra_shared",), "agg_rule": "static_equal", "explore_mode": "none"}),
        ("TrueC-PD", {"kind": "truec"}),
        # Opportunity A: Aggregation rules, combine spaces, scopes, expert pools (no exploration)
        ("Agg-Equal-Log", {"kind": "path_b", "expert_names": ("ewma_pm", "bicar_shared"), "agg_rule": "static_equal", "agg_combine": "log_space", "agg_scope": "global", "explore_mode": "none"}),
        ("Agg-Equal-Arith", {"kind": "path_b", "expert_names": ("ewma_pm", "bicar_shared"), "agg_rule": "static_equal", "agg_combine": "arith_space", "agg_scope": "global", "explore_mode": "none"}),
        ("Agg-Hedge-Global", {"kind": "path_b", "expert_names": ("ewma_pm", "bicar_shared"), "agg_rule": "hedge", "eta_w": 2.0, "agg_combine": "log_space", "agg_scope": "global", "explore_mode": "none"}),
        ("Agg-FS-a02-e2", {"kind": "path_b", "expert_names": ("ewma_pm", "bicar_shared"), "agg_rule": "fixed_share", "alpha_share": 0.02, "eta_w": 2.0, "agg_combine": "log_space", "agg_scope": "global", "explore_mode": "none"}),
        ("Agg-FS-a03-e4", {"kind": "path_b", "expert_names": ("ewma_pm", "bicar_shared"), "agg_rule": "fixed_share", "alpha_share": 0.03, "eta_w": 4.0, "agg_combine": "log_space", "agg_scope": "global", "explore_mode": "none"}),
        ("Agg-FS-PerModel", {"kind": "path_b", "expert_names": ("ewma_pm", "bicar_shared"), "agg_rule": "fixed_share", "alpha_share": 0.02, "eta_w": 2.0, "agg_combine": "log_space", "agg_scope": "per_model", "explore_mode": "none"}),
        ("Agg-DiscHedge-g97", {"kind": "path_b", "expert_names": ("ewma_pm", "bicar_shared"), "agg_rule": "discounted_hedge", "gamma_w": 0.97, "eta_w": 2.0, "agg_combine": "log_space", "agg_scope": "global", "explore_mode": "none"}),
        ("Agg-DiscHedge-3Exp", {"kind": "path_b", "expert_names": ("identity", "ewma_pm", "bicar_shared"), "agg_rule": "discounted_hedge", "gamma_w": 0.97, "eta_w": 2.0, "agg_combine": "log_space", "agg_scope": "global", "explore_mode": "none"}),
        ("Agg-FS-3Exp", {"kind": "path_b", "expert_names": ("identity", "ewma_pm", "bicar_shared"), "agg_rule": "fixed_share", "alpha_share": 0.02, "eta_w": 2.0, "agg_combine": "log_space", "agg_scope": "global", "explore_mode": "none"}),
        # Opportunity B: Exploration mechanisms on EWMA-PM & BiCaR-Shared
        ("EWMA-FixedEps02", {"kind": "path_b", "expert_names": ("ewma_pm",), "agg_rule": "static_equal", "stale_gamma": 0.985, "explore_mode": "fixed_eps", "eps": 0.02}),
        ("EWMA-Periodic40", {"kind": "path_b", "expert_names": ("ewma_pm",), "agg_rule": "static_equal", "stale_gamma": 0.985, "explore_mode": "periodic_stale", "probe_period": 40}),
        ("EWMA-BA-Explore", {"kind": "path_b", "expert_names": ("ewma_pm",), "agg_rule": "static_equal", "stale_gamma": 0.985, "explore_mode": "budget_aware_stale", "stale_threshold": 80, "min_gap": 25, "max_exp_frac": 0.03, "probe_cost_cap": 3.0}),
        ("EWMA-BA-Explore-NoDecay", {"kind": "path_b", "expert_names": ("ewma_pm",), "agg_rule": "static_equal", "stale_gamma": 1.0, "explore_mode": "budget_aware_stale", "stale_threshold": 80, "min_gap": 25, "max_exp_frac": 0.03, "probe_cost_cap": 3.0}),
        ("Shared-BA-Explore", {"kind": "path_b", "expert_names": ("bicar_shared",), "agg_rule": "static_equal", "explore_mode": "budget_aware_stale", "stale_threshold": 80, "min_gap": 25, "max_exp_frac": 0.03, "probe_cost_cap": 3.0}),
        # Combined Opportunity A + B
        ("Agg-FS-BA-Explore", {"kind": "path_b", "expert_names": ("ewma_pm", "bicar_shared"), "agg_rule": "fixed_share", "alpha_share": 0.02, "eta_w": 2.0, "stale_gamma": 0.985, "explore_mode": "budget_aware_stale", "stale_threshold": 80, "min_gap": 25, "max_exp_frac": 0.03, "probe_cost_cap": 3.0}),
        ("Agg-DiscHedge-BA-Explore", {"kind": "path_b", "expert_names": ("ewma_pm", "bicar_shared"), "agg_rule": "discounted_hedge", "gamma_w": 0.97, "eta_w": 2.0, "stale_gamma": 0.985, "explore_mode": "budget_aware_stale", "stale_threshold": 80, "min_gap": 25, "max_exp_frac": 0.03, "probe_cost_cap": 3.0}),
        ("Agg-FS-3Exp-BA-Explore", {"kind": "path_b", "expert_names": ("identity", "ewma_pm", "bicar_shared"), "agg_rule": "fixed_share", "alpha_share": 0.02, "eta_w": 2.0, "stale_gamma": 0.985, "explore_mode": "budget_aware_stale", "stale_threshold": 80, "min_gap": 25, "max_exp_frac": 0.03, "probe_cost_cap": 3.0}),
    ]


def eval_candidate_list(
    st: StreamBatch,
    X_ctx: np.ndarray,
    b: float,
    c0: int,
    s0: int,
    prior_q: np.ndarray,
    prior_c: np.ndarray,
    lam0: float,
    meta: Dict[str, object],
    candidates: List[Tuple[str, Dict[str, object]]],
    pre_post_split: int | None = None,
    cut_arm: int | None = None,
    cut_t: int | None = None,
    hike_arm: int | None = None,
    hike_t: int | None = None,
) -> List[Dict[str, object]]:
    rows = []
    for name, cfg in candidates:
        kind = cfg["kind"]
        if kind == "pd_base":
            res = run_online_policy(st, b, c0, s0, prior_q, prior_c, lam0, policy_type="pd_base", eta=0.02)
        elif kind == "ewma_pm":
            res = run_calibration_baseline(st, b, c0, prior_c, lam0, mode="ewma_pm", pacer="pd_base", eta=0.02, gamma_pm=0.95, reg_pm=2.0)
        elif kind == "bicar_shared":
            res = run_bicar_policy(st, X_ctx, b, c0, prior_c, lam0, pacer="pd_base", eta=0.02, mode="shared")
        elif kind == "bicar_hier_clip":
            res = run_calibration_baseline(st, b, c0, prior_c, lam0, mode="bicar_hier_clipped", X_ctx=X_ctx, pacer="pd_base", eta=0.02)
        elif kind == "truec":
            res = run_online_policy(st, b, c0, s0, prior_q, prior_c, lam0, policy_type="pd_base", eta=0.02, use_realized_cost_leakage=True)
        elif kind == "path_b":
            kw = {k: v for k, v in cfg.items() if k != "kind"}
            res = run_path_b_policy(st, X_ctx, b, c0, prior_c, lam0, pacer="pd_base", eta=0.02, seed=int(st.seed), **kw)
        else:
            raise ValueError(kind)

        row = dict(meta)
        row.update({
            "method": name,
            "mean_quality": float(res["mean_quality"]),
            "id_quality": float(res["id_quality"]),
            "ood_quality": float(res["ood_quality"]),
            "mean_cost": float(res["mean_cost"]),
            "budget_ratio": float(res["budget_ratio"]),
            "budget_violation_pct": float(res["budget_violation_pct"]),
            "log_cost_mae_cal": float(res.get("log_cost_mae_cal_post_warmup", np.nan)),
            "n_probes": int(res.get("n_probes", 0)),
            "probe_cost_frac_B": float(res.get("probe_cost_frac_B", 0.0)),
            "probe_q_loss_avg": float(res.get("probe_q_loss_avg", 0.0)),
        })
        if pre_post_split is not None:
            qr = np.asarray(res["q_realized"], dtype=np.float64)
            row["pre_quality"] = float(qr[:pre_post_split].mean())
            row["post_quality"] = float(qr[pre_post_split:].mean())
        else:
            row["pre_quality"] = np.nan
            row["post_quality"] = float(res["mean_quality"])
        chosen = np.asarray(res["chosen"], dtype=np.int64)
        row["cut_discovery_delay"] = float(price_cut_discovery_delay(chosen, cut_arm, cut_t)) if (cut_arm is not None and cut_t is not None) else np.nan
        row["hike_recovery_steps"] = float(shock_recovery_steps(chosen, hike_arm, hike_t)) if (hike_arm is not None and hike_t is not None) else np.nan
        rows.append(row)
    return rows


def main() -> None:
    t0 = time.perf_counter()
    print("=== PATH B DEV TOURNAMENT (Strictly Dev Split 101 of SPROUT & RouterBench) ===", flush=True)
    ds_sp, sp_in, sp_out, sp_pin, sp_pout = load_sprout_with_tokens()
    ds_rb = load_routerbench(variant="0shot")
    cands = get_dev_candidates()
    all_rows: List[Dict[str, object]] = []
    T = 1200
    t_shock = T // 3

    # 1. LODO & Controls on dev split 101
    lodo_specs = [
        (ds_rb, "MBPP", ("ridge_dense", "hgb"), ("mixed_uniform", "ood_mid_burst")),
        (ds_rb, "Chinese-Eval", ("ridge_dense", "hgb"), ("mixed_uniform",)),
        (ds_sp, "RAGBench", ("ridge_dense", "hgb"), ("mixed_uniform",)),
        (ds_sp, "MMLU-Pro", ("ridge_dense",), ("mixed_uniform",)),
    ]
    for ds, dom, bbs, scheds in lodo_specs:
        fold = prepare_fold_multi_backbone(ds, dom, 101, backbones=bbs)
        pc, c0, s0, pq = fold["prior_c"], fold["c0"], fold["s0"], fold["prior_q"]
        for bb in bbs:
            pr = fold["preds_by_bb"][bb]
            b = float(pc[c0] + 0.20 * (pc[s0] - pc[c0]))
            lam0 = calibrate_static_lambda(pr["Qh_va"], pr["Ch_va"], fold["C_va"], b, c0)
            for sched in scheds:
                for seed in range(3):
                    st, X_ctx = build_lodo_stream_for_bb(fold, bb, T=T, pi_ood=0.40, schedule=sched, seed=seed)
                    meta = {"family": "LODO", "scenario": f"{ds.name}:{dom}|{sched}", "backbone": bb, "seed": seed}
                    all_rows.extend(eval_candidate_list(st, X_ctx, b, c0, s0, pq, pc, lam0, meta, cands))
        # Also Pure ID stationary control on first fold of each dataset
        if dom in ("MBPP", "RAGBench"):
            pr = fold["preds_by_bb"]["ridge_dense"]
            b = float(pc[c0] + 0.20 * (pc[s0] - pc[c0]))
            lam0 = calibrate_static_lambda(pr["Qh_va"], pr["Ch_va"], fold["C_va"], b, c0)
            for seed in range(3):
                st_id, X_id = build_id_stream_for_bb(fold, "ridge_dense", T=T, seed=seed + 50)
                meta = {"family": "Stationary_ID", "scenario": f"{ds.name}:PureID", "backbone": "ridge_dense", "seed": seed}
                all_rows.extend(eval_candidate_list(st_id, X_id, b, c0, s0, pq, pc, lam0, meta, cands))

    # 2. Price hikes, cuts, alternating, combined shifts on SPROUT token tables & RB:MBPP
    sp_fold = prepare_fold_multi_backbone(ds_sp, "RAGBench", 101, backbones=("ridge_dense",), in_tok=sp_in, out_tok=sp_out)
    pc, c0, s0, pq = sp_fold["prior_c"], sp_fold["c0"], sp_fold["s0"], sp_fold["prior_q"]
    pr = sp_fold["preds_by_bb"]["ridge_dense"]
    b = float(pc[c0] + 0.20 * (pc[s0] - pc[c0]))
    lam0 = calibrate_static_lambda(pr["Qh_va"], pr["Ch_va"], sp_fold["C_va"], b, c0)

    m_4omini = ds_sp.model_names.index("openai-gpt-4o-mini")
    m_o3 = ds_sp.model_names.index("openai-o3-mini")
    m_4o = ds_sp.model_names.index("openai-gpt-4o")
    m_claude = ds_sp.model_names.index("aws-claude-3-5-sonnet-v1")
    m_llama = ds_sp.model_names.index("wxai-llama-3-3-70b-instruct")

    price_regimes = [
        ("SP_5x_gpt4omini", "Price_Hike", m_4omini, t_shock, None, None),
        ("SP_asym_o3mini", "Price_Hike", m_o3, t_shock, None, None),
        ("SP_cut03_gpt4o", "Price_Cut", None, None, m_4o, t_shock),
        ("SP_cut02_rare_claude35", "Price_Cut", None, None, m_claude, t_shock),
        ("SP_multi_prov_rev", "Price_Cut", m_4omini, t_shock, m_claude, t_shock),
        ("SP_gradual_1to5x", "Price_Hike", m_4omini, 200, None, None),
        ("SP_alternating", "Alternating_Shock", m_llama, 900, m_4omini, 600),
    ]
    for seed in range(4):
        st_base, X_ctx = build_id_stream_for_bb(sp_fold, "ridge_dense", T=T, seed=seed + 100)
        idx = st_base.indices
        in_t, out_t = sp_fold["in_tok_id"][idx], sp_fold["out_tok_id"][idx]
        for rname, fam, h_arm, h_t, c_arm, c_t in price_regimes:
            p_in_t = np.tile(sp_pin, (T, 1))
            p_out_t = np.tile(sp_pout, (T, 1))
            if rname == "SP_5x_gpt4omini":
                p_in_t[t_shock:, m_4omini] *= 5.0
                p_out_t[t_shock:, m_4omini] *= 5.0
            elif rname == "SP_asym_o3mini":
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
            elif rname == "SP_gradual_1to5x":
                ramp = 1.0 + 4.0 * np.clip((np.arange(T) - 200) / 800.0, 0.0, 1.0)
                p_in_t[:, m_4omini] *= ramp
                p_out_t[:, m_4omini] *= ramp
            elif rname == "SP_alternating":
                p_in_t[300:600, m_4omini] *= 5.0
                p_out_t[300:600, m_4omini] *= 5.0
                p_in_t[600:, m_4omini] *= 0.30
                p_out_t[600:, m_4omini] *= 0.30
                p_in_t[900:, m_llama] *= 5.0
                p_out_t[900:, m_llama] *= 5.0
            C_cf = (in_t * p_in_t + out_t * p_out_t) / 1_000_000.0
            st_cf = StreamBatch(
                idx, np.arange(T) >= (300 if rname == "SP_alternating" else t_shock),
                st_base.Q_true, C_cf, st_base.Q_hat, st_base.C_hat, st_base.z_ood, st_base.ens_std,
                rname, 0.67, st_base.seed,
            )
            split_t = 300 if rname == "SP_alternating" else t_shock
            meta = {"family": fam, "scenario": rname, "backbone": "ridge_dense", "seed": seed}
            all_rows.extend(eval_candidate_list(
                st_cf, X_ctx, b, c0, s0, pq, pc, lam0, meta, cands,
                pre_post_split=split_t, cut_arm=c_arm, cut_t=c_t, hike_arm=h_arm, hike_t=h_t,
            ))

    # 3. Combined LODO Domain Shift + Price Shock (RB:MBPP mixed + 5x Yi-34B-Chat)
    rb_fold = prepare_fold_multi_backbone(ds_rb, "MBPP", 101, backbones=("ridge_dense",))
    pc_r, c0_r, s0_r, pq_r = rb_fold["prior_c"], rb_fold["c0"], rb_fold["s0"], rb_fold["prior_q"]
    pr_r = rb_fold["preds_by_bb"]["ridge_dense"]
    b_r = float(pc_r[c0_r] + 0.20 * (pc_r[s0_r] - pc_r[c0_r]))
    lam0_r = calibrate_static_lambda(pr_r["Qh_va"], pr_r["Ch_va"], rb_fold["C_va"], b_r, c0_r)
    m_yi = ds_rb.model_names.index("zero-one-ai/Yi-34B-Chat")
    for seed in range(4):
        st_c, X_c = build_lodo_stream_for_bb(rb_fold, "ridge_dense", T=T, pi_ood=0.40, schedule="mixed_uniform", seed=seed + 200)
        C_c = st_c.C_true.copy()
        C_c[t_shock:, m_yi] *= 5.0
        st_comb = StreamBatch(st_c.indices, st_c.is_ood, st_c.Q_true, C_c, st_c.Q_hat, st_c.C_hat, st_c.z_ood, st_c.ens_std, "combined", 0.40, st_c.seed)
        meta = {"family": "Combined_Shift", "scenario": "RB_MBPP_mixed+5x_Yi34B", "backbone": "ridge_dense", "seed": seed}
        all_rows.extend(eval_candidate_list(st_comb, X_c, b_r, c0_r, s0_r, pq_r, pc_r, lam0_r, meta, cands, pre_post_split=t_shock, hike_arm=m_yi, hike_t=t_shock))

    df = pd.DataFrame(all_rows)
    df.to_csv(OUT_DIR / "dev_tournament.csv", index=False)
    print(f"[DEV] Saved {len(df)} rows in {time.perf_counter()-t0:.1f}s", flush=True)

    # Print quick family summary vs PD-Base
    piv = df.pivot_table(index=["family", "backbone"], columns="method", values="post_quality")
    ref = piv["PD-Base"]
    summary_pp = piv.sub(ref, axis=0) * 100.0
    print("\n=== DEV POST-QUALITY DELTA VS PD-BASE (pp) ===")
    print(summary_pp.round(3).T.to_string())


if __name__ == "__main__":
    main()
