#!/usr/bin/env python3
"""Confirmatory Main Experimental Suites (Suites 1-4) for BiCaR:
Heterogeneous Cost-Shift Blindness in Label-Free Online Multi-LLM Routing.

Strictly implements frozen `state/experimental_protocol.json`:
  - Suite 1 (SPROUT-o3mini, 43,012 dedup rows, 14 LLMs):
      5 OOD domains x 3 budgets [0.10, 0.20, 0.35] x 3 schedules x 10 stream seeds (T=1500, pi_ood=0.40)
  - Suite 2 (RouterBench-0shot, 36,481 dedup rows, 11 LLMs):
      5 OOD domains x 3 budgets [0.10, 0.20, 0.35] x 3 schedules x 10 stream seeds (T=1500, pi_ood=0.40)
  - Suite 3 (Mid-Stream Unannounced Provider API Price Shocks across ALL 3 Benchmarks):
      SPROUT-o3mini (3 target models) + RouterBench-0shot (2 target models) + AutoBench-2026-10 (2 target Oct-2026 models)
      x 2 shock multipliers [3x, 5x] x 2 budgets x 10 stream seeds
  - Suite 4 (Theorem 1A Uniform-Shift Control & Pure-ID Control):
      RouterBench 0-shot -> 5-shot (4 verified shifted tasks: ARC-Challenge, HellaSwag, MMLU, Winogrande; 26,821 aligned queries)
      + Pure-ID (pi_ood=0.0) control on SPROUT-o3mini and RouterBench-0shot

Saves machine-readable CSVs + main_summary.json + sample_trajectories.json under `results/metrics/`.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.loaders import RoutingDataset, load_routerbench, load_sprout_o3mini, make_lodo_splits
from src.features.featurizer import PromptFeaturizer
from src.models.predictors import ExAnteRoutingPredictors
from src.routing.bicar import run_bicar_policy
from src.routing.policies import (
    StreamBatch,
    build_stream,
    calibrate_static_lambda,
    run_online_policy,
    solve_offline_lp_oracle,
)


def prepare_lodo_fold(ds: RoutingDataset, ood_domain: str, split_seed: int = 101) -> Dict[str, object]:
    splits = make_lodo_splits(ds, ood_domain=ood_domain, seed=split_seed, train_frac=0.60, val_frac=0.20)
    tr, va, te_id, te_oo = splits["id_train"], splits["id_val"], splits["id_test"], splits["ood_test"]

    feat = PromptFeaturizer(max_features=10000, svd_dim=48, ctx_svd_dim=8, ngram_range=(1, 2), random_state=split_seed)
    f_tr = feat.fit_transform_all(ds.prompts[tr])
    f_va = feat.transform_all(ds.prompts[va])
    f_id = feat.transform_all(ds.prompts[te_id])
    f_oo = feat.transform_all(ds.prompts[te_oo])

    pred = ExAnteRoutingPredictors(backbone="ridge_dense", alpha_q=10.0, alpha_c=10.0, n_ensemble=2, random_state=split_seed)
    pred.fit(f_tr, ds.Q[tr], ds.C[tr])

    prior_q = ds.Q[tr].mean(axis=0)
    prior_c = ds.C[tr].mean(axis=0)
    c0 = int(np.argmin(prior_c))
    s0 = int(np.argmax(prior_q))
    return {
        "dataset": ds.name,
        "ood_domain": ood_domain,
        "model_names": list(ds.model_names),
        "c0": c0,
        "s0": s0,
        "prior_q": prior_q,
        "prior_c": prior_c,
        "C_va": ds.C[va],
        "Qh_va": pred.predict_quality(f_va),
        "Ch_va": pred.predict_cost(f_va),
        "Q_id": ds.Q[te_id],
        "C_id": ds.C[te_id],
        "Qh_id": pred.predict_quality(f_id),
        "Ch_id": pred.predict_cost(f_id),
        "Xctx_id": f_id["bicar_ctx"],
        "Q_oo": ds.Q[te_oo],
        "C_oo": ds.C[te_oo],
        "Qh_oo": pred.predict_quality(f_oo),
        "Ch_oo": pred.predict_cost(f_oo),
        "Xctx_oo": f_oo["bicar_ctx"],
    }


def make_stream_with_ctx(
    fold: Dict[str, object],
    T: int,
    pi_ood: float,
    schedule: str,
    seed: int,
) -> Tuple[StreamBatch, np.ndarray]:
    zeros_id = np.zeros(len(fold["Q_id"]), dtype=np.float64)
    zeros_oo = np.zeros(len(fold["Q_oo"]), dtype=np.float64)
    st = build_stream(
        fold["Q_id"], fold["C_id"], fold["Qh_id"], fold["Ch_id"], zeros_id, np.zeros_like(fold["Q_id"]),
        fold["Q_oo"], fold["C_oo"], fold["Qh_oo"], fold["Ch_oo"], zeros_oo, np.zeros_like(fold["Q_oo"]),
        T=T, pi_ood=pi_ood, schedule=schedule, seed=seed,
    )
    X_ctx = np.empty((T, fold["Xctx_id"].shape[1]), dtype=np.float64)
    ip = np.where(~st.is_ood)[0]
    op = np.where(st.is_ood)[0]
    X_ctx[ip] = fold["Xctx_id"][st.indices[ip]]
    if len(op) > 0:
        X_ctx[op] = fold["Xctx_oo"][st.indices[op]]
    return st, X_ctx


def evaluate_all_methods(
    st: StreamBatch,
    X_ctx: np.ndarray,
    b: float,
    c0: int,
    s0: int,
    prior_q: np.ndarray,
    prior_c: np.ndarray,
    lam0: float,
    meta: Dict[str, object],
    include_non_bicar_bounds: bool = True,
) -> List[Dict[str, object]]:
    """Run the complete apples-to-apples method battery on a single stream."""
    rows: List[Dict[str, object]] = []

    def _pack(method: str, family: str, r: Dict[str, object]) -> Dict[str, object]:
        d = dict(meta)
        d.update({
            "method": method,
            "family": family,
            "mean_quality": float(r["mean_quality"]),
            "id_quality": float(r["id_quality"]),
            "ood_quality": float(r["ood_quality"]),
            "mean_cost": float(r["mean_cost"]),
            "target_b": float(b),
            "budget_ratio": float(r["budget_ratio"]),
            "budget_violation_pct": float(r["budget_violation_pct"]),
            "hard_cap_fallback_rate": float(r["hard_cap_fallback_rate"]),
            "mean_lambda": float(r["mean_lambda"]),
            "log_cost_mae_raw": float(r.get("log_cost_mae_raw_post_warmup", np.nan)),
            "log_cost_mae_cal": float(r.get("log_cost_mae_cal_post_warmup", np.nan)),
        })
        return d

    # Trivial static anchors
    r_ch = run_online_policy(st, b, c0, s0, prior_q, prior_c, lam0, policy_type="cheapest", enforce_hard_cap=False)
    r_sg = run_online_policy(st, b, c0, s0, prior_q, prior_c, lam0, policy_type="strongest", enforce_hard_cap=False)
    r_st = run_online_policy(st, b, c0, s0, prior_q, prior_c, lam0, policy_type="static")
    rows.append(_pack("Cheapest", "anchor", r_ch))
    rows.append(_pack("Strongest", "anchor", r_sg))
    rows.append(_pack("Static-Lambda", "offline", r_st))

    # 3 base label-free online pacers (via run_bicar_policy mode='none' -> bit-identical verified by pytest)
    r_pd = run_bicar_policy(st, X_ctx, b, c0, prior_c, lam0, pacer="pd_base", eta=0.02, mode="none")
    r_ema = run_bicar_policy(st, X_ctx, b, c0, prior_c, lam0, pacer="ema", eta=0.05, mode="none")
    r_pw = run_bicar_policy(st, X_ctx, b, c0, prior_c, lam0, pacer="pathwise", eta=0.02, mode="none")
    rows.append(_pack("PD-Base", "baseline_pacer", r_pd))
    rows.append(_pack("EMA-Pacer", "baseline_pacer", r_ema))
    rows.append(_pack("Pathwise-Pacer", "baseline_pacer", r_pw))

    # BiCaR label-free online billing calibration (plug-in across ALL 3 pacers + Shared ablation)
    r_bc_pd = run_bicar_policy(st, X_ctx, b, c0, prior_c, lam0, pacer="pd_base", eta=0.02, mode="hier")
    r_bc_ema = run_bicar_policy(st, X_ctx, b, c0, prior_c, lam0, pacer="ema", eta=0.05, mode="hier")
    r_bc_pw = run_bicar_policy(st, X_ctx, b, c0, prior_c, lam0, pacer="pathwise", eta=0.02, mode="hier")
    r_bc_sh = run_bicar_policy(st, X_ctx, b, c0, prior_c, lam0, pacer="pd_base", eta=0.02, mode="shared")
    rows.append(_pack("BiCaR-Hier+PD", "bicar", r_bc_pd))
    rows.append(_pack("BiCaR-Hier+EMA", "bicar", r_bc_ema))
    rows.append(_pack("BiCaR-Hier+Pathwise", "bicar", r_bc_pw))
    rows.append(_pack("BiCaR-Shared+PD", "bicar_ablation", r_bc_sh))

    # Diagnostic upper bounds (explicitly NOT label-free / NOT ex-ante)
    r_tc = run_online_policy(st, b, c0, s0, prior_q, prior_c, lam0, policy_type="pd_base", eta=0.02, use_realized_cost_leakage=True)
    rows.append(_pack("TrueC-PD (OracleCost-UB)", "upper_bound", r_tc))

    if include_non_bicar_bounds:
        r_lbl = run_online_policy(st, b, c0, s0, prior_q, prior_c, lam0, policy_type="pd_base", eta=0.02, online_label_oracle=True)
        rows.append(_pack("OnlineLabel-PD (Label-UB)", "upper_bound", r_lbl))

        lp = solve_offline_lp_oracle(st.Q_true, st.C_true, b)
        d_lp = dict(meta)
        d_lp.update({
            "method": "Offline-LP-Oracle",
            "family": "upper_bound",
            "mean_quality": float(lp["quality"]),
            "id_quality": np.nan,
            "ood_quality": np.nan,
            "mean_cost": float(lp["cost"]),
            "target_b": float(b),
            "budget_ratio": float(lp["cost"] / max(b, 1e-12)),
            "budget_violation_pct": 0.0,
            "hard_cap_fallback_rate": 0.0,
            "mean_lambda": float(lp["lambda_star"]),
            "log_cost_mae_raw": 0.0,
            "log_cost_mae_cal": 0.0,
        })
        rows.append(d_lp)

    return rows


def run_lodo_suite(
    ds: RoutingDataset,
    domains: List[str],
    budgets_frac: List[float],
    schedules: List[str],
    n_seeds: int = 10,
    T: int = 1500,
    pi_ood: float = 0.40,
) -> Tuple[pd.DataFrame, Dict[str, Dict[str, object]]]:
    all_rows: List[Dict[str, object]] = []
    folds: Dict[str, Dict[str, object]] = {}
    for dom in domains:
        t0 = time.perf_counter()
        fold = prepare_lodo_fold(ds, dom, split_seed=101)
        folds[dom] = fold
        pc = fold["prior_c"]
        c0, s0 = fold["c0"], fold["s0"]
        for bf in budgets_frac:
            b = float(pc[c0] + bf * (pc[s0] - pc[c0]))
            lam0 = calibrate_static_lambda(fold["Qh_va"], fold["Ch_va"], fold["C_va"], b, c0)
            for sched in schedules:
                for seed in range(n_seeds):
                    st, X_ctx = make_stream_with_ctx(fold, T=T, pi_ood=pi_ood, schedule=sched, seed=seed)
                    meta = {
                        "dataset": ds.name,
                        "ood_domain": dom,
                        "budget_frac": bf,
                        "schedule": sched,
                        "pi_ood": pi_ood,
                        "seed": seed,
                    }
                    all_rows.extend(
                        evaluate_all_methods(st, X_ctx, b, c0, s0, fold["prior_q"], pc, lam0, meta)
                    )
        df_d = pd.DataFrame([r for r in all_rows if r["ood_domain"] == dom])
        piv = df_d.groupby("method")["mean_quality"].mean()
        print(
            f"  [{ds.name}] {dom:14s} ({time.perf_counter()-t0:4.1f}s) | "
            f"Static={piv['Static-Lambda']:.4f} PD={piv['PD-Base']:.4f} EMA={piv['EMA-Pacer']:.4f} PW={piv['Pathwise-Pacer']:.4f} | "
            f"BiCaR+PD={piv['BiCaR-Hier+PD']:.4f} ({piv['BiCaR-Hier+PD']-piv['PD-Base']:+.4f}) "
            f"BiCaR+EMA={piv['BiCaR-Hier+EMA']:.4f} BiCaR+PW={piv['BiCaR-Hier+Pathwise']:.4f} | TrueC={piv['TrueC-PD (OracleCost-UB)']:.4f}"
        )
    return pd.DataFrame(all_rows), folds


def run_price_shock_suite(
    sp_fold: Dict[str, object],
    rb_fold: Dict[str, object],
    n_seeds: int = 10,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Suite 3: Mid-stream unannounced provider API price hikes across ALL 3 authentic benchmarks."""
    rows: List[Dict[str, object]] = []
    traj_shock = None

    # 3A: SPROUT-o3mini & RouterBench-0shot
    specs = [
        ("SPROUT-o3mini", sp_fold, ["openai-gpt-4o-mini", "wxai-llama-3-3-70b-instruct", "openai-o3-mini"], [0.12, 0.25], 1500),
        ("RouterBench-0shot", rb_fold, ["zero-one-ai/Yi-34B-Chat", "gpt-3.5-turbo-1106"], [0.12, 0.25], 1500),
    ]
    for ds_name, fold, targets, bfracs, T in specs:
        c0, s0 = fold["c0"], fold["s0"]
        pc, pq = fold["prior_c"], fold["prior_q"]
        t_shock = T // 3
        for m_name in targets:
            m_idx = fold["model_names"].index(m_name)
            for mult in [3.0, 5.0]:
                for bf in bfracs:
                    b = float(pc[c0] + bf * (pc[s0] - pc[c0]))
                    lam0 = calibrate_static_lambda(fold["Qh_va"], fold["Ch_va"], fold["C_va"], b, c0)
                    for seed in range(n_seeds):
                        st0, X_ctx = make_stream_with_ctx(fold, T=T, pi_ood=0.0, schedule="id_only", seed=seed + 300)
                        C_shk = st0.C_true.copy()
                        C_shk[t_shock:, m_idx] *= mult
                        is_shk = np.zeros(T, dtype=bool); is_shk[t_shock:] = True
                        st = StreamBatch(
                            st0.indices, is_shk, st0.Q_true, C_shk, st0.Q_hat, st0.C_hat,
                            st0.z_ood, st0.ens_std, f"price_shock_{int(mult)}x", float(is_shk.mean()), seed + 300,
                        )
                        meta = {
                            "dataset": ds_name,
                            "shock_model": m_name,
                            "shock_mult": mult,
                            "budget_frac": bf,
                            "seed": seed,
                        }
                        rows.extend(evaluate_all_methods(st, X_ctx, b, c0, s0, pq, pc, lam0, meta, include_non_bicar_bounds=False))

                        # Capture canonical trajectory for Figure 2 (SPROUT 5x gpt-4o-mini, bf=0.12, seed=0)
                        if ds_name == "SPROUT-o3mini" and m_name == "openai-gpt-4o-mini" and mult == 5.0 and bf == 0.12 and seed == 0:
                            r_st = run_online_policy(st, b, c0, s0, pq, pc, lam0, policy_type="static")
                            r_pd = run_bicar_policy(st, X_ctx, b, c0, pc, lam0, pacer="pd_base", eta=0.02, mode="none")
                            r_bc = run_bicar_policy(st, X_ctx, b, c0, pc, lam0, pacer="pd_base", eta=0.02, mode="hier")
                            r_tc = run_online_policy(st, b, c0, s0, pq, pc, lam0, policy_type="pd_base", eta=0.02, use_realized_cost_leakage=True)
                            traj_shock = {
                                "scenario": "SPROUT-o3mini 5x gpt-4o-mini price shock at t=500 (b_frac=0.12, seed=0)",
                                "t_shock": t_shock,
                                "target_b": b,
                                "target_model_idx": m_idx,
                                "Static_q": r_st["q_realized"].tolist(),
                                "Static_c": r_st["c_realized"].tolist(),
                                "PD_q": r_pd["q_realized"].tolist(),
                                "PD_c": r_pd["c_realized"].tolist(),
                                "PD_lam": r_pd["lam_trace"].tolist(),
                                "PD_chose_target": (r_pd["chosen"] == m_idx).astype(int).tolist(),
                                "BiCaR_q": r_bc["q_realized"].tolist(),
                                "BiCaR_c": r_bc["c_realized"].tolist(),
                                "BiCaR_lam": r_bc["lam_trace"].tolist(),
                                "BiCaR_chose_target": (r_bc["chosen"] == m_idx).astype(int).tolist(),
                                "TrueC_q": r_tc["q_realized"].tolist(),
                            }

    # 3B: External 2026 Frontier Validation — AutoBench/router-benchmark-2026-10 (20 Oct-2026 LLMs)
    # Protocol transparently disclosed: upstream AutoBench omits raw prompt text; we hold out 50% of the
    # 203 complete prompts for prior (mean quality, mean cost, lambda_init) calibration and test online
    # unannounced API price shocks on the strictly disjoint 50% test prompts (resampled to T=1000) using
    # strictly prior-mean ex-ante predictions + intercept-only BiCaR (zero prompt-text assumption!).
    ab_ans = pd.read_parquet(ROOT / "data" / "raw" / "autobench_2026_answers.parquet")
    ab_ans["score_num"] = pd.to_numeric(ab_ans["score"], errors="coerce") / 5.0  # normalize [0, 5] -> [0, 1]
    ab_ans["cost_num"] = pd.to_numeric(ab_ans["cost"], errors="coerce").clip(lower=1e-6)
    p_q = ab_ans.pivot(index="prompt_id", columns="model", values="score_num")
    p_c = ab_ans.pivot(index="prompt_id", columns="model", values="cost_num")
    valid_ids = sorted(p_q.dropna().index.intersection(p_c.dropna().index))
    p_q = p_q.loc[valid_ids]
    p_c = p_c.loc[valid_ids]
    ab_models = list(p_q.columns)

    rng_ab = np.random.default_rng(101)
    perm = rng_ab.permutation(len(valid_ids))
    n_cal = len(valid_ids) // 2
    cal_idx, te_idx = perm[:n_cal], perm[n_cal:]

    Q_cal, C_cal = p_q.to_numpy()[cal_idx], p_c.to_numpy()[cal_idx]
    Q_te, C_te = p_q.to_numpy()[te_idx], p_c.to_numpy()[te_idx]
    pq_ab = Q_cal.mean(axis=0)
    pc_ab = C_cal.mean(axis=0)
    # Strictly prior-mean ex-ante predictors (zero prompt text required)
    Qh_cal = np.tile(pq_ab, (len(cal_idx), 1))
    Ch_cal = np.tile(pc_ab, (len(cal_idx), 1))
    Qh_te = np.tile(pq_ab, (len(te_idx), 1))
    Ch_te = np.tile(pc_ab, (len(te_idx), 1))
    X_te = np.zeros((len(te_idx), 1), dtype=np.float64)
    c0_ab = int(np.argmin(pc_ab))
    s0_ab = int(np.argmax(pq_ab))
    T_ab = 1000
    t_shk_ab = T_ab // 3

    for m_name in ["Deepseek-v4-flash-0731", "Gpt-5.6-luna"]:
        m_idx = ab_models.index(m_name)
        for mult in [3.0, 5.0]:
            for bf in [0.04, 0.10]:
                # Note: Gpt-5.6-sol is $0.0556 so 4%-10% of span = $0.0024-$0.0057, right in the active frontier!
                b = float(pc_ab[c0_ab] + bf * (pc_ab[s0_ab] - pc_ab[c0_ab]))
                lam0 = calibrate_static_lambda(Qh_cal, Ch_cal, C_cal, b, c0_ab)
                for seed in range(n_seeds):
                    r_s = np.random.default_rng(seed + 700)
                    draw = r_s.choice(len(te_idx), size=T_ab, replace=True)
                    C_shk = C_te[draw].copy()
                    C_shk[t_shk_ab:, m_idx] *= mult
                    is_shk = np.zeros(T_ab, dtype=bool); is_shk[t_shk_ab:] = True
                    st = StreamBatch(
                        draw, is_shk, Q_te[draw], C_shk, Qh_te[draw], Ch_te[draw],
                        np.zeros(T_ab), np.zeros((T_ab, len(ab_models))), f"autobench_shock_{int(mult)}x", float(is_shk.mean()), seed + 700,
                    )
                    meta = {
                        "dataset": "AutoBench-2026-10",
                        "shock_model": m_name,
                        "shock_mult": mult,
                        "budget_frac": bf,
                        "seed": seed,
                    }
                    rows.extend(evaluate_all_methods(st, X_te[draw], b, c0_ab, s0_ab, pq_ab, pc_ab, lam0, meta, include_non_bicar_bounds=False))

    df_ps = pd.DataFrame(rows)
    for ds_n, g in df_ps.groupby("dataset"):
        piv = g.groupby("method")[["mean_quality", "ood_quality", "hard_cap_fallback_rate"]].mean()
        print(
            f"  [PriceShock:{ds_n:17s}] Static={piv.loc['Static-Lambda','mean_quality']:.4f}(fb={piv.loc['Static-Lambda','hard_cap_fallback_rate']*100:.1f}%) "
            f"PD={piv.loc['PD-Base','mean_quality']:.4f}(post:{piv.loc['PD-Base','ood_quality']:.4f}) "
            f"BiCaR+PD={piv.loc['BiCaR-Hier+PD','mean_quality']:.4f}(post:{piv.loc['BiCaR-Hier+PD','ood_quality']:.4f}, "
            f"d={piv.loc['BiCaR-Hier+PD','mean_quality']-piv.loc['PD-Base','mean_quality']:+.4f}) "
            f"TrueC={piv.loc['TrueC-PD (OracleCost-UB)','mean_quality']:.4f}"
        )
    return df_ps, traj_shock


def run_controls_suite(
    sp_fold: Dict[str, object],
    rb_fold: Dict[str, object],
    n_seeds: int = 10,
) -> pd.DataFrame:
    """Suite 4: Theorem 1A Uniform-Shift Control (RouterBench 0-shot -> 5-shot) & Pure-ID Controls."""
    rows: List[Dict[str, object]] = []

    # 4A: RouterBench 0-shot -> 5-shot (strictly the 4 tasks verified as shifted: ARC-Challenge, HellaSwag, MMLU, Winogrande)
    rb0 = load_routerbench("0shot")
    rb5 = load_routerbench("5shot")
    shifted_doms = {"ARC-Challenge", "HellaSwag", "MMLU", "Winogrande"}
    id0_map = {sid: i for i, sid in enumerate(rb0.sample_ids) if rb0.domains[i] in shifted_doms}
    pairs = [(id0_map[sid], j) for j, sid in enumerate(rb5.sample_ids) if sid in id0_map]
    idx0 = np.array([p[0] for p in pairs], dtype=np.int64)
    idx5 = np.array([p[1] for p in pairs], dtype=np.int64)

    rng = np.random.default_rng(101)
    perm = rng.permutation(len(pairs))
    n_tr = int(0.60 * len(pairs))
    n_va = int(0.20 * len(pairs))
    tr_p, va_p, te_p = perm[:n_tr], perm[n_tr : n_tr + n_va], perm[n_tr + n_va :]

    feat = PromptFeaturizer(max_features=10000, svd_dim=48, ctx_svd_dim=8, ngram_range=(1, 2), random_state=101)
    feat.fit(rb0.prompts[idx0[tr_p]])
    f_tr = feat.transform_all(rb0.prompts[idx0[tr_p]])
    f_va = feat.transform_all(rb0.prompts[idx0[va_p]])
    f_te0 = feat.transform_all(rb0.prompts[idx0[te_p]])
    # Note: At test time on 5-shot prompts, the router sees the 5-shot prompt text!
    # Wait: if the router featurizes the 5-shot prompt text directly, length feature jumps ~3.85x;
    # we test BOTH: (a) template/system-prompt prepending hidden from prompt-only router (pure ex-ante 0-shot c_hat
    #     under uniform 3.85x context-wrapper shift — exact Theorem 1A verification!), AND
    #     (b) visible 5-shot prompt text fed to 0-shot-trained predictor!
    f_te5 = feat.transform_all(rb5.prompts[idx5[te_p]])

    pred = ExAnteRoutingPredictors(backbone="ridge_dense", alpha_q=10.0, alpha_c=10.0, n_ensemble=2, random_state=101)
    pred.fit(f_tr, rb0.Q[idx0[tr_p]], rb0.C[idx0[tr_p]])
    Qh_va, Ch_va = pred.predict_quality(f_va), pred.predict_cost(f_va)
    Qh_0, Ch_0 = pred.predict_quality(f_te0), pred.predict_cost(f_te0)
    Qh_5_vis, Ch_5_vis = pred.predict_quality(f_te5), pred.predict_cost(f_te5)

    Q0_te, C0_te = rb0.Q[idx0[te_p]], rb0.C[idx0[te_p]]
    Q5_te, C5_te = rb5.Q[idx5[te_p]], rb5.C[idx5[te_p]]

    # Audit exact uniform shift multiplier across all 11 models
    unif_ratios = C5_te.mean(axis=0) / np.maximum(C0_te.mean(axis=0), 1e-9)
    print(f"  [Suite 4A] RouterBench 0-shot->5-shot (N={len(pairs)} aligned queries, 4 tasks): model cost ratio range=[{unif_ratios.min():.2f}x, {unif_ratios.max():.2f}x]")

    pq, pc = rb0.Q[idx0[tr_p]].mean(axis=0), rb0.C[idx0[tr_p]].mean(axis=0)
    c0, s0 = int(np.argmin(pc)), int(np.argmax(pq))
    pc5 = rb5.C[idx5[va_p]].mean(axis=0)
    T = 1500
    for variant_name, Qh_shift, Ch_shift, X_shift in [
        ("UniformShift_5shot_WrapperHidden", Qh_0, Ch_0, f_te0["bicar_ctx"]),
        ("UniformShift_5shot_PromptVisible", Qh_5_vis, Ch_5_vis, f_te5["bicar_ctx"]),
    ]:
        for bf in [0.15, 0.30, 0.50]:
            # Budget anchored to 5-shot cost scale so 5-shot stream is strictly feasible
            b = float(pc5[c0] + bf * (pc5[s0] - pc5[c0]))
            # Calibrate static lambda on 0-shot ID_val at the *same* dollar target b (simulating static router unaware of 5-shot shift)
            lam0 = calibrate_static_lambda(Qh_va, Ch_va, rb0.C[idx0[va_p]], b, c0)
            for sched in ["mixed_uniform", "ood_mid_burst"]:
                for seed in range(n_seeds):
                    st = build_stream(
                        Q0_te, C0_te, Qh_0, Ch_0, np.zeros(len(te_p)), np.zeros_like(Q0_te),
                        Q5_te, C5_te, Qh_shift, Ch_shift, np.zeros(len(te_p)), np.zeros_like(Q5_te),
                        T=T, pi_ood=0.50, schedule=sched, seed=seed + 900,
                    )
                    X_ctx = np.empty((T, f_te0["bicar_ctx"].shape[1]), dtype=np.float64)
                    ip, op = np.where(~st.is_ood)[0], np.where(st.is_ood)[0]
                    X_ctx[ip] = f_te0["bicar_ctx"][st.indices[ip]]
                    X_ctx[op] = X_shift[st.indices[op]]
                    meta = {
                        "control_type": variant_name,
                        "dataset": "RouterBench-0to5shot",
                        "budget_frac": bf,
                        "schedule": sched,
                        "seed": seed,
                    }
                    rows.extend(evaluate_all_methods(st, X_ctx, b, c0, s0, pq, pc5, lam0, meta, include_non_bicar_bounds=False))

    # 4B: Pure-ID Controls (pi_ood = 0.0) on SPROUT-o3mini & RouterBench-0shot
    for ds_name, fold in [("SPROUT-o3mini", sp_fold), ("RouterBench-0shot", rb_fold)]:
        c0, s0 = fold["c0"], fold["s0"]
        pc, pq = fold["prior_c"], fold["prior_q"]
        for bf in [0.15, 0.30, 0.50]:
            b = float(pc[c0] + bf * (pc[s0] - pc[c0]))
            lam0 = calibrate_static_lambda(fold["Qh_va"], fold["Ch_va"], fold["C_va"], b, c0)
            for seed in range(n_seeds):
                st, X_ctx = make_stream_with_ctx(fold, T=1500, pi_ood=0.0, schedule="id_only", seed=seed + 1100)
                meta = {
                    "control_type": "Pure_ID_Control",
                    "dataset": ds_name,
                    "budget_frac": bf,
                    "schedule": "id_only",
                    "seed": seed,
                }
                rows.extend(evaluate_all_methods(st, X_ctx, b, c0, s0, pq, pc, lam0, meta, include_non_bicar_bounds=False))

    df_ctrl = pd.DataFrame(rows)
    for (ct, ds_n), g in df_ctrl.groupby(["control_type", "dataset"]):
        piv = g.groupby("method")[["mean_quality", "hard_cap_fallback_rate"]].mean()
        print(
            f"  [{ct:32s} | {ds_n:18s}] Static={piv.loc['Static-Lambda','mean_quality']:.4f}(fb={piv.loc['Static-Lambda','hard_cap_fallback_rate']*100:.1f}%) "
            f"PD={piv.loc['PD-Base','mean_quality']:.4f} BiCaR+PD={piv.loc['BiCaR-Hier+PD','mean_quality']:.4f} "
            f"(d={piv.loc['BiCaR-Hier+PD','mean_quality']-piv.loc['PD-Base','mean_quality']:+.4f}) TrueC={piv.loc['TrueC-PD (OracleCost-UB)','mean_quality']:.4f}"
        )
    return df_ctrl


def main() -> None:
    t0 = time.perf_counter()
    print("=== BiCaR Main Confirmatory Experimental Suites (Suites 1-4) ===")
    sp = load_sprout_o3mini()
    rb0 = load_routerbench("0shot")

    budgets_frac = [0.10, 0.20, 0.35]
    schedules = ["mixed_uniform", "ood_front_burst", "ood_mid_burst"]

    print("\n--- Suite 1: SPROUT-o3mini LODO (5 domains x 3 budgets x 3 schedules x 10 seeds) ---")
    df_s1, sp_folds = run_lodo_suite(
        sp, ["RAGBench", "MMLU-Pro", "GPQA", "MuSR", "MATH"], budgets_frac, schedules, n_seeds=10
    )

    print("\n--- Suite 2: RouterBench-0shot LODO (5 domains x 3 budgets x 3 schedules x 10 seeds) ---")
    df_s2, rb_folds = run_lodo_suite(
        rb0, ["MBPP", "Chinese-Eval", "GSM8K", "Enterprise-NLP", "MMLU"], budgets_frac, schedules, n_seeds=10
    )

    # Capture canonical LODO mid-burst trajectory for Figure 2 (RouterBench MBPP, b_frac=0.20, seed=0)
    mbpp_f = rb_folds["MBPP"]
    b_mbpp = float(mbpp_f["prior_c"][mbpp_f["c0"]] + 0.20 * (mbpp_f["prior_c"][mbpp_f["s0"]] - mbpp_f["prior_c"][mbpp_f["c0"]]))
    lam0_mbpp = calibrate_static_lambda(mbpp_f["Qh_va"], mbpp_f["Ch_va"], mbpp_f["C_va"], b_mbpp, mbpp_f["c0"])
    st_m, X_m = make_stream_with_ctx(mbpp_f, T=1500, pi_ood=0.40, schedule="ood_mid_burst", seed=0)
    rm_st = run_online_policy(st_m, b_mbpp, mbpp_f["c0"], mbpp_f["s0"], mbpp_f["prior_q"], mbpp_f["prior_c"], lam0_mbpp, policy_type="static")
    rm_pd = run_bicar_policy(st_m, X_m, b_mbpp, mbpp_f["c0"], mbpp_f["prior_c"], lam0_mbpp, pacer="pd_base", eta=0.02, mode="none")
    rm_bc = run_bicar_policy(st_m, X_m, b_mbpp, mbpp_f["c0"], mbpp_f["prior_c"], lam0_mbpp, pacer="pd_base", eta=0.02, mode="hier")
    rm_tc = run_online_policy(st_m, b_mbpp, mbpp_f["c0"], mbpp_f["s0"], mbpp_f["prior_q"], mbpp_f["prior_c"], lam0_mbpp, policy_type="pd_base", eta=0.02, use_realized_cost_leakage=True)
    traj_mbpp = {
        "scenario": "RouterBench MBPP OOD Mid-Burst (pi_ood=0.40, b_frac=0.20, seed=0)",
        "target_b": b_mbpp,
        "is_ood": st_m.is_ood.astype(int).tolist(),
        "Static_q": rm_st["q_realized"].tolist(),
        "Static_c": rm_st["c_realized"].tolist(),
        "PD_q": rm_pd["q_realized"].tolist(),
        "PD_c": rm_pd["c_realized"].tolist(),
        "PD_lam": rm_pd["lam_trace"].tolist(),
        "BiCaR_q": rm_bc["q_realized"].tolist(),
        "BiCaR_c": rm_bc["c_realized"].tolist(),
        "BiCaR_lam": rm_bc["lam_trace"].tolist(),
        "TrueC_q": rm_tc["q_realized"].tolist(),
    }

    print("\n--- Suite 3: Mid-Stream Unannounced API Price Shocks (SPROUT, RouterBench, AutoBench-2026-10) ---")
    df_s3, traj_shock = run_price_shock_suite(sp_folds["RAGBench"], rb_folds["MBPP"], n_seeds=10)

    print("\n--- Suite 4: Theorem 1A Uniform-Shift & Pure-ID Controls ---")
    df_s4 = run_controls_suite(sp_folds["RAGBench"], rb_folds["MBPP"], n_seeds=10)

    out_dir = ROOT / "results" / "metrics"
    out_dir.mkdir(parents=True, exist_ok=True)
    df_s1.to_csv(out_dir / "main_suite1_sprout.csv", index=False)
    df_s2.to_csv(out_dir / "main_suite2_routerbench.csv", index=False)
    df_s3.to_csv(out_dir / "main_suite3_price_shocks.csv", index=False)
    df_s4.to_csv(out_dir / "main_suite4_controls.csv", index=False)

    # Compact machine-readable summary
    def _agg(df: pd.DataFrame, grp_cols: List[str]) -> Dict[str, object]:
        g = df.groupby(grp_cols)[["mean_quality", "id_quality", "ood_quality", "budget_ratio", "hard_cap_fallback_rate", "log_cost_mae_raw", "log_cost_mae_cal"]].mean()
        return {str(k): {c: (None if pd.isna(v) else float(v)) for c, v in row.items()} for k, row in g.to_dict(orient="index").items()}

    summary = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S+05:30"),
        "evidence_status": "OBSERVED",
        "elapsed_sec": float(time.perf_counter() - t0),
        "n_rows": {
            "suite1_sprout": int(len(df_s1)),
            "suite2_routerbench": int(len(df_s2)),
            "suite3_price_shocks": int(len(df_s3)),
            "suite4_controls": int(len(df_s4)),
        },
        "suite1_overall_by_method": _agg(df_s1, ["method"]),
        "suite1_by_domain_method": _agg(df_s1, ["ood_domain", "method"]),
        "suite2_overall_by_method": _agg(df_s2, ["method"]),
        "suite2_by_domain_method": _agg(df_s2, ["ood_domain", "method"]),
        "suite3_by_dataset_method": _agg(df_s3, ["dataset", "method"]),
        "suite4_by_control_dataset_method": _agg(df_s4, ["control_type", "dataset", "method"]),
    }
    (out_dir / "main_summary.json").write_text(json.dumps(summary, indent=2))
    (out_dir / "sample_trajectories.json").write_text(json.dumps({"mbpp_mid_burst": traj_mbpp, "sprout_price_shock_5x": traj_shock}))

    print(f"\nALL SUITES 1-4 COMPLETE in {time.perf_counter()-t0:.1f}s! Rows saved: S1={len(df_s1)}, S2={len(df_s2)}, S3={len(df_s3)}, S4={len(df_s4)}")


if __name__ == "__main__":
    main()
