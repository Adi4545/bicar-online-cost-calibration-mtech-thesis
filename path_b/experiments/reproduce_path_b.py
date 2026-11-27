#!/usr/bin/env python3
"""Clean-room deterministic reproduction script for Project Omega Infinity — Path B.

Re-runs 15 representative cells spanning all 9 primary evaluation suites directly
from raw parquet/CSV benchmarks and verifies exact numerical parity against the
saved CSVs in `path_b/results/`.
"""
from __future__ import annotations

import os
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import sys
import time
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
    fit_token_predictor,
    prepare_fold_multi_backbone,
)
from src.data.loaders import (
    load_autobench_contextual,
    load_fusionbench,
    load_routerbench,
    load_sprout_with_tokens,
)
from src.features.featurizer import PromptFeaturizer
from src.models.predictors import ExAnteRoutingPredictors
from src.routing.policies import StreamBatch, build_stream, calibrate_static_lambda

from path_b.experiments.run_final_evaluation import eval_methods
from path_b.src.fresh_loaders import load_fusionbench_partial_test, load_llmrouter_qa

RES_DIR = ROOT / "path_b" / "results"

NUMERIC_COLS = [
    "mean_quality",
    "id_quality",
    "ood_quality",
    "mean_cost",
    "target_b",
    "budget_ratio",
    "budget_violation_pct",
    "hard_cap_fallback_rate",
    "log_cost_mae_raw",
    "log_cost_mae_cal",
    "dollar_mae_cal",
    "n_probes",
    "probe_cost_usd",
    "probe_cost_frac_B",
    "probe_q_loss_avg",
    "pre_quality",
    "post_quality",
    "cut_discovery_delay",
    "hike_recovery_steps",
    "w_expert0_final",
    "w_expert1_final",
]


def _compare_cell(
    cell_name: str,
    repro_rows: List[Dict[str, object]],
    saved_df: pd.DataFrame,
    filter_dict: Dict[str, object],
) -> Tuple[float, int]:
    sub = saved_df.copy()
    for k, v in filter_dict.items():
        sub = sub[sub[k] == v]
    repro_df = pd.DataFrame(repro_rows)
    assert len(repro_df) > 0, f"{cell_name}: repro_df empty"
    assert len(sub) == len(repro_df), f"{cell_name}: row count mismatch saved={len(sub)} vs repro={len(repro_df)}"

    merged = pd.merge(
        repro_df,
        sub,
        on="method",
        suffixes=("_repro", "_saved"),
        how="inner",
    )
    assert len(merged) == len(repro_df), f"{cell_name}: method merge mismatch"

    max_diff = 0.0
    for col in NUMERIC_COLS:
        a = merged[f"{col}_repro"].to_numpy(dtype=np.float64)
        b = merged[f"{col}_saved"].to_numpy(dtype=np.float64)
        nan_a = np.isnan(a)
        nan_b = np.isnan(b)
        assert np.array_equal(nan_a, nan_b), f"{cell_name} col {col}: NaN mask mismatch"
        valid = ~nan_a
        if valid.any():
            d = float(np.max(np.abs(a[valid] - b[valid])))
            if d > max_diff:
                max_diff = d
    assert max_diff < 1e-12, f"{cell_name}: max|diff|={max_diff:.3e} exceeds 1e-12"
    print(f"[PARITY OK] {cell_name:56s} | rows={len(merged):2d} | max|diff|={max_diff:.3e}", flush=True)
    return max_diff, len(merged)


def main() -> None:
    t0 = time.perf_counter()
    df1 = pd.read_csv(RES_DIR / "pb1_lodo_controls_horizon.csv")
    df2 = pd.read_csv(RES_DIR / "pb2_price_and_combined.csv")
    df3 = pd.read_csv(RES_DIR / "pb3_retrospective_fb_autobench.csv")
    df4 = pd.read_csv(RES_DIR / "pb4_fresh_external.csv")
    df5 = pd.read_csv(RES_DIR / "pb5_pareto.csv")

    pb1_methods = (
        "Static-Lambda", "PD-Base", "RunningAvg-PM", "EWMA-PM", "BiCaR-Shared", "BiCaR-Hier-Clip", "EFRA-Shared",
        "Agg-Equal-Log", "Agg-FS-Global", "Agg-FS-PerModel", "EWMA-BA-Explore", "Agg-FS-PM+Explore", "TrueC-PD",
    )
    lh_methods = ("PD-Base", "BiCaR-Shared", "EFRA-Shared", "Unb-RLS", "Agg-FS-PerModel", "Agg-FS-PM+Explore", "TrueC-PD")
    tok_methods = (
        "Static-Lambda", "PD-Base", "RunningAvg-PM", "EWMA-PM", "Receipt-Scalar", "Receipt-IO",
        "BiCaR-Shared", "BiCaR-Hier-Clip", "EFRA-Shared",
        "Agg-Equal-Log", "Agg-FS-Global", "Agg-FS-PerModel", "EWMA-BA-Explore", "Agg-FS-PM+Explore", "EWMA-Periodic40", "TrueC-PD",
    )
    comb_methods = tuple(m for m in tok_methods if m not in ("Receipt-Scalar", "Receipt-IO"))
    ab_methods = ("PD-Base", "EWMA-PM", "BiCaR-Shared", "BiCaR-Hier-Clip", "Agg-FS-PerModel", "Agg-FS-PM+Explore", "TrueC-PD")
    fresh_methods = (
        "Static-Lambda", "PD-Base", "RunningAvg-PM", "EWMA-PM", "BiCaR-Shared", "BiCaR-Hier-Clip", "EFRA-Shared",
        "Agg-Equal-Log", "Agg-FS-Global", "Agg-FS-PerModel", "EWMA-BA-Explore", "Agg-FS-PM+Explore", "EWMA-Periodic40", "TrueC-PD",
    )
    tok_fresh_methods = (
        "Static-Lambda", "PD-Base", "RunningAvg-PM", "EWMA-PM", "Receipt-Scalar", "Receipt-IO",
        "BiCaR-Shared", "BiCaR-Hier-Clip", "EFRA-Shared",
        "Agg-Equal-Log", "Agg-FS-Global", "Agg-FS-PerModel", "EWMA-BA-Explore", "Agg-FS-PM+Explore", "EWMA-Periodic40", "TrueC-PD",
    )
    pareto_methods = ("PD-Base", "EWMA-PM", "BiCaR-Shared", "BiCaR-Hier-Clip", "Agg-Equal-Log", "Agg-FS-Global", "Agg-FS-PerModel", "EWMA-BA-Explore", "Agg-FS-PM+Explore", "TrueC-PD")

    overall_max_diff = 0.0
    total_rows = 0
    cell_count = 0

    def _record(name: str, rows: List[Dict[str, object]], saved: pd.DataFrame, flt: Dict[str, object]) -> None:
        nonlocal overall_max_diff, total_rows, cell_count
        d, n = _compare_cell(name, rows, saved, flt)
        overall_max_diff = max(overall_max_diff, d)
        total_rows += n
        cell_count += 1

    # Load raw datasets
    ds_sp, sp_in, sp_out, sp_pin, sp_pout = load_sprout_with_tokens()
    ds_rb = load_routerbench("0shot")

    # Cell 1: PB1_LODO SPROUT RAGBench split=202 ridge_dense bf=0.10 mixed_uniform seed=0
    sp_fold_202 = prepare_fold_multi_backbone(ds_sp, "RAGBench", 202, backbones=("ridge_dense",), in_tok=sp_in, out_tok=sp_out)
    pc, c0, s0 = sp_fold_202["prior_c"], sp_fold_202["c0"], sp_fold_202["s0"]
    b = float(pc[c0] + 0.10 * (pc[s0] - pc[c0]))
    lam0 = calibrate_static_lambda(sp_fold_202["preds_by_bb"]["ridge_dense"]["Qh_va"], sp_fold_202["preds_by_bb"]["ridge_dense"]["Ch_va"], sp_fold_202["C_va"], b, c0)
    st, X_ctx = build_lodo_stream_for_bb(sp_fold_202, "ridge_dense", T=1000, pi_ood=0.40, schedule="mixed_uniform", seed=0 + 10 * 202)
    meta = {"suite": "PB1_LODO", "dataset": ds_sp.name, "ood_domain": "RAGBench", "split_seed": 202, "backbone": "ridge_dense", "budget_frac": 0.10, "schedule": "mixed_uniform", "seed": 0, "lam0": lam0}
    _record("1. PB1_LODO|SPROUT|RAGBench|202|ridge|0.10|mixed|s0", eval_methods(st, X_ctx, b, sp_fold_202, meta, pb1_methods), df1, {k: v for k, v in meta.items() if k != "lam0"})

    # Cell 2: PB1_LODO RouterBench Chinese-Eval split=303 hgb bf=0.35 ood_mid_burst seed=1
    rb_fold_303 = prepare_fold_multi_backbone(ds_rb, "Chinese-Eval", 303, backbones=("hgb",))
    pc, c0, s0 = rb_fold_303["prior_c"], rb_fold_303["c0"], rb_fold_303["s0"]
    b = float(pc[c0] + 0.35 * (pc[s0] - pc[c0]))
    lam0 = calibrate_static_lambda(rb_fold_303["preds_by_bb"]["hgb"]["Qh_va"], rb_fold_303["preds_by_bb"]["hgb"]["Ch_va"], rb_fold_303["C_va"], b, c0)
    st, X_ctx = build_lodo_stream_for_bb(rb_fold_303, "hgb", T=1000, pi_ood=0.40, schedule="ood_mid_burst", seed=1 + 10 * 303)
    meta = {"suite": "PB1_LODO", "dataset": ds_rb.name, "ood_domain": "Chinese-Eval", "split_seed": 303, "backbone": "hgb", "budget_frac": 0.35, "schedule": "ood_mid_burst", "seed": 1, "lam0": lam0}
    _record("2. PB1_LODO|RB|Chinese-Eval|303|hgb|0.35|burst|s1", eval_methods(st, X_ctx, b, rb_fold_303, meta, pb1_methods), df1, {k: v for k, v in meta.items() if k != "lam0"})

    # Cell 3: PB1_LongHorizon5000 RouterBench Chinese-Eval_T5000 split=202 ridge_dense bf=0.20 seed=0
    rb_fold_lh = prepare_fold_multi_backbone(ds_rb, "Chinese-Eval", 202, backbones=("ridge_dense",))
    pc, c0, s0 = rb_fold_lh["prior_c"], rb_fold_lh["c0"], rb_fold_lh["s0"]
    b = float(pc[c0] + 0.20 * (pc[s0] - pc[c0]))
    lam0 = calibrate_static_lambda(rb_fold_lh["preds_by_bb"]["ridge_dense"]["Qh_va"], rb_fold_lh["preds_by_bb"]["ridge_dense"]["Ch_va"], rb_fold_lh["C_va"], b, c0)
    st_lh, X_lh = build_lodo_stream_for_bb(rb_fold_lh, "ridge_dense", T=5000, pi_ood=0.30, schedule="ood_mid_burst", seed=0 + 300)
    X_lh[:3500, 3] = 0.0
    meta = {"suite": "PB1_LongHorizon5000", "dataset": "RouterBench-0shot", "ood_domain": "Chinese-Eval_T5000", "split_seed": 202, "backbone": "ridge_dense", "budget_frac": 0.20, "schedule": "dormant_3500", "seed": 0, "lam0": lam0}
    _record("3. PB1_LongHorizon5000|RB|T5000|202|ridge|0.20|s0", eval_methods(st_lh, X_lh, b, rb_fold_lh, meta, lh_methods), df1, {k: v for k, v in meta.items() if k != "lam0"})

    # PB2 helpers
    m_4omini = ds_sp.model_names.index("openai-gpt-4o-mini")
    m_o3 = ds_sp.model_names.index("openai-o3-mini")
    m_claude = ds_sp.model_names.index("aws-claude-3-5-sonnet-v1")
    m_yi = ds_rb.model_names.index("zero-one-ai/Yi-34B-Chat")

    # Cell 4: PB2_TokenPriceDrift token_5x_gpt4omini split=202 seed=0
    T_p2, t_sh = 1200, 400
    pc, c0, s0 = sp_fold_202["prior_c"], sp_fold_202["c0"], sp_fold_202["s0"]
    b_sp = float(pc[c0] + 0.20 * (pc[s0] - pc[c0]))
    lam0_sp202 = calibrate_static_lambda(sp_fold_202["preds_by_bb"]["ridge_dense"]["Qh_va"], sp_fold_202["preds_by_bb"]["ridge_dense"]["Ch_va"], sp_fold_202["C_va"], b_sp, c0)
    st_b, X_b = build_id_stream_for_bb(sp_fold_202, "ridge_dense", T=T_p2, seed=0 + 100 * 202)
    idx = st_b.indices
    in_t, out_t = sp_fold_202["in_tok_id"][idx], sp_fold_202["out_tok_id"][idx]
    in_h, out_h = sp_fold_202["in_tok_hat_id"][idx], sp_fold_202["out_tok_hat_id"][idx]
    p_in_t, p_out_t = np.tile(sp_pin, (T_p2, 1)), np.tile(sp_pout, (T_p2, 1))
    p_in_t[t_sh:, m_4omini] *= 5.0; p_out_t[t_sh:, m_4omini] *= 5.0
    C_cf = (in_t * p_in_t + out_t * p_out_t) / 1_000_000.0
    st_cf = StreamBatch(idx, np.arange(T_p2) >= t_sh, st_b.Q_true, C_cf, st_b.Q_hat, st_b.C_hat, st_b.z_ood, st_b.ens_std, "token_5x_gpt4omini", float((np.arange(T_p2) >= t_sh).mean()), st_b.seed)
    meta = {"suite": "PB2_TokenPriceDrift", "dataset": "SPROUT-o3mini", "regime": "token_5x_gpt4omini", "regime_type": "Single_Hike", "split_seed": 202, "backbone": "ridge_dense", "budget_frac": 0.20, "seed": 0, "lam0": lam0_sp202}
    _record("4. PB2_TokenPriceDrift|5x_4omini|202|s0", eval_methods(st_cf, X_b, b_sp, sp_fold_202, meta, tok_methods, pre_post_split=t_sh, hike_arm=m_4omini, hike_t=t_sh, in_tok_true=in_t, out_tok_true=out_t, p_in_0=sp_pin, p_out_0=sp_pout, in_tok_hat=in_h, out_tok_hat=out_h), df2, {k: v for k, v in meta.items() if k != "lam0"})

    # Cell 5: PB2_TokenPriceDrift token_multi_provider_revision split=303 seed=1
    sp_fold_303 = prepare_fold_multi_backbone(ds_sp, "RAGBench", 303, backbones=("ridge_dense",), in_tok=sp_in, out_tok=sp_out)
    pc3, c03, s03 = sp_fold_303["prior_c"], sp_fold_303["c0"], sp_fold_303["s0"]
    b_sp3 = float(pc3[c03] + 0.20 * (pc3[s03] - pc3[c03]))
    lam0_sp303 = calibrate_static_lambda(sp_fold_303["preds_by_bb"]["ridge_dense"]["Qh_va"], sp_fold_303["preds_by_bb"]["ridge_dense"]["Ch_va"], sp_fold_303["C_va"], b_sp3, c03)
    st_b3, X_b3 = build_id_stream_for_bb(sp_fold_303, "ridge_dense", T=T_p2, seed=1 + 100 * 303)
    idx3 = st_b3.indices
    in_t3, out_t3 = sp_fold_303["in_tok_id"][idx3], sp_fold_303["out_tok_id"][idx3]
    in_h3, out_h3 = sp_fold_303["in_tok_hat_id"][idx3], sp_fold_303["out_tok_hat_id"][idx3]
    p_in_t3, p_out_t3 = np.tile(sp_pin, (T_p2, 1)), np.tile(sp_pout, (T_p2, 1))
    p_out_t3[t_sh:, m_4omini] *= 3.0; p_out_t3[t_sh:, m_o3] *= 2.0
    p_in_t3[t_sh:, m_claude] *= 0.40; p_out_t3[t_sh:, m_claude] *= 0.40
    C_cf3 = (in_t3 * p_in_t3 + out_t3 * p_out_t3) / 1_000_000.0
    st_cf3 = StreamBatch(idx3, np.arange(T_p2) >= t_sh, st_b3.Q_true, C_cf3, st_b3.Q_hat, st_b3.C_hat, st_b3.z_ood, st_b3.ens_std, "token_multi_provider_revision", float((np.arange(T_p2) >= t_sh).mean()), st_b3.seed)
    meta = {"suite": "PB2_TokenPriceDrift", "dataset": "SPROUT-o3mini", "regime": "token_multi_provider_revision", "regime_type": "Multi_Revision", "split_seed": 303, "backbone": "ridge_dense", "budget_frac": 0.20, "seed": 1, "lam0": lam0_sp303}
    _record("5. PB2_TokenPriceDrift|MultiRev|303|s1", eval_methods(st_cf3, X_b3, b_sp3, sp_fold_303, meta, tok_methods, pre_post_split=t_sh, cut_arm=m_claude, cut_t=t_sh, hike_arm=m_4omini, hike_t=t_sh, in_tok_true=in_t3, out_tok_true=out_t3, p_in_0=sp_pin, p_out_0=sp_pout, in_tok_hat=in_h3, out_tok_hat=out_h3), df2, {k: v for k, v in meta.items() if k != "lam0"})

    # Cell 6: PB2_CombinedShift RB_MBPP_mixed+5x_Yi34B split=202 seed=0
    rb_fold_mbpp202 = prepare_fold_multi_backbone(ds_rb, "MBPP", 202, backbones=("ridge_dense",))
    pcr, c0r, s0r = rb_fold_mbpp202["prior_c"], rb_fold_mbpp202["c0"], rb_fold_mbpp202["s0"]
    br = float(pcr[c0r] + 0.20 * (pcr[s0r] - pcr[c0r]))
    lam0r = calibrate_static_lambda(rb_fold_mbpp202["preds_by_bb"]["ridge_dense"]["Qh_va"], rb_fold_mbpp202["preds_by_bb"]["ridge_dense"]["Ch_va"], rb_fold_mbpp202["C_va"], br, c0r)
    st_l, X_l = build_lodo_stream_for_bb(rb_fold_mbpp202, "ridge_dense", T=T_p2, pi_ood=0.40, schedule="mixed_uniform", seed=0 + 200 * 202)
    C_l = st_l.C_true.copy(); C_l[t_sh:, m_yi] *= 5.0
    st_comb = StreamBatch(st_l.indices, st_l.is_ood, st_l.Q_true, C_l, st_l.Q_hat, st_l.C_hat, st_l.z_ood, st_l.ens_std, "combined", 0.40, st_l.seed)
    meta = {"suite": "PB2_CombinedShift", "dataset": "RouterBench-0shot", "regime": "RB_MBPP_mixed+5x_Yi34B", "regime_type": "Combined_Domain_Hike", "split_seed": 202, "backbone": "ridge_dense", "budget_frac": 0.20, "seed": 0, "lam0": lam0r}
    _record("6. PB2_CombinedShift|RB_MBPP+5xYi34B|202|s0", eval_methods(st_comb, X_l, br, rb_fold_mbpp202, meta, comb_methods, pre_post_split=t_sh, hike_arm=m_yi, hike_t=t_sh), df2, {k: v for k, v in meta.items() if k != "lam0"})

    # Cell 7: PB2_CombinedShift SP_RAGBench_mixed+02x_claude35 split=101 seed=2
    sp_fold_101 = prepare_fold_multi_backbone(ds_sp, "RAGBench", 101, backbones=("ridge_dense",), in_tok=sp_in, out_tok=sp_out)
    pc1, c01, s01 = sp_fold_101["prior_c"], sp_fold_101["c0"], sp_fold_101["s0"]
    b1 = float(pc1[c01] + 0.20 * (pc1[s01] - pc1[c01]))
    lam0_1 = calibrate_static_lambda(sp_fold_101["preds_by_bb"]["ridge_dense"]["Qh_va"], sp_fold_101["preds_by_bb"]["ridge_dense"]["Ch_va"], sp_fold_101["C_va"], b1, c01)
    st_s, X_s = build_lodo_stream_for_bb(sp_fold_101, "ridge_dense", T=T_p2, pi_ood=0.40, schedule="mixed_uniform", seed=2 + 300 * 101)
    C_s = st_s.C_true.copy(); C_s[t_sh:, m_claude] *= 0.20
    st_comb2 = StreamBatch(st_s.indices, st_s.is_ood, st_s.Q_true, C_s, st_s.Q_hat, st_s.C_hat, st_s.z_ood, st_s.ens_std, "combined_cut", 0.40, st_s.seed)
    meta = {"suite": "PB2_CombinedShift", "dataset": "SPROUT-o3mini", "regime": "SP_RAGBench_mixed+02x_claude35", "regime_type": "Combined_Domain_Cut", "split_seed": 101, "backbone": "ridge_dense", "budget_frac": 0.20, "seed": 2, "lam0": lam0_1}
    _record("7. PB2_CombinedShift|SP_RAG+02xClaude|101|s2", eval_methods(st_comb2, X_s, b1, sp_fold_101, meta, comb_methods, pre_post_split=t_sh, cut_arm=m_claude, cut_t=t_sh), df2, {k: v for k, v in meta.items() if k != "lam0"})

    # Cell 8 & 9: PB3_AutoBench501535 (split 202 ridge Deepseek bf=0.15 seed=1; split 303 hgb Gpt-5.6-luna bf=0.30 seed=2)
    ds_ab = load_autobench_contextual()
    for cell_lbl, sp_s, bb, bf, target_m, sd in [
        ("8. PB3_AutoBench501535|Deepseek|202|ridge|0.15|s1", 202, "ridge_dense", 0.15, "Deepseek-v4-flash-0731", 1),
        ("9. PB3_AutoBench501535|Gpt5.6|303|hgb|0.30|s2", 303, "hgb", 0.30, "Gpt-5.6-luna", 2),
    ]:
        rng = np.random.default_rng(sp_s)
        perm = rng.permutation(ds_ab.n_samples)
        n_tr = int(round(0.50 * ds_ab.n_samples))
        n_va = int(round(0.15 * ds_ab.n_samples))
        tr, va, te = perm[:n_tr], perm[n_tr:n_tr + n_va], perm[n_tr + n_va:]
        feat = PromptFeaturizer(max_features=5000, svd_dim=32, ctx_svd_dim=8, random_state=sp_s)
        f_tr, f_va, f_te = feat.fit_transform_all(ds_ab.prompts[tr]), feat.transform_all(ds_ab.prompts[va]), feat.transform_all(ds_ab.prompts[te])
        pc, pq = ds_ab.C[tr].mean(axis=0), ds_ab.Q[tr].mean(axis=0)
        c0, s0 = int(np.argmin(pc)), int(np.argmax(pq))
        fold_stub = {"c0": c0, "s0": s0, "prior_q": pq, "prior_c": pc}
        pred = ExAnteRoutingPredictors(backbone=bb, alpha_q=10.0, alpha_c=10.0, n_ensemble=1, random_state=sp_s).fit(f_tr, ds_ab.Q[tr], ds_ab.C[tr])
        Qh_va, Ch_va = pred.predict_quality(f_va), pred.predict_cost(f_va)
        Qh_te, Ch_te = pred.predict_quality(f_te), pred.predict_cost(f_te)
        b = float(pc[c0] + bf * (pc[s0] - pc[c0]))
        lam0 = calibrate_static_lambda(Qh_va, Ch_va, ds_ab.C[va], b, c0)
        m_idx = ds_ab.model_names.index(target_m)
        z = np.zeros(len(te))
        st0 = build_stream(ds_ab.Q[te], ds_ab.C[te], Qh_te, Ch_te, z, np.zeros_like(ds_ab.Q[te]), ds_ab.Q[te], ds_ab.C[te], Qh_te, Ch_te, z, np.zeros_like(ds_ab.Q[te]), T=400, pi_ood=0.0, schedule="id_only", seed=sd + 10 * sp_s)
        C_cf = st0.C_true.copy(); C_cf[133:, m_idx] *= 5.0
        st_cf = StreamBatch(st0.indices, np.arange(400) >= 133, st0.Q_true, C_cf, st0.Q_hat, st0.C_hat, st0.z_ood, st0.ens_std, "ab_5x", 0.67, st0.seed)
        meta = {"suite": "PB3_AutoBench501535", "dataset": "AutoBench-2026-10", "ood_domain": target_m, "split_seed": sp_s, "backbone": bb, "budget_frac": bf, "seed": sd, "lam0": lam0}
        _record(cell_lbl, eval_methods(st_cf, f_te["bicar_ctx"][st0.indices], b, fold_stub, meta, ab_methods, pre_post_split=133, hike_arm=m_idx, hike_t=133), df3, {k: v for k, v in meta.items() if k != "lam0"})

    # Cell 10: PB4A_LLMRouterQA_LODO popqa split=202 ridge_dense bf=0.15 mixed_uniform seed=0
    ds_qa, qa_in, qa_out, qa_pin, qa_pout = load_llmrouter_qa("qa", return_tokens=True)
    qa_fold_202 = prepare_fold_multi_backbone(ds_qa, "popqa", 202, backbones=("ridge_dense",))
    pc, c0, s0 = qa_fold_202["prior_c"], qa_fold_202["c0"], qa_fold_202["s0"]
    b = float(pc[c0] + 0.15 * (pc[s0] - pc[c0]))
    lam0 = calibrate_static_lambda(qa_fold_202["preds_by_bb"]["ridge_dense"]["Qh_va"], qa_fold_202["preds_by_bb"]["ridge_dense"]["Ch_va"], qa_fold_202["C_va"], b, c0)
    st, X_ctx = build_lodo_stream_for_bb(qa_fold_202, "ridge_dense", T=1000, pi_ood=0.40, schedule="mixed_uniform", seed=0 + 10 * 202)
    meta = {"suite": "PB4A_LLMRouterQA_LODO", "dataset": ds_qa.name, "regime": "popqa", "split_seed": 202, "backbone": "ridge_dense", "budget_frac": 0.15, "schedule": "mixed_uniform", "seed": 0, "lam0": lam0}
    _record("10. PB4A_LLMRouterQA_LODO|popqa|202|ridge|0.15|s0", eval_methods(st, X_ctx, b, qa_fold_202, meta, fresh_methods), df4, {k: v for k, v in meta.items() if k != "lam0"})

    # Cells 11 & 12: PB4B_LLMRouterQA_Price (QA_02x_Cut_RareExp ridge s1; QA_Multi_Prov_Rev hgb s2)
    tr_qa = np.where(ds_qa.official_splits == "train")[0]
    te_qa = np.where(ds_qa.official_splits == "test")[0]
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
    cost_order = np.argsort(pc_q)
    m_cheap_mid, m_mid_high, m_exp = int(cost_order[1]), int(cost_order[2]), int(cost_order[-1])
    T_q, t_sh_q = 1200, 400
    fold_q = {"c0": c0_q, "s0": s0_q, "prior_q": pq_q, "prior_c": pc_q}
    b_q = float(pc_q[c0_q] + 0.20 * (pc_q[s0_q] - pc_q[c0_q]))

    for cell_lbl, bb, rname, sd in [
        ("11. PB4B_LLMRouterQA_Price|02xCut|ridge|s1", "ridge_dense", "QA_02x_Cut_RareExp", 1),
        ("12. PB4B_LLMRouterQA_Price|MultiProvRev|hgb|s2", "hgb", "QA_Multi_Prov_Rev", 2),
    ]:
        pred_q = ExAnteRoutingPredictors(backbone=bb, alpha_q=10.0, alpha_c=10.0, n_ensemble=1, random_state=101).fit(f_tr_q, ds_qa.Q[tr_idx], ds_qa.C[tr_idx])
        Qh_va, Ch_va = pred_q.predict_quality(f_va_q), pred_q.predict_cost(f_va_q)
        Qh_te, Ch_te = pred_q.predict_quality(f_te_q), pred_q.predict_cost(f_te_q)
        lam0 = calibrate_static_lambda(Qh_va, Ch_va, ds_qa.C[va_idx], b_q, c0_q)
        z = np.zeros(len(te_qa))
        st0 = build_stream(ds_qa.Q[te_qa], ds_qa.C[te_qa], Qh_te, Ch_te, z, np.zeros_like(ds_qa.Q[te_qa]), ds_qa.Q[te_qa], ds_qa.C[te_qa], Qh_te, Ch_te, z, np.zeros_like(ds_qa.Q[te_qa]), T=T_q, pi_ood=0.0, schedule="id_only", seed=sd + 400)
        idx = st0.indices
        in_t, out_t = qa_in[te_qa][idx], qa_out[te_qa][idx]
        in_h, out_h = in_hat_te[idx], out_hat_te[idx]
        X_q = f_te_q["bicar_ctx"][idx]
        pi_t, po_t = np.tile(qa_pin, (T_q, 1)), np.tile(qa_pout, (T_q, 1))
        if rname == "QA_02x_Cut_RareExp":
            pi_t[t_sh_q:, m_exp] *= 0.20; po_t[t_sh_q:, m_exp] *= 0.20
            h_arm, h_t, c_arm, c_t = None, None, m_exp, t_sh_q
        else:
            po_t[t_sh_q:, m_cheap_mid] *= 4.0; po_t[t_sh_q:, m_mid_high] *= 2.5
            pi_t[t_sh_q:, m_exp] *= 0.25; po_t[t_sh_q:, m_exp] *= 0.25
            h_arm, h_t, c_arm, c_t = m_cheap_mid, t_sh_q, m_exp, t_sh_q
        C_cf = (in_t * pi_t + out_t * po_t) / 1_000_000.0
        is_sh = np.arange(T_q) >= t_sh_q
        st_cf = StreamBatch(idx, is_sh, st0.Q_true, C_cf, st0.Q_hat, st0.C_hat, st0.z_ood, st0.ens_std, rname, float(is_sh.mean()), st0.seed)
        meta = {"suite": "PB4B_LLMRouterQA_Price", "dataset": ds_qa.name, "regime": rname, "split_seed": 101, "backbone": bb, "budget_frac": 0.20, "schedule": "official_test", "seed": sd, "lam0": lam0}
        rows = eval_methods(st_cf, X_q, b_q, fold_q, meta, tok_fresh_methods if bb == "ridge_dense" else fresh_methods, pre_post_split=t_sh_q, cut_arm=c_arm, cut_t=c_t, hike_arm=h_arm, hike_t=h_t, in_tok_true=in_t, out_tok_true=out_t, p_in_0=qa_pin, p_out_0=qa_pout, in_tok_hat=in_h, out_tok_hat=out_h)
        _record(cell_lbl, rows, df4, {k: v for k, v in meta.items() if k != "lam0"})

    # Cell 13: PB4D_FusionBench_PartialTest FB_PartialTest_MultiRev ridge_dense seed=0
    ds_fb_tr = load_fusionbench(return_tokens=False)
    ds_fb_te, _, _, _, _ = load_fusionbench_partial_test(return_tokens=True)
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
    pred_fb = ExAnteRoutingPredictors(backbone="ridge_dense", alpha_q=10.0, alpha_c=10.0, n_ensemble=1, random_state=101).fit(f_tr_fb, ds_fb_tr.Q[tr_fb], ds_fb_tr.C[tr_fb])
    Qh_va_f, Ch_va_f = pred_fb.predict_quality(f_va_fb), pred_fb.predict_cost(f_va_fb)
    Qh_te_f, Ch_te_f = pred_fb.predict_quality(f_te_fb), pred_fb.predict_cost(f_te_fb)
    fold_fb = {"c0": c0_fb, "s0": s0_fb, "prior_q": pq_fb, "prior_c": pc_fb}
    b_fb = float(pc_fb[c0_fb] + 0.20 * (pc_fb[s0_fb] - pc_fb[c0_fb]))
    lam0_fb = calibrate_static_lambda(Qh_va_f, Ch_va_f, ds_fb_tr.C[va_fb], b_fb, c0_fb)
    z_f = np.zeros(ds_fb_te.n_samples)
    st0_f = build_stream(ds_fb_te.Q, ds_fb_te.C, Qh_te_f, Ch_te_f, z_f, np.zeros_like(ds_fb_te.Q), ds_fb_te.Q, ds_fb_te.C, Qh_te_f, Ch_te_f, z_f, np.zeros_like(ds_fb_te.Q), T=1000, pi_ood=0.0, schedule="id_only", seed=0 + 700)
    X_f = f_te_fb["bicar_ctx"][st0_f.indices]
    C_cf_f = st0_f.C_true.copy()
    C_cf_f[333:, m_dsr1] *= 4.0; C_cf_f[333:, m_l70] *= 3.0; C_cf_f[333:, m_mix22] *= 0.25
    is_sh_f = np.arange(1000) >= 333
    st_cf_f = StreamBatch(st0_f.indices, is_sh_f, st0_f.Q_true, C_cf_f, st0_f.Q_hat, st0_f.C_hat, st0_f.z_ood, st0_f.ens_std, "FB_PartialTest_MultiRev", float(is_sh_f.mean()), st0_f.seed)
    meta = {"suite": "PB4D_FusionBench_PartialTest", "dataset": "FusionBench-PartialTest", "regime": "FB_PartialTest_MultiRev", "split_seed": 101, "backbone": "ridge_dense", "budget_frac": 0.20, "schedule": "official_partial_test", "seed": 0, "lam0": lam0_fb}
    _record("13. PB4D_FusionBench_PartialTest|MultiRev|ridge|s0", eval_methods(st_cf_f, X_f, b_fb, fold_fb, meta, fresh_methods, pre_post_split=333, cut_arm=m_mix22, cut_t=333, hike_arm=m_dsr1, hike_t=333), df4, {k: v for k, v in meta.items() if k != "lam0"})

    # Cell 14: PB5_Pareto RB_MBPP_mixed bf=0.20 seed=2
    pc, c0, s0 = rb_fold_mbpp202["prior_c"], rb_fold_mbpp202["c0"], rb_fold_mbpp202["s0"]
    b_p1 = float(pc[c0] + 0.20 * (pc[s0] - pc[c0]))
    lam0_p1 = calibrate_static_lambda(rb_fold_mbpp202["preds_by_bb"]["ridge_dense"]["Qh_va"], rb_fold_mbpp202["preds_by_bb"]["ridge_dense"]["Ch_va"], rb_fold_mbpp202["C_va"], b_p1, c0)
    st_p1, X_p1 = build_lodo_stream_for_bb(rb_fold_mbpp202, "ridge_dense", T=1000, pi_ood=0.40, schedule="mixed_uniform", seed=2 + 10)
    meta = {"suite": "PB5_Pareto", "scenario": "RB_MBPP_mixed", "budget_frac": 0.20, "seed": 2, "lam0": lam0_p1}
    _record("14. PB5_Pareto|RB_MBPP_mixed|0.20|s2", eval_methods(st_p1, X_p1, b_p1, rb_fold_mbpp202, meta, pareto_methods), df5, {k: v for k, v in meta.items() if k != "lam0"})

    # Cell 15: PB5_Pareto Fresh_LLMRouterQA_hotpotqa_mixed bf=0.28 seed=1
    qa_hp_202 = prepare_fold_multi_backbone(ds_qa, "hotpotqa", 202, backbones=("ridge_dense",), in_tok=qa_in, out_tok=qa_out)
    pc_q, c0_q, s0_q = qa_hp_202["prior_c"], qa_hp_202["c0"], qa_hp_202["s0"]
    b_p2 = float(pc_q[c0_q] + 0.28 * (pc_q[s0_q] - pc_q[c0_q]))
    lam0_p2 = calibrate_static_lambda(qa_hp_202["preds_by_bb"]["ridge_dense"]["Qh_va"], qa_hp_202["preds_by_bb"]["ridge_dense"]["Ch_va"], qa_hp_202["C_va"], b_p2, c0_q)
    st_p2, X_p2 = build_lodo_stream_for_bb(qa_hp_202, "ridge_dense", T=1000, pi_ood=0.40, schedule="mixed_uniform", seed=1 + 30)
    meta = {"suite": "PB5_Pareto", "scenario": "Fresh_LLMRouterQA_hotpotqa_mixed", "budget_frac": 0.28, "seed": 1, "lam0": lam0_p2}
    _record("15. PB5_Pareto|Fresh_QA_hotpotqa|0.28|s1", eval_methods(st_p2, X_p2, b_p2, qa_hp_202, meta, pareto_methods), df5, {k: v for k, v in meta.items() if k != "lam0"})

    print(f"\n=== REPRODUCTION SUMMARY ===")
    print(f"Verified {cell_count} representative cells ({total_rows} method-cell rows) across 9 suites.")
    print(f"Overall max|diff| across all 21 numeric columns = {overall_max_diff:.3e}")
    print(f"Elapsed: {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
