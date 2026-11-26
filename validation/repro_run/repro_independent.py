#!/usr/bin/env python3
"""Clean-Room Independent Reproduction & Cell-by-Cell Verification of BiCaR (Agent A23).

Independently re-executes representative confirmatory slices across ALL 4 experimental suites
using ONLY:
  1. Verified raw datasets under `data/raw/` (5/5 SHA-256 verified)
  2. Documented library modules under `src/` (ZERO imports from `experiments/`)
  3. Frozen hyperparameters loaded from `state/experimental_protocol.json`

All reproduced outputs are written strictly inside `validation/repro_run/`.
After completing the clean-room execution, this script compares EVERY reproduced cell against
the exact matching row in `results/metrics/main_suite{1,2,3,4}_*.csv` and saves an auditable
diff report to `validation/repro_run/diff_summary.json`.
"""
from __future__ import annotations

import json
import math
import os
import platform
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
)
from src.theory.hijacking_theory import verify_bicar_theorems_numerically

REPRO_DIR = Path(__file__).resolve().parent
METRICS_DIR = ROOT / "results" / "metrics"
PROTOCOL_PATH = ROOT / "state" / "experimental_protocol.json"

SPLIT_SEED = 101
SEEDS = [0, 1, 2, 3, 4]
CORE_METHODS = [
    "Static-Lambda",
    "PD-Base",
    "BiCaR-Hier+PD",
    "TrueC-PD (OracleCost-UB)",
]
EXTENDED_METHODS = CORE_METHODS + [
    "EMA-Pacer",
    "BiCaR-Hier+EMA",
    "Pathwise-Pacer",
    "BiCaR-Hier+Pathwise",
]
METRIC_COLS = [
    "mean_quality",
    "id_quality",
    "ood_quality",
    "mean_cost",
    "target_b",
    "budget_ratio",
    "budget_violation_pct",
    "hard_cap_fallback_rate",
    "mean_lambda",
    "log_cost_mae_raw",
    "log_cost_mae_cal",
]


def load_frozen_protocol() -> Dict[str, object]:
    with PROTOCOL_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


def build_lodo_fold_clean(
    ds: RoutingDataset,
    ood_domain: str,
    hp: Dict[str, object],
    split_seed: int = SPLIT_SEED,
) -> Dict[str, object]:
    """Fit featurizer & ex-ante predictors strictly on id_train with explicit leakage checks."""
    splits = make_lodo_splits(ds, ood_domain=ood_domain, seed=split_seed, train_frac=0.60, val_frac=0.20)
    tr, va, te_id, te_oo = splits["id_train"], splits["id_val"], splits["id_test"], splits["ood_test"]

    # Explicit independent anti-leakage assertion: pairwise zero prompt_hash overlap
    hash_sets = {k: set(ds.prompt_hashes[idx]) for k, idx in splits.items()}
    split_names = list(hash_sets.keys())
    for i in range(len(split_names)):
        for j in range(i + 1, len(split_names)):
            overlap = len(hash_sets[split_names[i]] & hash_sets[split_names[j]])
            assert overlap == 0, f"Leakage detected between {split_names[i]} and {split_names[j]}: {overlap}"

    f_cfg = hp["featurizer"]
    b_cfg = hp["bicar_default"]
    p_cfg = hp["predictor_default"]
    ctx_svd_dim = int(b_cfg["ctx_dim"]) - int(f_cfg["surface_meta_dim"])

    feat = PromptFeaturizer(
        max_features=int(f_cfg["max_features"]),
        svd_dim=int(f_cfg["svd_dim"]),
        ctx_svd_dim=ctx_svd_dim,
        ngram_range=tuple(f_cfg["ngram_range"]),
        random_state=split_seed,
    )
    f_tr = feat.fit_transform_all(ds.prompts[tr])
    f_va = feat.transform_all(ds.prompts[va])
    f_id = feat.transform_all(ds.prompts[te_id])
    f_oo = feat.transform_all(ds.prompts[te_oo])

    pred = ExAnteRoutingPredictors(
        backbone=str(p_cfg["backbone"]),
        alpha_q=float(p_cfg["alpha_q"]),
        alpha_c=float(p_cfg["alpha_c"]),
        n_ensemble=2,
        random_state=split_seed,
    )
    pred.fit(f_tr, ds.Q[tr], ds.C[tr])

    prior_q = ds.Q[tr].mean(axis=0)
    prior_c = ds.C[tr].mean(axis=0)
    c0 = int(np.argmin(prior_c))
    s0 = int(np.argmax(prior_q))

    Ch_va = pred.predict_cost(f_va)
    Ch_id = pred.predict_cost(f_id)
    Ch_oo = pred.predict_cost(f_oo)
    assert np.all(np.isfinite(Ch_va)) and np.all(Ch_va > 0.0)
    assert np.all(np.isfinite(Ch_id)) and np.all(Ch_id > 0.0)
    assert np.all(np.isfinite(Ch_oo)) and np.all(Ch_oo > 0.0)

    return {
        "dataset": ds.name,
        "ood_domain": ood_domain,
        "model_names": list(ds.model_names),
        "n_splits": {k: int(len(v)) for k, v in splits.items()},
        "c0": c0,
        "s0": s0,
        "prior_q": prior_q,
        "prior_c": prior_c,
        "C_va": ds.C[va],
        "Qh_va": pred.predict_quality(f_va),
        "Ch_va": Ch_va,
        "Q_id": ds.Q[te_id],
        "C_id": ds.C[te_id],
        "Qh_id": pred.predict_quality(f_id),
        "Ch_id": Ch_id,
        "Xctx_id": f_id["bicar_ctx"],
        "Q_oo": ds.Q[te_oo],
        "C_oo": ds.C[te_oo],
        "Qh_oo": pred.predict_quality(f_oo),
        "Ch_oo": Ch_oo,
        "Xctx_oo": f_oo["bicar_ctx"],
    }


def make_stream_and_ctx(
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
    id_pos = np.where(~st.is_ood)[0]
    ood_pos = np.where(st.is_ood)[0]
    X_ctx[id_pos] = fold["Xctx_id"][st.indices[id_pos]]
    if len(ood_pos) > 0:
        X_ctx[ood_pos] = fold["Xctx_oo"][st.indices[ood_pos]]
    return st, X_ctx


def eval_stream_methods(
    st: StreamBatch,
    X_ctx: np.ndarray,
    b: float,
    c0: int,
    s0: int,
    prior_q: np.ndarray,
    prior_c: np.ndarray,
    lam0: float,
    hp: Dict[str, object],
    meta: Dict[str, object],
) -> List[Dict[str, object]]:
    """Evaluate the 4 core methods plus 4 extended plug-in pacer methods from frozen config."""
    bc = hp["bicar_default"]
    pc = hp["pacers"]

    bicar_kwargs = dict(
        gamma_sh=float(bc["gamma_sh"]),
        gamma_m=float(bc["gamma_m"]),
        reg_sh=float(bc["reg_sh"]),
        reg_m=float(bc["reg_m"]),
        clip_y=float(bc["clip_y"]),
        clip_corr_lo=float(bc["clip_corr"][0]),
        clip_corr_hi=float(bc["clip_corr"][1]),
        resolve_every=int(bc["resolve_every"]),
        pm_cols=tuple(int(c) for c in bc["pm_cols"]),
    )
    pd_eta = float(pc["pd_base_eta"])
    ema_eta = float(pc["ema_eta"])
    ema_beta = float(pc["ema_beta"])
    pw_eta = float(pc["pathwise_eta"])

    def _row(method: str, family: str, r: Dict[str, object]) -> Dict[str, object]:
        out = dict(meta)
        out.update({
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
        return out

    rows: List[Dict[str, object]] = []
    # Core 4 methods
    rows.append(_row(
        "Static-Lambda", "offline",
        run_online_policy(st, b, c0, s0, prior_q, prior_c, lam0, policy_type="static"),
    ))
    rows.append(_row(
        "PD-Base", "baseline_pacer",
        run_bicar_policy(st, X_ctx, b, c0, prior_c, lam0, pacer="pd_base", eta=pd_eta, mode="none", **bicar_kwargs),
    ))
    rows.append(_row(
        "BiCaR-Hier+PD", "bicar",
        run_bicar_policy(st, X_ctx, b, c0, prior_c, lam0, pacer="pd_base", eta=pd_eta, mode="hier", **bicar_kwargs),
    ))
    rows.append(_row(
        "TrueC-PD (OracleCost-UB)", "upper_bound",
        run_online_policy(st, b, c0, s0, prior_q, prior_c, lam0, policy_type="pd_base", eta=pd_eta, use_realized_cost_leakage=True),
    ))

    # Extended 4 plug-in pacer universality methods
    rows.append(_row(
        "EMA-Pacer", "baseline_pacer",
        run_bicar_policy(st, X_ctx, b, c0, prior_c, lam0, pacer="ema", eta=ema_eta, ema_beta=ema_beta, mode="none", **bicar_kwargs),
    ))
    rows.append(_row(
        "BiCaR-Hier+EMA", "bicar",
        run_bicar_policy(st, X_ctx, b, c0, prior_c, lam0, pacer="ema", eta=ema_eta, ema_beta=ema_beta, mode="hier", **bicar_kwargs),
    ))
    rows.append(_row(
        "Pathwise-Pacer", "baseline_pacer",
        run_bicar_policy(st, X_ctx, b, c0, prior_c, lam0, pacer="pathwise", eta=pw_eta, mode="none", **bicar_kwargs),
    ))
    rows.append(_row(
        "BiCaR-Hier+Pathwise", "bicar",
        run_bicar_policy(st, X_ctx, b, c0, prior_c, lam0, pacer="pathwise", eta=pw_eta, mode="hier", **bicar_kwargs),
    ))
    return rows


def run_suite1_slice(sp: RoutingDataset, hp: Dict[str, object]) -> Tuple[pd.DataFrame, Dict[str, Dict[str, object]]]:
    """Suite 1 slice: SPROUT-o3mini RAGBench & GPQA (b_frac=0.20, mixed_uniform, seeds=0..4)."""
    rows: List[Dict[str, object]] = []
    folds: Dict[str, Dict[str, object]] = {}
    bf, sched, pi_ood, T = 0.20, "mixed_uniform", 0.40, 1500
    for dom in ["RAGBench", "GPQA"]:
        t0 = time.perf_counter()
        fold = build_lodo_fold_clean(sp, dom, hp, split_seed=SPLIT_SEED)
        folds[dom] = fold
        pc, pq = fold["prior_c"], fold["prior_q"]
        c0, s0 = fold["c0"], fold["s0"]
        b = float(pc[c0] + bf * (pc[s0] - pc[c0]))
        lam0 = calibrate_static_lambda(fold["Qh_va"], fold["Ch_va"], fold["C_va"], b, c0)
        for seed in SEEDS:
            st, X_ctx = make_stream_and_ctx(fold, T=T, pi_ood=pi_ood, schedule=sched, seed=seed)
            meta = {
                "slice_id": f"suite1_{dom}",
                "is_requested_slice": True,
                "dataset": sp.name,
                "ood_domain": dom,
                "budget_frac": bf,
                "schedule": sched,
                "pi_ood": pi_ood,
                "seed": seed,
            }
            rows.extend(eval_stream_methods(st, X_ctx, b, c0, s0, pq, pc, lam0, hp, meta))
        print(f"  [Repro Suite 1] {dom:12s} done in {time.perf_counter()-t0:.2f}s (splits={fold['n_splits']})")
    return pd.DataFrame(rows), folds


def run_suite2_slice(rb0: RoutingDataset, hp: Dict[str, object]) -> Tuple[pd.DataFrame, Dict[str, Dict[str, object]]]:
    """Suite 2 slice: RouterBench-0shot MBPP & Chinese-Eval (b_frac=0.20, mixed_uniform, seeds=0..4)."""
    rows: List[Dict[str, object]] = []
    folds: Dict[str, Dict[str, object]] = {}
    bf, sched, pi_ood, T = 0.20, "mixed_uniform", 0.40, 1500
    for dom in ["MBPP", "Chinese-Eval"]:
        t0 = time.perf_counter()
        fold = build_lodo_fold_clean(rb0, dom, hp, split_seed=SPLIT_SEED)
        folds[dom] = fold
        pc, pq = fold["prior_c"], fold["prior_q"]
        c0, s0 = fold["c0"], fold["s0"]
        b = float(pc[c0] + bf * (pc[s0] - pc[c0]))
        lam0 = calibrate_static_lambda(fold["Qh_va"], fold["Ch_va"], fold["C_va"], b, c0)
        for seed in SEEDS:
            st, X_ctx = make_stream_and_ctx(fold, T=T, pi_ood=pi_ood, schedule=sched, seed=seed)
            meta = {
                "slice_id": f"suite2_{dom}",
                "is_requested_slice": True,
                "dataset": rb0.name,
                "ood_domain": dom,
                "budget_frac": bf,
                "schedule": sched,
                "pi_ood": pi_ood,
                "seed": seed,
            }
            rows.extend(eval_stream_methods(st, X_ctx, b, c0, s0, pq, pc, lam0, hp, meta))
        print(f"  [Repro Suite 2] {dom:12s} done in {time.perf_counter()-t0:.2f}s (splits={fold['n_splits']})")
    return pd.DataFrame(rows), folds


def run_suite3_slice(
    sp_fold: Dict[str, object],
    rb_fold: Dict[str, object],
    hp: Dict[str, object],
) -> pd.DataFrame:
    """Suite 3 slices:
      Requested:
        - SPROUT-o3mini 5x openai-gpt-4o-mini (b_frac=0.12, seeds=0..4)
        - RouterBench-0shot 5x gpt-3.5-turbo-1106 (b_frac=0.12, seeds=0..4)
      Extended bonus:
        - AutoBench-2026-10 5x Deepseek-v4-flash-0731 (b_frac=0.04, seeds=0..4)
    """
    rows: List[Dict[str, object]] = []
    t0 = time.perf_counter()
    specs = [
        ("suite3_sprout_5x_gpt4omini", True, "SPROUT-o3mini", sp_fold, "openai-gpt-4o-mini", 5.0, 0.12, 1500),
        ("suite3_rb_5x_gpt35turbo", True, "RouterBench-0shot", rb_fold, "gpt-3.5-turbo-1106", 5.0, 0.12, 1500),
    ]
    for slice_id, is_req, ds_name, fold, m_name, mult, bf, T in specs:
        c0, s0 = fold["c0"], fold["s0"]
        pc, pq = fold["prior_c"], fold["prior_q"]
        m_idx = fold["model_names"].index(m_name)
        t_shock = T // 3
        b = float(pc[c0] + bf * (pc[s0] - pc[c0]))
        lam0 = calibrate_static_lambda(fold["Qh_va"], fold["Ch_va"], fold["C_va"], b, c0)
        for seed in SEEDS:
            st0, X_ctx = make_stream_and_ctx(fold, T=T, pi_ood=0.0, schedule="id_only", seed=seed + 300)
            C_shk = st0.C_true.copy()
            C_shk[t_shock:, m_idx] *= mult
            is_shk = np.zeros(T, dtype=bool)
            is_shk[t_shock:] = True
            st = StreamBatch(
                st0.indices, is_shk, st0.Q_true, C_shk, st0.Q_hat, st0.C_hat,
                st0.z_ood, st0.ens_std, f"price_shock_{int(mult)}x", float(is_shk.mean()), seed + 300,
            )
            meta = {
                "slice_id": slice_id,
                "is_requested_slice": is_req,
                "dataset": ds_name,
                "shock_model": m_name,
                "shock_mult": mult,
                "budget_frac": bf,
                "seed": seed,
            }
            rows.extend(eval_stream_methods(st, X_ctx, b, c0, s0, pq, pc, lam0, hp, meta))

    # Extended bonus check on 3rd benchmark: AutoBench-2026-10
    ab_ans = pd.read_parquet(ROOT / "data" / "raw" / "autobench_2026_answers.parquet")
    ab_ans["score_num"] = pd.to_numeric(ab_ans["score"], errors="coerce") / 5.0
    ab_ans["cost_num"] = pd.to_numeric(ab_ans["cost"], errors="coerce").clip(lower=1e-6)
    p_q = ab_ans.pivot(index="prompt_id", columns="model", values="score_num")
    p_c = ab_ans.pivot(index="prompt_id", columns="model", values="cost_num")
    valid_ids = sorted(p_q.dropna().index.intersection(p_c.dropna().index))
    p_q = p_q.loc[valid_ids]
    p_c = p_c.loc[valid_ids]
    ab_models = list(p_q.columns)

    rng_ab = np.random.default_rng(SPLIT_SEED)
    perm = rng_ab.permutation(len(valid_ids))
    n_cal = len(valid_ids) // 2
    cal_idx, te_idx = perm[:n_cal], perm[n_cal:]
    assert len(set(cal_idx.tolist()) & set(te_idx.tolist())) == 0

    Q_cal, C_cal = p_q.to_numpy()[cal_idx], p_c.to_numpy()[cal_idx]
    Q_te, C_te = p_q.to_numpy()[te_idx], p_c.to_numpy()[te_idx]
    pq_ab, pc_ab = Q_cal.mean(axis=0), C_cal.mean(axis=0)
    Qh_cal = np.tile(pq_ab, (len(cal_idx), 1))
    Ch_cal = np.tile(pc_ab, (len(cal_idx), 1))
    Qh_te = np.tile(pq_ab, (len(te_idx), 1))
    Ch_te = np.tile(pc_ab, (len(te_idx), 1))
    X_te = np.zeros((len(te_idx), 1), dtype=np.float64)
    c0_ab, s0_ab = int(np.argmin(pc_ab)), int(np.argmax(pq_ab))
    T_ab, t_shk_ab = 1000, 1000 // 3
    m_name_ab, mult_ab, bf_ab = "Deepseek-v4-flash-0731", 5.0, 0.04
    m_idx_ab = ab_models.index(m_name_ab)
    b_ab = float(pc_ab[c0_ab] + bf_ab * (pc_ab[s0_ab] - pc_ab[c0_ab]))
    lam0_ab = calibrate_static_lambda(Qh_cal, Ch_cal, C_cal, b_ab, c0_ab)
    for seed in SEEDS:
        r_s = np.random.default_rng(seed + 700)
        draw = r_s.choice(len(te_idx), size=T_ab, replace=True)
        C_shk = C_te[draw].copy()
        C_shk[t_shk_ab:, m_idx_ab] *= mult_ab
        is_shk = np.zeros(T_ab, dtype=bool)
        is_shk[t_shk_ab:] = True
        st = StreamBatch(
            draw, is_shk, Q_te[draw], C_shk, Qh_te[draw], Ch_te[draw],
            np.zeros(T_ab), np.zeros((T_ab, len(ab_models))),
            f"autobench_shock_{int(mult_ab)}x", float(is_shk.mean()), seed + 700,
        )
        meta = {
            "slice_id": "suite3_ext_autobench_5x_deepseek",
            "is_requested_slice": False,
            "dataset": "AutoBench-2026-10",
            "shock_model": m_name_ab,
            "shock_mult": mult_ab,
            "budget_frac": bf_ab,
            "seed": seed,
        }
        rows.extend(eval_stream_methods(st, X_te[draw], b_ab, c0_ab, s0_ab, pq_ab, pc_ab, lam0_ab, hp, meta))

    print(f"  [Repro Suite 3] Price shocks (SPROUT, RouterBench + AutoBench ext) done in {time.perf_counter()-t0:.2f}s")
    return pd.DataFrame(rows)


def run_suite4_slice(
    rb0: RoutingDataset,
    sp_fold: Dict[str, object],
    hp: Dict[str, object],
) -> pd.DataFrame:
    """Suite 4 slices:
      Requested:
        - UniformShift_5shot_PromptVisible (RouterBench-0to5shot, b_frac=0.30, mixed_uniform, seeds=0..4)
        - Pure_ID_Control (SPROUT-o3mini, b_frac=0.30, id_only, seeds=0..4)
      Extended bonus:
        - UniformShift_5shot_WrapperHidden (RouterBench-0to5shot, b_frac=0.30, mixed_uniform, seeds=0..4)
    """
    rows: List[Dict[str, object]] = []
    t0 = time.perf_counter()

    # 4A: RouterBench 0-shot -> 5-shot aligned 4 shifted domains
    rb5 = load_routerbench("5shot")
    shifted_doms = {"ARC-Challenge", "HellaSwag", "MMLU", "Winogrande"}
    id0_map = {sid: i for i, sid in enumerate(rb0.sample_ids) if rb0.domains[i] in shifted_doms}
    pairs = [(id0_map[sid], j) for j, sid in enumerate(rb5.sample_ids) if sid in id0_map]
    idx0 = np.array([p[0] for p in pairs], dtype=np.int64)
    idx5 = np.array([p[1] for p in pairs], dtype=np.int64)

    rng = np.random.default_rng(SPLIT_SEED)
    perm = rng.permutation(len(pairs))
    n_tr = int(0.60 * len(pairs))
    n_va = int(0.20 * len(pairs))
    tr_p, va_p, te_p = perm[:n_tr], perm[n_tr : n_tr + n_va], perm[n_tr + n_va :]

    # Verify zero prompt-hash overlap between train/val/test on 0-shot prompts
    s_tr = set(rb0.prompt_hashes[idx0[tr_p]])
    s_va = set(rb0.prompt_hashes[idx0[va_p]])
    s_te = set(rb0.prompt_hashes[idx0[te_p]])
    assert len(s_tr & s_va) == 0 and len(s_tr & s_te) == 0 and len(s_va & s_te) == 0

    f_cfg = hp["featurizer"]
    b_cfg = hp["bicar_default"]
    p_cfg = hp["predictor_default"]
    ctx_svd_dim = int(b_cfg["ctx_dim"]) - int(f_cfg["surface_meta_dim"])

    feat = PromptFeaturizer(
        max_features=int(f_cfg["max_features"]),
        svd_dim=int(f_cfg["svd_dim"]),
        ctx_svd_dim=ctx_svd_dim,
        ngram_range=tuple(f_cfg["ngram_range"]),
        random_state=SPLIT_SEED,
    )
    feat.fit(rb0.prompts[idx0[tr_p]])
    f_tr = feat.transform_all(rb0.prompts[idx0[tr_p]])
    f_va = feat.transform_all(rb0.prompts[idx0[va_p]])
    f_te0 = feat.transform_all(rb0.prompts[idx0[te_p]])
    f_te5 = feat.transform_all(rb5.prompts[idx5[te_p]])

    pred = ExAnteRoutingPredictors(
        backbone=str(p_cfg["backbone"]),
        alpha_q=float(p_cfg["alpha_q"]),
        alpha_c=float(p_cfg["alpha_c"]),
        n_ensemble=2,
        random_state=SPLIT_SEED,
    )
    pred.fit(f_tr, rb0.Q[idx0[tr_p]], rb0.C[idx0[tr_p]])
    Qh_va, Ch_va = pred.predict_quality(f_va), pred.predict_cost(f_va)
    Qh_0, Ch_0 = pred.predict_quality(f_te0), pred.predict_cost(f_te0)
    Qh_5_vis, Ch_5_vis = pred.predict_quality(f_te5), pred.predict_cost(f_te5)
    Q0_te, C0_te = rb0.Q[idx0[te_p]], rb0.C[idx0[te_p]]
    Q5_te, C5_te = rb5.Q[idx5[te_p]], rb5.C[idx5[te_p]]

    pq = rb0.Q[idx0[tr_p]].mean(axis=0)
    pc = rb0.C[idx0[tr_p]].mean(axis=0)
    c0, s0 = int(np.argmin(pc)), int(np.argmax(pq))
    pc5 = rb5.C[idx5[va_p]].mean(axis=0)

    bf, sched, T = 0.30, "mixed_uniform", 1500
    b5 = float(pc5[c0] + bf * (pc5[s0] - pc5[c0]))
    lam0_5 = calibrate_static_lambda(Qh_va, Ch_va, rb0.C[idx0[va_p]], b5, c0)

    for slice_id, is_req, variant_name, Qh_shift, Ch_shift, X_shift in [
        ("suite4_uniform_5shot_visible", True, "UniformShift_5shot_PromptVisible", Qh_5_vis, Ch_5_vis, f_te5["bicar_ctx"]),
        ("suite4_ext_uniform_5shot_hidden", False, "UniformShift_5shot_WrapperHidden", Qh_0, Ch_0, f_te0["bicar_ctx"]),
    ]:
        for seed in SEEDS:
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
                "slice_id": slice_id,
                "is_requested_slice": is_req,
                "control_type": variant_name,
                "dataset": "RouterBench-0to5shot",
                "budget_frac": bf,
                "schedule": sched,
                "seed": seed,
            }
            rows.extend(eval_stream_methods(st, X_ctx, b5, c0, s0, pq, pc5, lam0_5, hp, meta))

    # 4B: Pure_ID_Control on SPROUT-o3mini (b_frac=0.30, id_only, seeds=0..4)
    c0_sp, s0_sp = sp_fold["c0"], sp_fold["s0"]
    pc_sp, pq_sp = sp_fold["prior_c"], sp_fold["prior_q"]
    b_id = float(pc_sp[c0_sp] + bf * (pc_sp[s0_sp] - pc_sp[c0_sp]))
    lam0_id = calibrate_static_lambda(sp_fold["Qh_va"], sp_fold["Ch_va"], sp_fold["C_va"], b_id, c0_sp)
    for seed in SEEDS:
        st, X_ctx = make_stream_and_ctx(sp_fold, T=1500, pi_ood=0.0, schedule="id_only", seed=seed + 1100)
        meta = {
            "slice_id": "suite4_pure_id_sprout",
            "is_requested_slice": True,
            "control_type": "Pure_ID_Control",
            "dataset": "SPROUT-o3mini",
            "budget_frac": bf,
            "schedule": "id_only",
            "seed": seed,
        }
        rows.extend(eval_stream_methods(st, X_ctx, b_id, c0_sp, s0_sp, pq_sp, pc_sp, lam0_id, hp, meta))

    print(f"  [Repro Suite 4] Uniform 0->5shot (N={len(pairs)}) + Pure_ID_Control SPROUT done in {time.perf_counter()-t0:.2f}s")
    return pd.DataFrame(rows)


def compare_suite_df(
    suite_name: str,
    repro_df: pd.DataFrame,
    repro_csv: Path,
    primary_csv: Path,
    key_cols: List[str],
    methods_filter: List[str],
    only_requested_slices: bool,
) -> Dict[str, object]:
    """Exact cell-by-cell comparison of reproduced rows against primary CSV.

    Uses `float_precision='round_trip'` for exact IEEE-754 float64 parsing, and also
    verifies exact CSV text-string identity and records default C-parser max diff for transparency.
    """
    prim_df = pd.read_csv(primary_csv, float_precision="round_trip")
    prim_df_fast = pd.read_csv(primary_csv)
    sub = repro_df[repro_df["method"].isin(methods_filter)].copy()
    if only_requested_slices:
        sub = sub[sub["is_requested_slice"]].copy()

    merged = sub.merge(
        prim_df,
        on=key_cols,
        how="left",
        suffixes=("_repro", "_primary"),
        validate="one_to_one",
    )
    assert len(merged) == len(sub), f"Row count mismatch in {suite_name}: {len(merged)} vs {len(sub)}"

    # Confirm zero unmatched rows (every key exists in primary)
    unmatched = int(merged["mean_quality_primary"].isna().sum())
    assert unmatched == 0, f"Found {unmatched} unmatched rows in {suite_name}"

    # Verify exact serialized CSV string identity on the exact same subset
    r_str = pd.read_csv(repro_csv, dtype=str)
    r_str = r_str[r_str["method"].isin(methods_filter)].copy()
    if only_requested_slices:
        r_str = r_str[r_str["is_requested_slice"] == "True"].copy()
    p_str = pd.read_csv(primary_csv, dtype=str)
    m_str = r_str.merge(p_str, on=key_cols, how="left", suffixes=("_repro", "_primary"), validate="one_to_one")
    assert len(m_str) == len(sub)
    exact_csv_string_mismatches = int(
        sum(
            int(((m_str[f"{col}_repro"].fillna("")) != (m_str[f"{col}_primary"].fillna(""))).sum())
            for col in METRIC_COLS
        )
    )

    # Also compute default C-parser max diff (for transparency on pandas float parsing ULP)
    m_fast = sub.merge(
        prim_df_fast,
        on=key_cols,
        how="left",
        suffixes=("_repro", "_primary"),
        validate="one_to_one",
    )
    default_c_parser_max_abs_diff = 0.0
    for col in METRIC_COLS:
        a = m_fast[f"{col}_repro"].to_numpy(dtype=np.float64)
        b = m_fast[f"{col}_primary"].to_numpy(dtype=np.float64)
        fin = np.isfinite(a) & np.isfinite(b)
        if fin.any():
            default_c_parser_max_abs_diff = max(default_c_parser_max_abs_diff, float(np.abs(a[fin] - b[fin]).max()))

    total_cells = 0
    finite_cells = 0
    nan_matched_cells = 0
    nan_mismatch_cells = 0
    exact_zero_cells = 0
    below_1e12_cells = 0
    above_1e12_cells = 0
    max_abs_diff = 0.0
    max_rel_diff = 0.0
    worst_cell: Dict[str, object] = {}

    per_metric: Dict[str, Dict[str, float]] = {}
    per_method: Dict[str, Dict[str, float]] = {m: {"max_abs_diff": 0.0, "n_finite": 0} for m in methods_filter}
    per_slice: Dict[str, Dict[str, object]] = {}

    for col in METRIC_COLS:
        col_max_abs = 0.0
        col_n_fin = 0
        col_n_zero = 0
        col_n_nan_ok = 0
        col_n_nan_bad = 0

        r_vals = merged[f"{col}_repro"].to_numpy(dtype=np.float64)
        p_vals = merged[f"{col}_primary"].to_numpy(dtype=np.float64)
        methods_arr = merged["method"].to_numpy()
        slices_arr = merged["slice_id"].to_numpy()
        seeds_arr = merged["seed"].to_numpy()

        for i in range(len(merged)):
            rv = float(r_vals[i])
            pv = float(p_vals[i])
            sl = str(slices_arr[i])
            mth = str(methods_arr[i])
            if sl not in per_slice:
                per_slice[sl] = {
                    "n_rows": 0,
                    "n_finite_cells": 0,
                    "n_nan_matched": 0,
                    "n_nan_mismatch": 0,
                    "max_abs_diff": 0.0,
                }
            total_cells += 1
            r_nan = math.isnan(rv)
            p_nan = math.isnan(pv)
            if r_nan and p_nan:
                nan_matched_cells += 1
                col_n_nan_ok += 1
                per_slice[sl]["n_nan_matched"] += 1
                continue
            if r_nan != p_nan:
                nan_mismatch_cells += 1
                col_n_nan_bad += 1
                per_slice[sl]["n_nan_mismatch"] += 1
                continue

            ad = abs(rv - pv)
            rd = ad / max(abs(pv), 1e-15)
            finite_cells += 1
            col_n_fin += 1
            per_slice[sl]["n_finite_cells"] += 1
            if ad == 0.0:
                exact_zero_cells += 1
                col_n_zero += 1
            if ad < 1e-12:
                below_1e12_cells += 1
            else:
                above_1e12_cells += 1

            if ad > col_max_abs:
                col_max_abs = ad
            if ad > per_method[mth]["max_abs_diff"]:
                per_method[mth]["max_abs_diff"] = ad
            per_method[mth]["n_finite"] += 1
            if ad > per_slice[sl]["max_abs_diff"]:
                per_slice[sl]["max_abs_diff"] = ad
            if ad > max_abs_diff:
                max_abs_diff = ad
                worst_cell = {
                    "suite": suite_name,
                    "slice_id": sl,
                    "seed": int(seeds_arr[i]),
                    "method": mth,
                    "metric": col,
                    "repro_value": rv,
                    "primary_value": pv,
                    "abs_diff": ad,
                    "rel_diff": rd,
                }
            if rd > max_rel_diff:
                max_rel_diff = rd

        per_metric[col] = {
            "max_abs_diff": float(col_max_abs),
            "n_finite": int(col_n_fin),
            "n_exact_zero": int(col_n_zero),
            "n_nan_matched": int(col_n_nan_ok),
            "n_nan_mismatch": int(col_n_nan_bad),
        }

    # Count rows & 5-seed means per slice & method
    for sl, g_sl in merged.groupby("slice_id"):
        per_slice[str(sl)]["n_rows"] = int(len(g_sl))
        means_by_method: Dict[str, Dict[str, object]] = {}
        for mth in methods_filter:
            gm = g_sl[g_sl["method"] == mth]
            if len(gm) == 0:
                continue
            def _m(c: str) -> object:
                v = gm[c].mean()
                return None if pd.isna(v) else float(v)
            means_by_method[mth] = {
                "mean_quality_repro": _m("mean_quality_repro"),
                "mean_quality_primary": _m("mean_quality_primary"),
                "id_quality_repro": _m("id_quality_repro"),
                "id_quality_primary": _m("id_quality_primary"),
                "ood_quality_repro": _m("ood_quality_repro"),
                "ood_quality_primary": _m("ood_quality_primary"),
                "budget_ratio_repro": _m("budget_ratio_repro"),
                "budget_ratio_primary": _m("budget_ratio_primary"),
                "hard_cap_fallback_rate_repro": _m("hard_cap_fallback_rate_repro"),
                "log_cost_mae_raw_repro": _m("log_cost_mae_raw_repro"),
                "log_cost_mae_cal_repro": _m("log_cost_mae_cal_repro"),
            }
        per_slice[str(sl)]["seed_means"] = means_by_method
        if "BiCaR-Hier+PD" in means_by_method and "PD-Base" in means_by_method:
            per_slice[str(sl)]["delta_bicar_vs_pd_mean_quality"] = float(
                means_by_method["BiCaR-Hier+PD"]["mean_quality_repro"]
                - means_by_method["PD-Base"]["mean_quality_repro"]
            )
            if (
                means_by_method["BiCaR-Hier+PD"]["id_quality_repro"] is not None
                and means_by_method["PD-Base"]["id_quality_repro"] is not None
            ):
                per_slice[str(sl)]["delta_bicar_vs_pd_id_quality"] = float(
                    means_by_method["BiCaR-Hier+PD"]["id_quality_repro"]
                    - means_by_method["PD-Base"]["id_quality_repro"]
                )
            if (
                means_by_method["BiCaR-Hier+PD"]["ood_quality_repro"] is not None
                and means_by_method["PD-Base"]["ood_quality_repro"] is not None
            ):
                per_slice[str(sl)]["delta_bicar_vs_pd_ood_quality"] = float(
                    means_by_method["BiCaR-Hier+PD"]["ood_quality_repro"]
                    - means_by_method["PD-Base"]["ood_quality_repro"]
                )

    verdict = "REPRODUCED" if (nan_mismatch_cells == 0 and above_1e12_cells == 0) else "DISCREPANCY_FOUND"
    return {
        "suite": suite_name,
        "primary_csv": str(primary_csv.relative_to(ROOT)),
        "verdict": verdict,
        "n_rows_compared": int(len(merged)),
        "n_total_cells": int(total_cells),
        "n_finite_cells": int(finite_cells),
        "n_nan_matched_cells": int(nan_matched_cells),
        "n_nan_mismatch_cells": int(nan_mismatch_cells),
        "n_exact_zero_cells": int(exact_zero_cells),
        "n_below_1e12_cells": int(below_1e12_cells),
        "n_above_1e12_cells": int(above_1e12_cells),
        "exact_csv_string_mismatches": int(exact_csv_string_mismatches),
        "max_abs_diff": float(max_abs_diff),
        "max_rel_diff": float(max_rel_diff),
        "default_c_parser_max_abs_diff": float(default_c_parser_max_abs_diff),
        "worst_cell": worst_cell,
        "per_metric": per_metric,
        "per_method": per_method,
        "per_slice": per_slice,
    }


def aggregate_comparison(suite_reports: List[Dict[str, object]]) -> Dict[str, object]:
    max_abs = max((r["max_abs_diff"] for r in suite_reports), default=0.0)
    max_rel = max((r["max_rel_diff"] for r in suite_reports), default=0.0)
    max_fast = max((r["default_c_parser_max_abs_diff"] for r in suite_reports), default=0.0)
    worst = max(suite_reports, key=lambda r: r["max_abs_diff"])["worst_cell"]
    total_rows = sum(r["n_rows_compared"] for r in suite_reports)
    total_cells = sum(r["n_total_cells"] for r in suite_reports)
    total_finite = sum(r["n_finite_cells"] for r in suite_reports)
    total_nan_ok = sum(r["n_nan_matched_cells"] for r in suite_reports)
    total_nan_bad = sum(r["n_nan_mismatch_cells"] for r in suite_reports)
    total_zero = sum(r["n_exact_zero_cells"] for r in suite_reports)
    total_below = sum(r["n_below_1e12_cells"] for r in suite_reports)
    total_above = sum(r["n_above_1e12_cells"] for r in suite_reports)
    total_str_bad = sum(r["exact_csv_string_mismatches"] for r in suite_reports)
    verdict = "REPRODUCED" if (total_nan_bad == 0 and total_above == 0 and total_str_bad == 0) else "DISCREPANCY_FOUND"
    return {
        "verdict": verdict,
        "n_rows_compared": int(total_rows),
        "n_total_cells": int(total_cells),
        "n_finite_cells": int(total_finite),
        "n_nan_matched_cells": int(total_nan_ok),
        "n_nan_mismatch_cells": int(total_nan_bad),
        "n_exact_zero_cells": int(total_zero),
        "n_below_1e12_cells": int(total_below),
        "n_above_1e12_cells": int(total_above),
        "exact_csv_string_mismatches": int(total_str_bad),
        "max_abs_diff": float(max_abs),
        "max_rel_diff": float(max_rel),
        "default_c_parser_max_abs_diff": float(max_fast),
        "worst_cell": worst,
    }


def main() -> None:
    t_start = time.perf_counter()
    print("=== BiCaR Clean-Room Independent Reproduction (Agent A23) ===")
    protocol = load_frozen_protocol()
    hp = protocol["frozen_hyperparameters"]

    # 1. Load verified datasets directly through src/data/loaders.py
    t_load = time.perf_counter()
    sp = load_sprout_o3mini()
    rb0 = load_routerbench("0shot")
    print(
        f"Loaded datasets in {time.perf_counter()-t_load:.2f}s: "
        f"SPROUT-o3mini={sp.n_samples}x{sp.n_models}, RouterBench-0shot={rb0.n_samples}x{rb0.n_models}"
    )

    # 2. Clean-room execution across all 4 suites
    df_s1, sp_folds = run_suite1_slice(sp, hp)
    df_s2, rb_folds = run_suite2_slice(rb0, hp)
    df_s3 = run_suite3_slice(sp_folds["RAGBench"], rb_folds["MBPP"], hp)
    df_s4 = run_suite4_slice(rb0, sp_folds["RAGBench"], hp)

    # Save raw clean-room reproduced slice tables strictly inside validation/repro_run/
    df_s1.to_csv(REPRO_DIR / "repro_suite1.csv", index=False)
    df_s2.to_csv(REPRO_DIR / "repro_suite2.csv", index=False)
    df_s3.to_csv(REPRO_DIR / "repro_suite3.csv", index=False)
    df_s4.to_csv(REPRO_DIR / "repro_suite4.csv", index=False)

    # 3. Independent numerical verification of Theorems 1-3
    thm_res = verify_bicar_theorems_numerically(seed=42, n_mc=40000)

    # 4. Cell-by-cell comparison against primary results/metrics/main_suite{1,2,3,4}_*.csv
    suite_specs = [
        ("suite1_sprout", df_s1, REPRO_DIR / "repro_suite1.csv", METRICS_DIR / "main_suite1_sprout.csv", ["dataset", "ood_domain", "budget_frac", "schedule", "pi_ood", "seed", "method"]),
        ("suite2_routerbench", df_s2, REPRO_DIR / "repro_suite2.csv", METRICS_DIR / "main_suite2_routerbench.csv", ["dataset", "ood_domain", "budget_frac", "schedule", "pi_ood", "seed", "method"]),
        ("suite3_price_shocks", df_s3, REPRO_DIR / "repro_suite3.csv", METRICS_DIR / "main_suite3_price_shocks.csv", ["dataset", "shock_model", "shock_mult", "budget_frac", "seed", "method"]),
        ("suite4_controls", df_s4, REPRO_DIR / "repro_suite4.csv", METRICS_DIR / "main_suite4_controls.csv", ["control_type", "dataset", "budget_frac", "schedule", "seed", "method"]),
    ]

    core_reports = [
        compare_suite_df(name, df, repro_csv, csv_path, keys, CORE_METHODS, only_requested_slices=True)
        for name, df, repro_csv, csv_path, keys in suite_specs
    ]
    ext_reports = [
        compare_suite_df(name, df, repro_csv, csv_path, keys, EXTENDED_METHODS, only_requested_slices=False)
        for name, df, repro_csv, csv_path, keys in suite_specs
    ]

    core_agg = aggregate_comparison(core_reports)
    ext_agg = aggregate_comparison(ext_reports)
    elapsed = float(time.perf_counter() - t_start)

    summary = {
        "verifier_agent": "A23 (Team C — Clean-Room Independent Reproducer)",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "protocol_version": protocol["protocol_version"],
        "elapsed_sec": elapsed,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "VECLIB_MAXIMUM_THREADS": os.environ.get("VECLIB_MAXIMUM_THREADS"),
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
            "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
        },
        "datasets_loaded": {
            "SPROUT-o3mini": {"n_samples": sp.n_samples, "n_models": sp.n_models, "audit": sp.audit_info},
            "RouterBench-0shot": {"n_samples": rb0.n_samples, "n_models": rb0.n_models, "audit": rb0.audit_info},
        },
        "overall_verdict": core_agg["verdict"] if ext_agg["verdict"] == "REPRODUCED" else "DISCREPANCY_FOUND",
        "requested_core_4_methods_summary": core_agg,
        "requested_core_4_methods_by_suite": {r["suite"]: r for r in core_reports},
        "extended_all_8_methods_and_bonus_slices_summary": ext_agg,
        "extended_all_8_methods_and_bonus_slices_by_suite": {r["suite"]: r for r in ext_reports},
        "theorems_1_2_3_numerical_verification": thm_res,
    }

    diff_path = REPRO_DIR / "diff_summary.json"
    diff_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== CLEAN-ROOM CELL-BY-CELL COMPARISON SUMMARY ===")
    print(
        f"Requested 8 slices x 4 core methods: {core_agg['verdict']} | "
        f"rows={core_agg['n_rows_compared']} finite_cells={core_agg['n_finite_cells']} "
        f"exact_zero={core_agg['n_exact_zero_cells']} nan_matched={core_agg['n_nan_matched_cells']} "
        f"csv_str_mismatches={core_agg['exact_csv_string_mismatches']} "
        f"max_abs_diff={core_agg['max_abs_diff']:.3e} (fast_c_parser={core_agg['default_c_parser_max_abs_diff']:.3e})"
    )
    print(
        f"Extended 10 slices x 8 methods:      {ext_agg['verdict']} | "
        f"rows={ext_agg['n_rows_compared']} finite_cells={ext_agg['n_finite_cells']} "
        f"exact_zero={ext_agg['n_exact_zero_cells']} nan_matched={ext_agg['n_nan_matched_cells']} "
        f"csv_str_mismatches={ext_agg['exact_csv_string_mismatches']} "
        f"max_abs_diff={ext_agg['max_abs_diff']:.3e} (fast_c_parser={ext_agg['default_c_parser_max_abs_diff']:.3e})"
    )
    for r in core_reports:
        print(
            f"  [{r['suite']:20s}] {r['verdict']} | rows={r['n_rows_compared']:3d} "
            f"finite={r['n_finite_cells']:4d} exact_zero={r['n_exact_zero_cells']:4d} "
            f"csv_str_mismatches={r['exact_csv_string_mismatches']} max_abs_diff={r['max_abs_diff']:.3e}"
        )
    print(f"Saved diff summary to {diff_path} (total elapsed: {elapsed:.2f}s)")


if __name__ == "__main__":
    main()
