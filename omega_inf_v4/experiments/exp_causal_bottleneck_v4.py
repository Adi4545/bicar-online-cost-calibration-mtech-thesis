#!/usr/bin/env python3
"""Full 6-Factor Causal Bottleneck Decomposition & Hypothesis A-E Resolution (omega_inf_v4).

Evaluates across 5 benchmarks (R2-Bench, xRouteBench, LLMRouterBench-Frontier, SPROUT, RouterBench),
multiple regimes (ID, A1 Historical Tariffs, LODO Unseen Domains, LODO+5x Combined Shock),
horizons T in {300, 1000}, and 2 base backbones (ridge_dense, hgb), isolating ALL 6 factors:
  1. Old PredC + Old PredQ + Old Controller (eta=0.02)
  2. Old PredC + Old PredQ + Tuned Controller (pd_damped eta=0.005 & horizon_sqrt eta(T)=c/sqrt(T))
  3. Online Cost Calibrator (EWMA-PM) vs Old PredC (PD-Base) across Q tiers & Controllers
  4. Best Legitimate Train-Only Q (+ val calibration) + Tuned Controller
  5. Small Labelled Domain Probe (n=20, strictly disjoint, gross & net of inf+ann cost) + Tuned Controller
  6. Privileged E_Q_Proxy [ORACLE: Target-Domain Pooled] (exact leakage gap vs legitimate Q)
  7. TrueC [ORACLE], TrueQ_Outcome [ORACLE], and OfflineLP [ORACLE] at every Q tier

Strictly adheres to quarantine/firewall rules and keeps causal_bottleneck_v4.csv < 2.5 MB.
"""
from __future__ import annotations

import os
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import json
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

from src.data.loaders import (
    RoutingDataset,
    load_routerbench,
    load_sprout_with_tokens,
    make_lodo_splits,
)
from src.features.featurizer import PromptFeaturizer
from src.models.predictors import ExAnteRoutingPredictors
from src.routing.policies import (
    StreamBatch,
    build_stream,
    calibrate_static_lambda,
    solve_offline_lp_oracle,
)

from path_b.src.stats import (
    cluster_paired_stats,
    holm_bonferroni,
    matched_spend_pareto_delta,
)

from omega_inf_v2.src.fresh_loaders_v2 import infer_tariffs_train_only, load_llmrouterbench_frontier
from omega_inf_v3.src.fresh_loaders_v3 import load_r2bench_routerarena, load_xroutebench_memory_ts
from omega_inf_v3.src.historical_tariffs_v3 import build_historical_tariff_stream
from omega_inf_v3.src.mechanisms_v3 import matched_quality_dollar_savings
from omega_inf_v3.experiments.exp_d1_oracle_headroom import (
    compute_margin_diagnostics,
    eval_lp_policy_realized,
    fit_oof_eq_proxy,
)

from omega_inf_v4.src.controllers.horizon_pacing import (
    FROZEN_HORIZON_SQRT_C,
    run_horizon_policy,
)
from omega_inf_v4.src.predictors.quality_tournament import (
    QualityCalibrator,
    TournamentQualityPredictor,
)
from omega_inf_v4.src.adaptation.probe_adapter import (
    FewShotProbeAdapter,
    sample_probe_set,
    split_target_probe_and_eval_pools,
)

OUT_DIR = ROOT / "omega_inf_v4" / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

BUDGET_FRACS: Tuple[float, ...] = (0.05, 0.10, 0.20, 0.35, 0.50)
HORIZONS: Tuple[int, ...] = (300, 1000)
BACKBONES: Tuple[str, ...] = ("ridge_dense", "hgb")
N_SEEDS: int = 3

# Default finalized dev picks (overridable via CLI once dev tournaments freeze)
DEFAULT_PICKS = {
    "tuned_ctrl": "horizon_sqrt",       # dev winner from ctrl-scientist (c=0.08)
    "c_horizon": float(FROZEN_HORIZON_SQRT_C),
    "best_q_method": "ExtraTreesRegressor", # #1 dev winner from qual-scientist (+0.8875 pp)
    "best_q_cal": "none",               # uncalibrated won dev (+0.8875 vs +0.4860 intercept)
    "probe_n": 20,
    "probe_k": 5.0,                     # dev winner from probe-scientist (k*=5.0)
}


# ---------------------------------------------------------------------------
# Strict Non-Dev / Sealed Split Builders
# ---------------------------------------------------------------------------

def _split_50_15_35(ds: RoutingDataset, seed: int = 202) -> Dict[str, np.ndarray]:
    u_hashes = pd.Series(ds.prompt_hashes).unique()
    rng = np.random.default_rng(seed)
    rng.shuffle(u_hashes)
    n_u = len(u_hashes)
    n_tr = int(round(0.50 * n_u))
    n_va = int(round(0.15 * n_u))
    h_tr, h_va, h_te = set(u_hashes[:n_tr]), set(u_hashes[n_tr : n_tr + n_va]), set(u_hashes[n_tr + n_va :])
    tr = np.array([i for i in range(ds.n_samples) if ds.prompt_hashes[i] in h_tr], dtype=np.int64)
    va = np.array([i for i in range(ds.n_samples) if ds.prompt_hashes[i] in h_va], dtype=np.int64)
    te = np.array([i for i in range(ds.n_samples) if ds.prompt_hashes[i] in h_te], dtype=np.int64)
    assert len(h_tr & h_va) == 0 and len(h_tr & h_te) == 0 and len(h_va & h_te) == 0
    return {"id_train": tr, "id_val": va, "id_test": te}


def _split_frontier_heldout25(ds: RoutingDataset, dev_seed: int = 101) -> Dict[str, np.ndarray]:
    u_hashes = pd.Series(ds.prompt_hashes).unique()
    rng = np.random.default_rng(dev_seed)
    rng.shuffle(u_hashes)
    n_u = len(u_hashes)
    n_tr_all = int(round(0.50 * n_u))
    n_dv = int(round(0.25 * n_u))
    n_tr = int(round(0.80 * n_tr_all))
    h_tr = set(u_hashes[:n_tr])
    h_va = set(u_hashes[n_tr:n_tr_all])
    h_dv = set(u_hashes[n_tr_all : n_tr_all + n_dv])
    h_te = set(u_hashes[n_tr_all + n_dv :])
    tr = np.array([i for i in range(ds.n_samples) if ds.prompt_hashes[i] in h_tr], dtype=np.int64)
    va = np.array([i for i in range(ds.n_samples) if ds.prompt_hashes[i] in h_va], dtype=np.int64)
    te = np.array([i for i in range(ds.n_samples) if ds.prompt_hashes[i] in h_te], dtype=np.int64)
    assert len(h_te & h_dv) == 0 and len(h_te & h_tr) == 0 and len(h_te & h_va) == 0
    return {"id_train": tr, "id_val": va, "id_test": te}


def _pick_hike_arm(Q_tr: np.ndarray, C_tr: np.ndarray) -> int:
    pc = C_tr.mean(axis=0)
    pq = Q_tr.mean(axis=0)
    top_q = int(np.argmax(pq))
    top_c = int(np.argmax(pc))
    return top_q if pc[top_q] >= np.median(pc) else top_c


def _forced_fb_from_trace(c_real: np.ndarray, target_b: float, c_fallback: float) -> np.ndarray:
    T = len(c_real)
    cum_before = np.concatenate([[0.0], np.cumsum(c_real)[:-1]])
    rem_budget = float(target_b * T) - cum_before
    rem_steps = T - np.arange(T)
    return rem_budget <= (rem_steps - 1) * c_fallback + 0.5 * c_fallback


def _prepare_fold_bundle(
    dataset_name: str,
    fold_label: str,
    ds: RoutingDataset,
    sp: Dict[str, np.ndarray],
    sp_seed: int,
    best_q_method: str,
    best_q_cal: str,
    in_tok: Optional[np.ndarray] = None,
    out_tok: Optional[np.ndarray] = None,
    p_in_0: Optional[np.ndarray] = None,
    p_out_0: Optional[np.ndarray] = None,
) -> Dict[str, object]:
    """Fit train-only predictors, split disjoint probe/eval pools, and compute [ORACLE: EQ_Proxy]."""
    t0 = time.perf_counter()
    tr, va, te = sp["id_train"], sp["id_val"], sp["id_test"]
    oo = sp.get("ood_test", np.array([], dtype=np.int64))
    has_oo = len(oo) > 0

    h_trva = set(ds.prompt_hashes[tr]) | set(ds.prompt_hashes[va])
    assert len(h_trva & set(ds.prompt_hashes[te])) == 0
    if has_oo:
        assert len(h_trva & set(ds.prompt_hashes[oo])) == 0

    # Partition id_test (and ood_test if present) into strictly disjoint probe_pool vs eval_pool
    probe_pool_id, eval_pool_id = split_target_probe_and_eval_pools(
        te, ds.prompt_hashes, seed=sp_seed + 11, max_probe_pool=200, min_eval_keep=120
    )
    if has_oo:
        probe_pool_oo, eval_pool_oo = split_target_probe_and_eval_pools(
            oo, ds.prompt_hashes, seed=sp_seed + 17, max_probe_pool=200, min_eval_keep=120
        )
    else:
        probe_pool_oo, eval_pool_oo = np.array([], dtype=np.int64), np.array([], dtype=np.int64)

    pf = PromptFeaturizer(max_features=8000, svd_dim=40, ctx_svd_dim=8, random_state=sp_seed)
    f_tr = pf.fit_transform_all(ds.prompts[tr])
    f_va = pf.transform_all(ds.prompts[va])
    f_te = pf.transform_all(ds.prompts[te])
    f_oo = pf.transform_all(ds.prompts[oo]) if has_oo else None

    alpha = 10.0 if len(tr) < 1000 else 3.0
    pc = ds.C[tr].mean(axis=0)
    pq = ds.Q[tr].mean(axis=0)
    c0, s0 = int(np.argmin(pc)), int(np.argmax(pq))

    # Best Legitimate Train-Only Q Predictor (strictly fit on id_train, calibrated on id_val)
    q_best_pred = TournamentQualityPredictor(best_q_method, seed=sp_seed).fit(
        f_tr, ds.Q[tr], domains_train=ds.domains[tr]
    )
    q_best_cal = QualityCalibrator(mode=best_q_cal).fit(
        q_best_pred.predict_quality(f_va, domains=ds.domains[va]), ds.Q[va]
    )
    qbest_va = q_best_cal.transform(q_best_pred.predict_quality(f_va, domains=ds.domains[va]))
    qbest_te = q_best_cal.transform(q_best_pred.predict_quality(f_te, domains=ds.domains[te]))
    qbest_oo = q_best_cal.transform(q_best_pred.predict_quality(f_oo, domains=ds.domains[oo])) if has_oo else None

    # Old PredC + Old PredQ backbones (ridge_dense, hgb)
    preds_by_bb: Dict[str, Dict[str, np.ndarray]] = {}
    for bb in BACKBONES:
        pr = ExAnteRoutingPredictors(
            backbone=bb, alpha_q=alpha, alpha_c=alpha, n_ensemble=1, random_state=sp_seed
        ).fit(f_tr, ds.Q[tr], ds.C[tr])
        preds_by_bb[bb] = {
            "Qh_va": pr.predict_quality(f_va),
            "Ch_va": pr.predict_cost(f_va),
            "Qh_te": pr.predict_quality(f_te),
            "Ch_te": pr.predict_cost(f_te),
            "Qh_oo": pr.predict_quality(f_oo) if has_oo else pr.predict_quality(f_te),
            "Ch_oo": pr.predict_cost(f_oo) if has_oo else pr.predict_cost(f_te),
        }

    # Privileged [ORACLE: Target-Domain Pooled] E_Q_Proxy (excluding probe pools so probe never leaks)
    pool_parts = [tr, va, eval_pool_id]
    if has_oo:
        pool_parts.append(eval_pool_oo)
    pool_idx = np.unique(np.concatenate(pool_parts))
    eq_full = fit_oof_eq_proxy(ds.prompts, ds.domains, ds.subdatasets, ds.Q, pool_idx, n_splits=3, seed=sp_seed)

    # Map local positions inside te / oo for fast indexing
    te_pos = {int(g): k for k, g in enumerate(te)}
    oo_pos = {int(g): k for k, g in enumerate(oo)} if has_oo else {}

    def _sub_te(global_idx: np.ndarray) -> np.ndarray:
        return np.array([te_pos[int(g)] for g in global_idx], dtype=np.int64)

    def _sub_oo(global_idx: np.ndarray) -> np.ndarray:
        return np.array([oo_pos[int(g)] for g in global_idx], dtype=np.int64)

    if p_in_0 is None and in_tok is not None and out_tok is not None:
        p_in_0, p_out_0 = infer_tariffs_train_only(in_tok[tr], out_tok[tr], ds.C[tr])

    print(
        f"  [FOLD] {dataset_name}:{fold_label} (N_tr={len(tr)}, N_evID={len(eval_pool_id)}, "
        f"N_evOO={len(eval_pool_oo)}, M={ds.n_models}) in {time.perf_counter()-t0:.1f}s",
        flush=True,
    )
    return {
        "dataset": dataset_name,
        "fold_label": fold_label,
        "ds": ds,
        "sp_seed": sp_seed,
        "tr": tr, "va": va, "te": te, "oo": oo,
        "probe_pool_id": probe_pool_id, "eval_pool_id": eval_pool_id,
        "probe_pool_oo": probe_pool_oo, "eval_pool_oo": eval_pool_oo,
        "sub_probe_id": _sub_te(probe_pool_id), "sub_eval_id": _sub_te(eval_pool_id),
        "sub_probe_oo": _sub_oo(probe_pool_oo) if has_oo else np.array([], dtype=np.int64),
        "sub_eval_oo": _sub_oo(eval_pool_oo) if has_oo else np.array([], dtype=np.int64),
        "c0": c0, "s0": s0, "prior_c": pc, "prior_q": pq,
        "hike_arm": _pick_hike_arm(ds.Q[tr], ds.C[tr]),
        "C_va": ds.C[va], "Q_va": ds.Q[va], "EQ_va": eq_full[va],
        "Q_te": ds.Q[te], "C_te": ds.C[te], "EQ_te": eq_full[te], "X_te": f_te["bicar_ctx"],
        "Q_oo": ds.Q[oo] if has_oo else ds.Q[te],
        "C_oo": ds.C[oo] if has_oo else ds.C[te],
        "EQ_oo": eq_full[oo] if has_oo else eq_full[te],
        "X_oo": f_oo["bicar_ctx"] if has_oo else f_te["bicar_ctx"],
        "qbest_va": qbest_va, "qbest_te": qbest_te,
        "qbest_oo": qbest_oo if has_oo else qbest_te,
        "preds_by_bb": preds_by_bb,
        "in_tok": in_tok, "out_tok": out_tok,
    }


def _make_method_specs(tuned_ctrl: str, c_horizon: float) -> List[Dict[str, object]]:
    """Define the full factorial & oracle configuration suite."""
    eta_tuned = None if tuned_ctrl == "horizon_sqrt" else 0.005
    specs = [
        # 1. Old PredC + Old PredQ + Old Ctrl (eta=0.02)
        {"method": "OldPredC_OldQ_OldCtrl", "q_src": "old_q", "c_src": "pred_c", "cal": "PD-Base", "ctrl": "pd_base", "eta": 0.02, "oracle": "Deployable"},
        {"method": "EWMA_OldQ_OldCtrl", "q_src": "old_q", "c_src": "pred_c", "cal": "EWMA-PM", "ctrl": "pd_base", "eta": 0.02, "oracle": "Deployable"},
        # 2. Old PredC / EWMA + Old PredQ + Principled Tuned Controllers
        {"method": "OldPredC_OldQ_DampedCtrl", "q_src": "old_q", "c_src": "pred_c", "cal": "PD-Base", "ctrl": "pd_damped", "eta": 0.005, "oracle": "Deployable"},
        {"method": "OldPredC_OldQ_Fixed002Ctrl", "q_src": "old_q", "c_src": "pred_c", "cal": "PD-Base", "ctrl": "pd_fixed_tuned", "eta": 0.002, "oracle": "Deployable"},
        {"method": "OldPredC_OldQ_HorizonCtrl", "q_src": "old_q", "c_src": "pred_c", "cal": "PD-Base", "ctrl": "horizon_sqrt", "eta": None, "oracle": "Deployable"},
        {"method": "EWMA_OldQ_DampedCtrl", "q_src": "old_q", "c_src": "pred_c", "cal": "EWMA-PM", "ctrl": "pd_damped", "eta": 0.005, "oracle": "Deployable"},
        {"method": "EWMA_OldQ_Fixed002Ctrl", "q_src": "old_q", "c_src": "pred_c", "cal": "EWMA-PM", "ctrl": "pd_fixed_tuned", "eta": 0.002, "oracle": "Deployable"},
        {"method": "EWMA_OldQ_HorizonCtrl", "q_src": "old_q", "c_src": "pred_c", "cal": "EWMA-PM", "ctrl": "horizon_sqrt", "eta": None, "oracle": "Deployable"},
        # 3. Best Legitimate Train-Only Q + Tuned Controller (with Old PredC & EWMA)
        {"method": "OldPredC_BestTrainQ_TunedCtrl", "q_src": "best_train_q", "c_src": "pred_c", "cal": "PD-Base", "ctrl": tuned_ctrl, "eta": eta_tuned, "oracle": "Deployable"},
        {"method": "EWMA_BestTrainQ_TunedCtrl", "q_src": "best_train_q", "c_src": "pred_c", "cal": "EWMA-PM", "ctrl": tuned_ctrl, "eta": eta_tuned, "oracle": "Deployable"},
        # 4. Small Labelled Probe (n=20, disjoint) + Tuned Controller (Shrunk-Residual k* & Direct-Probe-Mean)
        {"method": "OldPredC_Probe20_OldQ_TunedCtrl", "q_src": "probe20_oldq", "c_src": "pred_c", "cal": "PD-Base", "ctrl": tuned_ctrl, "eta": eta_tuned, "oracle": "FewShot_Probe20"},
        {"method": "EWMA_Probe20_OldQ_TunedCtrl", "q_src": "probe20_oldq", "c_src": "pred_c", "cal": "EWMA-PM", "ctrl": tuned_ctrl, "eta": eta_tuned, "oracle": "FewShot_Probe20"},
        {"method": "EWMA_Probe20_BestQ_TunedCtrl", "q_src": "probe20_bestq", "c_src": "pred_c", "cal": "EWMA-PM", "ctrl": tuned_ctrl, "eta": eta_tuned, "oracle": "FewShot_Probe20"},
        {"method": "OldPredC_Probe20_DirectMean_TunedCtrl", "q_src": "probe20_direct", "c_src": "pred_c", "cal": "PD-Base", "ctrl": tuned_ctrl, "eta": eta_tuned, "oracle": "FewShot_Probe20"},
        {"method": "EWMA_Probe20_DirectMean_TunedCtrl", "q_src": "probe20_direct", "c_src": "pred_c", "cal": "EWMA-PM", "ctrl": tuned_ctrl, "eta": eta_tuned, "oracle": "FewShot_Probe20"},
        # 5. TrueC [ORACLE] crossed with Controllers & Q tiers (tests H_D interactions!)
        {"method": "TrueC_OldQ_OldCtrl", "q_src": "old_q", "c_src": "true_c", "cal": "PD-Base", "ctrl": "pd_base", "eta": 0.02, "oracle": "[ORACLE: TrueC]"},
        {"method": "TrueC_OldQ_TunedCtrl", "q_src": "old_q", "c_src": "true_c", "cal": "PD-Base", "ctrl": tuned_ctrl, "eta": eta_tuned, "oracle": "[ORACLE: TrueC]"},
        {"method": "TrueC_BestTrainQ_TunedCtrl", "q_src": "best_train_q", "c_src": "true_c", "cal": "PD-Base", "ctrl": tuned_ctrl, "eta": eta_tuned, "oracle": "[ORACLE: TrueC]"},
        {"method": "TrueC_Probe20_OldQ_TunedCtrl", "q_src": "probe20_oldq", "c_src": "true_c", "cal": "PD-Base", "ctrl": tuned_ctrl, "eta": eta_tuned, "oracle": "[ORACLE: TrueC+Probe20]"},
        # 6. Privileged E_Q_Proxy [ORACLE: Target-Domain Pooled]
        {"method": "OldPredC_EQProxy_TunedCtrl", "q_src": "eq_proxy", "c_src": "pred_c", "cal": "PD-Base", "ctrl": tuned_ctrl, "eta": eta_tuned, "oracle": "[ORACLE: EQ_Proxy]"},
        {"method": "EWMA_EQProxy_TunedCtrl", "q_src": "eq_proxy", "c_src": "pred_c", "cal": "EWMA-PM", "ctrl": tuned_ctrl, "eta": eta_tuned, "oracle": "[ORACLE: EQ_Proxy]"},
        {"method": "TrueC_EQProxy_TunedCtrl", "q_src": "eq_proxy", "c_src": "true_c", "cal": "PD-Base", "ctrl": tuned_ctrl, "eta": eta_tuned, "oracle": "[ORACLE: TrueC+EQ_Proxy]"},
        # 7. Outcome Oracle & OfflineLP [ORACLE] at every Q tier
        {"method": "OldPredC_TrueQOutcome_TunedCtrl", "q_src": "true_q", "c_src": "pred_c", "cal": "PD-Base", "ctrl": tuned_ctrl, "eta": eta_tuned, "oracle": "[ORACLE: TrueQ_Outcome]"},
        {"method": "TrueC_TrueQOutcome_TunedCtrl", "q_src": "true_q", "c_src": "true_c", "cal": "PD-Base", "ctrl": tuned_ctrl, "eta": eta_tuned, "oracle": "[ORACLE: TrueC+TrueQ]"},
        {"method": "OfflineLP_OldQ_TrueC", "q_src": "old_q", "c_src": "lp", "cal": "LP", "ctrl": "lp", "eta": None, "oracle": "[ORACLE: OfflineLP_OldQ]"},
        {"method": "OfflineLP_BestTrainQ_TrueC", "q_src": "best_train_q", "c_src": "lp", "cal": "LP", "ctrl": "lp", "eta": None, "oracle": "[ORACLE: OfflineLP_BestQ]"},
        {"method": "OfflineLP_EQProxy_TrueC", "q_src": "eq_proxy", "c_src": "lp", "cal": "LP", "ctrl": "lp", "eta": None, "oracle": "[ORACLE: OfflineLP_EQ]"},
        {"method": "OfflineLP_TrueCQ", "q_src": "true_q", "c_src": "lp", "cal": "LP", "ctrl": "lp", "eta": None, "oracle": "[ORACLE: OfflineLP_TrueCQ]"},
    ]
    return specs


def _evaluate_regime(args: Tuple[Dict[str, object], List[Tuple[str, bool, str, Optional[str]]], Dict[str, object]]) -> List[Dict[str, object]]:
    """Run all horizons, backbones, budgets, seeds, and factor configs for one fold + regime list."""
    fold, regimes, cfg = args
    ds: RoutingDataset = fold["ds"]
    pc, c0, s0 = fold["prior_c"], int(fold["c0"]), int(fold["s0"])
    c_fallback = float(pc[c0])
    M = ds.n_models
    models = list(ds.model_names)
    hike_arm = int(fold["hike_arm"])
    tuned_ctrl = str(cfg["tuned_ctrl"])
    c_horizon = float(cfg["c_horizon"])
    n_probe = int(cfg["probe_n"])
    probe_k = float(cfg["probe_k"])
    specs = _make_method_specs(tuned_ctrl, c_horizon)

    rows: List[Dict[str, object]] = []

    for reg_name, is_lodo, shock_kind, hist_scen in regimes:
        if is_lodo:
            eval_sub = fold["sub_eval_oo"]
            probe_pool_g = fold["probe_pool_oo"]
            eval_pool_g = fold["eval_pool_oo"]
            Q_base = fold["Q_oo"][eval_sub]
            C_base = fold["C_oo"][eval_sub]
            EQ_base = fold["EQ_oo"][eval_sub]
            Qbest_base = fold["qbest_oo"][eval_sub]
            X_base = fold["X_oo"][eval_sub]
            in_base = fold["in_tok"][fold["oo"]][eval_sub] if fold["in_tok"] is not None else None
            out_base = fold["out_tok"][fold["oo"]][eval_sub] if fold["out_tok"] is not None else None
            probe_global = fold["oo"]
            Q_probe_pool = fold["Q_oo"]
            C_probe_pool = fold["C_oo"]
            Qbest_probe_pool = fold["qbest_oo"]
            probe_sub_pool = fold["sub_probe_oo"]
            eval_sub_pool = fold["sub_eval_oo"]
        else:
            eval_sub = fold["sub_eval_id"]
            probe_pool_g = fold["probe_pool_id"]
            eval_pool_g = fold["eval_pool_id"]
            Q_base = fold["Q_te"][eval_sub]
            C_base = fold["C_te"][eval_sub]
            EQ_base = fold["EQ_te"][eval_sub]
            Qbest_base = fold["qbest_te"][eval_sub]
            X_base = fold["X_te"][eval_sub]
            in_base = fold["in_tok"][fold["te"]][eval_sub] if fold["in_tok"] is not None else None
            out_base = fold["out_tok"][fold["te"]][eval_sub] if fold["out_tok"] is not None else None
            probe_global = fold["te"]
            Q_probe_pool = fold["Q_te"]
            C_probe_pool = fold["C_te"]
            Qbest_probe_pool = fold["qbest_te"]
            probe_sub_pool = fold["sub_probe_id"]
            eval_sub_pool = fold["sub_eval_id"]

        z_zeros = np.zeros(len(Q_base), dtype=np.float64)
        e_zeros = np.zeros_like(Q_base)

        for bb in BACKBONES:
            pr = fold["preds_by_bb"][bb]
            Qh_all = pr["Qh_oo"] if is_lodo else pr["Qh_te"]
            Ch_all = pr["Ch_oo"] if is_lodo else pr["Ch_te"]
            Qh_base = Qh_all[eval_sub]
            Ch_base = Ch_all[eval_sub]

            for T in HORIZONS:
                t_shock = T // 3
                for bf in BUDGET_FRACS:
                    b = float(pc[c0] + bf * (pc[s0] - pc[c0]))
                    lam0_old = calibrate_static_lambda(pr["Qh_va"], pr["Ch_va"], fold["C_va"], b, c0)
                    lam0_best = calibrate_static_lambda(fold["qbest_va"], pr["Ch_va"], fold["C_va"], b, c0)
                    lam0_eq = calibrate_static_lambda(fold["EQ_va"], pr["Ch_va"], fold["C_va"], b, c0)
                    lam0_tq = calibrate_static_lambda(fold["Q_va"], pr["Ch_va"], fold["C_va"], b, c0)

                    # Accumulate over N_SEEDS
                    acc: Dict[str, Dict[str, List[float]]] = {
                        sp["method"]: {
                            "q": [], "c": [], "br": [], "std_lam": [], "fb": [],
                            "probe_inf": [], "err_all": [], "err_close": [], "err_far": [],
                            "pct_close": [], "share_err_close": [], "share_qloss_close": [],
                        }
                        for sp in specs
                    }

                    for seed in range(N_SEEDS):
                        st0 = build_stream(
                            Q_base, C_base, Qh_base, Ch_base, z_zeros, e_zeros,
                            Q_base, C_base, Qh_base, Ch_base, z_zeros, e_zeros,
                            T=T, pi_ood=0.0, schedule="id_only",
                            seed=1000 * fold["sp_seed"] + 100 * T + 10 * seed + int(round(bf * 100)),
                        )
                        idx = st0.indices
                        X_ctx = X_base[idx]
                        Qbest_st = Qbest_base[idx]
                        EQ_st = EQ_base[idx]

                        # Apply cost shift if any
                        C_cf = st0.C_true.copy()
                        if shock_kind == "hist" and hist_scen is not None:
                            assert in_base is not None and out_base is not None
                            C_cf, _ = build_historical_tariff_stream(
                                hist_scen, models, C_cf, in_base[idx], out_base[idx]
                            )
                        elif shock_kind == "sym5":
                            C_cf[t_shock:, hike_arm] *= 5.0

                        is_ood_arr = np.full(T, bool(is_lodo), dtype=bool)

                        # Strictly disjoint n=20 unique-hash probe draw for this seed
                        pr_rng = np.random.default_rng(77000 + 100 * fold["sp_seed"] + 17 * seed)
                        seen_h: set = set()
                        uniq_probe_local = []
                        for loc_i in probe_sub_pool:
                            hh = str(ds.prompt_hashes[probe_global[loc_i]])
                            if hh not in seen_h:
                                seen_h.add(hh)
                                uniq_probe_local.append(int(loc_i))
                        uniq_probe_arr = np.asarray(uniq_probe_local, dtype=np.int64)
                        sel_local = pr_rng.choice(uniq_probe_arr, size=min(n_probe, len(uniq_probe_arr)), replace=False)
                        # Assert zero prompt_hash overlap with eval_sub_pool
                        h_pr = set(str(x) for x in ds.prompt_hashes[probe_global[sel_local]])
                        h_ev = set(str(x) for x in ds.prompt_hashes[probe_global[eval_sub_pool]])
                        assert len(h_pr & h_ev) == 0, "Probe-eval prompt_hash overlap!"

                        ad_old = FewShotProbeAdapter(method="shrunk_residual", shrinkage_k=probe_k).fit(
                            Qh_all[sel_local], Q_probe_pool[sel_local], C_true_probe=C_probe_pool[sel_local]
                        )
                        ad_best = FewShotProbeAdapter(method="shrunk_residual", shrinkage_k=probe_k).fit(
                            Qbest_probe_pool[sel_local], Q_probe_pool[sel_local], C_true_probe=C_probe_pool[sel_local]
                        )
                        ad_dir = FewShotProbeAdapter(method="direct_probe_mean", shrinkage_k=0.0).fit(
                            Qh_all[sel_local], Q_probe_pool[sel_local], C_true_probe=C_probe_pool[sel_local]
                        )
                        Qprobe_old_st = ad_old.transform_quality(st0.Q_hat, clip_01=False)
                        Qprobe_best_st = ad_best.transform_quality(Qbest_st, clip_01=False)
                        Qprobe_dir_st = ad_dir.transform_quality(st0.Q_hat, clip_01=False)
                        probe_inf_usd = float(ad_old.probe_inf_cost_usd)

                        q_map = {
                            "old_q": (st0.Q_hat, lam0_old),
                            "best_train_q": (Qbest_st, lam0_best),
                            "probe20_oldq": (Qprobe_old_st, lam0_old),
                            "probe20_bestq": (Qprobe_best_st, lam0_best),
                            "probe20_direct": (Qprobe_dir_st, lam0_old),
                            "eq_proxy": (EQ_st, lam0_eq),
                            "true_q": (st0.Q_true, lam0_tq),
                        }

                        # Run TrueC+TrueQ reference first for close-call error decomposition
                        st_tcq = StreamBatch(idx, is_ood_arr, st0.Q_true, C_cf, st0.Q_true, C_cf, st0.z_ood, st0.ens_std, reg_name, float(is_lodo), seed)
                        res_tcq = run_horizon_policy(
                            st_tcq, X_ctx, b, c0, pc, lam0_tq,
                            cost_calibrator_name="PD-Base",
                            controller=tuned_ctrl,
                            eta=None if tuned_ctrl == "horizon_sqrt" else 0.005,
                            c_horizon=c_horizon,
                        )
                        ref_tcq_ch = np.asarray(res_tcq["chosen"], dtype=np.int64)

                        st_tc = StreamBatch(idx, is_ood_arr, st0.Q_true, C_cf, st0.Q_hat, C_cf, st0.z_ood, st0.ens_std, reg_name, float(is_lodo), seed)
                        res_tc = run_horizon_policy(
                            st_tc, X_ctx, b, c0, pc, lam0_old,
                            cost_calibrator_name="PD-Base",
                            controller=tuned_ctrl,
                            eta=None if tuned_ctrl == "horizon_sqrt" else 0.005,
                            c_horizon=c_horizon,
                        )
                        ref_tc_ch = np.asarray(res_tc["chosen"], dtype=np.int64)

                        for sp_cfg in specs:
                            mname = str(sp_cfg["method"])
                            q_arr, lam0 = q_map[str(sp_cfg["q_src"])]
                            c_src = str(sp_cfg["c_src"])

                            if c_src == "lp":
                                lp_res = eval_lp_policy_realized(q_arr, C_cf, st0.Q_true, b)
                                q_mean = float(lp_res["quality"])
                                c_mean = float(lp_res["cost"])
                                acc[mname]["q"].append(q_mean)
                                acc[mname]["c"].append(c_mean)
                                acc[mname]["br"].append(c_mean / max(b, 1e-12))
                                acc[mname]["std_lam"].append(0.0)
                                acc[mname]["fb"].append(0.0)
                                acc[mname]["probe_inf"].append(0.0)
                                continue

                            c_sel = C_cf if c_src == "true_c" else st0.C_hat
                            if mname == "TrueC_TrueQOutcome_TunedCtrl":
                                res = res_tcq
                            elif mname == "TrueC_OldQ_TunedCtrl":
                                res = res_tc
                            else:
                                st_run = StreamBatch(
                                    idx, is_ood_arr, st0.Q_true, C_cf, q_arr, c_sel,
                                    st0.z_ood, st0.ens_std, reg_name, float(is_lodo), seed,
                                )
                                res = run_horizon_policy(
                                    st_run, X_ctx, b, c0, pc, lam0,
                                    cost_calibrator_name=str(sp_cfg["cal"]),
                                    controller=str(sp_cfg["ctrl"]),
                                    eta=sp_cfg["eta"],
                                    c_horizon=c_horizon,
                                )

                            acc[mname]["q"].append(float(res["mean_quality"]))
                            acc[mname]["c"].append(float(res["mean_cost"]))
                            acc[mname]["br"].append(float(res["budget_ratio"]))
                            acc[mname]["std_lam"].append(float(res["std_lambda"]))
                            acc[mname]["fb"].append(float(res["hard_cap_fallback_rate"]))
                            p_cost = probe_inf_usd if "probe20" in str(sp_cfg["q_src"]) else 0.0
                            acc[mname]["probe_inf"].append(p_cost)

                            # Close-call margin diagnostics on key diagnostic configurations
                            if mname in (
                                "OldPredC_OldQ_OldCtrl",
                                "OldPredC_OldQ_DampedCtrl",
                                "OldPredC_OldQ_HorizonCtrl",
                                "EWMA_OldQ_HorizonCtrl",
                                "EWMA_BestTrainQ_TunedCtrl",
                                "EWMA_Probe20_OldQ_TunedCtrl",
                                "TrueC_OldQ_TunedCtrl",
                                "EWMA_EQProxy_TunedCtrl",
                                "TrueC_EQProxy_TunedCtrl",
                            ):
                                fb_mask = _forced_fb_from_trace(np.asarray(res["c_real"]), b, c_fallback)
                                md = compute_margin_diagnostics(
                                    q_arr, c_sel, q_arr, st0.Q_true,
                                    np.asarray(res["chosen"], dtype=np.int64),
                                    np.asarray(res["lam_trace"], dtype=np.float64),
                                    fb_mask, ref_tcq_ch, ref_tc_ch,
                                )
                                acc[mname]["err_all"].append(md["err_rate_vs_truecq_all"])
                                acc[mname]["err_close"].append(md["err_rate_vs_truecq_close_score"])
                                acc[mname]["err_far"].append(md["err_rate_vs_truecq_far_score"])
                                acc[mname]["pct_close"].append(md["pct_close_score_005"])
                                acc[mname]["share_err_close"].append(md["share_err_on_close_score_pct"])
                                acc[mname]["share_qloss_close"].append(md["share_net_qloss_on_close_score_pct"])

                    # Emit 1 aggregated row per (dataset, fold_label, regime, T, backbone, bf, method)
                    for sp_cfg in specs:
                        mname = str(sp_cfg["method"])
                        d = acc[mname]
                        mc = float(np.mean(d["c"]))
                        pinf = float(np.mean(d["probe_inf"]))
                        is_probe = "probe20" in str(sp_cfg["q_src"])
                        n_evals_p = int(n_probe * M) if is_probe else 0

                        def _nanmean(vals: List[float]) -> float:
                            arr = np.asarray(vals, dtype=np.float64)
                            arr = arr[np.isfinite(arr)]
                            return round(float(arr.mean()), 2) if len(arr) > 0 else np.nan

                        rows.append({
                            "dataset": fold["dataset"],
                            "fold": fold["fold_label"],
                            "regime": reg_name,
                            "is_lodo": int(is_lodo),
                            "has_shock": int(shock_kind != "none"),
                            "T": int(T),
                            "backbone": bb,
                            "budget_frac": round(float(bf), 2),
                            "target_b": float(f"{b:.6g}"),
                            "method": mname,
                            "oracle_tag": sp_cfg["oracle"],
                            "mean_quality": round(float(np.mean(d["q"])), 5),
                            "mean_cost": float(f"{mc:.6g}"),
                            "probe_inf_usd": float(f"{pinf:.6g}"),
                            "n_probe_evals": n_evals_p,
                            "budget_ratio": round(float(np.mean(d["br"])), 4),
                            "max_br": round(float(np.max(d["br"])), 4),
                            "std_lambda": round(float(np.mean(d["std_lam"])), 2),
                            "fb_rate": round(float(np.mean(d["fb"])), 4),
                            "pct_close005": _nanmean(d["pct_close"]),
                            "err_vs_tcq_all": _nanmean(d["err_all"]),
                            "err_vs_tcq_close": _nanmean(d["err_close"]),
                            "err_vs_tcq_far": _nanmean(d["err_far"]),
                            "share_err_close": _nanmean(d["share_err_close"]),
                            "share_qloss_close": _nanmean(d["share_qloss_close"]),
                        })
    return rows


# ---------------------------------------------------------------------------
# Analysis: Main Effects, Non-Additive Interactions & Hypotheses A-E
# ---------------------------------------------------------------------------

def analyze_causal_decomposition(df: pd.DataFrame) -> Dict[str, object]:
    """Compute matched-spend Pareto decomposition, dollar savings, interactions, and Holm tests."""
    df = df.copy()
    if "net_cost_cann000" not in df.columns:
        df["net_cost_cann000"] = df["mean_cost"] + df["probe_inf_usd"] / df["T"]
        df["net_cost_cann001"] = df["mean_cost"] + (df["probe_inf_usd"] + 0.01 * df["n_probe_evals"]) / df["T"]
        df["net_cost_cann010"] = df["mean_cost"] + (df["probe_inf_usd"] + 0.10 * df["n_probe_evals"]) / df["T"]
    curve_keys = ["dataset", "fold", "regime", "is_lodo", "has_shock", "T", "backbone"]
    prows: List[Dict[str, object]] = []

    for gvals, g in df.groupby(curve_keys, sort=False):
        gdict = dict(zip(curve_keys, gvals))

        def _curve(mname: str, cost_col: str = "mean_cost") -> Tuple[np.ndarray, np.ndarray]:
            sub = g[g["method"] == mname].sort_values("budget_frac")
            return sub[cost_col].to_numpy(dtype=np.float64), sub["mean_quality"].to_numpy(dtype=np.float64)

        def _dp(cand: str, ref: str, cost_col: str = "mean_cost") -> float:
            sc, qc = _curve(cand, cost_col)
            sr, qr = _curve(ref, "mean_cost")
            if len(sc) < 2 or len(sr) < 2:
                return float("nan")
            return matched_spend_pareto_delta(sc, qc, sr, qr, n_grid=100) * 100.0

        def _sav(cand: str, ref: str, cost_col: str = "mean_cost") -> Tuple[float, float]:
            sc, qc = _curve(cand, cost_col)
            sr, qr = _curve(ref, "mean_cost")
            if len(sc) < 2 or len(sr) < 2:
                return float("nan"), float("nan")
            res = matched_quality_dollar_savings(sc, qc, sr, qr)
            return float(res["pct_cost_saved"]), float(res["usd_saved_per_1k"])

        # Base Anchor: OldPredC_OldQ_OldCtrl
        base_ref = "OldPredC_OldQ_OldCtrl"
        ewma_old = "EWMA_OldQ_OldCtrl"

        # Controller main effects (holding OldPredC & OldQ fixed)
        dp_damped_vs_old = _dp("OldPredC_OldQ_DampedCtrl", base_ref)
        dp_horiz_vs_old = _dp("OldPredC_OldQ_HorizonCtrl", base_ref)
        dp_ewma_damp_vs_old = _dp("EWMA_OldQ_DampedCtrl", ewma_old)
        dp_ewma_horiz_vs_old = _dp("EWMA_OldQ_HorizonCtrl", ewma_old)
        dp_ewma_horiz_vs_damp = _dp("EWMA_OldQ_HorizonCtrl", "EWMA_OldQ_DampedCtrl")
        dp_lp_oldq_vs_tc = _dp("OfflineLP_OldQ_TrueC", "TrueC_OldQ_TunedCtrl")

        # Cost Calibration & TrueC effects across Q tiers
        dp_ewma_on_oldq = _dp("EWMA_OldQ_HorizonCtrl", "OldPredC_OldQ_HorizonCtrl")
        dp_ewma_on_bestq = _dp("EWMA_BestTrainQ_TunedCtrl", "OldPredC_BestTrainQ_TunedCtrl")
        dp_ewma_on_probe = _dp("EWMA_Probe20_OldQ_TunedCtrl", "OldPredC_Probe20_OldQ_TunedCtrl")
        dp_ewma_on_eq = _dp("EWMA_EQProxy_TunedCtrl", "OldPredC_EQProxy_TunedCtrl")

        dp_truec_oldctrl = _dp("TrueC_OldQ_OldCtrl", base_ref)
        dp_truec_oldq = _dp("TrueC_OldQ_TunedCtrl", "OldPredC_OldQ_HorizonCtrl")
        dp_truec_bestq = _dp("TrueC_BestTrainQ_TunedCtrl", "OldPredC_BestTrainQ_TunedCtrl")
        dp_truec_probe = _dp("TrueC_Probe20_OldQ_TunedCtrl", "OldPredC_Probe20_OldQ_TunedCtrl")
        dp_truec_eq = _dp("TrueC_EQProxy_TunedCtrl", "OldPredC_EQProxy_TunedCtrl")
        dp_truec_trueq = _dp("TrueC_TrueQOutcome_TunedCtrl", "OldPredC_TrueQOutcome_TunedCtrl")

        # Quality main effects (at Tuned Controller + EWMA-PM, and vs OldCtrl baseline)
        dp_bestq_vs_oldq = _dp("EWMA_BestTrainQ_TunedCtrl", "EWMA_OldQ_HorizonCtrl")
        dp_probe_gross_vs_oldq = _dp("EWMA_Probe20_OldQ_TunedCtrl", "EWMA_OldQ_HorizonCtrl")
        dp_probe_net000_vs_oldq = _dp("EWMA_Probe20_OldQ_TunedCtrl", "EWMA_OldQ_HorizonCtrl", "net_cost_cann000")
        dp_probe_net001_vs_oldq = _dp("EWMA_Probe20_OldQ_TunedCtrl", "EWMA_OldQ_HorizonCtrl", "net_cost_cann001")
        dp_probe_net010_vs_oldq = _dp("EWMA_Probe20_OldQ_TunedCtrl", "EWMA_OldQ_HorizonCtrl", "net_cost_cann010")
        dp_probe_best_vs_best = _dp("EWMA_Probe20_BestQ_TunedCtrl", "EWMA_BestTrainQ_TunedCtrl")
        dp_probe_direct_gross = _dp("EWMA_Probe20_DirectMean_TunedCtrl", "EWMA_OldQ_HorizonCtrl")
        dp_probe_direct_net000 = _dp("EWMA_Probe20_DirectMean_TunedCtrl", "EWMA_OldQ_HorizonCtrl", "net_cost_cann000")
        dp_probe_direct_net001 = _dp("EWMA_Probe20_DirectMean_TunedCtrl", "EWMA_OldQ_HorizonCtrl", "net_cost_cann001")

        # Oracle Quality & Target-Domain Leakage Gap
        dp_eq_vs_oldq = _dp("EWMA_EQProxy_TunedCtrl", "EWMA_OldQ_HorizonCtrl")
        dp_eq_vs_bestq = _dp("EWMA_EQProxy_TunedCtrl", "EWMA_BestTrainQ_TunedCtrl")
        dp_eq_vs_probe = _dp("EWMA_EQProxy_TunedCtrl", "EWMA_Probe20_OldQ_TunedCtrl")
        dp_trueq_vs_oldq = _dp("OldPredC_TrueQOutcome_TunedCtrl", "OldPredC_OldQ_HorizonCtrl")
        dp_trueq_vs_eq = _dp("OldPredC_TrueQOutcome_TunedCtrl", "OldPredC_EQProxy_TunedCtrl")

        # Total Cumulative Gains vs Legacy OldPredC_OldQ_OldCtrl
        dp_ewma_horiz_tot = _dp("EWMA_OldQ_HorizonCtrl", base_ref)
        dp_bestq_tot = _dp("EWMA_BestTrainQ_TunedCtrl", base_ref)
        dp_probe_gross_tot = _dp("EWMA_Probe20_OldQ_TunedCtrl", base_ref)
        dp_probe_net000_tot = _dp("EWMA_Probe20_OldQ_TunedCtrl", base_ref, "net_cost_cann000")
        dp_eq_tot = _dp("EWMA_EQProxy_TunedCtrl", base_ref)
        dp_truecq_tot = _dp("TrueC_TrueQOutcome_TunedCtrl", base_ref)
        dp_lptcq_tot = _dp("OfflineLP_TrueCQ", base_ref)
        dp_lp_ctrl_gap = _dp("OfflineLP_TrueCQ", "TrueC_TrueQOutcome_TunedCtrl")

        # Dollar savings at matched quality
        pct_sav_horiz, usd_sav_horiz = _sav("EWMA_OldQ_HorizonCtrl", ewma_old)
        pct_sav_bestq, usd_sav_bestq = _sav("EWMA_BestTrainQ_TunedCtrl", "EWMA_OldQ_HorizonCtrl")
        pct_sav_probe_g, usd_sav_probe_g = _sav("EWMA_Probe20_OldQ_TunedCtrl", "EWMA_OldQ_HorizonCtrl")
        pct_sav_probe_n0, usd_sav_probe_n0 = _sav("EWMA_Probe20_OldQ_TunedCtrl", "EWMA_OldQ_HorizonCtrl", "net_cost_cann000")

        # Non-additive interactions:
        # 1) Controller x CostCal interaction = (EWMA+Horizon - OldPredC+OldCtrl) - [(EWMA+OldCtrl - Old) + (OldPredC+Horizon - Old)]
        dp_ewma_only_oldctrl = _dp(ewma_old, base_ref)
        inter_ctrl_cal = dp_ewma_horiz_tot - (dp_ewma_only_oldctrl + dp_horiz_vs_old)
        # 2) TrueC x BestTrainQ interaction = (TrueC+BestQ - OldPredC+OldQ_Tuned) - (TrueC_OldQ + BestQ_OldPredC)
        dp_joint_tc_bestq = _dp("TrueC_BestTrainQ_TunedCtrl", "OldPredC_OldQ_HorizonCtrl")
        dp_bestq_oldc = _dp("OldPredC_BestTrainQ_TunedCtrl", "OldPredC_OldQ_HorizonCtrl")
        inter_tc_bestq = dp_joint_tc_bestq - (dp_truec_oldq + dp_bestq_oldc)
        # 3) TrueC x EQ_Proxy interaction
        dp_joint_tc_eq = _dp("TrueC_EQProxy_TunedCtrl", "OldPredC_OldQ_HorizonCtrl")
        dp_eq_oldc = _dp("OldPredC_EQProxy_TunedCtrl", "OldPredC_OldQ_HorizonCtrl")
        inter_tc_eq = dp_joint_tc_eq - (dp_truec_oldq + dp_eq_oldc)
        # 4) TrueC x TrueQ_Outcome interaction
        dp_joint_tc_tq = _dp("TrueC_TrueQOutcome_TunedCtrl", "OldPredC_OldQ_HorizonCtrl")
        inter_tc_tq = dp_joint_tc_tq - (dp_truec_oldq + dp_trueq_vs_oldq)

        # std_lambda & budget_ratio diagnostics
        def _mean_col(mname: str, col: str) -> float:
            sub = g[g["method"] == mname]
            return float(sub[col].mean()) if len(sub) > 0 else float("nan")

        prows.append({
            **gdict,
            "dp_damped_vs_old": dp_damped_vs_old,
            "dp_horiz_vs_old": dp_horiz_vs_old,
            "dp_ewma_damp_vs_old": dp_ewma_damp_vs_old,
            "dp_ewma_horiz_vs_old": dp_ewma_horiz_vs_old,
            "dp_ewma_horiz_vs_damp": dp_ewma_horiz_vs_damp,
            "dp_lp_oldq_vs_tc": dp_lp_oldq_vs_tc,
            "dp_ewma_on_oldq": dp_ewma_on_oldq,
            "dp_ewma_on_bestq": dp_ewma_on_bestq,
            "dp_ewma_on_probe": dp_ewma_on_probe,
            "dp_ewma_on_eq": dp_ewma_on_eq,
            "dp_truec_oldctrl": dp_truec_oldctrl,
            "dp_truec_oldq": dp_truec_oldq,
            "dp_truec_bestq": dp_truec_bestq,
            "dp_truec_probe": dp_truec_probe,
            "dp_truec_eq": dp_truec_eq,
            "dp_truec_trueq": dp_truec_trueq,
            "dp_bestq_vs_oldq": dp_bestq_vs_oldq,
            "dp_probe_gross_vs_oldq": dp_probe_gross_vs_oldq,
            "dp_probe_net000_vs_oldq": dp_probe_net000_vs_oldq,
            "dp_probe_net001_vs_oldq": dp_probe_net001_vs_oldq,
            "dp_probe_net010_vs_oldq": dp_probe_net010_vs_oldq,
            "dp_probe_best_vs_best": dp_probe_best_vs_best,
            "dp_probe_direct_gross": dp_probe_direct_gross,
            "dp_probe_direct_net000": dp_probe_direct_net000,
            "dp_probe_direct_net001": dp_probe_direct_net001,
            "dp_eq_vs_oldq": dp_eq_vs_oldq,
            "dp_eq_vs_bestq": dp_eq_vs_bestq,
            "dp_eq_vs_probe": dp_eq_vs_probe,
            "dp_trueq_vs_oldq": dp_trueq_vs_oldq,
            "dp_trueq_vs_eq": dp_trueq_vs_eq,
            "dp_ewma_horiz_tot": dp_ewma_horiz_tot,
            "dp_bestq_tot": dp_bestq_tot,
            "dp_probe_gross_tot": dp_probe_gross_tot,
            "dp_probe_net000_tot": dp_probe_net000_tot,
            "dp_eq_tot": dp_eq_tot,
            "dp_truecq_tot": dp_truecq_tot,
            "dp_lptcq_tot": dp_lptcq_tot,
            "dp_lp_ctrl_gap": dp_lp_ctrl_gap,
            "pct_sav_horiz": pct_sav_horiz,
            "usd_sav_horiz": usd_sav_horiz,
            "pct_sav_bestq": pct_sav_bestq,
            "pct_sav_probe_g": pct_sav_probe_g,
            "pct_sav_probe_n0": pct_sav_probe_n0,
            "inter_ctrl_cal": inter_ctrl_cal,
            "inter_tc_bestq": inter_tc_bestq,
            "inter_tc_eq": inter_tc_eq,
            "inter_tc_tq": inter_tc_tq,
            "std_lam_old": _mean_col(ewma_old, "std_lambda"),
            "std_lam_damp": _mean_col("EWMA_OldQ_DampedCtrl", "std_lambda"),
            "std_lam_horiz": _mean_col("EWMA_OldQ_HorizonCtrl", "std_lambda"),
            "std_lam_bestq": _mean_col("EWMA_BestTrainQ_TunedCtrl", "std_lambda"),
            "std_lam_eq": _mean_col("EWMA_EQProxy_TunedCtrl", "std_lambda"),
            "br_old": _mean_col(ewma_old, "budget_ratio"),
            "br_horiz": _mean_col("EWMA_OldQ_HorizonCtrl", "budget_ratio"),
        })

    pdf = pd.DataFrame(prows)

    # Pre-registered hypothesis tests across key contrasts (Wilcoxon + bootstrap CI + Holm)
    tests_spec = [
        ("H_A1_Ctrl_Damped_vs_OldCtrl_EWMA", "dp_ewma_damp_vs_old", None),
        ("H_A2_Ctrl_Horizon_vs_OldCtrl_EWMA", "dp_ewma_horiz_vs_old", None),
        ("H_A3_Ctrl_Horizon_vs_Damped_EWMA_T300", "dp_ewma_horiz_vs_damp", pdf["T"] == 300),
        ("H_B1_BestTrainQ_vs_OldQ_All", "dp_bestq_vs_oldq", None),
        ("H_B2_BestTrainQ_vs_OldQ_LODO", "dp_bestq_vs_oldq", pdf["is_lodo"] == 1),
        ("H_B3_BestTrainQ_vs_OldQ_ID", "dp_bestq_vs_oldq", pdf["is_lodo"] == 0),
        ("H_C1_Probe20_Gross_vs_OldQ_LODO", "dp_probe_gross_vs_oldq", pdf["is_lodo"] == 1),
        ("H_C2_Probe20_Net000_vs_OldQ_LODO_T1000", "dp_probe_net000_vs_oldq", (pdf["is_lodo"] == 1) & (pdf["T"] == 1000)),
        ("H_C3_Probe20_Net001_vs_OldQ_LODO_T1000", "dp_probe_net001_vs_oldq", (pdf["is_lodo"] == 1) & (pdf["T"] == 1000)),
        ("H_D1_EWMA_vs_PD_On_BestTrainQ_Shock", "dp_ewma_on_bestq", pdf["has_shock"] == 1),
        ("H_D2_TrueC_vs_OldPredC_On_BestTrainQ", "dp_truec_bestq", None),
        ("H_E1_EQProxy_vs_BestTrainQ_LODO_LeakGap", "dp_eq_vs_bestq", pdf["is_lodo"] == 1),
        ("H_E2_TrueQOutcome_vs_EQProxy", "dp_trueq_vs_eq", None),
    ]
    t_rows: List[Dict[str, object]] = []
    pvals: List[float] = []
    for tname, col, mask in tests_spec:
        sub = pdf if mask is None else pdf[mask]
        vals = sub[col].to_numpy(dtype=np.float64)
        vals = vals[np.isfinite(vals)]
        st = cluster_paired_stats(vals, np.zeros_like(vals), n_boot=5000, seed=42)
        pvals.append(float(st.get("wilcoxon_p", 1.0)))
        t_rows.append({"test": tname, **st})
    holm_p = holm_bonferroni(pvals)
    for r, hp in zip(t_rows, holm_p):
        r["p_holm"] = float(hp)

    # Margin summary table
    m_cols = ["pct_close005", "err_vs_tcq_all", "err_vs_tcq_close", "err_vs_tcq_far", "share_err_close", "share_qloss_close"]
    margin_df = df.dropna(subset=["err_vs_tcq_all"]).groupby(["method", "is_lodo"], as_index=False)[m_cols].mean()

    summary = {
        "n_curves": int(len(pdf)),
        "pdf": pdf,
        "grand_means": pdf.mean(numeric_only=True).to_dict(),
        "by_lodo": pdf.groupby("is_lodo").mean(numeric_only=True).to_dict(),
        "by_shock": pdf.groupby("has_shock").mean(numeric_only=True).to_dict(),
        "by_horizon": pdf.groupby("T").mean(numeric_only=True).to_dict(),
        "by_dataset": pdf.groupby("dataset").mean(numeric_only=True).to_dict(),
        "tests": t_rows,
        "margin_summary": margin_df.to_dict(orient="records"),
    }
    return summary


# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------

def _run_dataset_worker(args: Tuple[str, Dict[str, object]]) -> List[Dict[str, object]]:
    """Load one dataset, prepare its folds, and evaluate all regimes in parallel."""
    ds_key, cfg = args
    t_ds = time.perf_counter()
    fold_specs = []
    if ds_key == "SPROUT":
        ds, in_t, out_t, pin0, pout0 = load_sprout_with_tokens()
        fold_specs.append((
            "SPROUT-o3mini", "RAGBench", ds,
            make_lodo_splits(ds, "RAGBench", seed=202, train_frac=0.60, val_frac=0.20),
            202, in_t, out_t, pin0, pout0,
            [("ID", False, "none", None), ("A1_GPT4o_Cut", False, "hist", "SPROUT_Hist_Aug2024_GPT4o_Cut"),
             ("LODO_RAGBench", True, "none", None), ("LODO_RAGBench_5x", True, "sym5", None)],
        ))
    elif ds_key == "RouterBench_MBPP":
        ds = load_routerbench("0shot")
        fold_specs.append((
            "RouterBench-0shot", "MBPP", ds,
            make_lodo_splits(ds, "MBPP", seed=202, train_frac=0.60, val_frac=0.20),
            202, None, None, None, None,
            [("ID", False, "none", None), ("LODO_MBPP", True, "none", None), ("LODO_MBPP_5x", True, "sym5", None)],
        ))
    elif ds_key == "RouterBench_EntNLP":
        ds = load_routerbench("0shot")
        fold_specs.append((
            "RouterBench-0shot", "Enterprise-NLP", ds,
            make_lodo_splits(ds, "Enterprise-NLP", seed=202, train_frac=0.60, val_frac=0.20),
            202, None, None, None, None,
            [("LODO_EntNLP", True, "none", None)],
        ))
    elif ds_key == "Frontier":
        ds, in_t, out_t, _, _ = load_llmrouterbench_frontier(return_tokens=True)
        fold_specs.extend([
            ("LLMRouterBench-Frontier", "Held25_ID_A1", ds, _split_frontier_heldout25(ds, dev_seed=101),
             202, in_t, out_t, None, None,
             [("ID", False, "none", None), ("A1_MultiProvider", False, "hist", "MultiProvider_Hist_Combined")]),
            ("LLMRouterBench-Frontier", "hle", ds, make_lodo_splits(ds, "hle", seed=202, train_frac=0.60, val_frac=0.15),
             202, in_t, out_t, None, None,
             [("LODO_hle", True, "none", None), ("LODO_hle_5x", True, "sym5", None)]),
            ("LLMRouterBench-Frontier", "simpleqa", ds, make_lodo_splits(ds, "simpleqa", seed=202, train_frac=0.60, val_frac=0.15),
             202, in_t, out_t, None, None,
             [("LODO_simpleqa", True, "none", None)]),
        ])
    elif ds_key == "R2Bench":
        ds, in_t, out_t, _, _ = load_r2bench_routerarena(return_tokens=True)
        fold_specs.extend([
            ("R2-Bench-RouterArena", "ID_A1", ds, _split_50_15_35(ds, seed=202),
             202, in_t, out_t, None, None,
             [("ID", False, "none", None), ("A1_MultiProvider", False, "hist", "MultiProvider_Hist_Combined")]),
            ("R2-Bench-RouterArena", "MMLUPro", ds, make_lodo_splits(ds, "MMLUPro", seed=202, train_frac=0.60, val_frac=0.15),
             202, in_t, out_t, None, None,
             [("LODO_MMLUPro", True, "none", None), ("LODO_MMLUPro_5x", True, "sym5", None)]),
            ("R2-Bench-RouterArena", "OpenTDB", ds, make_lodo_splits(ds, "OpenTDB", seed=202, train_frac=0.60, val_frac=0.15),
             202, in_t, out_t, None, None,
             [("LODO_OpenTDB", True, "none", None)]),
        ])
    elif ds_key == "xRouteBench":
        ds, in_t, out_t, _, _ = load_xroutebench_memory_ts(return_tokens=True)
        fold_specs.extend([
            ("xRouteBench-MemoryTS", "ID_A1", ds, _split_50_15_35(ds, seed=202),
             202, in_t, out_t, None, None,
             [("ID", False, "none", None), ("A1_DeepSeek_Sep25", False, "hist", "Frontier_Hist_DeepSeek_Sep2025_UnifiedCut")]),
            ("xRouteBench-MemoryTS", "locomo", ds, make_lodo_splits(ds, "locomo", seed=202, train_frac=0.60, val_frac=0.15),
             202, in_t, out_t, None, None,
             [("LODO_locomo", True, "none", None), ("LODO_locomo_5x", True, "sym5", None)]),
            ("xRouteBench-MemoryTS", "timeseries", ds, make_lodo_splits(ds, "timeseries", seed=202, train_frac=0.60, val_frac=0.15),
             202, in_t, out_t, None, None,
             [("LODO_timeseries", True, "none", None)]),
        ])
    else:
        raise ValueError(ds_key)

    out_rows: List[Dict[str, object]] = []
    for ds_name, f_lbl, ds_obj, sp, s_seed, in_t, out_t, pin0, pout0, regs in fold_specs:
        fold = _prepare_fold_bundle(
            ds_name, f_lbl, ds_obj, sp, s_seed,
            best_q_method=str(cfg["best_q_method"]),
            best_q_cal=str(cfg["best_q_cal"]),
            in_tok=in_t, out_tok=out_t, p_in_0=pin0, p_out_0=pout0,
        )
        out_rows.extend(_evaluate_regime((fold, regs, cfg)))
    print(f"  [WORKER DONE] {ds_key}: {len(out_rows)} rows in {time.perf_counter()-t_ds:.1f}s", flush=True)
    return out_rows


def run_suite(cfg: Dict[str, object]) -> pd.DataFrame:
    t0 = time.perf_counter()
    print(f"=== OMEGA_V4 CAUSAL BOTTLENECK DECOMPOSITION (picks={cfg}) ===", flush=True)

    worker_keys = ("SPROUT", "RouterBench_MBPP", "RouterBench_EntNLP", "Frontier", "R2Bench", "xRouteBench")
    all_rows: List[Dict[str, object]] = []
    with ProcessPoolExecutor(max_workers=4) as ex:
        for f_rows in ex.map(_run_dataset_worker, [(k, cfg) for k in worker_keys]):
            all_rows.extend(f_rows)

    df = pd.DataFrame(all_rows)
    out_csv = OUT_DIR / "causal_bottleneck_v4.csv"
    df.to_csv(out_csv, index=False)
    sz_mb = out_csv.stat().st_size / (1024 * 1024)
    print(f"[SAVED] {out_csv} ({len(df)} rows, {sz_mb:.3f} MB) in {time.perf_counter()-t0:.1f}s", flush=True)
    assert sz_mb < 2.5, f"CSV size {sz_mb:.3f} MB exceeds 2.5 MB limit!"

    summary = analyze_causal_decomposition(df)
    print("\n=== HYPOTHESIS TESTS (Holm-Bonferroni) ===", flush=True)
    for t_r in summary["tests"]:
        print(
            f"  {t_r['test']:40s} | n={t_r['n']:2d} | mean={t_r['mean_diff']:+7.3f} pp "
            f"[{t_r['ci_lo']:+6.3f}, {t_r['ci_hi']:+6.3f}] | wins={t_r['wins']} "
            f"| p={t_r['wilcoxon_p']:.3e} | p_holm={t_r['p_holm']:.3e}",
            flush=True,
        )
    return df


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tuned-ctrl", default=DEFAULT_PICKS["tuned_ctrl"])
    parser.add_argument("--c-horizon", type=float, default=DEFAULT_PICKS["c_horizon"])
    parser.add_argument("--best-q-method", default=DEFAULT_PICKS["best_q_method"])
    parser.add_argument("--best-q-cal", default=DEFAULT_PICKS["best_q_cal"])
    parser.add_argument("--probe-n", type=int, default=DEFAULT_PICKS["probe_n"])
    parser.add_argument("--probe-k", type=float, default=DEFAULT_PICKS["probe_k"])
    parser.add_argument("--analyze-only", action="store_true")
    args = parser.parse_args()
    if args.analyze_only:
        df = pd.read_csv(OUT_DIR / "causal_bottleneck_v4.csv")
        summary = analyze_causal_decomposition(df)
        for t_r in summary["tests"]:
            print(
                f"  {t_r['test']:40s} | n={t_r['n']:2d} | mean={t_r['mean_diff']:+7.3f} pp "
                f"[{t_r['ci_lo']:+6.3f}, {t_r['ci_hi']:+6.3f}] | wins={t_r['wins']} "
                f"| p={t_r['wilcoxon_p']:.3e} | p_holm={t_r['p_holm']:.3e}",
                flush=True,
            )
        return
    cfg = {
        "tuned_ctrl": args.tuned_ctrl,
        "c_horizon": args.c_horizon,
        "best_q_method": args.best_q_method,
        "best_q_cal": args.best_q_cal,
        "probe_n": args.probe_n,
        "probe_k": args.probe_k,
    }
    run_suite(cfg)


if __name__ == "__main__":
    main()
