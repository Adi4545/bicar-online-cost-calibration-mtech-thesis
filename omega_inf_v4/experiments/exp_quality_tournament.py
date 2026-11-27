#!/usr/bin/env python3
"""Sections 15-18: Training-Only Quality Predictor Tournament, Calibration, & Ranking Analysis.

STRICT TRAINING-ONLY FIREWALL:
  - PromptFeaturizer, quality predictors, and C_hat predictor fit strictly on `id_train`.
  - Platt scaling, Isotonic calibration, Train-Val per-model intercept, and initial
    dual price lambda_0 fit strictly on `id_val`.
  - Target domain (`id_test` or `ood_test`) NEVER touches training, feature selection,
    preprocessing, hyperparameters, calibration, or intercepts.

Workflow:
  1. `--mode dev` : Run full 16-predictor x 4-calibrator tournament on dev splits
     (`split_seed=101`: SPROUT RAGBench, RouterBench MBPP, FusionBench math, Frontier Dev25)
     and save `omega_inf_v4/results/quality_tournament_dev.csv`.
  2. `--mode eval`: Evaluate frozen dev finalists + baselines + [ORACLE: TrueQ_Outcome]
     across non-dev/sealed ID + strictly zero-shot LODO unseen domains (R2-Bench,
     xRouteBench, Frontier 5 domains, SPROUT, RouterBench, FusionBench) and save
     `omega_inf_v4/results/quality_tournament_eval.csv`.
"""
from __future__ import annotations

import os
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.loaders import (
    RoutingDataset,
    load_fusionbench,
    load_routerbench,
    load_sprout_o3mini,
    make_lodo_splits,
)
from src.features.featurizer import PromptFeaturizer
from src.models.predictors import ExAnteRoutingPredictors
from src.routing.policies import StreamBatch, build_stream, calibrate_static_lambda

from path_b.src.fresh_loaders import load_fusionbench_partial_test
from path_b.src.stats import matched_spend_pareto_delta

from omega_inf_v2.src.calibrators_alt import EwmaPmCalibrator
from omega_inf_v2.src.fresh_loaders_v2 import load_llmrouterbench_frontier
from omega_inf_v3.src.fresh_loaders_v3 import load_r2bench_routerarena, load_xroutebench_memory_ts
from omega_inf_v3.src.mechanisms_v3 import matched_quality_dollar_savings
from omega_inf_v3.src.router_v3 import run_v3_policy

from omega_inf_v4.src.predictors.quality_tournament import (
    SUPPORTED_CALIBRATORS,
    SUPPORTED_PREDICTORS,
    QualityCalibrator,
    TournamentQualityPredictor,
    compute_quality_ranking_metrics,
)

OUT_DIR = ROOT / "omega_inf_v4" / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

BUDGET_FRACS: Tuple[float, ...] = (0.05, 0.10, 0.20, 0.35, 0.50)

# Calibration-ablation subset on dev (keeps full 4-calibrator grid fast on 16 predictors)
DEV_CAL_ALL_PREDICTORS: Tuple[str, ...] = (
    "Ridge-Dense",
    "HistGBR-Reg",
    "LogisticRegression-Sparse",
    "LogisticRegression-Dense",
    "Ridge-Sparse",
    "HistGradientBoostingClassifier",
    "ExtraTreesClassifier",
    "Pairwise-Diff-Ridge",
    "Pairwise-BTL-Logit",
)

# Frozen strictly from DEV (split_seed=101) leaderboard BEFORE touching eval:
# Top 5 dev winners (#1 ExtraTreesRegressor +0.8875pp, #2 Pairwise-BTL-Logit +0.7787pp,
# #3 ExtraTreesClassifier +0.5285pp, #4 ElasticNet-Dense +0.1771pp, #5 Pairwise-Diff-Ridge +0.1011pp),
# best sparse model (#8 Ridge-Sparse-a30 -0.0381pp), plus baselines (Ridge-Dense, HistGBR-Reg, Domain-Mean, Global-Mean).
FROZEN_EVAL_PREDICTORS: Tuple[str, ...] = (
    "Ridge-Dense",                  # existing baseline
    "HistGBR-Reg",                  # existing baseline
    "ExtraTreesRegressor",          # Dev #1 (+0.8875 pp)
    "Pairwise-BTL-Logit",           # Dev #2 (+0.7787 pp)
    "ExtraTreesClassifier",         # Dev #3 (+0.5285 pp)
    "ElasticNet-Dense",             # Dev #4 (+0.1771 pp)
    "Pairwise-Diff-Ridge",          # Dev #5 (+0.1011 pp)
    "Ridge-Sparse-a30",             # Best sparse linear on Dev (-0.0381 pp)
    "Domain-Mean",                  # Domain prior control
    "Global-Mean",                  # Constant prior control
)

# Full 4-mode calibration ablation on baselines + top 3 dev finalists (keeps eval CSV < 2.0 MB)
EVAL_CAL_ALL_PREDICTORS: Tuple[str, ...] = (
    "Ridge-Dense",
    "HistGBR-Reg",
    "ExtraTreesRegressor",
    "Pairwise-BTL-Logit",
    "ExtraTreesClassifier",
)


def _run_ewma_damped_fast(
    Q_true: np.ndarray,
    C_true: np.ndarray,
    Q_hat: np.ndarray,
    C_hat: np.ndarray,
    target_b: float,
    cheapest_idx: int,
    prior_c_mean: np.ndarray,
    lambda_init: float,
    eta: float = 0.005,
) -> Dict[str, float]:
    """Bit-exact (<=1e-12) fast loop equivalent to run_v3_policy with EwmaPmCalibrator + pd_damped."""
    T, M = Q_true.shape
    total_budget = float(target_b * T)
    c_fallback = float(prior_c_mean[cheapest_idx])
    scale_b = max(float(target_b), 1e-6)
    lam_max = 100.0 / scale_b
    lam = float(min(max(float(lambda_init), 0.0), lam_max))
    cum_cost = 0.0
    inv_scale = 1.0 / max(scale_b, 1e-12)
    step_coef = float(eta) * inv_scale

    cnt = [0.0] * M
    sum_y = [0.0] * M
    theta = [0.0] * M
    c_eff = [0.0] * M

    qt_l = Q_true.tolist()
    ct_l = C_true.tolist()
    qh_l = Q_hat.tolist()
    ch_l = C_hat.tolist()

    sum_q = 0.0
    forced_fb = 0
    lam_trace = np.empty(T, dtype=np.float64)
    exp = math.exp
    log = math.log

    for t in range(T):
        lam_trace[t] = lam
        rem_steps = T - t
        rem_budget = total_budget - cum_cost
        ch_row = ch_l[t]
        qh_row = qh_l[t]

        for m in range(M):
            th = theta[m]
            if th < -2.2:
                th = -2.2
            elif th > 2.5:
                th = 2.5
            c_eff[m] = ch_row[m] * exp(th)

        if rem_budget <= (rem_steps - 1) * c_fallback + 0.5 * c_fallback:
            m_t = cheapest_idx
            forced_fb += 1
        else:
            max_aff = rem_budget - (rem_steps - 1) * c_fallback
            if max_aff < c_fallback:
                max_aff = c_fallback
            thresh = max_aff * 1.15
            best_m = -1
            best_s = -1e18
            for m in range(M):
                ce = c_eff[m]
                if ce <= thresh:
                    s = qh_row[m] - lam * ce
                    if s > best_s:
                        best_s = s
                        best_m = m
            if best_m < 0:
                best_m = 0
                best_s = qh_row[0] - lam * c_eff[0]
                for m in range(1, M):
                    s = qh_row[m] - lam * c_eff[m]
                    if s > best_s:
                        best_s = s
                        best_m = m
            m_t = best_m

        c_t = ct_l[t][m_t]
        q_t = qt_l[t][m_t]
        cum_cost += c_t
        sum_q += q_t

        c_hat_m = ch_row[m_t]
        y_raw = log((c_t if c_t > 1e-8 else 1e-8) / (c_hat_m if c_hat_m > 1e-8 else 1e-8))
        y_r = -3.0 if y_raw < -3.0 else (3.0 if y_raw > 3.0 else y_raw)
        cnt[m_t] = 0.95 * cnt[m_t] + 1.0
        sum_y[m_t] = 0.95 * sum_y[m_t] + y_r
        theta[m_t] = sum_y[m_t] / (cnt[m_t] + 2.0)

        diff_norm = (c_t - target_b) * inv_scale
        lam = lam + step_coef * diff_norm
        if lam < 0.0:
            lam = 0.0
        elif lam > lam_max:
            lam = lam_max

    mean_c = cum_cost / float(T)
    return {
        "mean_quality": sum_q / float(T),
        "mean_cost": mean_c,
        "budget_ratio": mean_c / max(target_b, 1e-12),
        "hard_cap_fallback_rate": forced_fb / float(T),
        "std_lambda": float(np.std(lam_trace)),
    }


def _split_id_50_15_35(ds: RoutingDataset, seed: int) -> Dict[str, np.ndarray]:
    """Deterministic prompt-hash disjoint 50/15/35 ID split."""
    u_hashes = pd.Series(ds.prompt_hashes).unique()
    rng = np.random.default_rng(seed)
    rng.shuffle(u_hashes)
    n_u = len(u_hashes)
    n_tr = int(round(0.50 * n_u))
    n_va = int(round(0.15 * n_u))
    h_tr = set(u_hashes[:n_tr])
    h_va = set(u_hashes[n_tr : n_tr + n_va])
    h_te = set(u_hashes[n_tr + n_va :])
    tr = np.array([i for i in range(ds.n_samples) if ds.prompt_hashes[i] in h_tr], dtype=np.int64)
    va = np.array([i for i in range(ds.n_samples) if ds.prompt_hashes[i] in h_va], dtype=np.int64)
    te = np.array([i for i in range(ds.n_samples) if ds.prompt_hashes[i] in h_te], dtype=np.int64)
    assert len(h_tr & h_va) == 0 and len(h_tr & h_te) == 0 and len(h_va & h_te) == 0
    return {"id_train": tr, "id_val": va, "id_test": te}


def _split_frontier_dev25(ds: RoutingDataset, dev_seed: int = 101) -> Dict[str, np.ndarray]:
    """Match Frontier Dev25 hash split (first 40% train, 10% val, 25% Dev25)."""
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
    tr = np.array([i for i in range(ds.n_samples) if ds.prompt_hashes[i] in h_tr], dtype=np.int64)
    va = np.array([i for i in range(ds.n_samples) if ds.prompt_hashes[i] in h_va], dtype=np.int64)
    te = np.array([i for i in range(ds.n_samples) if ds.prompt_hashes[i] in h_dv], dtype=np.int64)
    assert len(h_tr & h_va) == 0 and len(h_tr & h_dv) == 0 and len(h_va & h_dv) == 0
    return {"id_train": tr, "id_val": va, "id_test": te}


def _split_frontier_heldout25(ds: RoutingDataset, dev_seed: int = 101) -> Dict[str, np.ndarray]:
    """Disjoint Final 25% Frontier ID split (zero Dev25 overlap)."""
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


def _evaluate_fold(
    suite: str,
    dataset_name: str,
    fold_label: str,
    ds_tr: RoutingDataset,
    tr: np.ndarray,
    va: np.ndarray,
    ds_te: RoutingDataset,
    te: np.ndarray,
    ds_oo: Optional[RoutingDataset],
    oo: np.ndarray,
    ood_domain: Optional[str],
    sp_seed: int,
    predictor_names: Sequence[str],
    cal_modes: Sequence[str],
    eval_id: bool = True,
    eval_ood: bool = True,
    T_id: int = 800,
    T_ood: int = 600,
    n_seeds: int = 3,
    include_oracle_trueq: bool = True,
) -> List[Dict[str, object]]:
    """Fit features + fixed C_hat + quality predictors strictly on id_train, calibrate on id_val, evaluate on ID and/or zero-shot LODO."""
    t_fold = time.perf_counter()

    # Strict prompt-hash disjointness guards
    h_tr_va = set(ds_tr.prompt_hashes[tr]) | set(ds_tr.prompt_hashes[va])
    if eval_id and len(te) > 0:
        assert len(h_tr_va & set(ds_te.prompt_hashes[te])) == 0, f"ID overlap in {dataset_name}:{fold_label}!"
    if eval_ood and ds_oo is not None and len(oo) > 0:
        assert len(h_tr_va & set(ds_oo.prompt_hashes[oo])) == 0, f"OOD overlap in {dataset_name}:{fold_label}!"

    pf = PromptFeaturizer(max_features=8000, svd_dim=40, ctx_svd_dim=8, random_state=sp_seed)
    f_tr = pf.fit_transform_all(ds_tr.prompts[tr])
    f_va = pf.transform_all(ds_tr.prompts[va])
    f_te = pf.transform_all(ds_te.prompts[te]) if (eval_id and len(te) > 0) else None
    f_oo = pf.transform_all(ds_oo.prompts[oo]) if (eval_ood and ds_oo is not None and len(oo) > 0) else None

    Q_tr, C_tr = ds_tr.Q[tr], ds_tr.C[tr]
    Q_va, C_va = ds_tr.Q[va], ds_tr.C[va]
    dom_tr = ds_tr.domains[tr]
    dom_va = ds_tr.domains[va]
    pc = C_tr.mean(axis=0)
    c0 = int(np.argmin(pc))
    s0 = int(np.argmax(Q_tr.mean(axis=0)))
    M = ds_tr.n_models

    # Hold C_hat strictly fixed (ridge_dense ExAnteRoutingPredictors, identical to v3)
    alpha_c = 10.0 if len(tr) < 1000 else 3.0
    c_pred = ExAnteRoutingPredictors(
        backbone="ridge_dense", alpha_q=alpha_c, alpha_c=alpha_c, n_ensemble=1, random_state=sp_seed
    ).fit(f_tr, Q_tr, C_tr)
    Ch_va = c_pred.predict_cost(f_va)
    Ch_te = c_pred.predict_cost(f_te) if f_te is not None else None
    Ch_oo = c_pred.predict_cost(f_oo) if f_oo is not None else None

    # Fit all tournament predictors strictly on id_train
    raw_preds: Dict[str, Dict[str, object]] = {}
    for pname in predictor_names:
        qp = TournamentQualityPredictor(method=pname, seed=sp_seed).fit(f_tr, Q_tr, domains_train=dom_tr)
        print(f"  [FIT] {dataset_name}:{fold_label} | {pname:30s} | {qp.fit_seconds:.1f}s", flush=True)
        raw_preds[pname] = {
            "fit_seconds": qp.fit_seconds,
            "Qh_va": qp.predict_quality(f_va, domains=dom_va),
            "Qh_te": qp.predict_quality(f_te, domains=ds_te.domains[te]) if f_te is not None else None,
            "Qh_oo": qp.predict_quality(f_oo, domains=ds_oo.domains[oo]) if (f_oo is not None and ds_oo is not None) else None,
        }

    # Fixed reference lambda (from Ridge-Dense uncalibrated id_val at bf=0.20) for close-call pair definition
    b_ref = float(pc[c0] + 0.20 * (pc[s0] - pc[c0]))
    lam_ref_020 = calibrate_static_lambda(raw_preds["Ridge-Dense"]["Qh_va"], Ch_va, C_va, b_ref, c0)

    # Calibrate on id_val (strictly zero target-domain contact) and evaluate
    regimes: List[Tuple[str, str, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    if eval_id and f_te is not None and Ch_te is not None:
        regimes.append(("ID", "none", T_id, ds_te.Q[te], ds_te.C[te], Ch_te, f_te["bicar_ctx"]))
    if eval_ood and f_oo is not None and Ch_oo is not None and ds_oo is not None:
        regimes.append((f"LODO_{ood_domain}", str(ood_domain), T_ood, ds_oo.Q[oo], ds_oo.C[oo], Ch_oo, f_oo["bicar_ctx"]))

    all_rows: List[Dict[str, object]] = []
    for reg_name, ood_dom_val, T_len, Q_eval, C_eval, Ch_eval, X_ctx_eval in regimes:
        is_ood_flag = int(reg_name != "ID")
        n_eval = len(Q_eval)
        z_eval = np.zeros(n_eval, dtype=np.float64)
        e_eval = np.zeros_like(Q_eval)

        # Pre-draw identical stream indices across all predictors/calibrators/budgets for paired fairness
        stream_draws = []
        for sd in range(n_seeds):
            rng = np.random.default_rng(1000 * sp_seed + 17 * sd + (500 if is_ood_flag else 0))
            draw_idx = rng.choice(n_eval, size=T_len, replace=(T_len > n_eval))
            stream_draws.append(draw_idx)

        # Store per-curve (bf -> cost, qual) for baseline/oracle Pareto and $ saved
        curve_store: Dict[Tuple[str, str], Tuple[np.ndarray, np.ndarray]] = {}
        pending_rows: List[Dict[str, object]] = []

        # Candidate list: (predictor, calibrator, fit_s, Qh_va_cal, Qh_eval_cal)
        eval_candidates: List[Tuple[str, str, float, np.ndarray, np.ndarray]] = []
        for pname in predictor_names:
            rp = raw_preds[pname]
            Qh_raw_eval = rp["Qh_te"] if reg_name == "ID" else rp["Qh_oo"]
            assert Qh_raw_eval is not None
            if suite == "DEV":
                modes_use = cal_modes if pname in DEV_CAL_ALL_PREDICTORS else ("none", "intercept")
            else:
                modes_use = cal_modes if pname in EVAL_CAL_ALL_PREDICTORS else ("none",)
            for cmode in modes_use:
                cal_q = QualityCalibrator(mode=cmode).fit(rp["Qh_va"], Q_va)
                Qh_va_c = cal_q.transform(rp["Qh_va"])
                Qh_ev_c = cal_q.transform(Qh_raw_eval)
                eval_candidates.append((pname, cmode, float(rp["fit_seconds"]), Qh_va_c, Qh_ev_c))

        if include_oracle_trueq:
            eval_candidates.append(("[ORACLE: TrueQ_Outcome]", "none", 0.0, Q_va, Q_eval))

        for pname, cmode, fit_s, Qh_va_c, Qh_ev_c in eval_candidates:
            rm = compute_quality_ranking_metrics(
                Q_true=Q_eval, Q_hat=Qh_ev_c, C_hat=Ch_eval, lambda_ref=lam_ref_020, close_gap_thresh=0.05
            )
            c_pts = np.empty(len(BUDGET_FRACS), dtype=np.float64)
            q_pts = np.empty(len(BUDGET_FRACS), dtype=np.float64)

            for bi, bf in enumerate(BUDGET_FRACS):
                target_b = float(pc[c0] + bf * (pc[s0] - pc[c0]))
                lam0 = calibrate_static_lambda(Qh_va_c, Ch_va, C_va, target_b, c0)

                q_seeds, c_seeds, br_seeds, fb_seeds, stdl_seeds = [], [], [], [], []
                for sd, draw_idx in enumerate(stream_draws):
                    res = _run_ewma_damped_fast(
                        Q_true=Q_eval[draw_idx],
                        C_true=C_eval[draw_idx],
                        Q_hat=Qh_ev_c[draw_idx],
                        C_hat=Ch_eval[draw_idx],
                        target_b=target_b,
                        cheapest_idx=c0,
                        prior_c_mean=pc,
                        lambda_init=lam0,
                        eta=0.005,
                    )
                    q_seeds.append(float(res["mean_quality"]))
                    c_seeds.append(float(res["mean_cost"]))
                    br_seeds.append(float(res["budget_ratio"]))
                    fb_seeds.append(float(res["hard_cap_fallback_rate"]))
                    stdl_seeds.append(float(res["std_lambda"]))

                c_pts[bi] = float(np.mean(c_seeds))
                q_pts[bi] = float(np.mean(q_seeds))
                pending_rows.append({
                    "suite": suite,
                    "dataset": dataset_name,
                    "fold": fold_label,
                    "regime": reg_name,
                    "is_ood": is_ood_flag,
                    "ood_domain": ood_dom_val,
                    "split_seed": sp_seed,
                    "n_train": len(tr),
                    "n_val": len(va),
                    "n_eval": n_eval,
                    "n_models": M,
                    "T": T_len,
                    "n_seeds": n_seeds,
                    "predictor": pname,
                    "calibrator": cmode,
                    "fit_seconds": fit_s,
                    "budget_frac": float(bf),
                    "target_b": target_b,
                    "mean_quality": q_pts[bi],
                    "std_quality_seeds": float(np.std(q_seeds)),
                    "mean_cost": c_pts[bi],
                    "budget_ratio": float(np.mean(br_seeds)),
                    "max_br_seeds": float(np.max(br_seeds)),
                    "hard_cap_fallback_rate": float(np.mean(fb_seeds)),
                    "std_lambda": float(np.mean(stdl_seeds)),
                    **rm,
                })
            curve_store[(pname, cmode)] = (c_pts, q_pts)

        # Compute curve-level matched-spend Pareto pp and matched-quality $ saved vs Ridge-Dense (none) & Domain-Mean (none)
        c_ridge, q_ridge = curve_store[("Ridge-Dense", "none")]
        c_dom, q_dom = curve_store[("Domain-Mean", "none")]
        pareto_cache: Dict[Tuple[str, str], Dict[str, float]] = {}
        for key, (cc, qc) in curve_store.items():
            dp_r = matched_spend_pareto_delta(cc, qc, c_ridge, q_ridge)
            dp_d = matched_spend_pareto_delta(cc, qc, c_dom, q_dom)
            sav_r = matched_quality_dollar_savings(cc, qc, c_ridge, q_ridge)
            sav_d = matched_quality_dollar_savings(cc, qc, c_dom, q_dom)
            pareto_cache[key] = {
                "pareto_dq_pp_vs_ridge": float(dp_r * 100.0) if np.isfinite(dp_r) else np.nan,
                "pareto_dq_pp_vs_domain": float(dp_d * 100.0) if np.isfinite(dp_d) else np.nan,
                "pct_cost_saved_vs_ridge": float(sav_r["pct_cost_saved"]),
                "usd_saved_per_1k_vs_ridge": float(sav_r["usd_saved_per_1k"]),
                "pct_cost_saved_vs_domain": float(sav_d["pct_cost_saved"]),
                "usd_saved_per_1k_vs_domain": float(sav_d["usd_saved_per_1k"]),
            }

        for r in pending_rows:
            r.update(pareto_cache[(str(r["predictor"]), str(r["calibrator"]))])
        all_rows.extend(pending_rows)

    print(
        f"[FOLD DONE] {suite:5s} | {dataset_name:22s} | {fold_label:16s} | N_tr={len(tr):5d} M={M:2d} "
        f"| rows={len(all_rows):4d} ({time.perf_counter()-t_fold:.1f}s)",
        flush=True,
    )
    return all_rows


def run_dev_tournament() -> pd.DataFrame:
    print("=== DEV QUALITY TOURNAMENT (split_seed=101) ===", flush=True)
    t0 = time.perf_counter()
    rows: List[Dict[str, object]] = []

    # 1. SPROUT RAGBench (split_seed=101)
    ds_sp = load_sprout_o3mini()
    sp_sp = make_lodo_splits(ds_sp, "RAGBench", seed=101, train_frac=0.60, val_frac=0.20)
    rows.extend(_evaluate_fold(
        "DEV", "SPROUT-o3mini", "RAGBench_LODO",
        ds_sp, sp_sp["id_train"], sp_sp["id_val"],
        ds_sp, sp_sp["id_test"], ds_sp, sp_sp["ood_test"], "RAGBench", 101,
        SUPPORTED_PREDICTORS, SUPPORTED_CALIBRATORS, T_id=800, T_ood=600, n_seeds=3,
    ))

    # 2. RouterBench MBPP (split_seed=101)
    ds_rb = load_routerbench(variant="0shot")
    sp_rb = make_lodo_splits(ds_rb, "MBPP", seed=101, train_frac=0.60, val_frac=0.20)
    rows.extend(_evaluate_fold(
        "DEV", "RouterBench-0shot", "MBPP_LODO",
        ds_rb, sp_rb["id_train"], sp_rb["id_val"],
        ds_rb, sp_rb["id_test"], ds_rb, sp_rb["ood_test"], "MBPP", 101,
        SUPPORTED_PREDICTORS, SUPPORTED_CALIBRATORS, T_id=800, T_ood=500, n_seeds=3,
    ))

    # 3. FusionBench math (split_seed=101)
    ds_fb = load_fusionbench()
    sp_fb = make_lodo_splits(ds_fb, "math", seed=101, train_frac=0.60, val_frac=0.20)
    rows.extend(_evaluate_fold(
        "DEV", "FusionBench", "math_LODO",
        ds_fb, sp_fb["id_train"], sp_fb["id_val"],
        ds_fb, sp_fb["id_test"], ds_fb, sp_fb["ood_test"], "math", 101,
        SUPPORTED_PREDICTORS, SUPPORTED_CALIBRATORS, T_id=600, T_ood=500, n_seeds=3,
    ))

    # 4. Frontier Dev25 ID (split_seed=101; Final25 untouched)
    ds_fr = load_llmrouterbench_frontier()
    sp_fr = _split_frontier_dev25(ds_fr, dev_seed=101)
    rows.extend(_evaluate_fold(
        "DEV", "LLMRouterBench-Frontier", "Dev25_ID",
        ds_fr, sp_fr["id_train"], sp_fr["id_val"],
        ds_fr, sp_fr["id_test"], None, np.array([], dtype=np.int64), None, 101,
        SUPPORTED_PREDICTORS, SUPPORTED_CALIBRATORS, eval_id=True, eval_ood=False, T_id=800, n_seeds=3,
    ))

    df = pd.DataFrame(rows)
    out_path = OUT_DIR / "quality_tournament_dev.csv"
    df.to_csv(out_path, index=False)
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"[DEV COMPLETE] Saved {len(df)} rows ({size_mb:.2f} MB) to {out_path} in {time.perf_counter()-t0:.1f}s", flush=True)
    return df


def run_eval_tournament() -> pd.DataFrame:
    print("=== EVAL QUALITY TOURNAMENT (Sealed / Non-Dev ID + Zero-Shot LODO) ===", flush=True)
    t0 = time.perf_counter()
    rows: List[Dict[str, object]] = []

    # 1. R2-Bench-RouterArena (sealed, seed=202): ID + 4 LODO domains
    ds_r2 = load_r2bench_routerarena()
    sp_r2_id = _split_id_50_15_35(ds_r2, seed=202)
    rows.extend(_evaluate_fold(
        "EVAL", "R2-Bench-RouterArena", "ID_50_15_35",
        ds_r2, sp_r2_id["id_train"], sp_r2_id["id_val"],
        ds_r2, sp_r2_id["id_test"], None, np.array([], dtype=np.int64), None, 202,
        FROZEN_EVAL_PREDICTORS, SUPPORTED_CALIBRATORS, eval_id=True, eval_ood=False, T_id=800, n_seeds=3,
    ))
    for dom in ("MMLUPro", "OpenTDB", "MedicalQA", "QANTA"):
        sp_d = make_lodo_splits(ds_r2, dom, seed=202, train_frac=0.60, val_frac=0.15)
        rows.extend(_evaluate_fold(
            "EVAL", "R2-Bench-RouterArena", f"LODO_{dom}",
            ds_r2, sp_d["id_train"], sp_d["id_val"],
            ds_r2, sp_d["id_test"], ds_r2, sp_d["ood_test"], dom, 202,
            FROZEN_EVAL_PREDICTORS, SUPPORTED_CALIBRATORS, eval_id=False, eval_ood=True, T_ood=600, n_seeds=3,
        ))

    # 2. xRouteBench-MemoryTS (sealed, seed=202): ID + 3 LODO domains
    ds_xr = load_xroutebench_memory_ts()
    sp_xr_id = _split_id_50_15_35(ds_xr, seed=202)
    rows.extend(_evaluate_fold(
        "EVAL", "xRouteBench-MemoryTS", "ID_50_15_35",
        ds_xr, sp_xr_id["id_train"], sp_xr_id["id_val"],
        ds_xr, sp_xr_id["id_test"], None, np.array([], dtype=np.int64), None, 202,
        FROZEN_EVAL_PREDICTORS, SUPPORTED_CALIBRATORS, eval_id=True, eval_ood=False, T_id=800, n_seeds=3,
    ))
    for dom in ("locomo", "longmemeval", "timeseries"):
        sp_d = make_lodo_splits(ds_xr, dom, seed=202, train_frac=0.60, val_frac=0.15)
        rows.extend(_evaluate_fold(
            "EVAL", "xRouteBench-MemoryTS", f"LODO_{dom}",
            ds_xr, sp_d["id_train"], sp_d["id_val"],
            ds_xr, sp_d["id_test"], ds_xr, sp_d["ood_test"], dom, 202,
            FROZEN_EVAL_PREDICTORS, SUPPORTED_CALIBRATORS, eval_id=False, eval_ood=True, T_ood=500, n_seeds=3,
        ))

    # 3. LLMRouterBench-Frontier: Held-out Final25 ID + ALL 5 LODO domains
    ds_fr = load_llmrouterbench_frontier()
    sp_fr_id = _split_frontier_heldout25(ds_fr, dev_seed=101)
    rows.extend(_evaluate_fold(
        "EVAL", "LLMRouterBench-Frontier", "Final25_ID",
        ds_fr, sp_fr_id["id_train"], sp_fr_id["id_val"],
        ds_fr, sp_fr_id["id_test"], None, np.array([], dtype=np.int64), None, 202,
        FROZEN_EVAL_PREDICTORS, SUPPORTED_CALIBRATORS, eval_id=True, eval_ood=False, T_id=800, n_seeds=3,
    ))
    for dom in ("mmlupro", "simpleqa", "hle", "arc-agi", "aime"):
        sp_d = make_lodo_splits(ds_fr, dom, seed=202, train_frac=0.60, val_frac=0.15)
        rows.extend(_evaluate_fold(
            "EVAL", "LLMRouterBench-Frontier", f"LODO_{dom}",
            ds_fr, sp_d["id_train"], sp_d["id_val"],
            ds_fr, sp_d["id_test"], ds_fr, sp_d["ood_test"], dom, 202,
            FROZEN_EVAL_PREDICTORS, SUPPORTED_CALIBRATORS, eval_id=False, eval_ood=True, T_ood=400, n_seeds=3,
        ))

    # 4. SPROUT-o3mini (non-dev seed=202): ID + RAGBench & GPQA LODO
    ds_sp = load_sprout_o3mini()
    sp_sp1 = make_lodo_splits(ds_sp, "RAGBench", seed=202, train_frac=0.60, val_frac=0.20)
    rows.extend(_evaluate_fold(
        "EVAL", "SPROUT-o3mini", "RAGBench_202",
        ds_sp, sp_sp1["id_train"], sp_sp1["id_val"],
        ds_sp, sp_sp1["id_test"], ds_sp, sp_sp1["ood_test"], "RAGBench", 202,
        FROZEN_EVAL_PREDICTORS, SUPPORTED_CALIBRATORS, eval_id=True, eval_ood=True, T_id=800, T_ood=600, n_seeds=3,
    ))
    sp_sp2 = make_lodo_splits(ds_sp, "GPQA", seed=202, train_frac=0.60, val_frac=0.20)
    rows.extend(_evaluate_fold(
        "EVAL", "SPROUT-o3mini", "GPQA_202",
        ds_sp, sp_sp2["id_train"], sp_sp2["id_val"],
        ds_sp, sp_sp2["id_test"], ds_sp, sp_sp2["ood_test"], "GPQA", 202,
        FROZEN_EVAL_PREDICTORS, SUPPORTED_CALIBRATORS, eval_id=False, eval_ood=True, T_ood=500, n_seeds=3,
    ))

    # 5. RouterBench-0shot (non-dev seed=202): ID + MBPP & ARC-Challenge LODO
    ds_rb = load_routerbench(variant="0shot")
    sp_rb1 = make_lodo_splits(ds_rb, "MBPP", seed=202, train_frac=0.60, val_frac=0.20)
    rows.extend(_evaluate_fold(
        "EVAL", "RouterBench-0shot", "MBPP_202",
        ds_rb, sp_rb1["id_train"], sp_rb1["id_val"],
        ds_rb, sp_rb1["id_test"], ds_rb, sp_rb1["ood_test"], "MBPP", 202,
        FROZEN_EVAL_PREDICTORS, SUPPORTED_CALIBRATORS, eval_id=True, eval_ood=True, T_id=800, T_ood=500, n_seeds=3,
    ))
    sp_rb2 = make_lodo_splits(ds_rb, "ARC-Challenge", seed=202, train_frac=0.60, val_frac=0.20)
    rows.extend(_evaluate_fold(
        "EVAL", "RouterBench-0shot", "ARC_202",
        ds_rb, sp_rb2["id_train"], sp_rb2["id_val"],
        ds_rb, sp_rb2["id_test"], ds_rb, sp_rb2["ood_test"], "ARC-Challenge", 202,
        FROZEN_EVAL_PREDICTORS, SUPPORTED_CALIBRATORS, eval_id=False, eval_ood=True, T_ood=600, n_seeds=3,
    ))

    # 6. FusionBench: untouched partial_test ID + gsm8k LODO (seed=202)
    ds_fb = load_fusionbench()
    ds_pt = load_fusionbench_partial_test()
    assert len(set(ds_fb.prompt_hashes) & set(ds_pt.prompt_hashes)) == 0
    sp_fb_id = _split_id_50_15_35(ds_fb, seed=202)
    rows.extend(_evaluate_fold(
        "EVAL", "FusionBench", "PartialTest_ID",
        ds_fb, sp_fb_id["id_train"], sp_fb_id["id_val"],
        ds_pt, np.arange(ds_pt.n_samples, dtype=np.int64), None, np.array([], dtype=np.int64), None, 202,
        FROZEN_EVAL_PREDICTORS, SUPPORTED_CALIBRATORS, eval_id=True, eval_ood=False, T_id=600, n_seeds=3,
    ))
    sp_fb_gsm = make_lodo_splits(ds_fb, "gsm8k", seed=202, train_frac=0.60, val_frac=0.20)
    rows.extend(_evaluate_fold(
        "EVAL", "FusionBench", "gsm8k_LODO_202",
        ds_fb, sp_fb_gsm["id_train"], sp_fb_gsm["id_val"],
        ds_fb, sp_fb_gsm["id_test"], ds_fb, sp_fb_gsm["ood_test"], "gsm8k", 202,
        FROZEN_EVAL_PREDICTORS, SUPPORTED_CALIBRATORS, eval_id=False, eval_ood=True, T_ood=500, n_seeds=3,
    ))

    df = pd.DataFrame(rows)
    out_path = OUT_DIR / "quality_tournament_eval.csv"
    df.to_csv(out_path, index=False)
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"[EVAL COMPLETE] Saved {len(df)} rows ({size_mb:.2f} MB) to {out_path} in {time.perf_counter()-t0:.1f}s", flush=True)
    return df


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("dev", "eval", "all"), default="dev")
    args = parser.parse_args()
    if args.mode in ("dev", "all"):
        run_dev_tournament()
    if args.mode in ("eval", "all"):
        run_eval_tournament()


if __name__ == "__main__":
    main()
