#!/usr/bin/env python3
"""D1 Oracle Headroom & Bottleneck Decomposition for Omega Absolute Inf v3.

STRICT DEV QUARANTINE HYGIENE:
  - SPROUT-o3mini: split_seed=101 (RAGBench LODO), te/ood dev streams (T=1000).
  - RouterBench-0shot: split_seed=101 (MBPP LODO), te/ood dev streams (T=1000).
  - AutoBench-2026: deterministic 50/25/25 split (seed=101); evaluates ONLY on Dev25 (never Sealed25).
  - LLMRouterBench-Frontier: deterministic 50/25/25 split (seed=101); trains on train_50%, evaluates ONLY on Dev25.
  - FusionBench: split_seed=101 from data/raw/fusionbench_compact.parquet (math LODO), never partial_test/think_test.

Evaluates all 6 Section 7 configurations across tight-to-medium budgets:
  1. PredC + PredQ (PD-Base, EWMA-PM, SignRun-EWMA, BiCaR-Shared, Agg-FS-PerModel)
  2. TrueC + PredQ (TrueC-PD [ORACLE: TrueCost])
  3. PredC + TrueQ_Outcome [ORACLE: TrueQ_Outcome], PredC + EQ_Proxy [ORACLE: EQ_Proxy],
     and TrueC + EQ_Proxy [ORACLE: TrueC+EQ_Proxy]
  4. TrueC + TrueQ_Outcome (TrueCQ-PD [ORACLE: TrueC+TrueQ])
  5. OfflineLPOracle ([ORACLE: OfflineLP] for (Q_true, C_true) and (Q_hat, C_true) at target_b and matched spend)
  6. ImprovedController_OracleLam ([ORACLE: StaticLam*]) and Pathwise_Tuned (deployable pacer="pathwise")
"""
from __future__ import annotations

import os
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[2]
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
from src.features.featurizer import PromptFeaturizer, extract_surface_features
from src.models.predictors import ExAnteRoutingPredictors
from src.routing.policies import (
    StreamBatch,
    build_stream,
    calibrate_static_lambda,
    run_online_policy,
    solve_offline_lp_oracle,
)

from path_b.src.router import run_path_b_policy
from path_b.src.stats import matched_spend_pareto_delta

from omega_inf_v2.src.calibrators_alt import build_calibrator
from omega_inf_v2.src.fresh_loaders_v2 import infer_tariffs_train_only, load_llmrouterbench_frontier
from omega_inf_v2.src.router_v2 import run_omega_v2_policy

OUT_DIR = ROOT / "omega_inf_v3" / "results"
TABLES_DIR = OUT_DIR / "tables"
OUT_DIR.mkdir(parents=True, exist_ok=True)
TABLES_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Helpers: LP Realized Evaluation & Conditional E[Y|x, m] Proxy
# ---------------------------------------------------------------------------

def eval_lp_policy_realized(
    Q_select: np.ndarray,
    C_true: np.ndarray,
    Q_true: np.ndarray,
    target_b: float,
) -> Dict[str, float]:
    """Solve fractional LP on (Q_select, C_true, target_b) and evaluate realized (Q_true, C_true).

    For Q_select == Q_true, realized quality matches solve_offline_lp_oracle(Q_true, C_true, target_b).
    For Q_select == Q_hat, computes exact fractional LP solution using Q_hat for selection and
    evaluates true realized Q_true at exact realized spend target_b.
    """
    T = len(Q_true)
    lp = solve_offline_lp_oracle(Q_select, C_true, target_b)
    lam_star = float(lp["lambda_star"])

    if not np.isfinite(lam_star):
        idx = np.argmin(C_true, axis=1)
        return {
            "quality": float(Q_true[np.arange(T), idx].mean()),
            "cost": float(C_true[np.arange(T), idx].mean()),
            "lambda_star": float("inf"),
        }
    if lam_star <= 0.0:
        idx = np.argmax(Q_select, axis=1)
        return {
            "quality": float(Q_true[np.arange(T), idx].mean()),
            "cost": float(C_true[np.arange(T), idx].mean()),
            "lambda_star": 0.0,
        }

    # Bracketing around lam_star resolves ties into lower-cost and higher-cost vertices
    eps = max(1e-7 * lam_star, 1e-9)
    idx_lo = np.argmax(Q_select - (lam_star + eps) * C_true, axis=1)
    idx_hi = np.argmax(Q_select - max(lam_star - eps, 0.0) * C_true, axis=1)

    c_lo = float(C_true[np.arange(T), idx_lo].mean())
    c_hi = float(C_true[np.arange(T), idx_hi].mean())
    q_lo = float(Q_true[np.arange(T), idx_lo].mean())
    q_hi = float(Q_true[np.arange(T), idx_hi].mean())

    if abs(c_hi - c_lo) < 1e-12:
        # Exact vertex match
        return {"quality": float(0.5 * (q_lo + q_hi)), "cost": float(0.5 * (c_lo + c_hi)), "lambda_star": lam_star}

    alpha = float(np.clip((target_b - c_lo) / (c_hi - c_lo), 0.0, 1.0))
    return {
        "quality": float((1.0 - alpha) * q_lo + alpha * q_hi),
        "cost": float((1.0 - alpha) * c_lo + alpha * c_hi),
        "lambda_star": lam_star,
    }


def fit_oof_eq_proxy(
    prompts: np.ndarray,
    domains: np.ndarray,
    subdatasets: np.ndarray,
    Q: np.ndarray,
    pool_idx: np.ndarray,
    n_splits: int = 5,
    seed: int = 101,
) -> np.ndarray:
    """Out-of-fold multi-feature HistGBR+Ridge conditional expectation proxy E[Y|x, m].

    Trained strictly on `pool_idx` (dev-accessible rows only, NEVER held-out test!) using
    K-fold CV so query i's prediction E_Q_Proxy(x_i, m) never observes Y_i.
    Uses high-capacity TF-IDF + surface + domain/subdataset interactions + HGB + Ridge blend.
    """
    n_pool = len(pool_idx)
    M = Q.shape[1]
    p_pool = prompts[pool_idx]
    d_pool = domains[pool_idx].astype(str)
    s_pool = subdatasets[pool_idx].astype(str)
    Q_pool = Q[pool_idx]

    # Unsupervised text/domain/surface feature extraction once on pool_idx (zero label leakage)
    surf_raw = extract_surface_features(p_pool)
    surf_all = np.clip(StandardScaler().fit_transform(surf_raw), -5.0, 5.0)
    ohe_dom = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    D_all = ohe_dom.fit_transform(d_pool.reshape(-1, 1))
    use_sub = len(np.unique(s_pool)) <= 40
    if use_sub:
        ohe_sub = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        S_all = ohe_sub.fit_transform(s_pool.reshape(-1, 1))
    else:
        S_all = np.zeros((n_pool, 0), dtype=np.float64)

    key_cols = [0, 3, 6, 7]
    inter_all = (D_all[:, :, None] * surf_all[:, None, key_cols]).reshape(n_pool, -1)

    max_f = 4000 if n_pool < 500 else 8000
    tfidf = TfidfVectorizer(max_features=max_f, ngram_range=(1, 2), sublinear_tf=True, min_df=2, max_df=0.98)
    X_tf_all = tfidf.fit_transform(p_pool)
    svd_k = min(48 if n_pool >= 1000 else 24, max(2, X_tf_all.shape[1] - 1), max(2, n_pool - 1))
    X_svd_all = TruncatedSVD(n_components=svd_k, random_state=seed).fit_transform(X_tf_all)

    X_sp_all = sparse.hstack([
        X_tf_all,
        sparse.csr_matrix(surf_all * 0.35),
        sparse.csr_matrix(D_all * 1.0),
        sparse.csr_matrix(S_all * 0.5),
        sparse.csr_matrix(inter_all * 0.25),
    ], format="csr")
    X_dn_all = np.hstack([surf_all, X_svd_all, D_all, S_all])

    kf = KFold(n_splits=min(n_splits, max(2, n_pool // 15)), shuffle=True, random_state=seed)
    oof_ridge = np.zeros((n_pool, M), dtype=np.float64)
    oof_hgb = np.zeros((n_pool, M), dtype=np.float64)
    oof_dom = np.zeros((n_pool, M), dtype=np.float64)

    alpha_r = 5.0 if n_pool < 500 else 2.0
    min_leaf = 8 if n_pool < 500 else 20
    m_iter = 60 if n_pool < 500 else 70
    m_depth = 4 if n_pool < 500 else 5

    for tr_loc, va_loc in kf.split(np.arange(n_pool)):
        reg = Ridge(alpha=alpha_r, tol=1e-2, max_iter=150, random_state=seed)
        reg.fit(X_sp_all[tr_loc], Q_pool[tr_loc])
        oof_ridge[va_loc] = np.clip(reg.predict(X_sp_all[va_loc]), 0.0, 1.0)

        X_dn_tr = X_dn_all[tr_loc]
        X_dn_va = X_dn_all[va_loc]
        for j in range(M):
            h = HistGradientBoostingRegressor(
                max_iter=m_iter,
                max_depth=m_depth,
                min_samples_leaf=min_leaf,
                learning_rate=0.07,
                l2_regularization=2.0,
                random_state=seed + j,
            )
            h.fit(X_dn_tr, Q_pool[tr_loc, j])
            oof_hgb[va_loc, j] = np.clip(h.predict(X_dn_va), 0.0, 1.0)

        glob_mean = Q_pool[tr_loc].mean(axis=0)
        dom_tr = d_pool[tr_loc]
        dom_va = d_pool[va_loc]
        dom_means: Dict[str, np.ndarray] = {}
        for dom_val in np.unique(dom_tr):
            mask_d = dom_tr == dom_val
            cnt_d = float(mask_d.sum())
            dom_means[dom_val] = (Q_pool[tr_loc][mask_d].sum(axis=0) + 5.0 * glob_mean) / (cnt_d + 5.0)
        for i_loc, dv in enumerate(dom_va):
            oof_dom[va_loc[i_loc]] = dom_means.get(dv, glob_mean)

    # Inverse-MSE squared weighting per model across (Ridge, HGB, DomainPrior)
    oof_blend = np.zeros_like(Q_pool)
    for j in range(M):
        mse_r = float(np.mean((Q_pool[:, j] - oof_ridge[:, j]) ** 2))
        mse_h = float(np.mean((Q_pool[:, j] - oof_hgb[:, j]) ** 2))
        mse_d = float(np.mean((Q_pool[:, j] - oof_dom[:, j]) ** 2))
        cand_preds = [oof_ridge[:, j], oof_hgb[:, j], oof_dom[:, j]]
        mses = np.array([mse_r, mse_h, mse_d], dtype=np.float64)
        inv = 1.0 / np.maximum(mses, 1e-8) ** 2
        w = inv / inv.sum()
        oof_blend[:, j] = np.clip(w[0] * cand_preds[0] + w[1] * cand_preds[1] + w[2] * cand_preds[2], 0.0, 1.0)

    out = np.zeros_like(Q)
    out[pool_idx] = oof_blend
    return out


# ---------------------------------------------------------------------------
# Helpers: Margin & Close-Call Diagnostics
# ---------------------------------------------------------------------------

def compute_margin_diagnostics(
    Q_sel: np.ndarray,
    C_sel: np.ndarray,
    Q_hat: np.ndarray,
    Q_true: np.ndarray,
    chosen: np.ndarray,
    lam_trace: np.ndarray,
    forced_fb: np.ndarray,
    ref_chosen_truecq: np.ndarray,
    ref_chosen_truec: np.ndarray,
) -> Dict[str, float]:
    """Measure routing score margin (s_(1) - s_(2)) and close-call error concentration."""
    T, M = Q_sel.shape
    non_fb = ~np.asarray(forced_fb, dtype=bool)
    if not non_fb.any():
        non_fb = np.ones(T, dtype=bool)

    scores = Q_sel - lam_trace[:, None] * C_sel
    s_part = np.sort(scores, axis=1)
    score_gap = s_part[:, -1] - s_part[:, -2]

    order = np.argsort(scores, axis=1)
    m1 = order[:, -1]
    m2 = order[:, -2]
    qhat_gap_score_top2 = np.abs(Q_hat[np.arange(T), m1] - Q_hat[np.arange(T), m2])

    q_part = np.sort(Q_hat, axis=1)
    qhat_gap_q_top2 = q_part[:, -1] - q_part[:, -2]

    sg_nf = score_gap[non_fb]
    close_score = non_fb & (score_gap < 0.05)
    close_qgap = non_fb & (qhat_gap_score_top2 < 0.05)
    close_both = close_score & close_qgap
    far_both = non_fb & (~close_both)

    err_truecq = (chosen != ref_chosen_truecq).astype(np.float64)
    err_truec = (chosen != ref_chosen_truec).astype(np.float64)
    qloss_truecq = Q_true[np.arange(T), ref_chosen_truecq] - Q_true[np.arange(T), chosen]

    n_nf = max(int(non_fb.sum()), 1)
    total_abs_qloss = float(np.abs(qloss_truecq[non_fb]).sum())
    total_net_qloss = float(qloss_truecq[non_fb].sum())

    return {
        "score_gap_mean": float(np.mean(sg_nf)),
        "score_gap_p10": float(np.percentile(sg_nf, 10)),
        "score_gap_p25": float(np.percentile(sg_nf, 25)),
        "score_gap_p50": float(np.percentile(sg_nf, 50)),
        "score_gap_p75": float(np.percentile(sg_nf, 75)),
        "score_gap_p90": float(np.percentile(sg_nf, 90)),
        "pct_close_score_005": float(close_score.sum() / n_nf * 100.0),
        "pct_close_qgap_005": float(close_qgap.sum() / n_nf * 100.0),
        "pct_close_qtop2_005": float((non_fb & (qhat_gap_q_top2 < 0.05)).sum() / n_nf * 100.0),
        "pct_close_both_005": float(close_both.sum() / n_nf * 100.0),
        "err_rate_vs_truecq_all": float(err_truecq[non_fb].mean() * 100.0),
        "err_rate_vs_truec_all": float(err_truec[non_fb].mean() * 100.0),
        "err_rate_vs_truecq_close": float(err_truecq[close_both].mean() * 100.0) if close_both.any() else float("nan"),
        "err_rate_vs_truecq_far": float(err_truecq[far_both].mean() * 100.0) if far_both.any() else float("nan"),
        "err_rate_vs_truecq_close_score": float(err_truecq[close_score].mean() * 100.0) if close_score.any() else float("nan"),
        "err_rate_vs_truecq_far_score": float(err_truecq[non_fb & (~close_score)].mean() * 100.0) if (non_fb & (~close_score)).any() else float("nan"),
        "qloss_mean_all": float(qloss_truecq[non_fb].mean()),
        "qloss_mean_close": float(qloss_truecq[close_both].mean()) if close_both.any() else float("nan"),
        "qloss_mean_far": float(qloss_truecq[far_both].mean()) if far_both.any() else float("nan"),
        "share_err_on_close_both_pct": float(err_truecq[close_both].sum() / max(err_truecq[non_fb].sum(), 1.0) * 100.0),
        "share_err_on_close_score_pct": float(err_truecq[close_score].sum() / max(err_truecq[non_fb].sum(), 1.0) * 100.0),
        "share_abs_qloss_on_close_both_pct": float(np.abs(qloss_truecq[close_both]).sum() / max(total_abs_qloss, 1e-12) * 100.0),
        "share_net_qloss_on_close_both_pct": float(qloss_truecq[close_both].sum() / total_net_qloss * 100.0) if abs(total_net_qloss) > 1e-12 else float("nan"),
        "share_net_qloss_on_close_score_pct": float(qloss_truecq[close_score].sum() / total_net_qloss * 100.0) if abs(total_net_qloss) > 1e-12 else float("nan"),
    }


def _run_online_with_trace(
    Q_sel: np.ndarray,
    C_sel: np.ndarray,
    Q_true: np.ndarray,
    C_true: np.ndarray,
    is_ood: np.ndarray,
    target_b: float,
    cheapest_idx: int,
    prior_c_mean: np.ndarray,
    lambda_init: float,
    pacer: str = "pd_base",
    eta: float = 0.02,
    enforce_hard_cap: bool = True,
) -> Dict[str, object]:
    """Clean online policy runner returning full trace (chosen, lam_trace, forced_fb, q_real, c_real)."""
    T, M = Q_true.shape
    total_budget = float(T * target_b)
    c_fallback = float(prior_c_mean[cheapest_idx])
    scale_b = max(float(target_b), 1e-6)
    lam_max = 100.0 / scale_b
    lam = float(np.clip(lambda_init, 0.0, lam_max))
    cum_cost = 0.0

    chosen = np.empty(T, dtype=np.int64)
    q_real = np.empty(T, dtype=np.float64)
    c_real = np.empty(T, dtype=np.float64)
    lam_trace = np.empty(T, dtype=np.float64)
    forced_fb = np.zeros(T, dtype=bool)

    for t in range(T):
        lam_trace[t] = lam
        rem_steps = T - t
        rem_budget = total_budget - cum_cost
        if enforce_hard_cap and rem_budget <= (rem_steps - 1) * c_fallback + 0.5 * c_fallback:
            m_t = cheapest_idx
            forced_fb[t] = True
        else:
            if pacer == "pathwise":
                b_rem = max(rem_budget / max(rem_steps, 1), 1e-8)
                lam_eff = float(np.clip(lam * ((target_b / b_rem) ** 1.5), 0.0, lam_max))
                scores = Q_sel[t] - lam_eff * C_sel[t]
            else:
                scores = Q_sel[t] - lam * C_sel[t]

            if enforce_hard_cap and pacer != "static":
                max_aff = max(rem_budget - (rem_steps - 1) * c_fallback, c_fallback)
                aff = C_sel[t] <= max_aff * 1.15
                if aff.any():
                    scores = np.where(aff, scores, -1e18)
            m_t = int(np.argmax(scores))

        c_t = float(C_true[t, m_t])
        q_t = float(Q_true[t, m_t])
        chosen[t] = m_t
        c_real[t] = c_t
        q_real[t] = q_t
        cum_cost += c_t

        if pacer == "pd_base":
            step = (eta / scale_b) * ((c_t - target_b) / scale_b)
            lam = float(np.clip(lam + step, 0.0, lam_max))
        elif pacer == "pathwise":
            b_rem_next = max((total_budget - cum_cost) / max(T - t - 1, 1), 1e-8)
            step = (eta / scale_b) * ((c_t - b_rem_next) / scale_b)
            lam = float(np.clip(lam + step, 0.0, lam_max))

    mean_c = float(c_real.mean())
    id_m = ~is_ood
    ood_m = is_ood
    return {
        "mean_quality": float(q_real.mean()),
        "id_quality": float(q_real[id_m].mean()) if id_m.any() else float("nan"),
        "ood_quality": float(q_real[ood_m].mean()) if ood_m.any() else float("nan"),
        "mean_cost": mean_c,
        "target_b": float(target_b),
        "budget_ratio": float(mean_c / max(target_b, 1e-12)),
        "hard_cap_fallback_rate": float(forced_fb.mean()),
        "mean_lambda": float(lam_trace.mean()),
        "chosen": chosen,
        "lam_trace": lam_trace,
        "forced_fb": forced_fb,
        "c_real": c_real,
        "q_real": q_real,
    }


# ---------------------------------------------------------------------------
# Dataset Fold Preparation (Strict Dev Quarantine)
# ---------------------------------------------------------------------------

def _pick_arms(ds: RoutingDataset, tr_idx: np.ndarray) -> Tuple[int, int, int]:
    order_c = np.argsort(ds.C[tr_idx].mean(0))
    M = ds.n_models
    mid1 = int(order_c[max(1, M // 3)])
    mid2 = int(order_c[min(M - 2, max(2, M // 2))])
    if mid2 == mid1:
        mid2 = int(order_c[min(M - 1, mid1 + 1)])
    exp_a = int(order_c[-1])
    if exp_a in (mid1, mid2):
        exp_a = int(order_c[max(0, M - 2)])
    return mid1, mid2, exp_a


def prepare_dev_dataset(kind: str) -> Dict[str, object]:
    """Prepare one dev dataset strictly under Dev Quarantine (split_seed=101)."""
    sp_seed = 101
    has_tokens = False
    in_tok = out_tok = p_in_0 = p_out_0 = None

    if kind == "SPROUT":
        ds, in_tok, out_tok, p_in_0, p_out_0 = load_sprout_with_tokens()
        has_tokens = True
        sp = make_lodo_splits(ds, "RAGBench", seed=sp_seed)
        tr, va, te, ood = sp["id_train"], sp["id_val"], sp["id_test"], sp["ood_test"]
        is_lodo_avail = True
        max_f, svd_d = 8000, 40
        alpha = 3.0
    elif kind == "RouterBench":
        ds = load_routerbench(variant="0shot")
        sp = make_lodo_splits(ds, "MBPP", seed=sp_seed)
        tr, va, te, ood = sp["id_train"], sp["id_val"], sp["id_test"], sp["ood_test"]
        is_lodo_avail = True
        max_f, svd_d = 8000, 40
        alpha = 3.0
    elif kind == "AutoBench_Dev25":
        ds = load_autobench_contextual()
        rng = np.random.default_rng(sp_seed)
        perm = rng.permutation(ds.n_samples)
        n_tr = int(round(0.50 * ds.n_samples))
        n_dv = int(round(0.25 * ds.n_samples))
        tr_all = perm[:n_tr]
        tr = tr_all[: int(round(0.80 * len(tr_all)))]
        va = tr_all[int(round(0.80 * len(tr_all))) :]
        te = perm[n_tr : n_tr + n_dv]
        ood = np.array([], dtype=np.int64)
        is_lodo_avail = False
        max_f, svd_d = 5000, 32
        alpha = 10.0
    elif kind == "Frontier_Dev25":
        ds, in_tok, out_tok, _, _ = load_llmrouterbench_frontier(return_tokens=True)
        has_tokens = True
        rng = np.random.default_rng(sp_seed)
        perm = rng.permutation(ds.n_samples)
        n_tr = int(round(0.50 * ds.n_samples))
        n_dv = int(round(0.25 * ds.n_samples))
        tr_all = perm[:n_tr]
        tr = tr_all[: int(round(0.80 * len(tr_all)))]
        va = tr_all[int(round(0.80 * len(tr_all))) :]
        te = perm[n_tr : n_tr + n_dv]
        ood = np.array([], dtype=np.int64)
        p_in_0, p_out_0 = infer_tariffs_train_only(in_tok[tr], out_tok[tr], ds.C[tr])
        is_lodo_avail = False
        max_f, svd_d = 8000, 40
        alpha = 3.0
    elif kind == "FusionBench":
        ds, in_tok, out_tok, p_in_0, p_out_0 = load_fusionbench(return_tokens=True)
        has_tokens = True
        sp = make_lodo_splits(ds, "math", seed=sp_seed)
        tr, va, te, ood = sp["id_train"], sp["id_val"], sp["id_test"], sp["ood_test"]
        is_lodo_avail = True
        max_f, svd_d = 8000, 40
        alpha = 3.0
    else:
        raise ValueError(f"Unknown dataset kind: {kind}")

    t0 = time.perf_counter()
    print(f"[START PREP] {kind} (N_tr={len(tr)}, N_te={len(te)}, N_ood={len(ood)}, M={ds.n_models})", flush=True)
    pf = PromptFeaturizer(max_features=max_f, svd_dim=svd_d, ctx_svd_dim=8, random_state=sp_seed)
    f_tr = pf.fit_transform_all(ds.prompts[tr])
    f_va = pf.transform_all(ds.prompts[va])
    f_te = pf.transform_all(ds.prompts[te])
    f_oo = pf.transform_all(ds.prompts[ood]) if len(ood) > 0 else f_te
    print(f"  [featurizer] {kind} done in {time.perf_counter()-t0:.1f}s", flush=True)

    # Out-of-fold conditional expected quality proxy E[Y|x, m] strictly within dev-accessible pool
    t_eq = time.perf_counter()
    pool_idx = np.concatenate([tr, va, te, ood]) if len(ood) > 0 else np.concatenate([tr, va, te])
    eq_full = fit_oof_eq_proxy(ds.prompts, ds.domains, ds.subdatasets, ds.Q, pool_idx, n_splits=3, seed=sp_seed)
    print(f"  [eq_proxy] {kind} done in {time.perf_counter()-t_eq:.1f}s", flush=True)
    EQ_va = eq_full[va]
    EQ_te = eq_full[te]
    EQ_oo = eq_full[ood] if len(ood) > 0 else EQ_te

    preds_by_bb: Dict[str, Dict[str, np.ndarray]] = {}
    pred_diag: Dict[str, object] = {}
    for bb in ("ridge_dense", "hgb"):
        pr = ExAnteRoutingPredictors(backbone=bb, alpha_q=alpha, alpha_c=alpha, n_ensemble=1, random_state=sp_seed).fit(
            f_tr, ds.Q[tr], ds.C[tr]
        )
        Qh_va, Ch_va = pr.predict_quality(f_va), pr.predict_cost(f_va)
        Qh_te, Ch_te = pr.predict_quality(f_te), pr.predict_cost(f_te)
        Qh_oo, Ch_oo = pr.predict_quality(f_oo), pr.predict_cost(f_oo)
        preds_by_bb[bb] = {
            "Qh_va": Qh_va, "Ch_va": Ch_va,
            "Qh_te": Qh_te, "Ch_te": Ch_te,
            "Qh_oo": Qh_oo, "Ch_oo": Ch_oo,
        }
        # Diagnostics: MSE/R^2 of Q_hat vs E_Q_Proxy, and error correlations
        q_te_true = ds.Q[te]
        c_te_true = ds.C[te]
        mse_qhat_te = float(np.mean((q_te_true - Qh_te) ** 2))
        mse_eq_te = float(np.mean((q_te_true - EQ_te) ** 2))
        mse_qhat_oo = float(np.mean((ds.Q[ood] - Qh_oo) ** 2)) if len(ood) > 0 else float("nan")
        mse_eq_oo = float(np.mean((ds.Q[ood] - EQ_oo) ** 2)) if len(ood) > 0 else float("nan")

        # Correlation between cost error and quality error / realized cost & quality
        dc = (c_te_true - Ch_te).ravel()
        dq = (q_te_true - Qh_te).ravel()
        corr_dc_dq = float(np.corrcoef(dc, dq)[0, 1]) if np.std(dc) > 1e-12 and np.std(dq) > 1e-12 else 0.0
        corr_ctrue_qtrue = float(np.corrcoef(c_te_true.ravel(), q_te_true.ravel())[0, 1]) if np.std(c_te_true) > 1e-12 and np.std(q_te_true) > 1e-12 else 0.0
        # Within-model average correlation Corr(C_true[:,m], Q_true[:,m]) and Corr(C_true-C_hat, Q_true-Q_hat)
        within_cq = []
        within_err = []
        for m in range(ds.n_models):
            if np.std(c_te_true[:, m]) > 1e-12 and np.std(q_te_true[:, m]) > 1e-12:
                within_cq.append(float(np.corrcoef(c_te_true[:, m], q_te_true[:, m])[0, 1]))
            d_cm = c_te_true[:, m] - Ch_te[:, m]
            d_qm = q_te_true[:, m] - Qh_te[:, m]
            if np.std(d_cm) > 1e-12 and np.std(d_qm) > 1e-12:
                within_err.append(float(np.corrcoef(d_cm, d_qm)[0, 1]))

        pred_diag[bb] = {
            "mse_qhat_id": mse_qhat_te,
            "mse_eq_proxy_id": mse_eq_te,
            "mse_qhat_ood": mse_qhat_oo,
            "mse_eq_proxy_ood": mse_eq_oo,
            "eq_proxy_mse_reduction_id_pct": float((mse_qhat_te - mse_eq_te) / max(mse_qhat_te, 1e-12) * 100.0),
            "eq_proxy_mse_reduction_ood_pct": float((mse_qhat_oo - mse_eq_oo) / max(mse_qhat_oo, 1e-12) * 100.0) if len(ood) > 0 else float("nan"),
            "corr_dc_dq_pooled": corr_dc_dq,
            "corr_ctrue_qtrue_pooled": corr_ctrue_qtrue,
            "corr_ctrue_qtrue_within_model_mean": float(np.mean(within_cq)) if within_cq else 0.0,
            "corr_err_within_model_mean": float(np.mean(within_err)) if within_err else 0.0,
            "c_true_te_mean": float(c_te_true.mean()),
            "c_hat_te_mean": float(Ch_te.mean()),
            "c_log_mae_te": float(np.abs(np.log(np.maximum(c_te_true, 1e-8) / np.maximum(Ch_te, 1e-8))).mean()),
        }

    prior_c = ds.C[tr].mean(axis=0)
    prior_q = ds.Q[tr].mean(axis=0)
    c0, s0 = int(np.argmin(prior_c)), int(np.argmax(prior_q))

    print(
        f"[PREP] {kind:16s} | N_tr={len(tr)} N_te={len(te)} N_ood={len(ood)} M={ds.n_models} "
        f"| Ridge MSE Qhat={pred_diag['ridge_dense']['mse_qhat_id']:.4f} vs EQ={pred_diag['ridge_dense']['mse_eq_proxy_id']:.4f} "
        f"({time.perf_counter()-t0:.1f}s)",
        flush=True,
    )

    return {
        "kind": kind,
        "ds": ds,
        "tr": tr, "va": va, "te": te, "ood": ood,
        "is_lodo_avail": is_lodo_avail,
        "has_tokens": has_tokens,
        "in_tok": in_tok, "out_tok": out_tok,
        "p_in_0": p_in_0, "p_out_0": p_out_0,
        "Q_va": ds.Q[va], "C_va": ds.C[va], "EQ_va": EQ_va,
        "Q_te": ds.Q[te], "C_te": ds.C[te], "EQ_te": EQ_te,
        "Q_oo": ds.Q[ood] if len(ood) > 0 else ds.Q[te],
        "C_oo": ds.C[ood] if len(ood) > 0 else ds.C[te],
        "EQ_oo": EQ_oo,
        "X_te": f_te["bicar_ctx"],
        "X_oo": f_oo["bicar_ctx"],
        "prior_c": prior_c, "prior_q": prior_q, "c0": c0, "s0": s0,
        "preds_by_bb": preds_by_bb,
        "pred_diag": pred_diag,
    }


# ---------------------------------------------------------------------------
# Scenario Builder & Unified D1 Evaluator
# ---------------------------------------------------------------------------

def get_scenarios_for_dataset(kind: str, ds: RoutingDataset, tr_idx: np.ndarray) -> List[Tuple[str, bool, str, Optional[int]]]:
    """Return list of (scenario_name, is_lodo, shock_kind, target_arm_idx)."""
    a1, _, a3 = _pick_arms(ds, tr_idx)
    if kind == "SPROUT":
        m_4om = ds.model_names.index("openai-gpt-4o-mini")
        m_4o = ds.model_names.index("openai-gpt-4o")
        m_o3 = ds.model_names.index("openai-o3-mini")
        return [
            ("ID", False, "none", None),
            ("LODO", True, "none", None),
            ("Price_5x", False, "sym5", m_4om),
            ("Cut025", False, "cut025", m_4o),
            ("Combined", True, "asym_out5", m_o3),
        ]
    elif kind == "RouterBench":
        m_yi = ds.model_names.index("zero-one-ai/Yi-34B-Chat")
        return [
            ("ID", False, "none", None),
            ("LODO", True, "none", None),
            ("Combined", True, "sym5", m_yi),
        ]
    elif kind == "AutoBench_Dev25":
        m_ds = ds.model_names.index("Deepseek-v4-flash-0731")
        return [
            ("ID", False, "none", None),
            ("Price_5x", False, "sym5", m_ds),
        ]
    elif kind == "Frontier_Dev25":
        return [
            ("ID", False, "none", None),
            ("Price_5x", False, "sym5", a1),
            ("Cut025", False, "cut025", a3),
        ]
    elif kind == "FusionBench":
        return [
            ("ID", False, "none", None),
            ("LODO", True, "none", None),
            ("Price_5x", False, "sym5", a1),
            ("Cut025", False, "cut025", a3),
            ("Combined", True, "asym_out5", a1),
        ]
    raise ValueError(kind)


def run_d1_suite() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, object]]:
    t_start = time.perf_counter()
    datasets_order = ("SPROUT", "RouterBench", "AutoBench_Dev25", "Frontier_Dev25", "FusionBench")
    all_rows: List[Dict[str, object]] = []
    margin_rows: List[Dict[str, object]] = []
    pred_diagnostics: Dict[str, object] = {}

    for kind in datasets_order:
        prep = prepare_dev_dataset(kind)
        pred_diagnostics[kind] = prep["pred_diag"]
        ds: RoutingDataset = prep["ds"]
        pc, pq = prep["prior_c"], prep["prior_q"]
        c0, s0 = int(prep["c0"]), int(prep["s0"])
        M = ds.n_models
        T = 400 if kind == "AutoBench_Dev25" else 1000
        t_shock = T // 3
        bfs = (0.03, 0.05, 0.06, 0.10, 0.20, 0.35, 0.50) if kind == "AutoBench_Dev25" else (0.05, 0.10, 0.20, 0.35, 0.50)
        scenarios = get_scenarios_for_dataset(kind, ds, prep["tr"])

        for bb in ("ridge_dense", "hgb"):
            pr = prep["preds_by_bb"][bb]
            for bf in bfs:
                b = float(pc[c0] + bf * (pc[s0] - pc[c0]))
                lam0_dir = calibrate_static_lambda(pr["Qh_va"], pr["Ch_va"], prep["C_va"], b, c0)
                lam0_truec = lam0_dir  # matches EV1..EV5 TrueC-PD convention
                lam0_trueq = calibrate_static_lambda(prep["Q_va"], pr["Ch_va"], prep["C_va"], b, c0)
                lam0_eq = calibrate_static_lambda(prep["EQ_va"], pr["Ch_va"], prep["C_va"], b, c0)
                lam0_tceq = calibrate_static_lambda(prep["EQ_va"], prep["C_va"], prep["C_va"], b, c0)
                lam0_tcq = calibrate_static_lambda(prep["Q_va"], prep["C_va"], prep["C_va"], b, c0)

                for sname, is_lodo, skind, arm_idx in scenarios:
                    for seed in (0, 1):
                        pi_o = 0.40 if is_lodo else 0.0
                        sched = "mixed_uniform" if is_lodo else "id_only"
                        z_te = np.zeros(len(prep["te"]))
                        z_oo = np.zeros(len(prep["Q_oo"]))
                        e_te = np.zeros_like(pr["Qh_te"])
                        e_oo = np.zeros_like(pr["Qh_oo"])

                        st_base = build_stream(
                            prep["Q_te"], prep["C_te"], pr["Qh_te"], pr["Ch_te"], z_te, e_te,
                            prep["Q_oo"], prep["C_oo"], pr["Qh_oo"], pr["Ch_oo"], z_oo, e_oo,
                            T=T, pi_ood=pi_o, schedule=sched, seed=seed + 1010,
                        )
                        idx = st_base.indices
                        ood_m = st_base.is_ood
                        id_m = ~ood_m

                        X_ctx = np.empty((T, prep["X_te"].shape[1]), dtype=np.float64)
                        X_ctx[id_m] = prep["X_te"][idx[id_m]]
                        if ood_m.any():
                            X_ctx[ood_m] = prep["X_oo"][idx[ood_m]]

                        EQ_stream = np.empty((T, M), dtype=np.float64)
                        EQ_stream[id_m] = prep["EQ_te"][idx[id_m]]
                        if ood_m.any():
                            EQ_stream[ood_m] = prep["EQ_oo"][idx[ood_m]]

                        # Apply cost shock if applicable
                        if skind == "none":
                            C_cf = st_base.C_true.copy()
                        elif prep["has_tokens"]:
                            in_t = np.empty((T, M), dtype=np.float64)
                            out_t = np.empty((T, M), dtype=np.float64)
                            in_t[id_m] = prep["in_tok"][prep["te"]][idx[id_m]]
                            out_t[id_m] = prep["out_tok"][prep["te"]][idx[id_m]]
                            if ood_m.any():
                                in_t[ood_m] = prep["in_tok"][prep["ood"]][idx[ood_m]]
                                out_t[ood_m] = prep["out_tok"][prep["ood"]][idx[ood_m]]
                            p_in_tr = np.tile(prep["p_in_0"], (T, 1))
                            p_out_tr = np.tile(prep["p_out_0"], (T, 1))
                            if skind == "sym5":
                                p_in_tr[t_shock:, arm_idx] *= 5.0
                                p_out_tr[t_shock:, arm_idx] *= 5.0
                            elif skind == "asym_out5":
                                p_out_tr[t_shock:, arm_idx] *= 5.0
                            elif skind == "cut025":
                                p_in_tr[t_shock:, arm_idx] *= 0.25
                                p_out_tr[t_shock:, arm_idx] *= 0.25
                            base_lin = np.maximum((in_t * prep["p_in_0"][None, :] + out_t * prep["p_out_0"][None, :]) / 1e6, 1e-12)
                            new_lin = (in_t * p_in_tr + out_t * p_out_tr) / 1e6
                            C_cf = np.maximum(st_base.C_true * (new_lin / base_lin), 1e-9)
                        else:
                            C_cf = st_base.C_true.copy()
                            if skind == "sym5":
                                C_cf[t_shock:, arm_idx] *= 5.0
                            elif skind == "cut025":
                                C_cf[t_shock:, arm_idx] *= 0.25

                        is_post = ood_m if skind == "none" else (np.arange(T) >= t_shock)
                        st = StreamBatch(
                            idx, is_post, st_base.Q_true, C_cf, st_base.Q_hat, st_base.C_hat,
                            st_base.z_ood, st_base.ens_std, sname, pi_o, seed,
                        )
                        p_dim = X_ctx.shape[1] + 1

                        # --- Config 1: PredC + PredQ (Deployable) ---
                        deploy_runs: Dict[str, Dict[str, object]] = {}
                        for cal_n in ("PD-Base", "EWMA-PM", "SignRun-EWMA", "BiCaR-Shared"):
                            r = run_omega_v2_policy(
                                st, X_ctx, b, c0, pc, lam0_dir,
                                calibrator=build_calibrator(cal_n, M, p_dim=p_dim),
                                pacer="pd_base", eta=0.02,
                            )
                            deploy_runs[cal_n] = r

                        r_agg = run_path_b_policy(
                            st, X_ctx, b, c0, pc, lam0_dir,
                            expert_names=("ewma_pm", "bicar_shared"),
                            agg_rule="fixed_share", alpha_share=0.02, eta_w=2.0,
                            agg_combine="log_space", agg_scope="per_model", eta=0.02,
                        )
                        deploy_runs["Agg-FS-PerModel"] = r_agg

                        # --- Config 6B: Deployable Pathwise_Tuned ---
                        r_pw_pd = run_omega_v2_policy(
                            st, X_ctx, b, c0, pc, lam0_dir,
                            calibrator=build_calibrator("PD-Base", M, p_dim=p_dim),
                            pacer="pathwise", eta=0.02,
                        )
                        r_pw_ew = run_omega_v2_policy(
                            st, X_ctx, b, c0, pc, lam0_dir,
                            calibrator=build_calibrator("EWMA-PM", M, p_dim=p_dim),
                            pacer="pathwise", eta=0.02,
                        )

                        # --- Config 6A: [ORACLE: StaticLam*] ---
                        lam_star_stream = calibrate_static_lambda(st.Q_hat, st.C_hat, st.C_true, b, c0)
                        r_stat_lam = _run_online_with_trace(
                            st.Q_hat, st.C_hat, st.Q_true, st.C_true, st.is_ood,
                            b, c0, pc, lam_star_stream, pacer="static", eta=0.0,
                        )

                        # --- Config 2: TrueC + PredQ [ORACLE: TrueCost] ---
                        r_truec = _run_online_with_trace(
                            st.Q_hat, st.C_true, st.Q_true, st.C_true, st.is_ood,
                            b, c0, pc, lam0_truec, pacer="pd_base", eta=0.02,
                        )

                        # --- Config 3: PredC + TrueQ_Outcome & EQ_Proxy ---
                        r_trueq = _run_online_with_trace(
                            st.Q_true, st.C_hat, st.Q_true, st.C_true, st.is_ood,
                            b, c0, pc, lam0_trueq, pacer="pd_base", eta=0.02,
                        )
                        r_eq = _run_online_with_trace(
                            EQ_stream, st.C_hat, st.Q_true, st.C_true, st.is_ood,
                            b, c0, pc, lam0_eq, pacer="pd_base", eta=0.02,
                        )
                        r_tceq = _run_online_with_trace(
                            EQ_stream, st.C_true, st.Q_true, st.C_true, st.is_ood,
                            b, c0, pc, lam0_tceq, pacer="pd_base", eta=0.02,
                        )

                        # --- Config 4: TrueC + TrueQ_Outcome [ORACLE: TrueC+TrueQ] ---
                        r_truecq = _run_online_with_trace(
                            st.Q_true, st.C_true, st.Q_true, st.C_true, st.is_ood,
                            b, c0, pc, lam0_tcq, pacer="pd_base", eta=0.02,
                        )

                        # Also get PD-Base full trace for margin diagnostics
                        r_pd_trace = _run_online_with_trace(
                            st.Q_hat, st.C_hat, st.Q_true, st.C_true, st.is_ood,
                            b, c0, pc, lam0_dir, pacer="pd_base", eta=0.02,
                        )

                        # --- Config 5: [ORACLE: OfflineLP] at target_b & matched realized spend ---
                        c_pd = float(deploy_runs["PD-Base"]["mean_cost"])
                        c_tc = float(r_truec["mean_cost"])
                        c_tcq = float(r_truecq["mean_cost"])
                        c_ewma = float(deploy_runs["EWMA-PM"]["mean_cost"])

                        lp_tcq_b = solve_offline_lp_oracle(st.Q_true, st.C_true, b)
                        lp_tcq_pd = solve_offline_lp_oracle(st.Q_true, st.C_true, c_pd)
                        lp_tcq_tcq = solve_offline_lp_oracle(st.Q_true, st.C_true, c_tcq)
                        lp_hq_b = eval_lp_policy_realized(st.Q_hat, st.C_true, st.Q_true, b)
                        lp_hq_pd = eval_lp_policy_realized(st.Q_hat, st.C_true, st.Q_true, c_pd)
                        lp_hq_tc = eval_lp_policy_realized(st.Q_hat, st.C_true, st.Q_true, c_tc)
                        lp_eq_tc_pd = eval_lp_policy_realized(EQ_stream, st.C_true, st.Q_true, c_pd)

                        meta = {
                            "dataset": kind,
                            "scenario": sname,
                            "backbone": bb,
                            "budget_frac": float(bf),
                            "target_b": b,
                            "seed": seed,
                            "T": T,
                        }

                        method_map = [
                            ("PD-Base", "Deployable:PredC+PredQ", deploy_runs["PD-Base"]),
                            ("EWMA-PM", "Deployable:PredC+PredQ", deploy_runs["EWMA-PM"]),
                            ("SignRun-EWMA", "Deployable:PredC+PredQ", deploy_runs["SignRun-EWMA"]),
                            ("BiCaR-Shared", "Deployable:PredC+PredQ", deploy_runs["BiCaR-Shared"]),
                            ("Agg-FS-PerModel", "Deployable:PredC+PredQ", deploy_runs["Agg-FS-PerModel"]),
                            ("Pathwise_PD", "Deployable:Pathwise", r_pw_pd),
                            ("Pathwise_EWMA", "Deployable:Pathwise", r_pw_ew),
                            ("Oracle_StaticLam", "[ORACLE: StaticLam*]", r_stat_lam),
                            ("TrueC-PD", "[ORACLE: TrueCost]", r_truec),
                            ("PredC+EQ_Proxy", "[ORACLE: EQ_Proxy]", r_eq),
                            ("TrueC+EQ_Proxy", "[ORACLE: TrueC+EQ_Proxy]", r_tceq),
                            ("PredC+TrueQ_Outcome", "[ORACLE: TrueQ_Outcome]", r_trueq),
                            ("TrueCQ-PD", "[ORACLE: TrueC+TrueQ]", r_truecq),
                        ]
                        for m_name, o_tag, res in method_map:
                            row = dict(meta)
                            row.update({
                                "method": m_name,
                                "oracle_tag": o_tag,
                                "mean_quality": float(res["mean_quality"]),
                                "id_quality": float(res.get("id_quality", np.nan)),
                                "ood_quality": float(res.get("ood_quality", np.nan)),
                                "mean_cost": float(res["mean_cost"]),
                                "budget_ratio": float(res["budget_ratio"]),
                                "hard_cap_fallback_rate": float(res.get("hard_cap_fallback_rate", 0.0)),
                                "mean_lambda": float(res.get("mean_lambda", np.nan)),
                            })
                            all_rows.append(row)

                        lp_map = [
                            ("OfflineLP_TrueCQ_TargetB", "[ORACLE: OfflineLP]", lp_tcq_b),
                            ("OfflineLP_TrueCQ_MatchedPD", "[ORACLE: OfflineLP]", lp_tcq_pd),
                            ("OfflineLP_TrueCQ_MatchedTrueCQ", "[ORACLE: OfflineLP]", lp_tcq_tcq),
                            ("OfflineLP_HatQTrueC_TargetB", "[ORACLE: OfflineLP_HatQ]", lp_hq_b),
                            ("OfflineLP_HatQTrueC_MatchedPD", "[ORACLE: OfflineLP_HatQ]", lp_hq_pd),
                            ("OfflineLP_HatQTrueC_MatchedTrueC", "[ORACLE: OfflineLP_HatQ]", lp_hq_tc),
                            ("OfflineLP_EQTrueC_MatchedPD", "[ORACLE: OfflineLP_EQ]", lp_eq_tc_pd),
                        ]
                        for m_name, o_tag, lp_res in lp_map:
                            row = dict(meta)
                            c_lp = float(lp_res["cost"])
                            row.update({
                                "method": m_name,
                                "oracle_tag": o_tag,
                                "mean_quality": float(lp_res["quality"]),
                                "id_quality": np.nan,
                                "ood_quality": np.nan,
                                "mean_cost": c_lp,
                                "budget_ratio": float(c_lp / max(b, 1e-12)),
                                "hard_cap_fallback_rate": 0.0,
                                "mean_lambda": float(lp_res["lambda_star"]) if np.isfinite(lp_res["lambda_star"]) else np.nan,
                            })
                            all_rows.append(row)

                        # --- Routing-score margin & close-call diagnostics ---
                        # Run on seed 0 & 1 across all scenarios/budgets
                        ref_tcq_ch = np.asarray(r_truecq["chosen"], dtype=np.int64)
                        ref_tc_ch = np.asarray(r_truec["chosen"], dtype=np.int64)
                        diag_pd = compute_margin_diagnostics(
                            st.Q_hat, st.C_hat, st.Q_hat, st.Q_true,
                            np.asarray(r_pd_trace["chosen"], dtype=np.int64),
                            np.asarray(r_pd_trace["lam_trace"], dtype=np.float64),
                            np.asarray(r_pd_trace["forced_fb"], dtype=bool),
                            ref_tcq_ch, ref_tc_ch,
                        )
                        diag_row = dict(meta)
                        diag_row["policy"] = "PD-Base"
                        diag_row.update(diag_pd)
                        margin_rows.append(diag_row)

                        diag_tc = compute_margin_diagnostics(
                            st.Q_hat, st.C_true, st.Q_hat, st.Q_true,
                            ref_tc_ch,
                            np.asarray(r_truec["lam_trace"], dtype=np.float64),
                            np.asarray(r_truec["forced_fb"], dtype=bool),
                            ref_tcq_ch, ref_tc_ch,
                        )
                        diag_row_tc = dict(meta)
                        diag_row_tc["policy"] = "TrueC-PD"
                        diag_row_tc.update(diag_tc)
                        margin_rows.append(diag_row_tc)

        print(f"[DONE] {kind} completed ({time.perf_counter() - t_start:.1f}s elapsed)", flush=True)

    df_all = pd.DataFrame(all_rows)
    df_margin = pd.DataFrame(margin_rows)

    # -----------------------------------------------------------------------
    # Compute Matched-Spend Pareto Deltas across budget grid (mean_cost $/query)
    # -----------------------------------------------------------------------
    pareto_rows: List[Dict[str, object]] = []
    # Aggregate across seeds per (dataset, scenario, backbone, budget_frac, method)
    agg = (
        df_all.groupby(["dataset", "scenario", "backbone", "budget_frac", "method"], as_index=False)[
            ["mean_cost", "mean_quality", "budget_ratio"]
        ]
        .mean()
    )

    for (ds_k, sc_k, bb_k), g in agg.groupby(["dataset", "scenario", "backbone"]):
        def _curve(m_name: str) -> Tuple[np.ndarray, np.ndarray]:
            sub = g[g["method"] == m_name].sort_values("mean_cost")
            return sub["mean_cost"].to_numpy(dtype=np.float64), sub["mean_quality"].to_numpy(dtype=np.float64)

        def _delta(cand: str, ref: str) -> float:
            sc, qc = _curve(cand)
            sr, qr = _curve(ref)
            if len(sc) < 2 or len(sr) < 2:
                return float("nan")
            return matched_spend_pareto_delta(sc, qc, sr, qr, n_grid=100)

        cost_h = _delta("TrueC-PD", "PD-Base")
        qual_outcome_h = _delta("PredC+TrueQ_Outcome", "PD-Base")
        eq_proxy_h = _delta("PredC+EQ_Proxy", "PD-Base")
        truec_eq_h = _delta("TrueC+EQ_Proxy", "PD-Base")
        joint_h = _delta("TrueCQ-PD", "PD-Base")
        interaction_outcome = joint_h - (cost_h + qual_outcome_h) if np.isfinite(joint_h) and np.isfinite(cost_h) and np.isfinite(qual_outcome_h) else float("nan")
        interaction_eq = truec_eq_h - (cost_h + eq_proxy_h) if np.isfinite(truec_eq_h) and np.isfinite(cost_h) and np.isfinite(eq_proxy_h) else float("nan")
        lp_ctrl_tcq = _delta("OfflineLP_TrueCQ_TargetB", "TrueCQ-PD")
        lp_ctrl_hatq = _delta("OfflineLP_HatQTrueC_TargetB", "TrueC-PD")
        oracle_lam_h = _delta("Oracle_StaticLam", "PD-Base")
        pathwise_pd_h = _delta("Pathwise_PD", "PD-Base")
        pathwise_ew_h = _delta("Pathwise_EWMA", "PD-Base")
        ewma_h = _delta("EWMA-PM", "PD-Base")
        signrun_h = _delta("SignRun-EWMA", "PD-Base")
        bicar_h = _delta("BiCaR-Shared", "PD-Base")
        agg_fs_h = _delta("Agg-FS-PerModel", "PD-Base")
        truec_vs_agg = _delta("TrueC-PD", "Agg-FS-PerModel")
        noise_vs_signal_gap = qual_outcome_h - eq_proxy_h if np.isfinite(qual_outcome_h) and np.isfinite(eq_proxy_h) else float("nan")

        pareto_rows.append({
            "dataset": ds_k,
            "scenario": sc_k,
            "backbone": bb_k,
            "cost_headroom_pp": cost_h * 100.0,
            "qual_outcome_headroom_pp": qual_outcome_h * 100.0,
            "eq_proxy_headroom_pp": eq_proxy_h * 100.0,
            "outcome_noise_gap_pp": noise_vs_signal_gap * 100.0,
            "truec_eq_headroom_pp": truec_eq_h * 100.0,
            "joint_headroom_pp": joint_h * 100.0,
            "interaction_outcome_pp": interaction_outcome * 100.0,
            "interaction_eq_pp": interaction_eq * 100.0,
            "lp_ctrl_over_truecq_pp": lp_ctrl_tcq * 100.0,
            "lp_ctrl_over_truec_hatq_pp": lp_ctrl_hatq * 100.0,
            "oracle_lam_headroom_pp": oracle_lam_h * 100.0,
            "pathwise_pd_headroom_pp": pathwise_pd_h * 100.0,
            "pathwise_ewma_headroom_pp": pathwise_ew_h * 100.0,
            "ewma_pm_delta_pp": ewma_h * 100.0,
            "signrun_delta_pp": signrun_h * 100.0,
            "bicar_shared_delta_pp": bicar_h * 100.0,
            "agg_fs_delta_pp": agg_fs_h * 100.0,
            "truec_minus_agg_fs_pp": truec_vs_agg * 100.0,
        })

    df_pareto = pd.DataFrame(pareto_rows)

    df_all.to_csv(OUT_DIR / "d1_oracle_headroom.csv", index=False)
    df_pareto.to_csv(TABLES_DIR / "d1_pareto_decomposition.csv", index=False)
    df_margin.to_csv(TABLES_DIR / "d1_margin_diagnostics.csv", index=False)
    (TABLES_DIR / "d1_predictor_diagnostics.json").write_text(json.dumps(pred_diagnostics, indent=2), encoding="utf-8")

    print(
        f"\n[SAVED] d1_oracle_headroom.csv ({len(df_all)} rows), "
        f"d1_pareto_decomposition.csv ({len(df_pareto)} rows), "
        f"d1_margin_diagnostics.csv ({len(df_margin)} rows) in {time.perf_counter() - t_start:.1f}s",
        flush=True,
    )
    return df_all, df_pareto, df_margin, pred_diagnostics


if __name__ == "__main__":
    run_d1_suite()
