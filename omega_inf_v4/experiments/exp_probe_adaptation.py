#!/usr/bin/env python3
"""Few-Shot Labelled Domain Probe Adaptation & Economics Experiment (omega_inf_v4).

EXPLICIT DISCLOSURE:
  All probe adaptation methods evaluated here are **Few-Shot Labelled Adaptation**
  (NEVER label-free). Strict prompt_hash disjointness between probe sets and
  evaluation streams is enforced via assertions at every draw. Source predictors
  (Q_hat, C_hat), featurizers, and z_ood triggers are fit strictly on out-of-domain
  training/validation splits (never touching target domain prompts or labels).

Stages:
  --stage dev  : Tune shrinkage k in {0, 2, 5, 10, 15, 20, 30, 50} strictly on
                 split_seed=101 dev LODO splits (FusionBench math, RouterBench MBPP,
                 SPROUT RAGBench, Frontier Dev HLE) -> probe_adaptation_dev.csv.
  --stage eval : Freeze dev-tuned k* and evaluate on non-dev / sealed domains:
                 Frontier (5 domains), R2-Bench (4 domains), xRouteBench (3 domains),
                 FusionBench (partial_test + 3 LODO domains), RouterBench (seed=202),
                 SPROUT (seed=202) -> probe_adaptation_eval.csv.
                 Includes n in {0, 5, 10, 20, 30, 50} x R=10 disjoint draws,
                 sampling/coverage/cold-start ablations, known vs z_ood triggers,
                 and full diagnostic + net amortized economics across T and c_ann.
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
    load_fusionbench,
    load_routerbench,
    load_sprout_with_tokens,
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

from omega_inf_v4.src.adaptation.probe_adapter import (
    FewShotProbeAdapter,
    ZOODShiftTrigger,
    compute_probe_economics,
    sample_probe_set,
)

RES_DIR = ROOT / "omega_inf_v4" / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)

BACKBONES = ("ridge_dense", "hgb")
BUDGET_FRACS = (0.05, 0.10, 0.20, 0.35, 0.50)
N_GRID = (0, 5, 10, 20, 30, 50)
DEV_K_GRID = (0.0, 2.0, 5.0, 10.0, 15.0, 20.0, 30.0, 50.0)
R_DRAWS = 10
T_STREAM = 600
HORIZONS_T = (300, 600, 1000, 3000, 10000)
C_ANN_GRID = (0.00, 0.01, 0.10)
CONTROLLER_NAME = "pd_damped"
CONTROLLER_ETA = 0.005


def _frontier_dev_hle_splits(ds: RoutingDataset, seed: int = 101) -> Dict[str, np.ndarray]:
    """Match Frontier Dev25 50/25/25 split with HLE as strictly disjoint OOD domain."""
    ood_mask = ds.domains == "hle"
    id_idx = np.where(~ood_mask)[0]
    ood_idx = np.where(ood_mask)[0]
    rng = np.random.default_rng(seed)
    id_hashes = pd.Series(ds.prompt_hashes[id_idx]).unique()
    rng.shuffle(id_hashes)
    n_u = len(id_hashes)
    n_tr_all = int(round(0.50 * n_u))
    n_dv = int(round(0.25 * n_u))
    n_tr = int(round(0.80 * n_tr_all))
    h_tr = set(id_hashes[:n_tr])
    h_va = set(id_hashes[n_tr:n_tr_all])
    h_te = set(id_hashes[n_tr_all : n_tr_all + n_dv])
    used_h = set(str(x) for x in id_hashes)
    tr = np.array([i for i in id_idx if ds.prompt_hashes[i] in h_tr], dtype=np.int64)
    va = np.array([i for i in id_idx if ds.prompt_hashes[i] in h_va], dtype=np.int64)
    te = np.array([i for i in id_idx if ds.prompt_hashes[i] in h_te], dtype=np.int64)
    oo = np.array([i for i in ood_idx if str(ds.prompt_hashes[i]) not in used_h], dtype=np.int64)
    assert len(set(ds.prompt_hashes[tr]) & set(ds.prompt_hashes[oo])) == 0
    return {"id_train": tr, "id_val": va, "id_test": te, "ood_test": oo}


def _fusionbench_partial_test_fold(seed: int = 202) -> Dict[str, object]:
    """Fit frozen source predictors on FusionBench train and target FusionBench-PartialTest."""
    ds_tr = load_fusionbench()
    ds_pt = load_fusionbench_partial_test()
    assert ds_tr.model_names == ds_pt.model_names
    overlap = set(ds_tr.prompt_hashes) & set(ds_pt.prompt_hashes)
    assert len(overlap) == 0, f"Overlap between FusionBench train and PartialTest: {len(overlap)}"

    rng = np.random.default_rng(seed)
    hashes = pd.Series(ds_tr.prompt_hashes).unique()
    rng.shuffle(hashes)
    n_tr = int(round(0.70 * len(hashes)))
    n_va = int(round(0.15 * len(hashes)))
    h_tr, h_va, h_te = set(hashes[:n_tr]), set(hashes[n_tr : n_tr + n_va]), set(hashes[n_tr + n_va :])
    tr = np.array([i for i in range(ds_tr.n_samples) if ds_tr.prompt_hashes[i] in h_tr], dtype=np.int64)
    va = np.array([i for i in range(ds_tr.n_samples) if ds_tr.prompt_hashes[i] in h_va], dtype=np.int64)
    te = np.array([i for i in range(ds_tr.n_samples) if ds_tr.prompt_hashes[i] in h_te], dtype=np.int64)

    return _build_fold_payload(
        dataset_name="FusionBench-PartialTest",
        ood_domain="partial_test_all",
        prompts_all=np.concatenate([ds_tr.prompts, ds_pt.prompts]),
        hashes_all=np.concatenate([ds_tr.prompt_hashes, ds_pt.prompt_hashes]),
        Q_all=np.vstack([ds_tr.Q, ds_pt.Q]),
        C_all=np.vstack([ds_tr.C, ds_pt.C]),
        model_names=ds_tr.model_names,
        tr_idx=tr,
        va_idx=va,
        id_te_idx=te,
        oo_idx=np.arange(ds_tr.n_samples, ds_tr.n_samples + ds_pt.n_samples, dtype=np.int64),
        split_seed=seed,
        dev_overlap=0,
    )


def _build_fold_payload(
    dataset_name: str,
    ood_domain: str,
    prompts_all: np.ndarray,
    hashes_all: np.ndarray,
    Q_all: np.ndarray,
    C_all: np.ndarray,
    model_names: List[str],
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    id_te_idx: np.ndarray,
    oo_idx: np.ndarray,
    split_seed: int,
    dev_overlap: int = 0,
) -> Dict[str, object]:
    """Fit source featurizer, frozen Q_hat/C_hat predictors, and z_ood trigger strictly on ID train/val."""
    # Assert strict prompt_hash isolation between train/val and target domain
    h_fit = set(str(x) for x in hashes_all[tr_idx]) | set(str(x) for x in hashes_all[va_idx])
    h_oo = set(str(x) for x in hashes_all[oo_idx])
    assert len(h_fit & h_oo) == 0, f"Train/val overlap with target OOD {ood_domain}!"

    pf = PromptFeaturizer(max_features=8000, svd_dim=40, ctx_svd_dim=8, random_state=split_seed)
    f_tr = pf.fit_transform_all(prompts_all[tr_idx])
    f_va = pf.transform_all(prompts_all[va_idx])
    f_id = pf.transform_all(prompts_all[id_te_idx])
    f_oo = pf.transform_all(prompts_all[oo_idx])

    trig = ZOODShiftTrigger(scorer_type="cosine_knn", window_size=50, id_fpr_quantile=0.95, min_tau=0.35, seed=split_seed)
    trig.fit(f_tr, f_va)
    z_id = trig.score_z(f_id)
    z_oo = trig.score_z(f_oo)

    # Compute exact ID vs OOD AUROC using Mann-Whitney U equivalence
    from scipy.stats import mannwhitneyu

    u_stat, _ = mannwhitneyu(z_oo, z_id, alternative="greater")
    z_auroc = float(u_stat / max(len(z_id) * len(z_oo), 1))

    pc = C_all[tr_idx].mean(axis=0)
    pq = Q_all[tr_idx].mean(axis=0)
    c0, s0 = int(np.argmin(pc)), int(np.argmax(pq))

    alpha = 10.0 if len(tr_idx) < 1000 else 3.0
    preds: Dict[str, Dict[str, object]] = {}
    for bb in BACKBONES:
        pr = ExAnteRoutingPredictors(
            backbone=bb, alpha_q=alpha, alpha_c=alpha, n_ensemble=1, random_state=split_seed
        ).fit(f_tr, Q_all[tr_idx], C_all[tr_idx])
        Qh_va = pr.predict_quality(f_va)
        Ch_va = pr.predict_cost(f_va)
        lam0_by_bf = {
            bf: calibrate_static_lambda(Qh_va, Ch_va, C_all[va_idx], float(pc[c0] + bf * (pc[s0] - pc[c0])), c0)
            for bf in BUDGET_FRACS
        }
        preds[bb] = {
            "Qh_id": pr.predict_quality(f_id),
            "Ch_id": pr.predict_cost(f_id),
            "Qh_oo": pr.predict_quality(f_oo),
            "Ch_oo": pr.predict_cost(f_oo),
            "lam0_by_bf": lam0_by_bf,
        }

    return {
        "dataset": dataset_name,
        "ood_domain": ood_domain,
        "split_seed": int(split_seed),
        "n_models": int(Q_all.shape[1]),
        "model_names": list(model_names),
        "n_ood_total": int(len(oo_idx)),
        "small_n": int(len(oo_idx) < 110),
        "dev_overlap": int(dev_overlap),
        "c0": c0,
        "s0": s0,
        "prior_c": pc,
        "prior_q": pq,
        "Q_id": Q_all[id_te_idx],
        "C_id": C_all[id_te_idx],
        "X_id": f_id["bicar_ctx"],
        "hashes_id": hashes_all[id_te_idx],
        "z_id": z_id,
        "Q_oo": Q_all[oo_idx],
        "C_oo": C_all[oo_idx],
        "X_oo": f_oo["bicar_ctx"],
        "hashes_oo": hashes_all[oo_idx],
        "z_oo": z_oo,
        "z_tau": float(trig.tau_window_),
        "z_auroc": z_auroc,
        "preds": preds,
    }


def _prepare_lodo_fold(
    ds: RoutingDataset,
    dataset_name: str,
    ood_domain: str,
    split_seed: int,
    train_frac: float = 0.60,
    val_frac: float = 0.15,
    dev_overlap: int = 0,
) -> Dict[str, object]:
    if dataset_name == "LLMRouterBench-Frontier" and ood_domain == "hle" and split_seed == 101:
        sp = _frontier_dev_hle_splits(ds, seed=101)
    else:
        sp = make_lodo_splits(ds, ood_domain, seed=split_seed, train_frac=train_frac, val_frac=val_frac)
    return _build_fold_payload(
        dataset_name=dataset_name,
        ood_domain=ood_domain,
        prompts_all=ds.prompts,
        hashes_all=ds.prompt_hashes,
        Q_all=ds.Q,
        C_all=ds.C,
        model_names=ds.model_names,
        tr_idx=sp["id_train"],
        va_idx=sp["id_val"],
        id_te_idx=sp["id_test"],
        oo_idx=sp["ood_test"],
        split_seed=split_seed,
        dev_overlap=dev_overlap,
    )


def _pairwise_domain_inversion_rate(Q_eff: np.ndarray, Q_true: np.ndarray) -> float:
    """Pairwise ordering inversion rate of domain-mean model qualities (M x M)."""
    qm_true = Q_true.mean(axis=0)
    qm_eff = Q_eff.mean(axis=0)
    M = len(qm_true)
    inv = 0
    tot = 0
    for i in range(M):
        for j in range(i + 1, M):
            dt = qm_true[i] - qm_true[j]
            if abs(dt) <= 1e-6:
                continue
            de = qm_eff[i] - qm_eff[j]
            tot += 1
            if (dt > 0 and de < 0) or (dt < 0 and de > 0) or (abs(de) <= 1e-12):
                inv += 1
    return float(inv / max(tot, 1))


def _fast_ewma_pd_damped_episode(
    Qt_l: List[List[float]],
    Ct_l: List[List[float]],
    Qh_l: List[List[float]],
    Ch_l: List[List[float]],
    T: int,
    M: int,
    target_b: float,
    cheapest_idx: int,
    c_fallback: float,
    lambda_init: float,
    eta: float = CONTROLLER_ETA,
) -> Tuple[float, float, float]:
    """Bit-exact (<= 1e-12) fast implementation of run_v3_policy for EWMA-PM | pd_damped."""
    total_budget = float(target_b * T)
    scale_b = max(float(target_b), 1e-6)
    lam_max = 100.0 / scale_b
    lam = float(lambda_init)
    if lam < 0.0:
        lam = 0.0
    elif lam > lam_max:
        lam = lam_max
    cum_cost = 0.0
    cnt = [0.0] * M
    s_sum = [0.0] * M
    c_mult = [1.0] * M
    q_sum = 0.0
    c_sum = 0.0
    half_cf = 0.5 * c_fallback
    inv_scale_b = 1.0 / max(scale_b, 1e-12)
    step_coef = eta * inv_scale_b * inv_scale_b
    exp = math.exp
    log = math.log
    for t in range(T):
        rem_steps = T - t
        rem_budget = total_budget - cum_cost
        ch_t = Ch_l[t]
        qh_t = Qh_l[t]
        if rem_budget <= (rem_steps - 1) * c_fallback + half_cf:
            m_t = cheapest_idx
        else:
            max_aff = rem_budget - (rem_steps - 1) * c_fallback
            if max_aff < c_fallback:
                max_aff = c_fallback
            aff_lim = max_aff * 1.15
            best_s = -1e18
            best_m = -1
            best_all_s = -1e18
            best_all_m = 0
            for m in range(M):
                ce = ch_t[m] * c_mult[m]
                sc = qh_t[m] - lam * ce
                if sc > best_all_s:
                    best_all_s = sc
                    best_all_m = m
                if ce <= aff_lim and sc > best_s:
                    best_s = sc
                    best_m = m
            m_t = best_m if best_m >= 0 else best_all_m
        c_t = Ct_l[t][m_t]
        q_t = Qt_l[t][m_t]
        cum_cost += c_t
        q_sum += q_t
        c_sum += c_t
        ch_m = ch_t[m_t]
        y_raw = log((c_t if c_t > 1e-8 else 1e-8) / (ch_m if ch_m > 1e-8 else 1e-8))
        y_r = 3.0 if y_raw > 3.0 else (-3.0 if y_raw < -3.0 else y_raw)
        c_new = 0.95 * cnt[m_t] + 1.0
        s_new = 0.95 * s_sum[m_t] + y_r
        cnt[m_t] = c_new
        s_sum[m_t] = s_new
        th = s_new / (c_new + 2.0)
        th_c = 2.5 if th > 2.5 else (-2.2 if th < -2.2 else th)
        c_mult[m_t] = exp(th_c)
        lam = lam + step_coef * (c_t - target_b)
        if lam < 0.0:
            lam = 0.0
        elif lam > lam_max:
            lam = lam_max
    mean_c = c_sum / T
    return mean_c, q_sum / T, mean_c / max(float(target_b), 1e-12)


def _verify_fast_parity() -> None:
    """Assert <= 1e-12 bit-exact equivalence between _fast_ewma_pd_damped_episode and run_v3_policy."""
    rng = np.random.default_rng(123)
    T_p, M_p = 120, 8
    Qt = rng.integers(0, 2, size=(T_p, M_p)).astype(np.float64)
    Ct = rng.uniform(0.0002, 0.01, size=(T_p, M_p))
    Qh = rng.uniform(0.0, 1.0, size=(T_p, M_p))
    Ch = rng.uniform(0.0002, 0.01, size=(T_p, M_p))
    pc = Ct.mean(axis=0)
    st = StreamBatch(np.arange(T_p), np.zeros(T_p, dtype=bool), Qt, Ct, Qh, Ch, np.zeros(T_p), np.zeros((T_p, M_p)), "id", 0.0, 0)
    ref = run_v3_policy(
        st, np.zeros((T_p, 18)), target_b=0.003, cheapest_idx=0, prior_c_mean=pc,
        lambda_init=15.0, cost_calibrator=EwmaPmCalibrator(M_p), controller=CONTROLLER_NAME, eta=CONTROLLER_ETA,
    )
    mc, mq, br = _fast_ewma_pd_damped_episode(
        Qt.tolist(), Ct.tolist(), Qh.tolist(), Ch.tolist(), T_p, M_p, 0.003, 0, float(pc[0]), 15.0, CONTROLLER_ETA
    )
    assert abs(mc - float(ref["mean_cost"])) <= 1e-12
    assert abs(mq - float(ref["mean_quality"])) <= 1e-12
    assert abs(br - float(ref["budget_ratio"])) <= 1e-12


def _eval_stream_curve(
    Q_true_ev: np.ndarray,
    C_true_ev: np.ndarray,
    Q_eff_ev: np.ndarray,
    C_hat_ev: np.ndarray,
    X_ev: np.ndarray,
    prior_c: np.ndarray,
    c0: int,
    s0: int,
    lam0_by_bf: Dict[float, float],
    stream_seed: int,
    T: int = T_STREAM,
) -> Dict[float, Tuple[float, float, float]]:
    """Run EWMA-PM | pd_damped across BUDGET_FRACS and return {bf: (mean_cost, mean_quality, budget_ratio)}."""
    M = Q_true_ev.shape[1]
    z_zeros = np.zeros(len(Q_true_ev), dtype=np.float64)
    e_zeros = np.zeros_like(Q_true_ev)
    st0 = build_stream(
        Q_true_ev, C_true_ev, Q_eff_ev, C_hat_ev, z_zeros, e_zeros,
        Q_true_ev, C_true_ev, Q_eff_ev, C_hat_ev, z_zeros, e_zeros,
        T=T, pi_ood=0.0, schedule="id_only", seed=stream_seed,
    )
    Qt_l = st0.Q_true.tolist()
    Ct_l = st0.C_true.tolist()
    Qh_l = st0.Q_hat.tolist()
    Ch_l = st0.C_hat.tolist()
    cf = float(prior_c[c0])
    out: Dict[float, Tuple[float, float, float]] = {}
    for bf in BUDGET_FRACS:
        b = float(prior_c[c0] + bf * (prior_c[s0] - prior_c[c0]))
        out[bf] = _fast_ewma_pd_damped_episode(
            Qt_l, Ct_l, Qh_l, Ch_l, T, M, b, c0, cf, lam0_by_bf[bf], CONTROLLER_ETA
        )
    return out


def _curve_arrays(curve_dict: Dict[float, Tuple[float, float, float]]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    costs = np.array([curve_dict[bf][0] for bf in BUDGET_FRACS], dtype=np.float64)
    quals = np.array([curve_dict[bf][1] for bf in BUDGET_FRACS], dtype=np.float64)
    brs = np.array([curve_dict[bf][2] for bf in BUDGET_FRACS], dtype=np.float64)
    return costs, quals, brs


def _run_dev_fold_worker(args: Tuple[Dict[str, object], str]) -> List[Dict[str, object]]:
    fold, bb = args
    pr = fold["preds"][bb]
    Q_oo, C_oo, X_oo = fold["Q_oo"], fold["C_oo"], fold["X_oo"]
    Qh_oo, Ch_oo, h_oo = pr["Qh_oo"], pr["Ch_oo"], fold["hashes_oo"]
    all_idx = np.arange(len(Q_oo), dtype=np.int64)
    rows: List[Dict[str, object]] = []

    methods_to_run: List[Tuple[str, float]] = [
        ("No-Adaptation", 0.0),
        ("Direct-Probe-Mean", 0.0),
    ] + [(f"Shrunk-Residual(k={int(k)})", float(k)) for k in DEV_K_GRID]

    for draw in range(R_DRAWS):
        base_seed = 5000 + 100 * draw + (0 if bb == "ridge_dense" else 50)
        # Cache No-Adaptation per draw on same eval_pool as n>0
        # For n=0, evaluate on fixed eval_pool from split_target_probe_and_eval_pools
        sp0 = sample_probe_set(
            all_idx, h_oo, Qh_oo, Ch_oo, Q_oo, n_prompts=0, sampling="balanced_random", seed=base_seed
        )
        ev0 = sp0.eval_pool
        stream_seed = 9000 + draw
        ref_curve0 = _eval_stream_curve(
            Q_oo[ev0], C_oo[ev0], Qh_oo[ev0], Ch_oo[ev0], X_oo[ev0],
            fold["prior_c"], fold["c0"], fold["s0"], pr["lam0_by_bf"], stream_seed=stream_seed,
        )
        cr0, qr0, br0 = _curve_arrays(ref_curve0)
        rows.append({
            "dataset": fold["dataset"], "ood_domain": fold["ood_domain"], "split_seed": fold["split_seed"],
            "backbone": bb, "n_models": fold["n_models"], "draw": draw, "n_prompts": 0,
            "n_model_evals": 0, "shrinkage_k": np.nan, "method": "No-Adaptation",
            "q_mse_eval": float(np.mean((Qh_oo[ev0] - Q_oo[ev0]) ** 2)),
            "rank_inv_rate": _pairwise_domain_inversion_rate(Qh_oo[ev0], Q_oo[ev0]),
            "mean_quality": float(qr0.mean()), "mean_cost": float(cr0.mean()),
            "mean_br": float(br0.mean()), "max_br": float(br0.max()),
            "pareto_diag_pp": 0.0, "pct_saved_diag": 0.0, "usd_saved_per_1k_diag": 0.0,
            "probe_inf_usd": 0.0,
        })

        for n_p in N_GRID:
            if n_p == 0:
                continue
            sp = sample_probe_set(
                all_idx, h_oo, Qh_oo, Ch_oo, Q_oo, n_prompts=n_p, sampling="balanced_random", seed=base_seed
            )
            pr_idx, ev = sp.probe_selected, sp.eval_pool
            # Evaluate reference on exact same ev if small_domain_mode changed ev
            if np.array_equal(ev, ev0):
                cr_ref, qr_ref = cr0, qr0
            else:
                rc = _eval_stream_curve(
                    Q_oo[ev], C_oo[ev], Qh_oo[ev], Ch_oo[ev], X_oo[ev],
                    fold["prior_c"], fold["c0"], fold["s0"], pr["lam0_by_bf"], stream_seed=stream_seed,
                )
                cr_ref, qr_ref, _ = _curve_arrays(rc)

            for m_label, k_val in methods_to_run:
                if m_label == "No-Adaptation":
                    continue
                if m_label == "Direct-Probe-Mean":
                    ad = FewShotProbeAdapter(method="direct_probe_mean", shrinkage_k=0.0)
                elif k_val == 0.0:
                    ad = FewShotProbeAdapter(method="unshrunk_residual", shrinkage_k=0.0)
                else:
                    ad = FewShotProbeAdapter(method="shrunk_residual", shrinkage_k=k_val)

                ad.fit(Qh_oo[pr_idx], Q_oo[pr_idx], obs_mask=sp.obs_mask, C_true_probe=C_oo[pr_idx])
                Q_eff_ev = ad.transform_quality(Qh_oo[ev])
                c_curve = _eval_stream_curve(
                    Q_oo[ev], C_oo[ev], Q_eff_ev, Ch_oo[ev], X_oo[ev],
                    fold["prior_c"], fold["c0"], fold["s0"], pr["lam0_by_bf"], stream_seed=stream_seed,
                )
                cc, qc, brc = _curve_arrays(c_curve)
                dp = matched_spend_pareto_delta(cc, qc, cr_ref, qr_ref)
                sav = matched_quality_dollar_savings(cc, qc, cr_ref, qr_ref)
                rows.append({
                    "dataset": fold["dataset"], "ood_domain": fold["ood_domain"], "split_seed": fold["split_seed"],
                    "backbone": bb, "n_models": fold["n_models"], "draw": draw, "n_prompts": int(n_p),
                    "n_model_evals": int(ad.n_model_evals),
                    "shrinkage_k": k_val if "Shrunk" in m_label else np.nan,
                    "method": "Unshrunk-Residual" if k_val == 0.0 and "Shrunk" in m_label else m_label,
                    "q_mse_eval": float(np.mean((np.clip(Q_eff_ev, 0.0, 1.0) - Q_oo[ev]) ** 2)),
                    "rank_inv_rate": _pairwise_domain_inversion_rate(Q_eff_ev, Q_oo[ev]),
                    "mean_quality": float(qc.mean()), "mean_cost": float(cc.mean()),
                    "mean_br": float(brc.mean()), "max_br": float(brc.max()),
                    "pareto_diag_pp": float(dp * 100.0) if np.isfinite(dp) else np.nan,
                    "pct_saved_diag": float(sav["pct_cost_saved"]),
                    "usd_saved_per_1k_diag": float(sav["usd_saved_per_1k"]),
                    "probe_inf_usd": float(ad.probe_inf_cost_usd),
                })
    return rows


def _load_dataset_by_key(ds_key: str) -> RoutingDataset:
    if ds_key == "fusionbench":
        return load_fusionbench()
    if ds_key == "routerbench":
        return load_routerbench("0shot")
    if ds_key == "sprout":
        return load_sprout_with_tokens()[0]
    if ds_key == "frontier":
        return load_llmrouterbench_frontier()
    if ds_key == "r2bench":
        return load_r2bench_routerarena()
    if ds_key == "xroutebench":
        return load_xroutebench_memory_ts()
    raise ValueError(f"Unknown ds_key: {ds_key!r}")


def _dev_spec_worker(spec: Tuple[str, str, str, int, float, float, int]) -> List[Dict[str, object]]:
    ds_key, dataset_name, ood_domain, split_seed, train_frac, val_frac, dev_overlap = spec
    t0 = time.perf_counter()
    ds = _load_dataset_by_key(ds_key)
    fold = _prepare_lodo_fold(
        ds, dataset_name, ood_domain, split_seed=split_seed,
        train_frac=train_frac, val_frac=val_frac, dev_overlap=dev_overlap,
    )
    del ds
    out_rows: List[Dict[str, object]] = []
    for bb in BACKBONES:
        out_rows.extend(_run_dev_fold_worker((fold, bb)))
    print(f"  [DEV FOLD DONE] {dataset_name}:{ood_domain} ({len(out_rows)} rows) in {time.perf_counter() - t0:.1f}s", flush=True)
    return out_rows


def _eval_spec_worker(spec: Tuple[str, str, str, int, float, float, int, float]) -> List[Dict[str, object]]:
    ds_key, dataset_name, ood_domain, split_seed, train_frac, val_frac, dev_overlap, k_star = spec
    t0 = time.perf_counter()
    if ds_key == "fusionbench_partial_test":
        fold = _fusionbench_partial_test_fold(seed=split_seed)
    else:
        ds = _load_dataset_by_key(ds_key)
        fold = _prepare_lodo_fold(
            ds, dataset_name, ood_domain, split_seed=split_seed,
            train_frac=train_frac, val_frac=val_frac, dev_overlap=dev_overlap,
        )
        del ds
    out_rows: List[Dict[str, object]] = []
    for bb in BACKBONES:
        main_r, econ_r = _run_eval_fold_worker((fold, bb, k_star))
        out_rows.extend(main_r)
        out_rows.extend(econ_r)
    print(f"  [EVAL FOLD DONE] {dataset_name}:{ood_domain} ({len(out_rows)} rows) in {time.perf_counter() - t0:.1f}s", flush=True)
    return out_rows


def run_dev_stage() -> float:
    print("=== DEV STAGE: Tuning Shrinkage k Strictly on split_seed=101 LODO ===", flush=True)
    t0 = time.perf_counter()

    specs = [
        ("fusionbench", "FusionBench", "math", 101, 0.60, 0.20, 1),
        ("routerbench", "RouterBench-0shot", "MBPP", 101, 0.60, 0.20, 1),
        ("sprout", "SPROUT-o3mini", "RAGBench", 101, 0.60, 0.20, 1),
        ("frontier", "LLMRouterBench-Frontier", "hle", 101, 0.60, 0.15, 1),
    ]
    rows: List[Dict[str, object]] = []
    with ProcessPoolExecutor(max_workers=4) as ex:
        for res_rows in ex.map(_dev_spec_worker, specs):
            rows.extend(res_rows)

    df = pd.DataFrame(rows)
    out_path = RES_DIR / "probe_adaptation_dev.csv"
    df.to_csv(out_path, index=False)
    mb = out_path.stat().st_size / (1024 * 1024)
    print(f"[DEV] Saved {len(df)} rows ({mb:.3f} MB) in {time.perf_counter() - t0:.1f}s", flush=True)

    # Select k* maximizing mean Pareto gain across positive n in {5..50}
    sub = df[(df["n_prompts"] > 0) & (df["method"].str.startswith("Shrunk-Residual") | (df["method"] == "Unshrunk-Residual"))]
    summary = sub.groupby(["method", "shrinkage_k"], dropna=False, as_index=False).agg(
        mean_pareto_pp=("pareto_diag_pp", "mean"),
        mean_pct_saved=("pct_saved_diag", "mean"),
        mean_q_mse=("q_mse_eval", "mean"),
        mean_rank_inv=("rank_inv_rate", "mean"),
    ).sort_values("mean_pareto_pp", ascending=False)
    print("\n[DEV TUNING SUMMARY across n in {5,10,20,30,50}]:")
    print(summary.to_string(index=False), flush=True)

    # Also show by n
    piv_n = sub.pivot_table(index="method", columns="n_prompts", values="pareto_diag_pp", aggfunc="mean")
    print("\n[DEV PARETO (pp) BY n]:")
    print(piv_n.round(4).to_string(), flush=True)

    best_k = float(summary.iloc[0]["shrinkage_k"])
    print(f"\n[DEV WINNER FROZEN] k* = {best_k}", flush=True)
    return best_k


def _run_eval_fold_worker(args: Tuple[Dict[str, object], str, float]) -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    """Run main n-sweep, sampling ablation, trigger ablation, and economics for one (fold, backbone)."""
    fold, bb, k_star = args
    pr = fold["preds"][bb]
    Q_oo, C_oo, X_oo, h_oo = fold["Q_oo"], fold["C_oo"], fold["X_oo"], fold["hashes_oo"]
    Qh_oo, Ch_oo = pr["Qh_oo"], pr["Ch_oo"]
    Q_id, C_id, X_id, h_id = fold["Q_id"], fold["C_id"], fold["X_id"], fold["hashes_id"]
    Qh_id, Ch_id = pr["Qh_id"], pr["Ch_id"]
    all_oo_idx = np.arange(len(Q_oo), dtype=np.int64)
    all_id_idx = np.arange(len(Q_id), dtype=np.int64)
    lam_ref_20 = float(pr["lam0_by_bf"][0.20])

    main_rows: List[Dict[str, object]] = []
    curve_store: Dict[Tuple[int, str], List[Tuple[np.ndarray, np.ndarray, float, int]]] = {}

    finalists = (
        ("Shrunk-Residual", "shrunk_residual", float(k_star)),
        ("Unshrunk-Residual", "unshrunk_residual", 0.0),
        ("Direct-Probe-Mean", "direct_probe_mean", 0.0),
    )

    # 1. Main sweep: n in {0, 5, 10, 20, 30, 50} x R=10 disjoint draws
    for draw in range(R_DRAWS):
        base_seed = 10000 + 100 * draw + (0 if bb == "ridge_dense" else 50)
        stream_seed = 20000 + draw

        sp0 = sample_probe_set(all_oo_idx, h_oo, Qh_oo, Ch_oo, Q_oo, n_prompts=0, sampling="balanced_random", seed=base_seed)
        ev0 = sp0.eval_pool
        ref_curve0 = _eval_stream_curve(
            Q_oo[ev0], C_oo[ev0], Qh_oo[ev0], Ch_oo[ev0], X_oo[ev0],
            fold["prior_c"], fold["c0"], fold["s0"], pr["lam0_by_bf"], stream_seed=stream_seed,
        )
        cr0, qr0, br0 = _curve_arrays(ref_curve0)
        curve_store.setdefault((0, "No-Adaptation"), []).append((cr0, qr0, 0.0, 0))

        main_rows.append({
            "row_type": "main",
            "dataset": fold["dataset"], "ood_domain": fold["ood_domain"],
            "backbone": bb, "n_models": fold["n_models"],
            "n_eval_avail": int(len(ev0)), "dev_overlap": fold["dev_overlap"],
            "draw": draw, "n_prompts": 0, "n_model_evals": 0, "model_coverage": 0.0,
            "shrinkage_k": 0.0, "method": "No-Adaptation", "sampling": "none",
            "trigger_mode": "none", "stream_domain": "OOD", "triggered": 0,
            "mean_z_window": float(np.mean(fold["z_oo"][:50])), "z_auroc": fold["z_auroc"],
            "q_mse_eval": float(np.mean((Qh_oo[ev0] - Q_oo[ev0]) ** 2)),
            "rank_inv_rate": _pairwise_domain_inversion_rate(Qh_oo[ev0], Q_oo[ev0]),
            "mean_quality": float(qr0.mean()), "mean_cost": float(cr0.mean()),
            "mean_br": float(br0.mean()), "max_br": float(br0.max()),
            "pareto_diag_pp": 0.0, "pct_saved_diag": 0.0, "usd_saved_per_1k_diag": 0.0,
            "probe_inf_usd": 0.0,
        })

        for n_p in N_GRID:
            if n_p == 0:
                continue
            sp = sample_probe_set(all_oo_idx, h_oo, Qh_oo, Ch_oo, Q_oo, n_prompts=n_p, sampling="balanced_random", seed=base_seed)
            pr_idx, ev = sp.probe_selected, sp.eval_pool
            if np.array_equal(ev, ev0):
                cr_ref, qr_ref = cr0, qr0
            else:
                rc = _eval_stream_curve(
                    Q_oo[ev], C_oo[ev], Qh_oo[ev], Ch_oo[ev], X_oo[ev],
                    fold["prior_c"], fold["c0"], fold["s0"], pr["lam0_by_bf"], stream_seed=stream_seed,
                )
                cr_ref, qr_ref, _ = _curve_arrays(rc)
                curve_store.setdefault((n_p, "No-Adaptation_ref"), []).append((cr_ref, qr_ref, 0.0, 0))

            for m_label, m_code, k_val in finalists:
                ad = FewShotProbeAdapter(method=m_code, shrinkage_k=k_val)
                ad.fit(Qh_oo[pr_idx], Q_oo[pr_idx], obs_mask=sp.obs_mask, C_true_probe=C_oo[pr_idx])
                Q_eff_ev = ad.transform_quality(Qh_oo[ev])
                c_curve = _eval_stream_curve(
                    Q_oo[ev], C_oo[ev], Q_eff_ev, Ch_oo[ev], X_oo[ev],
                    fold["prior_c"], fold["c0"], fold["s0"], pr["lam0_by_bf"], stream_seed=stream_seed,
                )
                cc, qc, brc = _curve_arrays(c_curve)
                dp = matched_spend_pareto_delta(cc, qc, cr_ref, qr_ref)
                sav = matched_quality_dollar_savings(cc, qc, cr_ref, qr_ref)
                curve_store.setdefault((n_p, m_label), []).append((cc, qc, float(ad.probe_inf_cost_usd), int(ad.n_model_evals)))

                main_rows.append({
                    "row_type": "main",
                    "dataset": fold["dataset"], "ood_domain": fold["ood_domain"],
                    "backbone": bb, "n_models": fold["n_models"],
                    "n_eval_avail": int(len(ev)), "dev_overlap": fold["dev_overlap"],
                    "draw": draw, "n_prompts": int(n_p), "n_model_evals": int(ad.n_model_evals),
                    "model_coverage": float(ad.model_coverage),
                    "shrinkage_k": float(k_val), "method": m_label, "sampling": "balanced_random",
                    "trigger_mode": "known_domain", "stream_domain": "OOD", "triggered": 1,
                    "mean_z_window": float(np.mean(fold["z_oo"][pr_idx])), "z_auroc": fold["z_auroc"],
                    "q_mse_eval": float(np.mean((np.clip(Q_eff_ev, 0.0, 1.0) - Q_oo[ev]) ** 2)),
                    "rank_inv_rate": _pairwise_domain_inversion_rate(Q_eff_ev, Q_oo[ev]),
                    "mean_quality": float(qc.mean()), "mean_cost": float(cc.mean()),
                    "mean_br": float(brc.mean()), "max_br": float(brc.max()),
                    "pareto_diag_pp": float(dp * 100.0) if np.isfinite(dp) else np.nan,
                    "pct_saved_diag": float(sav["pct_cost_saved"]),
                    "usd_saved_per_1k_diag": float(sav["usd_saved_per_1k"]),
                    "probe_inf_usd": float(ad.probe_inf_cost_usd),
                })

        if draw >= 5:
            continue

        # 2. Sampling, Model Coverage & Cold-Start Ablations at n=20 (R=5 draws -> 200 paired clusters)
        n_ab = 20
        for samp in (
            "uncertainty_margin",
            "uncertainty_entropy",
            "top_k_models",
            "top_k_matched",
            "selected_arm_only_n",
            "selected_arm_only_matched",
        ):
            sp_s = sample_probe_set(
                all_oo_idx, h_oo, Qh_oo, Ch_oo, Q_oo, n_prompts=n_ab, sampling=samp,
                seed=base_seed, shrinkage_k=float(k_star), lambda_ref=lam_ref_20,
            )
            pr_s, ev_s = sp_s.probe_selected, sp_s.eval_pool
            if np.array_equal(ev_s, ev0):
                cr_ref, qr_ref = cr0, qr0
            else:
                rc = _eval_stream_curve(
                    Q_oo[ev_s], C_oo[ev_s], Qh_oo[ev_s], Ch_oo[ev_s], X_oo[ev_s],
                    fold["prior_c"], fold["c0"], fold["s0"], pr["lam0_by_bf"], stream_seed=stream_seed,
                )
                cr_ref, qr_ref, _ = _curve_arrays(rc)

            ad = FewShotProbeAdapter(method="shrunk_residual", shrinkage_k=float(k_star))
            ad.fit(Qh_oo[pr_s], Q_oo[pr_s], obs_mask=sp_s.obs_mask, C_true_probe=C_oo[pr_s])
            Q_eff_ev = ad.transform_quality(Qh_oo[ev_s])
            c_curve = _eval_stream_curve(
                Q_oo[ev_s], C_oo[ev_s], Q_eff_ev, Ch_oo[ev_s], X_oo[ev_s],
                fold["prior_c"], fold["c0"], fold["s0"], pr["lam0_by_bf"], stream_seed=stream_seed,
            )
            cc, qc, brc = _curve_arrays(c_curve)
            dp = matched_spend_pareto_delta(cc, qc, cr_ref, qr_ref)
            sav = matched_quality_dollar_savings(cc, qc, cr_ref, qr_ref)
            main_rows.append({
                "row_type": "samp",
                "dataset": fold["dataset"], "ood_domain": fold["ood_domain"],
                "backbone": bb, "n_models": fold["n_models"],
                "n_eval_avail": int(len(ev_s)), "dev_overlap": fold["dev_overlap"],
                "draw": draw, "n_prompts": int(len(pr_s)), "n_model_evals": int(ad.n_model_evals),
                "model_coverage": float(ad.model_coverage),
                "shrinkage_k": float(k_star), "method": "Shrunk-Residual", "sampling": samp,
                "trigger_mode": "known_domain", "stream_domain": "OOD", "triggered": 1,
                "mean_z_window": float(np.mean(fold["z_oo"][pr_s])), "z_auroc": fold["z_auroc"],
                "q_mse_eval": float(np.mean((np.clip(Q_eff_ev, 0.0, 1.0) - Q_oo[ev_s]) ** 2)),
                "rank_inv_rate": _pairwise_domain_inversion_rate(Q_eff_ev, Q_oo[ev_s]),
                "mean_quality": float(qc.mean()), "mean_cost": float(cc.mean()),
                "mean_br": float(brc.mean()), "max_br": float(brc.max()),
                "pareto_diag_pp": float(dp * 100.0) if np.isfinite(dp) else np.nan,
                "pct_saved_diag": float(sav["pct_cost_saved"]),
                "usd_saved_per_1k_diag": float(sav["usd_saved_per_1k"]),
                "probe_inf_usd": float(ad.probe_inf_cost_usd),
            })

        # 3. Trigger Ablation: Known-Domain vs Unsupervised z_ood Trigger on ID vs OOD streams (n=20)
        for s_dom, Q_s, C_s, Qh_s, Ch_s, X_s, h_s, z_s in (
            ("ID", Q_id, C_id, Qh_id, Ch_id, X_id, h_id, fold["z_id"]),
            ("OOD", Q_oo, C_oo, Qh_oo, Ch_oo, X_oo, h_oo, fold["z_oo"]),
        ):
            idx_s = np.arange(len(Q_s), dtype=np.int64)
            sp_t = sample_probe_set(idx_s, h_s, Qh_s, Ch_s, Q_s, n_prompts=n_ab, sampling="balanced_random", seed=base_seed + 77)
            pr_t, ev_t = sp_t.probe_selected, sp_t.eval_pool
            # Detection window = first 50 prompts of probe_pool (unlabelled!)
            win_idx = sp_t.probe_pool[: min(50, len(sp_t.probe_pool))]
            mean_z_win = float(np.mean(z_s[win_idx]))
            z_fired = int(mean_z_win > fold["z_tau"])

            ref_c_t = _eval_stream_curve(
                Q_s[ev_t], C_s[ev_t], Qh_s[ev_t], Ch_s[ev_t], X_s[ev_t],
                fold["prior_c"], fold["c0"], fold["s0"], pr["lam0_by_bf"], stream_seed=stream_seed + 33,
            )
            cr_t, qr_t, br_t = _curve_arrays(ref_c_t)

            ad_t = FewShotProbeAdapter(method="shrunk_residual", shrinkage_k=float(k_star))
            ad_t.fit(Qh_s[pr_t], Q_s[pr_t], obs_mask=sp_t.obs_mask, C_true_probe=C_s[pr_t])
            Q_eff_t = ad_t.transform_quality(Qh_s[ev_t])
            ad_c_t = _eval_stream_curve(
                Q_s[ev_t], C_s[ev_t], Q_eff_t, Ch_s[ev_t], X_s[ev_t],
                fold["prior_c"], fold["c0"], fold["s0"], pr["lam0_by_bf"], stream_seed=stream_seed + 33,
            )
            ca_t, qa_t, bra_t = _curve_arrays(ad_c_t)
            dp_a = matched_spend_pareto_delta(ca_t, qa_t, cr_t, qr_t)
            sav_a = matched_quality_dollar_savings(ca_t, qa_t, cr_t, qr_t)

            for trig_mode, is_fired in (("known_domain", 1), ("z_ood_trigger", z_fired)):
                if is_fired:
                    cc_u, qc_u, brc_u = ca_t, qa_t, bra_t
                    dp_u = float(dp_a * 100.0) if np.isfinite(dp_a) else np.nan
                    pct_u, usd_u = float(sav_a["pct_cost_saved"]), float(sav_a["usd_saved_per_1k"])
                    p_inf, n_ev_u, cov_u = float(ad_t.probe_inf_cost_usd), int(ad_t.n_model_evals), float(ad_t.model_coverage)
                    mse_u, inv_u = float(np.mean((np.clip(Q_eff_t, 0.0, 1.0) - Q_s[ev_t]) ** 2)), _pairwise_domain_inversion_rate(Q_eff_t, Q_s[ev_t])
                else:
                    cc_u, qc_u, brc_u = cr_t, qr_t, br_t
                    dp_u, pct_u, usd_u = 0.0, 0.0, 0.0
                    p_inf, n_ev_u, cov_u = 0.0, 0, 0.0
                    mse_u, inv_u = float(np.mean((Qh_s[ev_t] - Q_s[ev_t]) ** 2)), _pairwise_domain_inversion_rate(Qh_s[ev_t], Q_s[ev_t])

                main_rows.append({
                    "row_type": "trig",
                    "dataset": fold["dataset"], "ood_domain": fold["ood_domain"],
                    "backbone": bb, "n_models": fold["n_models"],
                    "n_eval_avail": int(len(ev_t)), "dev_overlap": fold["dev_overlap"],
                    "draw": draw, "n_prompts": int(n_ab if is_fired else 0), "n_model_evals": n_ev_u,
                    "model_coverage": cov_u, "shrinkage_k": float(k_star),
                    "method": "Shrunk-Residual" if is_fired else "No-Adaptation",
                    "sampling": "balanced_random" if is_fired else "none",
                    "trigger_mode": trig_mode, "stream_domain": s_dom, "triggered": int(is_fired),
                    "mean_z_window": mean_z_win, "z_auroc": fold["z_auroc"],
                    "q_mse_eval": mse_u, "rank_inv_rate": inv_u,
                    "mean_quality": float(qc_u.mean()), "mean_cost": float(cc_u.mean()),
                    "mean_br": float(brc_u.mean()), "max_br": float(brc_u.max()),
                    "pareto_diag_pp": dp_u, "pct_saved_diag": pct_u, "usd_saved_per_1k_diag": usd_u,
                    "probe_inf_usd": p_inf,
                })

    # 4. Full Probe Economics (averaged across R=10 draws per (n, method) to form clean Pareto hulls)
    econ_rows: List[Dict[str, object]] = []
    ref0_list = curve_store[(0, "No-Adaptation")]
    cr0_mean = np.mean([x[0] for x in ref0_list], axis=0)
    qr0_mean = np.mean([x[1] for x in ref0_list], axis=0)

    for n_p in N_GRID:
        if n_p == 0:
            continue
        if (n_p, "No-Adaptation_ref") in curve_store:
            rl = curve_store[(n_p, "No-Adaptation_ref")]
            cr_m = np.mean([x[0] for x in rl], axis=0)
            qr_m = np.mean([x[1] for x in rl], axis=0)
        else:
            cr_m, qr_m = cr0_mean, qr0_mean

        for m_label, _, k_val in finalists:
            cl = curve_store[(n_p, m_label)]
            cc_m = np.mean([x[0] for x in cl], axis=0)
            qc_m = np.mean([x[1] for x in cl], axis=0)
            p_inf_m = float(np.mean([x[2] for x in cl]))
            n_evals_m = int(round(np.mean([x[3] for x in cl])))

            # Store full T x c_ann grid for Shrunk-Residual (and n=20 for Unshrunk/Direct to keep CSV < 2.5 MB)
            econ = compute_probe_economics(
                cc_m, qc_m, cr_m, qr_m,
                probe_inf_usd=p_inf_m, n_model_evals=n_evals_m,
                horizons_T=HORIZONS_T, c_ann_grid=C_ANN_GRID,
            )
            for h_row in econ["horizons"]:
                if m_label != "Shrunk-Residual" and n_p != 20:
                    continue
                econ_rows.append({
                    "row_type": "econ",
                    "dataset": fold["dataset"], "ood_domain": fold["ood_domain"],
                    "backbone": bb, "n_models": fold["n_models"],
                    "dev_overlap": fold["dev_overlap"],
                    "n_prompts": int(n_p), "n_model_evals": n_evals_m, "shrinkage_k": float(k_val),
                    "method": m_label,
                    "pareto_diag_pp": econ["pareto_diag_pp"],
                    "pct_saved_diag": econ["pct_saved_diag"],
                    "usd_saved_per_1k_diag": econ["usd_saved_per_1k_diag"],
                    "q_overlap_span": econ["q_overlap_span"],
                    **h_row,
                })

    return main_rows, econ_rows


def run_eval_stage(shrinkage_k: float) -> None:
    print(f"\n=== EVAL STAGE (frozen shrinkage k* = {shrinkage_k}) ===", flush=True)
    t0 = time.perf_counter()
    k_val = float(shrinkage_k)

    specs = [
        # 1. Frontier 5 domains (seed=202)
        ("frontier", "LLMRouterBench-Frontier", "mmlupro", 202, 0.60, 0.15, 0, k_val),
        ("frontier", "LLMRouterBench-Frontier", "simpleqa", 202, 0.60, 0.15, 0, k_val),
        ("frontier", "LLMRouterBench-Frontier", "hle", 202, 0.60, 0.15, 1, k_val),
        ("frontier", "LLMRouterBench-Frontier", "arc-agi", 202, 0.60, 0.15, 0, k_val),
        ("frontier", "LLMRouterBench-Frontier", "aime", 202, 0.60, 0.15, 0, k_val),
        # 2. R2-Bench 4 domains (seed=202)
        ("r2bench", "R2-Bench-RouterArena", "MMLUPro", 202, 0.60, 0.15, 0, k_val),
        ("r2bench", "R2-Bench-RouterArena", "OpenTDB", 202, 0.60, 0.15, 0, k_val),
        ("r2bench", "R2-Bench-RouterArena", "MedicalQA", 202, 0.60, 0.15, 0, k_val),
        ("r2bench", "R2-Bench-RouterArena", "QANTA", 202, 0.60, 0.15, 0, k_val),
        # 3. xRouteBench 3 domains (seed=202)
        ("xroutebench", "xRouteBench-MemoryTS", "locomo", 202, 0.60, 0.15, 0, k_val),
        ("xroutebench", "xRouteBench-MemoryTS", "longmemeval", 202, 0.60, 0.15, 0, k_val),
        ("xroutebench", "xRouteBench-MemoryTS", "timeseries", 202, 0.60, 0.15, 0, k_val),
        # 4. FusionBench PartialTest + 3 non-dev LODO domains (seed=202)
        ("fusionbench_partial_test", "FusionBench-PartialTest", "partial_test_all", 202, 0.70, 0.15, 0, k_val),
        ("fusionbench", "FusionBench-LODO", "gpqa", 202, 0.60, 0.15, 0, k_val),
        ("fusionbench", "FusionBench-LODO", "mbpp", 202, 0.60, 0.15, 0, k_val),
        ("fusionbench", "FusionBench-LODO", "gsm8k", 202, 0.60, 0.15, 0, k_val),
        # 5. RouterBench non-dev seed=202
        ("routerbench", "RouterBench-0shot", "MBPP", 202, 0.60, 0.20, 0, k_val),
        ("routerbench", "RouterBench-0shot", "Chinese-Eval", 202, 0.60, 0.20, 0, k_val),
        # 6. SPROUT non-dev seed=202
        ("sprout", "SPROUT-o3mini", "RAGBench", 202, 0.60, 0.20, 0, k_val),
        ("sprout", "SPROUT-o3mini", "MuSR", 202, 0.60, 0.20, 0, k_val),
    ]

    all_rows: List[Dict[str, object]] = []
    with ProcessPoolExecutor(max_workers=4) as ex:
        for res_rows in ex.map(_eval_spec_worker, specs):
            all_rows.extend(res_rows)

    df = pd.DataFrame(all_rows)
    df = _compact_eval_dataframe(df)
    out_path = RES_DIR / "probe_adaptation_eval.csv"
    df.to_csv(out_path, index=False)
    mb = out_path.stat().st_size / (1024 * 1024)
    print(f"[EVAL] Saved {len(df)} rows ({mb:.3f} MB) in {time.perf_counter() - t0:.1f}s", flush=True)
    if mb >= 2.5:
        raise RuntimeError(f"CSV size {mb:.3f} MB exceeds 2.5 MB limit!")


def _compact_eval_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Apply compact canonical labels and prune redundant columns to stay < 2.5 MB without losing precision."""
    ds_map = {
        "LLMRouterBench-Frontier": "Frontier",
        "R2-Bench-RouterArena": "R2Bench",
        "xRouteBench-MemoryTS": "xRoute",
        "FusionBench-PartialTest": "FB-PT",
        "FusionBench-LODO": "FB-LODO",
        "RouterBench-0shot": "RB-202",
        "SPROUT-o3mini": "SP-202",
    }
    m_map = {
        "Shrunk-Residual": "Shrunk",
        "Unshrunk-Residual": "Unshrunk",
        "Direct-Probe-Mean": "Direct",
        "No-Adaptation": "NoAdapt",
    }
    s_map = {
        "balanced_random": "bal",
        "uncertainty_margin": "u_margin",
        "uncertainty_entropy": "u_ent",
        "top_k_models": "topK",
        "top_k_matched": "topK_m",
        "selected_arm_only_n": "sel_n",
        "selected_arm_only_matched": "sel_m",
        "none": "none",
    }
    t_map = {"known_domain": "known", "z_ood_trigger": "z_ood", "none": "none"}

    out = df.copy()
    out["dataset"] = out["dataset"].map(ds_map).fillna(out["dataset"])
    out["method"] = out["method"].map(m_map).fillna(out["method"])
    out["sampling"] = out["sampling"].map(s_map).fillna(out["sampling"])
    out["trigger_mode"] = out["trigger_mode"].map(t_map).fillna(out["trigger_mode"])
    out["backbone"] = out["backbone"].replace({"ridge_dense": "ridge"})

    non_trig = out["row_type"].isin(["main", "samp"])
    for col in ("trigger_mode", "stream_domain", "triggered", "mean_z_window", "z_auroc"):
        if col in out.columns:
            out.loc[non_trig, col] = np.nan

    out.loc[out["row_type"] == "main", ["pct_saved_diag", "usd_saved_per_1k_diag", "mean_br"]] = np.nan
    drop_e = (out["row_type"] == "econ") & (out["method"] != "Shrunk") & (out["T"] != 1000)
    out = out[~drop_e].copy()
    drop_cols = [
        "shrinkage_k", "probe_ann_usd", "probe_amort_per_q",
        "net_usd_per_1k_amort", "q_overlap_span", "n_eval_avail", "dev_overlap",
    ]
    return out.drop(columns=[c for c in drop_cols if c in out.columns])


def main() -> None:
    _verify_fast_parity()
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("dev", "eval", "both"), default="both")
    parser.add_argument("--shrinkage-k", type=float, default=None)
    args = parser.parse_args()

    k_star = args.shrinkage_k
    if args.stage in ("dev", "both"):
        k_dev = run_dev_stage()
        if k_star is None:
            k_star = k_dev

    if args.stage in ("eval", "both"):
        if k_star is None:
            raise ValueError("--shrinkage-k is required when --stage=eval")
        run_eval_stage(float(k_star))


if __name__ == "__main__":
    main()
