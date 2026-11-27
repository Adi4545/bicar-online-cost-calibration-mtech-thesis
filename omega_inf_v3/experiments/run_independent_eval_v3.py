#!/usr/bin/env python3
"""One-Shot Independent & Sealed Evaluation (V3-EV1 .. V3-EV5) for omega_inf_v3.

Strictly enforces:
  - Pre-eval SHA-256 lock verification (`frozen_protocol_lock_v3.json`).
  - Strict separation from dev splits (`split_seed=101` / `Dev25`):
      * V3-EV1: Newly sealed R2-Bench-RouterArena (8,392x12) & xRouteBench (2,680x18), split_seed=202
      * V3-EV2: Held-out Frontier (disjoint 25% test + all 5 unpooled LODO domains) & WinoGrande, + A1 Historical Tariffs
      * V3-EV3: Non-dev {202, 303} SPROUT & RouterBench + A1 Historical Tariffs + A4 SignRun k=2..6
      * V3-EV4: Heavy-tail safety on AutoBench Sealed25 (seed=101 final 25%), Frontier Tight, & R2-Bench Tight
      * V3-EV5: Segregated C1 Silent Model Substitution (8 geometries) + Clean 2-pass single-thread latency/memory
  - Strictly train-only tariff inference, featurizers, TrainP99 guards, and hat_log_out predictors.
"""
from __future__ import annotations

import os
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import hashlib
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.loaders import (
    load_autobench_contextual,
    load_routerbench,
    load_sprout_with_tokens,
    make_lodo_splits,
)
from src.features.featurizer import PromptFeaturizer
from src.models.predictors import ExAnteRoutingPredictors
from src.routing.policies import StreamBatch, build_stream, calibrate_static_lambda

from omega_inf_v2.src.calibrators_alt import BiCaRSharedCalibrator, EwmaPmCalibrator, IdentityCalibrator, SignRunEwmaPmCalibrator
from omega_inf_v2.src.fresh_loaders_v2 import infer_tariffs_train_only, load_llmrouterbench_frontier, load_llmrouterbench_winogrande
from omega_inf_v2.src.risk_control import BaseRiskGuard, IdentityRiskGuard, StaticMultRiskGuard, compute_train_p99_guard
from omega_inf_v2.src.router_v2 import benchmark_step_latency_and_memory
from omega_inf_v2.src.stats_v2 import price_cut_discovery_delay, shock_recovery_steps

from omega_inf_v3.src.fresh_loaders_v3 import load_r2bench_routerarena, load_xroutebench_memory_ts
from omega_inf_v3.src.historical_tariffs_v3 import build_historical_tariff_stream
from omega_inf_v3.src.mechanisms_v3 import (
    AlertTriggeredSparseQCal,
    LengthResidMonitor,
    LengthResidQCal,
    SparseDelayedQCal,
)
from omega_inf_v3.src.router_v3 import run_v3_policy

OUT_DIR = ROOT / "omega_inf_v3" / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)
LOCK_PATH = ROOT / "omega_inf_v3" / "config" / "frozen_protocol_lock_v3.json"
PROTO_PATH = ROOT / "omega_inf_v3" / "config" / "frozen_protocol_v3.json"


def verify_lock() -> None:
    lock = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    for rel, expected_sha in lock["sha256"].items():
        actual = hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()
        if actual != expected_sha:
            raise RuntimeError(f"SHA-256 lock mismatch for {rel}: expected {expected_sha}, got {actual}")
    print(f"[LOCK VERIFIED] {len(lock['sha256'])}/{len(lock['sha256'])} locked files match pre-eval SHA-256 lock.", flush=True)


def _split_50_10_40(ds, seed: int) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    perm = rng.permutation(ds.n_samples)
    n1 = int(round(0.50 * ds.n_samples))
    n2 = int(round(0.10 * ds.n_samples))
    return {"id_train": perm[:n1], "id_val": perm[n1 : n1 + n2], "id_test": perm[n1 + n2 :]}


def _split_disjoint_heldout25(ds, dev_seed: int = 101) -> Dict[str, np.ndarray]:
    """Match Frontier/WinoGrande Dev25 hash permutation cleanly and return ONLY disjoint final 25% test."""
    id_hashes = pd.Series(ds.prompt_hashes).unique()
    rng = np.random.default_rng(dev_seed)
    rng.shuffle(id_hashes)
    n_u = len(id_hashes)
    n_tr_all = int(round(0.50 * n_u))
    n_dv = int(round(0.25 * n_u))
    n_tr = int(round(0.80 * n_tr_all))

    h_tr = set(id_hashes[:n_tr])
    h_va = set(id_hashes[n_tr:n_tr_all])
    h_dv = set(id_hashes[n_tr_all : n_tr_all + n_dv])  # dev quarantine
    h_te = set(id_hashes[n_tr_all + n_dv :])          # strictly untouched final 25%

    tr = np.array([i for i in range(ds.n_samples) if ds.prompt_hashes[i] in h_tr], dtype=np.int64)
    va = np.array([i for i in range(ds.n_samples) if ds.prompt_hashes[i] in h_va], dtype=np.int64)
    te = np.array([i for i in range(ds.n_samples) if ds.prompt_hashes[i] in h_te], dtype=np.int64)
    assert len(set(ds.prompt_hashes[te]) & h_dv) == 0, "Dev prompt contamination!"
    return {"id_train": tr, "id_val": va, "id_test": te}


def _fit_fold(
    ds,
    sp: Dict[str, np.ndarray],
    sp_seed: int,
    in_tok: Optional[np.ndarray] = None,
    out_tok: Optional[np.ndarray] = None,
    fit_out_hat: bool = False,
) -> Dict[str, object]:
    tr, va, te = sp["id_train"], sp["id_val"], sp["id_test"]
    oo = sp.get("ood_test", np.array([], dtype=np.int64))

    pf = PromptFeaturizer(max_features=8000, svd_dim=40, ctx_svd_dim=8, random_state=sp_seed)
    f_tr = pf.fit_transform_all(ds.prompts[tr])
    f_va = pf.transform_all(ds.prompts[va])
    f_te = pf.transform_all(ds.prompts[te])
    f_oo = pf.transform_all(ds.prompts[oo]) if len(oo) > 0 else f_te

    pc, pq = ds.C[tr].mean(axis=0), ds.Q[tr].mean(axis=0)
    c0, s0 = int(np.argmin(pc)), int(np.argmax(pq))

    preds: Dict[str, Dict[str, object]] = {}
    for bb in ("ridge_dense", "hgb"):
        alpha = 10.0 if len(tr) < 1000 else 3.0
        pr = ExAnteRoutingPredictors(backbone=bb, alpha_q=alpha, alpha_c=alpha, n_ensemble=1, random_state=sp_seed).fit(f_tr, ds.Q[tr], ds.C[tr])
        Ch_tr = pr.predict_cost(f_tr)
        p99_g = compute_train_p99_guard(ds.C[tr], Ch_tr, per_model=False)
        preds[bb] = {
            "Qh_va": pr.predict_quality(f_va), "Ch_va": pr.predict_cost(f_va),
            "Qh_id": pr.predict_quality(f_te), "Ch_id": pr.predict_cost(f_te),
            "Qh_oo": pr.predict_quality(f_oo), "Ch_oo": pr.predict_cost(f_oo),
            "p99": float(p99_g),
        }

    out_hat_id = out_hat_oo = None
    if fit_out_hat and out_tok is not None:
        r_len = Ridge(alpha=10.0, random_state=sp_seed).fit(f_tr["dense"], np.log1p(np.maximum(out_tok[tr], 0.0)))
        out_hat_id = np.expm1(np.clip(r_len.predict(f_te["dense"]), 0.0, 12.0))
        out_hat_oo = np.expm1(np.clip(r_len.predict(f_oo["dense"]), 0.0, 12.0))

    r2_tr = r2_te = float("nan")
    if in_tok is not None and out_tok is not None:
        p_in, p_out = infer_tariffs_train_only(in_tok[tr], out_tok[tr], ds.C[tr])
        pred_tr = (in_tok[tr] * p_in[None, :] + out_tok[tr] * p_out[None, :]) / 1e6
        pred_te = (in_tok[te] * p_in[None, :] + out_tok[te] * p_out[None, :]) / 1e6
        r2_tr = 1.0 - float(np.sum((ds.C[tr] - pred_tr) ** 2) / max(np.sum((ds.C[tr] - ds.C[tr].mean(0)) ** 2), 1e-18))
        r2_te = 1.0 - float(np.sum((ds.C[te] - pred_te) ** 2) / max(np.sum((ds.C[te] - ds.C[te].mean(0)) ** 2), 1e-18))

    return {
        "models": list(ds.model_names), "n_models": ds.n_models, "c0": c0, "s0": s0,
        "prior_c": pc, "prior_q": pq, "C_va": ds.C[va],
        "Q_id": ds.Q[te], "C_id": ds.C[te], "Q_oo": ds.Q[oo] if len(oo) > 0 else ds.Q[te], "C_oo": ds.C[oo] if len(oo) > 0 else ds.C[te],
        "X_id": f_te["bicar_ctx"], "X_oo": f_oo["bicar_ctx"],
        "in_id": in_tok[te] if in_tok is not None else None,
        "out_id": out_tok[te] if out_tok is not None else None,
        "in_oo": (in_tok[oo] if len(oo) > 0 else in_tok[te]) if in_tok is not None else None,
        "out_oo": (out_tok[oo] if len(oo) > 0 else out_tok[te]) if out_tok is not None else None,
        "out_hat_id": out_hat_id, "out_hat_oo": out_hat_oo,
        "preds": preds, "r2_tr": r2_tr, "r2_te": r2_te,
    }


def _pick_arms(Q_tr: np.ndarray, C_tr: np.ndarray) -> Tuple[int, int, int]:
    pc = C_tr.mean(axis=0)
    pq = Q_tr.mean(axis=0)
    top_q = int(np.argmax(pq))
    top_c = int(np.argmax(pc))
    a1 = top_q if pc[top_q] >= np.median(pc) else top_c
    order_c = np.argsort(pc)
    mid_q = int(order_c[len(order_c) // 2])
    cheapest_ok = [int(i) for i in order_c if i != a1 and pq[i] >= pq[a1] * 0.70]
    a_cut = cheapest_ok[0] if cheapest_ok else int(order_c[0])
    return a1, mid_q, a_cut


def _run_method(
    method_label: str,
    st: StreamBatch,
    X_ctx: np.ndarray,
    b: float,
    c0: int,
    pc: np.ndarray,
    lam0: float,
    p99_val: float = 1.0,
    seed: int = 0,
    out_true: Optional[np.ndarray] = None,
    out_hat: Optional[np.ndarray] = None,
    pre_post_t: Optional[int] = None,
    cut_arm: Optional[int] = None,
    hike_arm: Optional[int] = None,
    shock_t: Optional[int] = None,
) -> Dict[str, object]:
    T, M = st.Q_true.shape
    p_dim = X_ctx.shape[1] + 1

    # Handle Oracle control cleanly
    if method_label == "[ORACLE: TrueC-PD]":
        st_o = StreamBatch(st.indices, st.is_ood, st.Q_true, st.C_true, st.Q_hat, st.C_true, st.z_ood, st.ens_std, st.schedule, st.pi_ood, st.seed)
        res = run_v3_policy(st_o, X_ctx, b, c0, pc, lam0, cost_calibrator=IdentityCalibrator(M), controller="pd_base", eta=0.02)
        q_arr = np.asarray(res["q_real"])
        post_q = float(q_arr[pre_post_t:].mean()) if pre_post_t is not None else float(res["mean_quality"])
        return {
            "mean_quality": float(res["mean_quality"]), "post_quality": post_q,
            "mean_cost": float(res["mean_cost"]), "budget_ratio": float(res["budget_ratio"]),
            "std_lambda": float(res["std_lambda"]), "log_cost_mae_cal": 0.0,
            "recovery_steps": np.nan, "hard_cap_fallback_rate": float(res["hard_cap_fallback_rate"]),
            "labels_used": 0, "label_rate": 0.0,
        }

    # Parse controller + risk guard + k_run
    base_part = method_label
    guard: BaseRiskGuard = IdentityRiskGuard(M)
    if base_part.endswith("+TrainP99"):
        base_part = base_part[:-len("+TrainP99")]
        guard = StaticMultRiskGuard(M, float(p99_val))
    elif base_part.endswith("+NoGuard"):
        base_part = base_part[:-len("+NoGuard")]

    ctrl = "pd_base"
    eta = 0.02
    cal_name = base_part
    if "|pd_damped" in base_part:
        cal_name, _ = base_part.split("|", 1)
        ctrl, eta = "pd_damped", 0.005
    elif "|pd_base" in base_part:
        cal_name, _ = base_part.split("|", 1)
        ctrl, eta = "pd_base", 0.02

    # Segregated B1 / B3 quality adaptation track
    lf_q = None
    sp_q = None
    allow_sp = False
    if cal_name == "B1-LengthResid-TwoSided":
        cal = EwmaPmCalibrator(M)
        ctrl, eta = "pd_damped", 0.005
        lf_q = LengthResidQCal(M, mode="two_sided_cautious")
    elif cal_name == "B3-SparseQ-1%-d0":
        cal = EwmaPmCalibrator(M)
        ctrl, eta = "pd_damped", 0.005
        sp_q = SparseDelayedQCal(M, sample_rate=0.01, delay=0, seed=1000 + seed)
        allow_sp = True
    elif cal_name == "B3-AlertTriggered-SparseQ(<=1%,d=0)":
        cal = EwmaPmCalibrator(M)
        ctrl, eta = "pd_damped", 0.005
        sp_q = AlertTriggeredSparseQCal(M, stream_T=T, max_label_frac=0.01, burst_k=8, delay=0, seed=1000 + seed)
        allow_sp = True
    elif cal_name == "B3-AlertTriggered-SparseQ(<=1%,d=25)":
        cal = EwmaPmCalibrator(M)
        ctrl, eta = "pd_damped", 0.005
        sp_q = AlertTriggeredSparseQCal(M, stream_T=T, max_label_frac=0.01, burst_k=8, delay=25, seed=1000 + seed)
        allow_sp = True
    elif cal_name == "PD-Base":
        cal = IdentityCalibrator(M)
    elif cal_name == "EWMA-PM":
        cal = EwmaPmCalibrator(M)
    elif cal_name == "BiCaR-Shared":
        cal = BiCaRSharedCalibrator(M, p_dim=p_dim)
    elif cal_name == "SignRun-EWMA":
        cal = SignRunEwmaPmCalibrator(M, k_run=4)
    elif cal_name.startswith("SignRun-EWMA-k"):
        k_val = int(cal_name.split("-k")[-1])
        cal = SignRunEwmaPmCalibrator(M, k_run=k_val)
    else:
        raise ValueError(f"Unknown method label: {method_label!r}")

    res = run_v3_policy(
        st, X_ctx, b, c0, pc, lam0,
        cost_calibrator=cal, controller=ctrl, eta=eta,
        risk_guard=guard, label_free_q_cal=lf_q, sparse_q_cal=sp_q,
        allow_sparse_labels=allow_sp, out_tok_true=out_true, out_tok_hat=out_hat,
    )
    q_arr = np.asarray(res["q_real"])
    c_arr = np.asarray(res["c_real"])
    ch_arr = np.asarray(res["chosen"])
    post_q = float(q_arr[pre_post_t:].mean()) if pre_post_t is not None else float(res["mean_quality"])

    rec = np.nan
    if shock_t is not None:
        if hike_arm is not None:
            rec = float(shock_recovery_steps(ch_arr, target_arm=hike_arm, t_shock=shock_t))
        elif cut_arm is not None:
            rec = float(price_cut_discovery_delay(ch_arr, target_arm=cut_arm, t_cut=shock_t))

    return {
        "mean_quality": float(res["mean_quality"]),
        "post_quality": post_q,
        "mean_cost": float(res["mean_cost"]),
        "budget_ratio": float(res["budget_ratio"]),
        "std_lambda": float(res["std_lambda"]),
        "log_cost_mae_cal": float(res["log_cost_mae_cal"]),
        "recovery_steps": rec,
        "hard_cap_fallback_rate": float(res["hard_cap_fallback_rate"]),
        "labels_used": int(res["labels_used"]),
        "label_rate": float(res["label_rate_realized"]),
    }


ZERO_LABEL_METHODS = (
    "PD-Base|pd_base",
    "EWMA-PM|pd_base",
    "BiCaR-Shared|pd_base",
    "PD-Base|pd_damped",
    "EWMA-PM|pd_damped",
    "SignRun-EWMA|pd_damped",
    "BiCaR-Shared|pd_damped",
    "[ORACLE: TrueC-PD]",
)


def _eval_fold_suite(
    sub_suite: str,
    dataset: str,
    fold: Dict[str, object],
    scenarios: Sequence[Tuple[str, Optional[str], float, str, Optional[str]]],
    methods: Sequence[str],
    T: int,
    bfs: Sequence[float],
    n_seeds: int,
    seed_offset: int,
    sp_seed: int,
    has_lodo_pool: bool = True,
) -> List[Dict[str, object]]:
    """Run all scenarios/backbones/budgets/seeds/methods for one pre-fitted fold."""
    rows: List[Dict[str, object]] = []
    pc, c0, s0 = fold["prior_c"], fold["c0"], fold["s0"]
    models = fold["models"]
    a1_top, _, a_cut = _pick_arms(fold["Q_id"], fold["C_id"])
    z_id = np.zeros(len(fold["Q_id"]))
    z_oo = np.zeros(len(fold["Q_oo"]))
    e_id = np.zeros_like(fold["Q_id"])
    e_oo = np.zeros_like(fold["Q_oo"])

    for bb in ("ridge_dense", "hgb"):
        pr = fold["preds"][bb]
        for bf in bfs:
            b = float(pc[c0] + bf * (pc[s0] - pc[c0]))
            lam0 = calibrate_static_lambda(pr["Qh_va"], pr["Ch_va"], fold["C_va"], b, c0)
            p99_g = float(pr["p99"])
            for seed in range(n_seeds):
                for reg_name, ood_dom, pi_ood, shock_kind, hist_scen in scenarios:
                    sched = "mixed_uniform" if (pi_ood > 0 and has_lodo_pool) else "id_only"
                    st0 = build_stream(
                        fold["Q_id"], fold["C_id"], pr["Qh_id"], pr["Ch_id"], z_id, e_id,
                        fold["Q_oo"], fold["C_oo"], pr["Qh_oo"], pr["Ch_oo"], z_oo, e_oo,
                        T=T, pi_ood=pi_ood if sched != "id_only" else 0.0, schedule=sched,
                        seed=seed + seed_offset + 100 * sp_seed,
                    )
                    idx = st0.indices
                    is_ood = st0.is_ood
                    X_ctx = np.empty((T, fold["X_id"].shape[1]), dtype=np.float64)
                    id_m = ~is_ood
                    oo_m = is_ood
                    X_ctx[id_m] = fold["X_id"][idx[id_m]]
                    if oo_m.any():
                        X_ctx[oo_m] = fold["X_oo"][idx[oo_m]]

                    in_t = out_t = out_h = None
                    if fold["in_id"] is not None:
                        in_t = np.empty((T, fold["n_models"]), dtype=np.float64)
                        out_t = np.empty((T, fold["n_models"]), dtype=np.float64)
                        in_t[id_m] = fold["in_id"][idx[id_m]]
                        out_t[id_m] = fold["out_id"][idx[id_m]]
                        if oo_m.any():
                            in_t[oo_m] = fold["in_oo"][idx[oo_m]]
                            out_t[oo_m] = fold["out_oo"][idx[oo_m]]
                    if fold["out_hat_id"] is not None:
                        out_h = np.empty((T, fold["n_models"]), dtype=np.float64)
                        out_h[id_m] = fold["out_hat_id"][idx[id_m]]
                        if oo_m.any():
                            out_h[oo_m] = fold["out_hat_oo"][idx[oo_m]]

                    C_use = st0.C_true.copy()
                    t_shock = T // 3
                    pre_post_t = None
                    hike_arm = cut_arm = shock_t = None
                    if shock_kind == "hist":
                        assert hist_scen is not None and in_t is not None and out_t is not None
                        C_use, _ = build_historical_tariff_stream(hist_scen, models, C_use, in_t, out_t)
                        pre_post_t = 0 if "Diurnal" in hist_scen else (T // 5 if "Combined" in hist_scen else t_shock)
                        shock_t = t_shock if "Diurnal" not in hist_scen else None
                    elif shock_kind == "sym5":
                        C_use[t_shock:, a1_top] *= 5.0
                        pre_post_t, hike_arm, shock_t = t_shock, a1_top, t_shock
                    elif shock_kind == "cut025":
                        C_use[t_shock:, a_cut] *= 0.25
                        pre_post_t, cut_arm, shock_t = t_shock, a_cut, t_shock

                    st_use = StreamBatch(idx, is_ood, st0.Q_true, C_use, st0.Q_hat, st0.C_hat, st0.z_ood, st0.ens_std, reg_name, pi_ood, seed)
                    scen_id = f"{sub_suite}:{dataset}:{reg_name}|ood={ood_dom or 'none'}|bf={bf:.2f}"
                    for mn in methods:
                        out = _run_method(
                            mn, st_use, X_ctx, b, c0, pc, lam0, p99_val=p99_g, seed=seed,
                            out_true=out_t, out_hat=out_h,
                            pre_post_t=pre_post_t, cut_arm=cut_arm, hike_arm=hike_arm, shock_t=shock_t,
                        )
                        rows.append({
                            "sub_suite": sub_suite, "dataset": dataset, "regime": reg_name,
                            "ood_domain": ood_dom or "none", "is_a1_hist": int(shock_kind == "hist"),
                            "scenario": scen_id, "split_seed": sp_seed, "backbone": bb,
                            "budget_frac": bf, "seed": seed, "method": mn,
                            **out,
                        })
    return rows


# ---------------------------------------------------------------------------
# Suite V3-EV1: Newly Sealed Fresh Benchmarks (R2-Bench & xRouteBench)
# ---------------------------------------------------------------------------

def run_v3_ev1() -> pd.DataFrame:
    print("\n=== SUITE V3-EV1: Newly Sealed Benchmarks (R2-Bench & xRouteBench) ===", flush=True)
    t0 = time.perf_counter()
    rows: List[Dict[str, object]] = []
    bfs = (0.05, 0.10, 0.20, 0.35, 0.50)

    # 1. R2-Bench-RouterArena (8,392 x 12)
    ds_r2, r2_in, r2_out, _, _ = load_r2bench_routerarena(return_tokens=True)
    sp_id = _split_50_10_40(ds_r2, seed=202)
    f_r2_id = _fit_fold(ds_r2, sp_id, 202, r2_in, r2_out)
    r2_id_scens = [
        ("R2_ID", None, 0.0, "none", None),
        ("A1_R2_Hist_GPT4o_Cut", None, 0.0, "hist", "SPROUT_Hist_Aug2024_GPT4o_Cut"),
        ("A1_R2_Hist_MultiProvider", None, 0.0, "hist", "MultiProvider_Hist_Combined"),
        ("R2_Price_5x_top", None, 0.0, "sym5", None),
        ("R2_Price_Cut025", None, 0.0, "cut025", None),
    ]
    rows.extend(_eval_fold_suite("V3_EV1A_R2Bench_ID_A1", "R2-Bench-RouterArena", f_r2_id, r2_id_scens, ZERO_LABEL_METHODS, T=1000, bfs=bfs, n_seeds=5, seed_offset=100, sp_seed=202, has_lodo_pool=False))

    for dom in ("MMLUPro", "OpenTDB", "MedicalQA", "QANTA"):
        sp_d = make_lodo_splits(ds_r2, dom, seed=202, train_frac=0.60, val_frac=0.15)
        f_d = _fit_fold(ds_r2, sp_d, 202, r2_in, r2_out)
        rows.extend(_eval_fold_suite("V3_EV1A_R2Bench_LODO", "R2-Bench-RouterArena", f_d, [(f"R2_LODO_{dom}", dom, 0.40, "none", None)], ZERO_LABEL_METHODS, T=1000, bfs=bfs, n_seeds=5, seed_offset=200, sp_seed=202))

    # 2. xRouteBench-MemoryTS (2,680 x 18)
    ds_xr, xr_in, xr_out, _, _ = load_xroutebench_memory_ts(return_tokens=True)
    sp_xid = _split_50_10_40(ds_xr, seed=202)
    f_xr_id = _fit_fold(ds_xr, sp_xid, 202, xr_in, xr_out)
    xr_id_scens = [
        ("XR_ID", None, 0.0, "none", None),
        ("A1_XR_Hist_DeepSeek_Sep25", None, 0.0, "hist", "Frontier_Hist_DeepSeek_Sep2025_UnifiedCut"),
        ("XR_Price_5x_top", None, 0.0, "sym5", None),
    ]
    rows.extend(_eval_fold_suite("V3_EV1B_xRouteBench_ID_A1", "xRouteBench-MemoryTS", f_xr_id, xr_id_scens, ZERO_LABEL_METHODS, T=800, bfs=bfs, n_seeds=5, seed_offset=300, sp_seed=202, has_lodo_pool=False))

    for dom in ("locomo", "longmemeval", "timeseries"):
        sp_d = make_lodo_splits(ds_xr, dom, seed=202, train_frac=0.60, val_frac=0.15)
        f_d = _fit_fold(ds_xr, sp_d, 202, xr_in, xr_out)
        rows.extend(_eval_fold_suite("V3_EV1B_xRouteBench_LODO", "xRouteBench-MemoryTS", f_d, [(f"XR_LODO_{dom}", dom, 0.40, "none", None)], ZERO_LABEL_METHODS, T=800, bfs=bfs, n_seeds=5, seed_offset=400, sp_seed=202))

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "v3_ev1_sealed_fresh.csv", index=False)
    print(f"[V3-EV1] Saved {len(df)} rows (R2_tr={f_r2_id['r2_tr']:.5f}, XR_tr={f_xr_id['r2_tr']:.5f}) in {time.perf_counter() - t0:.1f}s", flush=True)
    return df


# ---------------------------------------------------------------------------
# Suite V3-EV2: Unpooled 5-Domain Frontier LODO (A2) + Held-Out A1 + WinoGrande
# ---------------------------------------------------------------------------

def run_v3_ev2() -> pd.DataFrame:
    print("\n=== SUITE V3-EV2: Unpooled 5-Domain Frontier LODO (A2) + A1 Tariffs + WinoGrande ===", flush=True)
    t0 = time.perf_counter()
    rows: List[Dict[str, object]] = []
    bfs = (0.05, 0.10, 0.20, 0.35, 0.50)

    ds_fr, fr_in, fr_out, _, _ = load_llmrouterbench_frontier(return_tokens=True)
    # Disjoint final 25% held-out ID split for A1 Historical Tariffs (zero Dev25 overlap!)
    sp_fr_held = _split_disjoint_heldout25(ds_fr, dev_seed=101)
    f_fr_held = _fit_fold(ds_fr, sp_fr_held, 202, fr_in, fr_out)
    fr_a1_scens = [
        ("A1_Fr_DeepSeek_Feb25_Hike", None, 0.0, "hist", "Frontier_Hist_DeepSeek_Feb2025_Hike"),
        ("A1_Fr_DeepSeek_Diurnal", None, 0.0, "hist", "Frontier_Hist_DeepSeek_Diurnal_OffPeak"),
        ("A1_Fr_Gemini25Flash_Jun25_GA", None, 0.0, "hist", "Frontier_Hist_Gemini25Flash_Jun2025_GA"),
        ("A1_Fr_DeepSeek_Sep25_Cut", None, 0.0, "hist", "Frontier_Hist_DeepSeek_Sep2025_UnifiedCut"),
        ("A1_Fr_MultiProvider_Comb", None, 0.0, "hist", "MultiProvider_Hist_Combined"),
    ]
    rows.extend(_eval_fold_suite("V3_EV2A_Frontier_A1_Hist", "LLMRouterBench-Frontier", f_fr_held, fr_a1_scens, ZERO_LABEL_METHODS, T=800, bfs=bfs, n_seeds=5, seed_offset=500, sp_seed=202, has_lodo_pool=False))

    # A2 repair: ALL 5 domains unpooled explicitly recorded with ood_domain!
    for dom in ("mmlupro", "simpleqa", "hle", "arc-agi", "aime"):
        sp_d = make_lodo_splits(ds_fr, dom, seed=202, train_frac=0.60, val_frac=0.15)
        f_d = _fit_fold(ds_fr, sp_d, 202, fr_in, fr_out)
        rows.extend(_eval_fold_suite("V3_EV2B_Frontier_LODO_A2", "LLMRouterBench-Frontier", f_d, [(f"Fr_LODO_{dom}", dom, 0.40, "none", None)], ZERO_LABEL_METHODS, T=800, bfs=bfs, n_seeds=5, seed_offset=600, sp_seed=202))

    # Held-out WinoGrande
    ds_wg, wg_in, wg_out, _, _ = load_llmrouterbench_winogrande(return_tokens=True)
    sp_wg = _split_disjoint_heldout25(ds_wg, dev_seed=101)
    f_wg = _fit_fold(ds_wg, sp_wg, 202, wg_in, wg_out)
    wg_scens = [("WG_ID", None, 0.0, "none", None), ("WG_Price_5x_top", None, 0.0, "sym5", None), ("WG_Price_Cut025", None, 0.0, "cut025", None)]
    rows.extend(_eval_fold_suite("V3_EV2C_WinoGrande_HeldOut", "LLMRouterBench-WinoGrande", f_wg, wg_scens, ZERO_LABEL_METHODS, T=600, bfs=bfs, n_seeds=5, seed_offset=700, sp_seed=202, has_lodo_pool=False))

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "v3_ev2_frontier_a1_a2.csv", index=False)
    print(f"[V3-EV2] Saved {len(df)} rows in {time.perf_counter() - t0:.1f}s", flush=True)
    return df


# ---------------------------------------------------------------------------
# Suite V3-EV3: Non-Dev {202, 303} SPROUT/RouterBench + A1 + A4 (k=2..6)
# ---------------------------------------------------------------------------

def run_v3_ev3() -> pd.DataFrame:
    print("\n=== SUITE V3-EV3: Non-Dev {202, 303} SPROUT/RouterBench + A1 + A4 (k=2..6) ===", flush=True)
    t0 = time.perf_counter()
    rows: List[Dict[str, object]] = []
    bfs = (0.05, 0.10, 0.20, 0.35, 0.50)

    ds_sp, sp_in, sp_out, _, _ = load_sprout_with_tokens()
    ds_rb = load_routerbench(variant="0shot")

    for sp_seed in (202, 303):
        sp_s = make_lodo_splits(ds_sp, "RAGBench", seed=sp_seed, train_frac=0.60, val_frac=0.20)
        f_sp = _fit_fold(ds_sp, sp_s, sp_seed, sp_in, sp_out)
        meth_sp = ZERO_LABEL_METHODS + (("SignRun-EWMA-k2|pd_damped", "SignRun-EWMA-k3|pd_damped", "SignRun-EWMA-k5|pd_damped", "SignRun-EWMA-k6|pd_damped") if sp_seed == 202 else ())
        sp_scens = [
            ("SPROUT_ID", None, 0.0, "none", None),
            ("SPROUT_LODO_RAGBench", "RAGBench", 0.40, "none", None),
            ("A1_SP_GPT4o_Cut", None, 0.0, "hist", "SPROUT_Hist_Aug2024_GPT4o_Cut"),
            ("A1_SP_o3_Cut80", None, 0.0, "hist", "SPROUT_Hist_Jun2025_o3_Cut80"),
            ("SPROUT_Comb_LODO+5x", "RAGBench", 0.40, "sym5", None),
        ]
        rows.extend(_eval_fold_suite("V3_EV3A_SPROUT_NonDev", "SPROUT-o3mini", f_sp, sp_scens, meth_sp, T=1000, bfs=bfs, n_seeds=5, seed_offset=800, sp_seed=sp_seed))

        sp_r = make_lodo_splits(ds_rb, "MBPP", seed=sp_seed, train_frac=0.60, val_frac=0.20)
        f_rb = _fit_fold(ds_rb, sp_r, sp_seed)
        rb_scens = [("RB_ID", None, 0.0, "none", None), ("RB_LODO_MBPP", "MBPP", 0.40, "none", None), ("RB_Comb_LODO+5x", "MBPP", 0.40, "sym5", None)]
        rows.extend(_eval_fold_suite("V3_EV3B_RouterBench_NonDev", "RouterBench-0shot", f_rb, rb_scens, ZERO_LABEL_METHODS, T=1000, bfs=bfs, n_seeds=5, seed_offset=900, sp_seed=sp_seed))

    # A4 also tested on Frontier A1 (disjoint heldout 25%) for diurnal & hike regimes
    ds_fr, fr_in, fr_out, _, _ = load_llmrouterbench_frontier(return_tokens=True)
    f_fr_a4 = _fit_fold(ds_fr, _split_disjoint_heldout25(ds_fr, dev_seed=101), 202, fr_in, fr_out)
    rows.extend(_eval_fold_suite(
        "V3_EV3C_A4_Frontier_Sensitivity", "LLMRouterBench-Frontier", f_fr_a4,
        [("A1_Fr_DeepSeek_Diurnal", None, 0.0, "hist", "Frontier_Hist_DeepSeek_Diurnal_OffPeak"), ("A1_Fr_MultiProvider", None, 0.0, "hist", "MultiProvider_Hist_Combined")],
        ("EWMA-PM|pd_damped", "SignRun-EWMA-k2|pd_damped", "SignRun-EWMA-k3|pd_damped", "SignRun-EWMA|pd_damped", "SignRun-EWMA-k5|pd_damped", "SignRun-EWMA-k6|pd_damped"),
        T=800, bfs=bfs, n_seeds=5, seed_offset=950, sp_seed=202, has_lodo_pool=False,
    ))

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "v3_ev3_nondev_and_a4.csv", index=False)
    print(f"[V3-EV3] Saved {len(df)} rows in {time.perf_counter() - t0:.1f}s", flush=True)
    return df


# ---------------------------------------------------------------------------
# Suite V3-EV4: Heavy-Tail Budget Safety (AutoBench Sealed25, Frontier, R2-Bench Tight)
# ---------------------------------------------------------------------------

def run_v3_ev4() -> pd.DataFrame:
    print("\n=== SUITE V3-EV4: Heavy-Tail Budget Safety (B5 + B4) ===", flush=True)
    t0 = time.perf_counter()
    rows: List[Dict[str, object]] = []
    ev4_methods = (
        "EWMA-PM|pd_base+NoGuard", "EWMA-PM|pd_base+TrainP99",
        "EWMA-PM|pd_damped+NoGuard", "EWMA-PM|pd_damped+TrainP99",
        "SignRun-EWMA|pd_damped+NoGuard", "SignRun-EWMA|pd_damped+TrainP99",
    )

    # AutoBench Sealed25 (seed=101 final 25% fold) + NonDev35 {202, 303}
    ds_ab = load_autobench_contextual()
    for sp_seed, label in ((101, "Sealed25"), (202, "NonDev35"), (303, "NonDev35")):
        rng = np.random.default_rng(sp_seed)
        perm = rng.permutation(ds_ab.n_samples)
        n_tr = int(round(0.50 * ds_ab.n_samples))
        if sp_seed == 101:
            n_dv = int(round(0.25 * ds_ab.n_samples))
            tr, va, te = perm[: int(round(0.8 * n_tr))], perm[int(round(0.8 * n_tr)) : n_tr], perm[n_tr + n_dv :]
        else:
            n_va = int(round(0.15 * ds_ab.n_samples))
            tr, va, te = perm[:n_tr], perm[n_tr : n_tr + n_va], perm[n_tr + n_va :]
        f_ab = _fit_fold(ds_ab, {"id_train": tr, "id_val": va, "id_test": te}, sp_seed)
        for target_m in ("Deepseek-v4-flash-0731", "Gpt-5.6-luna"):
            m_idx = ds_ab.model_names.index(target_m)
            for bb in ("ridge_dense", "hgb"):
                pr = f_ab["preds"][bb]
                for bf in (0.06, 0.15, 0.30):
                    b = float(f_ab["prior_c"][f_ab["c0"]] + bf * (f_ab["prior_c"][f_ab["s0"]] - f_ab["prior_c"][f_ab["c0"]]))
                    lam0 = calibrate_static_lambda(pr["Qh_va"], pr["Ch_va"], f_ab["C_va"], b, f_ab["c0"])
                    for seed in range(5):
                        z = np.zeros(len(te))
                        st0 = build_stream(f_ab["Q_id"], f_ab["C_id"], pr["Qh_id"], pr["Ch_id"], z, np.zeros_like(pr["Qh_id"]), f_ab["Q_id"], f_ab["C_id"], pr["Qh_id"], pr["Ch_id"], z, np.zeros_like(pr["Qh_id"]), T=400, pi_ood=0.0, schedule="id_only", seed=seed + 10 * sp_seed)
                        C_cf = st0.C_true.copy(); C_cf[133:, m_idx] *= 5.0
                        st_cf = StreamBatch(st0.indices, np.arange(400) >= 133, st0.Q_true, C_cf, st0.Q_hat, st0.C_hat, np.zeros(400), np.zeros((400, ds_ab.n_models)), f"AB_{label}", 0.67, seed)
                        X_a = f_ab["X_id"][st0.indices]
                        for mn in ev4_methods:
                            out = _run_method(mn, st_cf, X_a, b, f_ab["c0"], f_ab["prior_c"], lam0, p99_val=float(pr["p99"]), pre_post_t=133, hike_arm=m_idx, shock_t=133)
                            rows.append({
                                "sub_suite": f"V3_EV4A_AutoBench_{label}", "dataset": "AutoBench-2026-10", "regime": f"5x_{target_m}",
                                "ood_domain": "none", "scenario": f"EV4A_{label}_{target_m}|bf={bf:.2f}", "split_seed": sp_seed,
                                "backbone": bb, "budget_frac": bf, "seed": seed, "method": mn, **out,
                            })

    # Tight Frontier & Tight R2-Bench
    ds_fr, fr_in, fr_out, _, _ = load_llmrouterbench_frontier(return_tokens=True)
    f_fr = _fit_fold(ds_fr, make_lodo_splits(ds_fr, "hle", seed=202, train_frac=0.60, val_frac=0.15), 202, fr_in, fr_out)
    rows.extend(_eval_fold_suite("V3_EV4B_Frontier_Tight", "LLMRouterBench-Frontier", f_fr, [("Frontier_Natural_Tight", "hle", 0.40, "none", None), ("Frontier_5x_Tight", "hle", 0.40, "sym5", None)], ev4_methods, T=800, bfs=(0.05, 0.10, 0.15), n_seeds=5, seed_offset=1100, sp_seed=202))

    ds_r2, r2_in, r2_out, _, _ = load_r2bench_routerarena(return_tokens=True)
    f_r2 = _fit_fold(ds_r2, _split_50_10_40(ds_r2, seed=202), 202, r2_in, r2_out)
    rows.extend(_eval_fold_suite("V3_EV4C_R2Bench_Tight", "R2-Bench-RouterArena", f_r2, [("R2_Natural_Tight", None, 0.0, "none", None), ("R2_5x_Tight", None, 0.0, "sym5", None)], ev4_methods, T=800, bfs=(0.05, 0.10, 0.15), n_seeds=5, seed_offset=1200, sp_seed=202, has_lodo_pool=False))

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "v3_ev4_heavy_tails.csv", index=False)
    print(f"[V3-EV4] Saved {len(df)} rows in {time.perf_counter() - t0:.1f}s", flush=True)
    return df


# ---------------------------------------------------------------------------
# Suite V3-EV5: Segregated C1 Silent Substitutions + Clean 2-Pass Latency
# ---------------------------------------------------------------------------

def _pick_c1_pairs(ds_key: str, models: List[str], Q: np.ndarray, out_tok: np.ndarray) -> List[Tuple[str, int, Optional[int], bool, Optional[Tuple[int, int]]]]:
    """Construct verified controlled real-model substitution geometries (permanent, temporary, negative controls)."""
    def _find(sub: str) -> Optional[int]:
        hits = [i for i, m in enumerate(models) if sub.lower() in m.lower()]
        return hits[0] if hits else None

    if ds_key == "Frontier":
        src_qdn, dst_qdn = _find("gpt-5"), _find("intern-s1")
        src_qup, dst_qup = _find("deepseek-v3"), _find("deepseek-r1")
        src_qfl, dst_qfl = _find("kimi-k2"), _find("glm-4.6")
        src_dn, dst_dn = _find("gemini-2.5-pro"), _find("gemini-2.5-flash")
        return [
            ("1_Qual_Down_Len_Up", src_qdn, dst_qdn, False, None),
            ("2_Qual_Up_Len_Up_FPTrap", src_qup, dst_qup, False, None),
            ("4_Qual_Flat_Len_Up_FPTrap", src_qfl, dst_qfl, False, None),
            ("5_No_Change_Control", src_qdn, None, False, None),
            ("6_Combined_Cost_And_Qual", src_qdn, dst_qdn, True, None),
            ("7_Temporary_Swap_267_533", src_qdn, dst_qdn, False, (267, 533)),
            ("8_Qual_Down_Len_Down", src_dn, dst_dn, False, None),
        ]
    # R2-Bench
    src_qfl, dst_qfl = _find("gpt-4o"), _find("ministral-3-3b")
    src_qdn, dst_qdn = _find("gpt-5.2"), _find("qwen3-30b")
    src_up, dst_up = _find("ministral-3-8b"), _find("qwen3-235b")
    # Also find smallest |Delta_log_out| with large |Delta_q| for geometry 3 Qual_Down_Len_Flat!
    qm = Q.mean(0)
    lm = np.log1p(out_tok).mean(0)
    best_pair = (src_qfl, dst_qfl)
    best_score = -1.0
    for i in range(len(models)):
        for j in range(len(models)):
            if qm[i] - qm[j] > 0.12 and abs(lm[i] - lm[j]) < 0.35:
                sc = (qm[i] - qm[j]) / (abs(lm[i] - lm[j]) + 0.05)
                if sc > best_score:
                    best_score = sc
                    best_pair = (i, j)
    return [
        ("1_Qual_Down_Len_Up", src_qdn, dst_qdn, False, None),
        ("2_Qual_Up_Len_Up_FPTrap", src_up, dst_up, False, None),
        ("3_Qual_Down_Len_Flat_FNTrap", best_pair[0], best_pair[1], False, None),
        ("5_No_Change_Control", src_qdn, None, False, None),
        ("6_Combined_Cost_And_Qual", best_pair[0], best_pair[1], True, None),
        ("7_Temporary_Swap_267_533", best_pair[0], best_pair[1], False, (267, 533)),
    ]


def run_v3_ev5() -> Tuple[pd.DataFrame, Dict[str, object]]:
    print("\n=== SUITE V3-EV5: Segregated C1 Silent Model Substitutions + Clean Single-Thread Latency ===", flush=True)
    t0 = time.perf_counter()
    rows: List[Dict[str, object]] = []
    c1_methods = (
        "EWMA-PM|pd_damped",
        "SignRun-EWMA|pd_damped",
        "B1-LengthResid-TwoSided",
        "B3-SparseQ-1%-d0",
        "B3-AlertTriggered-SparseQ(<=1%,d=0)",
        "B3-AlertTriggered-SparseQ(<=1%,d=25)",
    )

    ds_fr, fr_in, fr_out, _, _ = load_llmrouterbench_frontier(return_tokens=True)
    f_fr = _fit_fold(ds_fr, _split_disjoint_heldout25(ds_fr, dev_seed=101), 202, fr_in, fr_out, fit_out_hat=True)
    ds_r2, r2_in, r2_out, _, _ = load_r2bench_routerarena(return_tokens=True)
    f_r2 = _fit_fold(ds_r2, _split_50_10_40(ds_r2, seed=202), 202, r2_in, r2_out, fit_out_hat=True)

    for ds_key, fold in (("Frontier", f_fr), ("R2-Bench", f_r2)):
        geoms = _pick_c1_pairs(ds_key, fold["models"], fold["Q_id"], fold["out_id"])
        T = 800
        t_sw = T // 3
        z = np.zeros(len(fold["Q_id"]))
        e = np.zeros_like(fold["Q_id"])
        for bb in ("ridge_dense", "hgb"):
            pr = fold["preds"][bb]
            for bf in (0.10, 0.20, 0.35):
                b = float(fold["prior_c"][fold["c0"]] + bf * (fold["prior_c"][fold["s0"]] - fold["prior_c"][fold["c0"]]))
                lam0 = calibrate_static_lambda(pr["Qh_va"], pr["Ch_va"], fold["C_va"], b, fold["c0"])
                for seed in range(3):
                    st0 = build_stream(fold["Q_id"], fold["C_id"], pr["Qh_id"], pr["Ch_id"], z, e, fold["Q_id"], fold["C_id"], pr["Qh_id"], pr["Ch_id"], z, e, T=T, pi_ood=0.0, schedule="id_only", seed=seed + 1300)
                    idx = st0.indices
                    X_c = fold["X_id"][idx]
                    out_h = fold["out_hat_id"][idx]
                    for g_name, src_m, dst_m, add_cost, temp_win in geoms:
                        if src_m is None:
                            continue
                        Qt = st0.Q_true.copy()
                        Ct = st0.C_true.copy()
                        ot = fold["out_id"][idx].copy()
                        win = (np.arange(T) >= temp_win[0]) & (np.arange(T) < temp_win[1]) if temp_win else (np.arange(T) >= t_sw)
                        if dst_m is not None:
                            Qt[win, src_m] = st0.Q_true[win, dst_m]
                            ot[win, src_m] = fold["out_id"][idx][win, dst_m]
                        if add_cost:
                            Ct[win, src_m] *= 0.35
                        st_g = StreamBatch(idx, win, Qt, Ct, st0.Q_hat, st0.C_hat, np.zeros(T), np.zeros((T, fold["n_models"])), g_name, 0.0, seed)
                        for mn in c1_methods:
                            out = _run_method(mn, st_g, X_c, b, fold["c0"], fold["prior_c"], lam0, seed=seed, out_true=ot, out_hat=out_h, pre_post_t=t_sw)
                            rows.append({
                                "sub_suite": "V3_EV5_C1_SilentSwap", "dataset": "LLMRouterBench-Frontier" if ds_key == "Frontier" else "R2-Bench-RouterArena",
                                "geometry": g_name, "scenario": f"C1:{ds_key}:{g_name}|bf={bf:.2f}",
                                "backbone": bb, "budget_frac": bf, "seed": seed, "method": mn,
                                "delta_q_true": float(Qt[win, src_m].mean() - st0.Q_true[win, src_m].mean()) if dst_m is not None else 0.0,
                                "delta_log_out": float(np.log1p(ot[win, src_m]).mean() - np.log1p(fold["out_id"][idx][win, src_m]).mean()) if dst_m is not None else 0.0,
                                **out,
                            })

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "v3_ev5_c1_and_latency.csv", index=False)

    # Clean two-pass single-thread CPU latency & peak memory benchmark on 1,000-step stream
    T_lat = 1000
    st_lat = build_stream(f_r2["Q_id"], f_r2["C_id"], f_r2["preds"]["ridge_dense"]["Qh_id"], f_r2["preds"]["ridge_dense"]["Ch_id"], np.zeros(len(f_r2["Q_id"])), np.zeros_like(f_r2["Q_id"]), f_r2["Q_id"], f_r2["C_id"], f_r2["preds"]["ridge_dense"]["Qh_id"], f_r2["preds"]["ridge_dense"]["Ch_id"], np.zeros(len(f_r2["Q_id"])), np.zeros_like(f_r2["Q_id"]), T=T_lat, pi_ood=0.0, schedule="id_only", seed=0)
    X_lat = f_r2["X_id"][st_lat.indices]
    o_t_lat = f_r2["out_id"][st_lat.indices]
    o_h_lat = f_r2["out_hat_id"][st_lat.indices]
    b_lat = float(f_r2["prior_c"][f_r2["c0"]] + 0.20 * (f_r2["prior_c"][f_r2["s0"]] - f_r2["prior_c"][f_r2["c0"]]))
    l_lat = calibrate_static_lambda(f_r2["preds"]["ridge_dense"]["Qh_va"], f_r2["preds"]["ridge_dense"]["Ch_va"], f_r2["C_va"], b_lat, f_r2["c0"])
    lat_res: Dict[str, Dict[str, float]] = {}
    for mn in ("PD-Base|pd_base", "EWMA-PM|pd_base", "EWMA-PM|pd_damped", "SignRun-EWMA|pd_damped", "BiCaR-Shared|pd_damped", "EWMA-PM|pd_damped+TrainP99", "B3-AlertTriggered-SparseQ(<=1%,d=0)"):
        fn = lambda m_name=mn: _run_method(m_name, st_lat, X_lat, b_lat, f_r2["c0"], f_r2["prior_c"], l_lat, p99_val=f_r2["preds"]["ridge_dense"]["p99"], out_true=o_t_lat, out_hat=o_h_lat)
        lat_res[mn] = benchmark_step_latency_and_memory(fn, n_steps=T_lat, n_repeats=5)
    (OUT_DIR / "v3_latency_memory_clean.json").write_text(json.dumps(lat_res, indent=2), encoding="utf-8")
    print(f"[V3-EV5] Saved {len(df)} C1 rows + latency JSON in {time.perf_counter() - t0:.1f}s", flush=True)
    return df, lat_res


def main() -> None:
    verify_lock()
    t_all = time.perf_counter()
    df1 = run_v3_ev1()
    df2 = run_v3_ev2()
    df3 = run_v3_ev3()
    df4 = run_v3_ev4()
    df5, _ = run_v3_ev5()
    tot = len(df1) + len(df2) + len(df3) + len(df4) + len(df5)
    print(f"\n[COMPLETE] Total V3-EV1..5 rows = {tot} in {time.perf_counter() - t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
