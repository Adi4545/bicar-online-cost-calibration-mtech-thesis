#!/usr/bin/env python3
"""Clean-Room Independent Stratified Reproduction for omega_inf_v3 (V3-EV1 .. V3-EV5).

Reproduces a deterministic stratified subset across all 5 evaluation suites directly from
raw Parquets/datasets and `omega_inf_v3/src/` (without importing `run_independent_eval_v3.py`),
and asserts `max|diff| <= 1e-12` against the saved rows in `omega_inf_v3/results/v3_ev{1..5}*.csv`
across `mean_quality`, `post_quality`, `mean_cost`, `budget_ratio`, and `std_lambda`.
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

from omega_inf_v2.src.calibrators_alt import (
    BiCaRSharedCalibrator,
    EwmaPmCalibrator,
    IdentityCalibrator,
    SignRunEwmaPmCalibrator,
)
from omega_inf_v2.src.fresh_loaders_v2 import (
    load_llmrouterbench_frontier,
    load_llmrouterbench_winogrande,
)
from omega_inf_v2.src.risk_control import (
    BaseRiskGuard,
    IdentityRiskGuard,
    StaticMultRiskGuard,
    compute_train_p99_guard,
)

from omega_inf_v3.src.fresh_loaders_v3 import (
    load_r2bench_routerarena,
    load_xroutebench_memory_ts,
)
from omega_inf_v3.src.historical_tariffs_v3 import build_historical_tariff_stream
from omega_inf_v3.src.mechanisms_v3 import (
    AlertTriggeredSparseQCal,
    LengthResidQCal,
    SparseDelayedQCal,
)
from omega_inf_v3.src.router_v3 import run_v3_policy

RES_DIR = ROOT / "omega_inf_v3" / "results"
LOCK_PATH = ROOT / "omega_inf_v3" / "config" / "frozen_protocol_lock_v3.json"
METRICS = ("mean_quality", "post_quality", "mean_cost", "budget_ratio", "std_lambda")


def verify_lock() -> Tuple[int, int]:
    lock = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    ok = 0
    for rel, expected in lock["sha256"].items():
        actual = hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()
        if actual != expected:
            raise RuntimeError(f"Lock mismatch for {rel}: expected {expected}, got {actual}")
        ok += 1
    return ok, len(lock["sha256"])


def split_50_10_40(ds, seed: int) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    perm = rng.permutation(ds.n_samples)
    n1 = int(round(0.50 * ds.n_samples))
    n2 = int(round(0.10 * ds.n_samples))
    return {"id_train": perm[:n1], "id_val": perm[n1 : n1 + n2], "id_test": perm[n1 + n2 :]}


def split_disjoint_heldout25(ds, dev_seed: int = 101) -> Dict[str, np.ndarray]:
    id_hashes = pd.Series(ds.prompt_hashes).unique()
    rng = np.random.default_rng(dev_seed)
    rng.shuffle(id_hashes)
    n_u = len(id_hashes)
    n_tr_all = int(round(0.50 * n_u))
    n_dv = int(round(0.25 * n_u))
    n_tr = int(round(0.80 * n_tr_all))
    h_tr = set(id_hashes[:n_tr])
    h_va = set(id_hashes[n_tr:n_tr_all])
    h_te = set(id_hashes[n_tr_all + n_dv :])
    tr = np.array([i for i in range(ds.n_samples) if ds.prompt_hashes[i] in h_tr], dtype=np.int64)
    va = np.array([i for i in range(ds.n_samples) if ds.prompt_hashes[i] in h_va], dtype=np.int64)
    te = np.array([i for i in range(ds.n_samples) if ds.prompt_hashes[i] in h_te], dtype=np.int64)
    return {"id_train": tr, "id_val": va, "id_test": te}


def fit_fold(
    ds,
    sp: Dict[str, np.ndarray],
    sp_seed: int,
    out_tok: Optional[np.ndarray] = None,
    fit_out_hat: bool = False,
    backbones: Sequence[str] = ("ridge_dense", "hgb"),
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
    alpha = 10.0 if len(tr) < 1000 else 3.0
    for bb in backbones:
        pr = ExAnteRoutingPredictors(
            backbone=bb, alpha_q=alpha, alpha_c=alpha, n_ensemble=1, random_state=sp_seed
        ).fit(f_tr, ds.Q[tr], ds.C[tr])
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
        r_len = Ridge(alpha=10.0, random_state=sp_seed).fit(
            f_tr["dense"], np.log1p(np.maximum(out_tok[tr], 0.0))
        )
        out_hat_id = np.expm1(np.clip(r_len.predict(f_te["dense"]), 0.0, 12.0))
        out_hat_oo = np.expm1(np.clip(r_len.predict(f_oo["dense"]), 0.0, 12.0))

    return {
        "models": list(ds.model_names), "n_models": ds.n_models, "c0": c0, "s0": s0,
        "prior_c": pc, "prior_q": pq, "C_va": ds.C[va],
        "Q_id": ds.Q[te], "C_id": ds.C[te],
        "Q_oo": ds.Q[oo] if len(oo) > 0 else ds.Q[te],
        "C_oo": ds.C[oo] if len(oo) > 0 else ds.C[te],
        "X_id": f_te["bicar_ctx"], "X_oo": f_oo["bicar_ctx"],
        "out_id": out_tok[te] if out_tok is not None else None,
        "out_oo": (out_tok[oo] if len(oo) > 0 else out_tok[te]) if out_tok is not None else None,
        "out_hat_id": out_hat_id, "out_hat_oo": out_hat_oo,
        "preds": preds,
    }


def pick_arms(Q_id: np.ndarray, C_id: np.ndarray) -> Tuple[int, int, int]:
    pc = C_id.mean(axis=0)
    pq = Q_id.mean(axis=0)
    top_q = int(np.argmax(pq))
    top_c = int(np.argmax(pc))
    a1 = top_q if pc[top_q] >= np.median(pc) else top_c
    order_c = np.argsort(pc)
    mid_q = int(order_c[len(order_c) // 2])
    cheapest_ok = [int(i) for i in order_c if i != a1 and pq[i] >= pq[a1] * 0.70]
    a_cut = cheapest_ok[0] if cheapest_ok else int(order_c[0])
    return a1, mid_q, a_cut


def run_method(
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
) -> Dict[str, float]:
    T, M = st.Q_true.shape
    p_dim = X_ctx.shape[1] + 1

    base_part = method_label
    guard: BaseRiskGuard = IdentityRiskGuard(M)
    if base_part.endswith("+TrainP99"):
        base_part = base_part[: -len("+TrainP99")]
        guard = StaticMultRiskGuard(M, float(p99_val))
    elif base_part.endswith("+NoGuard"):
        base_part = base_part[: -len("+NoGuard")]

    ctrl, eta = "pd_base", 0.02
    cal_name = base_part
    if "|pd_damped" in base_part:
        cal_name, _ = base_part.split("|", 1)
        ctrl, eta = "pd_damped", 0.005
    elif "|pd_base" in base_part:
        cal_name, _ = base_part.split("|", 1)
        ctrl, eta = "pd_base", 0.02

    lf_q = sp_q = None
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
        cal = SignRunEwmaPmCalibrator(M, k_run=int(cal_name.split("-k")[-1]))
    else:
        raise ValueError(f"Unknown method: {method_label}")

    res = run_v3_policy(
        st, X_ctx, b, c0, pc, lam0,
        cost_calibrator=cal, controller=ctrl, eta=eta,
        risk_guard=guard, label_free_q_cal=lf_q, sparse_q_cal=sp_q,
        allow_sparse_labels=allow_sp, out_tok_true=out_true, out_tok_hat=out_hat,
    )
    q_arr = np.asarray(res["q_real"])
    post_q = float(q_arr[pre_post_t:].mean()) if pre_post_t is not None else float(res["mean_quality"])
    return {
        "mean_quality": float(res["mean_quality"]),
        "post_quality": post_q,
        "mean_cost": float(res["mean_cost"]),
        "budget_ratio": float(res["budget_ratio"]),
        "std_lambda": float(res["std_lambda"]),
    }


def eval_subset(
    suite_name: str,
    df_ref: pd.DataFrame,
    sub_suite: str,
    dataset: str,
    fold: Dict[str, object],
    scenarios: Sequence[Tuple[str, Optional[str], float, str, Optional[str]]],
    methods: Sequence[str],
    T: int,
    bfs: Sequence[float],
    seeds: Sequence[int],
    backbones: Sequence[str],
    seed_offset: int,
    sp_seed: int,
    has_lodo_pool: bool,
    in_id: Optional[np.ndarray] = None,
    in_oo: Optional[np.ndarray] = None,
) -> List[Dict[str, object]]:
    rows = []
    pc, c0, s0 = fold["prior_c"], fold["c0"], fold["s0"]
    models = fold["models"]
    a1_top, _, a_cut = pick_arms(fold["Q_id"], fold["C_id"])
    z_id, z_oo = np.zeros(len(fold["Q_id"])), np.zeros(len(fold["Q_oo"]))
    e_id, e_oo = np.zeros_like(fold["Q_id"]), np.zeros_like(fold["Q_oo"])

    for bb in backbones:
        pr = fold["preds"][bb]
        for bf in bfs:
            b = float(pc[c0] + bf * (pc[s0] - pc[c0]))
            lam0 = calibrate_static_lambda(pr["Qh_va"], pr["Ch_va"], fold["C_va"], b, c0)
            p99_g = float(pr["p99"])
            for seed in seeds:
                for reg_name, ood_dom, pi_ood, shock_kind, hist_scen in scenarios:
                    sched = "mixed_uniform" if (pi_ood > 0 and has_lodo_pool) else "id_only"
                    st0 = build_stream(
                        fold["Q_id"], fold["C_id"], pr["Qh_id"], pr["Ch_id"], z_id, e_id,
                        fold["Q_oo"], fold["C_oo"], pr["Qh_oo"], pr["Ch_oo"], z_oo, e_oo,
                        T=T, pi_ood=pi_ood if sched != "id_only" else 0.0, schedule=sched,
                        seed=seed + seed_offset + 100 * sp_seed,
                    )
                    idx, is_ood = st0.indices, st0.is_ood
                    X_ctx = np.empty((T, fold["X_id"].shape[1]), dtype=np.float64)
                    X_ctx[~is_ood] = fold["X_id"][idx[~is_ood]]
                    if is_ood.any():
                        X_ctx[is_ood] = fold["X_oo"][idx[is_ood]]

                    in_t = out_t = None
                    if in_id is not None and fold["out_id"] is not None:
                        in_t = np.empty((T, fold["n_models"]), dtype=np.float64)
                        out_t = np.empty((T, fold["n_models"]), dtype=np.float64)
                        in_t[~is_ood] = in_id[idx[~is_ood]]
                        out_t[~is_ood] = fold["out_id"][idx[~is_ood]]
                        if is_ood.any():
                            in_t[is_ood] = in_oo[idx[is_ood]]
                            out_t[is_ood] = fold["out_oo"][idx[is_ood]]

                    C_use = st0.C_true.copy()
                    t_shock = T // 3
                    pre_post_t = None
                    if shock_kind == "hist":
                        C_use, _ = build_historical_tariff_stream(hist_scen, models, C_use, in_t, out_t)
                        pre_post_t = 0 if "Diurnal" in hist_scen else (T // 5 if "Combined" in hist_scen else t_shock)
                    elif shock_kind == "sym5":
                        C_use[t_shock:, a1_top] *= 5.0
                        pre_post_t = t_shock
                    elif shock_kind == "cut025":
                        C_use[t_shock:, a_cut] *= 0.25
                        pre_post_t = t_shock

                    st_use = StreamBatch(idx, is_ood, st0.Q_true, C_use, st0.Q_hat, st0.C_hat, st0.z_ood, st0.ens_std, reg_name, pi_ood, seed)
                    for mn in methods:
                        rep = run_method(mn, st_use, X_ctx, b, c0, pc, lam0, p99_val=p99_g, seed=seed, pre_post_t=pre_post_t)
                        mask = (
                            (df_ref["sub_suite"] == sub_suite)
                            & (df_ref["dataset"] == dataset)
                            & (df_ref["regime"] == reg_name)
                            & (df_ref["split_seed"] == sp_seed)
                            & (df_ref["backbone"] == bb)
                            & (np.isclose(df_ref["budget_frac"], bf))
                            & (df_ref["seed"] == seed)
                            & (df_ref["method"] == mn)
                        )
                        ref_rows = df_ref[mask]
                        assert len(ref_rows) == 1, f"Expected 1 row, got {len(ref_rows)} for {sub_suite}/{reg_name}/{bb}/{bf}/{seed}/{mn}"
                        ref = ref_rows.iloc[0]
                        diffs = {m: abs(rep[m] - float(ref[m])) for m in METRICS}
                        rows.append({
                            "suite": suite_name, "sub_suite": sub_suite, "dataset": dataset,
                            "regime": reg_name, "backbone": bb, "budget_frac": bf, "seed": seed, "method": mn,
                            **{f"diff_{m}": diffs[m] for m in METRICS},
                            "max_diff": max(diffs.values()),
                        })
    return rows


def pick_c1_pairs(ds_key: str, models: List[str], Q: np.ndarray, out_tok: np.ndarray):
    def _find(sub: str) -> Optional[int]:
        hits = [i for i, m in enumerate(models) if sub.lower() in m.lower()]
        return hits[0] if hits else None

    if ds_key == "Frontier":
        src_qdn, dst_qdn = _find("gpt-5"), _find("intern-s1")
        src_qup, dst_qup = _find("deepseek-v3"), _find("deepseek-r1")
        return {
            "1_Qual_Down_Len_Up": (src_qdn, dst_qdn, False, None),
            "2_Qual_Up_Len_Up_FPTrap": (src_qup, dst_qup, False, None),
            "5_No_Change_Control": (src_qdn, None, False, None),
        }
    src_qfl, dst_qfl = _find("gpt-4o"), _find("ministral-3-3b")
    src_qdn, dst_qdn = _find("gpt-5.2"), _find("qwen3-30b")
    qm, lm = Q.mean(0), np.log1p(out_tok).mean(0)
    best_pair, best_score = (src_qfl, dst_qfl), -1.0
    for i in range(len(models)):
        for j in range(len(models)):
            if qm[i] - qm[j] > 0.12 and abs(lm[i] - lm[j]) < 0.35:
                sc = (qm[i] - qm[j]) / (abs(lm[i] - lm[j]) + 0.05)
                if sc > best_score:
                    best_score, best_pair = sc, (i, j)
    return {
        "1_Qual_Down_Len_Up": (src_qdn, dst_qdn, False, None),
        "3_Qual_Down_Len_Flat_FNTrap": (best_pair[0], best_pair[1], False, None),
    }


def main() -> None:
    t0 = time.perf_counter()
    ok, tot = verify_lock()
    print(f"[LOCK] {ok}/{tot} SHA-256 hashes verified.")

    df1 = pd.read_csv(RES_DIR / "v3_ev1_sealed_fresh.csv")
    df2 = pd.read_csv(RES_DIR / "v3_ev2_frontier_a1_a2.csv")
    df3 = pd.read_csv(RES_DIR / "v3_ev3_nondev_and_a4.csv")
    df4 = pd.read_csv(RES_DIR / "v3_ev4_heavy_tails.csv")
    df5 = pd.read_csv(RES_DIR / "v3_ev5_c1_and_latency.csv")

    all_checks: List[Dict[str, object]] = []
    ev1_methods = ("PD-Base|pd_base", "EWMA-PM|pd_base", "EWMA-PM|pd_damped", "SignRun-EWMA|pd_damped", "BiCaR-Shared|pd_damped")

    # --- 1. V3-EV1: R2-Bench ID/A1 + LODO & xRouteBench ID/A1 + LODO ---
    ds_r2, r2_in, r2_out, _, _ = load_r2bench_routerarena(return_tokens=True)
    sp_r2_id = split_50_10_40(ds_r2, 202)
    f_r2_id = fit_fold(ds_r2, sp_r2_id, 202, r2_out)
    all_checks.extend(eval_subset(
        "V3-EV1", df1, "V3_EV1A_R2Bench_ID_A1", "R2-Bench-RouterArena", f_r2_id,
        [("R2_ID", None, 0.0, "none", None), ("A1_R2_Hist_GPT4o_Cut", None, 0.0, "hist", "SPROUT_Hist_Aug2024_GPT4o_Cut"), ("R2_Price_5x_top", None, 0.0, "sym5", None)],
        ev1_methods, T=1000, bfs=(0.10, 0.35), seeds=(0, 2), backbones=("ridge_dense", "hgb"),
        seed_offset=100, sp_seed=202, has_lodo_pool=False, in_id=r2_in[sp_r2_id["id_test"]], in_oo=r2_in[sp_r2_id["id_test"]],
    ))

    sp_r2_lo = make_lodo_splits(ds_r2, "MMLUPro", seed=202, train_frac=0.60, val_frac=0.15)
    f_r2_lo = fit_fold(ds_r2, sp_r2_lo, 202, r2_out)
    all_checks.extend(eval_subset(
        "V3-EV1", df1, "V3_EV1A_R2Bench_LODO", "R2-Bench-RouterArena", f_r2_lo,
        [("R2_LODO_MMLUPro", "MMLUPro", 0.40, "none", None)],
        ev1_methods, T=1000, bfs=(0.20,), seeds=(0,), backbones=("ridge_dense", "hgb"),
        seed_offset=200, sp_seed=202, has_lodo_pool=True,
    ))

    ds_xr, xr_in, xr_out, _, _ = load_xroutebench_memory_ts(return_tokens=True)
    sp_xr_id = split_50_10_40(ds_xr, 202)
    f_xr_id = fit_fold(ds_xr, sp_xr_id, 202, xr_out)
    all_checks.extend(eval_subset(
        "V3-EV1", df1, "V3_EV1B_xRouteBench_ID_A1", "xRouteBench-MemoryTS", f_xr_id,
        [("XR_ID", None, 0.0, "none", None), ("A1_XR_Hist_DeepSeek_Sep25", None, 0.0, "hist", "Frontier_Hist_DeepSeek_Sep2025_UnifiedCut")],
        ev1_methods, T=800, bfs=(0.20,), seeds=(0,), backbones=("ridge_dense", "hgb"),
        seed_offset=300, sp_seed=202, has_lodo_pool=False, in_id=xr_in[sp_xr_id["id_test"]], in_oo=xr_in[sp_xr_id["id_test"]],
    ))

    sp_xr_lo = make_lodo_splits(ds_xr, "locomo", seed=202, train_frac=0.60, val_frac=0.15)
    f_xr_lo = fit_fold(ds_xr, sp_xr_lo, 202, xr_out)
    all_checks.extend(eval_subset(
        "V3-EV1", df1, "V3_EV1B_xRouteBench_LODO", "xRouteBench-MemoryTS", f_xr_lo,
        [("XR_LODO_locomo", "locomo", 0.40, "none", None)],
        ev1_methods, T=800, bfs=(0.20,), seeds=(0,), backbones=("ridge_dense",),
        seed_offset=400, sp_seed=202, has_lodo_pool=True,
    ))

    # --- 2. V3-EV2: Frontier A1 + 2 Unpooled LODO Domains + WinoGrande ---
    ds_fr, fr_in, fr_out, _, _ = load_llmrouterbench_frontier(return_tokens=True)
    sp_fr_held = split_disjoint_heldout25(ds_fr, dev_seed=101)
    f_fr_held = fit_fold(ds_fr, sp_fr_held, 202, fr_out)
    all_checks.extend(eval_subset(
        "V3-EV2", df2, "V3_EV2A_Frontier_A1_Hist", "LLMRouterBench-Frontier", f_fr_held,
        [("A1_Fr_DeepSeek_Feb25_Hike", None, 0.0, "hist", "Frontier_Hist_DeepSeek_Feb2025_Hike"), ("A1_Fr_DeepSeek_Diurnal", None, 0.0, "hist", "Frontier_Hist_DeepSeek_Diurnal_OffPeak")],
        ("EWMA-PM|pd_base", "EWMA-PM|pd_damped", "SignRun-EWMA|pd_damped"),
        T=800, bfs=(0.20,), seeds=(0,), backbones=("ridge_dense", "hgb"),
        seed_offset=500, sp_seed=202, has_lodo_pool=False, in_id=fr_in[sp_fr_held["id_test"]], in_oo=fr_in[sp_fr_held["id_test"]],
    ))

    for dom in ("mmlupro", "hle"):
        sp_d = make_lodo_splits(ds_fr, dom, seed=202, train_frac=0.60, val_frac=0.15)
        f_d = fit_fold(ds_fr, sp_d, 202, fr_out)
        all_checks.extend(eval_subset(
            "V3-EV2", df2, "V3_EV2B_Frontier_LODO_A2", "LLMRouterBench-Frontier", f_d,
            [(f"Fr_LODO_{dom}", dom, 0.40, "none", None)],
            ("EWMA-PM|pd_base", "EWMA-PM|pd_damped", "SignRun-EWMA|pd_damped", "BiCaR-Shared|pd_damped"),
            T=800, bfs=(0.20,), seeds=(0,), backbones=("ridge_dense",),
            seed_offset=600, sp_seed=202, has_lodo_pool=True,
        ))

    ds_wg, wg_in, wg_out, _, _ = load_llmrouterbench_winogrande(return_tokens=True)
    sp_wg = split_disjoint_heldout25(ds_wg, dev_seed=101)
    f_wg = fit_fold(ds_wg, sp_wg, 202, wg_out)
    all_checks.extend(eval_subset(
        "V3-EV2", df2, "V3_EV2C_WinoGrande_HeldOut", "LLMRouterBench-WinoGrande", f_wg,
        [("WG_ID", None, 0.0, "none", None), ("WG_Price_5x_top", None, 0.0, "sym5", None)],
        ("EWMA-PM|pd_base", "EWMA-PM|pd_damped", "SignRun-EWMA|pd_damped"),
        T=600, bfs=(0.20,), seeds=(0,), backbones=("ridge_dense",),
        seed_offset=700, sp_seed=202, has_lodo_pool=False,
    ))

    # --- 3. V3-EV3: SPROUT 202 + RouterBench 202 + A4 k=2,5 ---
    ds_sp, sp_in, sp_out, _, _ = load_sprout_with_tokens()
    sp_s202 = make_lodo_splits(ds_sp, "RAGBench", seed=202, train_frac=0.60, val_frac=0.20)
    f_sp = fit_fold(ds_sp, sp_s202, 202, sp_out)
    all_checks.extend(eval_subset(
        "V3-EV3", df3, "V3_EV3A_SPROUT_NonDev", "SPROUT-o3mini", f_sp,
        [("SPROUT_ID", None, 0.0, "none", None), ("SPROUT_LODO_RAGBench", "RAGBench", 0.40, "none", None), ("A1_SP_GPT4o_Cut", None, 0.0, "hist", "SPROUT_Hist_Aug2024_GPT4o_Cut")],
        ("EWMA-PM|pd_base", "EWMA-PM|pd_damped", "SignRun-EWMA|pd_damped", "SignRun-EWMA-k2|pd_damped", "SignRun-EWMA-k5|pd_damped"),
        T=1000, bfs=(0.20,), seeds=(0,), backbones=("ridge_dense",),
        seed_offset=800, sp_seed=202, has_lodo_pool=True, in_id=sp_in[sp_s202["id_test"]], in_oo=sp_in[sp_s202["ood_test"]],
    ))

    ds_rb = load_routerbench(variant="0shot")
    sp_r202 = make_lodo_splits(ds_rb, "MBPP", seed=202, train_frac=0.60, val_frac=0.20)
    f_rb = fit_fold(ds_rb, sp_r202, 202)
    all_checks.extend(eval_subset(
        "V3-EV3", df3, "V3_EV3B_RouterBench_NonDev", "RouterBench-0shot", f_rb,
        [("RB_ID", None, 0.0, "none", None), ("RB_LODO_MBPP", "MBPP", 0.40, "none", None)],
        ("EWMA-PM|pd_base", "EWMA-PM|pd_damped", "SignRun-EWMA|pd_damped"),
        T=1000, bfs=(0.20,), seeds=(0,), backbones=("ridge_dense",),
        seed_offset=900, sp_seed=202, has_lodo_pool=True,
    ))

    all_checks.extend(eval_subset(
        "V3-EV3", df3, "V3_EV3C_A4_Frontier_Sensitivity", "LLMRouterBench-Frontier", f_fr_held,
        [("A1_Fr_DeepSeek_Diurnal", None, 0.0, "hist", "Frontier_Hist_DeepSeek_Diurnal_OffPeak")],
        ("EWMA-PM|pd_damped", "SignRun-EWMA-k2|pd_damped", "SignRun-EWMA-k5|pd_damped"),
        T=800, bfs=(0.20,), seeds=(0,), backbones=("ridge_dense",),
        seed_offset=950, sp_seed=202, has_lodo_pool=False, in_id=fr_in[sp_fr_held["id_test"]], in_oo=fr_in[sp_fr_held["id_test"]],
    ))

    # --- 4. V3-EV4: AutoBench Sealed25 + Frontier Tight ---
    ds_ab = load_autobench_contextual()
    rng_ab = np.random.default_rng(101)
    perm = rng_ab.permutation(ds_ab.n_samples)
    n_tr = int(round(0.50 * ds_ab.n_samples))
    n_dv = int(round(0.25 * ds_ab.n_samples))
    sp_ab = {"id_train": perm[: int(round(0.8 * n_tr))], "id_val": perm[int(round(0.8 * n_tr)) : n_tr], "id_test": perm[n_tr + n_dv :]}
    f_ab = fit_fold(ds_ab, sp_ab, 101)
    ev4_methods = ("EWMA-PM|pd_base+NoGuard", "EWMA-PM|pd_damped+NoGuard", "EWMA-PM|pd_damped+TrainP99", "SignRun-EWMA|pd_damped+TrainP99")
    for target_m in ("Deepseek-v4-flash-0731",):
        m_idx = ds_ab.model_names.index(target_m)
        for bb in ("ridge_dense", "hgb"):
            pr = f_ab["preds"][bb]
            for bf in (0.06, 0.15):
                b = float(f_ab["prior_c"][f_ab["c0"]] + bf * (f_ab["prior_c"][f_ab["s0"]] - f_ab["prior_c"][f_ab["c0"]]))
                lam0 = calibrate_static_lambda(pr["Qh_va"], pr["Ch_va"], f_ab["C_va"], b, f_ab["c0"])
                for seed in (0, 1):
                    z = np.zeros(len(sp_ab["id_test"]))
                    st0 = build_stream(f_ab["Q_id"], f_ab["C_id"], pr["Qh_id"], pr["Ch_id"], z, np.zeros_like(pr["Qh_id"]), f_ab["Q_id"], f_ab["C_id"], pr["Qh_id"], pr["Ch_id"], z, np.zeros_like(pr["Qh_id"]), T=400, pi_ood=0.0, schedule="id_only", seed=seed + 10 * 101)
                    C_cf = st0.C_true.copy(); C_cf[133:, m_idx] *= 5.0
                    st_cf = StreamBatch(st0.indices, np.arange(400) >= 133, st0.Q_true, C_cf, st0.Q_hat, st0.C_hat, np.zeros(400), np.zeros((400, ds_ab.n_models)), "AB_Sealed25", 0.67, seed)
                    X_a = f_ab["X_id"][st0.indices]
                    for mn in ev4_methods:
                        rep = run_method(mn, st_cf, X_a, b, f_ab["c0"], f_ab["prior_c"], lam0, p99_val=float(pr["p99"]), pre_post_t=133)
                        mask = (df4["sub_suite"] == "V3_EV4A_AutoBench_Sealed25") & (df4["regime"] == f"5x_{target_m}") & (df4["backbone"] == bb) & (np.isclose(df4["budget_frac"], bf)) & (df4["seed"] == seed) & (df4["method"] == mn)
                        ref = df4[mask].iloc[0]
                        diffs = {m: abs(rep[m] - float(ref[m])) for m in METRICS}
                        all_checks.append({"suite": "V3-EV4", "sub_suite": "V3_EV4A_AutoBench_Sealed25", "dataset": "AutoBench-2026-10", "regime": f"5x_{target_m}", "backbone": bb, "budget_frac": bf, "seed": seed, "method": mn, **{f"diff_{m}": diffs[m] for m in METRICS}, "max_diff": max(diffs.values())})

    sp_fr_hle = make_lodo_splits(ds_fr, "hle", seed=202, train_frac=0.60, val_frac=0.15)
    f_fr_hle = fit_fold(ds_fr, sp_fr_hle, 202, fr_out)
    all_checks.extend(eval_subset(
        "V3-EV4", df4, "V3_EV4B_Frontier_Tight", "LLMRouterBench-Frontier", f_fr_hle,
        [("Frontier_Natural_Tight", "hle", 0.40, "none", None), ("Frontier_5x_Tight", "hle", 0.40, "sym5", None)],
        ev4_methods, T=800, bfs=(0.05, 0.10), seeds=(0,), backbones=("ridge_dense",),
        seed_offset=1100, sp_seed=202, has_lodo_pool=True,
    ))

    # --- 5. V3-EV5: C1 Silent Swaps ---
    f_fr_c1 = fit_fold(ds_fr, sp_fr_held, 202, fr_out, fit_out_hat=True)
    f_r2_c1 = fit_fold(ds_r2, sp_r2_id, 202, r2_out, fit_out_hat=True)
    c1_methods = (
        "EWMA-PM|pd_damped", "SignRun-EWMA|pd_damped", "B1-LengthResid-TwoSided",
        "B3-SparseQ-1%-d0", "B3-AlertTriggered-SparseQ(<=1%,d=0)", "B3-AlertTriggered-SparseQ(<=1%,d=25)",
    )
    for ds_key, ds_name, fold in (("Frontier", "LLMRouterBench-Frontier", f_fr_c1), ("R2-Bench", "R2-Bench-RouterArena", f_r2_c1)):
        pairs = pick_c1_pairs(ds_key, fold["models"], fold["Q_id"], fold["out_id"])
        T, t_sw = 800, 800 // 3
        z, e = np.zeros(len(fold["Q_id"])), np.zeros_like(fold["Q_id"])
        for bb in ("ridge_dense",):
            pr = fold["preds"][bb]
            for bf in (0.20,):
                b = float(fold["prior_c"][fold["c0"]] + bf * (fold["prior_c"][fold["s0"]] - fold["prior_c"][fold["c0"]]))
                lam0 = calibrate_static_lambda(pr["Qh_va"], pr["Ch_va"], fold["C_va"], b, fold["c0"])
                for seed in (0,):
                    st0 = build_stream(fold["Q_id"], fold["C_id"], pr["Qh_id"], pr["Ch_id"], z, e, fold["Q_id"], fold["C_id"], pr["Qh_id"], pr["Ch_id"], z, e, T=T, pi_ood=0.0, schedule="id_only", seed=seed + 1300)
                    idx = st0.indices
                    X_c, out_h = fold["X_id"][idx], fold["out_hat_id"][idx]
                    for g_name, (src_m, dst_m, add_cost, temp_win) in pairs.items():
                        Qt, Ct, ot = st0.Q_true.copy(), st0.C_true.copy(), fold["out_id"][idx].copy()
                        win = (np.arange(T) >= t_sw)
                        if dst_m is not None:
                            Qt[win, src_m] = st0.Q_true[win, dst_m]
                            ot[win, src_m] = fold["out_id"][idx][win, dst_m]
                        if add_cost:
                            Ct[win, src_m] *= 0.35
                        st_g = StreamBatch(idx, win, Qt, Ct, st0.Q_hat, st0.C_hat, np.zeros(T), np.zeros((T, fold["n_models"])), g_name, 0.0, seed)
                        for mn in c1_methods:
                            rep = run_method(mn, st_g, X_c, b, fold["c0"], fold["prior_c"], lam0, seed=seed, out_true=ot, out_hat=out_h, pre_post_t=t_sw)
                            mask = (df5["dataset"] == ds_name) & (df5["geometry"] == g_name) & (df5["backbone"] == bb) & (np.isclose(df5["budget_frac"], bf)) & (df5["seed"] == seed) & (df5["method"] == mn)
                            ref = df5[mask].iloc[0]
                            diffs = {m: abs(rep[m] - float(ref[m])) for m in METRICS}
                            all_checks.append({"suite": "V3-EV5", "sub_suite": "V3_EV5_C1_SilentSwap", "dataset": ds_name, "regime": g_name, "backbone": bb, "budget_frac": bf, "seed": seed, "method": mn, **{f"diff_{m}": diffs[m] for m in METRICS}, "max_diff": max(diffs.values())})

    res_df = pd.DataFrame(all_checks)
    print("\n=== CLEAN-ROOM STRATIFIED REPRODUCTION SUMMARY ===")
    by_suite = res_df.groupby("suite").agg(
        n_rows=("max_diff", "count"),
        max_mean_q=("diff_mean_quality", "max"),
        max_post_q=("diff_post_quality", "max"),
        max_mean_c=("diff_mean_cost", "max"),
        max_br=("diff_budget_ratio", "max"),
        max_std_lam=("diff_std_lambda", "max"),
        max_overall=("max_diff", "max"),
    )
    print(by_suite.to_string())
    overall_max = float(res_df["max_diff"].max())
    print(f"\nTOTAL REPRODUCED ROWS = {len(res_df)}, GLOBAL MAX|DIFF| = {overall_max:.3e} in {time.perf_counter() - t0:.1f}s")
    assert overall_max <= 1e-12, f"Reproduction mismatch: {overall_max}"
    print("[PASS] Clean-room reproduction matched all 5 suites within <= 1e-12.")


if __name__ == "__main__":
    main()
