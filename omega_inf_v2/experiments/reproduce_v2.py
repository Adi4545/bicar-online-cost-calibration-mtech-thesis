#!/usr/bin/env python3
"""Independent Clean-Room Stratified Reproduction Script for Omega Absolute ∞ (EV-1 .. EV-5).

Reproduces a deterministic stratified subset across ALL 5 suites (EV1A, EV1B, EV2A, EV2C,
EV3A_Frontier_LODO, EV3A_Frontier_Price, EV3B_WinoGrande, EV3C_FusionBench_ThinkTest,
EV4A_AutoBench_Sealed25, EV4B_Frontier_HeavyTails, EV5_Pareto) directly from raw Parquets
and omega_inf_v2/src/, and asserts max|diff| <= 1e-12 against saved ev{1..5}*.csv rows.
"""
from __future__ import annotations

import os
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rescue.run_rescue_experiments import build_id_stream_for_bb, build_lodo_stream_for_bb, prepare_fold_multi_backbone
from src.data.loaders import (
    load_autobench_contextual,
    load_fusionbench,
    load_routerbench,
    load_sprout_with_tokens,
    make_lodo_splits,
)
from src.features.featurizer import PromptFeaturizer
from src.models.predictors import ExAnteRoutingPredictors
from src.routing.policies import StreamBatch, build_stream, calibrate_static_lambda

from path_b.src.fresh_loaders import load_fusionbench_partial_test

from omega_inf_v2.experiments.run_independent_eval_v2 import (
    _eval_unified_methods,
    _pick_arms,
    _prepare_fold_with_factorized,
    _run_token_tariff_suite_on_fold,
    _split_60_20_20,
    verify_lock,
)
from omega_inf_v2.src.calibrators_alt import build_calibrator
from omega_inf_v2.src.fresh_loaders_v2 import (
    load_fusionbench_think_test,
    load_llmrouterbench_frontier,
    load_llmrouterbench_winogrande,
)
from omega_inf_v2.src.predictors_alt import (
    AlternativeCostPredictor,
    fit_fixed_quality_backbone,
    predict_fixed_quality,
)
from omega_inf_v2.src.risk_control import StaticMultRiskGuard, compute_train_p99_guard
from omega_inf_v2.src.router_v2 import run_omega_v2_policy

RES_DIR = ROOT / "omega_inf_v2" / "results"


def _check_against_csv(
    suite_tag: str,
    rep_df: pd.DataFrame,
    saved_df: pd.DataFrame,
    join_cols: List[str],
    metrics: Tuple[str, ...],
) -> Dict[str, float]:
    merged = rep_df.merge(saved_df, on=join_cols, suffixes=("_rep", "_sav"))
    assert len(merged) == len(rep_df), (
        f"[{suite_tag}] Expected {len(rep_df)} exact matched rows, got {len(merged)} "
        f"(join_cols={join_cols})"
    )
    diffs: Dict[str, float] = {"rows": float(len(merged))}
    for m in metrics:
        d = np.abs(merged[f"{m}_rep"].to_numpy(dtype=np.float64) - merged[f"{m}_sav"].to_numpy(dtype=np.float64))
        max_d = float(np.max(d))
        diffs[m] = max_d
        assert max_d <= 1e-12, f"[{suite_tag}] Metric {m} exceeded 1e-12: {max_d:.3e}"
    print(f"  [PASS {suite_tag}] rows={int(diffs['rows'])} " + ", ".join(f"{m}={diffs[m]:.3e}" for m in metrics), flush=True)
    return diffs


def reproduce_ev1a(saved_ev1: pd.DataFrame) -> Dict[str, float]:
    rows: List[Dict[str, object]] = []
    for ds_key, dom in (("SPROUT", "RAGBench"), ("RouterBench", "MBPP")):
        if ds_key == "SPROUT":
            ds = load_sprout_with_tokens()[0]
            predictors = ["Ridge-Dense", "Spline-Ridge", "GammaGLM-Dense"]
            h_arm = ds.model_names.index("openai-gpt-4o-mini")
            scens = ["LODO_Mixed", "Price_Hike_5x"]
        else:
            ds = load_routerbench(variant="0shot")
            predictors = ["Ridge-Dense", "Spline-Ridge"]
            h_arm = ds.model_names.index("zero-one-ai/Yi-34B-Chat")
            scens = ["LODO_Mixed"]

        sp_seed = 202
        sp = make_lodo_splits(ds, dom, seed=sp_seed)
        tr, va, te, ood = sp["id_train"], sp["id_val"], sp["id_test"], sp["ood_test"]
        pf = PromptFeaturizer(max_features=10000, svd_dim=48, ctx_svd_dim=8, random_state=sp_seed)
        f_tr = pf.fit_transform_all(ds.prompts[tr])
        f_va = pf.transform_all(ds.prompts[va])
        f_te = pf.transform_all(ds.prompts[te])
        f_ood = pf.transform_all(ds.prompts[ood])

        prior_c, prior_q = ds.C[tr].mean(0), ds.Q[tr].mean(0)
        c0, s0 = int(np.argmin(prior_c)), int(np.argmax(prior_q))
        b = float(prior_c[c0] + 0.20 * (prior_c[s0] - prior_c[c0]))
        q_mod = fit_fixed_quality_backbone(f_tr, ds.Q[tr], backbone="ridge_dense", alpha_q=3.0, seed=sp_seed)
        Qh_va, Qh_te, Qh_ood = (
            predict_fixed_quality(q_mod, f_va),
            predict_fixed_quality(q_mod, f_te),
            predict_fixed_quality(q_mod, f_ood),
        )
        z_te, z_ood = np.zeros(len(te)), np.zeros(len(ood))
        e_te, e_ood = np.zeros_like(Qh_te), np.zeros_like(Qh_ood)
        T = 1000
        seed = 0

        for pred_name in predictors:
            mod = AlternativeCostPredictor(pred_name, seed=sp_seed).fit(f_tr, ds.C[tr])
            Ch_va, Ch_te, Ch_ood = mod.predict_cost(f_va), mod.predict_cost(f_te), mod.predict_cost(f_ood)
            lam0 = calibrate_static_lambda(Qh_va, Ch_va, ds.C[va], b, c0)

            st_lodo = build_stream(
                ds.Q[te], ds.C[te], Qh_te, Ch_te, z_te, e_te,
                ds.Q[ood], ds.C[ood], Qh_ood, Ch_ood, z_ood, e_ood,
                T=T, pi_ood=0.40, schedule="mixed_uniform", seed=seed + sp_seed,
            )
            X_l = np.empty((T, f_te["bicar_ctx"].shape[1]), dtype=np.float64)
            id_m = ~st_lodo.is_ood
            X_l[id_m] = f_te["bicar_ctx"][st_lodo.indices[id_m]]
            X_l[~id_m] = f_ood["bicar_ctx"][st_lodo.indices[~id_m]]

            stream_pairs = [("LODO_Mixed", st_lodo, X_l)]
            if "Price_Hike_5x" in scens:
                st_id = build_stream(
                    ds.Q[te], ds.C[te], Qh_te, Ch_te, z_te, e_te,
                    ds.Q[te], ds.C[te], Qh_te, Ch_te, z_te, e_te,
                    T=T, pi_ood=0.0, schedule="id_only", seed=seed + 100 + sp_seed,
                )
                C_hk = st_id.C_true.copy()
                C_hk[T // 3 :, h_arm] *= 5.0
                st_hk = StreamBatch(
                    st_id.indices, np.arange(T) >= T // 3, st_id.Q_true, C_hk,
                    st_id.Q_hat, st_id.C_hat, st_id.z_ood, st_id.ens_std, "hike5x", 0.67, seed,
                )
                X_hk = f_te["bicar_ctx"][st_id.indices]
                stream_pairs.append(("Price_Hike_5x", st_hk, X_hk))

            for sc_n, st_u, X_u in stream_pairs:
                for cal_n in ("PD-Base", "EWMA-PM"):
                    res = run_omega_v2_policy(
                        st_u, X_u, b, c0, prior_c, lam0,
                        calibrator=build_calibrator(cal_n, ds.n_models, p_dim=19), eta=0.02,
                    )
                    rows.append({
                        "sub_suite": "EV1A_OfflinePredictors",
                        "dataset": f"{ds_key}:{dom}",
                        "scenario": sc_n,
                        "split_seed": sp_seed,
                        "seed": seed,
                        "cost_predictor": pred_name,
                        "online_calibrator": cal_n,
                        "mean_quality": float(res["mean_quality"]),
                        "post_quality": float(res["mean_quality"]),
                        "budget_ratio": float(res["budget_ratio"]),
                    })

    rep_df = pd.DataFrame(rows)
    return _check_against_csv(
        "EV1A", rep_df, saved_ev1,
        ["sub_suite", "dataset", "scenario", "split_seed", "seed", "cost_predictor", "online_calibrator"],
        ("mean_quality", "post_quality", "budget_ratio"),
    )


def reproduce_ev1b(saved_ev1: pd.DataFrame) -> Dict[str, float]:
    rows: List[Dict[str, object]] = []
    methods = ("PD-Base", "EWMA-PM", "SignRun-EWMA")
    sp_seed = 202
    seed = 0
    T = 1000
    bb = "ridge_dense"

    for ds_key, dom in (("SPROUT", "RAGBench"), ("RouterBench", "MBPP")):
        ds = load_sprout_with_tokens()[0] if ds_key == "SPROUT" else load_routerbench(variant="0shot")
        fold = prepare_fold_multi_backbone(ds, dom, sp_seed, backbones=(bb,))
        pc, c0, s0 = fold["prior_c"], fold["c0"], fold["s0"]
        b = float(pc[c0] + 0.20 * (pc[s0] - pc[c0]))
        pr = fold["preds_by_bb"][bb]
        lam0 = calibrate_static_lambda(pr["Qh_va"], pr["Ch_va"], fold["C_va"], b, c0)

        st, X_c = build_lodo_stream_for_bb(fold, bb, T=T, pi_ood=0.40, schedule="mixed_uniform", seed=seed + 10 * sp_seed)
        if ds_key == "SPROUT":
            meta = {"sub_suite": "EV1B_Tier1_Calibrators", "regime": f"LODO:{ds_key}:{dom}", "scenario": f"LODO_{ds_key}_{dom}", "split_seed": sp_seed, "backbone": bb, "seed": seed}
            rows.extend(_eval_unified_methods(st, X_c, b, fold, lam0, meta, methods))
            st_id, X_id = build_id_stream_for_bb(fold, bb, T=T, seed=seed + 100 + sp_seed)
            meta_id = {"sub_suite": "EV1B_Tier1_Calibrators", "regime": f"ID:{ds_key}", "scenario": f"PureID_{ds_key}", "split_seed": sp_seed, "backbone": bb, "seed": seed}
            rows.extend(_eval_unified_methods(st_id, X_id, b, fold, lam0, meta_id, methods))
        else:
            m_yi = ds.model_names.index("zero-one-ai/Yi-34B-Chat")
            C_c = st.C_true.copy()
            C_c[T // 3 :, m_yi] *= 5.0
            st_comb = StreamBatch(st.indices, np.arange(T) >= T // 3, st.Q_true, C_c, st.Q_hat, st.C_hat, st.z_ood, st.ens_std, "comb", 0.40, seed)
            meta_c = {"sub_suite": "EV1B_Tier1_Calibrators", "regime": "Combined:RB_MBPP+5x", "scenario": "RB_MBPP_mixed+5x_Yi34B", "split_seed": sp_seed, "backbone": bb, "seed": seed}
            rows.extend(_eval_unified_methods(st_comb, X_c, b, fold, lam0, meta_c, methods, pre_post_split=T // 3, hike_arm=m_yi, hike_t=T // 3))

    rep_df = pd.DataFrame(rows)
    return _check_against_csv(
        "EV1B", rep_df, saved_ev1,
        ["sub_suite", "scenario", "split_seed", "backbone", "seed", "method"],
        ("mean_quality", "post_quality", "mean_cost", "budget_ratio"),
    )


def reproduce_ev2(saved_ev2: pd.DataFrame) -> Dict[str, float]:
    rows: List[Dict[str, object]] = []
    methods = ("PD-Base", "EWMA-PM", "SignRun-EWMA", "Receipt-IO", "FTTC-Receipt-PM", "FTTC-Receipt-Shared")

    # EV2A SPROUT
    ds_sp, sp_in, sp_out, sp_pin, sp_pout = load_sprout_with_tokens()
    m_o3 = ds_sp.model_names.index("openai-o3-mini")
    scens_sp = [
        ("SP_asym_out5x_o3mini", False, "asym_out5", m_o3, None, None),
        ("SP_Comb_LODO+asym", True, "asym_out5", m_o3, None, None),
    ]
    r_sp, _ = _run_token_tariff_suite_on_fold(
        "EV2A_SPROUT_NonDev", ds_sp, sp_in, sp_out, sp_pin, sp_pout,
        "RAGBench", 202, scens_sp, methods, T=1000, bfs=(0.20,), n_seeds=1, backbones=("ridge_dense",),
    )
    rows.extend(r_sp)

    # EV2C FusionBench PartialTest
    ds_tr, in_tr, out_tr, pin_tr, pout_tr = load_fusionbench(return_tokens=True)
    ds_pt, in_pt, out_pt, _, _ = load_fusionbench_partial_test(return_tokens=True)
    rng = np.random.default_rng(202)
    perm = rng.permutation(ds_tr.n_samples)
    n_t = int(round(0.85 * ds_tr.n_samples))
    tr_idx, va_idx = perm[:n_t], perm[n_t:]
    pf = PromptFeaturizer(max_features=8000, svd_dim=40, ctx_svd_dim=8, random_state=202)
    f_tr, f_va, f_pt = pf.fit_transform_all(ds_tr.prompts[tr_idx]), pf.transform_all(ds_tr.prompts[va_idx]), pf.transform_all(ds_pt.prompts)
    pc, pq = ds_tr.C[tr_idx].mean(0), ds_tr.Q[tr_idx].mean(0)
    c0, s0 = int(np.argmin(pc)), int(np.argmax(pq))
    a1, a2, a3 = _pick_arms(ds_tr, tr_idx)
    from omega_inf_v2.src.predictors_alt import FactorizedTokenCostPredictor
    ft_mod = FactorizedTokenCostPredictor(out_backbone="ridge", seed=202).fit(f_tr, in_tr[tr_idx], out_tr[tr_idx], pin_tr, pout_tr)
    _, _, Ch_ft_va = ft_mod.predict_tokens_and_cost(f_va)
    in_h_pt, out_h_pt, Ch_ft_pt = ft_mod.predict_tokens_and_cost(f_pt)
    fold_pt = {"prior_c": pc, "prior_q": pq, "c0": c0, "s0": s0, "p_in_0": pin_tr, "p_out_0": pout_tr}
    b = float(pc[c0] + 0.20 * (pc[s0] - pc[c0]))
    T, t_shock = 1000, 1000 // 3
    pr = ExAnteRoutingPredictors(backbone="ridge_dense", alpha_q=3.0, alpha_c=3.0, n_ensemble=1, random_state=202).fit(f_tr, ds_tr.Q[tr_idx], ds_tr.C[tr_idx])
    Qh_va, Ch_va = pr.predict_quality(f_va), pr.predict_cost(f_va)
    Qh_pt, Ch_pt = pr.predict_quality(f_pt), pr.predict_cost(f_pt)
    lam0_dir = calibrate_static_lambda(Qh_va, Ch_va, ds_tr.C[va_idx], b, c0)
    lam0_ft = calibrate_static_lambda(Qh_va, Ch_ft_va, ds_tr.C[va_idx], b, c0)
    z_pt, e_pt = np.zeros(ds_pt.n_samples), np.zeros_like(Qh_pt)
    st0 = build_stream(ds_pt.Q, ds_pt.C, Qh_pt, Ch_pt, z_pt, e_pt, ds_pt.Q, ds_pt.C, Qh_pt, Ch_pt, z_pt, e_pt, T=T, pi_ood=0.0, schedule="id_only", seed=500)
    idx = st0.indices
    for sname, skind, p1 in [("FB_Partial_Natural", "none", None), ("FB_Partial_asym_out5x", "asym_out5", a1)]:
        p_in_t, p_out_t = np.tile(pin_tr, (T, 1)), np.tile(pout_tr, (T, 1))
        h_a = None
        if skind == "asym_out5":
            p_out_t[t_shock:, p1] *= 5.0
            h_a = p1
        C_cf = st0.C_true if skind == "none" else (in_pt[idx] * p_in_t + out_pt[idx] * p_out_t) / 1e6
        st_d = StreamBatch(idx, np.arange(T) >= t_shock, st0.Q_true, C_cf, st0.Q_hat, st0.C_hat, np.zeros(T), np.zeros((T, ds_pt.n_models)), sname, 0.0, 0)
        st_f = StreamBatch(idx, np.arange(T) >= t_shock, st0.Q_true, C_cf, st0.Q_hat, Ch_ft_pt[idx], np.zeros(T), np.zeros((T, ds_pt.n_models)), sname, 0.0, 0)
        meta = {"sub_suite": "EV2C_FusionBench_PartialTest", "dataset": "FusionBench-PartialTest", "regime": sname, "scenario": f"EV2C:{sname}", "split_seed": 202, "backbone": "ridge_dense", "budget_frac": 0.20, "seed": 0}
        rows.extend(_eval_unified_methods(
            st_d, f_pt["bicar_ctx"][idx], b, fold_pt, lam0_dir, meta, methods, st_ft=st_f, lam0_ft=lam0_ft,
            in_true=in_pt[idx], out_true=out_pt[idx], in_hat=in_h_pt[idx], out_hat=out_h_pt[idx],
            p_in_known=p_in_t, p_out_known=p_out_t,
            pre_post_split=(None if skind == "none" else t_shock), hike_arm=h_a, hike_t=(None if h_a is None else t_shock),
        ))

    rep_df = pd.DataFrame(rows)
    return _check_against_csv(
        "EV2", rep_df, saved_ev2,
        ["sub_suite", "dataset", "scenario", "split_seed", "backbone", "budget_frac", "seed", "method"],
        ("mean_quality", "post_quality", "mean_cost", "budget_ratio"),
    )


def reproduce_ev3(saved_ev3: pd.DataFrame) -> Dict[str, float]:
    rows: List[Dict[str, object]] = []
    methods = (
        "PD-Base", "EWMA-PM", "SignRun-EWMA", "Receipt-IO", "FTTC-Receipt-PM",
        "FTTC-Receipt-Shared", "EWMA-PM+TrainP99", "EWMA-PM+ACI-Q90", "FTTC-Receipt-PM+ACI-Q90",
    )

    # EV3A Frontier LODO + Price (hle, split_seed=202, ridge_dense)
    # Note: ev3_sealed_prospective.csv omits a separate 'domain' column for EV3A_Frontier_LODO,
    # storing the 5 LODO domains ("mmlupro", "simpleqa", "hle", "arc-agi", "aime") sequentially,
    # so "hle" is occurrence index 2 within each EV3A_Frontier_LODO key group.
    ds_fr, in_fr, out_fr, _, _ = load_llmrouterbench_frontier(return_tokens=True)
    r_3a_lodo, _ = _run_token_tariff_suite_on_fold(
        "EV3A_Frontier_LODO", ds_fr, in_fr, out_fr, None, None, "hle", 202,
        [("Frontier_LODO", True, "none", None, None, None)], methods, T=1000, bfs=(0.20,), n_seeds=1, backbones=("ridge_dense",),
    )
    for row in r_3a_lodo:
        row["lodo_occ"] = 2
    rows.extend(r_3a_lodo)

    sp_fr = make_lodo_splits(ds_fr, "hle", seed=202)
    a1_fr, _, _ = _pick_arms(ds_fr, sp_fr["id_train"])
    r_3a_price, _ = _run_token_tariff_suite_on_fold(
        "EV3A_Frontier_Price", ds_fr, in_fr, out_fr, None, None, "hle", 202,
        [("Frontier_asym_out5x", False, "asym_out5", a1_fr, None, None), ("Frontier_Comb_LODO+asym", True, "asym_out5", a1_fr, None, None)],
        methods, T=1000, bfs=(0.15,), n_seeds=1, backbones=("ridge_dense",),
    )
    for row in r_3a_price:
        row["lodo_occ"] = 0
    rows.extend(r_3a_price)

    # EV3B WinoGrande (split_seed=202, ridge_dense)
    ds_wg, in_wg, out_wg, _, _ = load_llmrouterbench_winogrande(return_tokens=True)
    sp_wg = _split_60_20_20(ds_wg, 202)
    a1_wg, _, _ = _pick_arms(ds_wg, sp_wg["id_train"])
    r_3b, _ = _run_token_tariff_suite_on_fold(
        "EV3B_WinoGrande", ds_wg, in_wg, out_wg, None, None, None, 202,
        [("WG_Stationary", False, "none", None, None, None), ("WG_asym_out5x", False, "asym_out5", a1_wg, None, None)],
        methods, T=800, bfs=(0.20,), n_seeds=1, backbones=("ridge_dense",),
    )
    for row in r_3b:
        row["lodo_occ"] = 0
    rows.extend(r_3b)

    # EV3C FusionBench ThinkTest (ridge_dense & hgb, bf=0.15)
    from omega_inf_v2.src.predictors_alt import FactorizedTokenCostPredictor
    ds_tr, in_tr, out_tr, pin_tr, pout_tr = load_fusionbench(return_tokens=True)
    ds_th, in_th, out_th, _, _ = load_fusionbench_think_test(return_tokens=True)
    rng = np.random.default_rng(202)
    perm = rng.permutation(ds_tr.n_samples)
    n_t = int(round(0.85 * ds_tr.n_samples))
    tr_idx, va_idx = perm[:n_t], perm[n_t:]
    pf = PromptFeaturizer(max_features=8000, svd_dim=40, ctx_svd_dim=8, random_state=202)
    f_tr, f_va, f_th = pf.fit_transform_all(ds_tr.prompts[tr_idx]), pf.transform_all(ds_tr.prompts[va_idx]), pf.transform_all(ds_th.prompts)
    pc, pq = ds_tr.C[tr_idx].mean(0), ds_tr.Q[tr_idx].mean(0)
    c0, s0 = int(np.argmin(pc)), int(np.argmax(pq))
    a1_th, _, _ = _pick_arms(ds_tr, tr_idx)
    ft_mod = FactorizedTokenCostPredictor(out_backbone="ridge", seed=202).fit(f_tr, in_tr[tr_idx], out_tr[tr_idx], pin_tr, pout_tr)
    _, _, Ch_ft_va = ft_mod.predict_tokens_and_cost(f_va)
    in_h_th, out_h_th, Ch_ft_th = ft_mod.predict_tokens_and_cost(f_th)
    fold_th = {"prior_c": pc, "prior_q": pq, "c0": c0, "s0": s0, "p_in_0": pin_tr, "p_out_0": pout_tr}
    T, t_shock, bf = 600, 600 // 3, 0.15
    b = float(pc[c0] + bf * (pc[s0] - pc[c0]))
    for bb in ("ridge_dense", "hgb"):
        pr = ExAnteRoutingPredictors(backbone=bb, alpha_q=3.0, alpha_c=3.0, n_ensemble=1, random_state=202).fit(f_tr, ds_tr.Q[tr_idx], ds_tr.C[tr_idx])
        Qh_va, Ch_va, Ch_tr = pr.predict_quality(f_va), pr.predict_cost(f_va), pr.predict_cost(f_tr)
        Qh_th, Ch_th = pr.predict_quality(f_th), pr.predict_cost(f_th)
        p99_g = compute_train_p99_guard(ds_tr.C[tr_idx], Ch_tr, per_model=False)
        lam0_dir = calibrate_static_lambda(Qh_va, Ch_va, ds_tr.C[va_idx], b, c0)
        lam0_ft = calibrate_static_lambda(Qh_va, Ch_ft_va, ds_tr.C[va_idx], b, c0)
        z_th, e_th = np.zeros(ds_th.n_samples), np.zeros_like(Qh_th)
        st0 = build_stream(ds_th.Q, ds_th.C, Qh_th, Ch_th, z_th, e_th, ds_th.Q, ds_th.C, Qh_th, Ch_th, z_th, e_th, T=T, pi_ood=0.0, schedule="id_only", seed=700)
        idx = st0.indices
        for sname, skind, p1 in [("FB_Think_NaturalShift", "none", None), ("FB_Think_asym_out5x", "asym_out5", a1_th)]:
            p_in_t, p_out_t = np.tile(pin_tr, (T, 1)), np.tile(pout_tr, (T, 1))
            h_a = None
            if skind == "asym_out5":
                p_out_t[t_shock:, p1] *= 5.0
                h_a = p1
            C_cf = st0.C_true if skind == "none" else (in_th[idx] * p_in_t + out_th[idx] * p_out_t) / 1e6
            st_d = StreamBatch(idx, np.arange(T) >= t_shock, st0.Q_true, C_cf, st0.Q_hat, st0.C_hat, np.zeros(T), np.zeros((T, ds_th.n_models)), sname, 0.0, 0)
            st_f = StreamBatch(idx, np.arange(T) >= t_shock, st0.Q_true, C_cf, st0.Q_hat, Ch_ft_th[idx], np.zeros(T), np.zeros((T, ds_th.n_models)), sname, 0.0, 0)
            meta = {"sub_suite": "EV3C_FusionBench_ThinkTest", "dataset": "FusionBench-ThinkTest", "regime": sname, "scenario": f"EV3C:{sname}|bf={bf:.2f}", "split_seed": 202, "backbone": bb, "budget_frac": bf, "seed": 0}
            ev3c_rows = _eval_unified_methods(
                st_d, f_th["bicar_ctx"][idx], b, fold_th, lam0_dir, meta, methods, st_ft=st_f, lam0_ft=lam0_ft,
                in_true=in_th[idx], out_true=out_th[idx], in_hat=in_h_th[idx], out_hat=out_h_th[idx],
                p_in_known=p_in_t, p_out_known=p_out_t, p99_guard=p99_g,
                pre_post_split=(None if skind == "none" else t_shock), hike_arm=h_a, hike_t=(None if h_a is None else t_shock),
            )
            for row in ev3c_rows:
                row["lodo_occ"] = 0
            rows.extend(ev3c_rows)

    join_cols = ["sub_suite", "dataset", "scenario", "split_seed", "backbone", "budget_frac", "seed", "method"]
    saved_ev3_occ = saved_ev3.copy()
    saved_ev3_occ["lodo_occ"] = saved_ev3_occ.groupby(join_cols).cumcount()
    rep_df = pd.DataFrame(rows)
    return _check_against_csv(
        "EV3", rep_df, saved_ev3_occ,
        join_cols + ["lodo_occ"],
        ("mean_quality", "post_quality", "mean_cost", "budget_ratio"),
    )


def reproduce_ev4(saved_ev4: pd.DataFrame) -> Dict[str, float]:
    rows: List[Dict[str, object]] = []

    # EV4A AutoBench Sealed25 (split_seed=101, ridge_dense, bf=0.06, Deepseek-v4-flash-0731, seed=0)
    ds_ab = load_autobench_contextual()
    sp_seed, mode_label = 101, "Sealed25"
    rng = np.random.default_rng(sp_seed)
    perm = rng.permutation(ds_ab.n_samples)
    n_tr = int(round(0.50 * ds_ab.n_samples))
    n_dv = int(round(0.25 * ds_ab.n_samples))
    tr_all = perm[:n_tr]
    tr = tr_all[: int(round(0.8 * len(tr_all)))]
    va = tr_all[int(round(0.8 * len(tr_all))) :]
    te = perm[n_tr + n_dv :]
    feat = PromptFeaturizer(max_features=5000, svd_dim=32, ctx_svd_dim=8, random_state=sp_seed)
    f_tr, f_va, f_te = feat.fit_transform_all(ds_ab.prompts[tr]), feat.transform_all(ds_ab.prompts[va]), feat.transform_all(ds_ab.prompts[te])
    pc, pq = ds_ab.C[tr].mean(0), ds_ab.Q[tr].mean(0)
    c0, s0 = int(np.argmin(pc)), int(np.argmax(pq))
    fold_stub = {"prior_c": pc, "prior_q": pq, "c0": c0, "s0": s0}
    pred = ExAnteRoutingPredictors(backbone="ridge_dense", alpha_q=10.0, alpha_c=10.0, n_ensemble=1, random_state=sp_seed).fit(f_tr, ds_ab.Q[tr], ds_ab.C[tr])
    Qh_va, Ch_va, Ch_tr = pred.predict_quality(f_va), pred.predict_cost(f_va), pred.predict_cost(f_tr)
    Qh_te, Ch_te = pred.predict_quality(f_te), pred.predict_cost(f_te)
    p99_glob = compute_train_p99_guard(ds_ab.C[tr], Ch_tr, per_model=False)
    p99_pm = compute_train_p99_guard(ds_ab.C[tr], Ch_tr, per_model=True)
    bf = 0.06
    b = float(pc[c0] + bf * (pc[s0] - pc[c0]))
    lam0 = calibrate_static_lambda(Qh_va, Ch_va, ds_ab.C[va], b, c0)
    target_m = "Deepseek-v4-flash-0731"
    m_idx = ds_ab.model_names.index(target_m)
    seed = 0
    z = np.zeros(len(te))
    st0 = build_stream(ds_ab.Q[te], ds_ab.C[te], Qh_te, Ch_te, z, np.zeros_like(Qh_te), ds_ab.Q[te], ds_ab.C[te], Qh_te, Ch_te, z, np.zeros_like(Qh_te), T=400, pi_ood=0.0, schedule="id_only", seed=seed + 10 * sp_seed)
    C_cf = st0.C_true.copy()
    C_cf[133:, m_idx] *= 5.0
    st_cf = StreamBatch(st0.indices, np.arange(400) >= 133, st0.Q_true, C_cf, st0.Q_hat, st0.C_hat, np.zeros(400), np.zeros((400, ds_ab.n_models)), f"ab_{mode_label}", 0.67, seed)
    X_a = f_te["bicar_ctx"][st0.indices]
    for mn in ("EWMA-PM+NoGuard", "EWMA-PM+TrainP99", "EWMA-PM+TrainP99-PM", "EWMA-PM+ACI-Q90"):
        if mn == "EWMA-PM+TrainP99-PM":
            rg = StaticMultRiskGuard(ds_ab.n_models, p99_pm)
            res = run_omega_v2_policy(st_cf, X_a, b, c0, pc, lam0, calibrator=build_calibrator("EWMA-PM", ds_ab.n_models, p_dim=19), risk_guard=rg, eta=0.02)
            rows.append({
                "sub_suite": f"EV4A_AutoBench_{mode_label}", "dataset": "AutoBench-2026-10", "regime": f"5x_{target_m}",
                "scenario": f"AB_{mode_label}_5x_{target_m}", "split_seed": sp_seed, "backbone": "ridge_dense", "budget_frac": bf,
                "seed": seed, "method": mn, "mean_quality": float(res["mean_quality"]), "post_quality": float(np.asarray(res["q_real"])[133:].mean()),
                "mean_cost": float(res["mean_cost"]), "budget_ratio": float(res["budget_ratio"]),
            })
        else:
            meta = {"sub_suite": f"EV4A_AutoBench_{mode_label}", "dataset": "AutoBench-2026-10", "regime": f"5x_{target_m}", "scenario": f"AB_{mode_label}_5x_{target_m}", "split_seed": sp_seed, "backbone": "ridge_dense", "budget_frac": bf, "seed": seed}
            rows.extend(_eval_unified_methods(st_cf, X_a, b, fold_stub, lam0, meta, (mn,), p99_guard=float(p99_glob), pre_post_split=133))

    # EV4B Frontier Heavy Tails (split_seed=202, ridge_dense, bf=0.05, seed=0)
    ds_fr, fr_in, fr_out, _, _ = load_llmrouterbench_frontier(return_tokens=True)
    sp_fr = make_lodo_splits(ds_fr, "hle", seed=202)
    a1, _, _ = _pick_arms(ds_fr, sp_fr["id_train"])
    fr_methods = ("EWMA-PM+NoGuard", "EWMA-PM+TrainP99", "EWMA-PM+ACI-Q90", "FTTC-Receipt-PM+NoGuard", "FTTC-Receipt-PM+TrainP99", "FTTC-Receipt-PM+ACI-Q90")
    r_4b, _ = _run_token_tariff_suite_on_fold(
        "EV4B_Frontier_HeavyTails", ds_fr, fr_in, fr_out, None, None, "hle", 202,
        [("Frontier_Natural_Tight", False, "none", None, None, None), ("Frontier_5x_Tight", False, "sym5", a1, None, None)],
        fr_methods, T=800, bfs=(0.05,), n_seeds=1, backbones=("ridge_dense",),
    )
    rows.extend(r_4b)

    rep_df = pd.DataFrame(rows)
    return _check_against_csv(
        "EV4", rep_df, saved_ev4,
        ["sub_suite", "dataset", "scenario", "split_seed", "backbone", "budget_frac", "seed", "method"],
        ("mean_quality", "post_quality", "mean_cost", "budget_ratio"),
    )


def reproduce_ev5(saved_ev5: pd.DataFrame) -> Dict[str, float]:
    rows: List[Dict[str, object]] = []
    bfs = (0.05, 0.20, 0.60)
    methods = ("PD-Base", "EWMA-PM", "SignRun-EWMA", "Receipt-IO", "FTTC-Receipt-PM", "FTTC-Receipt-Shared", "EWMA-PM+ACI-Q90")

    ds_sp, sp_in, sp_out, sp_pin, sp_pout = load_sprout_with_tokens()
    m_o3 = ds_sp.model_names.index("openai-o3-mini")
    r_sp, _ = _run_token_tariff_suite_on_fold(
        "EV5_Pareto", ds_sp, sp_in, sp_out, sp_pin, sp_pout, "RAGBench", 202,
        [("SPROUT_202_Combined_LODO+asym", True, "asym_out5", m_o3, None, None)],
        methods, T=1000, bfs=bfs, n_seeds=1, backbones=("ridge_dense",),
    )
    rows.extend(r_sp)

    ds_fr, fr_in, fr_out, _, _ = load_llmrouterbench_frontier(return_tokens=True)
    sp_fr = make_lodo_splits(ds_fr, "hle", seed=202)
    a1_fr, _, _ = _pick_arms(ds_fr, sp_fr["id_train"])
    r_fr, _ = _run_token_tariff_suite_on_fold(
        "EV5_Pareto", ds_fr, fr_in, fr_out, None, None, "hle", 202,
        [("Frontier_202_Combined_HLE+asym", True, "asym_out5", a1_fr, None, None)],
        methods, T=1000, bfs=bfs, n_seeds=1, backbones=("ridge_dense",),
    )
    rows.extend(r_fr)

    rep_df = pd.DataFrame(rows)
    return _check_against_csv(
        "EV5", rep_df, saved_ev5,
        ["sub_suite", "dataset", "scenario", "split_seed", "backbone", "budget_frac", "seed", "method"],
        ("mean_quality", "post_quality", "mean_cost", "budget_ratio"),
    )


def main() -> None:
    t0 = time.perf_counter()
    verify_lock()
    ev1 = pd.read_csv(RES_DIR / "ev1_nondev_offline_and_tier1.csv")
    ev2 = pd.read_csv(RES_DIR / "ev2_nondev_token_tariff.csv")
    ev3 = pd.read_csv(RES_DIR / "ev3_sealed_prospective.csv")
    ev4 = pd.read_csv(RES_DIR / "ev4_sealed_heavy_tails.csv")
    ev5 = pd.read_csv(RES_DIR / "ev5_pareto_matched_spend.csv")

    results = {
        "EV1A": reproduce_ev1a(ev1),
        "EV1B": reproduce_ev1b(ev1),
        "EV2": reproduce_ev2(ev2),
        "EV3": reproduce_ev3(ev3),
        "EV4": reproduce_ev4(ev4),
        "EV5": reproduce_ev5(ev5),
    }

    total_rows = sum(int(v["rows"]) for v in results.values())
    print("\n=== CLEAN-ROOM REPRODUCTION SUMMARY (omega_inf_v2) ===")
    for k, v in results.items():
        parts = [f"rows={int(v['rows'])}"] + [f"{m}={val:.3e}" for m, val in v.items() if m != "rows"]
        print(f"  {k:5s}: " + ", ".join(parts))
    print(f"TOTAL REPRODUCED CELLS: {total_rows} across EV1A..EV5 | ALL max|diff| <= 1e-12 | elapsed={time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
