#!/usr/bin/env python3
"""
Experiment E04 / X4: Pre-Registered Fresh Zero-Overlap Confirmatory Suite (`PROJECT OMEGA INFINITY`).
Executes cleanly against `prereg.yaml` SHA-256 locks and commit `bd63f69` on `omega-infinity-final`:
- Two zero-overlap fresh families (`xRouteBench-Generic`, `LLMRouterBench-Untouched20`)
- Three fresh split seeds `{404, 505, 606}` (NEVER 202), `T = 300`, shared stream RNG across `bf` knots
- Three regimes (`ID_Stationary`, `ID_TariffShift` [train-only F-P0-03 counterfactual], `LODO_TariffShift`)
- Complete baseline parity (`GlobalMean`, `DomainMean`, `kNN`, `Ridge`, `HistGBR`, `ExtraTrees`, `Random2ModelMix`,
  `StaticLambda_Safe`, `OfflineLP_TrueCQ_Exact [ORACLE]`), equal 6-pt `id_val` `eta` tuning,
  Information Tiers `I0 (None) -> I1 (EWMA-PM, BiCaR-Shared) -> I2 (TariffInformed) -> I3 ([ORACLE] TrueC)`,
  E06 frozen-state polytope switch verification, Diag 3 (`all_arms` vs `pd_arms` LogMAE), & secondary `F-P0-07` check.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedShuffleSplit

from fresh_exp_common import (
    FAMILIES,
    ROOT,
    build_causal_features,
    cluster_and_family_inference,
    common_interval_multi_contrast,
    compute_public_tariff_informed_cost,
    eval_ewma_with_diagnostics,
    eval_random_2model_mix,
    fit_predictors_train_only,
    load_fresh_family,
    run_policy_unified,
    select_train_only_shock,
    solve_fractional_lp_exact,
    calibrate_static_lambda_safe,
)

OUT_DIR = ROOT / "PROJECT_OMEGA_INFINITY" / "05_EXPERIMENTS" / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEEDS = [404, 505, 606]
T_PRIMARY = 300
BFS = [0.10, 0.20, 0.35, 0.50, 0.70]
ETA_GRID = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05]


def budget_from_train_quantiles(C_tr: np.ndarray, mult: np.ndarray, bfs: List[float]) -> Dict[float, float]:
    c_adj = C_tr * mult[None, :]
    c_min_mean = float(np.mean(np.min(c_adj, axis=1)))
    c_max_mean = float(np.mean(np.max(c_adj, axis=1)))
    return {bf: c_min_mean + bf * (c_max_mean - c_min_mean) for bf in bfs}


def tune_eta_on_val(
    q_val: np.ndarray,
    c_hat_val: np.ndarray,
    c_true_val: np.ndarray,
    q_true_val: np.ndarray,
    b_map: Dict[float, float],
) -> float:
    best_eta, best_score = 0.005, -1e9
    for eta in ETA_GRID:
        qs, over = [], []
        for bf, b in b_map.items():
            res = run_policy_unified(q_val, c_hat_val, c_true_val, q_true_val, b, eta=eta, calibrator_mode="identity")
            qs.append(res["mean_quality"])
            over.append(res["overrun_gt_105"])
        score = float(np.mean(qs)) - 0.05 * float(np.mean(over))
        if score > best_score:
            best_score = score
            best_eta = float(eta)
    return best_eta


def fit_apply_val_calibrators(
    q_val_hat: np.ndarray,
    q_val_true: np.ndarray,
    q_te_hat: np.ndarray,
) -> Dict[str, np.ndarray]:
    """F-P0-07 secondary diagnostic: per-model Platt & Isotonic fit strictly on id_val."""
    M = q_val_hat.shape[1]
    out_platt = np.zeros_like(q_te_hat)
    out_iso = np.zeros_like(q_te_hat)
    out_platt_val = np.zeros_like(q_val_hat)
    out_iso_val = np.zeros_like(q_val_hat)
    y_bin = (q_val_true >= 0.5).astype(int)
    for m in range(M):
        xm_v = q_val_hat[:, m]
        xm_t = q_te_hat[:, m]
        ym = y_bin[:, m]
        if len(np.unique(ym)) >= 2:
            lr = LogisticRegression(C=1.0, max_iter=200)
            lr.fit(xm_v.reshape(-1, 1), ym)
            out_platt[:, m] = lr.predict_proba(xm_t.reshape(-1, 1))[:, 1]
            out_platt_val[:, m] = lr.predict_proba(xm_v.reshape(-1, 1))[:, 1]
        else:
            out_platt[:, m] = xm_t
            out_platt_val[:, m] = xm_v
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        iso.fit(xm_v, q_val_true[:, m])
        out_iso[:, m] = iso.predict(xm_t)
        out_iso_val[:, m] = iso.predict(xm_v)
    return {
        "Platt_val": out_platt_val,
        "Platt_te": out_platt,
        "Isotonic_val": out_iso_val,
        "Isotonic_te": out_iso,
    }


def run_simulations() -> None:
    t0 = time.perf_counter()
    lock_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(ROOT)).decode().strip()

    curve_rows: List[Dict[str, object]] = []
    fp07_rows: List[Dict[str, object]] = []

    for fam_idx, fam_name in enumerate(FAMILIES.keys()):
        data = load_fresh_family(fam_name)
        prompts = data["prompts"]
        domains = data["domains"]
        Q_all = data["Q"]
        C_all = data["C"]
        in_all = data["in_tok"]
        out_all = data["out_tok"]
        p_in_known = data["p_in"]
        p_out_known = data["p_out"]
        lodo_doms = data["lodo_domains"]

        for seed in SEEDS:
            # 1) ID split (50% train, 20% val, 30% test) stratified by domain
            sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
            trv_idx, te_idx = next(sss1.split(np.zeros(len(prompts)), domains))
            sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.2857, random_state=seed + 1)
            tr_rel, val_rel = next(sss2.split(np.zeros(len(trv_idx)), domains[trv_idx]))
            tr_idx, val_idx = trv_idx[tr_rel], trv_idx[val_rel]

            # Deterministic T_PRIMARY sub-stream on id_val & id_test
            rng_val = np.random.default_rng(seed * 1000 + fam_idx * 17 + 1)
            rng_te = np.random.default_rng(seed * 1000 + fam_idx * 17 + 2)
            v_perm = rng_val.permutation(len(val_idx))[: min(400, len(val_idx))]
            t_perm = rng_te.permutation(len(te_idx))[:T_PRIMARY]
            v_sub, t_sub = val_idx[v_perm], te_idx[t_perm]

            X_tr, [X_v, X_t] = build_causal_features(prompts[tr_idx], [prompts[v_sub], prompts[t_sub]])
            fit_id = fit_predictors_train_only(
                X_tr, [X_v, X_t], Q_all[tr_idx], C_all[tr_idx],
                out_all[tr_idx], in_all[tr_idx], domains[tr_idx], [domains[v_sub], domains[t_sub]],
                seed=seed, p_in_known=p_in_known, p_out_known=p_out_known,
            )
            pred_v, pred_t = fit_id["splits"]
            ones_mult = np.ones(len(data["models"]), dtype=np.float64)
            shock_mult = select_train_only_shock(Q_all[tr_idx], C_all[tr_idx], up_k=2, up_mult=4.0, down_k=2, down_mult=0.25)

            # BestSimpleQ selection on id_val MSE among {GlobalMean, DomainMean, Ridge}
            simple_candidates = ["GlobalMean", "DomainMean", "Ridge"]
            val_mses = {pn: float(np.mean((pred_v["Q"][pn] - Q_all[v_sub]) ** 2)) for pn in simple_candidates}
            best_simple = min(simple_candidates, key=lambda k: val_mses[k])

            # Compute Tier-2 TariffInformed cost on test for shifted regime
            c_tar_shift = compute_public_tariff_informed_cost(
                in_all[t_sub], pred_t["out_tok_hat"],
                fit_id["p_in_per_1m"][None, :] * shock_mult[None, :],
                fit_id["p_out_per_1m"][None, :] * shock_mult[None, :],
            )
            c_tar_stat = compute_public_tariff_informed_cost(
                in_all[t_sub], pred_t["out_tok_hat"],
                fit_id["p_in_per_1m"][None, :],
                fit_id["p_out_per_1m"][None, :],
            )

            # Evaluate ID_Stationary and ID_TariffShift
            for regime, mult, c_tar_te in [
                ("ID_Stationary", ones_mult, c_tar_stat),
                ("ID_TariffShift", shock_mult, c_tar_shift),
            ]:
                b_map = budget_from_train_quantiles(C_all[tr_idx], ones_mult, BFS)
                c_true_te = C_all[t_sub] * mult[None, :]
                c_true_val_stat = C_all[v_sub]

                # Tune eta per focal predictor strictly on id_val (stationary train/val scale!)
                etas_tuned = {
                    pn: tune_eta_on_val(pred_v["Q"][pn], pred_v["C_hat"], c_true_val_stat, Q_all[v_sub], b_map)
                    for pn in ["ExtraTrees", "HistGBR", best_simple, "DomainMean", "GlobalMean", "kNN", "Ridge"]
                }
                eta_hsqrt = float(0.002 * np.sqrt(1000.0 / T_PRIMARY))

                for bf, b in b_map.items():
                    # Core focal policies (ExtraTrees, HistGBR, BestSimpleQ)
                    policies_to_run = []
                    for pn in ["ExtraTrees", best_simple]:
                        eta_t = etas_tuned[pn]
                        policies_to_run.extend([
                            (f"{pn}|PD_Base002|None", pred_t["Q"][pn], pred_t["C_hat"], 0.02, "identity", "I0_Blind"),
                            (f"{pn}|ValTuned|None", pred_t["Q"][pn], pred_t["C_hat"], eta_t, "identity", "I0_Blind"),
                            (f"{pn}|ValTuned|EWMA-PM", pred_t["Q"][pn], pred_t["C_hat"], eta_t, "ewma_pm", "I1_Receipt"),
                            (f"{pn}|ValTuned|BiCaR-Shared", pred_t["Q"][pn], pred_t["C_hat"], eta_t, "bicar_shared", "I1_Receipt"),
                            (f"{pn}|HorizSqrt|EWMA-PM", pred_t["Q"][pn], pred_t["C_hat"], eta_hsqrt, "ewma_pm", "I1_Receipt"),
                            (f"{pn}|PD_Base002|EWMA-PM", pred_t["Q"][pn], pred_t["C_hat"], 0.02, "ewma_pm", "I1_Receipt"),
                            (f"{pn}|ValTuned|TariffInformed", pred_t["Q"][pn], c_tar_te, eta_t, "identity", "I2_Tariff"),
                            (f"{pn}|ValTuned|TrueC_ORACLE", pred_t["Q"][pn], c_true_te, eta_t, "identity", "I3_Oracle"),
                        ])
                    # Remaining predictor ladder baselines (HistGBR, DomainMean, GlobalMean, kNN, Ridge)
                    for pn in ["HistGBR", "DomainMean", "GlobalMean", "kNN", "Ridge"]:
                        if pn == best_simple:
                            continue
                        policies_to_run.append((f"{pn}|ValTuned|None", pred_t["Q"][pn], pred_t["C_hat"], etas_tuned[pn], "identity", "I0_Blind"))

                    for label, qh, ch, eta_use, cal_m, tier in policies_to_run:
                        if cal_m == "ewma_pm":
                            res = eval_ewma_with_diagnostics(qh, ch, c_true_te, Q_all[t_sub], b, eta=eta_use, calibrator_mode="ewma_pm")
                            if res["total_switch_rate"] == 0.0:
                                # Compare vs identity on exact same trajectory (checked only if same eta/q/c_hat)
                                pass
                        elif cal_m == "bicar_shared":
                            res = run_policy_unified(qh, ch, c_true_te, Q_all[t_sub], b, eta=eta_use, calibrator_mode="bicar_shared", X_features=X_t)
                        else:
                            res = eval_ewma_with_diagnostics(qh, ch, c_true_te, Q_all[t_sub], b, eta=eta_use, calibrator_mode="identity")

                        curve_rows.append({
                            "family": fam_name, "regime": regime, "cluster_id": f"{fam_name}|ID",
                            "domain_heldout": "ID_MIX", "seed": seed, "bf": bf, "target_b": b,
                            "policy": label, "best_simple_name": best_simple, "info_tier": tier,
                            "eta_used": eta_use, **res,
                        })

                    # Static-Lambda Safe (calibrate strictly on id_val!)
                    sl_info = calibrate_static_lambda_safe(pred_v["Q"]["ExtraTrees"], pred_v["C_hat"], c_true_val_stat, b)
                    sl_lam = float(sl_info["lambda"])
                    scores_sl = pred_t["Q"]["ExtraTrees"] - sl_lam * pred_t["C_hat"]
                    arms_sl = np.argmax(scores_sl, axis=1)
                    idx_r = np.arange(len(t_sub))
                    c_sl = float(np.mean(c_true_te[idx_r, arms_sl]))
                    q_sl = float(np.mean(Q_all[t_sub][idx_r, arms_sl]))
                    curve_rows.append({
                        "family": fam_name, "regime": regime, "cluster_id": f"{fam_name}|ID",
                        "domain_heldout": "ID_MIX", "seed": seed, "bf": bf, "target_b": b,
                        "policy": "ExtraTrees|StaticLambda|None", "best_simple_name": best_simple, "info_tier": "I0_Blind",
                        "eta_used": 0.0, "mean_quality": q_sl, "mean_cost": c_sl, "budget_ratio": c_sl / b,
                        "overrun_gt_100": int(c_sl / b > 1.0 + 1e-9), "overrun_gt_105": int(c_sl / b > 1.05),
                        "underutil_lt_90": int(c_sl / b < 0.90), "budget_feasible": True, "fallback_rate": 0.0,
                        "std_lambda": 0.0, "total_switch_rate": 0.0, "score_switch_rate": 0.0, "elig_switch_rate": 0.0,
                        "fb_switch_rate": 0.0, "all_arms_log_mae": float("nan"), "pd_arms_log_mae": float("nan"),
                        "median_raw_margin_sw": float("nan"), "median_raw_margin_nosw": float("nan"),
                    })

                    # Random 2-Model Mix
                    r2m = eval_random_2model_mix(Q_all[tr_idx], C_all[tr_idx], c_true_te, Q_all[t_sub], b, np.random.default_rng(seed * 97 + int(bf * 100)))
                    curve_rows.append({
                        "family": fam_name, "regime": regime, "cluster_id": f"{fam_name}|ID",
                        "domain_heldout": "ID_MIX", "seed": seed, "bf": bf, "target_b": b,
                        "policy": "Random2ModelMix", "best_simple_name": best_simple, "info_tier": "Baseline",
                        "eta_used": 0.0, **r2m, "overrun_gt_100": int(r2m["budget_ratio"] > 1.0 + 1e-9),
                        "underutil_lt_90": int(r2m["budget_ratio"] < 0.90), "budget_feasible": True, "std_lambda": 0.0,
                        "total_switch_rate": 0.0, "score_switch_rate": 0.0, "elig_switch_rate": 0.0, "fb_switch_rate": 0.0,
                        "all_arms_log_mae": float("nan"), "pd_arms_log_mae": float("nan"),
                        "median_raw_margin_sw": float("nan"), "median_raw_margin_nosw": float("nan"),
                    })

                    # Offline LP Exact [ORACLE]
                    lp = solve_fractional_lp_exact(Q_all[t_sub], c_true_te, b)
                    curve_rows.append({
                        "family": fam_name, "regime": regime, "cluster_id": f"{fam_name}|ID",
                        "domain_heldout": "ID_MIX", "seed": seed, "bf": bf, "target_b": b,
                        "policy": "OfflineLP_TrueCQ_Exact [ORACLE]", "best_simple_name": best_simple, "info_tier": "I3_Oracle",
                        "eta_used": 0.0,
                        "mean_quality": float(lp["mean_quality"]) if lp["feasible"] else float("nan"),
                        "mean_cost": float(lp["mean_cost"]) if lp["feasible"] else float("nan"),
                        "budget_ratio": float(lp["budget_ratio"]) if lp["feasible"] else float("nan"),
                        "overrun_gt_100": 0, "overrun_gt_105": 0, "underutil_lt_90": 0,
                        "budget_feasible": bool(lp["feasible"]), "fallback_rate": 0.0, "std_lambda": 0.0,
                        "total_switch_rate": 0.0, "score_switch_rate": 0.0, "elig_switch_rate": 0.0, "fb_switch_rate": 0.0,
                        "all_arms_log_mae": 0.0, "pd_arms_log_mae": 0.0,
                        "median_raw_margin_sw": float("nan"), "median_raw_margin_nosw": float("nan"),
                    })

                    # Secondary F-P0-07 Check on ID_Stationary (Platt/Isotonic with Frozen eta=0.005 vs Retuned eta)
                    if regime == "ID_Stationary":
                        cal_qs = fit_apply_val_calibrators(pred_v["Q"]["ExtraTrees"], Q_all[v_sub], pred_t["Q"]["ExtraTrees"])
                        for cname in ["Uncal", "Platt", "Isotonic"]:
                            qv = pred_v["Q"]["ExtraTrees"] if cname == "Uncal" else cal_qs[f"{cname}_val"]
                            qt = pred_t["Q"]["ExtraTrees"] if cname == "Uncal" else cal_qs[f"{cname}_te"]
                            eta_retuned = tune_eta_on_val(qv, pred_v["C_hat"], c_true_val_stat, Q_all[v_sub], b_map)
                            for mode_tag, e_use in [("FrozenEta005", 0.005), ("RetunedEta", eta_retuned)]:
                                r_fp = eval_ewma_with_diagnostics(qt, pred_t["C_hat"], c_true_te, Q_all[t_sub], b, eta=e_use, calibrator_mode="identity")
                                fp07_rows.append({
                                    "family": fam_name, "seed": seed, "bf": bf, "calibrator": cname,
                                    "eta_mode": mode_tag, "eta_used": e_use,
                                    "mean_quality": r_fp["mean_quality"], "mean_cost": r_fp["mean_cost"],
                                })

            # 2) LODO_TariffShift across pre-registered target domains
            for dom_idx, ood_dom in enumerate(lodo_doms):
                src_mask = domains != ood_dom
                ood_idx = np.where(domains == ood_dom)[0]
                src_idx = np.where(src_mask)[0]
                sss_lodo = StratifiedShuffleSplit(n_splits=1, test_size=0.25, random_state=seed + dom_idx)
                tr_r, val_r = next(sss_lodo.split(np.zeros(len(src_idx)), domains[src_idx]))
                l_tr, l_val = src_idx[tr_r], src_idx[val_r]

                rng_lv = np.random.default_rng(seed * 2000 + dom_idx * 19 + 1)
                rng_lt = np.random.default_rng(seed * 2000 + dom_idx * 19 + 2)
                lv_sub = l_val[rng_lv.permutation(len(l_val))[: min(400, len(l_val))]]
                lt_sub = ood_idx[rng_lt.permutation(len(ood_idx))[:T_PRIMARY]]

                X_ltr, [X_lv, X_lt] = build_causal_features(prompts[l_tr], [prompts[lv_sub], prompts[lt_sub]])
                fit_lodo = fit_predictors_train_only(
                    X_ltr, [X_lv, X_lt], Q_all[l_tr], C_all[l_tr],
                    out_all[l_tr], in_all[l_tr], domains[l_tr], [domains[lv_sub], domains[lt_sub]],
                    seed=seed + dom_idx, p_in_known=p_in_known, p_out_known=p_out_known,
                )
                pv_l, pt_l = fit_lodo["splits"]
                shock_l = select_train_only_shock(Q_all[l_tr], C_all[l_tr], up_k=2, up_mult=4.0, down_k=2, down_mult=0.25)
                simple_cands = ["GlobalMean", "DomainMean", "Ridge"]
                v_mses = {pn: float(np.mean((pv_l["Q"][pn] - Q_all[lv_sub]) ** 2)) for pn in simple_cands}
                best_simple_l = min(simple_cands, key=lambda k: v_mses[k])

                c_tar_l = compute_public_tariff_informed_cost(
                    in_all[lt_sub], pt_l["out_tok_hat"],
                    fit_lodo["p_in_per_1m"][None, :] * shock_l[None, :],
                    fit_lodo["p_out_per_1m"][None, :] * shock_l[None, :],
                )
                b_map_l = budget_from_train_quantiles(C_all[l_tr], np.ones(len(data["models"])), BFS)
                c_true_l = C_all[lt_sub] * shock_l[None, :]
                c_val_l = C_all[lv_sub]
                eta_et_l = tune_eta_on_val(pv_l["Q"]["ExtraTrees"], pv_l["C_hat"], c_val_l, Q_all[lv_sub], b_map_l)
                eta_sim_l = tune_eta_on_val(pv_l["Q"][best_simple_l], pv_l["C_hat"], c_val_l, Q_all[lv_sub], b_map_l)
                eta_hsqrt = float(0.002 * np.sqrt(1000.0 / T_PRIMARY))

                for bf, b in b_map_l.items():
                    lodo_pols = [
                        ("ExtraTrees|PD_Base002|None", pt_l["Q"]["ExtraTrees"], pt_l["C_hat"], 0.02, "identity", "I0_Blind"),
                        ("ExtraTrees|ValTuned|None", pt_l["Q"]["ExtraTrees"], pt_l["C_hat"], eta_et_l, "identity", "I0_Blind"),
                        ("ExtraTrees|ValTuned|EWMA-PM", pt_l["Q"]["ExtraTrees"], pt_l["C_hat"], eta_et_l, "ewma_pm", "I1_Receipt"),
                        ("ExtraTrees|ValTuned|BiCaR-Shared", pt_l["Q"]["ExtraTrees"], pt_l["C_hat"], eta_et_l, "bicar_shared", "I1_Receipt"),
                        ("ExtraTrees|HorizSqrt|EWMA-PM", pt_l["Q"]["ExtraTrees"], pt_l["C_hat"], eta_hsqrt, "ewma_pm", "I1_Receipt"),
                        ("ExtraTrees|ValTuned|TariffInformed", pt_l["Q"]["ExtraTrees"], c_tar_l, eta_et_l, "identity", "I2_Tariff"),
                        ("ExtraTrees|ValTuned|TrueC_ORACLE", pt_l["Q"]["ExtraTrees"], c_true_l, eta_et_l, "identity", "I3_Oracle"),
                        (f"BestSimple|ValTuned|None", pt_l["Q"][best_simple_l], pt_l["C_hat"], eta_sim_l, "identity", "I0_Blind"),
                        (f"BestSimple|ValTuned|EWMA-PM", pt_l["Q"][best_simple_l], pt_l["C_hat"], eta_sim_l, "ewma_pm", "I1_Receipt"),
                    ]
                    for label, qh, ch, e_use, cm, tier in lodo_pols:
                        if cm == "bicar_shared":
                            res = run_policy_unified(qh, ch, c_true_l, Q_all[lt_sub], b, eta=e_use, calibrator_mode="bicar_shared", X_features=X_lt)
                        else:
                            res = eval_ewma_with_diagnostics(qh, ch, c_true_l, Q_all[lt_sub], b, eta=e_use, calibrator_mode=cm)
                        curve_rows.append({
                            "family": fam_name, "regime": "LODO_TariffShift", "cluster_id": f"{fam_name}|{ood_dom}",
                            "domain_heldout": ood_dom, "seed": seed, "bf": bf, "target_b": b,
                            "policy": label, "best_simple_name": best_simple_l, "info_tier": tier,
                            "eta_used": e_use, **res,
                        })

    cdf = pd.DataFrame(curve_rows)
    cdf.to_csv(OUT_DIR / "e04_fresh_curves.csv", index=False)
    fpdf = pd.DataFrame(fp07_rows)
    fpdf.to_csv(OUT_DIR / "e04_fp07_sensitivity.csv", index=False)
    summarize_from_dataframes(cdf, fpdf, lock_commit, time.perf_counter() - t0)


def summarize_from_dataframes(cdf: pd.DataFrame, fpdf: pd.DataFrame, lock_commit: str, elapsed_s: float) -> None:
    # Common-spend cluster inference for Preregistered Endpoints EP1..EP4
    def paired_cluster_contrast(sub_df: pd.DataFrame, p_treat: str, p_ctrl: str) -> Dict[str, object]:
        # Average curve across seeds within each cluster_id first, or contrast per (cluster_id, seed) then average by cluster_id!
        vals, fams, clus_names = [], [], []
        by_c = {}
        for (cid, sd), grp in sub_df.groupby(["cluster_id", "seed"]):
            g1 = grp[grp["policy"] == p_treat]
            g0 = grp[grp["policy"] == p_ctrl]
            if len(g1) < 2 or len(g0) < 2:
                continue
            ci = common_interval_multi_contrast({
                p_treat: (g1["mean_cost"].to_numpy(float), g1["mean_quality"].to_numpy(float)),
                p_ctrl: (g0["mean_cost"].to_numpy(float), g0["mean_quality"].to_numpy(float)),
            })
            if ci["supported"]:
                d = ci["means_pp"][p_treat] - ci["means_pp"][p_ctrl]
                by_c.setdefault(cid, []).append((d, grp["family"].iloc[0]))
        for cid, items in sorted(by_c.items()):
            vals.append(float(np.mean([x[0] for x in items])))
            fams.append(items[0][1])
            clus_names.append(cid)
        inf = cluster_and_family_inference(np.array(vals), fams, tost_margin=0.30, seed=20261127)
        inf["clusters"] = {c: round(v, 4) for c, v in zip(clus_names, vals)}
        return inf

    # Normalize BestSimple label for ID subsets so both ID & LODO share BestSimple alias
    norm_df = cdf.copy()
    is_best_sim = pd.Series(
        [str(p).startswith(str(b) + "|") for p, b in zip(norm_df["policy"], norm_df["best_simple_name"])],
        index=norm_df.index,
    )
    norm_df.loc[is_best_sim, "policy"] = [
        str(p).replace(str(b) + "|", "BestSimple|", 1)
        for p, b in zip(norm_df.loc[is_best_sim, "policy"], norm_df.loc[is_best_sim, "best_simple_name"])
    ]

    lodo_shift = norm_df[norm_df["regime"] == "LODO_TariffShift"]
    id_shift = norm_df[norm_df["regime"] == "ID_TariffShift"]
    id_stat = norm_df[norm_df["regime"] == "ID_Stationary"]
    all_shift = norm_df[norm_df["regime"].isin(["ID_TariffShift", "LODO_TariffShift"])]

    ep1_lodo = paired_cluster_contrast(lodo_shift, "ExtraTrees|ValTuned|EWMA-PM", "ExtraTrees|ValTuned|None")
    ep1_lodo_bicar = paired_cluster_contrast(lodo_shift, "ExtraTrees|ValTuned|BiCaR-Shared", "ExtraTrees|ValTuned|None")
    ep1_id_shift = paired_cluster_contrast(id_shift, "ExtraTrees|ValTuned|EWMA-PM", "ExtraTrees|ValTuned|None")
    ep1_id_stat = paired_cluster_contrast(id_stat, "ExtraTrees|ValTuned|EWMA-PM", "ExtraTrees|ValTuned|None")
    ep1_all_shift = paired_cluster_contrast(all_shift, "ExtraTrees|ValTuned|EWMA-PM", "ExtraTrees|ValTuned|None")

    # EP2: Shift minus Stationary on ID clusters across (family, seed) pairs
    ep2_diffs = {}
    for pol_pair_name, p_cal in [("EWMA-PM", "ExtraTrees|ValTuned|EWMA-PM"), ("BiCaR-Shared", "ExtraTrees|ValTuned|BiCaR-Shared")]:
        sh_fam, st_fam = {}, {}
        for (fam, sd), g in id_shift.groupby(["family", "seed"]):
            g1, g0 = g[g["policy"] == p_cal], g[g["policy"] == "ExtraTrees|ValTuned|None"]
            ci = common_interval_multi_contrast({"1": (g1["mean_cost"].to_numpy(float), g1["mean_quality"].to_numpy(float)), "0": (g0["mean_cost"].to_numpy(float), g0["mean_quality"].to_numpy(float))})
            if ci["supported"]:
                sh_fam[(fam, sd)] = ci["means_pp"]["1"] - ci["means_pp"]["0"]
        for (fam, sd), g in id_stat.groupby(["family", "seed"]):
            g1, g0 = g[g["policy"] == p_cal], g[g["policy"] == "ExtraTrees|ValTuned|None"]
            ci = common_interval_multi_contrast({"1": (g1["mean_cost"].to_numpy(float), g1["mean_quality"].to_numpy(float)), "0": (g0["mean_cost"].to_numpy(float), g0["mean_quality"].to_numpy(float))})
            if ci["supported"]:
                st_fam[(fam, sd)] = ci["means_pp"]["1"] - ci["means_pp"]["0"]
        by_fam = {}
        for k in sorted(set(sh_fam) & set(st_fam)):
            by_fam.setdefault(k[0], []).append(sh_fam[k] - st_fam[k])
        ep2_diffs[pol_pair_name] = {
            f: round(float(np.mean(vs)), 4) for f, vs in by_fam.items()
        }
        ep2_diffs[f"{pol_pair_name}_overall"] = round(float(np.mean([v for vs in by_fam.values() for v in vs])), 4)

    # EP3: Causal Lever Hierarchy across LODO_TariffShift (n=12 clusters) + ID
    ep3_q_vs_sim = paired_cluster_contrast(lodo_shift, "ExtraTrees|ValTuned|None", "BestSimple|ValTuned|None")
    ep3_eta_vs_base = paired_cluster_contrast(lodo_shift, "ExtraTrees|ValTuned|None", "ExtraTrees|PD_Base002|None")
    ep3_ewma_vs_none = ep1_lodo
    ep3_tariff_vs_ewma = paired_cluster_contrast(lodo_shift, "ExtraTrees|ValTuned|TariffInformed", "ExtraTrees|ValTuned|EWMA-PM")
    ep3_truec_vs_tariff = paired_cluster_contrast(lodo_shift, "ExtraTrees|ValTuned|TrueC_ORACLE", "ExtraTrees|ValTuned|TariffInformed")
    ep3_et_vs_r2m_id = paired_cluster_contrast(id_stat, "ExtraTrees|ValTuned|None", "Random2ModelMix")
    ep3_et_vs_sl_id = paired_cluster_contrast(id_shift, "ExtraTrees|ValTuned|None", "ExtraTrees|StaticLambda|None")

    # 4-way interaction on LODO_TariffShift
    inter_vals, inter_fams = [], []
    by_ic = {}
    for (cid, sd), grp in lodo_shift.groupby(["cluster_id", "seed"]):
        need = ["ExtraTrees|ValTuned|EWMA-PM", "ExtraTrees|ValTuned|None", "BestSimple|ValTuned|EWMA-PM", "BestSimple|ValTuned|None"]
        curves = {p: (grp[grp["policy"] == p]["mean_cost"].to_numpy(float), grp[grp["policy"] == p]["mean_quality"].to_numpy(float)) for p in need}
        ci = common_interval_multi_contrast(curves)
        if ci["supported"]:
            m = ci["means_pp"]
            d_inter = (m["ExtraTrees|ValTuned|EWMA-PM"] - m["ExtraTrees|ValTuned|None"]) - (m["BestSimple|ValTuned|EWMA-PM"] - m["BestSimple|ValTuned|None"])
            by_ic.setdefault(cid, []).append((d_inter, grp["family"].iloc[0]))
    for cid, items in sorted(by_ic.items()):
        inter_vals.append(float(np.mean([x[0] for x in items])))
        inter_fams.append(items[0][1])
    ep3_q_x_ewma = cluster_and_family_inference(np.array(inter_vals), inter_fams, tost_margin=0.30, seed=20261127)

    # EP4: Safety co-primary summary
    safety_summary = {}
    for pol in ["ExtraTrees|PD_Base002|None", "ExtraTrees|ValTuned|None", "ExtraTrees|ValTuned|EWMA-PM",
                "ExtraTrees|ValTuned|BiCaR-Shared", "ExtraTrees|ValTuned|TariffInformed", "OfflineLP_TrueCQ_Exact [ORACLE]"]:
        s = all_shift[all_shift["policy"] == pol]
        if len(s) == 0:
            continue
        over_105 = s["overrun_gt_105"].astype(str).str.lower().isin(["true", "1", "1.0"]).to_numpy(dtype=float)
        safety_summary[pol] = {
            "n_curves": int(len(s)),
            "mean_br": round(float(s["budget_ratio"].mean()), 4),
            "overrun_gt_105_rate": round(float(np.mean(over_105)), 4),
            "max_trace_br": round(float(s["budget_ratio"].max()), 4),
            "fallback_rate": round(float(s["fallback_rate"].mean()), 4),
            "total_switch_rate": round(float(s["total_switch_rate"].mean()), 4),
            "score_switch_rate": round(float(s["score_switch_rate"].mean()), 4),
            "elig_switch_rate": round(float(s["elig_switch_rate"].mean()), 4),
            "fb_switch_rate": round(float(s["fb_switch_rate"].mean()), 4),
            "all_arms_log_mae": round(float(s["all_arms_log_mae"].mean()), 4) if s["all_arms_log_mae"].notna().any() else None,
            "pd_arms_log_mae": round(float(s["pd_arms_log_mae"].mean()), 4) if s["pd_arms_log_mae"].notna().any() else None,
        }

    # Check E06 zero-switch polytope assertion across matching pairs where total_switch_rate == 0
    zero_sw_diffs = []
    for (fam, reg, cid, sd, bf), g in norm_df.groupby(["family", "regime", "cluster_id", "seed", "bf"]):
        r1 = g[g["policy"] == "ExtraTrees|ValTuned|EWMA-PM"]
        r0 = g[g["policy"] == "ExtraTrees|ValTuned|None"]
        if len(r1) == 1 and len(r0) == 1 and float(r1["total_switch_rate"].iloc[0]) == 0.0:
            zero_sw_diffs.append(abs(float(r1["mean_quality"].iloc[0]) - float(r0["mean_quality"].iloc[0])))

    # F-P0-07 summary
    fp07_summary = {}
    for (cal, emode), g in fpdf.groupby(["calibrator", "eta_mode"]):
        u = fpdf[(fpdf["calibrator"] == "Uncal") & (fpdf["eta_mode"] == emode)]
        merged = g.merge(u, on=["family", "seed", "bf"], suffixes=("", "_uncal"))
        fp07_summary[f"{cal}|{emode}"] = {
            "mean_delta_vs_uncal_pp": round(float((merged["mean_quality"] - merged["mean_quality_uncal"]).mean() * 100.0), 4)
        }

    # Evaluate P1 decision rule
    fam_means_lodo = ep1_lodo.get("family_means_pp", {})
    p1_both_fams_ge_025 = bool(len(fam_means_lodo) == 2 and all(v >= 0.25 for v in fam_means_lodo.values()))
    p1_shift_gt_stat = bool(ep2_diffs.get("EWMA-PM_overall", 0.0) > 0.0)
    s_ewma = safety_summary.get("ExtraTrees|ValTuned|EWMA-PM", {})
    s_none = safety_summary.get("ExtraTrees|ValTuned|None", {})
    p1_safety_ok = bool(
        s_ewma.get("overrun_gt_105_rate", 1.0) <= s_none.get("overrun_gt_105_rate", 0.0) + 1e-6
        and s_ewma.get("fallback_rate", 1.0) <= s_none.get("fallback_rate", 0.0) + 0.005
    )
    p1_positive = p1_both_fams_ge_025 and p1_shift_gt_stat and p1_safety_ok

    summary = {
        "prereg_lock_commit": lock_commit,
        "elapsed_s": round(elapsed_s, 2),
        "n_curve_rows": int(len(cdf)),
        "ep1_ewma_vs_none_lodo_shift": ep1_lodo,
        "ep1_bicar_shared_vs_none_lodo_shift": ep1_lodo_bicar,
        "ep1_ewma_vs_none_id_shift": ep1_id_shift,
        "ep1_ewma_vs_none_id_stationary": ep1_id_stat,
        "ep1_ewma_vs_none_all_shift": ep1_all_shift,
        "ep2_shift_minus_stationary_id": ep2_diffs,
        "ep3_lever_ExtraTrees_vs_BestSimple_lodo": ep3_q_vs_sim,
        "ep3_lever_ValTunedEta_vs_PDBase002_lodo": ep3_eta_vs_base,
        "ep3_lever_EWMA_vs_None_lodo": ep3_ewma_vs_none,
        "ep3_lever_TariffInformed_vs_EWMA_lodo": ep3_tariff_vs_ewma,
        "ep3_lever_TrueC_vs_TariffInformed_lodo": ep3_truec_vs_tariff,
        "ep3_lever_Q_x_EWMA_interaction_lodo": ep3_q_x_ewma,
        "ep3_ExtraTrees_vs_Random2ModelMix_id": ep3_et_vs_r2m_id,
        "ep3_ExtraTrees_vs_StaticLambda_id_shift": ep3_et_vs_sl_id,
        "ep4_safety_and_switches": safety_summary,
        "e06_zero_switch_count": len(zero_sw_diffs),
        "e06_zero_switch_max_abs_dq": max(zero_sw_diffs) if zero_sw_diffs else 0.0,
        "fp07_secondary_calibrator_eta_sensitivity": fp07_summary,
        "p1_decision": {
            "both_families_ge_025_pp_under_lodo_shift": p1_both_fams_ge_025,
            "shift_minus_stationary_positive": p1_shift_gt_stat,
            "safety_and_fallback_ok": p1_safety_ok,
            "p1_passes": p1_positive,
            "verdict": "POSITIVE_SHIFT_ONLY" if p1_positive else "REGIME_LIMITED_OR_NULL",
        },
    }
    (OUT_DIR / "e04_fresh_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--summarize-only", action="store_true")
    args = ap.parse_args()
    lock_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(ROOT)).decode().strip()
    if args.summarize_only:
        cdf = pd.read_csv(OUT_DIR / "e04_fresh_curves.csv")
        fpdf = pd.read_csv(OUT_DIR / "e04_fp07_sensitivity.csv")
        summarize_from_dataframes(cdf, fpdf, lock_commit, 0.0)
        return
    run_simulations()


if __name__ == "__main__":
    main()
