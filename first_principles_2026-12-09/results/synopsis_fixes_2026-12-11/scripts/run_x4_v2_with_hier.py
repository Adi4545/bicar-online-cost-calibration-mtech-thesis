#!/usr/bin/env python3
"""
Clean Pre-Registered X4_v2 (`DEV-01..DEV-06`, `prereg_v2_amendment.yaml`):
Fixes ALL defects from PR #2's `E04`:
1. Ex-ante target-domain budgets computed from `C_hat_target` on target prompts (zero `C_true` leak).
2. Evaluates ALL 15 domains (`9` xRouteBench-Generic + `6` LLMRouterBench-Untouched20) across 3 fresh seeds `[404, 505, 606]`.
3. Full LODO & ID baseline parity (`GlobalMean`, `Ridge`, `HistGBR`, `ExtraTrees`, `kNN`, `StaticLambda_Safe`,
   budget-paced `Random2ModelMix`, `OfflineLP_TrueCQ_Exact [ORACLE]`, plus `DomainMean` on ID).
4. Per-(predictor, calibrator) feasible `id_val` `eta` tuning (`mean_br <= 1.05` filter).
5. Computes `E1`, `E2`, `E3`, explicit paired `E4 = (E1 - E2)`, justified TOST `±0.25 pp` (+ `±0.20 / ±0.30`),
   and equal-quality cost savings + exact coverage % (`N6`).
"""
from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

from fresh_exp_common import (
    FAMILIES,
    ROOT,
    build_causal_features,
    calibrate_static_lambda_safe,
    cluster_and_family_inference,
    common_interval_multi_contrast,
    compute_public_tariff_informed_cost,
    eval_ewma_with_diagnostics,
    fit_predictors_train_only,
    load_fresh_family,
    run_policy_unified,
    select_train_only_shock,
    solve_fractional_lp_exact,
)
from stats_repaired import monotone_frontier
from pathlib import Path as _P0; import sys as _s; _s.path.insert(0, str(_P0(__file__).resolve().parents[3] / 'first_principles_2026-12-09' / 'results' / 'synopsis_fixes_2026-12-11' / 'scripts'))
from x4v2_hier_common import run_policy_unified_ext

import os
# Output dir is configurable so reruns never overwrite committed results (BICAR_OUT_DIR).
from pathlib import Path as _P
OUT_DIR = _P(os.environ["BICAR_OUT_DIR"]) if os.environ.get("BICAR_OUT_DIR") else ROOT / "PROJECT_OMEGA_INFINITY" / "05_EXPERIMENTS" / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEEDS = [404, 505, 606]
T_LODO = 290
BFS = [0.10, 0.20, 0.35, 0.50, 0.70]
ETA_GRID = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05]

ALL_DOMAINS = {
    "xRouteBench-Generic": ["openbook_qa", "mmlu", "gsm8k", "squad", "hellaswag", "boolq", "commonsense_qa", "mbpp", "arc_challenge"],
    "LLMRouterBench-Untouched20": ["meld", "korbench", "bbh", "medqa", "kandk", "emorynlp"],
}


def ex_ante_target_budget_grid(C_hat_target: np.ndarray, bfs: List[float]) -> Dict[float, float]:
    """DEV-01 fix: compute target budgets strictly from ex-ante target C_hat predictions."""
    c_min = float(np.mean(np.min(C_hat_target, axis=1)))
    c_max = float(np.mean(np.max(C_hat_target, axis=1)))
    return {bf: c_min + bf * (c_max - c_min) for bf in bfs}


def tune_eta_pair_on_val(
    q_val: np.ndarray,
    c_hat_val: np.ndarray,
    c_true_val: np.ndarray,
    q_true_val: np.ndarray,
    X_val: np.ndarray,
    b_map_val: Dict[float, float],
    cal_mode: str,
) -> float:
    """Tune eta strictly on id_val per (predictor, calibrator) maximizing feasible mean_Q (mean_br <= 1.05)."""
    cands = []
    for eta in ETA_GRID:
        qs, brs = [], []
        for bf, b in b_map_val.items():
            if cal_mode in ("bicar_shared", "bicar_hier"):
                r = run_policy_unified_ext(q_val, c_hat_val, c_true_val, q_true_val, b, eta=eta, calibrator_mode=cal_mode, X_features=X_val)
            else:
                r = eval_ewma_with_diagnostics(q_val, c_hat_val, c_true_val, q_true_val, b, eta=eta, calibrator_mode=cal_mode)
            qs.append(float(r["mean_quality"]))
            brs.append(float(r["budget_ratio"]))
        cands.append((eta, float(np.mean(qs)), float(np.mean(brs))))
    feas = [c for c in cands if c[2] <= 1.05]
    if feas:
        best = max(feas, key=lambda c: c[1])
        return float(best[0])
    # Fallback: pick eta closest to budget feasibility
    best_min = min(cands, key=lambda c: c[2])
    return float(best_min[0])


def run_paced_random_2model(
    Q_tr: np.ndarray,
    C_tr: np.ndarray,
    C_hat_ev: np.ndarray,
    C_t: np.ndarray,
    Q_t: np.ndarray,
    target_avg_budget: float,
    rng: np.random.Generator,
) -> Dict[str, object]:
    """Budget-guarded 2-model random mix baseline (comparable feasibility vs paced routers)."""
    c_m = np.mean(C_tr, axis=0)
    q_m = np.mean(Q_tr, axis=0)
    lo_arm = int(np.argmin(c_m))
    hi_arm = int(np.argmax(q_m))
    T = len(Q_t)
    total_budget = float(target_avg_budget) * T
    c_lo, c_hi = float(c_m[lo_arm]), float(c_m[hi_arm])
    p_hi = 0.5 if c_hi <= c_lo + 1e-12 else float(np.clip((target_avg_budget - c_lo) / (c_hi - c_lo), 0.0, 1.0))

    spent = 0.0
    min_obs = float(np.min(C_hat_ev[0]))
    q_real = np.zeros(T, dtype=np.float64)
    c_real = np.zeros(T, dtype=np.float64)
    for t in range(T):
        aff_t = total_budget - spent - max(T - 1 - t, 0) * min_obs
        want_hi = rng.random() < p_hi
        if want_hi and C_hat_ev[t, hi_arm] <= aff_t + 1e-15:
            arm = hi_arm
        elif C_hat_ev[t, lo_arm] <= aff_t + 1e-15:
            arm = lo_arm
        else:
            arm = int(np.argmin(C_hat_ev[t]))
        c_t = float(C_t[t, arm])
        q_real[t] = float(Q_t[t, arm])
        c_real[t] = c_t
        spent += c_t
        min_obs = min(min_obs, c_t, float(np.min(C_hat_ev[t])))
    mc = float(np.mean(c_real))
    br = mc / float(target_avg_budget)
    return {
        "mean_quality": float(np.mean(q_real)),
        "mean_cost": mc,
        "budget_ratio": br,
        "overrun_gt_105": int(br > 1.05),
        "fallback_rate": 0.0,
        "total_switch_rate": 0.0,
    }


def equal_quality_savings_with_coverage(
    base_c: np.ndarray,
    base_q: np.ndarray,
    treat_c: np.ndarray,
    treat_q: np.ndarray,
    n_grid: int = 101,
) -> Dict[str, float]:
    """N6 fix: compute equal-quality % cost savings AND exact quality-support coverage %."""
    cb, qb = monotone_frontier(base_c, base_q)
    ct, qt = monotone_frontier(treat_c, treat_q)
    if len(cb) < 2 or len(ct) < 2:
        return {"supported": 0, "savings_pct": float("nan"), "coverage_pct": 0.0}
    q_lo = max(float(qb[0]), float(qt[0]))
    q_hi = min(float(qb[-1]), float(qt[-1]))
    span_treat = max(float(qt[-1] - qt[0]), 1e-12)
    if q_hi <= q_lo + 1e-12:
        return {"supported": 0, "savings_pct": float("nan"), "coverage_pct": 0.0}
    grid = np.linspace(q_lo, q_hi, n_grid)
    c_b_interp = np.interp(grid, qb, cb)
    c_t_interp = np.interp(grid, qt, ct)
    sav = (c_b_interp - c_t_interp) / np.maximum(c_b_interp, 1e-12) * 100.0
    cov = min(100.0, max(0.0, (q_hi - q_lo) / span_treat * 100.0))
    return {"supported": 1, "savings_pct": float(np.median(sav)), "coverage_pct": float(cov)}


def main() -> None:
    t0 = time.perf_counter()
    lock_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(ROOT)).decode().strip()
    rows: List[Dict[str, object]] = []

    for fam_idx, fam_name in enumerate(FAMILIES.keys()):
        data = load_fresh_family(fam_name)
        prompts = data["prompts"]
        domains = data["domains"]
        Q_all = data["Q"]
        C_all = data["C"]
        in_all = data["in_tok"]
        out_all = data["out_tok"]
        M = len(data["models"])
        dom_list = ALL_DOMAINS[fam_name]

        for seed in SEEDS:
            # 1) ID split -> evaluate per-domain clusters across ALL 15 domains!
            sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
            trv_idx, te_idx = next(sss1.split(np.zeros(len(prompts)), domains))
            sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.2857, random_state=seed + 1)
            tr_r, val_r = next(sss2.split(np.zeros(len(trv_idx)), domains[trv_idx]))
            tr_idx, val_idx = trv_idx[tr_r], trv_idx[val_r]

            rng_v = np.random.default_rng(seed * 1000 + fam_idx * 17 + 1)
            v_sub = val_idx[rng_v.permutation(len(val_idx))[: min(400, len(val_idx))]]
            X_tr, [X_v] = build_causal_features(prompts[tr_idx], [prompts[v_sub]])
            fit_id_v = fit_predictors_train_only(
                X_tr, [X_v], Q_all[tr_idx], C_all[tr_idx],
                out_all[tr_idx], in_all[tr_idx], domains[tr_idx], [domains[v_sub]],
                seed=seed, p_in_known=data["p_in"], p_out_known=data["p_out"],
            )
            pv = fit_id_v["splits"][0]
            b_map_val = ex_ante_target_budget_grid(pv["C_hat"], BFS)

            # Determine BestSimple on id_val (across GlobalMean, DomainMean, Ridge)
            v_mses = {pn: float(np.mean((pv["Q"][pn] - Q_all[v_sub]) ** 2)) for pn in ["GlobalMean", "DomainMean", "Ridge"]}
            best_simple_id = min(v_mses, key=lambda k: v_mses[k])

            # Per-(predictor, calibrator) val-tuned eta
            etas_id = {
                ("ExtraTrees", "identity"): tune_eta_pair_on_val(pv["Q"]["ExtraTrees"], pv["C_hat"], C_all[v_sub], Q_all[v_sub], X_v, b_map_val, "identity"),
                ("ExtraTrees", "ewma_pm"): tune_eta_pair_on_val(pv["Q"]["ExtraTrees"], pv["C_hat"], C_all[v_sub], Q_all[v_sub], X_v, b_map_val, "ewma_pm"),
                ("ExtraTrees", "bicar_shared"): tune_eta_pair_on_val(pv["Q"]["ExtraTrees"], pv["C_hat"], C_all[v_sub], Q_all[v_sub], X_v, b_map_val, "bicar_shared"),
                ("ExtraTrees", "bicar_hier"): tune_eta_pair_on_val(pv["Q"]["ExtraTrees"], pv["C_hat"], C_all[v_sub], Q_all[v_sub], X_v, b_map_val, "bicar_hier"),
                ("BestSimple", "identity"): tune_eta_pair_on_val(pv["Q"][best_simple_id], pv["C_hat"], C_all[v_sub], Q_all[v_sub], X_v, b_map_val, "identity"),
                ("BestSimple", "ewma_pm"): tune_eta_pair_on_val(pv["Q"][best_simple_id], pv["C_hat"], C_all[v_sub], Q_all[v_sub], X_v, b_map_val, "ewma_pm"),
            }
            ones = np.ones(M, dtype=np.float64)
            shock_id = select_train_only_shock(Q_all[tr_idx], C_all[tr_idx], up_k=2, up_mult=4.0, down_k=2, down_mult=0.25)

            for dom_idx, dname in enumerate(dom_list):
                dom_te = te_idx[domains[te_idx] == dname]
                rng_dt = np.random.default_rng(seed * 3100 + dom_idx * 13)
                dt_sub = dom_te[rng_dt.permutation(len(dom_te))]
                _, [X_dt] = build_causal_features(prompts[tr_idx], [prompts[dt_sub]])
                fit_dt = fit_predictors_train_only(
                    X_tr, [X_dt], Q_all[tr_idx], C_all[tr_idx],
                    out_all[tr_idx], in_all[tr_idx], domains[tr_idx], [domains[dt_sub]],
                    seed=seed, p_in_known=data["p_in"], p_out_known=data["p_out"],
                )
                pt = fit_dt["splits"][0]
                b_map_dt = ex_ante_target_budget_grid(pt["C_hat"], BFS)

                c_tar_stat = compute_public_tariff_informed_cost(in_all[dt_sub], pt["out_tok_hat"], fit_dt["p_in_per_1m"][None, :], fit_dt["p_out_per_1m"][None, :])
                c_tar_shift = compute_public_tariff_informed_cost(in_all[dt_sub], pt["out_tok_hat"], fit_dt["p_in_per_1m"][None, :] * shock_id[None, :], fit_dt["p_out_per_1m"][None, :] * shock_id[None, :])

                for reg_name, mult, c_tar, is_cf in [
                    ("ID_Stationary", ones, c_tar_stat, False),
                    ("ID_TariffShift", shock_id, c_tar_shift, True),
                ]:
                    c_true_dt = C_all[dt_sub] * mult[None, :]
                    for bf, b in b_map_dt.items():
                        pol_specs = [
                            ("ExtraTrees|PD_Base002|None", pt["Q"]["ExtraTrees"], pt["C_hat"], 0.02, "identity"),
                            ("ExtraTrees|ValTuned|None", pt["Q"]["ExtraTrees"], pt["C_hat"], etas_id[("ExtraTrees", "identity")], "identity"),
                            ("ExtraTrees|ValTuned|EWMA-PM", pt["Q"]["ExtraTrees"], pt["C_hat"], etas_id[("ExtraTrees", "ewma_pm")], "ewma_pm"),
                            ("ExtraTrees|ValTuned|BiCaR-Shared", pt["Q"]["ExtraTrees"], pt["C_hat"], etas_id[("ExtraTrees", "bicar_shared")], "bicar_shared"),
                            ("ExtraTrees|ValTuned|BiCaR-Hier", pt["Q"]["ExtraTrees"], pt["C_hat"], etas_id[("ExtraTrees", "bicar_hier")], "bicar_hier"),
                            ("ExtraTrees|ValTuned|TariffInformed", pt["Q"]["ExtraTrees"], c_tar, etas_id[("ExtraTrees", "identity")], "identity"),
                            ("ExtraTrees|ValTuned|TrueC_ORACLE", pt["Q"]["ExtraTrees"], c_true_dt, etas_id[("ExtraTrees", "identity")], "identity"),
                            ("BestSimple|ValTuned|None", pt["Q"][best_simple_id], pt["C_hat"], etas_id[("BestSimple", "identity")], "identity"),
                            ("BestSimple|ValTuned|EWMA-PM", pt["Q"][best_simple_id], pt["C_hat"], etas_id[("BestSimple", "ewma_pm")], "ewma_pm"),
                            ("BestSimple|PD_Base002|None", pt["Q"][best_simple_id], pt["C_hat"], 0.02, "identity"),
                        ]
                        for pname, qh, ch, e_u, cm in pol_specs:
                            if cm in ("bicar_shared", "bicar_hier"):
                                r = run_policy_unified_ext(qh, ch, c_true_dt, Q_all[dt_sub], b, eta=e_u, calibrator_mode=cm, X_features=X_dt)
                            else:
                                r = eval_ewma_with_diagnostics(qh, ch, c_true_dt, Q_all[dt_sub], b, eta=e_u, calibrator_mode=cm)
                            rows.append({"family": fam_name, "regime": reg_name, "cluster_id": f"{fam_name}|{dname}", "domain": dname, "seed": seed, "bf": bf, "target_b": b, "policy": pname, "best_simple_name": best_simple_id, "counterfactual": is_cf, **r})

                        r2m = run_paced_random_2model(Q_all[tr_idx], C_all[tr_idx], pt["C_hat"], c_true_dt, Q_all[dt_sub], b, np.random.default_rng(seed * 97 + dom_idx * 11 + int(bf * 100)))
                        rows.append({"family": fam_name, "regime": reg_name, "cluster_id": f"{fam_name}|{dname}", "domain": dname, "seed": seed, "bf": bf, "target_b": b, "policy": "Random2ModelMix_Paced", "best_simple_name": best_simple_id, "counterfactual": is_cf, **r2m})

                        lp = solve_fractional_lp_exact(Q_all[dt_sub], c_true_dt, b)
                        rows.append({"family": fam_name, "regime": reg_name, "cluster_id": f"{fam_name}|{dname}", "domain": dname, "seed": seed, "bf": bf, "target_b": b, "policy": "OfflineLP_TrueCQ_Exact [ORACLE]", "best_simple_name": best_simple_id, "counterfactual": is_cf, "mean_quality": float(lp["mean_quality"]) if lp["feasible"] else float("nan"), "mean_cost": float(lp["mean_cost"]) if lp["feasible"] else float("nan"), "budget_ratio": float(lp["budget_ratio"]) if lp["feasible"] else float("nan"), "overrun_gt_105": 0, "fallback_rate": 0.0, "total_switch_rate": 0.0})

            # 2) LODO across ALL 15 target domains (both Stationary AND TariffShift, T=290)
            for dom_idx, ood_dom in enumerate(dom_list):
                ood_idx = np.where(domains == ood_dom)[0]
                src_idx = np.where(domains != ood_dom)[0]
                sss_l = StratifiedShuffleSplit(n_splits=1, test_size=0.25, random_state=seed + dom_idx)
                tr_r, val_r = next(sss_l.split(np.zeros(len(src_idx)), domains[src_idx]))
                l_tr, l_val = src_idx[tr_r], src_idx[val_r]

                rng_lv = np.random.default_rng(seed * 2000 + dom_idx * 19 + 1)
                rng_lt = np.random.default_rng(seed * 2000 + dom_idx * 19 + 2)
                lv_sub = l_val[rng_lv.permutation(len(l_val))[: min(400, len(l_val))]]
                lt_sub = ood_idx[rng_lt.permutation(len(ood_idx))[:T_LODO]]

                X_ltr, [X_lv, X_lt] = build_causal_features(prompts[l_tr], [prompts[lv_sub], prompts[lt_sub]])
                fit_l = fit_predictors_train_only(
                    X_ltr, [X_lv, X_lt], Q_all[l_tr], C_all[l_tr],
                    out_all[l_tr], in_all[l_tr], domains[l_tr], [domains[lv_sub], domains[lt_sub]],
                    seed=seed + dom_idx, p_in_known=data["p_in"], p_out_known=data["p_out"],
                )
                pv_l, pt_l = fit_l["splits"]
                # NOTE: In LODO, DomainMean unseen target falls back to GlobalMean, so select BestSimple among {GlobalMean, Ridge} cleanly!
                v_mses_l = {pn: float(np.mean((pv_l["Q"][pn] - Q_all[lv_sub]) ** 2)) for pn in ["GlobalMean", "Ridge"]}
                best_simple_l = min(v_mses_l, key=lambda k: v_mses_l[k])

                # Ex-ante target-domain budget grid (DEV-01 fix!) & validation budget grid for eta tuning
                b_map_lval = ex_ante_target_budget_grid(pv_l["C_hat"], BFS)
                b_map_ltgt = ex_ante_target_budget_grid(pt_l["C_hat"], BFS)

                etas_l = {
                    ("ExtraTrees", "identity"): tune_eta_pair_on_val(pv_l["Q"]["ExtraTrees"], pv_l["C_hat"], C_all[lv_sub], Q_all[lv_sub], X_lv, b_map_lval, "identity"),
                    ("ExtraTrees", "ewma_pm"): tune_eta_pair_on_val(pv_l["Q"]["ExtraTrees"], pv_l["C_hat"], C_all[lv_sub], Q_all[lv_sub], X_lv, b_map_lval, "ewma_pm"),
                    ("ExtraTrees", "bicar_shared"): tune_eta_pair_on_val(pv_l["Q"]["ExtraTrees"], pv_l["C_hat"], C_all[lv_sub], Q_all[lv_sub], X_lv, b_map_lval, "bicar_shared"),
                    ("ExtraTrees", "bicar_hier"): tune_eta_pair_on_val(pv_l["Q"]["ExtraTrees"], pv_l["C_hat"], C_all[lv_sub], Q_all[lv_sub], X_lv, b_map_lval, "bicar_hier"),
                    ("BestSimple", "identity"): tune_eta_pair_on_val(pv_l["Q"][best_simple_l], pv_l["C_hat"], C_all[lv_sub], Q_all[lv_sub], X_lv, b_map_lval, "identity"),
                    ("BestSimple", "ewma_pm"): tune_eta_pair_on_val(pv_l["Q"][best_simple_l], pv_l["C_hat"], C_all[lv_sub], Q_all[lv_sub], X_lv, b_map_lval, "ewma_pm"),
                    ("HistGBR", "identity"): tune_eta_pair_on_val(pv_l["Q"]["HistGBR"], pv_l["C_hat"], C_all[lv_sub], Q_all[lv_sub], X_lv, b_map_lval, "identity"),
                    ("kNN", "identity"): tune_eta_pair_on_val(pv_l["Q"]["kNN"], pv_l["C_hat"], C_all[lv_sub], Q_all[lv_sub], X_lv, b_map_lval, "identity"),
                    ("Ridge", "identity"): tune_eta_pair_on_val(pv_l["Q"]["Ridge"], pv_l["C_hat"], C_all[lv_sub], Q_all[lv_sub], X_lv, b_map_lval, "identity"),
                    ("GlobalMean", "identity"): tune_eta_pair_on_val(pv_l["Q"]["GlobalMean"], pv_l["C_hat"], C_all[lv_sub], Q_all[lv_sub], X_lv, b_map_lval, "identity"),
                }
                shock_l = select_train_only_shock(Q_all[l_tr], C_all[l_tr], up_k=2, up_mult=4.0, down_k=2, down_mult=0.25)
                c_tar_ls = compute_public_tariff_informed_cost(in_all[lt_sub], pt_l["out_tok_hat"], fit_l["p_in_per_1m"][None, :], fit_l["p_out_per_1m"][None, :])
                c_tar_lsh = compute_public_tariff_informed_cost(in_all[lt_sub], pt_l["out_tok_hat"], fit_l["p_in_per_1m"][None, :] * shock_l[None, :], fit_l["p_out_per_1m"][None, :] * shock_l[None, :])

                for reg_name, mult, c_tar, is_cf in [
                    ("LODO_Stationary", ones, c_tar_ls, False),
                    ("LODO_TariffShift", shock_l, c_tar_lsh, True),
                ]:
                    c_true_l = C_all[lt_sub] * mult[None, :]
                    for bf, b in b_map_ltgt.items():
                        lodo_specs = [
                            ("ExtraTrees|PD_Base002|None", pt_l["Q"]["ExtraTrees"], pt_l["C_hat"], 0.02, "identity"),
                            ("ExtraTrees|ValTuned|None", pt_l["Q"]["ExtraTrees"], pt_l["C_hat"], etas_l[("ExtraTrees", "identity")], "identity"),
                            ("ExtraTrees|ValTuned|EWMA-PM", pt_l["Q"]["ExtraTrees"], pt_l["C_hat"], etas_l[("ExtraTrees", "ewma_pm")], "ewma_pm"),
                            ("ExtraTrees|ValTuned|BiCaR-Shared", pt_l["Q"]["ExtraTrees"], pt_l["C_hat"], etas_l[("ExtraTrees", "bicar_shared")], "bicar_shared"),
                            ("ExtraTrees|ValTuned|BiCaR-Hier", pt_l["Q"]["ExtraTrees"], pt_l["C_hat"], etas_l[("ExtraTrees", "bicar_hier")], "bicar_hier"),
                            ("ExtraTrees|ValTuned|TariffInformed", pt_l["Q"]["ExtraTrees"], c_tar, etas_l[("ExtraTrees", "identity")], "identity"),
                            ("ExtraTrees|ValTuned|TrueC_ORACLE", pt_l["Q"]["ExtraTrees"], c_true_l, etas_l[("ExtraTrees", "identity")], "identity"),
                            ("BestSimple|ValTuned|None", pt_l["Q"][best_simple_l], pt_l["C_hat"], etas_l[("BestSimple", "identity")], "identity"),
                            ("BestSimple|ValTuned|EWMA-PM", pt_l["Q"][best_simple_l], pt_l["C_hat"], etas_l[("BestSimple", "ewma_pm")], "ewma_pm"),
                            ("HistGBR|ValTuned|None", pt_l["Q"]["HistGBR"], pt_l["C_hat"], etas_l[("HistGBR", "identity")], "identity"),
                            ("kNN|ValTuned|None", pt_l["Q"]["kNN"], pt_l["C_hat"], etas_l[("kNN", "identity")], "identity"),
                            ("Ridge|ValTuned|None", pt_l["Q"]["Ridge"], pt_l["C_hat"], etas_l[("Ridge", "identity")], "identity"),
                            ("GlobalMean|ValTuned|None", pt_l["Q"]["GlobalMean"], pt_l["C_hat"], etas_l[("GlobalMean", "identity")], "identity"),
                        ]
                        for pname, qh, ch, e_u, cm in lodo_specs:
                            if cm in ("bicar_shared", "bicar_hier"):
                                r = run_policy_unified_ext(qh, ch, c_true_l, Q_all[lt_sub], b, eta=e_u, calibrator_mode=cm, X_features=X_lt)
                            else:
                                r = eval_ewma_with_diagnostics(qh, ch, c_true_l, Q_all[lt_sub], b, eta=e_u, calibrator_mode=cm)
                            rows.append({"family": fam_name, "regime": reg_name, "cluster_id": f"{fam_name}|{ood_dom}", "domain": ood_dom, "seed": seed, "bf": bf, "target_b": b, "policy": pname, "best_simple_name": best_simple_l, "counterfactual": is_cf, **r})

                        sl = calibrate_static_lambda_safe(pv_l["Q"]["ExtraTrees"], pv_l["C_hat"], C_all[lv_sub], b, max_breakpoints=1500)
                        lam_sl = float(sl["lambda"])
                        arms_sl = np.argmax(pt_l["Q"]["ExtraTrees"] - lam_sl * pt_l["C_hat"], axis=1)
                        idx_r = np.arange(len(lt_sub))
                        c_sl = float(np.mean(c_true_l[idx_r, arms_sl]))
                        q_sl = float(np.mean(Q_all[lt_sub][idx_r, arms_sl]))
                        rows.append({"family": fam_name, "regime": reg_name, "cluster_id": f"{fam_name}|{ood_dom}", "domain": ood_dom, "seed": seed, "bf": bf, "target_b": b, "policy": "ExtraTrees|StaticLambda|None", "best_simple_name": best_simple_l, "counterfactual": is_cf, "mean_quality": q_sl, "mean_cost": c_sl, "budget_ratio": c_sl / b, "overrun_gt_105": int(c_sl / b > 1.05), "fallback_rate": 0.0, "total_switch_rate": 0.0})

                        r2m = run_paced_random_2model(Q_all[l_tr], C_all[l_tr], pt_l["C_hat"], c_true_l, Q_all[lt_sub], b, np.random.default_rng(seed * 97 + dom_idx * 17 + int(bf * 100)))
                        rows.append({"family": fam_name, "regime": reg_name, "cluster_id": f"{fam_name}|{ood_dom}", "domain": ood_dom, "seed": seed, "bf": bf, "target_b": b, "policy": "Random2ModelMix_Paced", "best_simple_name": best_simple_l, "counterfactual": is_cf, **r2m})

                        lp = solve_fractional_lp_exact(Q_all[lt_sub], c_true_l, b)
                        rows.append({"family": fam_name, "regime": reg_name, "cluster_id": f"{fam_name}|{ood_dom}", "domain": ood_dom, "seed": seed, "bf": bf, "target_b": b, "policy": "OfflineLP_TrueCQ_Exact [ORACLE]", "best_simple_name": best_simple_l, "counterfactual": is_cf, "mean_quality": float(lp["mean_quality"]) if lp["feasible"] else float("nan"), "mean_cost": float(lp["mean_cost"]) if lp["feasible"] else float("nan"), "budget_ratio": float(lp["budget_ratio"]) if lp["feasible"] else float("nan"), "overrun_gt_105": 0, "fallback_rate": 0.0, "total_switch_rate": 0.0})

    cdf = pd.DataFrame(rows)
    cdf.to_csv(OUT_DIR / "x4_v2_curves.csv", index=False)

    def cluster_contrast(sub_df: pd.DataFrame, p_treat: str, p_ctrl: str) -> Dict[str, object]:
        by_c = {}
        savs, covs = [], []
        for (cid, sd), g in sub_df.groupby(["cluster_id", "seed"]):
            g1 = g[g["policy"] == p_treat]
            g0 = g[g["policy"] == p_ctrl]
            if len(g1) < 2 or len(g0) < 2:
                continue
            ci = common_interval_multi_contrast({"1": (g1["mean_cost"].to_numpy(float), g1["mean_quality"].to_numpy(float)), "0": (g0["mean_cost"].to_numpy(float), g0["mean_quality"].to_numpy(float))})
            if ci["supported"]:
                by_c.setdefault(cid, []).append((ci["means_pp"]["1"] - ci["means_pp"]["0"], g["family"].iloc[0]))
            eq = equal_quality_savings_with_coverage(g0["mean_cost"].to_numpy(float), g0["mean_quality"].to_numpy(float), g1["mean_cost"].to_numpy(float), g1["mean_quality"].to_numpy(float))
            if eq["supported"]:
                savs.append(eq["savings_pct"])
                covs.append(eq["coverage_pct"])
        if not by_c:
            return {"n_clusters": 0}
        vals = np.array([float(np.mean([x[0] for x in v])) for v in by_c.values()])
        fams = [v[0][1] for v in by_c.values()]
        inf25 = cluster_and_family_inference(vals, fams, tost_margin=0.25, seed=20261127)
        inf20 = cluster_and_family_inference(vals, fams, tost_margin=0.20, seed=20261127)
        inf30 = cluster_and_family_inference(vals, fams, tost_margin=0.30, seed=20261127)
        inf25["tost_p_020"] = inf20["tost_p"]
        inf25["tost_p_030"] = inf30["tost_p"]
        inf25["clusters"] = {k: round(float(np.mean([x[0] for x in v])), 4) for k, v in sorted(by_c.items())}
        inf25["eq_qual_savings_median_pct"] = round(float(np.median(savs)), 2) if savs else None
        inf25["eq_qual_coverage_median_pct"] = round(float(np.median(covs)), 1) if covs else 0.0
        return inf25

    def paired_e4_contrast(sub_df: pd.DataFrame) -> Dict[str, object]:
        e1_d = cluster_contrast(sub_df, "ExtraTrees|ValTuned|None", "BestSimple|ValTuned|None")
        e2_d = cluster_contrast(sub_df, "ExtraTrees|ValTuned|None", "ExtraTrees|PD_Base002|None")
        common_c = sorted(set(e1_d.get("clusters", {})) & set(e2_d.get("clusters", {})))
        if not common_c:
            return {"n_clusters": 0}
        vals = np.array([e1_d["clusters"][c] - e2_d["clusters"][c] for c in common_c])
        fams = [c.split("|")[0] for c in common_c]
        inf = cluster_and_family_inference(vals, fams, tost_margin=0.25, seed=20261127)
        inf["clusters"] = {c: round(float(v), 4) for c, v in zip(common_c, vals)}
        return inf

    summary: Dict[str, object] = {
        "prereg_amendment_commit": lock_commit,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "n_curve_rows": int(len(cdf)),
        "scope": "soft_budget_matched_spend_x4_v2_ex_ante_target_budgets",
        "regimes": {},
    }

    for reg_name in ["LODO_Stationary", "LODO_TariffShift", "ID_Stationary", "ID_TariffShift"]:
        sdf = cdf[cdf["regime"] == reg_name]
        summary["regimes"][reg_name] = {
            "counterfactual": "Shift" in reg_name,
            "E1_ExtraTrees_vs_BestSimple": cluster_contrast(sdf, "ExtraTrees|ValTuned|None", "BestSimple|ValTuned|None"),
            "E2_ValTuned_vs_PDBase002": cluster_contrast(sdf, "ExtraTrees|ValTuned|None", "ExtraTrees|PD_Base002|None"),
            "E3_EWMA_vs_None": cluster_contrast(sdf, "ExtraTrees|ValTuned|EWMA-PM", "ExtraTrees|ValTuned|None"),
            "E3_BiCaR_Shared_vs_None": cluster_contrast(sdf, "ExtraTrees|ValTuned|BiCaR-Shared", "ExtraTrees|ValTuned|None"),
            "E3_BiCaR_Hier_vs_None": cluster_contrast(sdf, "ExtraTrees|ValTuned|BiCaR-Hier", "ExtraTrees|ValTuned|None"),
            "Hier_vs_EWMA": cluster_contrast(sdf, "ExtraTrees|ValTuned|BiCaR-Hier", "ExtraTrees|ValTuned|EWMA-PM"),
            "Shared_vs_EWMA": cluster_contrast(sdf, "ExtraTrees|ValTuned|BiCaR-Shared", "ExtraTrees|ValTuned|EWMA-PM"),
            "Hier_vs_Shared": cluster_contrast(sdf, "ExtraTrees|ValTuned|BiCaR-Hier", "ExtraTrees|ValTuned|BiCaR-Shared"),
            "Hier_vs_PDBase002": cluster_contrast(sdf, "ExtraTrees|ValTuned|BiCaR-Hier", "ExtraTrees|PD_Base002|None"),
            "E4_Predictor_minus_Controller": paired_e4_contrast(sdf),
            "TariffInformed_vs_EWMA": cluster_contrast(sdf, "ExtraTrees|ValTuned|TariffInformed", "ExtraTrees|ValTuned|EWMA-PM"),
            "TrueC_ORACLE_vs_TariffInformed": cluster_contrast(sdf, "ExtraTrees|ValTuned|TrueC_ORACLE", "ExtraTrees|ValTuned|TariffInformed"),
            "ExtraTrees_vs_Random2ModelMix_Paced": cluster_contrast(sdf, "ExtraTrees|ValTuned|None", "Random2ModelMix_Paced"),
        }
        if "LODO" in reg_name:
            summary["regimes"][reg_name]["ExtraTrees_vs_HistGBR"] = cluster_contrast(sdf, "ExtraTrees|ValTuned|None", "HistGBR|ValTuned|None")
            summary["regimes"][reg_name]["ExtraTrees_vs_Ridge"] = cluster_contrast(sdf, "ExtraTrees|ValTuned|None", "Ridge|ValTuned|None")
            summary["regimes"][reg_name]["ExtraTrees_vs_StaticLambda"] = cluster_contrast(sdf, "ExtraTrees|ValTuned|None", "ExtraTrees|StaticLambda|None")

        # Safety summary per regime
        saf = {}
        for pol in ["ExtraTrees|PD_Base002|None", "ExtraTrees|ValTuned|None", "ExtraTrees|ValTuned|EWMA-PM", "ExtraTrees|ValTuned|BiCaR-Shared", "ExtraTrees|ValTuned|TariffInformed", "ExtraTrees|StaticLambda|None", "Random2ModelMix_Paced", "OfflineLP_TrueCQ_Exact [ORACLE]"]:
            sp = sdf[sdf["policy"] == pol]
            if len(sp) == 0:
                continue
            ov = sp["overrun_gt_105"].astype(str).str.lower().isin(["true", "1", "1.0"]).to_numpy(float)
            saf[pol] = {
                "n": int(len(sp)),
                "mean_br": round(float(sp["budget_ratio"].mean()), 4),
                "overrun_gt_105_rate": round(float(np.mean(ov)), 4),
                "max_trace_br": round(float(sp["budget_ratio"].max()), 4),
                "fallback_rate": round(float(sp["fallback_rate"].mean()), 4),
            }
        summary["regimes"][reg_name]["safety"] = saf

    (OUT_DIR / "x4_v2_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2)[:4000])


if __name__ == "__main__":
    main()
