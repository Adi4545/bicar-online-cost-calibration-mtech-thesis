#!/usr/bin/env python3
"""
Clean Pre-Registered X5_v2 (`DEV-07`, `prereg_v2_amendment.yaml`):
Fixes ALL defects from PR #2's `E05`/`E05b`:
1. Evaluates across ALL 15 LODO clusters x 3 fresh seeds `[404, 505, 606]` (`n=15`, fixing `N9`).
2. Part A (Soft-Budget Absorption Split): holds nominal `C_true` & ex-ante `b_nom` FIXED while perturbing
   `C_hat_in`: uniform misprediction `kappa in {0.5, 2.0, 4.0}` (`C_hat / kappa`), zero-centered hetero spread
   `sigma in {0.25, 0.5, 1.0}`, i.i.d. per-step noise `sigma in {0.25, 0.5, 1.0}` (with LEAK-FREE
   `TariffInformed` knowing only base mult=1.0, zero realized-noise leak), plus counterfactual `active_hike_5x`
   and `unselected_cut_015x`. Compares `StaticLambda_Safe`, `None_Tuned`, `EWMA-PM`, `BiCaR-Shared`,
   `TariffInformed`, and `TrueC [ORACLE]` at exact common spend (`eta` tuned on `id_val`).
3. Part B (HINDSIGHT-ADMISSION DIAGNOSTIC, formerly 'Hard-Stop Budget Arm'; it checks the realised bill
   c_t before admitting a call, so it is NOT deployable — see src/routing/ex_ante_cap.py): enforces halting
   (`if spent + c_t > B_total: halt, q=0` -> `budget_ratio <= 1.0` strictly on 100% of traces) across all 15 LODO
   clusters at `bf in {0.15, 0.30}` comparing `None_Tuned`, `EWMA-PM`, `RepairedGuard_TrainP99`,
   `TariffInformed`, and `TrueC [ORACLE]`.
"""
from __future__ import annotations

import json
import subprocess
import time
from typing import Dict, List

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
)
from router_repaired import PerModelEWMA, _pick_on_state
from run_x4_v2_clean import ALL_DOMAINS, ex_ante_target_budget_grid, tune_eta_pair_on_val

import os
# Output dir is configurable so reruns never overwrite committed results (BICAR_OUT_DIR).
from pathlib import Path as _P
OUT_DIR = _P(os.environ["BICAR_OUT_DIR"]) if os.environ.get("BICAR_OUT_DIR") else ROOT / "PROJECT_OMEGA_INFINITY" / "05_EXPERIMENTS" / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)
SEEDS = [404, 505, 606]
BFS = [0.10, 0.20, 0.35, 0.50, 0.70]
T_LODO = 290


def run_hard_stop_router(
    q_hat: np.ndarray,
    c_hat: np.ndarray,
    c_true: np.ndarray,
    q_true: np.ndarray,
    target_avg_budget: float,
    eta: float,
    calibrator_mode: str = "identity",
    guard_mult: np.ndarray | None = None,
) -> Dict[str, object]:
    """
    Strict hard-stop budget simulator (`ADP-HT` / N3 scope test):
    If chosen call's realized cost `spent + c_t > B_total`, service STOPS immediately (0 quality on remaining queries),
    guaranteeing `budget_ratio <= 1.0` strictly on every trajectory.
    """
    T, M = q_hat.shape
    b = float(target_avg_budget)
    B_total = b * T
    lam_max = 100.0 / max(b, 1e-6)
    g_mult = np.ones(M, dtype=np.float64) if guard_mult is None else np.asarray(guard_mult, dtype=np.float64)
    cal = PerModelEWMA(M, gamma=0.95, reg=2.0) if calibrator_mode == "ewma_pm" else None

    lam = 0.0
    spent = 0.0
    running_cheapest = float(np.min(c_hat[0]))
    seen_min_real = running_cheapest
    q_sum = 0.0
    n_served = 0

    for t in range(T):
        c_eff = cal.predict(c_hat[t]) if cal is not None else c_hat[t]
        c_guard = c_eff * g_mult
        rem = B_total - spent
        res_u = max(0.0, min(running_cheapest, seen_min_real))
        aff_t = rem - max(T - 1 - t, 0) * res_u
        arm, _, _ = _pick_on_state(q_hat[t], c_eff, c_guard, lam, aff_t)
        c_t = float(c_true[t, arm])
        if spent + c_t > B_total + 1e-12:
            # Strict hard stop: money ran out
            break
        spent += c_t
        q_sum += float(q_true[t, arm])
        n_served += 1
        seen_min_real = min(seen_min_real, c_t)
        running_cheapest = min(running_cheapest, float(np.min(c_eff)))
        lam = float(np.clip(lam + (eta / (max(b, 1e-6) ** 2)) * (c_t - b), 0.0, lam_max))
        if cal is not None:
            cal.update(arm, float(c_hat[t, arm]), c_t)

    return {
        "hard_stop_quality": q_sum / T,
        "completion_rate": n_served / T,
        "budget_ratio": (spent / T) / b,
    }


def main() -> None:
    t0 = time.perf_counter()
    lock_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(ROOT)).decode().strip()
    soft_rows: List[Dict[str, object]] = []
    hs_rows: List[Dict[str, object]] = []

    for fam_idx, fam_name in enumerate(FAMILIES.keys()):
        data = load_fresh_family(fam_name)
        prompts, domains, Q_all, C_all = data["prompts"], data["domains"], data["Q"], data["C"]
        in_all, out_all = data["in_tok"], data["out_tok"]
        M = len(data["models"])
        dom_list = ALL_DOMAINS[fam_name]

        for seed in SEEDS:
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
                b_map_val = ex_ante_target_budget_grid(pv_l["C_hat"], BFS)
                b_map_nom = ex_ante_target_budget_grid(pt_l["C_hat"], BFS)

                eta_none = tune_eta_pair_on_val(pv_l["Q"]["ExtraTrees"], pv_l["C_hat"], C_all[lv_sub], Q_all[lv_sub], X_lv, b_map_val, "identity")
                eta_ewma = tune_eta_pair_on_val(pv_l["Q"]["ExtraTrees"], pv_l["C_hat"], C_all[lv_sub], Q_all[lv_sub], X_lv, b_map_val, "ewma_pm")
                eta_bicar = tune_eta_pair_on_val(pv_l["Q"]["ExtraTrees"], pv_l["C_hat"], C_all[lv_sub], Q_all[lv_sub], X_lv, b_map_val, "bicar_shared")

                # Compute TrainP99 multipliers strictly on source training split
                c_hat_tr_m = np.tile(np.mean(C_all[l_tr], axis=0), (len(l_tr), 1))
                p99_mult = np.percentile(C_all[l_tr] / np.maximum(c_hat_tr_m, 1e-12), 99.0, axis=0)

                rng_p = np.random.default_rng(seed * 700 + fam_idx * 13 + dom_idx)
                eff_tr = np.mean(Q_all[l_tr], axis=0) / np.maximum(np.mean(C_all[l_tr], axis=0), 1e-12)
                act_arm = int(np.argmax(eff_tr))
                exp_arm = int(np.argmax(np.mean(Q_all[l_tr], axis=0)))
                hike_m = np.ones(M); hike_m[act_arm] = 5.0
                cut_m = np.ones(M); cut_m[exp_arm] = 0.15
                c_tar_base = compute_public_tariff_informed_cost(in_all[lt_sub], pt_l["out_tok_hat"], fit_l["p_in_per_1m"][None, :], fit_l["p_out_per_1m"][None, :])
                c_tar_hike = compute_public_tariff_informed_cost(in_all[lt_sub], pt_l["out_tok_hat"], fit_l["p_in_per_1m"][None, :] * hike_m[None, :], fit_l["p_out_per_1m"][None, :] * hike_m[None, :])
                c_tar_cut = compute_public_tariff_informed_cost(in_all[lt_sub], pt_l["out_tok_hat"], fit_l["p_in_per_1m"][None, :] * cut_m[None, :], fit_l["p_out_per_1m"][None, :] * cut_m[None, :])

                # Build scenarios holding C_true and b_nom FIXED on misprediction perturbations (DEV-07)
                scens = []
                for kappa in [0.5, 2.0, 4.0]:
                    # Uniform misprediction in C_hat_in (so C_true / C_hat_in ~ kappa) while C_true & b_nom stay fixed
                    scens.append((f"uniform_kappa_{kappa}", pt_l["C_hat"] / kappa, C_all[lt_sub], c_tar_base, True, False))
                for sig in [0.25, 0.5, 1.0]:
                    raw_eps = rng_p.normal(0.0, sig, size=M)
                    centered_m = np.exp(raw_eps - np.mean(raw_eps))
                    scens.append((f"hetero_arm_sigma_{sig}", pt_l["C_hat"] / centered_m[None, :], C_all[lt_sub], c_tar_base, True, False))
                    iid_m = np.exp(rng_p.normal(0.0, sig, size=(len(lt_sub), M)))
                    # Leak-free TariffInformed: uses ONLY base tariff mult=1.0, never sees iid_m
                    scens.append((f"iid_noise_sigma_{sig}", pt_l["C_hat"] * iid_m, C_all[lt_sub], c_tar_base, True, False))
                scens.append(("active_hike_5x", pt_l["C_hat"], C_all[lt_sub] * hike_m[None, :], c_tar_hike, True, True))
                scens.append(("unselected_cut_015x", pt_l["C_hat"], C_all[lt_sub] * cut_m[None, :], c_tar_cut, True, True))

                qh = pt_l["Q"]["ExtraTrees"]
                for sc_name, c_hat_in, c_true_sc, c_tar_sc, is_cf, is_tariff_shift in scens:
                    for bf, b_nom in b_map_nom.items():
                        for pname, cu, e_u, cm in [
                            ("None_Tuned", c_hat_in, eta_none, "identity"),
                            ("EWMA-PM", c_hat_in, eta_ewma, "ewma_pm"),
                            ("BiCaR-Shared", c_hat_in, eta_bicar, "bicar_shared"),
                            ("TariffInformed", c_tar_sc, eta_none, "identity"),
                            ("TrueC [ORACLE]", c_true_sc, eta_none, "identity"),
                        ]:
                            if cm == "bicar_shared":
                                r = run_policy_unified(qh, cu, c_true_sc, Q_all[lt_sub], b_nom, eta=e_u, calibrator_mode="bicar_shared", X_features=X_lt)
                            else:
                                r = eval_ewma_with_diagnostics(qh, cu, c_true_sc, Q_all[lt_sub], b_nom, eta=e_u, calibrator_mode=cm)
                            soft_rows.append({"family": fam_name, "cluster_id": f"{fam_name}|{ood_dom}", "seed": seed, "scenario": sc_name, "bf": bf, "policy": pname, "counterfactual": is_cf, **r})

                        if sc_name.startswith("uniform_kappa_"):
                            # StaticLambda calibrated at baseline id_val (before test-time kappa misprediction)
                            sl = calibrate_static_lambda_safe(pv_l["Q"]["ExtraTrees"], pv_l["C_hat"], C_all[lv_sub], b_map_val[bf], max_breakpoints=1200)
                            arms_sl = np.argmax(qh - float(sl["lambda"]) * c_hat_in, axis=1)
                            idx_r = np.arange(len(lt_sub))
                            c_sl = float(np.mean(c_true_sc[idx_r, arms_sl]))
                            q_sl = float(np.mean(Q_all[lt_sub][idx_r, arms_sl]))
                            soft_rows.append({"family": fam_name, "cluster_id": f"{fam_name}|{ood_dom}", "seed": seed, "scenario": sc_name, "bf": bf, "policy": "StaticLambda_Safe", "counterfactual": is_cf, "mean_quality": q_sl, "mean_cost": c_sl, "budget_ratio": c_sl / b_nom, "overrun_gt_105": int(c_sl / b_nom > 1.05), "fallback_rate": 0.0, "total_switch_rate": 0.0})

                # Part B: Hard-Stop Budget Arm (ADP-HT scope test) on LODO_Stationary and active_hike_5x
                for hs_reg, c_true_hs, c_tar_hs, is_cf in [
                    ("LODO_Stationary_HardStop", C_all[lt_sub], c_tar_base, False),
                    ("ActiveHike5x_HardStop", C_all[lt_sub] * hike_m[None, :], c_tar_hike, True),
                ]:
                    for bf_t in [0.15, 0.30]:
                        # 2026-12-09 fix: the legacy code used (b(0.20)+b(0.35))/2 == b(0.275) for the
                        # cell labelled bf=0.30. Default is now the exact linear interpolation at 0.30;
                        # set X5_LEGACY_BF030=1 to reproduce the committed (mislabelled) value.
                        if bf_t == 0.15:
                            b_t = b_map_nom[0.10] + (bf_t - 0.10) / 0.10 * (b_map_nom[0.20] - b_map_nom[0.10])
                        elif os.environ.get("X5_LEGACY_BF030") == "1":
                            b_t = (b_map_nom[0.20] + b_map_nom[0.35]) / 2.0
                        else:
                            b_t = b_map_nom[0.20] + (bf_t - 0.20) / 0.15 * (b_map_nom[0.35] - b_map_nom[0.20])
                        for hpol, ch_h, cm_h, gm_h, e_h in [
                            ("None_Tuned_HS", pt_l["C_hat"], "identity", None, eta_none),
                            ("EWMA-PM_HS", pt_l["C_hat"], "ewma_pm", None, eta_ewma),
                            ("RepairedGuard_TrainP99_HS", pt_l["C_hat"], "ewma_pm", p99_mult, eta_ewma),
                            ("TariffInformed_HS", c_tar_hs, "identity", None, eta_none),
                            ("TrueC_ORACLE_HS", c_true_hs, "identity", None, eta_none),
                        ]:
                            rh = run_hard_stop_router(qh, ch_h, c_true_hs, Q_all[lt_sub], b_t, eta=e_h, calibrator_mode=cm_h, guard_mult=gm_h)
                            hs_rows.append({"family": fam_name, "cluster_id": f"{fam_name}|{ood_dom}", "seed": seed, "hs_regime": hs_reg, "bf": bf_t, "policy": hpol, "counterfactual": is_cf, **rh})

    sdf = pd.DataFrame(soft_rows)
    hdf = pd.DataFrame(hs_rows)
    sdf.to_csv(OUT_DIR / "x5_v2_soft_curves.csv", index=False)
    hdf.to_csv(OUT_DIR / "x5_v2_hardstop.csv", index=False)

    soft_summary: Dict[str, object] = {}
    for sc_name, g_sc in sdf.groupby("scenario"):
        soft_summary[sc_name] = {"counterfactual": True}
        for pol in ["EWMA-PM", "BiCaR-Shared", "TariffInformed", "TrueC [ORACLE]", "StaticLambda_Safe"]:
            if pol not in set(g_sc["policy"]):
                continue
            by_c = {}
            for (cid, sd), g in g_sc.groupby(["cluster_id", "seed"]):
                g1 = g[g["policy"] == pol]
                g0 = g[g["policy"] == "None_Tuned"]
                if len(g1) < 2 or len(g0) < 2:
                    continue
                ci = common_interval_multi_contrast({"1": (g1["mean_cost"].to_numpy(float), g1["mean_quality"].to_numpy(float)), "0": (g0["mean_cost"].to_numpy(float), g0["mean_quality"].to_numpy(float))})
                if ci["supported"]:
                    by_c.setdefault(cid, []).append((ci["means_pp"]["1"] - ci["means_pp"]["0"], g["family"].iloc[0]))
            if not by_c:
                continue
            vals = np.array([float(np.mean([x[0] for x in v])) for v in by_c.values()])
            fams = [v[0][1] for v in by_c.values()]
            inf = cluster_and_family_inference(vals, fams, tost_margin=0.25, seed=20261127)
            sp = g_sc[g_sc["policy"] == pol]
            ov = sp["overrun_gt_105"].astype(str).str.lower().isin(["true", "1", "1.0"]).to_numpy(float)
            inf["mean_br"] = round(float(sp["budget_ratio"].mean()), 4)
            inf["overrun_gt_105_rate"] = round(float(np.mean(ov)), 4)
            inf["max_trace_br"] = round(float(sp["budget_ratio"].max()), 4)
            soft_summary[sc_name][pol] = inf

    hs_summary: Dict[str, object] = {}
    for hs_reg, g_h in hdf.groupby("hs_regime"):
        hs_summary[hs_reg] = {"counterfactual": "ActiveHike" in hs_reg}
        for pol, gp in g_h.groupby("policy"):
            hs_summary[hs_reg][pol] = {
                "mean_hard_stop_q_pp": round(float(gp["hard_stop_quality"].mean() * 100.0), 3),
                "mean_completion_pct": round(float(gp["completion_rate"].mean() * 100.0), 2),
                "max_br": round(float(gp["budget_ratio"].max()), 4),
            }

    out = {
        "prereg_amendment_commit": lock_commit,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "n_clusters": 15,
        "scope": "soft_budget_fixed_nominal_b_nom_plus_hard_stop_adp_ht_arm",
        "soft_absorption_vs_None_Tuned": soft_summary,
        "hard_stop_budget_arm": hs_summary,
    }
    (OUT_DIR / "x5_v2_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2)[:4000])


if __name__ == "__main__":
    main()
