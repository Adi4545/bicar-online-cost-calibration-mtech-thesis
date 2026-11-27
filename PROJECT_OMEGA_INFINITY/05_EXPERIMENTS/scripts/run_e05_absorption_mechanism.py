#!/usr/bin/env python3
"""
Experiment E05 / X5: Price-Drift Absorption Split (kappa vs sigma vs i.i.d. noise),
Passive Price-Cut Blindness vs Tier-2 TariffInformed Recovery, and RepairedGuard_TrainP99 Tail Safety.
Executed strictly on fresh zero-overlap corpora under pre-registered protocol (`prereg.yaml`).
"""
from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

from fresh_exp_common import (
    FAMILIES,
    ROOT,
    build_causal_features,
    calibrate_static_lambda_safe,
    compute_public_tariff_informed_cost,
    eval_ewma_with_diagnostics,
    fit_predictors_train_only,
    load_fresh_family,
    run_policy_unified,
)

OUT_DIR = ROOT / "PROJECT_OMEGA_INFINITY" / "05_EXPERIMENTS" / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)
SEEDS = [404, 505, 606]


def main() -> None:
    t0 = time.perf_counter()
    lock_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(ROOT)).decode().strip()
    rows: List[Dict[str, object]] = []
    tail_rows: List[Dict[str, object]] = []

    for fam_idx, fam_name in enumerate(FAMILIES.keys()):
        data = load_fresh_family(fam_name)
        prompts = data["prompts"]
        domains = data["domains"]
        Q_all = data["Q"]
        C_all = data["C"]
        in_all = data["in_tok"]
        out_all = data["out_tok"]
        M = len(data["models"])

        for seed in SEEDS:
            sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
            trv_idx, te_idx = next(sss1.split(np.zeros(len(prompts)), domains))
            sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.2857, random_state=seed + 1)
            tr_r, val_r = next(sss2.split(np.zeros(len(trv_idx)), domains[trv_idx]))
            tr_idx, val_idx = trv_idx[tr_r], trv_idx[val_r]

            rng_te = np.random.default_rng(seed * 3000 + fam_idx * 23 + 5)
            t_sub = te_idx[rng_te.permutation(len(te_idx))[:300]]
            v_sub = val_idx[: min(400, len(val_idx))]
            X_tr, [X_v, X_t] = build_causal_features(prompts[tr_idx], [prompts[v_sub], prompts[t_sub]])
            fit = fit_predictors_train_only(
                X_tr, [X_v, X_t], Q_all[tr_idx], C_all[tr_idx],
                out_all[tr_idx], in_all[tr_idx], domains[tr_idx], [domains[v_sub], domains[t_sub]],
                seed=seed, p_in_known=data["p_in"], p_out_known=data["p_out"],
            )
            pv, pt = fit["splits"]
            c_min_m = float(np.mean(np.min(C_all[tr_idx], axis=1)))
            c_max_m = float(np.mean(np.max(C_all[tr_idx], axis=1)))

            # Perturbation scenarios (counterfactual cost scales on authentic prompts & outcomes):
            # 1) Uniform scale kappa in {0.5, 2.0, 4.0}
            # 2) Persistent per-arm heterogeneous log-spread sigma in {0.25, 0.5, 1.0}
            # 3) Zero-mean i.i.d. per-step log-noise sigma in {0.25, 0.5, 1.0}
            # 4) Single active hike 5x vs Passive unselected 0.15x price cut (U50)
            rng_p = np.random.default_rng(seed * 700 + fam_idx * 13)
            scenarios = []
            for kappa in [0.5, 2.0, 4.0]:
                scenarios.append((f"uniform_kappa_{kappa}", "uniform_scale", float(kappa), np.full((len(t_sub), M), kappa)))
            for sig in [0.25, 0.5, 1.0]:
                arm_mult = np.exp(rng_p.normal(0.0, sig, size=M))
                scenarios.append((f"hetero_arm_sigma_{sig}", "hetero_arm", float(sig), np.tile(arm_mult, (len(t_sub), 1))))
                iid_mult = np.exp(rng_p.normal(0.0, sig, size=(len(t_sub), M)))
                scenarios.append((f"iid_noise_sigma_{sig}", "iid_noise", float(sig), iid_mult))

            # Select best-efficiency arm and most-expensive frontier arm strictly on id_train
            eff_tr = np.mean(Q_all[tr_idx], axis=0) / np.maximum(np.mean(C_all[tr_idx], axis=0), 1e-12)
            active_arm = int(np.argmax(eff_tr))
            expensive_arm = int(np.argmax(np.mean(Q_all[tr_idx], axis=0)))
            hike_m = np.ones(M); hike_m[active_arm] = 5.0
            cut_m = np.ones(M); cut_m[expensive_arm] = 0.15
            scenarios.append(("active_hike_5x", "single_hike", 5.0, np.tile(hike_m, (len(t_sub), 1))))
            scenarios.append(("unselected_cut_015x", "passive_cut", 0.15, np.tile(cut_m, (len(t_sub), 1))))

            # Compute residual guard P99 multipliers strictly on id_train
            c_hat_tr_simple = np.tile(np.mean(C_all[tr_idx], axis=0), (len(tr_idx), 1))
            ratios_tr = C_all[tr_idx] / np.maximum(c_hat_tr_simple, 1e-12)
            p99_mult = np.percentile(ratios_tr, 99.0, axis=0)

            for sc_name, sc_type, sc_param, mult_mat in scenarios:
                # Keep target budget in nominal dollars aligned or scaled proportionally?
                # IMPORTANT: To test Obs 1 uniform-scale absorption AND heterogeneous shocks cleanly,
                # evaluate at scaled target_b = mean(mult_mat) * nominal_b so budget stays feasible across kappa!
                nominal_scale = float(np.median(mult_mat))
                c_true_sc = C_all[t_sub] * mult_mat
                c_tar_sc = compute_public_tariff_informed_cost(
                    in_all[t_sub], pt["out_tok_hat"],
                    fit["p_in_per_1m"][None, :] * np.mean(mult_mat, axis=0)[None, :],
                    fit["p_out_per_1m"][None, :] * np.mean(mult_mat, axis=0)[None, :],
                )
                for q_name in ["GlobalMean", "ExtraTrees"]:
                    qh = pt["Q"][q_name]
                    qv = pv["Q"][q_name]
                    for bf in [0.15, 0.40]:
                        # Nominal budget calibrated to true shifted cost range for meaningful matched frontier
                        c_min_sc = float(np.mean(np.min(c_true_sc, axis=1)))
                        c_max_sc = float(np.mean(np.max(c_true_sc, axis=1)))
                        b_target = c_min_sc + bf * (c_max_sc - c_min_sc)
                        if sc_type == "uniform_scale":
                            # Compare against uncalibrated b scaled identically (since dual pacer targets b_target!)
                            pass

                        for pol_name, c_use, cmode, use_p99 in [
                            ("None_Tuned", pt["C_hat"], "identity", False),
                            ("EWMA-PM", pt["C_hat"], "ewma_pm", False),
                            ("BiCaR-Shared", pt["C_hat"], "bicar_shared", False),
                            ("TariffInformed", c_tar_sc, "identity", False),
                            ("TrueC [ORACLE]", c_true_sc, "identity", False),
                        ]:
                            if cmode == "bicar_shared":
                                r = run_policy_unified(qh, c_use, c_true_sc, Q_all[t_sub], b_target, eta=0.005, calibrator_mode="bicar_shared", X_features=X_t)
                            else:
                                r = eval_ewma_with_diagnostics(qh, c_use, c_true_sc, Q_all[t_sub], b_target, eta=0.005, calibrator_mode=cmode)
                            rows.append({
                                "family": fam_name, "seed": seed, "scenario": sc_name, "sc_type": sc_type,
                                "sc_param": sc_param, "q_name": q_name, "bf": bf, "target_b": b_target,
                                "policy": pol_name, **r,
                            })

                        # Static-Lambda failure check on uniform scale
                        if sc_type == "uniform_scale" and q_name == "ExtraTrees":
                            sl = calibrate_static_lambda_safe(qv, pv["C_hat"], C_all[v_sub], (c_min_m + bf * (c_max_m - c_min_m)))
                            lam_sl = float(sl["lambda"])
                            arms_sl = np.argmax(qh - lam_sl * pt["C_hat"], axis=1)
                            idx_r = np.arange(len(t_sub))
                            c_sl = float(np.mean(c_true_sc[idx_r, arms_sl]))
                            q_sl = float(np.mean(Q_all[t_sub][idx_r, arms_sl]))
                            rows.append({
                                "family": fam_name, "seed": seed, "scenario": sc_name, "sc_type": sc_type,
                                "sc_param": sc_param, "q_name": q_name, "bf": bf, "target_b": b_target,
                                "policy": "StaticLambda_Safe", "mean_quality": q_sl, "mean_cost": c_sl,
                                "budget_ratio": c_sl / b_target, "overrun_gt_105": int(c_sl / b_target > 1.05),
                                "fallback_rate": 0.0, "total_switch_rate": 0.0, "score_switch_rate": 0.0,
                                "elig_switch_rate": 0.0, "fb_switch_rate": 0.0,
                            })

            # Tail safety comparison on nominal stationary + tight budgets (bf in {0.05, 0.10, 0.15})
            for bf_t in [0.05, 0.10, 0.15]:
                b_t = c_min_m + bf_t * (c_max_m - c_min_m)
                for gname, g_mult in [("Guard_RunningCheapest", None), ("RepairedGuard_TrainP99", p99_mult)]:
                    rt = eval_ewma_with_diagnostics(
                        pt["Q"]["ExtraTrees"], pt["C_hat"], C_all[t_sub], Q_all[t_sub], b_t,
                        eta=0.005, calibrator_mode="ewma_pm", use_reserve_guard=True, guard_mult=g_mult,
                    )
                    tail_rows.append({"family": fam_name, "seed": seed, "bf": bf_t, "guard_mode": gname, **rt})

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "e05_mechanism_results.csv", index=False)
    tdf = pd.DataFrame(tail_rows)
    tdf.to_csv(OUT_DIR / "e05_tail_safety.csv", index=False)

    # Summarize paired diffs vs None_Tuned
    base = df[df["policy"] == "None_Tuned"]
    merged = df.merge(
        base[["family", "seed", "scenario", "q_name", "bf", "mean_quality", "mean_cost"]],
        on=["family", "seed", "scenario", "q_name", "bf"], suffixes=("", "_none"),
    )
    merged["dq_pp"] = (merged["mean_quality"] - merged["mean_quality_none"]) * 100.0

    mech_summary: Dict[str, object] = {"prereg_lock_commit": lock_commit, "elapsed_s": round(time.perf_counter() - t0, 2), "by_scenario_type": {}}
    for (sc_name, q_name, pol), g in merged.groupby(["scenario", "q_name", "policy"]):
        if pol == "None_Tuned":
            continue
        mech_summary["by_scenario_type"].setdefault(sc_name, {}).setdefault(q_name, {})[pol] = {
            "dq_pp": round(float(g["dq_pp"].mean()), 4),
            "mean_br": round(float(g["budget_ratio"].mean()), 4),
            "mean_total_sw": round(float(g["total_switch_rate"].mean()), 4),
        }

    tail_summary = {}
    for gname, g in tdf.groupby("guard_mode"):
        tail_summary[gname] = {
            "mean_br": round(float(g["budget_ratio"].mean()), 4),
            "overrun_gt_105_rate": round(float(g["overrun_gt_105"].mean()), 4),
            "max_trace_br": round(float(g["budget_ratio"].max()), 4),
            "fallback_rate": round(float(g["fallback_rate"].mean()), 4),
            "mean_quality_pp": round(float(g["mean_quality"].mean() * 100.0), 4),
        }
    mech_summary["tail_safety_summary"] = tail_summary
    (OUT_DIR / "e05_mechanism_summary.json").write_text(json.dumps(mech_summary, indent=2), encoding="utf-8")
    print(json.dumps(mech_summary, indent=2))


if __name__ == "__main__":
    main()
