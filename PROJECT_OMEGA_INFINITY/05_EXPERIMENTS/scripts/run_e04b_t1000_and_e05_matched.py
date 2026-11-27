#!/usr/bin/env python3
"""
Secondary Extension (`E04b` Long-Horizon T=1000 + `E05b` 5-Knot Matched-Spend Absorption Check):
Enabled cleanly by expanded storage while strictly preserving `prereg.yaml` SHA-256 locks and zero overlap.
"""
from __future__ import annotations

import json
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
    select_train_only_shock,
)
from run_e04_fresh_confirmation import budget_from_train_quantiles, tune_eta_on_val

OUT_DIR = ROOT / "PROJECT_OMEGA_INFINITY" / "05_EXPERIMENTS" / "results"
SEEDS = [404, 505, 606]
BFS = [0.10, 0.20, 0.35, 0.50, 0.70]
T_LONG = 1000


def main() -> None:
    t0 = time.perf_counter()
    e04b_rows: List[Dict[str, object]] = []
    e05b_rows: List[Dict[str, object]] = []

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

            rng_v = np.random.default_rng(seed * 4000 + fam_idx * 29 + 1)
            rng_t = np.random.default_rng(seed * 4000 + fam_idx * 29 + 2)
            v_sub = val_idx[rng_v.permutation(len(val_idx))[: min(400, len(val_idx))]]
            t_sub_long = te_idx[rng_t.permutation(len(te_idx))[:T_LONG]]
            t_sub_short = t_sub_long[:300]

            X_tr, [X_v, X_t_long] = build_causal_features(prompts[tr_idx], [prompts[v_sub], prompts[t_sub_long]])
            fit = fit_predictors_train_only(
                X_tr, [X_v, X_t_long], Q_all[tr_idx], C_all[tr_idx],
                out_all[tr_idx], in_all[tr_idx], domains[tr_idx], [domains[v_sub], domains[t_sub_long]],
                seed=seed, p_in_known=data["p_in"], p_out_known=data["p_out"],
            )
            pv, pt = fit["splits"]
            ones = np.ones(M, dtype=np.float64)
            shock = select_train_only_shock(Q_all[tr_idx], C_all[tr_idx])
            b_map = budget_from_train_quantiles(C_all[tr_idx], ones, BFS)
            eta_et = tune_eta_on_val(pv["Q"]["ExtraTrees"], pv["C_hat"], C_all[v_sub], Q_all[v_sub], b_map)
            eta_hsqrt = 0.002

            # E04b: ID_Stationary and ID_TariffShift at T=1000
            for reg_name, mult in [("ID_Stationary", ones), ("ID_TariffShift", shock)]:
                c_true_l = C_all[t_sub_long] * mult[None, :]
                c_tar_l = compute_public_tariff_informed_cost(
                    in_all[t_sub_long], pt["out_tok_hat"],
                    fit["p_in_per_1m"][None, :] * mult[None, :],
                    fit["p_out_per_1m"][None, :] * mult[None, :],
                )
                for bf, b in b_map.items():
                    for pol_name, ch, e_u, cm in [
                        ("PD_Base002|None", pt["C_hat"], 0.02, "identity"),
                        ("ValTuned|None", pt["C_hat"], eta_et, "identity"),
                        ("ValTuned|EWMA-PM", pt["C_hat"], eta_et, "ewma_pm"),
                        ("HorizSqrt|EWMA-PM", pt["C_hat"], eta_hsqrt, "ewma_pm"),
                        ("ValTuned|BiCaR-Shared", pt["C_hat"], eta_et, "bicar_shared"),
                        ("ValTuned|TariffInformed", c_tar_l, eta_et, "identity"),
                        ("ValTuned|TrueC_ORACLE", c_true_l, eta_et, "identity"),
                    ]:
                        if cm == "bicar_shared":
                            r = run_policy_unified(pt["Q"]["ExtraTrees"], ch, c_true_l, Q_all[t_sub_long], b, eta=e_u, calibrator_mode="bicar_shared", X_features=X_t_long)
                        else:
                            r = eval_ewma_with_diagnostics(pt["Q"]["ExtraTrees"], ch, c_true_l, Q_all[t_sub_long], b, eta=e_u, calibrator_mode=cm)
                        e04b_rows.append({
                            "family": fam_name, "regime": reg_name, "cluster_id": f"{fam_name}|ID_T1000",
                            "seed": seed, "bf": bf, "policy": pol_name, **r,
                        })

            # E05b: 5-Knot Matched-Spend Absorption Matrix (T=300 slice)
            rng_p = np.random.default_rng(seed * 700 + fam_idx * 13)
            eff_tr = np.mean(Q_all[tr_idx], axis=0) / np.maximum(np.mean(C_all[tr_idx], axis=0), 1e-12)
            act_arm = int(np.argmax(eff_tr))
            exp_arm = int(np.argmax(np.mean(Q_all[tr_idx], axis=0)))
            hike_m = ones.copy(); hike_m[act_arm] = 5.0
            cut_m = ones.copy(); cut_m[exp_arm] = 0.15

            scen_list = [
                ("uniform_kappa_0.5", np.full((300, M), 0.5)),
                ("uniform_kappa_2.0", np.full((300, M), 2.0)),
                ("uniform_kappa_4.0", np.full((300, M), 4.0)),
                ("hetero_arm_sigma_0.25", np.tile(np.exp(rng_p.normal(0.0, 0.25, size=M)), (300, 1))),
                ("hetero_arm_sigma_0.5", np.tile(np.exp(rng_p.normal(0.0, 0.5, size=M)), (300, 1))),
                ("hetero_arm_sigma_1.0", np.tile(np.exp(rng_p.normal(0.0, 1.0, size=M)), (300, 1))),
                ("iid_noise_sigma_0.5", np.exp(rng_p.normal(0.0, 0.5, size=(300, M)))),
                ("active_hike_5x", np.tile(hike_m, (300, 1))),
                ("unselected_cut_015x", np.tile(cut_m, (300, 1))),
            ]
            qh_s = pt["Q"]["ExtraTrees"][:300]
            ch_s = pt["C_hat"][:300]
            X_t_s = X_t_long[:300]
            for sc_name, mult_mat in scen_list:
                c_tr_sc = C_all[t_sub_short] * mult_mat
                c_tar_sc = compute_public_tariff_informed_cost(
                    in_all[t_sub_short], pt["out_tok_hat"][:300],
                    fit["p_in_per_1m"][None, :] * np.mean(mult_mat, axis=0)[None, :],
                    fit["p_out_per_1m"][None, :] * np.mean(mult_mat, axis=0)[None, :],
                )
                c_min_sc = float(np.mean(np.min(c_tr_sc, axis=1)))
                c_max_sc = float(np.mean(np.max(c_tr_sc, axis=1)))
                for bf in BFS:
                    b_sc = c_min_sc + bf * (c_max_sc - c_min_sc)
                    for pol_name, cu, cm in [
                        ("None_Tuned", ch_s, "identity"),
                        ("EWMA-PM", ch_s, "ewma_pm"),
                        ("BiCaR-Shared", ch_s, "bicar_shared"),
                        ("TariffInformed", c_tar_sc, "identity"),
                        ("TrueC_ORACLE", c_tr_sc, "identity"),
                    ]:
                        if cm == "bicar_shared":
                            r = run_policy_unified(qh_s, cu, c_tr_sc, Q_all[t_sub_short], b_sc, eta=0.005, calibrator_mode="bicar_shared", X_features=X_t_s)
                        else:
                            r = eval_ewma_with_diagnostics(qh_s, cu, c_tr_sc, Q_all[t_sub_short], b_sc, eta=0.005, calibrator_mode=cm)
                        e05b_rows.append({
                            "family": fam_name, "seed": seed, "scenario": sc_name, "bf": bf, "policy": pol_name, **r,
                        })

        # LODO T=1000 on LLMRouterBench large domains (>=1000 rows)
        if fam_name == "LLMRouterBench-Untouched20":
            for dom_idx, ood_dom in enumerate(["meld", "korbench", "bbh"]):
                ood_idx = np.where(domains == ood_dom)[0]
                src_idx = np.where(domains != ood_dom)[0]
                for seed in SEEDS:
                    sss_l = StratifiedShuffleSplit(n_splits=1, test_size=0.25, random_state=seed + dom_idx)
                    tr_r, val_r = next(sss_l.split(np.zeros(len(src_idx)), domains[src_idx]))
                    l_tr, l_val = src_idx[tr_r], src_idx[val_r]
                    rng_lt = np.random.default_rng(seed * 5000 + dom_idx * 31)
                    lt_sub = ood_idx[rng_lt.permutation(len(ood_idx))[:T_LONG]]
                    lv_sub = l_val[: min(400, len(l_val))]
                    X_ltr, [X_lv, X_lt] = build_causal_features(prompts[l_tr], [prompts[lv_sub], prompts[lt_sub]])
                    fit_l = fit_predictors_train_only(
                        X_ltr, [X_lv, X_lt], Q_all[l_tr], C_all[l_tr],
                        out_all[l_tr], in_all[l_tr], domains[l_tr], [domains[lv_sub], domains[lt_sub]],
                        seed=seed + dom_idx, p_in_known=data["p_in"], p_out_known=data["p_out"],
                    )
                    pv_l, pt_l = fit_l["splits"]
                    shock_l = select_train_only_shock(Q_all[l_tr], C_all[l_tr])
                    b_map_l = budget_from_train_quantiles(C_all[l_tr], np.ones(M), BFS)
                    eta_l = tune_eta_on_val(pv_l["Q"]["ExtraTrees"], pv_l["C_hat"], C_all[lv_sub], Q_all[lv_sub], b_map_l)
                    c_true_l = C_all[lt_sub] * shock_l[None, :]
                    c_tar_l = compute_public_tariff_informed_cost(
                        in_all[lt_sub], pt_l["out_tok_hat"],
                        fit_l["p_in_per_1m"][None, :] * shock_l[None, :],
                        fit_l["p_out_per_1m"][None, :] * shock_l[None, :],
                    )
                    for bf, b in b_map_l.items():
                        for pol_name, ch, e_u, cm in [
                            ("PD_Base002|None", pt_l["C_hat"], 0.02, "identity"),
                            ("ValTuned|None", pt_l["C_hat"], eta_l, "identity"),
                            ("ValTuned|EWMA-PM", pt_l["C_hat"], eta_l, "ewma_pm"),
                            ("HorizSqrt|EWMA-PM", pt_l["C_hat"], 0.002, "ewma_pm"),
                            ("ValTuned|BiCaR-Shared", pt_l["C_hat"], eta_l, "bicar_shared"),
                            ("ValTuned|TariffInformed", c_tar_l, eta_l, "identity"),
                            ("ValTuned|TrueC_ORACLE", c_true_l, eta_l, "identity"),
                        ]:
                            if cm == "bicar_shared":
                                r = run_policy_unified(pt_l["Q"]["ExtraTrees"], ch, c_true_l, Q_all[lt_sub], b, eta=e_u, calibrator_mode="bicar_shared", X_features=X_lt)
                            else:
                                r = eval_ewma_with_diagnostics(pt_l["Q"]["ExtraTrees"], ch, c_true_l, Q_all[lt_sub], b, eta=e_u, calibrator_mode=cm)
                            e04b_rows.append({
                                "family": fam_name, "regime": "LODO_TariffShift_T1000", "cluster_id": f"{fam_name}|{ood_dom}_T1000",
                                "seed": seed, "bf": bf, "policy": pol_name, **r,
                            })

    df4b = pd.DataFrame(e04b_rows)
    df5b = pd.DataFrame(e05b_rows)
    df4b.to_csv(OUT_DIR / "e04b_t1000_curves.csv", index=False)
    df5b.to_csv(OUT_DIR / "e05b_matched_curves.csv", index=False)

    def summarize_matched(df_sub: pd.DataFrame, treat: str, ctrl: str) -> Dict[str, object]:
        by_c = {}
        for (cid, sd), g in df_sub.groupby(["cluster_id", "seed"]):
            g1, g0 = g[g["policy"] == treat], g[g["policy"] == ctrl]
            if len(g1) < 2 or len(g0) < 2:
                continue
            ci = common_interval_multi_contrast({"1": (g1["mean_cost"].to_numpy(float), g1["mean_quality"].to_numpy(float)), "0": (g0["mean_cost"].to_numpy(float), g0["mean_quality"].to_numpy(float))})
            if ci["supported"]:
                by_c.setdefault(cid, []).append((ci["means_pp"]["1"] - ci["means_pp"]["0"], g["family"].iloc[0]))
        vals = np.array([float(np.mean([x[0] for x in v])) for v in by_c.values()])
        fams = [v[0][1] for v in by_c.values()]
        return cluster_and_family_inference(vals, fams, tost_margin=0.30, seed=20261127) if len(vals) else {"n_clusters": 0}

    e05b_matched = {}
    for sc, g_sc in df5b.groupby("scenario"):
        e05b_matched[sc] = {}
        for pol in ["EWMA-PM", "BiCaR-Shared", "TariffInformed", "TrueC_ORACLE"]:
            deltas = []
            for (fam, sd), g in g_sc.groupby(["family", "seed"]):
                g1, g0 = g[g["policy"] == pol], g[g["policy"] == "None_Tuned"]
                ci = common_interval_multi_contrast({"1": (g1["mean_cost"].to_numpy(float), g1["mean_quality"].to_numpy(float)), "0": (g0["mean_cost"].to_numpy(float), g0["mean_quality"].to_numpy(float))})
                if ci["supported"]:
                    deltas.append(ci["means_pp"]["1"] - ci["means_pp"]["0"])
            e05b_matched[sc][pol] = round(float(np.mean(deltas)), 4) if deltas else float("nan")

    out = {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "e04b_t1000": {
            "id_stat_ewma_vs_none": summarize_matched(df4b[df4b["regime"] == "ID_Stationary"], "ValTuned|EWMA-PM", "ValTuned|None"),
            "id_shift_ewma_vs_none": summarize_matched(df4b[df4b["regime"] == "ID_TariffShift"], "ValTuned|EWMA-PM", "ValTuned|None"),
            "lodo_shift_ewma_vs_none": summarize_matched(df4b[df4b["regime"] == "LODO_TariffShift_T1000"], "ValTuned|EWMA-PM", "ValTuned|None"),
            "lodo_shift_tariff_vs_ewma": summarize_matched(df4b[df4b["regime"] == "LODO_TariffShift_T1000"], "ValTuned|TariffInformed", "ValTuned|EWMA-PM"),
            "lodo_shift_val_vs_pdbase": summarize_matched(df4b[df4b["regime"] == "LODO_TariffShift_T1000"], "ValTuned|None", "PD_Base002|None"),
            "lodo_shift_hsqrt_vs_val": summarize_matched(df4b[df4b["regime"] == "LODO_TariffShift_T1000"], "HorizSqrt|EWMA-PM", "ValTuned|EWMA-PM"),
        },
        "e05b_matched_spend_pp": e05b_matched,
    }
    (OUT_DIR / "e04b_e05b_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
