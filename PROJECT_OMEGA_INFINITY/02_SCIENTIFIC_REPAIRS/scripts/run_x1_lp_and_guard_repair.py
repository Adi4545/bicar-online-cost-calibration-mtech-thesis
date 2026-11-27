#!/usr/bin/env python3
"""
E01 / X1 Re-run: Exact Offline LP Repair & Repaired Reserve Guard + Static Lambda Re-run
on Exact Archived v4 Folds (preserving original CSVs read-only).
Outputs strictly to PROJECT_OMEGA_INFINITY/02_SCIENTIFIC_REPAIRS/.
"""
from __future__ import annotations

import os
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

ROOT = Path("/Users/adityasharma/Downloads/my mtech thesis/omega_absolute")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "PROJECT_OMEGA_INFINITY" / "02_SCIENTIFIC_REPAIRS" / "src"))

from src.data.loaders import load_routerbench, load_sprout_with_tokens, make_lodo_splits
from src.routing.policies import build_stream
from omega_inf_v2.src.fresh_loaders_v2 import load_llmrouterbench_frontier
from omega_inf_v2.src.risk_control import compute_train_p99_guard
from omega_inf_v3.src.fresh_loaders_v3 import load_r2bench_routerarena, load_xroutebench_memory_ts
from omega_inf_v3.src.historical_tariffs_v3 import build_historical_tariff_stream

from omega_inf_v4.experiments.exp_causal_bottleneck_v4 import (
    BACKBONES,
    BUDGET_FRACS,
    HORIZONS,
    N_SEEDS,
    _prepare_fold_bundle,
    _split_50_15_35,
    _split_frontier_heldout25,
)
from lp_oracle_repaired import eval_threshold_policy_cost_tiebreak, solve_fractional_lp_exact
from router_repaired import run_repaired_router
from static_lambda_repaired import calibrate_static_lambda_safe


def _solve_fold_x1(ds_key: str) -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    fold_specs = []
    if ds_key == "SPROUT":
        ds, in_t, out_t, pin0, pout0 = load_sprout_with_tokens()
        fold_specs.append((
            "SPROUT-o3mini", "RAGBench", ds,
            make_lodo_splits(ds, "RAGBench", seed=202, train_frac=0.60, val_frac=0.20),
            202, in_t, out_t, pin0, pout0,
            [("ID", False, "none", None), ("A1_GPT4o_Cut", False, "hist", "SPROUT_Hist_Aug2024_GPT4o_Cut"),
             ("LODO_RAGBench", True, "none", None), ("LODO_RAGBench_5x", True, "sym5", None)],
        ))
    elif ds_key == "RouterBench_MBPP":
        ds = load_routerbench("0shot")
        fold_specs.append((
            "RouterBench-0shot", "MBPP", ds,
            make_lodo_splits(ds, "MBPP", seed=202, train_frac=0.60, val_frac=0.20),
            202, None, None, None, None,
            [("ID", False, "none", None), ("LODO_MBPP", True, "none", None), ("LODO_MBPP_5x", True, "sym5", None)],
        ))
    elif ds_key == "RouterBench_EntNLP":
        ds = load_routerbench("0shot")
        fold_specs.append((
            "RouterBench-0shot", "Enterprise-NLP", ds,
            make_lodo_splits(ds, "Enterprise-NLP", seed=202, train_frac=0.60, val_frac=0.20),
            202, None, None, None, None,
            [("LODO_EntNLP", True, "none", None)],
        ))
    elif ds_key == "Frontier":
        ds, in_t, out_t, _, _ = load_llmrouterbench_frontier(return_tokens=True)
        fold_specs.extend([
            ("LLMRouterBench-Frontier", "Held25_ID_A1", ds, _split_frontier_heldout25(ds, dev_seed=101),
             202, in_t, out_t, None, None,
             [("ID", False, "none", None), ("A1_MultiProvider", False, "hist", "MultiProvider_Hist_Combined")]),
            ("LLMRouterBench-Frontier", "hle", ds, make_lodo_splits(ds, "hle", seed=202, train_frac=0.60, val_frac=0.15),
             202, in_t, out_t, None, None,
             [("LODO_hle", True, "none", None), ("LODO_hle_5x", True, "sym5", None)]),
            ("LLMRouterBench-Frontier", "simpleqa", ds, make_lodo_splits(ds, "simpleqa", seed=202, train_frac=0.60, val_frac=0.15),
             202, in_t, out_t, None, None,
             [("LODO_simpleqa", True, "none", None)]),
        ])
    elif ds_key == "R2Bench":
        ds, in_t, out_t, _, _ = load_r2bench_routerarena(return_tokens=True)
        fold_specs.extend([
            ("R2-Bench-RouterArena", "ID_A1", ds, _split_50_15_35(ds, seed=202),
             202, in_t, out_t, None, None,
             [("ID", False, "none", None), ("A1_MultiProvider", False, "hist", "MultiProvider_Hist_Combined")]),
            ("R2-Bench-RouterArena", "MMLUPro", ds, make_lodo_splits(ds, "MMLUPro", seed=202, train_frac=0.60, val_frac=0.15),
             202, in_t, out_t, None, None,
             [("LODO_MMLUPro", True, "none", None), ("LODO_MMLUPro_5x", True, "sym5", None)]),
            ("R2-Bench-RouterArena", "OpenTDB", ds, make_lodo_splits(ds, "OpenTDB", seed=202, train_frac=0.60, val_frac=0.15),
             202, in_t, out_t, None, None,
             [("LODO_OpenTDB", True, "none", None)]),
        ])
    elif ds_key == "xRouteBench":
        ds, in_t, out_t, _, _ = load_xroutebench_memory_ts(return_tokens=True)
        fold_specs.extend([
            ("xRouteBench-MemoryTS", "ID_A1", ds, _split_50_15_35(ds, seed=202),
             202, in_t, out_t, None, None,
             [("ID", False, "none", None), ("A1_DeepSeek_Sep25", False, "hist", "Frontier_Hist_DeepSeek_Sep2025_UnifiedCut")]),
            ("xRouteBench-MemoryTS", "locomo", ds, make_lodo_splits(ds, "locomo", seed=202, train_frac=0.60, val_frac=0.15),
             202, in_t, out_t, None, None,
             [("LODO_locomo", True, "none", None), ("LODO_locomo_5x", True, "sym5", None)]),
            ("xRouteBench-MemoryTS", "timeseries", ds, make_lodo_splits(ds, "timeseries", seed=202, train_frac=0.60, val_frac=0.15),
             202, in_t, out_t, None, None,
             [("LODO_timeseries", True, "none", None)]),
        ])
    else:
        raise ValueError(ds_key)

    lp_rows: List[Dict[str, object]] = []
    guard_rows: List[Dict[str, object]] = []

    for ds_name, f_lbl, ds_obj, sp, s_seed, in_t, out_t, pin0, pout0, regs in fold_specs:
        fold = _prepare_fold_bundle(
            ds_name, f_lbl, ds_obj, sp, s_seed,
            best_q_method="ExtraTreesRegressor", best_q_cal="none",
            in_tok=in_t, out_tok=out_t, p_in_0=pin0, p_out_0=pout0,
        )
        pc, c0, s0 = fold["prior_c"], int(fold["c0"]), int(fold["s0"])
        models = list(ds_obj.model_names)
        hike_arm = int(fold["hike_arm"])

        for reg_name, is_lodo, shock_kind, hist_scen in regs:
            eval_sub = fold["sub_eval_oo"] if is_lodo else fold["sub_eval_id"]
            Q_base = (fold["Q_oo"] if is_lodo else fold["Q_te"])[eval_sub]
            C_base = (fold["C_oo"] if is_lodo else fold["C_te"])[eval_sub]
            EQ_base = (fold["EQ_oo"] if is_lodo else fold["EQ_te"])[eval_sub]
            Qbest_base = (fold["qbest_oo"] if is_lodo else fold["qbest_te"])[eval_sub]
            in_base = fold["in_tok"][fold["oo"] if is_lodo else fold["te"]][eval_sub] if fold["in_tok"] is not None else None
            out_base = fold["out_tok"][fold["oo"] if is_lodo else fold["te"]][eval_sub] if fold["out_tok"] is not None else None
            z_zeros = np.zeros(len(Q_base), dtype=np.float64)
            e_zeros = np.zeros_like(Q_base)

            for bb in BACKBONES:
                pr = fold["preds_by_bb"][bb]
                Qh_base = (pr["Qh_oo"] if is_lodo else pr["Qh_te"])[eval_sub]
                Ch_base = (pr["Ch_oo"] if is_lodo else pr["Ch_te"])[eval_sub]
                # TrainP99 residual multiplier on id_val (disjoint from id_test / ood)
                ratio_mult = compute_train_p99_guard(fold["C_va"], np.maximum(pr["Ch_va"], 1e-8))

                for T in HORIZONS:
                    t_shock = T // 3
                    for bf in BUDGET_FRACS:
                        b = float(pc[c0] + bf * (pc[s0] - pc[c0]))
                        lam_best_safe = calibrate_static_lambda_safe(fold["qbest_va"], pr["Ch_va"], fold["C_va"], b)["lambda"]

                        lp_accs = {m: {"q": [], "c": [], "br": [], "feas": []} for m in [
                            "OfflineLP_TrueCQ_Exact", "OfflineLP_BestTrainQ_TrueC_Fixed",
                            "OfflineLP_EQProxy_TrueC_Fixed", "OfflineLP_OldQ_TrueC_Fixed",
                        ]}
                        g_accs = {m: {"q": [], "c": [], "br": [], "gt105": [], "fb": [], "feas": []} for m in [
                            "RepairedGuard_NoP99", "RepairedGuard_TrainP99",
                        ]}

                        for seed in range(N_SEEDS):
                            st0 = build_stream(
                                Q_base, C_base, Qh_base, Ch_base, z_zeros, e_zeros,
                                Q_base, C_base, Qh_base, Ch_base, z_zeros, e_zeros,
                                T=T, pi_ood=0.0, schedule="id_only",
                                seed=1000 * int(fold["sp_seed"]) + 100 * T + 10 * seed + int(round(bf * 100)),
                            )
                            idx = st0.indices
                            C_cf = st0.C_true.copy()
                            if shock_kind == "hist" and hist_scen is not None:
                                C_cf, _ = build_historical_tariff_stream(
                                    hist_scen, models, C_cf, in_base[idx], out_base[idx]
                                )
                            elif shock_kind == "sym5":
                                C_cf[t_shock:, hike_arm] *= 5.0
                            C_cf = np.maximum(C_cf, 1e-12)
                            Ch_s = np.maximum(st0.C_hat, 1e-12)
                            Qb_s = Qbest_base[idx]
                            EQ_s = EQ_base[idx]

                            # Solve Exact TrueCQ LP ONLY for ridge_dense once (identical stream/C_cf across backbones!)
                            # Wait: keep both backbones so 460 rows match 1-to-1 with causal_bottleneck_v4.csv!
                            lp_ex = solve_fractional_lp_exact(st0.Q_true, C_cf, b)
                            lp_accs["OfflineLP_TrueCQ_Exact"]["feas"].append(bool(lp_ex["feasible"]))
                            if lp_ex["feasible"]:
                                lp_accs["OfflineLP_TrueCQ_Exact"]["q"].append(lp_ex["mean_quality"])
                                lp_accs["OfflineLP_TrueCQ_Exact"]["c"].append(lp_ex["mean_cost"])
                                lp_accs["OfflineLP_TrueCQ_Exact"]["br"].append(lp_ex["budget_ratio"])

                            min_possible = float(np.mean(np.min(C_cf, axis=1)))
                            for mname, q_sel in [
                                ("OfflineLP_BestTrainQ_TrueC_Fixed", Qb_s),
                                ("OfflineLP_EQProxy_TrueC_Fixed", EQ_s),
                                ("OfflineLP_OldQ_TrueC_Fixed", st0.Q_hat),
                            ]:
                                if min_possible > b + 1e-12:
                                    lp_accs[mname]["feas"].append(False)
                                    continue
                                lo_l, hi_l = 0.0, 1e6
                                for _ in range(55):
                                    mid = 0.5 * (lo_l + hi_l)
                                    _, cc, _ = eval_threshold_policy_cost_tiebreak(q_sel, C_cf, st0.Q_true, C_cf, mid)
                                    if cc > b:
                                        lo_l = mid
                                    else:
                                        hi_l = mid
                                qt_f, ct_f, _ = eval_threshold_policy_cost_tiebreak(q_sel, C_cf, st0.Q_true, C_cf, hi_l)
                                if ct_f > b + 1e-9:
                                    qt_f, ct_f, _ = eval_threshold_policy_cost_tiebreak(q_sel, C_cf, st0.Q_true, C_cf, 1e9)
                                lp_accs[mname]["feas"].append(ct_f <= b * (1.0 + 1e-6))
                                lp_accs[mname]["q"].append(qt_f)
                                lp_accs[mname]["c"].append(ct_f)
                                lp_accs[mname]["br"].append(ct_f / max(b, 1e-15))

                            rg0 = run_repaired_router(
                                Qb_s, Ch_s, C_cf, st0.Q_true, b, eta=0.002, lambda_init=lam_best_safe,
                                calibrator_mode="ewma_pm", use_reserve_guard=True, reserve_mode="running_cheapest",
                                prior_c_min=float(pc[c0]), track_action_switches=False,
                            )
                            rgp = run_repaired_router(
                                Qb_s, Ch_s, C_cf, st0.Q_true, b, eta=0.002, lambda_init=lam_best_safe,
                                calibrator_mode="ewma_pm", use_reserve_guard=True, reserve_mode="running_cheapest",
                                guard_mult=ratio_mult, prior_c_min=float(pc[c0]), track_action_switches=False,
                            )
                            for gm, rres in [("RepairedGuard_NoP99", rg0), ("RepairedGuard_TrainP99", rgp)]:
                                g_accs[gm]["q"].append(rres["mean_quality"])
                                g_accs[gm]["c"].append(rres["mean_cost"])
                                g_accs[gm]["br"].append(rres["budget_ratio"])
                                g_accs[gm]["gt105"].append(float(rres["overrun_gt_105"]))
                                g_accs[gm]["fb"].append(rres["fallback_rate"])
                                g_accs[gm]["feas"].append(bool(rres["budget_feasible"]))

                        for key_m, d in lp_accs.items():
                            lp_rows.append({
                                "dataset": ds_name, "fold": f_lbl, "regime": reg_name,
                                "T": T, "backbone": bb, "budget_frac": bf, "target_b": b, "method": key_m,
                                "n_feasible": int(sum(d["feas"])), "all_feasible": bool(all(d["feas"])),
                                "mean_quality": float(np.mean(d["q"])) if d["q"] else float("nan"),
                                "mean_cost": float(np.mean(d["c"])) if d["c"] else float("nan"),
                                "budget_ratio": float(np.mean(d["br"])) if d["br"] else float("nan"),
                                "max_br": float(np.max(d["br"])) if d["br"] else float("nan"),
                            })
                        for key_m, d in g_accs.items():
                            guard_rows.append({
                                "dataset": ds_name, "fold": f_lbl, "regime": reg_name,
                                "T": T, "backbone": bb, "budget_frac": bf, "target_b": b, "method": key_m,
                                "n_feasible": int(sum(d["feas"])), "all_feasible": bool(all(d["feas"])),
                                "mean_quality": float(np.mean(d["q"])),
                                "mean_cost": float(np.mean(d["c"])),
                                "budget_ratio": float(np.mean(d["br"])),
                                "max_br": float(np.max(d["br"])),
                                "pct_gt_105": float(np.mean(d["gt105"]) * 100.0),
                                "fallback_rate": float(np.mean(d["fb"])),
                            })
    return lp_rows, guard_rows


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR = ROOT / "PROJECT_OMEGA_INFINITY" / "02_SCIENTIFIC_REPAIRS"
    worker_keys = ("SPROUT", "RouterBench_MBPP", "RouterBench_EntNLP", "Frontier", "R2Bench", "xRouteBench")
    lp_rows, guard_rows = [], []
    with ProcessPoolExecutor(max_workers=4) as ex:
        for l_r, g_r in ex.map(_solve_fold_x1, worker_keys):
            lp_rows.extend(l_r)
            guard_rows.extend(g_r)

    lp_df = pd.DataFrame(lp_rows)
    g_df = pd.DataFrame(guard_rows)
    lp_df.to_csv(OUT_DIR / "x1_lp_repair_results.csv", index=False)
    g_df.to_csv(OUT_DIR / "x1_guard_repair_results.csv", index=False)

    ex = lp_df[lp_df["method"] == "OfflineLP_TrueCQ_Exact"]
    feas_ex = ex[ex["all_feasible"]]
    infeas_ex = ex[~ex["all_feasible"]]
    summary = {
        "runtime_sec": round(time.perf_counter() - t0, 2),
        "lp_exact_total_rows": int(len(ex)),
        "lp_exact_feasible_rows": int(len(feas_ex)),
        "lp_exact_infeasible_rows": int(len(infeas_ex)),
        "lp_exact_feasible_max_mean_br": float(feas_ex["budget_ratio"].max()) if len(feas_ex) else 0.0,
        "lp_exact_feasible_max_trace_br": float(feas_ex["max_br"].max()) if len(feas_ex) else 0.0,
        "lp_exact_gt_1000001_among_feasible": int((feas_ex["max_br"] > 1.000001).sum()) if len(feas_ex) else 0,
        "guard_summary": {
            m: {
                "mean_br": round(float(g["budget_ratio"].mean()), 4),
                "max_br": round(float(g["max_br"].max()), 4),
                "pct_gt_105": round(float(g["pct_gt_105"].mean()), 2),
                "mean_fb_rate": round(float(g["fallback_rate"].mean()), 5),
                "mean_quality": round(float(g["mean_quality"].mean()), 5),
            }
            for m, g in g_df.groupby("method")
        },
    }
    with open(OUT_DIR / "x1_repair_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("X1 REPAIR COMPLETE:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
