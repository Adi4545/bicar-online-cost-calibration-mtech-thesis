#!/usr/bin/env python3
"""
Experiment E08 & E09: Hyperparameter Ablations, Guard Modes, Hardware-Pinned Timing/RAM Benchmark,
Compact Figures (<=140 dpi), and Summary Markdown/CSV Tables (`PROJECT OMEGA INFINITY`).
"""
from __future__ import annotations

import json
import platform
import resource
import subprocess
import time
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

from fresh_exp_common import (
    FAMILIES,
    ROOT,
    build_causal_features,
    eval_ewma_with_diagnostics,
    fit_predictors_train_only,
    load_fresh_family,
    select_train_only_shock,
)

EXP_DIR = ROOT / "PROJECT_OMEGA_INFINITY" / "05_EXPERIMENTS"
RES_DIR = EXP_DIR / "results"
FIG_DIR = EXP_DIR / "figures"
TAB_DIR = EXP_DIR / "tables"
for d in (RES_DIR, FIG_DIR, TAB_DIR):
    d.mkdir(parents=True, exist_ok=True)


def run_ablations_and_timing() -> Dict[str, object]:
    ab_rows: List[Dict[str, object]] = []
    timing_rows: List[Dict[str, object]] = []

    for fam_idx, fam_name in enumerate(FAMILIES.keys()):
        data = load_fresh_family(fam_name)
        prompts = data["prompts"]
        domains = data["domains"]
        Q_all = data["Q"]
        C_all = data["C"]

        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=404)
        tr_idx, te_idx = next(sss.split(np.zeros(len(prompts)), domains))
        t_sub = te_idx[:300]

        t_f0 = time.perf_counter()
        X_tr, [X_t] = build_causal_features(prompts[tr_idx], [prompts[t_sub]])
        feat_ms_per_q = (time.perf_counter() - t_f0) * 1000.0 / len(t_sub)

        t_p0 = time.perf_counter()
        fit = fit_predictors_train_only(
            X_tr, [X_t], Q_all[tr_idx], C_all[tr_idx],
            data["out_tok"][tr_idx], data["in_tok"][tr_idx], domains[tr_idx], [domains[t_sub]],
            seed=404, p_in_known=data["p_in"], p_out_known=data["p_out"],
        )
        fit_total_s = time.perf_counter() - t_p0
        pt = fit["splits"][0]
        shock = select_train_only_shock(Q_all[tr_idx], C_all[tr_idx])
        c_true_s = C_all[t_sub] * shock[None, :]
        c_min = float(np.mean(np.min(C_all[tr_idx], axis=1)))
        c_max = float(np.mean(np.max(C_all[tr_idx], axis=1)))
        b_mid = c_min + 0.35 * (c_max - c_min)

        t_r0 = time.perf_counter()
        _ = eval_ewma_with_diagnostics(pt["Q"]["ExtraTrees"], pt["C_hat"], c_true_s, Q_all[t_sub], b_mid, eta=0.005, calibrator_mode="ewma_pm")
        router_ms_per_q = (time.perf_counter() - t_r0) * 1000.0 / len(t_sub)
        timing_rows.append({
            "family": fam_name,
            "n_models": len(data["models"]),
            "feat_ms_per_query": round(feat_ms_per_q, 4),
            "train_predictors_s": round(fit_total_s, 3),
            "router_step_ms_per_query": round(router_ms_per_q, 4),
        })

        for gamma in [0.85, 0.95, 0.99]:
            for reg in [0.5, 2.0, 10.0]:
                for bf in [0.15, 0.35]:
                    b = c_min + bf * (c_max - c_min)
                    r = eval_ewma_with_diagnostics(
                        pt["Q"]["ExtraTrees"], pt["C_hat"], c_true_s, Q_all[t_sub], b,
                        eta=0.005, calibrator_mode="ewma_pm", gamma_pm=gamma, reg_pm=reg,
                    )
                    ab_rows.append({
                        "family": fam_name, "ablation": "gamma_reg", "gamma_pm": gamma, "reg_pm": reg,
                        "use_guard": True, "bf": bf, **r,
                    })

        for use_g in [False, True]:
            for bf in [0.10, 0.20, 0.35]:
                b = c_min + bf * (c_max - c_min)
                r = eval_ewma_with_diagnostics(
                    pt["Q"]["ExtraTrees"], pt["C_hat"], c_true_s, Q_all[t_sub], b,
                    eta=0.005, calibrator_mode="ewma_pm", use_reserve_guard=use_g,
                )
                ab_rows.append({
                    "family": fam_name, "ablation": "reserve_guard", "gamma_pm": 0.95, "reg_pm": 2.0,
                    "use_guard": use_g, "bf": bf, **r,
                })

    pd.DataFrame(ab_rows).to_csv(RES_DIR / "e08_ablations.csv", index=False)
    hw = {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "python": platform.python_version(),
        "max_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024), 2),
        "timing": timing_rows,
    }
    (RES_DIR / "e08_e09_timing_summary.json").write_text(json.dumps(hw, indent=2), encoding="utf-8")
    return hw


def generate_figures_and_tables() -> None:
    e04 = json.loads((RES_DIR / "e04_fresh_summary.json").read_text(encoding="utf-8"))
    e05 = json.loads((RES_DIR / "e05_mechanism_summary.json").read_text(encoding="utf-8"))
    curves = pd.read_csv(RES_DIR / "e04_fresh_curves.csv")

    # Table 1: Causal Lever Hierarchy (E04 LODO + ID)
    levers = [
        ("ExtraTrees vs BestSimpleQ (LODO+Shift)", e04["ep3_lever_ExtraTrees_vs_BestSimple_lodo"]),
        ("ValTuned eta vs PD-Base 0.02 (LODO+Shift)", e04["ep3_lever_ValTunedEta_vs_PDBase002_lodo"]),
        ("EWMA-PM vs None (LODO+Shift)", e04["ep3_lever_EWMA_vs_None_lodo"]),
        ("BiCaR-Shared vs None (LODO+Shift)", e04["ep1_bicar_shared_vs_none_lodo_shift"]),
        ("EWMA-PM vs None (ID+Stationary)", e04["ep1_ewma_vs_none_id_stationary"]),
        ("TariffInformed vs EWMA-PM (LODO+Shift)", e04["ep3_lever_TariffInformed_vs_EWMA_lodo"]),
        ("TrueC [ORACLE] vs TariffInformed (LODO+Shift)", e04["ep3_lever_TrueC_vs_TariffInformed_lodo"]),
        ("Q x EWMA 4-way Interaction (LODO+Shift)", e04["ep3_lever_Q_x_EWMA_interaction_lodo"]),
    ]
    tab1_rows = []
    for name, d in levers:
        tab1_rows.append({
            "Contrast": name,
            "Clusters": d.get("n_clusters", 0),
            "Mean_pp": d.get("mean_pp", float("nan")),
            "CI95_lo": d.get("ci95", [float("nan"), float("nan")])[0] if d.get("ci95") else float("nan"),
            "CI95_hi": d.get("ci95", [float("nan"), float("nan")])[1] if d.get("ci95") else float("nan"),
            "Wilcoxon_p": d.get("wilcoxon_p", float("nan")),
            "TOST_p_030": d.get("tost_p", float("nan")),
        })
    t1 = pd.DataFrame(tab1_rows)
    t1.to_csv(TAB_DIR / "table1_fresh_lever_hierarchy.csv", index=False)

    # Table 2: Safety & Switch Decomposition
    t2 = pd.DataFrame([{"Policy": k, **v} for k, v in e04["ep4_safety_and_switches"].items()])
    t2.to_csv(TAB_DIR / "table2_safety_and_switches.csv", index=False)

    # Figure 1: Causal Lever Hierarchy horizontal bar plot (220 dpi)
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=220)
    labels = [r[0] for r in levers[:7]][::-1]
    vals = [r[1].get("mean_pp", 0.0) for r in levers[:7]][::-1]
    colors = ["#2b5c8f" if v >= 0 else "#b33a3a" for v in vals]
    ax.barh(labels, vals, color=colors, alpha=0.88)
    ax.axvline(0.0, color="black", lw=0.8)
    ax.axvspan(-0.30, 0.30, color="gray", alpha=0.12, label="TOST ±0.30 pp")
    ax.set_xlabel("Matched-Spend Quality Gain (pp)")
    ax.set_title("X4 Fresh Zero-Overlap Causal Lever Hierarchy (LODO + ID)")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_lever_hierarchy.png", dpi=220)
    plt.close(fig)

    # Figure 2: E05b Exact 5-Knot Matched-Spend Absorption Mechanism across kappa and sigma
    e04b_p = RES_DIR / "e04b_e05b_summary.json"
    e05b_sc = json.loads(e04b_p.read_text(encoding="utf-8")).get("e05b_matched_spend_pp", {}) if e04b_p.exists() else {}
    by_sc = e05["by_scenario_type"]
    sc_order = [
        "uniform_kappa_0.5", "uniform_kappa_2.0", "uniform_kappa_4.0",
        "hetero_arm_sigma_0.25", "hetero_arm_sigma_0.5", "hetero_arm_sigma_1.0",
        "active_hike_5x", "unselected_cut_015x",
    ]
    fig, ax = plt.subplots(figsize=(8.0, 4.2), dpi=220)
    x = np.arange(len(sc_order))
    for pol, pkey5b, col in [
        ("EWMA-PM", "EWMA-PM", "#1f77b4"),
        ("BiCaR-Shared", "BiCaR-Shared", "#9467bd"),
        ("TariffInformed", "TariffInformed", "#2ca02c"),
        ("TrueC [ORACLE]", "TrueC_ORACLE", "#ff7f0e"),
    ]:
        if e05b_sc:
            ys = [e05b_sc.get(s, {}).get(pkey5b, 0.0) for s in sc_order]
        else:
            ys = [by_sc.get(s, {}).get("ExtraTrees", {}).get(pol, {}).get("dq_pp", 0.0) for s in sc_order]
        ax.plot(x, ys, marker="o", label=pol, color=col)
    ax.axhline(0.0, color="black", lw=0.8, ls="--")
    ax.set_xticks(x)
    ax.set_xticklabels(sc_order, rotation=28, ha="right", fontsize=8)
    ax.set_ylabel("Matched-Spend Delta Q vs Tuned None (pp)")
    ax.set_title("X5b Matched-Spend Absorption Split (Uniform Scale vs Hetero Spread vs Cut Blindness)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_absorption_mechanism.png", dpi=220)
    plt.close(fig)

    # Figure 3: Budget-Safety Tail Trade-off
    tsum = e05["tail_safety_summary"]
    fig, ax = plt.subplots(figsize=(6.2, 3.8), dpi=220)
    gnames = list(tsum.keys())
    x = np.arange(len(gnames))
    ax.bar(x - 0.15, [tsum[g]["overrun_gt_105_rate"] * 100 for g in gnames], width=0.3, label="Overrun >1.05x (%)", color="#c0392b")
    ax.bar(x + 0.15, [tsum[g]["max_trace_br"] for g in gnames], width=0.3, label="Worst Trace BR", color="#34495e")
    ax.set_xticks(x)
    ax.set_xticklabels(gnames, fontsize=8)
    ax.set_title("X5 Tight-Budget Guard Safety (bf <= 0.15)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_budget_safety_tail.png", dpi=220)
    plt.close(fig)

    # Figure 4: Switch Decomposition + Diag 3 LogMAE gap
    fig, ax = plt.subplots(figsize=(6.8, 3.8), dpi=220)
    s_pols = [p for p in ["ExtraTrees|ValTuned|EWMA-PM", "ExtraTrees|ValTuned|BiCaR-Shared"] if p in e04["ep4_safety_and_switches"]]
    if s_pols:
        x = np.arange(len(s_pols))
        sc_sw = [e04["ep4_safety_and_switches"][p]["score_switch_rate"] * 100 for p in s_pols]
        el_sw = [e04["ep4_safety_and_switches"][p]["elig_switch_rate"] * 100 for p in s_pols]
        fb_sw = [e04["ep4_safety_and_switches"][p]["fb_switch_rate"] * 100 for p in s_pols]
        ax.bar(x, sc_sw, width=0.35, label="Score Switches (%)", color="#2980b9")
        ax.bar(x, el_sw, bottom=sc_sw, width=0.35, label="Eligibility Switches (%)", color="#f39c12")
        ax.bar(x, fb_sw, bottom=np.array(sc_sw) + np.array(el_sw), width=0.35, label="Fallback Switches (%)", color="#e74c3c")
        ax.set_xticks(x)
        ax.set_xticklabels(["EWMA-PM", "BiCaR-Shared"][: len(s_pols)])
        ax.set_ylabel("Frozen-State Switch Rate (%)")
        ax.set_title("E06 Frozen-State Action-Switch Decomposition (Shifted Regimes)")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_switch_decomposition.png", dpi=220)
    plt.close(fig)


def main() -> None:
    hw = run_ablations_and_timing()
    generate_figures_and_tables()
    print("E08/E09 COMPLETE:", json.dumps(hw, indent=2))


if __name__ == "__main__":
    main()
