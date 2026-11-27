#!/usr/bin/env python3
"""Generate crisp 220-DPI figures & CSV summary tables directly from clean X4_v2 and X5_v2 results."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

EXP_DIR = Path("/Users/adityasharma/Downloads/my mtech thesis/omega_absolute/PROJECT_OMEGA_INFINITY/05_EXPERIMENTS")
RES_DIR = EXP_DIR / "results"
FIG_DIR = EXP_DIR / "figures"
TAB_DIR = EXP_DIR / "tables"
for d in (FIG_DIR, TAB_DIR):
    d.mkdir(parents=True, exist_ok=True)


def main() -> None:
    x4 = json.loads((RES_DIR / "x4_v2_summary.json").read_text(encoding="utf-8"))
    x5 = json.loads((RES_DIR / "x5_v2_summary.json").read_text(encoding="utf-8"))

    # Table 1: Clean X4_v2 E1..E4 & Baselines across all 4 regimes (n=15 clusters)
    t1_rows = []
    contrasts = [
        ("E1_ExtraTrees_vs_BestSimple", "E1: ExtraTrees vs BestSimpleQ"),
        ("E2_ValTuned_vs_PDBase002", "E2: ValTuned eta vs PD-Base(0.02)"),
        ("E3_EWMA_vs_None", "E3: EWMA-PM vs None (tuned)"),
        ("E3_BiCaR_Shared_vs_None", "E3b: BiCaR-Shared vs None (tuned)"),
        ("E4_Predictor_minus_Controller", "E4: Paired (Predictor - Controller)"),
        ("TariffInformed_vs_EWMA", "TariffInformed (I2) vs EWMA-PM"),
        ("TrueC_ORACLE_vs_TariffInformed", "TrueC [ORACLE] vs TariffInformed"),
        ("ExtraTrees_vs_Random2ModelMix_Paced", "ExtraTrees vs Random2ModelMix (Paced)"),
    ]
    for rname in ["ID_Stationary", "ID_TariffShift", "LODO_Stationary", "LODO_TariffShift"]:
        reg = x4["regimes"][rname]
        for key, label in contrasts:
            d = reg.get(key, {})
            ci = d.get("ci95", [float("nan"), float("nan")])
            t1_rows.append({
                "Regime": rname,
                "Counterfactual": reg.get("counterfactual", False),
                "Contrast": label,
                "Clusters": d.get("n_clusters", 0),
                "Mean_pp": d.get("mean_pp", float("nan")),
                "Median_pp": d.get("median_pp", float("nan")),
                "CI95_lo": ci[0] if len(ci) == 2 else float("nan"),
                "CI95_hi": ci[1] if len(ci) == 2 else float("nan"),
                "Wins": d.get("wins", 0),
                "Wilcoxon_p": d.get("wilcoxon_p", float("nan")),
                "TOST_p_025": d.get("tost_p", float("nan")),
                "TOST_p_020": d.get("tost_p_020", float("nan")),
                "EqQual_Savings_pct": d.get("eq_qual_savings_median_pct", None),
                "EqQual_Coverage_pct": d.get("eq_qual_coverage_median_pct", None),
            })
    pd.DataFrame(t1_rows).to_csv(TAB_DIR / "table1_fresh_lever_hierarchy.csv", index=False)

    # Table 2: Safety & Soft vs Hard-Stop Summary
    t2_rows = []
    for rname, reg in x4["regimes"].items():
        for pol, s in reg["safety"].items():
            t2_rows.append({"Regime": rname, "Mode": "SoftBudget_X4v2", "Policy": pol, **s})
    for hs_reg, hd in x5["hard_stop_budget_arm"].items():
        for pol, s in hd.items():
            if pol == "counterfactual":
                continue
            t2_rows.append({"Regime": hs_reg, "Mode": "HardStop_X5v2", "Policy": pol, **s})
    pd.DataFrame(t2_rows).to_csv(TAB_DIR / "table2_safety_and_switches.csv", index=False)

    # Fig 1: Clean Lever Hierarchy across ID & LODO (Stationary & Shift)
    fig, ax = plt.subplots(figsize=(8.2, 4.5), dpi=220)
    plot_keys = [
        ("E1_ExtraTrees_vs_BestSimple", "E1: Quality Predictor"),
        ("E2_ValTuned_vs_PDBase002", "E2: Controller Tuning"),
        ("E3_EWMA_vs_None", "E3: EWMA-PM"),
        ("E3_BiCaR_Shared_vs_None", "E3b: BiCaR-Shared"),
        ("TariffInformed_vs_EWMA", "Tier-2 Tariff - EWMA"),
        ("TrueC_ORACLE_vs_TariffInformed", "TrueC - Tariff"),
    ]
    x = np.arange(len(plot_keys))
    w = 0.2
    for idx, (rname, col) in enumerate([
        ("ID_Stationary", "#1f77b4"),
        ("ID_TariffShift", "#2ca02c"),
        ("LODO_Stationary", "#ff7f0e"),
        ("LODO_TariffShift", "#d62728"),
    ]):
        vals = [x4["regimes"][rname].get(k, {}).get("mean_pp", 0.0) for k, _ in plot_keys]
        ax.bar(x + (idx - 1.5) * w, vals, width=w, label=rname, color=col, alpha=0.88)
    ax.axhline(0.0, color="black", lw=0.8)
    ax.axhspan(-0.25, 0.25, color="gray", alpha=0.14, label="TOST ±0.25 pp")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in plot_keys], rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("Matched-Spend Delta Q (pp, n=15 clusters)")
    ax.set_title("X4_v2 Clean Lever Contrasts Across All 15 Zero-Overlap Domains")
    ax.legend(fontsize=7.5, ncol=2)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_lever_hierarchy.png", dpi=220)
    plt.close(fig)

    # Fig 2: Unconfounded X5_v2 Absorption Split at Fixed Nominal Budget
    soft = x5["soft_absorption_vs_None_Tuned"]
    sc_order = [
        "uniform_kappa_0.5", "uniform_kappa_2.0", "uniform_kappa_4.0",
        "hetero_arm_sigma_0.25", "hetero_arm_sigma_0.5", "hetero_arm_sigma_1.0",
        "iid_noise_sigma_0.5", "active_hike_5x", "unselected_cut_015x",
    ]
    fig, ax = plt.subplots(figsize=(8.4, 4.3), dpi=220)
    x = np.arange(len(sc_order))
    for pol, col in [("EWMA-PM", "#1f77b4"), ("BiCaR-Shared", "#9467bd"), ("TariffInformed", "#2ca02c"), ("TrueC [ORACLE]", "#ff7f0e")]:
        ys = [soft.get(s, {}).get(pol, {}).get("mean_pp", 0.0) for s in sc_order]
        ax.plot(x, ys, marker="o", label=pol, color=col)
    ax.axhline(0.0, color="black", lw=0.8, ls="--")
    ax.set_xticks(x)
    ax.set_xticklabels(sc_order, rotation=28, ha="right", fontsize=8)
    ax.set_ylabel("Matched-Spend Delta Q vs None_Tuned (pp)")
    ax.set_title("X5_v2 Unconfounded Absorption Split (n=15 LODO Clusters, Fixed Nominal b)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_absorption_mechanism.png", dpi=220)
    plt.close(fig)

    # Fig 3: Hard-Stop (ADP-HT scope) vs Soft-Budget Overrun
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 3.8), dpi=220)
    lodo_saf = x4["regimes"]["LODO_TariffShift"]["safety"]
    spols = ["ExtraTrees|ValTuned|None", "ExtraTrees|ValTuned|EWMA-PM", "ExtraTrees|ValTuned|TariffInformed", "ExtraTrees|StaticLambda|None"]
    ax1.bar(range(len(spols)), [lodo_saf[p]["overrun_gt_105_rate"] * 100 for p in spols], color="#c0392b", alpha=0.85)
    ax1.set_xticks(range(len(spols)))
    ax1.set_xticklabels(["None", "EWMA-PM", "Tariff", "StaticLam"], fontsize=8)
    ax1.set_ylabel("Traces >1.05x Budget (%)")
    ax1.set_title("Soft Budget Tail Overrun (LODO Shift)")

    hs = x5["hard_stop_budget_arm"]["ActiveHike5x_HardStop"]
    hpols = ["None_Tuned_HS", "EWMA-PM_HS", "RepairedGuard_TrainP99_HS", "TariffInformed_HS", "TrueC_ORACLE_HS"]
    ax2.bar(range(len(hpols)), [hs[p]["mean_hard_stop_q_pp"] for p in hpols], color="#2c3e50", alpha=0.85)
    ax2.set_xticks(range(len(hpols)))
    ax2.set_xticklabels(["None", "EWMA", "TrainP99", "Tariff", "TrueC"], fontsize=8)
    ax2.set_ylabel("Hard-Stop Served Quality (pp)")
    ax2.set_title("Hard-Stop Budget Arm (ActiveHike 5x, max BR <= 1.0)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_budget_safety_tail.png", dpi=220)
    plt.close(fig)

    # Fig 4: Equal-Quality Cost Savings + Coverage across Regimes
    fig, ax = plt.subplots(figsize=(7.6, 3.8), dpi=220)
    reg_list = ["ID_Stationary", "ID_TariffShift", "LODO_Stationary", "LODO_TariffShift"]
    e1_sav = [x4["regimes"][r]["E1_ExtraTrees_vs_BestSimple"].get("eq_qual_savings_median_pct") or 0.0 for r in reg_list]
    e2_sav = [x4["regimes"][r]["E2_ValTuned_vs_PDBase002"].get("eq_qual_savings_median_pct") or 0.0 for r in reg_list]
    e3_sav = [x4["regimes"][r]["E3_EWMA_vs_None"].get("eq_qual_savings_median_pct") or 0.0 for r in reg_list]
    x = np.arange(len(reg_list))
    ax.bar(x - 0.22, e1_sav, width=0.22, label="E1: Predictor (ExtraTrees vs BestSimple)", color="#2980b9")
    ax.bar(x, e2_sav, width=0.22, label="E2: Controller (ValTuned vs 0.02)", color="#27ae60")
    ax.bar(x + 0.22, e3_sav, width=0.22, label="E3: EWMA-PM vs None", color="#8e44ad")
    ax.axhline(0.0, color="black", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(reg_list, fontsize=8)
    ax.set_ylabel("Median Equal-Quality Cost Savings (%)")
    ax.set_title("X4_v2 Equal-Quality Savings (%) by Lever and Regime")
    ax.legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_switch_decomposition.png", dpi=220)
    plt.close(fig)
    print("Generated X4_v2/X5_v2 tables & 220-DPI figures successfully.")


if __name__ == "__main__":
    main()
