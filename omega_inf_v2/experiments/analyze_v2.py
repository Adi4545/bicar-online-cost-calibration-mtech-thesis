#!/usr/bin/env python3
"""Statistical analysis, multiplicity control, tables, and figures for EV-1..EV-5."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from omega_inf_v2.src.stats_v2 import (
    budget_tail_summary,
    cluster_paired_stats,
    holm_bonferroni,
    matched_spend_pareto_delta,
    spend_confounding_check,
)

RES_DIR = ROOT / "omega_inf_v2" / "results"
TAB_DIR = RES_DIR / "tables"
FIG_DIR = RES_DIR / "figures"
TAB_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)


def _save_table(df: pd.DataFrame, stem: str, caption: str, floatfmt: str = ".4f") -> None:
    cols = [str(c) for c in df.columns]
    md_lines = [f"# {caption}\n", "| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    tex_lines = [
        "\\begin{table}[t]",
        "\\centering",
        f"\\caption{{{caption}}}",
        "\\begin{tabular}{l" + "r" * (len(cols) - 1) + "}",
        "\\toprule",
        " & ".join(c.replace("_", "\\_") for c in cols) + " \\\\",
        "\\midrule",
    ]
    for _, row in df.iterrows():
        md_v, tex_v = [], []
        for c in df.columns:
            v = row[c]
            if isinstance(v, (float, np.floating)):
                s = "---" if not np.isfinite(v) else format(float(v), floatfmt)
                md_v.append(s)
                tex_v.append(s)
            else:
                s = str(v)
                md_v.append(s)
                tex_v.append(s.replace("_", "\\_").replace("%", "\\%"))
        md_lines.append("| " + " | ".join(md_v) + " |")
        tex_lines.append(" & ".join(tex_v) + " \\\\")
    tex_lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}"])
    (TAB_DIR / f"{stem}.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    (TAB_DIR / f"{stem}.tex").write_text("\n".join(tex_lines) + "\n", encoding="utf-8")


def _cluster_test(
    df: pd.DataFrame,
    cluster_cols: Sequence[str],
    m_a: str,
    m_b: str,
    metric: str = "post_quality",
    scale: float = 100.0,
    lower_is_better: bool = False,
) -> Dict[str, object]:
    sub = df[df["method"].isin([m_a, m_b])]
    cl = sub.groupby(list(cluster_cols) + ["method"], as_index=False)[metric].mean()
    piv = cl.pivot(index=list(cluster_cols), columns="method", values=metric).dropna(subset=[m_a, m_b])
    if len(piv) == 0:
        return {"method_a": m_a, "method_b": m_b, "n": 0, "wilcoxon_p": 1.0}
    va = piv[m_a].to_numpy(dtype=np.float64) * scale
    vb = piv[m_b].to_numpy(dtype=np.float64) * scale
    st = cluster_paired_stats(va, vb, seed=42, lower_is_better=lower_is_better)
    return {"method_a": m_a, "method_b": m_b, "metric": metric, **st}


def main() -> None:
    df1 = pd.read_csv(RES_DIR / "ev1_nondev_offline_and_tier1.csv")
    df2 = pd.read_csv(RES_DIR / "ev2_nondev_token_tariff.csv")
    df3 = pd.read_csv(RES_DIR / "ev3_sealed_prospective.csv")
    df4 = pd.read_csv(RES_DIR / "ev4_sealed_heavy_tails.csv")
    df5 = pd.read_csv(RES_DIR / "ev5_pareto_matched_spend.csv")
    lat = json.loads((RES_DIR / "ev5_latency_memory_clean.json").read_text(encoding="utf-8"))

    # 1. Pre-registered Holm Families F1..F5 (24 tests) + 24-test Global Holm
    families: Dict[str, List[Dict[str, object]]] = {}

    f1_pairs = [
        ("FTTC-Receipt-PM", "Receipt-IO"), ("FTTC-Receipt-PM", "EWMA-PM"), ("FTTC-Receipt-PM", "PD-Base"),
        ("FTTC-Receipt-Shared", "Receipt-IO"), ("FTTC-Receipt-Shared", "EWMA-PM"), ("FTTC-Receipt-Shared", "PD-Base"),
    ]
    families["F1_Sealed_Prospective_FTTC"] = [
        _cluster_test(df3, ["sub_suite", "scenario", "backbone"], a, b, "post_quality", 100.0) for a, b in f1_pairs
    ]
    families["F2_NonDev_Retrospective_FTTC"] = [
        _cluster_test(df2, ["sub_suite", "scenario", "backbone"], a, b, "post_quality", 100.0) for a, b in f1_pairs
    ]

    df1b = df1[df1["sub_suite"] == "EV1B_Tier1_Calibrators"].copy()
    df_f3 = pd.concat([
        df1b[["sub_suite", "scenario", "backbone", "method", "post_quality"]],
        df3[["sub_suite", "scenario", "backbone", "method", "post_quality"]],
    ], ignore_index=True)
    families["F3_Tier1_Opaque_Calibrators"] = [
        _cluster_test(df_f3, ["sub_suite", "scenario", "backbone"], a, b, "post_quality", 100.0)
        for a, b in [("Adaptive-EWMA-PM", "EWMA-PM"), ("Adaptive-EWMA-PM", "PD-Base"), ("SignRun-EWMA", "EWMA-PM"), ("SignRun-EWMA", "PD-Base")]
    ]

    df1a = df1[df1["sub_suite"] == "EV1A_OfflinePredictors"].copy()
    families["F4_Offline_Predictors"] = [
        _cluster_test(df1a, ["dataset", "scenario", "online_calibrator"], a, b, "mean_quality", 100.0)
        for a, b in [("Spline-Ridge", "Ridge-Dense"), ("GammaGLM-Dense", "Ridge-Dense"), ("HistGBR-Gamma", "Ridge-Dense"), ("HistGBR-Gamma", "HistGBR-LogSq")]
    ]

    # F5: max_br reduction per cluster across EV-4
    cl4 = df4.groupby(["sub_suite", "scenario", "backbone", "budget_frac", "method"], as_index=False).agg(
        max_br=("budget_ratio", "max"), mean_quality=("mean_quality", "mean")
    )
    families["F5_Risk_Guards_MaxBR"] = [
        _cluster_test(cl4, ["sub_suite", "scenario", "backbone", "budget_frac"], a, b, "max_br", 1.0, lower_is_better=True)
        for a, b in [
            ("EWMA-PM+ACI-Q90", "EWMA-PM+NoGuard"),
            ("EWMA-PM+ACI-Q90", "EWMA-PM+TrainP99"),
            ("FTTC-Receipt-PM+ACI-Q90", "FTTC-Receipt-PM+NoGuard"),
            ("FTTC-Receipt-PM+ACI-Q90", "FTTC-Receipt-PM+TrainP99"),
        ]
    ]

    # Apply family-wise Holm and 24-test global Holm
    all_tests = []
    for fname, tests in families.items():
        p_fam = holm_bonferroni([t["wilcoxon_p"] for t in tests])
        for t, pf in zip(tests, p_fam):
            t["family"] = fname
            t["p_holm_family"] = pf
            all_tests.append(t)
    p_glob = holm_bonferroni([t["wilcoxon_p"] for t in all_tests])
    for t, pg in zip(all_tests, p_glob):
        t["p_holm_global"] = pg

    # 2. Master Tables
    # Table 1: Offline cost predictors (EV1A)
    base_1a = df1a[df1a["cost_predictor"] == "Ridge-Dense"].set_index(["dataset", "scenario", "split_seed", "seed", "online_calibrator"])["mean_quality"]
    df1a["dq_ridge_pp"] = (df1a["mean_quality"] - df1a.set_index(["dataset", "scenario", "split_seed", "seed", "online_calibrator"]).index.map(base_1a).to_numpy()) * 100.0
    t1 = df1a.groupby("cost_predictor", as_index=False).agg(
        mean_q=("mean_quality", "mean"),
        dq_vs_ridge_pp=("dq_ridge_pp", "mean"),
        dq_pd_pp=("dq_ridge_pp", lambda s: float(s[df1a.loc[s.index, "online_calibrator"] == "PD-Base"].mean())),
        log_mae_exante=("log_mae_exante", "mean"),
        max_br=("budget_ratio", "max"),
    )
    _save_table(t1, "table_v2_1_offline_predictors", "EV1A Non-Dev {202, 303} Alternative Offline Cost Predictors (Q_hat Fixed)")

    # Table 2: Sealed EV-3 summary by sub-suite & method
    piv3 = df3.pivot_table(index="method", columns="sub_suite", values="post_quality", aggfunc="mean")
    agg3 = df3.groupby("method").agg(
        EV3_Mean_PostQ=("post_quality", "mean"),
        EV3_LogMAE=("log_cost_mae_cal", "mean"),
        EV3_RecDelay=("recovery_or_delay_steps", "mean"),
        EV3_MaxBR=("budget_ratio", "max"),
    )
    t2 = agg3.join(piv3).reset_index().sort_values("EV3_Mean_PostQ", ascending=False)
    _save_table(t2, "table_v2_2_sealed_prospective", "EV-3 Prospective Sealed Benchmarks Summary (Frontier, WinoGrande, FusionBench-Think)")

    # Table 3: EV-2 Non-Dev Token-Tariff Observability Tiers + EV-3 Combined
    piv2 = df2.pivot_table(index="method", columns="sub_suite", values="post_quality", aggfunc="mean")
    agg2 = df2.groupby("method").agg(
        EV2_Mean_PostQ=("post_quality", "mean"),
        EV2_LogMAE=("log_cost_mae_cal", "mean"),
        EV2_RecDelay=("recovery_or_delay_steps", "mean"),
        EV2_MaxBR=("budget_ratio", "max"),
    )
    t3 = agg2.join(piv2).reset_index().sort_values("EV2_Mean_PostQ", ascending=False)
    _save_table(t3, "table_v2_3_observability_tiers", "EV-2 Non-Dev {202, 303} & PartialTest Observability-Tier Comparison")

    # Table 4: EV-4 Heavy-Tail Risk Control
    t4_rows = []
    for (ss, m), g in df4.groupby(["sub_suite", "method"], sort=False):
        ts = budget_tail_summary(g["budget_ratio"].to_numpy())
        t4_rows.append({"sub_suite": ss, "method": m, "n": ts["n"], "mean_q": float(g["mean_quality"].mean()), **ts, "fb_rate": float(g["hard_cap_fallback_rate"].mean())})
    t4 = pd.DataFrame(t4_rows)
    _save_table(t4, "table_v2_4_heavy_tails_risk", "EV-4 Heavy-Tail Budget Safety (AutoBench Sealed25/NonDev35 & Frontier Tight)")

    # Table 5: EV-5 Matched-Spend Pareto + Clean Latency
    pareto_rows = []
    for (reg, bb), sub in df5.groupby(["regime", "backbone"]):
        for cand in sub["method"].unique():
            if cand in ("EWMA-PM", "Receipt-IO", "PD-Base"):
                continue
            g_c = sub[sub["method"] == cand].groupby("budget_frac")[["mean_cost", "mean_quality"]].mean()
            for ref in ("PD-Base", "EWMA-PM", "Receipt-IO"):
                sub_r = sub[sub["method"] == ref]
                if len(sub_r) == 0:
                    continue
                g_r = sub_r.groupby("budget_frac")[["mean_cost", "mean_quality"]].mean()
                dp = matched_spend_pareto_delta(g_c["mean_cost"].to_numpy(), g_c["mean_quality"].to_numpy(), g_r["mean_cost"].to_numpy(), g_r["mean_quality"].to_numpy())
                pareto_rows.append({"regime": reg, "backbone": bb, "method": cand, "ref": ref, "pareto_dq_pp": float(dp * 100.0) if np.isfinite(dp) else np.nan})
    t5_p = pd.DataFrame(pareto_rows)
    _save_table(t5_p, "table_v2_5_pareto_deltas", "EV-5 Seven-Budget Matched-Spend Pareto Quality Deltas (pp)")

    # 3. Spend Confounding Checks
    spend_checks = {}
    for label, d_use, ma, mb in [
        ("EV3_FTTC_PM_vs_EWMA", df3, "FTTC-Receipt-PM", "EWMA-PM"),
        ("EV3_FTTC_PM_vs_ReceiptIO", df3, "FTTC-Receipt-PM", "Receipt-IO"),
        ("EV3_FTTC_Shared_vs_ReceiptIO", df3, "FTTC-Receipt-Shared", "Receipt-IO"),
        ("EV2_FTTC_PM_vs_ReceiptIO", df2, "FTTC-Receipt-PM", "Receipt-IO"),
        ("EV3_AdaptEWMA_vs_EWMA", df3, "Adaptive-EWMA-PM", "EWMA-PM"),
        ("EV3_SignRun_vs_EWMA", df3, "SignRun-EWMA", "EWMA-PM"),
        ("EV3_SignRun_vs_PD", df3, "SignRun-EWMA", "PD-Base"),
        ("EV2_SignRun_vs_EWMA", df2, "SignRun-EWMA", "EWMA-PM"),
        ("EV1B_SignRun_vs_EWMA", df1b, "SignRun-EWMA", "EWMA-PM"),
    ]:
        spend_checks[label] = spend_confounding_check(d_use, ma, mb, metric="post_quality")

    # 4. Five Clean Figures
    plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.25})

    # Fig 1: Observability Tiers on EV-2 & EV-3 (delta vs PD-Base)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=False)
    for ax, (dsub, title) in zip(axes, [(df2, "(a) Non-Dev EV-2 (SPROUT, QA, PartialTest)"), (df3, "(b) Sealed Prospective EV-3 (Frontier, WG, Think)")]):
        pd_m = dsub[dsub["method"] == "PD-Base"].groupby("sub_suite")["post_quality"].mean()
        order = ["PD-Base", "BiCaR-Shared", "EWMA-PM", "Adaptive-EWMA-PM", "SignRun-EWMA", "Receipt-Scalar", "Receipt-IO", "FTTC-Receipt-PM", "FTTC-Receipt-Shared", "FTTC-KnownTariff+OutTok"]
        vals = []
        for m in order:
            v = dsub[dsub["method"] == m]["post_quality"].mean() - dsub[dsub["method"] == "PD-Base"]["post_quality"].mean()
            vals.append(v * 100.0)
        colors = ["#888888", "#6c8ebf", "#4c72b0", "#dd8452", "#dd8452", "#55a868", "#55a868", "#c44e52", "#8172b3", "#2b2b2b"]
        ax.barh(order, vals, color=colors)
        ax.axvline(0.0, color="black", lw=0.8)
        ax.set_xlabel("Mean Post-Quality Δ vs PD-Base (pp)")
        ax.set_title(title)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_v2_1_observability_tiers.png", dpi=180)
    plt.close(fig)

    # Fig 2: EV-3A Frontier breakdowns (ID, LODO, Asym Out 5x, Multi Rev, Comb LODO+asym)
    fr_sub = df3[df3["dataset"] == "LLMRouterBench-Frontier"]
    regs = ["Frontier_LODO", "Frontier_5x_top", "Frontier_asym_out5x", "Frontier_cut025_exp", "Frontier_multi_rev", "Frontier_Comb_LODO+asym"]
    m_show = ["EWMA-PM", "SignRun-EWMA", "BiCaR-Shared", "Adaptive-EWMA-PM", "Receipt-IO", "FTTC-Receipt-PM", "FTTC-Receipt-Shared"]
    piv_f2 = fr_sub[fr_sub["regime"].isin(regs) & fr_sub["method"].isin(m_show + ["PD-Base"])].pivot_table(index="regime", columns="method", values="post_quality", aggfunc="mean")
    piv_f2 = piv_f2.sub(piv_f2["PD-Base"], axis=0)[m_show] * 100.0
    fig, ax = plt.subplots(figsize=(10.5, 4.5))
    piv_f2.loc[[r for r in regs if r in piv_f2.index]].plot(kind="bar", ax=ax, width=0.78)
    ax.axhline(0.0, color="black", lw=0.8)
    ax.set_ylabel("Post-Quality Δ vs PD-Base (pp)")
    ax.set_title("Sealed Prospective Evaluation: LLMRouterBench-Frontier (4,303 × 10 Frontier LLMs)")
    ax.tick_params(axis="x", rotation=20)
    ax.legend(ncol=3, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_v2_2_sealed_prospective_frontier.png", dpi=180)
    plt.close(fig)

    # Fig 3: EV-1A Offline Cost Predictors (Quality vs LogMAE)
    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    for _, r in t1.iterrows():
        ax.scatter(r["log_mae_exante"], r["dq_vs_ridge_pp"], s=80)
        ax.annotate(r["cost_predictor"], (r["log_mae_exante"], r["dq_vs_ridge_pp"]), xytext=(5, 3), textcoords="offset points", fontsize=8)
    ax.axhline(0.0, color="gray", ls="--", lw=0.8)
    ax.set_xlabel("Ex-Ante Log-Cost MAE (lower better)")
    ax.set_ylabel("Mean Routing Quality Δ vs Ridge-Dense (pp)")
    ax.set_title("EV1A Non-Dev {202, 303} Offline Cost Predictors (Q_hat Fixed)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_v2_3_offline_cost_predictors.png", dpi=180)
    plt.close(fig)

    # Fig 4: EV-4 Heavy-Tail Risk Control (max_br & p99_br vs quality)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    for ax, (ss_pat, ttl) in zip(axes, [("EV4A_AutoBench", "(a) AutoBench (Sealed25 & NonDev35)"), ("EV4B_Frontier", "(b) Frontier Tight Binding Budgets")]):
        sub4 = t4[t4["sub_suite"].str.contains(ss_pat)]
        g4 = sub4.groupby("method", as_index=False).agg(max_br=("max_br", "max"), p99_br=("p99_br", "mean"), mean_q=("mean_q", "mean"))
        x = np.arange(len(g4))
        ax.bar(x - 0.18, g4["max_br"], width=0.35, label="max B/b")
        ax.bar(x + 0.18, g4["p99_br"], width=0.35, label="p99 B/b")
        ax.axhline(1.05, color="red", ls="--", lw=0.9, label="1.05x target")
        ax.set_xticks(x)
        ax.set_xticklabels(g4["method"], rotation=25, ha="right", fontsize=8)
        ax.set_ylabel("Budget Ratio (B/b)")
        ax.set_title(ttl)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_v2_4_heavy_tails_and_aci.png", dpi=180)
    plt.close(fig)

    # Fig 5: EV-5 Pareto Frontier & Clean Step Latency
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    p_fr = df5[(df5["regime"] == "Frontier_202_Combined_HLE+asym") & (df5["backbone"] == "ridge_dense")]
    for m in ("PD-Base", "EWMA-PM", "SignRun-EWMA", "BiCaR-Shared", "Receipt-IO", "FTTC-Receipt-PM", "FTTC-Receipt-Shared", "TrueC-PD"):
        gm = p_fr[p_fr["method"] == m].groupby("budget_frac")[["mean_cost", "mean_quality"]].mean().sort_values("mean_cost")
        if len(gm) > 0:
            axes[0].plot(gm["mean_cost"], gm["mean_quality"], marker="o", ms=4, label=m)
    axes[0].set_xlabel("Mean Realized Cost ($/query)")
    axes[0].set_ylabel("Mean Quality")
    axes[0].set_title("(a) 7-Budget Pareto: Sealed Frontier HLE + Asym")
    axes[0].legend(fontsize=7.5)

    step_items = [(k, v["ms_per_q_median"]) for k, v in lat["online_step"].items()]
    step_items.sort(key=lambda kv: kv[1])
    axes[1].barh([kv[0] for kv in step_items], [kv[1] for kv in step_items], color="#4c72b0")
    axes[1].set_xlabel("Clean Online Step Time (ms/query, 1-Thread M1)")
    axes[1].set_title("(b) Single-Thread Step Latency (No tracemalloc)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_v2_5_pareto_and_latency.png", dpi=180)
    plt.close(fig)

    secondary_diagnostics = {
        "EV3_SignRun_vs_EWMA": _cluster_test(df3, ["sub_suite", "scenario", "backbone"], "SignRun-EWMA", "EWMA-PM", "post_quality", 100.0),
        "EV3_SignRun_vs_PD": _cluster_test(df3, ["sub_suite", "scenario", "backbone"], "SignRun-EWMA", "PD-Base", "post_quality", 100.0),
        "EV1B_SignRun_vs_EWMA": _cluster_test(df1b, ["sub_suite", "scenario", "backbone"], "SignRun-EWMA", "EWMA-PM", "post_quality", 100.0),
        "EV2_SignRun_vs_EWMA": _cluster_test(df2, ["sub_suite", "scenario", "backbone"], "SignRun-EWMA", "EWMA-PM", "post_quality", 100.0),
        "EV4_TrainP99_vs_NoGuard_EWMA_maxbr": _cluster_test(cl4, ["sub_suite", "scenario", "backbone", "budget_frac"], "EWMA-PM+TrainP99", "EWMA-PM+NoGuard", "max_br", 1.0, lower_is_better=True),
        "EV4_TrainP99_vs_NoGuard_FTTC_maxbr": _cluster_test(cl4, ["sub_suite", "scenario", "backbone", "budget_frac"], "FTTC-Receipt-PM+TrainP99", "FTTC-Receipt-PM+NoGuard", "max_br", 1.0, lower_is_better=True),
    }

    summary = {
        "row_counts": {"ev1": len(df1), "ev2": len(df2), "ev3": len(df3), "ev4": len(df4), "ev5": len(df5)},
        "holm_families": families,
        "all_24_holm_tests": all_tests,
        "secondary_diagnostics": secondary_diagnostics,
        "spend_confounding": spend_checks,
        "pareto_deltas_pp": pareto_rows,
        "heavy_tail_summary": t4_rows,
        "latency_clean": lat,
    }
    (RES_DIR / "omega_v2_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== ALL 24 HOLM TESTS (F1..F5) ===")
    df_h = pd.DataFrame(all_tests)[["family", "method_a", "method_b", "n", "wins", "mean_diff", "ci_lo", "ci_hi", "wilcoxon_p", "p_holm_family", "p_holm_global"]]
    print(df_h.round(5).to_string(index=False))
    print("\n=== PARETO DELTAS (EV-5) ===")
    print(t5_p.groupby(["method", "ref"])["pareto_dq_pp"].mean().unstack().round(4).to_string())


if __name__ == "__main__":
    main()
