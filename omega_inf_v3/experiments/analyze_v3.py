#!/usr/bin/env python3
"""Pre-registered statistical analysis, A3 dollar savings, tables, and compact figures for V3-EV1..5."""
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
from omega_inf_v3.src.mechanisms_v3 import matched_quality_dollar_savings

RES_DIR = ROOT / "omega_inf_v3" / "results"
TAB_DIR = RES_DIR / "tables"
FIG_DIR = RES_DIR / "figures"
TAB_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)


def _save_table(df: pd.DataFrame, stem: str, caption: str, floatfmt: str = ".4f") -> None:
    cols = [str(c) for c in df.columns]
    md = [f"# {caption}\n", "| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    tex = [
        "\\begin{table}[t]", "\\centering", f"\\caption{{{caption}}}",
        "\\begin{tabular}{l" + "r" * (len(cols) - 1) + "}", "\\toprule",
        " & ".join(c.replace("_", "\\_") for c in cols) + " \\\\", "\\midrule",
    ]
    for _, row in df.iterrows():
        mv, tv = [], []
        for c in df.columns:
            v = row[c]
            if isinstance(v, (float, np.floating)):
                s = "---" if not np.isfinite(v) else format(float(v), floatfmt)
                mv.append(s); tv.append(s)
            else:
                s = str(v)
                mv.append(s); tv.append(s.replace("_", "\\_").replace("%", "\\%"))
        md.append("| " + " | ".join(mv) + " |")
        tex.append(" & ".join(tv) + " \\\\")
    tex.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}"])
    (TAB_DIR / f"{stem}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (TAB_DIR / f"{stem}.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")


def _compute_curve_metrics(df: pd.DataFrame, cluster_cols: Sequence[str], ref_methods: Sequence[str]) -> pd.DataFrame:
    """Compute matched-spend Pareto dq (pp) AND A3 matched-quality dollar savings (%) per curve."""
    rows: List[Dict[str, object]] = []
    for key_vals, sub in df.groupby(list(cluster_cols)):
        if not isinstance(key_vals, tuple):
            key_vals = (key_vals,)
        base_meta = dict(zip(cluster_cols, key_vals))
        for cand in sub["method"].unique():
            gc = sub[sub["method"] == cand].groupby("budget_frac")[["mean_cost", "mean_quality"]].mean()
            cc, qc = gc["mean_cost"].to_numpy(), gc["mean_quality"].to_numpy()
            for ref in ref_methods:
                sr = sub[sub["method"] == ref]
                if len(sr) == 0 or cand == ref:
                    continue
                gr = sr.groupby("budget_frac")[["mean_cost", "mean_quality"]].mean()
                cr, qr = gr["mean_cost"].to_numpy(), gr["mean_quality"].to_numpy()
                dp = matched_spend_pareto_delta(cc, qc, cr, qr)
                sav = matched_quality_dollar_savings(cc, qc, cr, qr)
                rows.append({
                    **base_meta,
                    "method": cand,
                    "ref": ref,
                    "pareto_dq_pp": float(dp * 100.0) if np.isfinite(dp) else np.nan,
                    "pct_cost_saved": float(sav["pct_cost_saved"]),
                    "usd_saved_per_1k": float(sav["usd_saved_per_1k"]),
                    "std_lambda": float(sub[sub["method"] == cand]["std_lambda"].mean()),
                    "max_br": float(sub[sub["method"] == cand]["budget_ratio"].max()),
                })
    return pd.DataFrame(rows)


def _pareto_cluster_test(df_curves: pd.DataFrame, cand: str, ref: str, cluster_cols: Sequence[str]) -> Dict[str, object]:
    """Paired cluster test on curve-level matched-spend Pareto delta (cand - ref, vs 0)."""
    sub = df_curves[(df_curves["method"] == cand) & (df_curves["ref"] == ref)].dropna(subset=["pareto_dq_pp"])
    if len(sub) == 0:
        return {"method_a": cand, "method_b": ref, "n": 0, "wilcoxon_p": 1.0}
    g = sub.groupby(list(cluster_cols), as_index=False)["pareto_dq_pp"].mean()
    va = g["pareto_dq_pp"].to_numpy(dtype=np.float64)
    vb = np.zeros_like(va)
    st = cluster_paired_stats(va, vb, seed=42, lower_is_better=False)
    sav = sub["pct_cost_saved"].mean()
    usd1k = sub["usd_saved_per_1k"].mean()
    return {"method_a": cand, "method_b": ref, "metric": "pareto_dq_pp", "mean_pct_cost_saved": float(sav), "mean_usd_saved_per_1k": float(usd1k), **st}


def _direct_cluster_test(df: pd.DataFrame, cluster_cols: Sequence[str], ma: str, mb: str, col: str, scale: float = 1.0, lower_is_better: bool = False) -> Dict[str, object]:
    sub = df[df["method"].isin([ma, mb])]
    cl = sub.groupby(list(cluster_cols) + ["method"], as_index=False)[col].mean()
    piv = cl.pivot(index=list(cluster_cols), columns="method", values=col).dropna(subset=[ma, mb])
    if len(piv) == 0:
        return {"method_a": ma, "method_b": mb, "n": 0, "wilcoxon_p": 1.0}
    va = piv[ma].to_numpy(dtype=np.float64) * scale
    vb = piv[mb].to_numpy(dtype=np.float64) * scale
    return {"method_a": ma, "method_b": mb, "metric": col, **cluster_paired_stats(va, vb, seed=42, lower_is_better=lower_is_better)}


def main() -> None:
    df1 = pd.read_csv(RES_DIR / "v3_ev1_sealed_fresh.csv")
    df2 = pd.read_csv(RES_DIR / "v3_ev2_frontier_a1_a2.csv")
    df3 = pd.read_csv(RES_DIR / "v3_ev3_nondev_and_a4.csv")
    df4 = pd.read_csv(RES_DIR / "v3_ev4_heavy_tails.csv")
    df5 = pd.read_csv(RES_DIR / "v3_ev5_c1_and_latency.csv")
    lat = json.loads((RES_DIR / "v3_latency_memory_clean.json").read_text(encoding="utf-8"))

    # Build curve-level Pareto + A3 tables
    c_ev1 = _compute_curve_metrics(df1, ["dataset", "regime", "ood_domain", "backbone"], ("PD-Base|pd_base", "EWMA-PM|pd_base", "EWMA-PM|pd_damped", "BiCaR-Shared|pd_base"))
    df_a1_all = pd.concat([
        df1[df1["is_a1_hist"] == 1],
        df2[df2["is_a1_hist"] == 1],
        df3[df3["is_a1_hist"] == 1],
    ], ignore_index=True)
    c_a1 = _compute_curve_metrics(df_a1_all, ["dataset", "regime", "split_seed", "backbone"], ("PD-Base|pd_base", "EWMA-PM|pd_base", "EWMA-PM|pd_damped"))

    df_ev3_zero = df3[(df3["is_a1_hist"] == 0) & (~df3["method"].str.contains("-k"))].copy()
    df_lodo_all = pd.concat([
        df2[df2["sub_suite"] == "V3_EV2B_Frontier_LODO_A2"],
        df3[(df3["is_a1_hist"] == 0) & (~df3["method"].str.contains("-k"))],
    ], ignore_index=True)
    c_f3 = _compute_curve_metrics(df_lodo_all, ["sub_suite", "dataset", "regime", "ood_domain", "split_seed", "backbone"], ("EWMA-PM|pd_base", "EWMA-PM|pd_damped"))

    # Pre-registered 18 Holm Tests across F1..F5
    families: Dict[str, List[Dict[str, object]]] = {
        "F1_Sealed_Fresh_B4_Damped": [
            _pareto_cluster_test(c_ev1, "EWMA-PM|pd_damped", "EWMA-PM|pd_base", ["dataset", "regime", "ood_domain", "backbone"]),
            _pareto_cluster_test(c_ev1, "SignRun-EWMA|pd_damped", "EWMA-PM|pd_base", ["dataset", "regime", "ood_domain", "backbone"]),
            _pareto_cluster_test(c_ev1, "SignRun-EWMA|pd_damped", "EWMA-PM|pd_damped", ["dataset", "regime", "ood_domain", "backbone"]),
            _pareto_cluster_test(c_ev1, "EWMA-PM|pd_damped", "PD-Base|pd_base", ["dataset", "regime", "ood_domain", "backbone"]),
            _pareto_cluster_test(c_ev1, "BiCaR-Shared|pd_damped", "BiCaR-Shared|pd_base", ["dataset", "regime", "ood_domain", "backbone"]),
        ],
        "F2_Historical_Tariffs_A1": [
            _pareto_cluster_test(c_a1, "EWMA-PM|pd_damped", "EWMA-PM|pd_base", ["dataset", "regime", "split_seed", "backbone"]),
            _pareto_cluster_test(c_a1, "SignRun-EWMA|pd_damped", "EWMA-PM|pd_base", ["dataset", "regime", "split_seed", "backbone"]),
            _pareto_cluster_test(c_a1, "SignRun-EWMA|pd_damped", "EWMA-PM|pd_damped", ["dataset", "regime", "split_seed", "backbone"]),
            _pareto_cluster_test(c_a1, "SignRun-EWMA|pd_damped", "PD-Base|pd_base", ["dataset", "regime", "split_seed", "backbone"]),
        ],
        "F3_Unpooled_LODO_A2_and_NonDev": [
            _pareto_cluster_test(c_f3, "EWMA-PM|pd_damped", "EWMA-PM|pd_base", ["sub_suite", "dataset", "regime", "ood_domain", "split_seed", "backbone"]),
            _pareto_cluster_test(c_f3[c_f3["backbone"] == "ridge_dense"], "BiCaR-Shared|pd_damped", "EWMA-PM|pd_damped", ["sub_suite", "dataset", "regime", "ood_domain", "split_seed", "backbone"]),
            _pareto_cluster_test(c_f3, "SignRun-EWMA|pd_damped", "EWMA-PM|pd_damped", ["sub_suite", "dataset", "regime", "ood_domain", "split_seed", "backbone"]),
        ],
        "F4_HeavyTail_Safety_B5": [],
        "F5_Segregated_C1_SilentSwap": [
            _direct_cluster_test(df5, ["dataset", "geometry", "backbone", "budget_frac"], "B3-AlertTriggered-SparseQ(<=1%,d=0)", "EWMA-PM|pd_damped", "post_quality", 100.0),
            _direct_cluster_test(df5, ["dataset", "geometry", "backbone", "budget_frac"], "B3-AlertTriggered-SparseQ(<=1%,d=0)", "B3-SparseQ-1%-d0", "post_quality", 100.0),
            _direct_cluster_test(df5, ["dataset", "geometry", "backbone", "budget_frac"], "B1-LengthResid-TwoSided", "EWMA-PM|pd_damped", "post_quality", 100.0),
        ],
    }

    cl4 = df4.groupby(["sub_suite", "dataset", "regime", "backbone", "budget_frac", "method"], as_index=False)["budget_ratio"].max()
    families["F4_HeavyTail_Safety_B5"] = [
        _direct_cluster_test(cl4, ["sub_suite", "dataset", "regime", "backbone", "budget_frac"], ma, mb, "budget_ratio", 1.0, lower_is_better=True)
        for ma, mb in (
            ("EWMA-PM|pd_damped+TrainP99", "EWMA-PM|pd_damped+NoGuard"),
            ("SignRun-EWMA|pd_damped+TrainP99", "EWMA-PM|pd_base+NoGuard"),
            ("EWMA-PM|pd_damped+TrainP99", "EWMA-PM|pd_base+TrainP99"),
        )
    ]

    all_tests: List[Dict[str, object]] = []
    for fn, tests in families.items():
        pf = holm_bonferroni([t["wilcoxon_p"] for t in tests])
        for t, p_val in zip(tests, pf):
            t["family"] = fn
            t["p_holm_family"] = p_val
            all_tests.append(t)
    pg = holm_bonferroni([t["wilcoxon_p"] for t in all_tests])
    for t, p_g in zip(all_tests, pg):
        t["p_holm_global"] = p_g

    # Master Tables
    # Table 1: EV1 Fresh Sealed Benchmarks summary (vs EWMA-PM|pd_base)
    c_ev1_sub = c_ev1[c_ev1["ref"] == "EWMA-PM|pd_base"]
    m_ev1 = df1.groupby("method", as_index=False).agg(
        mean_q=("mean_quality", "mean"), mean_br=("budget_ratio", "mean"), max_br=("budget_ratio", "max"),
        std_lam=("std_lambda", "mean"), pct_gt_105=("budget_ratio", lambda s: float(np.mean(s > 1.05) * 100.0)),
    )
    t1 = m_ev1.merge(c_ev1_sub.groupby("method", as_index=False).agg(pareto_vs_ewma_base_pp=("pareto_dq_pp", "mean"), pct_saved_vs_ewma=("pct_cost_saved", "mean"), usd1k_saved=("usd_saved_per_1k", "mean")), on="method", how="left").sort_values("mean_q", ascending=False)
    _save_table(t1, "table_v3_1_ev1_sealed_fresh", "V3-EV1 Sealed R2-Bench-RouterArena & xRouteBench Summary")

    # Table 2: A1 Verified Historical Tariffs summary (core 8 methods across all A1 curves)
    df_a1_core = df_a1_all[~df_a1_all["method"].str.contains("-k", regex=False)].copy()
    c_a1_core = c_a1[(c_a1["ref"] == "EWMA-PM|pd_base") & (~c_a1["method"].str.contains("-k", regex=False))]
    t2 = df_a1_core.groupby("method", as_index=False).agg(
        post_q=("post_quality", "mean"), mean_br=("budget_ratio", "mean"), max_br=("budget_ratio", "max"), std_lam=("std_lambda", "mean"),
    ).merge(c_a1_core.groupby("method", as_index=False).agg(pareto_vs_ewma_base_pp=("pareto_dq_pp", "mean"), pct_saved=("pct_cost_saved", "mean"), usd1k_saved=("usd_saved_per_1k", "mean")), on="method", how="left").sort_values("pareto_vs_ewma_base_pp", ascending=False)
    _save_table(t2, "table_v3_2_a1_historical_tariffs", "A1 Verified Historical Provider Tariff Replays Summary")

    # Table 3: A2 Unpooled 5-Domain Frontier LODO + SPROUT/RB Non-Dev
    df_a2 = df2[df2["sub_suite"] == "V3_EV2B_Frontier_LODO_A2"]
    c_a2 = _compute_curve_metrics(df_a2, ["ood_domain", "backbone"], ("EWMA-PM|pd_base", "EWMA-PM|pd_damped"))
    t3 = c_a2[c_a2["ref"] == "EWMA-PM|pd_base"].groupby(["ood_domain", "method"], as_index=False).agg(pareto_dq_pp=("pareto_dq_pp", "mean"), pct_saved=("pct_cost_saved", "mean"))
    _save_table(t3, "table_v3_3_a2_frontier_lodo_unpooled", "A2 Unpooled 5-Domain Frontier LODO (Pareto vs EWMA-PM|pd_base)")

    # Table 4: V3-EV4 Heavy-Tail Risk Control
    t4_rows = []
    for (ss, m), g in df4.groupby(["sub_suite", "method"], sort=False):
        ts = budget_tail_summary(g["budget_ratio"].to_numpy())
        t4_rows.append({"sub_suite": ss, "method": m, "mean_q": float(g["mean_quality"].mean()), **ts, "fb_rate": float(g["hard_cap_fallback_rate"].mean())})
    t4 = pd.DataFrame(t4_rows)
    _save_table(t4, "table_v3_4_ev4_heavy_tails", "V3-EV4 Heavy-Tail Budget Safety (AutoBench Sealed25, Frontier Tight, R2-Bench Tight)")

    # Table 5: V3-EV5 Segregated C1 Silent Swap + A4 k=2..6 Sensitivity (strictly matched A4 scenarios)
    t5_c1 = df5.groupby(["geometry", "method"], as_index=False).agg(post_q=("post_quality", "mean"), labels_used=("labels_used", "mean"), mean_br=("budget_ratio", "mean"))
    _save_table(t5_c1, "table_v3_5_c1_silent_swaps", "V3-EV5 Segregated C1 Silent Model Substitution Results")

    a4_scens = set(df3[df3["method"] == "SignRun-EWMA-k2|pd_damped"]["scenario"].unique())
    df_a4 = df3[(df3["split_seed"] == 202) & df3["scenario"].isin(a4_scens) & df3["method"].str.contains("SignRun-EWMA|EWMA-PM\\|pd_damped", regex=True)].copy()
    c_a4 = _compute_curve_metrics(df_a4, ["sub_suite", "dataset", "regime", "backbone"], ("EWMA-PM|pd_damped",))
    t6_a4 = df_a4.groupby("method", as_index=False).agg(mean_q=("mean_quality", "mean"), max_br=("budget_ratio", "max"), std_lam=("std_lambda", "mean")).merge(
        c_a4[c_a4["ref"] == "EWMA-PM|pd_damped"].groupby("method", as_index=False).agg(pareto_vs_ewma_damped_pp=("pareto_dq_pp", "mean")), on="method", how="left"
    )
    _save_table(t6_a4, "table_v3_6_a4_signrun_sensitivity", "A4 SignRun-EWMA Run-Length Sensitivity (k = 2..6, Common Subset)")

    # Spend confounding checks (explicit join keys ignoring output diagnostic columns)
    k_std = ("sub_suite", "dataset", "regime", "ood_domain", "scenario", "split_seed", "backbone", "budget_frac", "seed")
    k_c1 = ("sub_suite", "dataset", "geometry", "scenario", "backbone", "budget_frac", "seed")
    spend_checks = {
        "EV1_EWMA_damped_vs_base": spend_confounding_check(df1, "EWMA-PM|pd_damped", "EWMA-PM|pd_base", metric="mean_quality", keys=k_std),
        "EV1_SignRun_damped_vs_EWMA_base": spend_confounding_check(df1, "SignRun-EWMA|pd_damped", "EWMA-PM|pd_base", metric="mean_quality", keys=k_std),
        "EV1_SignRun_damped_vs_EWMA_damped": spend_confounding_check(df1, "SignRun-EWMA|pd_damped", "EWMA-PM|pd_damped", metric="mean_quality", keys=k_std),
        "A1_SignRun_damped_vs_EWMA_base": spend_confounding_check(df_a1_core, "SignRun-EWMA|pd_damped", "EWMA-PM|pd_base", metric="post_quality", keys=k_std),
        "EV5_AlertSparse_vs_EWMA": spend_confounding_check(df5, "B3-AlertTriggered-SparseQ(<=1%,d=0)", "EWMA-PM|pd_damped", metric="post_quality", keys=k_c1),
    }

    # 5 Compact Figures (<= 150 dpi)
    plt.rcParams.update({"font.size": 8.5, "axes.grid": True, "grid.alpha": 0.25})

    # Fig 1: V3-EV1 Sealed Fresh Pareto deltas & % savings
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
    ord1 = c_ev1_sub.groupby("method")["pareto_dq_pp"].mean().sort_values()
    axes[0].barh(ord1.index, ord1.values, color=["#888888" if "PD-Base" in m else ("#c44e52" if "ORACLE" in m else "#4c72b0") for m in ord1.index])
    axes[0].axvline(0.0, color="black", lw=0.8)
    axes[0].set_xlabel("Matched-Spend Pareto Δ vs EWMA-PM|pd_base (pp)")
    axes[0].set_title("(a) Sealed R2-Bench + xRouteBench Pareto Gain")
    sav1 = c_ev1_sub.groupby("method")["pct_cost_saved"].mean().reindex(ord1.index)
    axes[1].barh(sav1.index, sav1.values, color="#55a868")
    axes[1].axvline(0.0, color="black", lw=0.8)
    axes[1].set_xlabel("Matched-Quality Cost Saved vs EWMA-PM|pd_base (%)")
    axes[1].set_title("(b) A3 Dollar Savings (%) on Sealed Fresh Suite")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_v3_1_sealed_fresh_pareto.png", dpi=140)
    plt.close(fig)

    # Fig 2: A1 Verified Historical Tariffs
    fig, ax = plt.subplots(figsize=(9.0, 3.8))
    piv_a1 = c_a1_core.pivot_table(index="regime", columns="method", values="pareto_dq_pp", aggfunc="mean")
    show_a1 = [m for m in ("EWMA-PM|pd_damped", "SignRun-EWMA|pd_damped", "BiCaR-Shared|pd_damped", "PD-Base|pd_damped", "[ORACLE: TrueC-PD]") if m in piv_a1.columns]
    piv_a1[show_a1].plot(kind="bar", ax=ax, width=0.78)
    ax.axhline(0.0, color="black", lw=0.8)
    ax.set_ylabel("Pareto Δ vs EWMA-PM|pd_base (pp)")
    ax.set_title("A1 Verified Historical Provider Tariff Replays")
    ax.tick_params(axis="x", rotation=22)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_v3_2_historical_tariffs_a1.png", dpi=140)
    plt.close(fig)

    # Fig 3: A2 Unpooled 5-Domain Frontier LODO
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    piv_a2 = c_a2[c_a2["ref"] == "EWMA-PM|pd_base"].pivot_table(index="ood_domain", columns="method", values="pareto_dq_pp", aggfunc="mean")
    show_a2 = [m for m in ("EWMA-PM|pd_damped", "SignRun-EWMA|pd_damped", "BiCaR-Shared|pd_damped", "[ORACLE: TrueC-PD]") if m in piv_a2.columns]
    piv_a2[show_a2].plot(kind="bar", ax=ax, width=0.75)
    ax.axhline(0.0, color="black", lw=0.8)
    ax.set_ylabel("Pareto Δ vs EWMA-PM|pd_base (pp)")
    ax.set_title("A2 Unpooled 5-Domain Frontier LODO Breakdown")
    ax.tick_params(axis="x", rotation=0)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_v3_3_frontier_a2_lodo.png", dpi=140)
    plt.close(fig)

    # Fig 4: V3-EV4 Heavy Tails
    fig, ax = plt.subplots(figsize=(9.5, 3.8))
    g4 = df4.groupby(["sub_suite", "method"], as_index=False)["budget_ratio"].max()
    piv4 = g4.pivot(index="sub_suite", columns="method", values="budget_ratio")
    piv4.plot(kind="bar", ax=ax, width=0.78)
    ax.axhline(1.05, color="red", ls="--", lw=1.0, label="1.05x threshold")
    ax.set_ylabel("Worst-Case Budget Ratio (max B/b)")
    ax.set_title("V3-EV4 Heavy-Tail Max Overrun: NoGuard vs TrainP99")
    ax.tick_params(axis="x", rotation=12)
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_v3_4_ev4_heavy_tails.png", dpi=140)
    plt.close(fig)

    # Fig 5: Segregated C1 Silent Swaps
    fig, ax = plt.subplots(figsize=(10.0, 4.0))
    piv5 = df5.pivot_table(index="geometry", columns="method", values="post_quality", aggfunc="mean")
    if "EWMA-PM|pd_damped" in piv5.columns:
        piv5 = piv5.sub(piv5["EWMA-PM|pd_damped"], axis=0) * 100.0
    show5 = [m for m in ("SignRun-EWMA|pd_damped", "B1-LengthResid-TwoSided", "B3-SparseQ-1%-d0", "B3-AlertTriggered-SparseQ(<=1%,d=0)", "B3-AlertTriggered-SparseQ(<=1%,d=25)") if m in piv5.columns]
    piv5[show5].plot(kind="bar", ax=ax, width=0.80)
    ax.axhline(0.0, color="black", lw=0.8)
    ax.set_ylabel("Post-Swap Quality Δ vs EWMA-PM|pd_damped (pp)")
    ax.set_title("V3-EV5 Segregated C1 Controlled Silent Model Substitution")
    ax.tick_params(axis="x", rotation=18)
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_v3_5_c1_silent_swaps.png", dpi=140)
    plt.close(fig)

    summary = {
        "row_counts": {"ev1": len(df1), "ev2": len(df2), "ev3": len(df3), "ev4": len(df4), "ev5": len(df5)},
        "holm_families": families,
        "all_18_holm_tests": all_tests,
        "spend_confounding": spend_checks,
        "ev1_pareto_summary": c_ev1_sub.groupby("method")[["pareto_dq_pp", "pct_cost_saved", "usd_saved_per_1k"]].mean().to_dict(orient="index"),
        "a1_pareto_summary": c_a1_core.groupby("method")[["pareto_dq_pp", "pct_cost_saved", "usd_saved_per_1k"]].mean().to_dict(orient="index"),
        "lodo_dataset_breakdown": {str(k): v for k, v in c_f3[c_f3["ref"] == "EWMA-PM|pd_damped"].groupby(["dataset", "backbone", "method"])["pareto_dq_pp"].mean().unstack().to_dict(orient="index").items()},
        "a4_sensitivity": t6_a4.to_dict(orient="records"),
        "heavy_tail_summary": t4_rows,
        "latency_clean": lat,
    }
    (RES_DIR / "omega_v3_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== ALL 18 PRE-REGISTERED HOLM TESTS (F1..F5) ===")
    df_h = pd.DataFrame(all_tests)[["family", "method_a", "method_b", "n", "wins", "mean_diff", "ci_lo", "ci_hi", "wilcoxon_p", "p_holm_family", "p_holm_global"]]
    print(df_h.round(5).to_string(index=False))


if __name__ == "__main__":
    main()
