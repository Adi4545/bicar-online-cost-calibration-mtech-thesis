#!/usr/bin/env python3
"""BiCaR Emergency Scientific Rescue v3.0 — Isolated Master Diagnostics,
Multi-Level Holm-Bonferroni Statistics, Sensitivity Re-Runs, Exploratory
Root-Cause Verification, Figures (fig13-fig14), and Tables (table11-table12).

Writes STRICTLY inside `omega_absolute/rescue_v3/` (zero edits to frozen `rescue/results/`).
Can redirect output dir via `--out-dir` for clean-room reproduction.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr, wilcoxon

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.loaders import (
    load_autobench_contextual,
    load_fusionbench,
    load_routerbench,
    load_sprout_with_tokens,
)
from src.features.featurizer import PromptFeaturizer
from src.models.predictors import ExAnteRoutingPredictors
from src.routing.baselines import run_calibration_baseline
from src.routing.bicar import run_bicar_policy
from src.routing.policies import StreamBatch, build_stream, calibrate_static_lambda, run_online_policy
from rescue.run_rescue_experiments import (
    build_id_stream_for_bb,
    build_lodo_stream_for_bb,
    eval_rescue_methods,
    prepare_fold_multi_backbone,
)

RES_DIR = ROOT / "rescue" / "results"
MAIN_DIR = ROOT / "results" / "metrics"


# =====================================================================
# STATISTICAL HELPERS (EXACT WILCOXON, SIGN, PERMUTATION, BOOTSTRAP, HOLM)
# =====================================================================
def exact_perm_p(diffs: np.ndarray) -> float:
    n = len(diffs)
    if n == 0:
        return 1.0
    obs = abs(float(np.mean(diffs)))
    if n <= 16:
        signs = np.array(list(itertools.product([-1.0, 1.0], repeat=n)), dtype=np.float64)
        means = np.abs((signs * diffs[None, :]).mean(axis=1))
        return float(np.mean(means >= obs - 1e-15))
    rng = np.random.default_rng(42)
    signs = rng.choice([-1.0, 1.0], size=(20000, n))
    means = np.abs((signs * diffs[None, :]).mean(axis=1))
    return float((1 + np.sum(means >= obs - 1e-15)) / 20001.0)


def exact_sign_p(diffs: np.ndarray) -> float:
    nz = diffs[np.abs(diffs) > 1e-12]
    n = len(nz)
    if n == 0:
        return 1.0
    k = int(np.sum(nz > 0))
    k_lo = min(k, n - k)
    p = sum(math.comb(n, i) for i in range(0, k_lo + 1)) * (0.5 ** n) * 2.0
    return float(min(1.0, p))


def cluster_stats(
    vals_a: np.ndarray,
    vals_b: np.ndarray,
    B: int = 20000,
    seed: int = 42,
    lower_is_better: bool = False,
) -> Dict[str, object]:
    diffs = np.asarray(vals_a, dtype=np.float64) - np.asarray(vals_b, dtype=np.float64)
    n = len(diffs)
    if n == 0:
        return {"n": 0}
    wins = int(np.sum(diffs < -1e-12)) if lower_is_better else int(np.sum(diffs > 1e-12))
    nz = diffs[np.abs(diffs) > 1e-12]
    if len(nz) == 0:
        w_p = 1.0
    else:
        method = "exact" if len(nz) <= 25 else "approx"
        w_p = float(wilcoxon(nz, zero_method="wilcox", alternative="two-sided", method=method).pvalue)
    s_p = exact_sign_p(diffs)
    p_p = exact_perm_p(diffs)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(B, n))
    boot_means = diffs[idx].mean(axis=1)
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])
    return {
        "n": int(n),
        "p_min_floor": float(2.0 ** (-(n - 1))) if n >= 1 else 1.0,
        "mean_a": float(np.mean(vals_a)),
        "mean_b": float(np.mean(vals_b)),
        "mean_diff": float(np.mean(diffs)),
        "median_diff": float(np.median(diffs)),
        "ci_lo": float(ci_lo),
        "ci_hi": float(ci_hi),
        "wins": f"{wins}/{n}",
        "win_count": int(wins),
        "wilcoxon_p": w_p,
        "sign_p": s_p,
        "perm_p": p_p,
    }


def holm_bonferroni(pvals: List[float]) -> List[float]:
    m = len(pvals)
    if m == 0:
        return []
    order = np.argsort(pvals)
    adj = [0.0] * m
    prev = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * float(pvals[idx]))
        prev = max(prev, val)
        adj[idx] = float(prev)
    return adj


def paired_cluster(
    df: pd.DataFrame,
    cluster_col: str,
    cand: str,
    ref: str,
    metric: str = "mean_quality",
    lower_is_better: bool = False,
) -> Dict[str, object]:
    g = df.groupby([cluster_col, "method"], as_index=False)[metric].mean()
    piv = g.pivot(index=cluster_col, columns="method", values=metric)
    sub = piv[[cand, ref]].dropna()
    return cluster_stats(sub[cand].to_numpy(), sub[ref].to_numpy(), lower_is_better=lower_is_better)


def apply_family_holm(entries: List[Dict[str, object]]) -> List[Dict[str, object]]:
    pvals = [float(e["stats"]["wilcoxon_p"]) for e in entries]
    adj = holm_bonferroni(pvals)
    for e, ph in zip(entries, adj):
        e["stats"]["wilcoxon_p_holm"] = round(float(ph), 6)
    return entries


# =====================================================================
# MODULE A: MASTER MULTI-LEVEL HOLM STATS, LOO & BUDGET TAILS
# =====================================================================
def run_module_a() -> Dict[str, object]:
    df1 = pd.read_csv(RES_DIR / "rescue_suite1_lodo_multisplit.csv")
    df2 = pd.read_csv(RES_DIR / "rescue_suite2_price_drift.csv")
    df3a = pd.read_csv(RES_DIR / "rescue_suite3_fusionbench_lodo.csv")
    df3b = pd.read_csv(RES_DIR / "rescue_suite3_fusionbench_shocks.csv")
    df4a = pd.read_csv(RES_DIR / "rescue_suite4a_autobench_contextual.csv")
    df4b = pd.read_csv(RES_DIR / "rescue_suite4b_virgin_holdouts.csv")
    df5 = pd.read_csv(RES_DIR / "rescue_suite5_pareto.csv")

    df2a = df2[df2["suite"] == "S2A_SPROUT_TokenTable"].copy()
    df2b = df2[df2["suite"] == "S2B_BillDrift"].copy()
    df2b["target_model"] = df2b["regime"].str.split("|").str[0]
    df3b["cell"] = df3b["target_model"] + "|" + df3b["shock_type"]

    # Family P1: Blind Prospective FusionBench LODO mixed_uniform (n=8, m=6)
    fam_p1 = []
    for bb in ["ridge_dense", "hgb"]:
        sub = df3a[(df3a["backbone"] == bb) & (df3a["schedule"] == "mixed_uniform")]
        for m in ["EWMA-PM", "BiCaR-Shared", "BiCaR-Hier-Clip"]:
            fam_p1.append({
                "family": "P1_Prospective_FB_Mixed",
                "slice": f"FusionBench {bb} mixed_uniform",
                "comparison": f"{m} vs PD-Base",
                "cluster": "n=8 domains",
                "stats": paired_cluster(sub, "ood_domain", m, "PD-Base", "mean_quality"),
            })
    apply_family_holm(fam_p1)

    # Family P1b: Blind Prospective FusionBench LODO Pooled (n=8, m=6)
    fam_p1b = []
    for bb in ["ridge_dense", "hgb"]:
        sub = df3a[df3a["backbone"] == bb]
        for m in ["EWMA-PM", "BiCaR-Shared", "BiCaR-Hier-Clip"]:
            fam_p1b.append({
                "family": "P1b_Prospective_FB_Pooled",
                "slice": f"FusionBench {bb} Pooled",
                "comparison": f"{m} vs PD-Base",
                "cluster": "n=8 domains",
                "stats": paired_cluster(sub, "ood_domain", m, "PD-Base", "mean_quality"),
            })
    apply_family_holm(fam_p1b)

    # Family P2: Blind Prospective FusionBench Shocks (n=4 models & n=12 cells & n=3 excl deepseek-r1)
    fam_p2 = []
    df3b_no_ds = df3b[df3b["target_model"] != "deepseek-r1"]
    for m in ["EWMA-PM", "RunningAvg-PM", "Receipt-Scalar", "Receipt-IO", "BiCaR-Shared", "BiCaR-Hier-Clip"]:
        fam_p2.append({
            "family": "P2_Prospective_FB_Shocks",
            "slice": "FB Shocks ALL (n=4 models / n=12 cells)",
            "comparison": f"{m} vs PD-Base",
            "cluster_models": paired_cluster(df3b, "target_model", m, "PD-Base", "post_quality"),
            "cluster_cells": paired_cluster(df3b, "cell", m, "PD-Base", "post_quality"),
            "excl_deepseek_models": paired_cluster(df3b_no_ds, "target_model", m, "PD-Base", "post_quality"),
            "excl_deepseek_cells": paired_cluster(df3b_no_ds, "cell", m, "PD-Base", "post_quality"),
        })

    # Family H2H: Complexity Justification Gate (BiCaR-Hier-Clip vs EWMA-PM, m=6)
    fam_h2h = [
        {
            "family": "H2H_Complexity_Gate",
            "slice": "S1 Ridge mixed_uniform",
            "comparison": "BiCaR-Hier-Clip vs EWMA-PM",
            "cluster": "n=10 domains",
            "stats": paired_cluster(df1[(df1["backbone"] == "ridge_dense") & (df1["schedule"] == "mixed_uniform")], "ood_domain", "BiCaR-Hier-Clip", "EWMA-PM", "mean_quality"),
        },
        {
            "family": "H2H_Complexity_Gate",
            "slice": "S1 HistGBR mixed_uniform",
            "comparison": "BiCaR-Hier-Clip vs EWMA-PM",
            "cluster": "n=10 domains",
            "stats": paired_cluster(df1[(df1["backbone"] == "hgb") & (df1["schedule"] == "mixed_uniform")], "ood_domain", "BiCaR-Hier-Clip", "EWMA-PM", "mean_quality"),
        },
        {
            "family": "H2H_Complexity_Gate",
            "slice": "S3A FusionBench Ridge mixed_uniform",
            "comparison": "BiCaR-Hier-Clip vs EWMA-PM",
            "cluster": "n=8 domains",
            "stats": paired_cluster(df3a[(df3a["backbone"] == "ridge_dense") & (df3a["schedule"] == "mixed_uniform")], "ood_domain", "BiCaR-Hier-Clip", "EWMA-PM", "mean_quality"),
        },
        {
            "family": "H2H_Complexity_Gate",
            "slice": "S3A FusionBench HistGBR mixed_uniform",
            "comparison": "BiCaR-Hier-Clip vs EWMA-PM",
            "cluster": "n=8 domains",
            "stats": paired_cluster(df3a[(df3a["backbone"] == "hgb") & (df3a["schedule"] == "mixed_uniform")], "ood_domain", "BiCaR-Hier-Clip", "EWMA-PM", "mean_quality"),
        },
        {
            "family": "H2H_Complexity_Gate",
            "slice": "S2B Bill Drift post_quality (primary n=5 models)",
            "comparison": "BiCaR-Hier-Clip vs EWMA-PM",
            "cluster": "n=5 models (p_min=0.0625)",
            "stats": paired_cluster(df2b, "target_model", "BiCaR-Hier-Clip", "EWMA-PM", "post_quality"),
            "secondary_cells": paired_cluster(df2b, "regime", "BiCaR-Hier-Clip", "EWMA-PM", "post_quality"),
        },
        {
            "family": "H2H_Complexity_Gate",
            "slice": "S3B FusionBench Shocks post_quality (primary n=4 models)",
            "comparison": "BiCaR-Hier-Clip vs EWMA-PM",
            "cluster": "n=4 models (p_min=0.125)",
            "stats": paired_cluster(df3b, "target_model", "BiCaR-Hier-Clip", "EWMA-PM", "post_quality"),
            "secondary_cells": paired_cluster(df3b, "cell", "BiCaR-Hier-Clip", "EWMA-PM", "post_quality"),
        },
    ]
    apply_family_holm(fam_h2h)

    # Exploratory Meta-Cluster across all 9 unique shock models (S2B 5 + S3B 4)
    m_s2b = df2b.groupby(["target_model", "method"], as_index=False)["post_quality"].mean()
    m_s3b = df3b.groupby(["target_model", "method"], as_index=False)["post_quality"].mean()
    m_all9 = pd.concat([m_s2b, m_s3b], ignore_index=True)
    piv9 = m_all9.pivot(index="target_model", columns="method", values="post_quality")
    meta_n9_hier_vs_ewma = cluster_stats(piv9["BiCaR-Hier-Clip"].to_numpy(), piv9["EWMA-PM"].to_numpy())
    meta_n9_ewma_vs_pd = cluster_stats(piv9["EWMA-PM"].to_numpy(), piv9["PD-Base"].to_numpy())
    meta_n9_hier_vs_pd = cluster_stats(piv9["BiCaR-Hier-Clip"].to_numpy(), piv9["PD-Base"].to_numpy())
    piv8 = piv9.drop(index=["deepseek-r1"])
    meta_n8_clean_hier_vs_ewma = cluster_stats(piv8["BiCaR-Hier-Clip"].to_numpy(), piv8["EWMA-PM"].to_numpy())

    # Family R1: Retrospective Multi-Split LODO mixed_uniform (n=10, m=6) & R1b Pooled (m=6)
    fam_r1, fam_r1b = [], []
    for bb in ["ridge_dense", "hgb"]:
        sub_m = df1[(df1["backbone"] == bb) & (df1["schedule"] == "mixed_uniform")]
        sub_a = df1[df1["backbone"] == bb]
        for m in ["EWMA-PM", "BiCaR-Shared", "BiCaR-Hier-Clip"]:
            fam_r1.append({
                "family": "R1_Retrospective_S1_Mixed",
                "slice": f"SPROUT+RB {bb} mixed_uniform",
                "comparison": f"{m} vs PD-Base",
                "cluster": "n=10 domains",
                "stats": paired_cluster(sub_m, "ood_domain", m, "PD-Base", "mean_quality"),
            })
            fam_r1b.append({
                "family": "R1b_Retrospective_S1_Pooled",
                "slice": f"SPROUT+RB {bb} Pooled",
                "comparison": f"{m} vs PD-Base",
                "cluster": "n=10 domains",
                "stats": paired_cluster(sub_a, "ood_domain", m, "PD-Base", "mean_quality"),
            })
    apply_family_holm(fam_r1)
    apply_family_holm(fam_r1b)

    # Tier B: Clean Internal Holdouts (n=10 all & n=7 virgin both pilots)
    s4b_mix = df4b[df4b["schedule"] == "mixed_uniform"]
    s4b_v7 = s4b_mix[s4b_mix["virgin_both_pilots"] == True]
    fam_tier_b = []
    for lbl, sub_df, cl in [("Holdouts All-10", s4b_mix, "n=10 domains"), ("Holdouts Virgin-7", s4b_v7, "n=7 virgin domains")]:
        for bb in ["ridge_dense", "hgb"]:
            sub = sub_df[sub_df["backbone"] == bb]
            for m in ["EWMA-PM", "BiCaR-Shared", "BiCaR-Hier-Clip"]:
                fam_tier_b.append({
                    "family": "TierB_Holdouts",
                    "slice": f"{lbl} {bb} mixed_uniform",
                    "comparison": f"{m} vs PD-Base",
                    "cluster": cl,
                    "stats": paired_cluster(sub, "ood_domain", m, "PD-Base", "mean_quality"),
                })
    apply_family_holm(fam_tier_b)

    # Family M: Mechanism Log-Cost MAE Reduction (m=8)
    fam_m = []
    for dname, ddf, cl in [("S1 SPROUT+RB", df1, "n=10 domains"), ("S3A FusionBench", df3a, "n=8 domains")]:
        for bb in ["ridge_dense", "hgb"]:
            sub = ddf[ddf["backbone"] == bb]
            hsub = sub[sub["method"] == "BiCaR-Hier-Clip"].groupby("ood_domain", as_index=False)[["log_cost_mae_cal", "log_cost_mae_raw"]].mean()
            fam_m.append({
                "family": "M_Mechanism_MAE",
                "slice": f"{dname} {bb} ALL",
                "comparison": "BiCaR-Hier-Clip Cal vs Raw MAE",
                "cluster": cl,
                "stats": cluster_stats(hsub["log_cost_mae_cal"].to_numpy(), hsub["log_cost_mae_raw"].to_numpy(), lower_is_better=True),
            })
            fam_m.append({
                "family": "M_Mechanism_MAE",
                "slice": f"{dname} {bb} ALL",
                "comparison": "BiCaR-Hier-Clip vs EWMA-PM MAE",
                "cluster": cl,
                "stats": paired_cluster(sub, "ood_domain", "BiCaR-Hier-Clip", "EWMA-PM", "log_cost_mae_cal", lower_is_better=True),
            })
    apply_family_holm(fam_m)

    # Leave-One-Domain-Out & Drop-Top-2 Sensitivity (mixed_uniform)
    loo_records = []
    for dname, ddf in [("S1_SPROUT_RB", df1), ("S3A_FusionBench", df3a)]:
        for bb in ["ridge_dense", "hgb"]:
            sub = ddf[(ddf["backbone"] == bb) & (ddf["schedule"] == "mixed_uniform")]
            piv = sub.groupby(["ood_domain", "method"], as_index=False)["mean_quality"].mean().pivot(index="ood_domain", columns="method", values="mean_quality")
            for meth in ["EWMA-PM", "BiCaR-Shared", "BiCaR-Hier-Clip"]:
                diffs = (piv[meth] - piv["PD-Base"]).sort_values(ascending=False)
                top1, top2 = diffs.index[0], diffs.index[1]
                d_full = diffs.to_numpy()
                d_drop1 = diffs.iloc[1:].to_numpy()
                d_drop2 = diffs.iloc[2:].to_numpy()
                loo_records.append({
                    "benchmark": dname,
                    "backbone": bb,
                    "method": meth,
                    "full_mean_pp": round(float(d_full.mean() * 100.0), 4),
                    "full_perm_p": round(exact_perm_p(d_full), 4),
                    "top1_domain": top1,
                    "top1_delta_pp": round(float(diffs.iloc[0] * 100.0), 4),
                    "drop_top1_mean_pp": round(float(d_drop1.mean() * 100.0), 4),
                    "drop_top1_perm_p": round(exact_perm_p(d_drop1), 4),
                    "top2_domain": top2,
                    "drop_top2_mean_pp": round(float(d_drop2.mean() * 100.0), 4),
                    "drop_top2_perm_p": round(exact_perm_p(d_drop2), 4),
                })

    # Complete Budget Overrun Tail Distributions across ALL 7 Rescue CSVs + 4 Original Main CSVs
    budget_tails = []
    file_specs = [
        ("Rescue S1: Multi-Split LODO", RES_DIR / "rescue_suite1_lodo_multisplit.csv"),
        ("Rescue S2A: SPROUT Token-Table", RES_DIR / "rescue_suite2_price_drift.csv"),
        ("Rescue S2B: Multi-Split Bill Drift", RES_DIR / "rescue_suite2_price_drift.csv"),
        ("Rescue S3A: FusionBench LODO", RES_DIR / "rescue_suite3_fusionbench_lodo.csv"),
        ("Rescue S3B: FusionBench Shocks", RES_DIR / "rescue_suite3_fusionbench_shocks.csv"),
        ("Rescue S4A: AutoBench Contextual", RES_DIR / "rescue_suite4a_autobench_contextual.csv"),
        ("Rescue S4B: Virgin Holdouts", RES_DIR / "rescue_suite4b_virgin_holdouts.csv"),
        ("Rescue S5: Pareto Sweep", RES_DIR / "rescue_suite5_pareto.csv"),
        ("Orig Main S1: SPROUT LODO", MAIN_DIR / "main_suite1_sprout.csv"),
        ("Orig Main S2: RouterBench LODO", MAIN_DIR / "main_suite2_routerbench.csv"),
        ("Orig Main S3: 3-Bench Shocks", MAIN_DIR / "main_suite3_price_shocks.csv"),
        ("Orig Main S4: Controls", MAIN_DIR / "main_suite4_controls.csv"),
    ]
    for label, fpath in file_specs:
        if not fpath.exists():
            continue
        ddf = pd.read_csv(fpath)
        if label == "Rescue S2A: SPROUT Token-Table":
            ddf = ddf[ddf["suite"] == "S2A_SPROUT_TokenTable"]
        elif label == "Rescue S2B: Multi-Split Bill Drift":
            ddf = ddf[ddf["suite"] == "S2B_BillDrift"]
        for m, grp in ddf.groupby("method"):
            br = grp["budget_ratio"].dropna().to_numpy(dtype=np.float64)
            fb = grp["hard_cap_fallback_rate"].dropna().to_numpy(dtype=np.float64) if "hard_cap_fallback_rate" in grp else np.array([np.nan])
            if len(br) == 0:
                continue
            budget_tails.append({
                "suite": label,
                "method": m,
                "n_streams": int(len(br)),
                "mean_br": round(float(np.mean(br)), 4),
                "median_br": round(float(np.median(br)), 4),
                "p95_br": round(float(np.percentile(br, 95)), 4),
                "p99_br": round(float(np.percentile(br, 99)), 4),
                "max_br": round(float(np.max(br)), 4),
                "pct_gt_101": round(float(np.mean(br > 1.01) * 100.0), 2),
                "pct_gt_102": round(float(np.mean(br > 1.02) * 100.0), 2),
                "pct_gt_105": round(float(np.mean(br > 1.05) * 100.0), 2),
                "pct_gt_110": round(float(np.mean(br > 1.10) * 100.0), 2),
                "mean_fallback_pct": round(float(np.nanmean(fb) * 100.0), 3),
            })

    # Spend-Quality Confounding Check across Rescue Suites
    spend_confound = {}
    for lbl, ddf, keys, ref_m, cand_m, qcol in [
        ("S1_Shared_vs_PD", df1, ["dataset", "ood_domain", "split_seed", "backbone", "budget_frac", "schedule", "seed"], "PD-Base", "BiCaR-Shared", "mean_quality"),
        ("S1_HierClip_vs_PD", df1, ["dataset", "ood_domain", "split_seed", "backbone", "budget_frac", "schedule", "seed"], "PD-Base", "BiCaR-Hier-Clip", "mean_quality"),
        ("S2B_EWMA_vs_PD", df2b, ["dataset", "regime", "split_seed", "budget_frac", "seed"], "PD-Base", "EWMA-PM", "post_quality"),
        ("S2B_HierClip_vs_PD", df2b, ["dataset", "regime", "split_seed", "budget_frac", "seed"], "PD-Base", "BiCaR-Hier-Clip", "post_quality"),
        ("S3A_EWMA_vs_PD", df3a, ["ood_domain", "split_seed", "backbone", "budget_frac", "schedule", "seed"], "PD-Base", "EWMA-PM", "mean_quality"),
        ("S3A_HierClip_vs_PD", df3a, ["ood_domain", "split_seed", "backbone", "budget_frac", "schedule", "seed"], "PD-Base", "BiCaR-Hier-Clip", "mean_quality"),
        ("S4A_TrueC_vs_PD", df4a, ["split_seed", "backbone", "budget_frac", "target_model", "shock_mult", "seed"], "PD-Base", "TrueC-PD", "post_quality"),
    ]:
        p = ddf.pivot_table(index=keys, columns="method", values=[qcol, "budget_ratio"])
        dq = (p[qcol][cand_m] - p[qcol][ref_m]).dropna()
        db = (p["budget_ratio"][cand_m] - p["budget_ratio"][ref_m]).reindex(dq.index)
        r_p, p_p = pearsonr(dq, db)
        r_s, p_s = spearmanr(dq, db)
        spend_confound[lbl] = {
            "n": int(len(dq)),
            "mean_dQ_pp": round(float(dq.mean() * 100.0), 4),
            "mean_dBR": round(float(db.mean()), 5),
            "pearson_r": round(float(r_p), 4),
            "spearman_rho": round(float(r_s), 4),
            "spearman_p": round(float(p_s), 5),
        }

    # Exact Simplification Trigger Audit
    s1_hgb_ex_ce = df1[(df1["backbone"] == "hgb") & (df1["schedule"] == "mixed_uniform") & (df1["ood_domain"] != "Chinese-Eval")]
    s1_hgb_ex_ce_stats = paired_cluster(s1_hgb_ex_ce, "ood_domain", "BiCaR-Hier-Clip", "EWMA-PM", "mean_quality")
    trigger_audit = {
        "literal_boolean_in_analyze_py": False,
        "substantively_fired_on_accuracy": True,
        "reason": "EWMA-PM beats BiCaR-Hier-Clip on S2B (0/5 models, n=15 p=0.0125), S2A (-0.075 pp), blind FB shocks (-0.034 pp, 1/4 models, 0/3 excl deepseek-r1), pooled 9 shock models (1/9, p=0.0117), blind FB Ridge mixed (-0.095 pp, 2/8), and blind FB HistGBR mixed (-0.040 pp). The lone positive cell in the boolean (S1 HistGBR mixed +0.089 pp) is statistically null (p=0.7695, 95% CI [-0.143, +0.363] pp) and flips negative (-0.020 pp) upon dropping dev-engineered Chinese-Eval.",
        "s1_hgb_mixed_all10": fam_h2h[1]["stats"],
        "s1_hgb_mixed_excl_chinese_eval_n9": s1_hgb_ex_ce_stats,
        "meta_n9_shock_models_hier_vs_ewma": meta_n9_hier_vs_ewma,
        "meta_n8_clean_shock_models_hier_vs_ewma": meta_n8_clean_hier_vs_ewma,
    }

    return {
        "family_p1_fb_mixed": fam_p1,
        "family_p1b_fb_pooled": fam_p1b,
        "family_p2_fb_shocks": fam_p2,
        "family_h2h_complexity": fam_h2h,
        "exploratory_meta_n9_shocks": {
            "hier_clip_vs_ewma_n9": meta_n9_hier_vs_ewma,
            "hier_clip_vs_ewma_n8_excl_deepseek": meta_n8_clean_hier_vs_ewma,
            "ewma_vs_pd_n9": meta_n9_ewma_vs_pd,
            "hier_clip_vs_pd_n9": meta_n9_hier_vs_pd,
        },
        "family_r1_s1_mixed": fam_r1,
        "family_r1b_s1_pooled": fam_r1b,
        "family_tier_b_holdouts": fam_tier_b,
        "family_m_mae": fam_m,
        "loo_domain_sensitivity": loo_records,
        "budget_overrun_tails": budget_tails,
        "spend_confounding": spend_confound,
        "simplification_trigger_audit": trigger_audit,
    }


# =====================================================================
# MODULE B: FUSIONBENCH DEEPSEEK-R1 EXACT $0.55/$2.19 & SUITE 3B OLS
# =====================================================================
def run_module_b(out_dir: Path) -> Dict[str, object]:
    ds_fb, fb_in, fb_out, fb_pin, fb_pout = load_fusionbench(return_tokens=True)
    ds_idx = ds_fb.model_names.index("deepseek-r1")

    # Exact identity verification across all 6,286 rows
    pred_055_219_usd = (fb_in[:, ds_idx] * 0.55 + fb_out[:, ds_idx] * 2.19) / 1_000_000.0
    max_abs_err_usd = float(np.max(np.abs(ds_fb.C[:, ds_idx] - pred_055_219_usd)))
    stale_3_7_usd = (fb_in[:, ds_idx] * fb_pin[ds_idx] + fb_out[:, ds_idx] * fb_pout[ds_idx]) / 1_000_000.0
    ratios = ds_fb.C[:, ds_idx] / np.maximum(stale_3_7_usd, 1e-18)

    # Re-run Suite 3B with strictly train-only 2-parameter OLS (no test leakage!)
    proto = json.loads((ROOT / "rescue" / "prospective_protocol.json").read_text(encoding="utf-8"))["prospective_tier_c1_fusionbench"]
    sh_cfg = proto["prospective_price_shocks"]
    T = int(proto["stream_length_T"])
    t_shock = T // 3
    bf_sh = float(sh_cfg["budget_frac"])
    sh_methods = tuple(sh_cfg["methods"])

    rows_ols = []
    ols_recovered_deepseek = {}
    for sp_seed in sh_cfg["split_seeds"]:
        fold = prepare_fold_multi_backbone(
            ds_fb, sh_cfg["in_domain_fold_excluding"], sp_seed, backbones=("ridge_dense",), in_tok=fb_in, out_tok=fb_out,
        )
        tr_idx = fold["tr_idx"]
        p_in_eff = np.empty_like(fb_pin)
        p_out_eff = np.empty_like(fb_pout)
        for j in range(ds_fb.n_models):
            X_tr_j = np.column_stack([fb_in[tr_idx, j], fb_out[tr_idx, j]]) / 1_000_000.0
            coef_j, *_ = np.linalg.lstsq(X_tr_j, ds_fb.C[tr_idx, j], rcond=None)
            p_in_eff[j], p_out_eff[j] = float(coef_j[0]), float(coef_j[1])
        ols_recovered_deepseek[str(sp_seed)] = {
            "p_in_hat": round(p_in_eff[ds_idx], 10),
            "p_out_hat": round(p_out_eff[ds_idx], 10),
        }

        pc, c0, s0 = fold["prior_c"], fold["c0"], fold["s0"]
        pr = fold["preds_by_bb"]["ridge_dense"]
        b = float(pc[c0] + bf_sh * (pc[s0] - pc[c0]))
        lam0 = calibrate_static_lambda(pr["Qh_va"], pr["Ch_va"], fold["C_va"], b, c0)

        for target_m in sh_cfg["target_models"]:
            m_idx = ds_fb.model_names.index(target_m)
            for stype in sh_cfg["shock_types"]:
                for seed in range(int(sh_cfg["stream_seeds"])):
                    st_base, X_ctx = build_id_stream_for_bb(fold, "ridge_dense", T=T, seed=seed + 50 * sp_seed)
                    idx = st_base.indices
                    in_t = fold["in_tok_id"][idx]
                    out_t = fold["out_tok_id"][idx]
                    in_h = fold["in_tok_hat_id"][idx]
                    out_h = fold["out_tok_hat_id"][idx]
                    C_cf = st_base.C_true.copy()
                    if stype == "5x_uniform_hike_at_T3":
                        C_cf[t_shock:, m_idx] *= 5.0
                    elif stype == "1x_in_5x_out_asymmetric_at_T3":
                        new_arm_cost = (in_t[t_shock:, m_idx] * p_in_eff[m_idx] + out_t[t_shock:, m_idx] * (5.0 * p_out_eff[m_idx])) / 1_000_000.0
                        base_arm = np.maximum((in_t[t_shock:, m_idx] * p_in_eff[m_idx] + out_t[t_shock:, m_idx] * p_out_eff[m_idx]) / 1_000_000.0, 1e-12)
                        C_cf[t_shock:, m_idx] *= (new_arm_cost / base_arm)
                    elif stype == "0.3x_price_cut_at_T3":
                        C_cf[t_shock:, m_idx] *= 0.30
                    st_cf = StreamBatch(
                        idx, np.arange(T) >= t_shock, st_base.Q_true, C_cf,
                        st_base.Q_hat, st_base.C_hat, st_base.z_ood, st_base.ens_std,
                        f"{target_m}_{stype}", float((np.arange(T) >= t_shock).mean()), st_base.seed,
                    )
                    meta = {
                        "suite": "S3B_OLS_Sensitivity",
                        "dataset": "FusionBench",
                        "target_model": target_m,
                        "shock_type": stype,
                        "split_seed": sp_seed,
                        "budget_frac": bf_sh,
                        "seed": seed,
                        "lam0": lam0,
                    }
                    rows_ols.extend(
                        eval_rescue_methods(
                            st_cf, X_ctx, b, fold, meta, sh_methods, pre_post_split=t_shock,
                            in_tok_true=in_t, out_tok_true=out_t, p_in_0=p_in_eff, p_out_0=p_out_eff,
                            in_tok_hat=in_h, out_tok_hat=out_h,
                        )
                    )

    df_ols = pd.DataFrame(rows_ols)
    df_ols.to_csv(out_dir / "suite3b_ols_sensitivity.csv", index=False)
    df_orig = pd.read_csv(RES_DIR / "rescue_suite3_fusionbench_shocks.csv")

    df_ols["cell"] = df_ols["target_model"] + "|" + df_ols["shock_type"]
    df_orig["cell"] = df_orig["target_model"] + "|" + df_orig["shock_type"]

    # Compare deepseek-r1 1x_in_5x_out & overall n=12 ranking
    ds_asym_orig = df_orig[(df_orig["target_model"] == "deepseek-r1") & (df_orig["shock_type"] == "1x_in_5x_out_asymmetric_at_T3")].groupby("method")["post_quality"].mean()
    ds_asym_ols = df_ols[(df_ols["target_model"] == "deepseek-r1") & (df_ols["shock_type"] == "1x_in_5x_out_asymmetric_at_T3")].groupby("method")["post_quality"].mean()

    ols_n12 = {
        m: paired_cluster(df_ols, "cell", m, "PD-Base", "post_quality")
        for m in ["RunningAvg-PM", "EWMA-PM", "Receipt-Scalar", "Receipt-IO", "BiCaR-Shared", "BiCaR-Hier-Clip", "TrueC-PD"]
    }
    ols_h2h_n12 = paired_cluster(df_ols, "cell", "BiCaR-Hier-Clip", "EWMA-PM", "post_quality")
    ols_h2h_n4 = paired_cluster(df_ols, "target_model", "BiCaR-Hier-Clip", "EWMA-PM", "post_quality")

    # Max abs diff on the 3 non-deepseek models (should be ~0.0!)
    m_non_ds = df_orig[df_orig["target_model"] != "deepseek-r1"].sort_values(["target_model", "shock_type", "split_seed", "seed", "method"]).reset_index(drop=True)
    o_non_ds = df_ols[df_ols["target_model"] != "deepseek-r1"].sort_values(["target_model", "shock_type", "split_seed", "seed", "method"]).reset_index(drop=True)
    max_non_ds_diff = float(np.max(np.abs(m_non_ds["post_quality"].to_numpy() - o_non_ds["post_quality"].to_numpy())))

    return {
        "deepseek_r1_exact_055_219_max_abs_err_usd": max_abs_err_usd,
        "deepseek_r1_exact_055_219_max_abs_err_micro_usd": max_abs_err_usd * 1e6,
        "deepseek_r1_stale_3_7_ratio_quantiles": [round(float(x), 6) for x in np.quantile(ratios, [0.0, 0.25, 0.5, 0.75, 1.0])],
        "ols_recovered_deepseek_by_split": ols_recovered_deepseek,
        "non_deepseek_3models_max_post_q_diff": max_non_ds_diff,
        "deepseek_asym_orig_delta_vs_pd_pp": {m: round(float((ds_asym_orig[m] - ds_asym_orig["PD-Base"]) * 100.0), 4) for m in ds_asym_orig.index},
        "deepseek_asym_ols_delta_vs_pd_pp": {m: round(float((ds_asym_ols[m] - ds_asym_ols["PD-Base"]) * 100.0), 4) for m in ds_asym_ols.index},
        "ols_n12_post_vs_pd": ols_n12,
        "ols_hier_vs_ewma_n12": ols_h2h_n12,
        "ols_hier_vs_ewma_n4": ols_h2h_n4,
    }


# =====================================================================
# MODULE C: AUTOBENCH-2026-10 VALIDATION-SPLIT LAM0 SENSITIVITY
# =====================================================================
def run_module_c(out_dir: Path) -> Dict[str, object]:
    ds_ab = load_autobench_contextual()
    proto_ab = json.loads((ROOT / "rescue" / "prospective_protocol.json").read_text(encoding="utf-8"))["prospective_tier_c2_autobench_contextual"]

    # Within-model cost-quality correlations across all 20 models
    corrs = {}
    for j, m in enumerate(ds_ab.model_names):
        r, _ = pearsonr(ds_ab.C[:, j], ds_ab.Q[:, j])
        corrs[m] = round(float(r), 4)
    neg_count = sum(1 for v in corrs.values() if v < 0)

    # Strict 50/15/35 (tr/val/te) split so lam0 is calibrated strictly out-of-sample on val!
    ab_methods = ("PD-Base", "RunningAvg-PM", "EWMA-PM", "BiCaR-Shared", "BiCaR-Hier-Clip", "TrueC-PD")
    T_ab = int(proto_ab["stream_length_T"])
    t_sh_ab = T_ab // 3
    rows = []
    for sp_seed in proto_ab["cv_split_seeds"]:
        rng = np.random.default_rng(sp_seed)
        perm = rng.permutation(ds_ab.n_samples)
        n_tr = int(round(0.50 * ds_ab.n_samples))   # 100
        n_va = int(round(0.15 * ds_ab.n_samples))   # 30
        tr, va, te = perm[:n_tr], perm[n_tr : n_tr + n_va], perm[n_tr + n_va :]
        feat = PromptFeaturizer(max_features=5000, svd_dim=32, ctx_svd_dim=8, ngram_range=(1, 2), random_state=sp_seed)
        f_tr = feat.fit_transform_all(ds_ab.prompts[tr])
        f_va = feat.transform_all(ds_ab.prompts[va])
        f_te = feat.transform_all(ds_ab.prompts[te])
        pc, pq = ds_ab.C[tr].mean(axis=0), ds_ab.Q[tr].mean(axis=0)
        c0, s0 = int(np.argmin(pc)), int(np.argmax(pq))
        for bb in proto_ab["backbones"]:
            pred = ExAnteRoutingPredictors(backbone=bb, alpha_q=10.0, alpha_c=10.0, n_ensemble=1, random_state=sp_seed)
            pred.fit(f_tr, ds_ab.Q[tr], ds_ab.C[tr])
            Qh_va, Ch_va = pred.predict_quality(f_va), pred.predict_cost(f_va)
            Qh_te, Ch_te = pred.predict_quality(f_te), pred.predict_cost(f_te)
            fold_stub = {"c0": c0, "s0": s0, "prior_q": pq, "prior_c": pc}
            for bf in proto_ab["budget_fracs"]:
                b = float(pc[c0] + bf * (pc[s0] - pc[c0]))
                lam0 = calibrate_static_lambda(Qh_va, Ch_va, ds_ab.C[va], b, c0)
                for target_m in ("Deepseek-v4-flash-0731", "Gpt-5.6-luna"):
                    m_idx = ds_ab.model_names.index(target_m)
                    for mult in proto_ab["shock_multipliers"]:
                        for seed in range(int(proto_ab["stream_seeds"])):
                            z = np.zeros(len(te), dtype=np.float64)
                            st0 = build_stream(
                                ds_ab.Q[te], ds_ab.C[te], Qh_te, Ch_te, z, np.zeros_like(ds_ab.Q[te]),
                                ds_ab.Q[te], ds_ab.C[te], Qh_te, Ch_te, z, np.zeros_like(ds_ab.Q[te]),
                                T=T_ab, pi_ood=0.0, schedule="id_only", seed=seed + 10 * sp_seed,
                            )
                            C_cf = st0.C_true.copy()
                            C_cf[t_sh_ab:, m_idx] *= float(mult)
                            st_cf = StreamBatch(
                                st0.indices, np.arange(T_ab) >= t_sh_ab, st0.Q_true, C_cf,
                                st0.Q_hat, st0.C_hat, st0.z_ood, st0.ens_std,
                                f"AB_{target_m}_{mult}x", float((np.arange(T_ab) >= t_sh_ab).mean()), st0.seed,
                            )
                            X_ctx = f_te["bicar_ctx"][st0.indices]
                            meta = {
                                "suite": "S4A_AutoBench_ValSplit_Sens",
                                "split_seed": sp_seed,
                                "backbone": bb,
                                "budget_frac": bf,
                                "target_model": target_m,
                                "shock_mult": float(mult),
                                "seed": seed,
                                "lam0": lam0,
                            }
                            rows.extend(eval_rescue_methods(st_cf, X_ctx, b, fold_stub, meta, ab_methods, pre_post_split=t_sh_ab))

    df_ab_val = pd.DataFrame(rows)
    df_ab_val.to_csv(out_dir / "suite4a_val_split_sensitivity.csv", index=False)

    summary_by_bb = {}
    for bb in ["ridge_dense", "hgb"]:
        sub = df_ab_val[df_ab_val["backbone"] == bb]
        summary_by_bb[bb] = {
            m: {
                "post_q": round(float(g["post_quality"].mean()), 5),
                "mean_br": round(float(g["budget_ratio"].mean()), 4),
                "max_br": round(float(g["budget_ratio"].max()), 4),
                "pct_gt_105": round(float((g["budget_ratio"] > 1.05).mean() * 100.0), 2),
            }
            for m, g in sub.groupby("method")
        }

    return {
        "n_models_negative_cost_quality_corr": f"{neg_count}/20",
        "mean_within_model_corr_c_q": round(float(np.mean(list(corrs.values()))), 4),
        "within_model_corr_c_q": corrs,
        "val_split_50_15_35_summary": summary_by_bb,
    }


# =====================================================================
# MODULE D: FIRST-PRINCIPLES ROOT-CAUSE & QUARANTINED EXPLORATORY DIAG
# =====================================================================
def compute_toy_gauss_seidel_trace() -> Dict[str, List[float]]:
    """Exact 2-arm warm-start single-model 5x shock (Delta = ln 5) comparison:
    EWMA-PM (gamma=0.95, mu=2) vs BiCaR-Hier (gamma_sh=0.992, mu_sh=30, gamma_m=0.985, mu_m=15).
    Alternating visits m = 1 (shocked), 2 (unshocked), 1, 2, ... for 60 steps (30 hits each).
    """
    delta = math.log(5.0)
    # Warm steady-state denominators before shock
    a_sh = 1.0 / (1.0 - 0.992)  # 125.0
    b_sh = 0.0
    w_sh = 0.0
    a_m = [1.0 / (1.0 - 0.985), 1.0 / (1.0 - 0.985)]  # 66.6667 each
    b_m = [0.0, 0.0]
    w_m = [0.0, 0.0]

    # EWMA-PM warm steady state
    s_e = [1.0 / (1.0 - 0.95), 1.0 / (1.0 - 0.95)]  # 20.0 each
    be_e = [0.0, 0.0]
    th_e = [0.0, 0.0]

    steps, hits = [], []
    ewma_gap, hier_gap, hier_wsh, hier_wm1, hier_wm2 = [], [], [], [], []

    hit_cnt = 0
    for step in range(1, 61):
        arm = 0 if (step % 2 == 1) else 1
        y = delta if arm == 0 else 0.0
        if arm == 0:
            hit_cnt += 1

        # EWMA-PM update
        s_e[arm] = 0.95 * s_e[arm] + 1.0
        be_e[arm] = 0.95 * be_e[arm] + y
        th_e[arm] = be_e[arm] / (s_e[arm] + 2.0)

        # BiCaR-Hier alternating Gauss-Seidel update
        y_sh = max(-3.0, min(3.0, y - w_m[arm]))
        a_sh = 0.992 * a_sh + 1.0
        b_sh = 0.992 * b_sh + y_sh
        w_sh = b_sh / (a_sh + 30.0)

        rem_y = max(-3.0, min(3.0, y - w_sh))
        a_m[arm] = 0.985 * a_m[arm] + 1.0
        b_m[arm] = 0.985 * b_m[arm] + rem_y
        w_m[arm] = b_m[arm] / (a_m[arm] + 15.0)

        if arm == 0:
            steps.append(step)
            hits.append(hit_cnt)
            ewma_gap.append(round(th_e[0] - th_e[1], 5))
            hier_gap.append(round((w_sh + w_m[0]) - (w_sh + w_m[1]), 5))
            hier_wsh.append(round(w_sh, 5))
            hier_wm1.append(round(w_m[0], 5))
            hier_wm2.append(round(w_m[1], 5))

    return {
        "delta_true": round(delta, 5),
        "hits_on_shocked_arm": hits,
        "ewma_rel_sep": ewma_gap,
        "hier_rel_sep": hier_gap,
        "hier_wsh_leakage": hier_wsh,
        "hier_wm_shocked": hier_wm1,
        "hier_wm_unshocked": hier_wm2,
    }


def run_exploratory_decoupled_policy(
    stream: StreamBatch,
    X_ctx: np.ndarray,
    target_b: float,
    cheapest_idx: int,
    prior_c_mean: np.ndarray,
    lambda_init: float,
) -> Dict[str, float]:
    """STRICTLY EXPLORATORY DIAGNOSTIC ONLY (retrospective S1/S2B ONLY; NEVER run on blind FusionBench/AutoBench!).
    Tests our mathematical root-cause hypothesis by removing the collinear intercept from w_sh
    (zero-intercept shared context, d=18) and setting per-model scalar EWMA to match EWMA-PM
    (pm=1, gamma_m=0.95, reg_m=2.0).
    """
    T, M = stream.Q_true.shape
    Q_hat, C_hat, Q_true, C_true = stream.Q_hat, stream.C_hat, stream.Q_true, stream.C_true
    X = np.asarray(X_ctx, dtype=np.float64)
    d = X.shape[1]

    # Zero-intercept shared prompt-context block + fast per-model scalar intercept (gamma_m=0.95, reg_m=2.0)
    A_sh = np.zeros((d, d), dtype=np.float64)
    b_sh = np.zeros(d, dtype=np.float64)
    I_sh = 30.0 * np.eye(d, dtype=np.float64)
    w_sh = np.zeros(d, dtype=np.float64)

    S_m = np.zeros(M, dtype=np.float64)
    b_m = np.zeros(M, dtype=np.float64)
    theta_m = np.zeros(M, dtype=np.float64)

    total_budget = float(target_b * T)
    c_fallback = float(prior_c_mean[cheapest_idx])
    scale_b = max(float(target_b), 1e-6)
    lam_max = 100.0 / scale_b
    lam = float(np.clip(lambda_init, 0.0, lam_max))
    cum_cost = 0.0
    q_real = np.zeros(T, dtype=np.float64)
    c_real = np.zeros(T, dtype=np.float64)

    for t in range(T):
        rem_steps = T - t
        rem_budget = total_budget - cum_cost
        x_t = X[t]
        if rem_budget <= (rem_steps - 1) * c_fallback + 0.5 * c_fallback:
            m_t = cheapest_idx
        else:
            tot_corr = np.clip(float(x_t @ w_sh) + theta_m, -2.2, 2.5)
            c_eff = C_hat[t] * np.exp(tot_corr)
            scores = Q_hat[t] - lam * c_eff
            max_aff = max(rem_budget - (rem_steps - 1) * c_fallback, c_fallback)
            aff = c_eff <= max_aff * 1.15
            if aff.any():
                scores = np.where(aff, scores, -1e18)
            m_t = int(np.argmax(scores))

        c_t = float(C_true[t, m_t])
        q_t = float(Q_true[t, m_t])
        q_real[t] = q_t
        c_real[t] = c_t
        cum_cost += c_t

        y_r = float(np.clip(np.log(max(c_t, 1e-8) / max(C_hat[t, m_t], 1e-8)), -3.0, 3.0))

        # 1. Fast per-model scalar intercept updated on residual after zero-intercept context
        rem_y = float(np.clip(y_r - float(x_t @ w_sh), -3.0, 3.0))
        S_m[m_t] = 0.95 * S_m[m_t] + 1.0
        b_m[m_t] = 0.95 * b_m[m_t] + rem_y
        theta_m[m_t] = b_m[m_t] / (S_m[m_t] + 2.0)

        # 2. Zero-intercept shared prompt-context updated on residual after fast per-model intercept
        target_sh = float(np.clip(y_r - theta_m[m_t], -3.0, 3.0))
        A_sh = 0.992 * A_sh + np.outer(x_t, x_t)
        b_sh = 0.992 * b_sh + target_sh * x_t
        if (t + 1) % 5 == 0 or t < 20:
            w_sh = np.linalg.solve(A_sh + I_sh, b_sh)

        lam = float(np.clip(lam + (0.02 / scale_b) * ((c_t - target_b) / scale_b), 0.0, lam_max))

    return {
        "mean_quality": float(q_real.mean()),
        "post_quality": float(q_real[T // 3 :].mean()),
        "budget_ratio": float(c_real.mean() / max(target_b, 1e-12)),
    }


def compute_anova_variance_decomp(ds_sp, ds_rb, ds_fb) -> List[Dict[str, object]]:
    """Two-way ANOVA variance decomposition of clipped log-billing residuals R_{i,m}
    into shared query effect (%Q), per-model effect (%M), and interaction (%E) on mixed 60/40 streams.
    """
    out = []
    specs = [
        ("RouterBench (Ridge)", ds_rb, ["MBPP", "Chinese-Eval", "GSM8K", "Enterprise-NLP", "MMLU"], "ridge_dense"),
        ("SPROUT (Ridge)", ds_sp, ["RAGBench", "MMLU-Pro", "GPQA", "MuSR", "MATH"], "ridge_dense"),
        ("FusionBench (Ridge)", ds_fb, ["trivia_qa", "squad", "openbook_qa", "commonsense_qa", "boolq", "math", "gpqa", "mbpp"], "ridge_dense"),
        ("FusionBench (HistGBR)", ds_fb, ["trivia_qa", "squad", "openbook_qa", "commonsense_qa", "boolq", "math", "gpqa", "mbpp"], "hgb"),
    ]
    for label, ds, doms, bb in specs:
        tot_vars, q_pcts, m_pcts, e_pcts = [], [], [], []
        for dom in doms:
            fold = prepare_fold_multi_backbone(ds, dom, 101, backbones=(bb,))
            st, _ = build_lodo_stream_for_bb(fold, bb, T=1000, pi_ood=0.40, schedule="mixed_uniform", seed=42)
            R = np.clip(np.log(np.maximum(st.C_true, 1e-8) / np.maximum(st.C_hat, 1e-8)), -3.0, 3.0)
            mu = R.mean()
            a_i = R.mean(axis=1, keepdims=True) - mu
            b_m = R.mean(axis=0, keepdims=True) - mu
            E = R - mu - a_i - b_m
            ss_tot = float(np.sum((R - mu) ** 2))
            if ss_tot > 0:
                tot_vars.append(float(np.var(R)))
                q_pcts.append(float(np.sum(a_i ** 2) * R.shape[1] / ss_tot * 100.0))
                m_pcts.append(float(np.sum(b_m ** 2) * R.shape[0] / ss_tot * 100.0))
                e_pcts.append(float(np.sum(E ** 2) / ss_tot * 100.0))
        out.append({
            "benchmark_backbone": label,
            "mean_total_var": round(float(np.mean(tot_vars)), 4),
            "pct_shared_query": round(float(np.mean(q_pcts)), 2),
            "pct_per_model": round(float(np.mean(m_pcts)), 2),
            "pct_interaction": round(float(np.mean(e_pcts)), 2),
            "ratio_M_to_Q": round(float(np.mean(m_pcts) / max(np.mean(q_pcts), 1e-9)), 3),
        })
    return out


def run_module_d(ds_sp, ds_rb, ds_fb) -> Dict[str, object]:
    toy = compute_toy_gauss_seidel_trace()
    anova = compute_anova_variance_decomp(ds_sp, ds_rb, ds_fb)

    # Strictly quarantined EXPLORATORY diagnostic on retrospective S2B & S1 (split=101, 3 seeds; ZERO blind data!)
    exp_s2b_rows = []
    T = 1200
    t_sh = T // 3
    for ds, excl, targets in [
        (ds_sp, "RAGBench", ["openai-gpt-4o-mini", "wxai-llama-3-3-70b-instruct", "openai-o3-mini"]),
        (ds_rb, "MBPP", ["gpt-3.5-turbo-1106", "zero-one-ai/Yi-34B-Chat"]),
    ]:
        fold = prepare_fold_multi_backbone(ds, excl, 101, backbones=("ridge_dense",))
        pc, c0, s0 = fold["prior_c"], fold["c0"], fold["s0"]
        pr = fold["preds_by_bb"]["ridge_dense"]
        b = float(pc[c0] + 0.20 * (pc[s0] - pc[c0]))
        lam0 = calibrate_static_lambda(pr["Qh_va"], pr["Ch_va"], fold["C_va"], b, c0)
        for tm in targets:
            m_idx = ds.model_names.index(tm)
            for dtype in ["5x_hike_at_T3", "0.3x_cut_at_T3", "gradual_1to5x"]:
                for seed in range(3):
                    st0, X_ctx = build_id_stream_for_bb(fold, "ridge_dense", T=T, seed=seed + 200 * 101)
                    C_cf = st0.C_true.copy()
                    if dtype == "5x_hike_at_T3":
                        C_cf[t_sh:, m_idx] *= 5.0
                    elif dtype == "0.3x_cut_at_T3":
                        C_cf[t_sh:, m_idx] *= 0.30
                    elif dtype == "gradual_1to5x":
                        ramp = 1.0 + 4.0 * np.clip((np.arange(T) - 200) / 800.0, 0.0, 1.0)
                        C_cf[:, m_idx] *= ramp
                    st_cf = StreamBatch(st0.indices, np.arange(T) >= t_sh, st0.Q_true, C_cf, st0.Q_hat, st0.C_hat, st0.z_ood, st0.ens_std, dtype, 0.67, seed)
                    r_pd = run_online_policy(st_cf, b, c0, s0, fold["prior_q"], pc, lam0, policy_type="pd_base", eta=0.02)
                    r_ew = run_calibration_baseline(st_cf, b, c0, pc, lam0, mode="ewma_pm", pacer="pd_base", eta=0.02)
                    r_hc = run_calibration_baseline(st_cf, b, c0, pc, lam0, mode="bicar_hier_clipped", X_ctx=X_ctx, pacer="pd_base", eta=0.02)
                    r_ex = run_exploratory_decoupled_policy(st_cf, X_ctx, b, c0, pc, lam0)
                    exp_s2b_rows.append({
                        "model": tm, "dtype": dtype, "seed": seed,
                        "PD-Base": float(r_pd["q_realized"][t_sh:].mean()),
                        "EWMA-PM": float(r_ew["q_realized"][t_sh:].mean()),
                        "BiCaR-Hier-Clip": float(r_hc["q_realized"][t_sh:].mean()),
                        "Expl-Decoupled": r_ex["post_quality"],
                    })

    df_ex_s2b = pd.DataFrame(exp_s2b_rows)
    s2b_means = {m: round(float((df_ex_s2b[m] - df_ex_s2b["PD-Base"]).mean() * 100.0), 3) for m in ["EWMA-PM", "BiCaR-Hier-Clip", "Expl-Decoupled"]}

    exp_s1_rows = []
    for ds, dom in [(ds_rb, "MBPP"), (ds_rb, "Chinese-Eval"), (ds_sp, "RAGBench")]:
        fold = prepare_fold_multi_backbone(ds, dom, 101, backbones=("ridge_dense",))
        pc, c0, s0 = fold["prior_c"], fold["c0"], fold["s0"]
        pr = fold["preds_by_bb"]["ridge_dense"]
        b = float(pc[c0] + 0.20 * (pc[s0] - pc[c0]))
        lam0 = calibrate_static_lambda(pr["Qh_va"], pr["Ch_va"], fold["C_va"], b, c0)
        for seed in range(3):
            st, X_ctx = build_lodo_stream_for_bb(fold, "ridge_dense", T=1200, pi_ood=0.40, schedule="mixed_uniform", seed=seed + 10 * 101)
            r_pd = run_online_policy(st, b, c0, s0, fold["prior_q"], pc, lam0, policy_type="pd_base", eta=0.02)
            r_ew = run_calibration_baseline(st, b, c0, pc, lam0, mode="ewma_pm", pacer="pd_base", eta=0.02)
            r_sh = run_bicar_policy(st, X_ctx, b, c0, pc, lam0, pacer="pd_base", eta=0.02, mode="shared")
            r_hc = run_calibration_baseline(st, b, c0, pc, lam0, mode="bicar_hier_clipped", X_ctx=X_ctx, pacer="pd_base", eta=0.02)
            r_ex = run_exploratory_decoupled_policy(st, X_ctx, b, c0, pc, lam0)
            exp_s1_rows.append({
                "domain": dom, "seed": seed,
                "PD-Base": float(r_pd["mean_quality"]),
                "EWMA-PM": float(r_ew["mean_quality"]),
                "BiCaR-Shared": float(r_sh["mean_quality"]),
                "BiCaR-Hier-Clip": float(r_hc["mean_quality"]),
                "Expl-Decoupled": r_ex["mean_quality"],
            })
    df_ex_s1 = pd.DataFrame(exp_s1_rows)
    s1_by_dom = {}
    for dom, g in df_ex_s1.groupby("domain"):
        s1_by_dom[dom] = {m: round(float((g[m] - g["PD-Base"]).mean() * 100.0), 3) for m in ["EWMA-PM", "BiCaR-Shared", "BiCaR-Hier-Clip", "Expl-Decoupled"]}

    return {
        "classification": "STRICTLY_EXPLORATORY_RETROSPECTIVE_DIAGNOSIS_ONLY (ZERO blind FusionBench/AutoBench execution)",
        "toy_gauss_seidel_vs_ewma": toy,
        "anova_variance_decomposition": anova,
        "exploratory_s2b_delta_vs_pd_pp": s2b_means,
        "exploratory_s1_by_domain_delta_vs_pd_pp": s1_by_dom,
    }


# =====================================================================
# MODULE E: PUBLICATION FIGURES (FIG13-FIG14) & TABLES (TABLE11-TABLE12)
# =====================================================================
def generate_figures_and_tables(mod_a: Dict, mod_d: Dict, out_dir: Path) -> None:
    plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False})

    # FIG 13: Root-Cause Mechanics — (a) Warm-Start Shock Response & Gauss-Seidel Leakage, (b) 2-Way ANOVA Variance Decomposition
    toy = mod_d["toy_gauss_seidel_vs_ewma"]
    anova = mod_d["anova_variance_decomposition"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 4.7))

    hits = toy["hits_on_shocked_arm"]
    ax1.axhline(toy["delta_true"], color="#2ca02c", ls="--", lw=1.2, label=r"True shock $\ln 5 = 1.609$")
    ax1.plot(hits, toy["ewma_rel_sep"], color="#ff7f0e", lw=2.2, marker="o", ms=3.5, label=r"EWMA-PM ($\gamma=0.95,\mu=2$): $\theta_1 - \theta_2$")
    ax1.plot(hits, toy["hier_rel_sep"], color="#1f77b4", lw=2.2, marker="s", ms=3.5, label=r"BiCaR-Hier ($\gamma_m=0.985,\mu_m=15$): $\hat{\delta}_1 - \hat{\delta}_2$")
    ax1.plot(hits, toy["hier_wsh_leakage"], color="#d62728", lw=1.8, ls="-.", label=r"Leaked shared intercept $w_{\mathrm{sh},0}$ (spills to unshocked arms)")
    ax1.set_xlabel("Post-Shock Visits to Shocked Arm $k$ (Warm Steady State)")
    ax1.set_ylabel("Log-Cost Calibration Response (nats)")
    ax1.set_title("(a) Why EWMA-PM Beats BiCaR-Hier Under 5x Price Shock")
    ax1.legend(frameon=False, fontsize=8, loc="upper left")
    ax1.set_ylim(-0.05, 1.85)

    labels = [r["benchmark_backbone"].replace(" (", "\n(") for r in anova]
    q_vals = [r["pct_shared_query"] for r in anova]
    m_vals = [r["pct_per_model"] for r in anova]
    e_vals = [r["pct_interaction"] for r in anova]
    x = np.arange(len(labels))
    w = 0.56
    ax2.bar(x, q_vals, width=w, label="Shared Query Shift (%Q)", color="#17becf")
    ax2.bar(x, m_vals, width=w, bottom=q_vals, label="Per-Model Shift (%M)", color="#ff7f0e")
    ax2.bar(x, e_vals, width=w, bottom=np.array(q_vals) + np.array(m_vals), label="Residual / Latent CoT Interaction (%E)", color="#cccccc")
    for xi, qv, mv in zip(x, q_vals, m_vals):
        ax2.text(xi, qv / 2, f"{qv:.1f}%", ha="center", va="center", fontsize=8.5, fontweight="bold", color="#003344")
        ax2.text(xi, qv + mv / 2, f"{mv:.1f}%", ha="center", va="center", fontsize=8, fontweight="bold", color="#552200")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.5)
    ax2.set_ylabel("Share of Log-Billing Residual Variance (%)")
    ax2.set_title("(b) Residual Variance Structure Explains Shared vs. EWMA Flip")
    ax2.legend(frameon=True, facecolor="white", edgecolor="none", framealpha=0.92, fontsize=8, loc="upper center", ncol=1)
    ax2.set_ylim(0, 128)
    fig.tight_layout()
    fig.savefig(out_dir / "fig13_root_cause_gauss_seidel_ewma.png", dpi=300)
    plt.close(fig)

    # FIG 14: Regime Comparison & Budget Overrun Tails
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 4.8), gridspec_kw={"width_ratios": [1.25, 1.0]})

    # Panel (a): Grouped bar across the 5 defining empirical regimes (pp vs PD-Base)
    regimes = [
        "S2B Tariff Drift\n(n=5 models)",
        "FB Blind Shocks\n(n=4 models)",
        "FB Blind LODO\nRidge (n=8)",
        "FB Blind LODO\nHistGBR (n=8)",
        "S4B Holdouts\nRidge (n=10)",
    ]
    # Extract exact means from mod_a
    df2 = pd.read_csv(RES_DIR / "rescue_suite2_price_drift.csv")
    df2b = df2[df2["suite"] == "S2B_BillDrift"].copy()
    df2b["target_model"] = df2b["regime"].str.split("|").str[0]
    s2b_ew = paired_cluster(df2b, "target_model", "EWMA-PM", "PD-Base", "post_quality")["mean_diff"] * 100
    s2b_sh = paired_cluster(df2b, "target_model", "BiCaR-Shared", "PD-Base", "post_quality")["mean_diff"] * 100
    s2b_hc = paired_cluster(df2b, "target_model", "BiCaR-Hier-Clip", "PD-Base", "post_quality")["mean_diff"] * 100

    p2_map = {e["comparison"]: e["cluster_models"]["mean_diff"] * 100 for e in mod_a["family_p2_fb_shocks"]}
    p1_map = {(e["slice"], e["comparison"]): e["stats"]["mean_diff"] * 100 for e in mod_a["family_p1_fb_mixed"]}
    tb_map = {(e["slice"], e["comparison"]): e["stats"]["mean_diff"] * 100 for e in mod_a["family_tier_b_holdouts"]}

    vals_ew = [s2b_ew, p2_map["EWMA-PM vs PD-Base"], p1_map[("FusionBench ridge_dense mixed_uniform", "EWMA-PM vs PD-Base")], p1_map[("FusionBench hgb mixed_uniform", "EWMA-PM vs PD-Base")], tb_map[("Holdouts All-10 ridge_dense mixed_uniform", "EWMA-PM vs PD-Base")]]
    vals_sh = [s2b_sh, p2_map["BiCaR-Shared vs PD-Base"], p1_map[("FusionBench ridge_dense mixed_uniform", "BiCaR-Shared vs PD-Base")], p1_map[("FusionBench hgb mixed_uniform", "BiCaR-Shared vs PD-Base")], tb_map[("Holdouts All-10 ridge_dense mixed_uniform", "BiCaR-Shared vs PD-Base")]]
    vals_hc = [s2b_hc, p2_map["BiCaR-Hier-Clip vs PD-Base"], p1_map[("FusionBench ridge_dense mixed_uniform", "BiCaR-Hier-Clip vs PD-Base")], p1_map[("FusionBench hgb mixed_uniform", "BiCaR-Hier-Clip vs PD-Base")], tb_map[("Holdouts All-10 ridge_dense mixed_uniform", "BiCaR-Hier-Clip vs PD-Base")]]

    xr = np.arange(len(regimes))
    wr = 0.25
    ax1.bar(xr - wr, vals_ew, width=wr, label="EWMA-PM (per-model scalar)", color="#ff7f0e")
    ax1.bar(xr, vals_sh, width=wr, label="BiCaR-Shared (shared context)", color="#17becf")
    ax1.bar(xr + wr, vals_hc, width=wr, label="BiCaR-Hier-Clip (hierarchical)", color="#1f77b4")
    ax1.axhline(0.0, color="black", lw=0.8)
    ax1.set_xticks(xr)
    ax1.set_xticklabels(regimes, fontsize=8)
    ax1.set_ylabel("Clustered Quality Delta vs PD-Base (pp)")
    ax1.set_title("(a) Regime-Dependent Specialization Across 5 Evaluation Axes")
    ax1.legend(frameon=False, fontsize=8, loc="upper right")

    # Panel (b): Worst-case max B/b across suites for PD-Base, EWMA-PM, BiCaR-Hier-Clip, TrueC-PD
    t_df = pd.DataFrame(mod_a["budget_overrun_tails"])
    suites_plot = [
        ("Rescue S1: Multi-Split LODO", "S1 LODO"),
        ("Rescue S2B: Multi-Split Bill Drift", "S2B Drift"),
        ("Rescue S3A: FusionBench LODO", "S3A FB LODO"),
        ("Rescue S3B: FusionBench Shocks", "S3B FB Shk"),
        ("Rescue S4A: AutoBench Contextual", "S4A AutoB."),
    ]
    xb = np.arange(len(suites_plot))
    wb = 0.19
    for idx_m, (m, col) in enumerate([("PD-Base", "#7f7f7f"), ("EWMA-PM", "#ff7f0e"), ("BiCaR-Hier-Clip", "#1f77b4"), ("TrueC-PD", "#2ca02c")]):
        max_vals = []
        for sfull, _ in suites_plot:
            row = t_df[(t_df["suite"] == sfull) & (t_df["method"] == m)]
            max_vals.append(float(row["max_br"].iloc[0]) if len(row) else np.nan)
        ax2.bar(xb + (idx_m - 1.5) * wb, max_vals, width=wb, label=m, color=col)
    ax2.axhline(1.00, color="black", lw=1.0, ls="--", label="Target Budget ($B/b = 1.00$)")
    ax2.set_xticks(xb)
    ax2.set_xticklabels([s[1] for s in suites_plot], fontsize=8)
    ax2.set_ylabel("Worst-Case Stream Spend Ratio (Max $B/b$)")
    ax2.set_title("(b) Tail Budget Overruns (Soft Reserve Guard, Not Strict Cap)")
    ax2.set_ylim(0.90, 1.78)
    ax2.legend(frameon=False, fontsize=7.5, loc="upper left", ncol=2)
    fig.tight_layout()
    fig.savefig(out_dir / "fig14_regime_map_and_budget_tails.png", dpi=300)
    plt.close(fig)

    # TABLE 11: Master Multi-Level Holm-Bonferroni Statistical Table
    md11 = [
        "| Family (Tier) | Slice & Comparison | Cluster Unit ($p_{\\min}$) | Mean $\\Delta$ | Wins | Exact Wilc $p$ | Exact Perm $p$ | Family $p_{\\text{Holm}}$ | Cluster 95% CI |",
        "|---|---|---|---:|:---:|---:|---:|---:|---:|",
    ]
    tex11 = [
        "\\begin{tabular}{lllrccccr}",
        "\\toprule",
        "Family & Slice & Comparison & Mean $\\Delta$ & Wins & Wilc $p$ & Perm $p$ & $p_{\\text{Holm}}$ & 95\\% CI \\\\",
        "\\midrule",
    ]
    for fam_key, is_mae in [
        ("family_p1_fb_mixed", False),
        ("family_p1b_fb_pooled", False),
        ("family_h2h_complexity", False),
        ("family_r1_s1_mixed", False),
        ("family_tier_b_holdouts", False),
        ("family_m_mae", True),
    ]:
        for e in mod_a[fam_key]:
            st = e["stats"]
            scale = 1.0 if is_mae else 100.0
            unit = "" if is_mae else " pp"
            d_str = f"{st['mean_diff']*scale:+.3f}{unit}"
            ci_str = f"[{st['ci_lo']*scale:+.3f}, {st['ci_hi']*scale:+.3f}]"
            md11.append(
                f"| {e['family']} | {e['slice']}: {e['comparison']} | {e['cluster']} (`{st['p_min_floor']:.4f}`) | {d_str} | {st['wins']} | {st['wilcoxon_p']:.4f} | {st['perm_p']:.4f} | **{st['wilcoxon_p_holm']:.4f}** | {ci_str} |"
            )
            f_tex = e["family"].replace("_", "\\_")
            s_tex = e["slice"].replace("_", "\\_")
            c_tex = e["comparison"].replace("_", "\\_")
            tex11.append(
                f"{f_tex} & {s_tex} & {c_tex} & {d_str} & {st['wins']} & {st['wilcoxon_p']:.4f} & {st['perm_p']:.4f} & {st['wilcoxon_p_holm']:.4f} & {ci_str} \\\\"
            )
    # Add Exploratory Meta-Cluster n=9 row
    m9 = mod_a["exploratory_meta_n9_shocks"]["hier_clip_vs_ewma_n9"]
    md11.append(
        f"| Exploratory Meta | Pooled Shock Models (S2B+S3B): BiCaR-Hier-Clip vs EWMA-PM | n=9 models (`0.0039`) | {m9['mean_diff']*100:+.3f} pp | {m9['wins']} | {m9['wilcoxon_p']:.4f} | {m9['perm_p']:.4f} | *Exploratory* | [{m9['ci_lo']*100:+.3f}, {m9['ci_hi']*100:+.3f}] |"
    )
    tex11.append(
        f"Exploratory Meta & Pooled Shocks (S2B+S3B) & BiCaR-Hier-Clip vs EWMA-PM & {m9['mean_diff']*100:+.3f} pp & {m9['wins']} & {m9['wilcoxon_p']:.4f} & {m9['perm_p']:.4f} & -- & [{m9['ci_lo']*100:+.3f}, {m9['ci_hi']*100:+.3f}] \\\\"
    )
    tex11.extend(["\\bottomrule", "\\end{tabular}"])
    (out_dir / "table11_master_holm_multilevel.md").write_text("\n".join(md11) + "\n", encoding="utf-8")
    (out_dir / "table11_master_holm_multilevel.tex").write_text("\n".join(tex11) + "\n", encoding="utf-8")

    # TABLE 12: Complete Budget Overrun Tail Distributions (Rescue Suites 1-5)
    md12 = [
        "| Suite | Method | Streams | Mean $B/b$ | Median $B/b$ | p95 $B/b$ | p99 $B/b$ | Max $B/b$ | $>2\\%$ | $>5\\%$ | $>10\\%$ | Mean FB |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    tex12 = [
        "\\begin{tabular}{llrrrrrrrrrr}",
        "\\toprule",
        "Suite & Method & $N$ & Mean & Med & p95 & p99 & Max & $>2\\%$ & $>5\\%$ & $>10\\%$ & FB\\% \\\\",
        "\\midrule",
    ]
    keep_methods = {"PD-Base", "EWMA-PM", "Receipt-IO", "BiCaR-Shared", "BiCaR-Hier-Clip", "TrueC-PD"}
    for r in mod_a["budget_overrun_tails"]:
        if not r["suite"].startswith("Rescue ") or r["method"] not in keep_methods:
            continue
        md12.append(
            f"| {r['suite']} | {r['method']} | {r['n_streams']} | {r['mean_br']:.4f} | {r['median_br']:.4f} | {r['p95_br']:.4f} | {r['p99_br']:.4f} | **{r['max_br']:.4f}** | {r['pct_gt_102']:.1f}% | {r['pct_gt_105']:.1f}% | {r['pct_gt_110']:.1f}% | {r['mean_fallback_pct']:.2f}% |"
        )
        s_tex = r["suite"].replace("Rescue ", "").replace("_", "\\_")
        tex12.append(
            f"{s_tex} & {r['method']} & {r['n_streams']} & {r['mean_br']:.4f} & {r['median_br']:.4f} & {r['p95_br']:.4f} & {r['p99_br']:.4f} & {r['max_br']:.4f} & {r['pct_gt_102']:.1f}\\% & {r['pct_gt_105']:.1f}\\% & {r['pct_gt_110']:.1f}\\% & {r['mean_fallback_pct']:.2f}\\% \\\\"
        )
    tex12.extend(["\\bottomrule", "\\end{tabular}"])
    (out_dir / "table12_budget_overrun_tails.md").write_text("\n".join(md12) + "\n", encoding="utf-8")
    (out_dir / "table12_budget_overrun_tails.tex").write_text("\n".join(tex12) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=str, default=str(ROOT / "rescue_v3"))
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    print("[v3] Loading authentic verified datasets...", flush=True)
    ds_sp, _, _, _, _ = load_sprout_with_tokens()
    ds_rb = load_routerbench(variant="0shot")
    ds_fb = load_fusionbench(return_tokens=False)

    print("[v3] Module A: Master multi-level Holm stats, LOO sensitivity & budget tails...", flush=True)
    mod_a = run_module_a()

    print("[v3] Module B: FusionBench deepseek-r1 $0.55/$2.19 proof & train-only 2-param OLS Suite 3B...", flush=True)
    mod_b = run_module_b(out_dir)

    print("[v3] Module C: AutoBench-2026-10 fixed val-split lam0 sensitivity & corr(C,Q)...", flush=True)
    mod_c = run_module_c(out_dir)

    print("[v3] Module D: First-principles Gauss-Seidel trace, ANOVA & quarantined exploratory diagnostic...", flush=True)
    mod_d = run_module_d(ds_sp, ds_rb, ds_fb)

    print("[v3] Module E: Generating fig13-fig14 & table11-table12...", flush=True)
    generate_figures_and_tables(mod_a, mod_d, out_dir)

    summary = {
        "schema_version": "3.0",
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "module_a_master_stats": mod_a,
        "module_b_fusionbench_ols": mod_b,
        "module_c_autobench_val_split": mod_c,
        "module_d_root_cause_exploratory": mod_d,
    }
    (out_dir / "v3_diagnostics_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[v3] COMPLETED ALL MODULES A-E IN {time.perf_counter() - t0:.1f}s!", flush=True)
    print("  Trigger Substantively Fired:", mod_a["simplification_trigger_audit"]["substantively_fired_on_accuracy"])
    print("  Meta n=9 Shocks (Hier-Clip vs EWMA):", mod_a["exploratory_meta_n9_shocks"]["hier_clip_vs_ewma_n9"])
    print("  DeepSeek-R1 max err (micro-USD):", mod_b["deepseek_r1_exact_055_219_max_abs_err_micro_usd"])
    print("  AutoBench neg corr(C,Q):", mod_c["n_models_negative_cost_quality_corr"], "mean r=", mod_c["mean_within_model_corr_c_q"])
    print("  Exploratory S2B delta vs PD (pp):", mod_d["exploratory_s2b_delta_vs_pd_pp"])
    print("  Exploratory S1 delta vs PD (pp):", mod_d["exploratory_s1_by_domain_delta_vs_pd_pp"])


if __name__ == "__main__":
    main()
