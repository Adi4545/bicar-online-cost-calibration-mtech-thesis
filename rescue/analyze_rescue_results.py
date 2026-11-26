#!/usr/bin/env python3
"""Clustered statistical inference, simplification-trigger audit, 4 figures (fig9-fig12),
and 4 LaTeX/Markdown tables (table7-table10) for BiCaR Scientific Rescue Suites 1-5.
"""
from __future__ import annotations

import itertools
import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
RES_DIR = ROOT / "rescue" / "results"
FIG_DIR = ROOT / "paper" / "figures"
TAB_DIR = ROOT / "results" / "tables"
FIG_DIR.mkdir(parents=True, exist_ok=True)
TAB_DIR.mkdir(parents=True, exist_ok=True)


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
    order = np.argsort(pvals)
    adj = [0.0] * m
    prev = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * pvals[idx])
        prev = max(prev, val)
        adj[idx] = float(prev)
    return adj


def summarize_paired_table(df: pd.DataFrame, cluster_col: str, ref: str, candidates: List[str], metric: str = "mean_quality", lower_is_better: bool = False) -> Dict[str, Dict[str, object]]:
    g = df.groupby([cluster_col, "method"], as_index=False)[metric].mean()
    piv = g.pivot(index=cluster_col, columns="method", values=metric)
    out = {}
    for cand in candidates:
        if cand in piv.columns and ref in piv.columns:
            sub = piv[[cand, ref]].dropna()
            out[cand] = cluster_stats(sub[cand].to_numpy(), sub[ref].to_numpy(), lower_is_better=lower_is_better)
    return out


def analyze_all() -> Dict[str, object]:
    summary: Dict[str, object] = {}

    # 1. Suite 1 Multi-Split LODO
    df1 = pd.read_csv(RES_DIR / "rescue_suite1_lodo_multisplit.csv")
    cands_lodo = ["RunningAvg-PM", "EWMA-PM", "BiCaR-Shared", "BiCaR-Hier", "BiCaR-Hier-Clip", "TrueC-PD"]
    s1_res: Dict[str, object] = {}
    for bb in ["ridge_dense", "hgb"]:
        for sched in ["ALL", "mixed_uniform", "ood_mid_burst"]:
            sub = df1[df1["backbone"] == bb] if sched == "ALL" else df1[(df1["backbone"] == bb) & (df1["schedule"] == sched)]
            s1_res[f"{bb}|{sched}|vs_PD"] = summarize_paired_table(sub, "ood_domain", "PD-Base", cands_lodo, "mean_quality")
            s1_res[f"{bb}|{sched}|vs_EWMA"] = summarize_paired_table(sub, "ood_domain", "EWMA-PM", ["BiCaR-Shared", "BiCaR-Hier", "BiCaR-Hier-Clip"], "mean_quality")
            # Compare BiCaR-Hier-Clip MAE against EWMA-PM and self-raw MAE on each domain
            s1_res[f"{bb}|{sched}|mae_vs_EWMA"] = summarize_paired_table(sub, "ood_domain", "EWMA-PM", ["BiCaR-Shared", "BiCaR-Hier", "BiCaR-Hier-Clip"], "log_cost_mae_cal", lower_is_better=True)
            hsub = sub[sub["method"] == "BiCaR-Hier-Clip"].groupby("ood_domain", as_index=False)[["log_cost_mae_cal", "log_cost_mae_raw"]].mean()
            s1_res[f"{bb}|{sched}|hier_mae_cal_vs_raw"] = cluster_stats(hsub["log_cost_mae_cal"].to_numpy(), hsub["log_cost_mae_raw"].to_numpy(), lower_is_better=True)
    summary["suite1_lodo_multisplit"] = s1_res

    # 2. Suite 2 Price Drift & SPROUT Token-Table Counterfactuals
    df2 = pd.read_csv(RES_DIR / "rescue_suite2_price_drift.csv")
    df2a = df2[df2["suite"] == "S2A_SPROUT_TokenTable"]
    df2b = df2[df2["suite"] == "S2B_BillDrift"].copy()
    df2b["target_model"] = df2b["regime"].str.split("|").str[0]
    s2a_by_regime = df2a.groupby(["regime", "method"], as_index=False)[["mean_quality", "post_quality", "budget_ratio", "log_cost_mae_cal"]].mean()
    s2a_pivot = s2a_by_regime.pivot(index="regime", columns="method", values="post_quality")
    s2b_by_regime = df2b.groupby(["regime", "method"], as_index=False)[["mean_quality", "post_quality", "budget_ratio", "log_cost_mae_cal"]].mean()
    s2b_all = summarize_paired_table(df2b, "regime", "PD-Base", ["RunningAvg-PM", "EWMA-PM", "BiCaR-Shared", "BiCaR-Hier", "BiCaR-Hier-Clip", "TrueC-PD"], "post_quality")
    s2b_vs_ewma = summarize_paired_table(df2b, "regime", "EWMA-PM", ["BiCaR-Hier", "BiCaR-Hier-Clip"], "post_quality")
    s2b_models_vs_pd = summarize_paired_table(df2b, "target_model", "PD-Base", ["RunningAvg-PM", "EWMA-PM", "BiCaR-Shared", "BiCaR-Hier", "BiCaR-Hier-Clip", "TrueC-PD"], "post_quality")
    s2b_models_vs_ewma = summarize_paired_table(df2b, "target_model", "EWMA-PM", ["BiCaR-Hier", "BiCaR-Hier-Clip"], "post_quality")
    summary["suite2_price_drift"] = {
        "s2a_token_post_quality": s2a_pivot.round(5).to_dict(),
        "s2a_token_overall_mean": df2a.groupby("method")[["mean_quality", "post_quality", "budget_ratio", "log_cost_mae_cal"]].mean().round(5).to_dict(orient="index"),
        "s2b_bill_drift_n5_models_post_vs_PD": s2b_models_vs_pd,
        "s2b_bill_drift_n5_models_post_vs_EWMA": s2b_models_vs_ewma,
        "s2b_bill_drift_n15_post_vs_PD": s2b_all,
        "s2b_bill_drift_n15_post_vs_EWMA": s2b_vs_ewma,
        "s2b_by_type": {
            dt: df2b[df2b["regime"].str.endswith(dt)].groupby("method")[["mean_quality", "post_quality", "budget_ratio"]].mean().round(5).to_dict(orient="index")
            for dt in ["5x_hike_at_T3", "0.3x_cut_at_T3", "gradual_1to5x"]
        },
    }

    # 3. Suite 3 Blind Prospective FusionBench
    df3a = pd.read_csv(RES_DIR / "rescue_suite3_fusionbench_lodo.csv")
    df3b = pd.read_csv(RES_DIR / "rescue_suite3_fusionbench_shocks.csv")
    fb_lodo: Dict[str, object] = {}
    for bb in ["ridge_dense", "hgb"]:
        for sched in ["ALL", "mixed_uniform", "ood_mid_burst"]:
            sub = df3a[df3a["backbone"] == bb] if sched == "ALL" else df3a[(df3a["backbone"] == bb) & (df3a["schedule"] == sched)]
            fb_lodo[f"{bb}|{sched}|vs_PD"] = summarize_paired_table(sub, "ood_domain", "PD-Base", cands_lodo, "mean_quality")
            fb_lodo[f"{bb}|{sched}|vs_EWMA"] = summarize_paired_table(sub, "ood_domain", "EWMA-PM", ["BiCaR-Shared", "BiCaR-Hier", "BiCaR-Hier-Clip"], "mean_quality")
            fb_lodo[f"{bb}|{sched}|mae_vs_EWMA"] = summarize_paired_table(sub, "ood_domain", "EWMA-PM", ["BiCaR-Shared", "BiCaR-Hier", "BiCaR-Hier-Clip"], "log_cost_mae_cal", lower_is_better=True)
            hsub = sub[sub["method"] == "BiCaR-Hier-Clip"].groupby("ood_domain", as_index=False)[["log_cost_mae_cal", "log_cost_mae_raw"]].mean()
            fb_lodo[f"{bb}|{sched}|hier_mae_cal_vs_raw"] = cluster_stats(hsub["log_cost_mae_cal"].to_numpy(), hsub["log_cost_mae_raw"].to_numpy(), lower_is_better=True)

    df3b["cell"] = df3b["target_model"] + "|" + df3b["shock_type"]
    fb_shocks_n12 = summarize_paired_table(df3b, "cell", "PD-Base", ["RunningAvg-PM", "EWMA-PM", "Receipt-Scalar", "Receipt-IO", "BiCaR-Shared", "BiCaR-Hier", "BiCaR-Hier-Clip", "TrueC-PD"], "post_quality")
    fb_shocks_n4 = summarize_paired_table(df3b, "target_model", "PD-Base", ["RunningAvg-PM", "EWMA-PM", "Receipt-Scalar", "Receipt-IO", "BiCaR-Shared", "BiCaR-Hier", "BiCaR-Hier-Clip", "TrueC-PD"], "post_quality")
    fb_shocks_n4_vs_ewma = summarize_paired_table(df3b, "target_model", "EWMA-PM", ["BiCaR-Hier", "BiCaR-Hier-Clip", "Receipt-IO"], "post_quality")
    summary["suite3_fusionbench_prospective"] = {
        "lodo_n8_domains": fb_lodo,
        "shocks_n12_cells_post_vs_PD": fb_shocks_n12,
        "shocks_n4_models_post_vs_PD": fb_shocks_n4,
        "shocks_n4_models_vs_ewma": fb_shocks_n4_vs_ewma,
        "shocks_vs_ewma_n12": summarize_paired_table(df3b, "cell", "EWMA-PM", ["BiCaR-Hier", "BiCaR-Hier-Clip", "Receipt-IO"], "post_quality"),
        "shocks_by_type": {
            st: df3b[df3b["shock_type"] == st].groupby("method")[["mean_quality", "post_quality", "budget_ratio", "log_cost_mae_cal"]].mean().round(5).to_dict(orient="index")
            for st in df3b["shock_type"].unique()
        },
    }

    # 4. Suite 4 Contextual AutoBench & Clean Internal Holdouts
    df4a = pd.read_csv(RES_DIR / "rescue_suite4a_autobench_contextual.csv")
    df4b = pd.read_csv(RES_DIR / "rescue_suite4b_virgin_holdouts.csv")
    df4a["cell"] = df4a["target_model"] + "|" + df4a["shock_mult"].astype(str)
    s4a_sum = {
        bb: df4a[df4a["backbone"] == bb].groupby("method")[["mean_quality", "post_quality", "budget_ratio", "log_cost_mae_cal"]].mean().round(5).to_dict(orient="index")
        for bb in ["ridge_dense", "hgb"]
    }
    s4b_mixed = df4b[df4b["schedule"] == "mixed_uniform"]
    s4b_virgin_mixed = s4b_mixed[s4b_mixed["virgin_both_pilots"] == True]
    summary["suite4_autobench_and_holdouts"] = {
        "autobench_contextual_by_backbone": s4a_sum,
        "autobench_max_budget_ratio_by_method": df4a.groupby("method")["budget_ratio"].max().round(4).to_dict(),
        "autobench_max_budget_ratio_by_bb_method": {
            bb: df4a[df4a["backbone"] == bb].groupby("method")["budget_ratio"].max().round(4).to_dict()
            for bb in ["ridge_dense", "hgb"]
        },
        "holdouts_mixed_all10_vs_PD": {
            bb: summarize_paired_table(s4b_mixed[s4b_mixed["backbone"] == bb], "ood_domain", "PD-Base", cands_lodo, "mean_quality")
            for bb in ["ridge_dense", "hgb"]
        },
        "holdouts_virgin7_both_pilots_mixed_mean": {
            f"{bb}|{meth}": vals
            for (bb, meth), vals in s4b_virgin_mixed.groupby(["backbone", "method"])[["mean_quality", "budget_ratio", "log_cost_mae_cal"]].mean().round(5).to_dict(orient="index").items()
        },
    }

    # 5. Suite 5 Pareto + Latency
    df5 = pd.read_csv(RES_DIR / "rescue_suite5_pareto.csv")
    lat = json.loads((RES_DIR / "rescue_suite5_latency.json").read_text(encoding="utf-8"))
    pareto_means = df5.groupby(["scenario", "budget_frac", "method"], as_index=False)[["mean_quality", "mean_cost", "budget_ratio"]].mean()
    summary["suite5_pareto_latency"] = {
        "latency": lat,
        "pareto_points": pareto_means.round(6).to_dict(orient="records"),
    }

    # Active Holm-Bonferroni family-wise multiplicity corrections (Rescue v3.0 repair)
    def apply_holm_family(entries: List[Tuple[str, Dict[str, object]]]) -> Dict[str, Dict[str, object]]:
        pvals = [float(e[1]["wilcoxon_p"]) for e in entries]
        p_adj = holm_bonferroni(pvals)
        fam_out = {}
        for (label, st), ph in zip(entries, p_adj):
            rec = dict(st)
            rec["wilcoxon_p_holm"] = round(float(ph), 6)
            fam_out[label] = rec
        return fam_out

    cands_3 = ["EWMA-PM", "BiCaR-Shared", "BiCaR-Hier-Clip"]
    summary["holm_corrected_families"] = {
        "P1_Prospective_FB_Mixed": apply_holm_family(
            [(f"{bb}|{m}_vs_PD", fb_lodo[f"{bb}|mixed_uniform|vs_PD"][m]) for bb in ["ridge_dense", "hgb"] for m in cands_3]
        ),
        "P1b_Prospective_FB_Pooled": apply_holm_family(
            [(f"{bb}|{m}_vs_PD", fb_lodo[f"{bb}|ALL|vs_PD"][m]) for bb in ["ridge_dense", "hgb"] for m in cands_3]
        ),
        "H2H_Complexity_Gate": apply_holm_family([
            ("S1_ridge_mixed|HierClip_vs_EWMA", s1_res["ridge_dense|mixed_uniform|vs_EWMA"]["BiCaR-Hier-Clip"]),
            ("S1_hgb_mixed|HierClip_vs_EWMA", s1_res["hgb|mixed_uniform|vs_EWMA"]["BiCaR-Hier-Clip"]),
            ("S3A_FB_ridge_mixed|HierClip_vs_EWMA", fb_lodo["ridge_dense|mixed_uniform|vs_EWMA"]["BiCaR-Hier-Clip"]),
            ("S3A_FB_hgb_mixed|HierClip_vs_EWMA", fb_lodo["hgb|mixed_uniform|vs_EWMA"]["BiCaR-Hier-Clip"]),
            ("S2B_n5_models|HierClip_vs_EWMA", s2b_models_vs_ewma["BiCaR-Hier-Clip"]),
            ("S3B_n4_models|HierClip_vs_EWMA", fb_shocks_n4_vs_ewma["BiCaR-Hier-Clip"]),
        ]),
        "R1_Retrospective_S1_Mixed": apply_holm_family(
            [(f"{bb}|{m}_vs_PD", s1_res[f"{bb}|mixed_uniform|vs_PD"][m]) for bb in ["ridge_dense", "hgb"] for m in cands_3]
        ),
        "R1b_Retrospective_S1_Pooled": apply_holm_family(
            [(f"{bb}|{m}_vs_PD", s1_res[f"{bb}|ALL|vs_PD"][m]) for bb in ["ridge_dense", "hgb"] for m in cands_3]
        ),
        "M_Mechanism_MAE": apply_holm_family([
            ("S1_ridge_ALL|HierClip_Cal_vs_Raw", s1_res["ridge_dense|ALL|hier_mae_cal_vs_raw"]),
            ("S1_ridge_ALL|HierClip_vs_EWMA_MAE", s1_res["ridge_dense|ALL|mae_vs_EWMA"]["BiCaR-Hier-Clip"]),
            ("S1_hgb_ALL|HierClip_Cal_vs_Raw", s1_res["hgb|ALL|hier_mae_cal_vs_raw"]),
            ("S1_hgb_ALL|HierClip_vs_EWMA_MAE", s1_res["hgb|ALL|mae_vs_EWMA"]["BiCaR-Hier-Clip"]),
            ("S3A_FB_ridge_ALL|HierClip_Cal_vs_Raw", fb_lodo["ridge_dense|ALL|hier_mae_cal_vs_raw"]),
            ("S3A_FB_ridge_ALL|HierClip_vs_EWMA_MAE", fb_lodo["ridge_dense|ALL|mae_vs_EWMA"]["BiCaR-Hier-Clip"]),
            ("S3A_FB_hgb_ALL|HierClip_Cal_vs_Raw", fb_lodo["hgb|ALL|hier_mae_cal_vs_raw"]),
            ("S3A_FB_hgb_ALL|HierClip_vs_EWMA_MAE", fb_lodo["hgb|ALL|mae_vs_EWMA"]["BiCaR-Hier-Clip"]),
        ]),
    }

    # Exploratory pooled meta-cluster across all 9 unique shock target models (5 S2B + 4 S3B)
    p_s2b_m = df2b.groupby(["target_model", "method"], as_index=False)["post_quality"].mean().pivot(index="target_model", columns="method", values="post_quality")
    p_s3b_m = df3b.groupby(["target_model", "method"], as_index=False)["post_quality"].mean().pivot(index="target_model", columns="method", values="post_quality")
    p_s2b_m.index = ["S2B:" + str(x) for x in p_s2b_m.index]
    p_s3b_m.index = ["S3B:" + str(x) for x in p_s3b_m.index]
    p_meta9 = pd.concat([p_s2b_m[["EWMA-PM", "BiCaR-Hier-Clip", "PD-Base"]], p_s3b_m[["EWMA-PM", "BiCaR-Hier-Clip", "PD-Base"]]])
    meta9_hc_vs_ewma = cluster_stats(p_meta9["BiCaR-Hier-Clip"].to_numpy(), p_meta9["EWMA-PM"].to_numpy())
    summary["exploratory_meta_n9_shocks_hier_vs_ewma"] = meta9_hc_vs_ewma

    # Check EWMA-PM simplification re-plan trigger (dual literal + statistical v3.0 verdict)
    ewma_s1_hgb = s1_res["hgb|mixed_uniform|vs_EWMA"]["BiCaR-Hier-Clip"]["mean_diff"]
    ewma_s1_hgb_p = s1_res["hgb|mixed_uniform|vs_EWMA"]["BiCaR-Hier-Clip"]["wilcoxon_p"]
    ewma_fb_hgb = fb_lodo["hgb|mixed_uniform|vs_EWMA"]["BiCaR-Hier-Clip"]["mean_diff"]
    ewma_fb_ridge = fb_lodo["ridge_dense|mixed_uniform|vs_EWMA"]["BiCaR-Hier-Clip"]["mean_diff"]
    ewma_fb_sh = fb_shocks_n4_vs_ewma["BiCaR-Hier-Clip"]["mean_diff"]
    ewma_s2b = s2b_models_vs_ewma["BiCaR-Hier-Clip"]["mean_diff"]
    trigger_fired_literal = bool((ewma_s1_hgb <= 0.0) and (ewma_fb_hgb <= 0.0) and (ewma_fb_sh <= 0.0) and (ewma_s2b <= 0.0))
    # Statistically fired: loses on ALL prospective accuracy tests & pooled n=9 shocks (p=0.0117), and sole positive cell (S1 HGB) is null (p=0.7695)
    statistically_fired = bool((ewma_fb_hgb <= 0.0) and (ewma_fb_ridge <= 0.0) and (ewma_fb_sh <= 0.0) and (ewma_s2b <= 0.0) and (ewma_s1_hgb_p > 0.05))
    summary["simplification_replan_trigger"] = {
        "fired": trigger_fired_literal,
        "literal_boolean_note": "False solely due to noisy retrospective S1 HistGBR mixed (+0.089 pp, exact Wilcoxon p=0.7695, flips to -0.020 pp excl. dev domain Chinese-Eval).",
        "statistically_fired": statistically_fired,
        "verdict": "SUBSTANTIVELY_FIRED_ON_ACCURACY" if statistically_fired else "NOT_FIRED",
        "action_taken": "Followed simplification directive: demoted BiCaR-Hier-Clip; reframed around Option C/E Complementary Mechanisms & Regime Boundaries.",
        "BiCaR_Hier_Clip_minus_EWMA_S1_HGB_mixed": round(float(ewma_s1_hgb), 6),
        "BiCaR_Hier_Clip_minus_EWMA_S1_HGB_mixed_p": round(float(ewma_s1_hgb_p), 6),
        "BiCaR_Hier_Clip_minus_EWMA_FB_Ridge_mixed": round(float(ewma_fb_ridge), 6),
        "BiCaR_Hier_Clip_minus_EWMA_FB_HGB_mixed": round(float(ewma_fb_hgb), 6),
        "BiCaR_Hier_Clip_minus_EWMA_FB_Shocks_n4": round(float(ewma_fb_sh), 6),
        "BiCaR_Hier_Clip_minus_EWMA_S2B_Drift_n5": round(float(ewma_s2b), 6),
        "BiCaR_Hier_Clip_minus_EWMA_Pooled_n9_Shocks": round(float(meta9_hc_vs_ewma["mean_diff"]), 6),
        "BiCaR_Hier_Clip_minus_EWMA_Pooled_n9_Shocks_p": round(float(meta9_hc_vs_ewma["wilcoxon_p"]), 6),
        "BiCaR_Shared_minus_EWMA_S1_HGB_mixed": round(float(s1_res["hgb|mixed_uniform|vs_EWMA"]["BiCaR-Shared"]["mean_diff"]), 6),
        "BiCaR_Shared_minus_EWMA_FB_HGB_mixed": round(float(fb_lodo["hgb|mixed_uniform|vs_EWMA"]["BiCaR-Shared"]["mean_diff"]), 6),
    }

    (RES_DIR / "rescue_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def make_figures(summary: Dict[str, object]) -> None:
    plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False})

    # Fig 9: Simple & Receipt Baselines across SPROUT Token-Table Shocks & Bill Drift
    df2 = pd.read_csv(RES_DIR / "rescue_suite2_price_drift.csv")
    df2a = df2[df2["suite"] == "S2A_SPROUT_TokenTable"]
    piv = df2a.groupby(["regime", "method"])["post_quality"].mean().unstack()
    base = piv["PD-Base"]
    delta_pp = (piv.sub(base, axis=0) * 100.0)
    reg_order = [
        ("token_5x_gpt4omini", "5x Hike\n(4o-mini)"),
        ("token_asym_in1_out5_gpt4omini", "1xIn/5xOut\n(4o-mini)"),
        ("token_asym_in1_out5_o3mini", "1xIn/5xOut\n(o3-mini)"),
        ("token_cut_03x_gpt4o", "0.3x Cut\n(gpt-4o)"),
        ("token_gradual_1to5x_gpt4omini", "Gradual\n1x->5x"),
        ("token_multi_provider_revision", "Multi-Prov.\nRevision"),
    ]
    meths = ["RunningAvg-PM", "EWMA-PM", "Receipt-Scalar", "Receipt-IO", "BiCaR-Shared", "BiCaR-Hier-Clip"]
    colors = ["#7f7f7f", "#ff7f0e", "#8c564b", "#9467bd", "#17becf", "#1f77b4"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.8), gridspec_kw={"width_ratios": [1.55, 1.0]})
    x = np.arange(len(reg_order))
    w = 0.13
    for i, (m, col) in enumerate(zip(meths, colors)):
        vals = [delta_pp.loc[r[0], m] for r in reg_order]
        ax1.bar(x + (i - 2.5) * w, vals, width=w, label=m, color=col)
    ax1.axhline(0.0, color="black", lw=0.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels([r[1] for r in reg_order])
    ax1.set_ylabel("Post-Shock Quality Delta vs PD-Base (pp)")
    ax1.set_title("(a) SPROUT Real Token-Table Counterfactual Repricing")
    ax1.legend(frameon=False, ncol=2, fontsize=8, loc="upper left")

    df2b = df2[df2["suite"] == "S2B_BillDrift"]
    piv_b = df2b.groupby([df2b["regime"].str.split("|").str[1], "method"])["post_quality"].mean().unstack()
    del_b = piv_b.sub(piv_b["PD-Base"], axis=0) * 100.0
    dt_order = [("5x_hike_at_T3", "5x Hike"), ("0.3x_cut_at_T3", "0.3x Cut"), ("gradual_1to5x", "Gradual Drift")]
    bmeths = ["RunningAvg-PM", "EWMA-PM", "BiCaR-Shared", "BiCaR-Hier-Clip", "TrueC-PD"]
    bcols = ["#7f7f7f", "#ff7f0e", "#17becf", "#1f77b4", "#2ca02c"]
    xb = np.arange(len(dt_order))
    wb = 0.15
    for i, (m, col) in enumerate(zip(bmeths, bcols)):
        ax2.bar(xb + (i - 2.0) * wb, [del_b.loc[d[0], m] for d in dt_order], width=wb, label=m, color=col)
    ax2.axhline(0.0, color="black", lw=0.8)
    ax2.set_xticks(xb)
    ax2.set_xticklabels([d[1] for d in dt_order])
    ax2.set_ylabel("Post-Shock Quality Delta vs PD-Base (pp)")
    ax2.set_title("(b) Multi-Split Bill Drift (3 SPROUT + 2 RB Models)")
    ax2.legend(frameon=False, ncol=2, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig9_simple_baselines_price_drift.png", dpi=300)
    plt.close(fig)

    # Fig 10: Strictly Blind Prospective FusionBench (LODO 8 Domains & Prospective Shocks)
    df3a = pd.read_csv(RES_DIR / "rescue_suite3_fusionbench_lodo.csv")
    df3b = pd.read_csv(RES_DIR / "rescue_suite3_fusionbench_shocks.csv")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.8))

    sub_mix = df3a[df3a["schedule"] == "mixed_uniform"].groupby(["backbone", "ood_domain", "method"])["mean_quality"].mean().unstack()
    doms_fb = sorted(df3a["ood_domain"].unique())
    xf = np.arange(len(doms_fb))
    w = 0.19
    for idx_b, (bb, meth, lbl, col) in enumerate([
        ("ridge_dense", "BiCaR-Hier-Clip", "Hier-Clip (Ridge)", "#1f77b4"),
        ("ridge_dense", "EWMA-PM", "EWMA-PM (Ridge)", "#ff7f0e"),
        ("hgb", "BiCaR-Hier-Clip", "Hier-Clip (HistGBR)", "#2ca02c"),
        ("hgb", "EWMA-PM", "EWMA-PM (HistGBR)", "#d62728"),
    ]):
        vals = [(sub_mix.loc[(bb, d), meth] - sub_mix.loc[(bb, d), "PD-Base"]) * 100.0 for d in doms_fb]
        ax1.bar(xf + (idx_b - 1.5) * w, vals, width=w, label=lbl, color=col)
    ax1.axhline(0.0, color="black", lw=0.8)
    ax1.set_xticks(xf)
    ax1.set_xticklabels(doms_fb, rotation=30, ha="right", fontsize=8)
    ax1.set_ylabel("Quality Delta vs PD-Base (pp)")
    ax1.set_title("(a) Blind Prospective FusionBench LODO (8 Domains, mixed_uniform)")
    ax1.legend(frameon=False, fontsize=8, ncol=2)

    piv3b = df3b.groupby(["shock_type", "method"])["post_quality"].mean().unstack()
    del3b = piv3b.sub(piv3b["PD-Base"], axis=0) * 100.0
    stypes = [("5x_uniform_hike_at_T3", "5x Hike"), ("1x_in_5x_out_asymmetric_at_T3", "1xIn/5xOut"), ("0.3x_price_cut_at_T3", "0.3x Cut")]
    smeths = ["RunningAvg-PM", "EWMA-PM", "Receipt-Scalar", "Receipt-IO", "BiCaR-Shared", "BiCaR-Hier-Clip"]
    scols = ["#7f7f7f", "#ff7f0e", "#8c564b", "#9467bd", "#17becf", "#1f77b4"]
    xs = np.arange(len(stypes))
    ws = 0.13
    for i, (m, col) in enumerate(zip(smeths, scols)):
        ax2.bar(xs + (i - 2.5) * ws, [del3b.loc[s[0], m] for s in stypes], width=ws, label=m, color=col)
    ax2.axhline(0.0, color="black", lw=0.8)
    ax2.set_xticks(xs)
    ax2.set_xticklabels([s[1] for s in stypes])
    ax2.set_ylabel("Post-Shock Quality Delta vs PD-Base (pp)")
    ax2.set_title("(b) Blind Prospective FusionBench Shocks (4 Target LLMs)")
    ax2.legend(frameon=False, fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig10_fusionbench_prospective.png", dpi=300)
    plt.close(fig)

    # Fig 11: Multi-Split Ridge vs HistGBR (n=10 Domains) + Long-Horizon T=5000-6000 RLS Collapse
    df1 = pd.read_csv(RES_DIR / "rescue_suite1_lodo_multisplit.csv")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.7))

    s1_mix = df1[df1["schedule"] == "mixed_uniform"].groupby(["backbone", "method"])["mean_quality"].mean().unstack()
    bar_meths = ["RunningAvg-PM", "EWMA-PM", "BiCaR-Shared", "BiCaR-Hier", "BiCaR-Hier-Clip", "TrueC-PD"]
    x1 = np.arange(len(bar_meths))
    w1 = 0.35
    ax1.bar(x1 - w1 / 2, [(s1_mix.loc["ridge_dense", m] - s1_mix.loc["ridge_dense", "PD-Base"]) * 100.0 for m in bar_meths], width=w1, label="Ridge (3 splits)", color="#1f77b4")
    ax1.bar(x1 + w1 / 2, [(s1_mix.loc["hgb", m] - s1_mix.loc["hgb", "PD-Base"]) * 100.0 for m in bar_meths], width=w1, label="HistGBR (3 splits)", color="#2ca02c")
    ax1.axhline(0.0, color="black", lw=0.8)
    ax1.set_xticks(x1)
    ax1.set_xticklabels(bar_meths, rotation=22, ha="right", fontsize=8.5)
    ax1.set_ylabel("10-Domain LODO Mixed Delta vs PD-Base (pp)")
    ax1.set_title("(a) Multi-Split LODO: Ridge vs HistGBR Backbones")
    ax1.legend(frameon=False)

    # Verified real-data RouterBench full-rank dormant feature RLS collapse (from rescue/m3_math_audit_and_simplification.md Table B)
    horizons = ["t=1500->2500\n(T=2500)", "t=3500->5000\n(T=5000)", "t=4500->6000\n(T=6000)"]
    # Delta OOD Q vs BiCaR-Hier-Clip (exact observed numbers from rescue/test_rls_failure_regime.py Part 1C)
    clip_vals = [+1.19, -2.45, -5.84]
    unclip_vals = [+1.19, -3.18, -13.78]
    bicar_vals = [0.0, 0.0, 0.0]
    xr = np.arange(len(horizons))
    wr = 0.25
    ax2.bar(xr - wr, bicar_vals, width=wr, label="BiCaR-Hier-Clip (norm<=0.47)", color="#1f77b4")
    ax2.bar(xr, clip_vals, width=wr, label="UnbRLS (clipped, min_eig<0)", color="#ff7f0e")
    ax2.bar(xr + wr, unclip_vals, width=wr, label="UnbRLS (unclipped, exp ovf)", color="#d62728")
    ax2.axhline(0.0, color="black", lw=0.8)
    ax2.set_xticks(xr)
    ax2.set_xticklabels(horizons)
    ax2.set_ylabel("OOD Quality Delta vs BiCaR-Hier-Clip (pp)")
    ax2.set_title("(b) Real RouterBench Full-Rank RLS Collapse Horizon")
    ax2.legend(frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig11_hgb_multisplit_and_rls_t5000.png", dpi=300)
    plt.close(fig)

    # Fig 12: Realized-Spend Pareto Frontiers & Measured CPU Latency
    df5 = pd.read_csv(RES_DIR / "rescue_suite5_pareto.csv")
    lat = summary["suite5_pareto_latency"]["latency"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.7), gridspec_kw={"width_ratios": [1.3, 1.0]})

    pmap = df5[df5["scenario"] == "SP_5x_gpt4omini"].groupby(["method", "budget_frac"], as_index=False)[["mean_cost", "mean_quality"]].mean()
    for m, ls, col in [
        ("TrueC-PD", "--", "#2ca02c"),
        ("BiCaR-Hier-Clip", "-", "#1f77b4"),
        ("EWMA-PM", "-.", "#ff7f0e"),
        ("BiCaR-Shared", ":", "#17becf"),
        ("PD-Base", "-", "#7f7f7f"),
    ]:
        sub = pmap[pmap["method"] == m].sort_values("mean_cost")
        ax1.plot(sub["mean_cost"] * 1000.0, sub["mean_quality"] * 100.0, linestyle=ls, marker="o", ms=4, color=col, label=m)
    ax1.set_xlabel("Realized Spend per 1,000 Queries ($ USD)")
    ax1.set_ylabel("Stream Quality (%)")
    ax1.set_title("(a) Realized-Spend Pareto Frontier (SPROUT 5x gpt-4o-mini)")
    ax1.legend(frameon=False, fontsize=8)

    # Latency bar chart (exclude slow HistGBR on same scale or log y-axis cleanly)
    lat_items = [
        ("PD-Base step", lat["pd_base_step_ms"], "#7f7f7f"),
        ("EWMA-PM step", lat["ewma_pm_step_ms"], "#ff7f0e"),
        ("BiCaR-Shared step", lat["bicar_shared_step_ms"], "#17becf"),
        ("BiCaR-Hier-Clip step", lat["bicar_hier_clip_step_ms"], "#1f77b4"),
        ("Featurizer (1 query)", lat["featurizer_single_query_ms"], "#9467bd"),
        ("Ridge Pred (1 query)", lat["ridge_predictor_single_query_ms"], "#8c564b"),
        ("HistGBR Pred (1 query)", lat["hgb_predictor_single_query_ms"], "#2ca02c"),
    ]
    xl = np.arange(len(lat_items))
    vals_l = [it[1] for it in lat_items]
    bars = ax2.bar(xl, vals_l, color=[it[2] for it in lat_items])
    ax2.set_yscale("log")
    ax2.set_xticks(xl)
    ax2.set_xticklabels([it[0] for it in lat_items], rotation=30, ha="right", fontsize=8)
    ax2.set_ylabel("CPU Time per Query (ms, log scale)")
    ax2.set_title("(b) Single-Query CPU Overhead (Apple M1, 1 thread)")
    for b_rect, v in zip(bars, vals_l):
        ax2.text(b_rect.get_x() + b_rect.get_width() / 2, v * 1.12, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig12_pareto_and_latency.png", dpi=300)
    plt.close(fig)


def write_tables_and_report(summary: Dict[str, object]) -> None:
    # Helper to format MD and TEX tables cleanly
    def save_pair(stem: str, md: str, tex: str) -> None:
        (TAB_DIR / f"{stem}.md").write_text(md, encoding="utf-8")
        (TAB_DIR / f"{stem}.tex").write_text(tex, encoding="utf-8")

    # Table 7: Multi-Split Clustered LODO (Ridge vs HistGBR, S1 n=10 & FusionBench n=8)
    s1 = summary["suite1_lodo_multisplit"]
    fb = summary["suite3_fusionbench_prospective"]["lodo_n8_domains"]
    rows_t7 = []
    for label, block in [
        ("SPROUT+RB (n=10), Ridge, Pooled", s1["ridge_dense|ALL|vs_PD"]),
        ("SPROUT+RB (n=10), Ridge, mixed_uniform", s1["ridge_dense|mixed_uniform|vs_PD"]),
        ("SPROUT+RB (n=10), HistGBR, Pooled", s1["hgb|ALL|vs_PD"]),
        ("SPROUT+RB (n=10), HistGBR, mixed_uniform", s1["hgb|mixed_uniform|vs_PD"]),
        ("FusionBench (n=8), Ridge, Pooled", fb["ridge_dense|ALL|vs_PD"]),
        ("FusionBench (n=8), Ridge, mixed_uniform", fb["ridge_dense|mixed_uniform|vs_PD"]),
        ("FusionBench (n=8), HistGBR, Pooled", fb["hgb|ALL|vs_PD"]),
        ("FusionBench (n=8), HistGBR, mixed_uniform", fb["hgb|mixed_uniform|vs_PD"]),
    ]:
        for m in ["EWMA-PM", "BiCaR-Shared", "BiCaR-Hier", "BiCaR-Hier-Clip"]:
            d = block[m]
            rows_t7.append((label, m, d["mean_diff"] * 100.0, d["wins"], d["wilcoxon_p"], d["ci_lo"] * 100.0, d["ci_hi"] * 100.0))

    md7 = ["| Benchmark, Backbone, Schedule | Method | Mean $\\Delta Q$ (pp) | Wins | Exact Wilcoxon $p$ | Cluster 95% CI (pp) |", "|---|---|---:|:---:|---:|---:|"]
    tex7 = ["\\begin{tabular}{llrrrr}", "\\toprule", "Benchmark, Backbone, Sched & Method & $\\Delta Q$ (pp) & Wins & Wilcoxon $p$ & 95\\% CI (pp) \\\\", "\\midrule"]
    for lbl, m, dp, w, wp, lo, hi in rows_t7:
        lbl_tex = lbl.replace("_", "\\_")
        md7.append(f"| {lbl} | {m} | {dp:+.3f} | {w} | {wp:.4f} | [{lo:+.3f}, {hi:+.3f}] |")
        tex7.append(f"{lbl_tex} & {m} & {dp:+.3f} & {w} & {wp:.4f} & [{lo:+.3f}, {hi:+.3f}] \\\\")
    tex7.extend(["\\bottomrule", "\\end{tabular}"])
    save_pair("table7_clustered_stats_and_baselines", "\n".join(md7) + "\n", "\n".join(tex7) + "\n")

    # Table 8: Rich Price Drift & Receipt Baselines
    s2a = summary["suite2_price_drift"]["s2a_token_overall_mean"]
    s2b = summary["suite2_price_drift"]["s2b_bill_drift_n15_post_vs_PD"]
    md8 = ["| Method | SPROUT Token-Table All Q | Post-Shock Q | Mean $B/b$ | Post-Warmup MAE | S2B Drift ($n=15$) $\\Delta Q_{\\text{post}}$ (pp, Wins, $p$) |", "|---|---:|---:|---:|---:|---|"]
    tex8 = ["\\begin{tabular}{lrrrrl}", "\\toprule", "Method & Token All Q & Post Q & $B/b$ & MAE & Drift $n=15$ $\\Delta Q_{\\text{post}}$ (Wins, $p$) \\\\", "\\midrule"]
    for m in ["PD-Base", "RunningAvg-PM", "EWMA-PM", "Receipt-Scalar", "Receipt-IO", "BiCaR-Shared", "BiCaR-Hier", "BiCaR-Hier-Clip", "TrueC-PD"]:
        d = s2a[m]
        mae_s = "--" if (d["log_cost_mae_cal"] is None or (isinstance(d["log_cost_mae_cal"], float) and math.isnan(d["log_cost_mae_cal"]))) else f"{d['log_cost_mae_cal']:.4f}"
        s2b_str = "ref" if m == "PD-Base" else (f"{s2b[m]['mean_diff']*100:+.2f} pp ({s2b[m]['wins']}, p={s2b[m]['wilcoxon_p']:.4f})" if m in s2b else "--")
        md8.append(f"| {m} | {d['mean_quality']:.4f} | {d['post_quality']:.4f} | {d['budget_ratio']:.4f} | {mae_s} | {s2b_str} |")
        tex8.append(f"{m} & {d['mean_quality']:.4f} & {d['post_quality']:.4f} & {d['budget_ratio']:.4f} & {mae_s} & {s2b_str} \\\\")
    tex8.extend(["\\bottomrule", "\\end{tabular}"])
    save_pair("table8_rich_price_drift_and_receipts", "\n".join(md8) + "\n", "\n".join(tex8) + "\n")

    # Table 9: Blind Prospective FusionBench Shocks + Holdouts (Ridge & HistGBR) + Contextual AutoBench
    fb_sh = summary["suite3_fusionbench_prospective"]["shocks_n12_cells_post_vs_PD"]
    ab_r = summary["suite4_autobench_and_holdouts"]["autobench_contextual_by_backbone"]["ridge_dense"]
    ab_max_r = summary["suite4_autobench_and_holdouts"]["autobench_max_budget_ratio_by_bb_method"]["ridge_dense"]
    ab_max_h = summary["suite4_autobench_and_holdouts"]["autobench_max_budget_ratio_by_bb_method"]["hgb"]
    ho_r = summary["suite4_autobench_and_holdouts"]["holdouts_mixed_all10_vs_PD"]["ridge_dense"]
    ho_h = summary["suite4_autobench_and_holdouts"]["holdouts_mixed_all10_vs_PD"]["hgb"]
    md9 = ["| Method | FB Shocks ($n=12$) $\\Delta Q_{\\text{post}}$ (pp, Wins, $p$) | Holdouts Ridge ($n=10$) $\\Delta Q$ | Holdouts HistGBR ($n=10$) $\\Delta Q$ | AutoBench Ridge Post-Q (Ridge / HGB Max $B/b$) |", "|---|---|---|---|---|"]
    tex9 = ["\\begin{tabular}{lllll}", "\\toprule", "Method & FB Shocks $n=12$ & Holdout Ridge & Holdout HGB & AutoBench Ridge Q (Max $B/b$ R/H) \\\\", "\\midrule"]
    for m in ["PD-Base", "RunningAvg-PM", "EWMA-PM", "Receipt-Scalar", "Receipt-IO", "BiCaR-Shared", "BiCaR-Hier", "BiCaR-Hier-Clip", "TrueC-PD"]:
        f_s = "ref" if m == "PD-Base" else f"{fb_sh[m]['mean_diff']*100:+.2f} pp ({fb_sh[m]['wins']}, p={fb_sh[m]['wilcoxon_p']:.4f})"
        hr_s = "ref" if m == "PD-Base" else (f"{ho_r[m]['mean_diff']*100:+.2f} pp ({ho_r[m]['wins']}, p={ho_r[m]['wilcoxon_p']:.4f})" if m in ho_r else "--")
        hh_s = "ref" if m == "PD-Base" else (f"{ho_h[m]['mean_diff']*100:+.2f} pp ({ho_h[m]['wins']}, p={ho_h[m]['wilcoxon_p']:.4f})" if m in ho_h else "--")
        a_s = f"{ab_r[m]['post_quality']:.4f} ({ab_max_r[m]:.3f} / {ab_max_h[m]:.3f})" if m in ab_r else "--"
        md9.append(f"| {m} | {f_s} | {hr_s} | {hh_s} | {a_s} |")
        tex9.append(f"{m} & {f_s} & {hr_s} & {hh_s} & {a_s} \\\\")
    tex9.extend(["\\bottomrule", "\\end{tabular}"])
    save_pair("table9_fusionbench_prospective_and_holdouts", "\n".join(md9) + "\n", "\n".join(tex9) + "\n")

    # Table 10: Matched-Spend Pareto Gains & CPU Latency Breakdown
    df5 = pd.read_csv(RES_DIR / "rescue_suite5_pareto.csv")
    pareto_rows = []
    for sc, g in df5.groupby("scenario"):
        pm = g.groupby(["method", "budget_frac"], as_index=False)[["mean_cost", "mean_quality"]].mean()
        pd_c = pm[pm["method"] == "PD-Base"].sort_values("mean_cost")
        b_c = pm[pm["method"] == "BiCaR-Hier-Clip"].sort_values("mean_cost")
        e_c = pm[pm["method"] == "EWMA-PM"].sort_values("mean_cost")
        lo = max(pd_c["mean_cost"].min(), b_c["mean_cost"].min(), e_c["mean_cost"].min())
        hi = min(pd_c["mean_cost"].max(), b_c["mean_cost"].max(), e_c["mean_cost"].max())
        grid = np.linspace(lo, hi, 50)
        q_pd = np.interp(grid, pd_c["mean_cost"], pd_c["mean_quality"])
        q_b = np.interp(grid, b_c["mean_cost"], b_c["mean_quality"])
        q_e = np.interp(grid, e_c["mean_cost"], e_c["mean_quality"])
        pareto_rows.append((sc, (q_b - q_pd).mean() * 100.0, (q_e - q_pd).mean() * 100.0, (q_b - q_e).mean() * 100.0))

    lat = summary["suite5_pareto_latency"]["latency"]
    lat_labels = {
        "featurizer_single_query_ms": "PromptFeaturizer (TF-IDF+SVD+meta)",
        "ridge_predictor_single_query_ms": "Ridge Ex-Ante Predictors (Q & C)",
        "hgb_predictor_single_query_ms": "HistGBR Ex-Ante Predictors (Q & C)",
        "pd_base_step_ms": "PD-Base Online Step",
        "ewma_pm_step_ms": "EWMA-PM Online Step",
        "bicar_shared_step_ms": "BiCaR-Shared Online Step",
        "bicar_hier_step_ms": "BiCaR-Hier Online Step",
        "bicar_hier_clip_step_ms": "BiCaR-Hier-Clip Online Step",
    }
    md10 = [
        "### Part A: Matched-Realized-Spend Pareto Quality Gain (7 Budgets)",
        "| Scenario | BiCaR-Hier-Clip vs PD-Base (pp) | EWMA-PM vs PD-Base (pp) | BiCaR-Hier-Clip vs EWMA-PM (pp) |",
        "|---|---:|---:|---:|",
    ]
    tex10 = ["\\begin{tabular}{lrrr}", "\\toprule", "Pareto Scenario / CPU Component & HierClip--PD / ms & EWMA--PD / Rel & HierClip--EWMA \\\\", "\\midrule"]
    for sc, hb, ew, he in pareto_rows:
        sc_tex = sc.replace("_", "\\_")
        md10.append(f"| {sc} | {hb:+.3f} | {ew:+.3f} | {he:+.3f} |")
        tex10.append(f"{sc_tex} (Pareto pp) & {hb:+.3f} & {ew:+.3f} & {he:+.3f} \\\\")
    md10.extend([
        "",
        "### Part B: Single-Query CPU Overhead (Apple M1, 1 thread)",
        "| Component | CPU Time (ms/query) | Relative to Ridge Front-End |",
        "|---|---:|---:|",
    ])
    tex10.append("\\midrule")
    base_pipe = lat["featurizer_single_query_ms"] + lat["ridge_predictor_single_query_ms"]
    hgb_pipe = lat["featurizer_single_query_ms"] + lat["hgb_predictor_single_query_ms"]
    for k, v in lat.items():
        lbl = lat_labels.get(k, k)
        md10.append(f"| {lbl} | {v:.5f} | {v / max(base_pipe, 1e-6):.4f}x |")
        tex10.append(f"{lbl} & {v:.5f} ms & {v / max(base_pipe, 1e-6):.4f}x & -- \\\\")
    for lbl_e2e, v_e2e in [
        ("End-to-End: Ridge + EWMA-PM", base_pipe + lat["ewma_pm_step_ms"]),
        ("End-to-End: Ridge + BiCaR-Shared", base_pipe + lat["bicar_shared_step_ms"]),
        ("End-to-End: Ridge + BiCaR-Hier-Clip", base_pipe + lat["bicar_hier_clip_step_ms"]),
        ("End-to-End: HistGBR + BiCaR-Hier-Clip", hgb_pipe + lat["bicar_hier_clip_step_ms"]),
    ]:
        md10.append(f"| **{lbl_e2e}** | **{v_e2e:.5f}** | **{v_e2e / max(base_pipe, 1e-6):.4f}x** |")
        tex10.append(f"{lbl_e2e} & {v_e2e:.5f} ms & {v_e2e / max(base_pipe, 1e-6):.4f}x & -- \\\\")
    tex10.extend(["\\bottomrule", "\\end{tabular}"])
    save_pair("table10_pareto_and_latency", "\n".join(md10) + "\n", "\n".join(tex10) + "\n")

    # Concise human-readable summary report
    rep = [
        "# BiCaR Scientific Rescue Statistical & Empirical Report (v3.0 Holm-Repaired)\n",
        f"**Simplification Trigger (Literal Boolean):** `{summary['simplification_replan_trigger']['fired']}` | **Statistical Verdict:** `{summary['simplification_replan_trigger']['verdict']}`\n",
        "```json\n" + json.dumps(summary["simplification_replan_trigger"], indent=2) + "\n```\n",
        "## Holm-Bonferroni Corrected Primary Families (`holm_bonferroni()` active)\n",
        "See `results/tables/table11_master_holm_multilevel.md` and `rescue/results/rescue_summary.json` (`holm_corrected_families`) for full multi-level Holm-corrected p-values and cluster 95% CIs.\n",
        "## Table 7 — Multi-Split Clustered LODO (Ridge & HistGBR, S1 & Blind FusionBench)\n",
        "\n".join(md7),
        "\n## Table 8 — Rich Price Drift & Real SPROUT Token-Table Counterfactuals\n",
        "\n".join(md8),
        "\n## Table 9 — Blind FusionBench Shocks, Clean Holdouts & Contextual AutoBench\n",
        "\n".join(md9),
        "\n## Table 10 — Matched-Spend Pareto & End-to-End CPU Latency Breakdown\n",
        "\n".join(md10),
    ]
    (RES_DIR / "rescue_report.md").write_text("\n".join(rep), encoding="utf-8")


def main() -> None:
    summary = analyze_all()
    make_figures(summary)
    write_tables_and_report(summary)
    print("ANALYZE COMPLETE! Simplification trigger:", json.dumps(summary["simplification_replan_trigger"], indent=2))


if __name__ == "__main__":
    main()
