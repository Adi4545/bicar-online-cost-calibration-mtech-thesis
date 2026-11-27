#!/usr/bin/env python3
"""Path B Comprehensive Statistical Analysis, Tables, and Figures Generator."""
from __future__ import annotations

import os
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import json
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rescue.run_rescue_experiments import build_id_stream_for_bb, build_lodo_stream_for_bb, prepare_fold_multi_backbone
from src.data.loaders import load_routerbench, load_sprout_with_tokens
from src.features.featurizer import PromptFeaturizer
from src.models.predictors import ExAnteRoutingPredictors
from src.routing.policies import StreamBatch, calibrate_static_lambda

from path_b.experiments.run_final_evaluation import _run_one_method
from path_b.src.router import run_path_b_policy
from path_b.src.stats import (
    bh_fdr,
    cluster_paired_stats,
    holm_bonferroni,
    matched_spend_pareto_delta,
    spend_confounding_check,
)

RES_DIR = ROOT / "path_b" / "results"
TAB_DIR = RES_DIR / "tables"
FIG_DIR = RES_DIR / "figures"
TAB_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)


def paired_cluster_summary(
    df: pd.DataFrame,
    cluster_col: str,
    ref: str,
    cands: Sequence[str],
    metric: str = "mean_quality",
    lower_is_better: bool = False,
) -> Dict[str, Dict[str, object]]:
    g = df.groupby([cluster_col, "method"], as_index=False)[metric].mean()
    piv = g.pivot(index=cluster_col, columns="method", values=metric)
    out: Dict[str, Dict[str, object]] = {}
    for c in cands:
        if c in piv.columns and ref in piv.columns:
            sub = piv[[c, ref]].dropna()
            if len(sub) > 0:
                out[c] = cluster_paired_stats(sub[c].to_numpy(), sub[ref].to_numpy(), lower_is_better=lower_is_better)
    return out


def compute_tail_table(df: pd.DataFrame, suite_label: str, methods: Sequence[str]) -> List[Dict[str, object]]:
    rows = []
    for m in methods:
        sub = df[df["method"] == m]
        if len(sub) == 0:
            continue
        br = sub["budget_ratio"].to_numpy(dtype=np.float64)
        fb = sub["hard_cap_fallback_rate"].to_numpy(dtype=np.float64) if "hard_cap_fallback_rate" in sub.columns else np.zeros_like(br)
        rows.append({
            "suite": suite_label,
            "method": m,
            "n_streams": int(len(br)),
            "mean_br": float(np.mean(br)),
            "median_br": float(np.median(br)),
            "p95_br": float(np.quantile(br, 0.95)),
            "p99_br": float(np.quantile(br, 0.99)),
            "max_br": float(np.max(br)),
            "pct_gt_102": float(np.mean(br > 1.02) * 100.0),
            "pct_gt_105": float(np.mean(br > 1.05) * 100.0),
            "pct_gt_110": float(np.mean(br > 1.10) * 100.0),
            "mean_fb_pct": float(np.mean(fb) * 100.0),
        })
    return rows


def measure_clean_latency_and_memory() -> Dict[str, object]:
    ds_sp = load_sprout_with_tokens()[0]
    sp_fold = prepare_fold_multi_backbone(ds_sp, "RAGBench", 202, backbones=("ridge_dense",))
    st_lat, X_lat = build_lodo_stream_for_bb(sp_fold, "ridge_dense", T=1000, pi_ood=0.40, schedule="mixed_uniform", seed=0)
    b_lat = float(sp_fold["prior_c"][sp_fold["c0"]] + 0.20 * (sp_fold["prior_c"][sp_fold["s0"]] - sp_fold["prior_c"][sp_fold["c0"]]))
    lam_lat = calibrate_static_lambda(sp_fold["preds_by_bb"]["ridge_dense"]["Qh_va"], sp_fold["preds_by_bb"]["ridge_dense"]["Ch_va"], sp_fold["C_va"], b_lat, sp_fold["c0"])

    tr_idx, te_idx = np.arange(min(2000, ds_sp.n_samples)), np.arange(2000, min(2200, ds_sp.n_samples))
    feat = PromptFeaturizer(max_features=10000, svd_dim=48, ctx_svd_dim=8, random_state=101)
    f_tr = feat.fit_transform_all(ds_sp.prompts[tr_idx])
    pred_rd = ExAnteRoutingPredictors(backbone="ridge_dense", alpha_q=10.0, alpha_c=10.0, n_ensemble=1, random_state=101).fit(f_tr, ds_sp.Q[tr_idx], ds_sp.C[tr_idx])
    pred_hg = ExAnteRoutingPredictors(backbone="hgb", n_ensemble=1, random_state=101).fit(f_tr, ds_sp.Q[tr_idx], ds_sp.C[tr_idx])

    t_f = time.perf_counter()
    for p in ds_sp.prompts[te_idx]:
        _ = feat.transform_all(np.array([p]))
    ms_feat = (time.perf_counter() - t_f) * 1000.0 / len(te_idx)

    f1 = feat.transform_all(ds_sp.prompts[te_idx[:1]])
    t_r = time.perf_counter()
    for _ in range(250):
        _ = pred_rd.predict_quality(f1)
        _ = pred_rd.predict_cost(f1)
    ms_rd = (time.perf_counter() - t_r) * 1000.0 / 250.0

    t_h = time.perf_counter()
    for _ in range(40):
        _ = pred_hg.predict_quality(f1)
        _ = pred_hg.predict_cost(f1)
    ms_hg = (time.perf_counter() - t_h) * 1000.0 / 40.0

    methods = ("PD-Base", "EWMA-PM", "BiCaR-Shared", "BiCaR-Hier-Clip", "EFRA-Shared", "Agg-Equal-Log", "Agg-FS-Global", "Agg-FS-PerModel", "EWMA-BA-Explore", "Agg-FS-PM+Explore")
    ms_clean: Dict[str, float] = {}
    kb_peak: Dict[str, float] = {}
    for m in methods:
        # Warmup once
        _run_one_method(m, st_lat, X_lat, b_lat, sp_fold["c0"], sp_fold["s0"], sp_fold["prior_q"], sp_fold["prior_c"], lam_lat)
        # Pure timing WITHOUT tracemalloc active
        t0 = time.perf_counter()
        for _ in range(10):
            _run_one_method(m, st_lat, X_lat, b_lat, sp_fold["c0"], sp_fold["s0"], sp_fold["prior_q"], sp_fold["prior_c"], lam_lat)
        ms_clean[m] = round((time.perf_counter() - t0) * 1000.0 / 10000.0, 5)
        # Separate memory pass
        tracemalloc.start()
        _run_one_method(m, st_lat, X_lat, b_lat, sp_fold["c0"], sp_fold["s0"], sp_fold["prior_q"], sp_fold["prior_c"], lam_lat)
        _, peak_b = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        kb_peak[m] = round(peak_b / 1024.0, 2)

    out = {
        "featurizer_ms_per_q": round(ms_feat, 4),
        "ridge_pred_ms_per_q": round(ms_rd, 4),
        "hgb_pred_ms_per_q": round(ms_hg, 4),
        "methods_ms_per_q_clean": ms_clean,
        "methods_peak_kb": kb_peak,
        "e2e_ridge_ms_per_q": {m: round(ms_feat + ms_rd + v, 4) for m, v in ms_clean.items()},
        "e2e_hgb_ms_per_q": {m: round(ms_feat + ms_hg + v, 4) for m, v in ms_clean.items()},
    }
    (RES_DIR / "pb5_latency_clean.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def save_md_tex_table(df_tbl: pd.DataFrame, stem: str, caption: str) -> None:
    (TAB_DIR / f"{stem}.md").write_text(f"### {caption}\n\n" + df_tbl.to_markdown(index=False) + "\n", encoding="utf-8")
    (TAB_DIR / f"{stem}.tex").write_text(df_tbl.to_latex(index=False, escape=True), encoding="utf-8")


def generate_figures(
    df1: pd.DataFrame,
    df2: pd.DataFrame,
    df4: pd.DataFrame,
    df5: pd.DataFrame,
    lat: Dict[str, object],
) -> None:
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9})

    # Fig 1: Live Expert Weight Trajectories on Alternating Shocks & Combined Shift
    ds_sp, sp_in, sp_out, sp_pin, sp_pout = load_sprout_with_tokens()
    ds_rb = load_routerbench("0shot")
    sp_fold = prepare_fold_multi_backbone(ds_sp, "RAGBench", 202, backbones=("ridge_dense",), in_tok=sp_in, out_tok=sp_out)
    rb_fold = prepare_fold_multi_backbone(ds_rb, "MBPP", 202, backbones=("ridge_dense",))

    T = 1200
    m_4omini = ds_sp.model_names.index("openai-gpt-4o-mini")
    m_llama = ds_sp.model_names.index("wxai-llama-3-3-70b-instruct")
    st_sp, X_sp = build_id_stream_for_bb(sp_fold, "ridge_dense", T=T, seed=202)
    idx = st_sp.indices
    pi_t, po_t = np.tile(sp_pin, (T, 1)), np.tile(sp_pout, (T, 1))
    pi_t[300:600, m_4omini] *= 5.0; po_t[300:600, m_4omini] *= 5.0
    pi_t[600:, m_4omini] *= 0.30; po_t[600:, m_4omini] *= 0.30
    pi_t[900:, m_llama] *= 5.0; po_t[900:, m_llama] *= 5.0
    C_alt = (sp_fold["in_tok_id"][idx] * pi_t + sp_fold["out_tok_id"][idx] * po_t) / 1e6
    st_alt = StreamBatch(idx, np.arange(T) >= 300, st_sp.Q_true, C_alt, st_sp.Q_hat, st_sp.C_hat, st_sp.z_ood, st_sp.ens_std, "alt", 0.75, 202)
    b_s = float(sp_fold["prior_c"][sp_fold["c0"]] + 0.20 * (sp_fold["prior_c"][sp_fold["s0"]] - sp_fold["prior_c"][sp_fold["c0"]]))
    lam_s = calibrate_static_lambda(sp_fold["preds_by_bb"]["ridge_dense"]["Qh_va"], sp_fold["preds_by_bb"]["ridge_dense"]["Ch_va"], sp_fold["C_va"], b_s, sp_fold["c0"])
    r_fs_glob = run_path_b_policy(st_alt, X_sp, b_s, sp_fold["c0"], sp_fold["prior_c"], lam_s, agg_rule="fixed_share", agg_scope="global", alpha_share=0.02, eta_w=2.0)
    r_fs_pm = run_path_b_policy(st_alt, X_sp, b_s, sp_fold["c0"], sp_fold["prior_c"], lam_s, agg_rule="fixed_share", agg_scope="per_model", alpha_share=0.02, eta_w=2.0)

    # Combined RB_MBPP_mixed + 5x Yi-34B
    m_yi = ds_rb.model_names.index("zero-one-ai/Yi-34B-Chat")
    st_rb, X_rb = build_lodo_stream_for_bb(rb_fold, "ridge_dense", T=T, pi_ood=0.40, schedule="mixed_uniform", seed=202)
    C_comb = st_rb.C_true.copy(); C_comb[400:, m_yi] *= 5.0
    st_comb = StreamBatch(st_rb.indices, st_rb.is_ood, st_rb.Q_true, C_comb, st_rb.Q_hat, st_rb.C_hat, st_rb.z_ood, st_rb.ens_std, "comb", 0.40, 202)
    b_r = float(rb_fold["prior_c"][rb_fold["c0"]] + 0.20 * (rb_fold["prior_c"][rb_fold["s0"]] - rb_fold["prior_c"][rb_fold["c0"]]))
    lam_r = calibrate_static_lambda(rb_fold["preds_by_bb"]["ridge_dense"]["Qh_va"], rb_fold["preds_by_bb"]["ridge_dense"]["Ch_va"], rb_fold["C_va"], b_r, rb_fold["c0"])
    r_comb_pm = run_path_b_policy(st_comb, X_rb, b_r, rb_fold["c0"], rb_fold["prior_c"], lam_r, agg_rule="fixed_share", agg_scope="per_model", alpha_share=0.02, eta_w=2.0)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), dpi=200)
    t_ax = np.arange(T)
    axes[0].plot(t_ax, r_fs_glob["weight_trace"][:, 0], label="Agg-FS-Global: w(EWMA-PM)", color="#1f77b4", lw=1.8)
    axes[0].plot(t_ax, r_fs_pm["weight_trace"][:, 0], label="Agg-FS-PerModel: mean w(EWMA-PM)", color="#d62728", lw=1.8, ls="--")
    for tx, lbl in [(300, "5x 4o-mini"), (600, "0.3x 4o-mini"), (900, "5x Llama-70B")]:
        axes[0].axvline(tx, color="gray", ls=":", lw=1.0)
        axes[0].text(tx + 12, 0.93, lbl, fontsize=7.5, rotation=90, va="top", color="#333")
    axes[0].set_ylim(0.0, 1.02)
    axes[0].set_title("(a) Expert Weight Adaptation on Alternating Tariff Shocks")
    axes[0].set_xlabel("Query step t")
    axes[0].set_ylabel("Mixture weight on EWMA-PM (1 - w = BiCaR-Shared)")
    axes[0].legend(loc="lower right", fontsize=8)
    axes[0].grid(alpha=0.25)

    axes[1].plot(t_ax, r_comb_pm["weight_trace"][:, 0], label="Mean w(EWMA-PM) across 11 LLMs", color="#d62728", lw=1.8)
    axes[1].plot(t_ax, r_comb_pm["weight_trace"][:, 1], label="Mean w(BiCaR-Shared) across 11 LLMs", color="#2ca02c", lw=1.8)
    axes[1].axvline(400, color="gray", ls=":", lw=1.0)
    axes[1].text(412, 0.93, "5x Yi-34B shock", fontsize=8, color="#333")
    axes[1].set_ylim(0.0, 1.02)
    axes[1].set_title("(b) Combined Shift (RB:MBPP Mixed + 5x Yi-34B Shock)")
    axes[1].set_xlabel("Query step t")
    axes[1].set_ylabel("Mean expert weight")
    axes[1].legend(loc="center right", fontsize=8)
    axes[1].grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig_pb1_expert_weight_trajectories.png", dpi=200)
    plt.close(fig)

    # Fig 2: Regime Comparison Bar Chart (PB-1, PB-2, PB-4 Fresh)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4), dpi=200)
    comp_methods = ["EWMA-PM", "BiCaR-Shared", "BiCaR-Hier-Clip", "Agg-Equal-Log", "Agg-FS-Global", "Agg-FS-PerModel", "EWMA-BA-Explore", "Agg-FS-PM+Explore"]
    short_lbl = ["EWMA", "Shared", "HierClip", "EqLog", "FS-Glob", "FS-PM", "EWMA+Exp", "FSPM+Exp"]
    panels = [
        (axes[0], df1[(df1["suite"] == "PB1_LODO") & (df1["backbone"] == "ridge_dense") & (df1["schedule"] == "mixed_uniform")], "mean_quality", "PB-1 Ridge Mixed LODO (pp)"),
        (axes[1], df2, "post_quality", "PB-2 Price Drift & Combined (pp)"),
        (axes[2], df4[df4["backbone"] == "ridge_dense"], "post_quality", "PB-4 Fresh Benchmarks Ridge (pp)"),
    ]
    colors = ["#4c78a8", "#72b7b2", "#e45756", "#b279a2", "#f58518", "#2ca02c", "#9d755d", "#54a24b"]
    for ax, sub_df, metric, title in panels:
        g = sub_df.groupby("method")[metric].mean()
        vals = [(g[m] - g["PD-Base"]) * 100.0 for m in comp_methods]
        bars = ax.bar(np.arange(len(comp_methods)), vals, color=colors)
        ax.axhline(0.0, color="black", lw=0.8)
        ax.set_xticks(np.arange(len(comp_methods)))
        ax.set_xticklabels(short_lbl, rotation=32, ha="right", fontsize=8)
        ax.set_title(title)
        ax.set_ylabel("Quality delta vs PD-Base (pp)")
        ax.grid(axis="y", alpha=0.25)
        for b_rect, v in zip(bars, vals):
            ax.text(b_rect.get_x() + b_rect.get_width() / 2, v + (0.02 if v >= 0 else -0.05), f"{v:+.2f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=7)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig_pb2_regime_comparison.png", dpi=200)
    plt.close(fig)

    # Fig 3: Price-Cut Discovery Delay vs Quality Trade-Off
    cut_sub = pd.concat([
        df2[df2["regime_type"].isin(["Single_Cut", "Rare_Arm_Cut", "Multi_Revision"])][["regime", "method", "post_quality", "cut_discovery_delay", "probe_cost_frac_B"]],
        df4[df4["regime"].astype(str).str.contains("Cut|Multi_Prov|MultiRev", regex=True) & (df4["backbone"] == "ridge_dense")][["regime", "method", "post_quality", "cut_discovery_delay", "probe_cost_frac_B"]],
    ], ignore_index=True)
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.2), dpi=200)
    cut_methods = ["PD-Base", "EWMA-PM", "BiCaR-Hier-Clip", "Agg-FS-PerModel", "EWMA-BA-Explore", "Agg-FS-PM+Explore", "EWMA-Periodic40", "TrueC-PD"]
    cg = cut_sub.groupby("method")[["cut_discovery_delay", "post_quality", "probe_cost_frac_B"]].mean().reindex(cut_methods)
    axes[0].barh(np.arange(len(cut_methods)), cg["cut_discovery_delay"], color="#4c78a8")
    axes[0].set_yticks(np.arange(len(cut_methods)))
    axes[0].set_yticklabels(cut_methods, fontsize=8)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Mean steps to discover discounted arm")
    axes[0].set_title("(a) Price-Cut Discovery Delay (Lower is Faster)")
    axes[0].grid(axis="x", alpha=0.25)

    dq_cut = (cg["post_quality"] - cg.loc["PD-Base", "post_quality"]) * 100.0
    axes[1].scatter(cg["cut_discovery_delay"], dq_cut, s=75, c="#2ca02c", zorder=3)
    for m_lbl in cut_methods:
        axes[1].annotate(m_lbl, (cg.loc[m_lbl, "cut_discovery_delay"], dq_cut.loc[m_lbl]), textcoords="offset points", xytext=(5, 3), fontsize=7.5)
    axes[1].axhline(0.0, color="gray", ls="--", lw=0.8)
    axes[1].set_xlabel("Mean discovery delay (steps)")
    axes[1].set_ylabel("Post-cut quality gain vs PD-Base (pp)")
    axes[1].set_title("(b) Discovery Speed vs. Post-Cut Quality")
    axes[1].grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig_pb3_price_cut_discovery.png", dpi=200)
    plt.close(fig)

    # Fig 4: 7-Budget Pareto Curves & Clean End-to-End Latency
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), dpi=200)
    sc_plot = df5[df5["scenario"] == "RB_MBPP_mixed"].groupby(["method", "budget_frac"], as_index=False)[["mean_cost", "mean_quality"]].mean()
    for m, col, ls in [("PD-Base", "black", ":"), ("EWMA-PM", "#4c78a8", "--"), ("BiCaR-Shared", "#72b7b2", "-."), ("Agg-FS-PerModel", "#2ca02c", "-"), ("TrueC-PD", "#d62728", "-")]:
        s = sc_plot[sc_plot["method"] == m].sort_values("mean_cost")
        axes[0].plot(s["mean_cost"] * 1000.0, s["mean_quality"], marker="o", ms=4, lw=1.7, ls=ls, color=col, label=m)
    axes[0].set_title("(a) Matched-Spend Pareto Frontier (RB:MBPP Mixed)")
    axes[0].set_xlabel("Mean realized cost per 1,000 queries ($)")
    axes[0].set_ylabel("Mean routing quality")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.25)

    lat_methods = ["PD-Base", "EWMA-PM", "BiCaR-Shared", "Agg-FS-PerModel", "Agg-FS-PM+Explore", "BiCaR-Hier-Clip"]
    cal_ms = [lat["methods_ms_per_q_clean"][m] for m in lat_methods]
    e2e_r = [lat["e2e_ridge_ms_per_q"][m] for m in lat_methods]
    x_pos = np.arange(len(lat_methods))
    axes[1].bar(x_pos - 0.18, cal_ms, width=0.36, label="Online calibrator + pacer step", color="#4c78a8")
    axes[1].bar(x_pos + 0.18, e2e_r, width=0.36, label="End-to-end Ridge CPU", color="#f58518")
    axes[1].axhline(lat["e2e_hgb_ms_per_q"]["PD-Base"], color="#d62728", ls="--", lw=1.2, label=f"HistGBR E2E ({lat['e2e_hgb_ms_per_q']['PD-Base']:.1f} ms/q)")
    axes[1].set_yscale("log")
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(lat_methods, rotation=28, ha="right", fontsize=8)
    axes[1].set_ylabel("Single-thread CPU latency (ms/query, log)")
    axes[1].set_title("(b) Single-Thread CPU Overhead (Apple M1)")
    axes[1].legend(fontsize=7.5)
    axes[1].grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig_pb4_pareto_and_latency.png", dpi=200)
    plt.close(fig)

    # Fig 5: Long-Horizon T=5000 Dormant-Feature Stability & Budget Overrun Tails
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), dpi=200)
    lh = df1[df1["suite"] == "PB1_LongHorizon5000"].groupby("method")["mean_quality"].mean()
    lh_m = [m for m in ["PD-Base", "Unb-RLS", "EFRA-Shared", "BiCaR-Shared", "Agg-FS-PerModel", "Agg-FS-PM+Explore", "TrueC-PD"] if m in lh.index]
    lh_cols = ["#888", "#d62728", "#4c78a8", "#72b7b2", "#2ca02c", "#54a24b", "#333"]
    bars = axes[0].bar(np.arange(len(lh_m)), [lh[m] for m in lh_m], color=lh_cols[:len(lh_m)])
    axes[0].set_ylim(min(lh[lh_m]) - 0.04, max(lh[lh_m]) + 0.03)
    axes[0].set_xticks(np.arange(len(lh_m)))
    axes[0].set_xticklabels(lh_m, rotation=28, ha="right", fontsize=8)
    axes[0].set_ylabel("Mean quality (T=5,000, 3,500 dormant steps)")
    axes[0].set_title("(a) T=5,000 Dormant-Feature Stability vs Unb-RLS")
    axes[0].grid(axis="y", alpha=0.25)
    for b_r, val in zip(bars, [lh[m] for m in lh_m]):
        axes[0].text(b_r.get_x() + b_r.get_width() / 2, val + 0.003, f"{val:.3f}", ha="center", fontsize=7.5)

    # Tail max B/b across suites for Agg-FS-PerModel vs Agg-FS-PM+Explore vs PD-Base
    tail_suites = [("PB1 LODO", df1[df1["suite"] == "PB1_LODO"]), ("PB2 Price/Comb", df2), ("PB4 Fresh", df4)]
    xm = np.arange(len(tail_suites))
    for i_m, (m, col) in enumerate([("PD-Base", "#4c78a8"), ("EWMA-PM", "#f58518"), ("Agg-FS-PerModel", "#2ca02c"), ("Agg-FS-PM+Explore", "#d62728")]):
        max_vals = [s_df[s_df["method"] == m]["budget_ratio"].max() for _, s_df in tail_suites]
        axes[1].bar(xm + (i_m - 1.5) * 0.18, max_vals, width=0.18, color=col, label=m)
    axes[1].axhline(1.0, color="black", ls="--", lw=0.9)
    axes[1].set_xticks(xm)
    axes[1].set_xticklabels([n for n, _ in tail_suites])
    axes[1].set_ylabel("Worst-case stream spend ratio (max B/b)")
    axes[1].set_title("(b) Worst-Case Budget Ratio Across Suites")
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig_pb5_stability_and_tails.png", dpi=200)
    plt.close(fig)


def main() -> None:
    df1 = pd.read_csv(RES_DIR / "pb1_lodo_controls_horizon.csv")
    df2 = pd.read_csv(RES_DIR / "pb2_price_and_combined.csv")
    df3 = pd.read_csv(RES_DIR / "pb3_retrospective_fb_autobench.csv")
    df4 = pd.read_csv(RES_DIR / "pb4_fresh_external.csv")
    df5 = pd.read_csv(RES_DIR / "pb5_pareto.csv")

    lat = measure_clean_latency_and_memory()

    summary: Dict[str, object] = {"latency_and_memory": lat}

    # 1. PB-1 Retrospective LODO (both non-dev {202, 303} and full {101, 202, 303})
    cands_lodo = ["EWMA-PM", "BiCaR-Shared", "BiCaR-Hier-Clip", "EFRA-Shared", "Agg-Equal-Log", "Agg-FS-Global", "Agg-FS-PerModel", "EWMA-BA-Explore", "Agg-FS-PM+Explore", "TrueC-PD"]
    pb1_stats: Dict[str, object] = {}
    for split_lbl, split_vals in [("all3_splits", [101, 202, 303]), ("nondev_202_303", [202, 303])]:
        sub_sp = df1[(df1["suite"] == "PB1_LODO") & (df1["split_seed"].isin(split_vals))]
        for bb in ("ridge_dense", "hgb"):
            for sched in ("ALL", "mixed_uniform", "ood_mid_burst"):
                s = sub_sp[sub_sp["backbone"] == bb] if sched == "ALL" else sub_sp[(sub_sp["backbone"] == bb) & (sub_sp["schedule"] == sched)]
                pb1_stats[f"{split_lbl}|{bb}|{sched}|vs_PD"] = paired_cluster_summary(s, "ood_domain", "PD-Base", cands_lodo, "mean_quality")
                pb1_stats[f"{split_lbl}|{bb}|{sched}|vs_EWMA"] = paired_cluster_summary(s, "ood_domain", "EWMA-PM", ["BiCaR-Shared", "Agg-FS-PerModel", "Agg-FS-Global", "Agg-FS-PM+Explore"], "mean_quality")
                pb1_stats[f"{split_lbl}|{bb}|{sched}|vs_Shared"] = paired_cluster_summary(s, "ood_domain", "BiCaR-Shared", ["Agg-FS-PerModel", "Agg-FS-Global", "Agg-FS-PM+Explore"], "mean_quality")
                pb1_stats[f"{split_lbl}|{bb}|{sched}|mae_vs_PD"] = paired_cluster_summary(s, "ood_domain", "PD-Base", ["EWMA-PM", "BiCaR-Shared", "Agg-FS-PerModel"], "log_cost_mae_cal", lower_is_better=True)
    summary["pb1_lodo_stats"] = pb1_stats
    summary["pb1_controls"] = {
        "pure_id": df1[df1["suite"] == "PB1_PureID"].groupby("method")[["mean_quality", "budget_ratio"]].mean().round(5).to_dict(orient="index"),
        "uniform_5shot": df1[df1["suite"] == "PB1_Uniform5shot"].groupby(["ood_domain", "method"])[["mean_quality", "budget_ratio"]].mean().round(5).to_dict(),
        "long_horizon_t5000": df1[df1["suite"] == "PB1_LongHorizon5000"].groupby("method")[["mean_quality", "budget_ratio", "log_cost_mae_cal"]].mean().round(5).to_dict(orient="index"),
    }

    # 2. PB-2 Price Drift & Combined Shifts (all 3 splits & non-dev {202, 303})
    cands_p2 = ["EWMA-PM", "BiCaR-Shared", "BiCaR-Hier-Clip", "EFRA-Shared", "Agg-Equal-Log", "Agg-FS-Global", "Agg-FS-PerModel", "EWMA-BA-Explore", "Agg-FS-PM+Explore", "EWMA-Periodic40", "TrueC-PD"]
    pb2_stats: Dict[str, object] = {}
    for split_lbl, split_vals in [("all3_splits", [101, 202, 303]), ("nondev_202_303", [202, 303])]:
        s2 = df2[df2["split_seed"].isin(split_vals)]
        pb2_stats[f"{split_lbl}|all10_regimes|vs_PD"] = paired_cluster_summary(s2, "regime", "PD-Base", cands_p2, "post_quality")
        pb2_stats[f"{split_lbl}|all10_regimes|vs_EWMA"] = paired_cluster_summary(s2, "regime", "EWMA-PM", ["BiCaR-Hier-Clip", "Agg-Equal-Log", "Agg-FS-Global", "Agg-FS-PerModel", "EWMA-BA-Explore", "Agg-FS-PM+Explore"], "post_quality")
        pb2_stats[f"{split_lbl}|all10_regimes|vs_HierClip"] = paired_cluster_summary(s2, "regime", "BiCaR-Hier-Clip", ["EWMA-PM", "Agg-FS-PerModel", "Agg-FS-Global", "Agg-FS-PM+Explore"], "post_quality")
        pb2_stats[f"{split_lbl}|by_regime_mean"] = s2.groupby(["regime", "method"])[["post_quality", "budget_ratio", "cut_discovery_delay", "hike_recovery_steps", "n_probes", "probe_cost_frac_B"]].mean().round(5).to_dict()
    summary["pb2_price_and_combined"] = pb2_stats

    # 3. PB-3 Retrospective FusionBench-Train & Leak-Free AutoBench
    fb3 = df3[df3["suite"] == "PB3_FusionBenchTrain_LODO"]
    ab3 = df3[df3["suite"] == "PB3_AutoBench501535"]
    ab3_g = df3[df3["suite"] == "PB3_AutoBench_p99Guard"]
    summary["pb3_retrospective"] = {
        "fb_train_ridge_vs_PD": paired_cluster_summary(fb3[fb3["backbone"] == "ridge_dense"], "ood_domain", "PD-Base", ["EWMA-PM", "BiCaR-Shared", "BiCaR-Hier-Clip", "Agg-Equal-Log", "Agg-FS-Global", "Agg-FS-PerModel", "EWMA-BA-Explore", "Agg-FS-PM+Explore", "TrueC-PD"], "mean_quality"),
        "fb_train_hgb_vs_PD": paired_cluster_summary(fb3[fb3["backbone"] == "hgb"], "ood_domain", "PD-Base", ["EWMA-PM", "BiCaR-Shared", "BiCaR-Hier-Clip", "Agg-Equal-Log", "Agg-FS-Global", "Agg-FS-PerModel", "EWMA-BA-Explore", "Agg-FS-PM+Explore", "TrueC-PD"], "mean_quality"),
        "autobench_501535_by_bb": ab3.groupby(["backbone", "method"])[["post_quality", "budget_ratio"]].mean().round(5).to_dict(),
        "autobench_p99_guard_by_bb": ab3_g.groupby(["backbone", "method"])[["post_quality", "budget_ratio"]].mean().round(5).to_dict(),
    }

    # 4. PB-4 Fresh Untouched External Benchmarks
    pb4_lodo_qa = df4[df4["suite"] == "PB4A_LLMRouterQA_LODO"]
    pb4_price_qa = df4[df4["suite"] == "PB4B_LLMRouterQA_Price"]
    pb4_mh = df4[df4["suite"].isin(["PB4C_MultiHop_LODO", "PB4C_MultiHop_CombCut"])]
    pb4_fb_pt = df4[df4["suite"] == "PB4D_FusionBench_PartialTest"]

    # Create cluster cell column for pooled fresh price/cut/comb inference
    df4_non_lodo = df4[df4["suite"].isin(["PB4B_LLMRouterQA_Price", "PB4C_MultiHop_CombCut", "PB4D_FusionBench_PartialTest"])].copy()
    df4_non_lodo["cell"] = df4_non_lodo["dataset"] + "|" + df4_non_lodo["regime"].astype(str) + "|" + df4_non_lodo["backbone"]
    df4_all = df4.copy()
    df4_all["cell"] = df4_all["dataset"] + "|" + df4_all["regime"].astype(str) + "|" + df4_all["backbone"] + "|" + df4_all["schedule"].astype(str)

    cands_f = ["EWMA-PM", "BiCaR-Shared", "BiCaR-Hier-Clip", "EFRA-Shared", "Agg-Equal-Log", "Agg-FS-Global", "Agg-FS-PerModel", "EWMA-BA-Explore", "Agg-FS-PM+Explore", "EWMA-Periodic40", "TrueC-PD"]
    summary["pb4_fresh_external"] = {
        "qa_lodo_ridge_means": pb4_lodo_qa[pb4_lodo_qa["backbone"] == "ridge_dense"].groupby(["regime", "method"])[["mean_quality", "budget_ratio", "log_cost_mae_cal"]].mean().round(5).to_dict(),
        "qa_lodo_hgb_means": pb4_lodo_qa[pb4_lodo_qa["backbone"] == "hgb"].groupby(["regime", "method"])[["mean_quality", "budget_ratio", "log_cost_mae_cal"]].mean().round(5).to_dict(),
        "qa_price_ridge_n8_regimes_vs_PD": paired_cluster_summary(pb4_price_qa[pb4_price_qa["backbone"] == "ridge_dense"], "regime", "PD-Base", cands_f, "post_quality"),
        "qa_price_hgb_n8_regimes_vs_PD": paired_cluster_summary(pb4_price_qa[pb4_price_qa["backbone"] == "hgb"], "regime", "PD-Base", cands_f, "post_quality"),
        "fb_partial_test_ridge_n5_vs_PD": paired_cluster_summary(pb4_fb_pt[pb4_fb_pt["backbone"] == "ridge_dense"], "regime", "PD-Base", cands_f, "post_quality"),
        "fb_partial_test_hgb_n5_vs_PD": paired_cluster_summary(pb4_fb_pt[pb4_fb_pt["backbone"] == "hgb"], "regime", "PD-Base", cands_f, "post_quality"),
        "fresh_pooled_shock_cut_cells_vs_PD": paired_cluster_summary(df4_non_lodo, "cell", "PD-Base", cands_f, "post_quality"),
        "fresh_pooled_shock_cut_cells_vs_EWMA": paired_cluster_summary(df4_non_lodo, "cell", "EWMA-PM", ["BiCaR-Shared", "BiCaR-Hier-Clip", "Agg-Equal-Log", "Agg-FS-Global", "Agg-FS-PerModel", "EWMA-BA-Explore", "Agg-FS-PM+Explore"], "post_quality"),
        "fresh_pooled_all_cells_vs_PD": paired_cluster_summary(df4_all, "cell", "PD-Base", cands_f, "post_quality"),
        "fresh_pooled_all_cells_vs_EWMA": paired_cluster_summary(df4_all, "cell", "EWMA-PM", ["BiCaR-Shared", "BiCaR-Hier-Clip", "Agg-Equal-Log", "Agg-FS-Global", "Agg-FS-PerModel", "EWMA-BA-Explore", "Agg-FS-PM+Explore"], "post_quality"),
        "fresh_ridge_all_cells_vs_PD": paired_cluster_summary(df4_all[df4_all["backbone"] == "ridge_dense"], "cell", "PD-Base", cands_f, "post_quality"),
        "fresh_ridge_all_cells_vs_EWMA": paired_cluster_summary(df4_all[df4_all["backbone"] == "ridge_dense"], "cell", "EWMA-PM", ["BiCaR-Shared", "BiCaR-Hier-Clip", "Agg-Equal-Log", "Agg-FS-Global", "Agg-FS-PerModel", "EWMA-BA-Explore", "Agg-FS-PM+Explore"], "post_quality"),
    }

    # 5. Pre-Specified Disjoint Holm Families + Global Sensitivity Holm/BH
    families: Dict[str, List[Tuple[str, Dict[str, object]]]] = {
        "F1_Fresh_Price_Ridge_vs_PD": [(f"QA_Price_Ridge|{m}", summary["pb4_fresh_external"]["qa_price_ridge_n8_regimes_vs_PD"][m]) for m in ("EWMA-PM", "BiCaR-Shared", "Agg-FS-Global", "Agg-FS-PerModel", "EWMA-BA-Explore", "Agg-FS-PM+Explore")],
        "F2_Fresh_Pooled_vs_PD": [(f"Fresh_Pooled|{m}", summary["pb4_fresh_external"]["fresh_pooled_all_cells_vs_PD"][m]) for m in ("EWMA-PM", "BiCaR-Shared", "BiCaR-Hier-Clip", "Agg-Equal-Log", "Agg-FS-Global", "Agg-FS-PerModel", "EWMA-BA-Explore", "Agg-FS-PM+Explore")],
        "F3_Fresh_H2H_vs_EWMA": [(f"Fresh_vs_EWMA|{m}", summary["pb4_fresh_external"]["fresh_pooled_all_cells_vs_EWMA"][m]) for m in ("BiCaR-Hier-Clip", "Agg-Equal-Log", "Agg-FS-Global", "Agg-FS-PerModel", "EWMA-BA-Explore", "Agg-FS-PM+Explore")],
        "F4_NonDev_PB1_Ridge_Mixed_vs_PD": [(f"PB1_NonDev_Ridge|{m}", pb1_stats["nondev_202_303|ridge_dense|mixed_uniform|vs_PD"][m]) for m in ("EWMA-PM", "BiCaR-Shared", "Agg-FS-Global", "Agg-FS-PerModel", "EWMA-BA-Explore", "Agg-FS-PM+Explore")],
        "F5_NonDev_PB2_Regimes_vs_PD": [(f"PB2_NonDev|{m}", pb2_stats["nondev_202_303|all10_regimes|vs_PD"][m]) for m in ("EWMA-PM", "BiCaR-Shared", "BiCaR-Hier-Clip", "Agg-FS-Global", "Agg-FS-PerModel", "EWMA-BA-Explore", "Agg-FS-PM+Explore")],
    }
    holm_out: Dict[str, List[Dict[str, object]]] = {}
    all_tests: List[Tuple[str, float]] = []
    for fname, items in families.items():
        pvals = [float(it[1]["wilcoxon_p"]) for it in items]
        padj = holm_bonferroni(pvals)
        qbh = bh_fdr(pvals)
        holm_out[fname] = []
        for (lbl, st), ph, qb in zip(items, padj, qbh):
            holm_out[fname].append({
                "test": lbl, "n": st["n"], "wins": st["wins"],
                "mean_diff_pp": round(st["mean_diff"] * 100.0, 4),
                "ci95_pp": [round(st["ci_lo"] * 100.0, 4), round(st["ci_hi"] * 100.0, 4)],
                "wilcoxon_p": round(st["wilcoxon_p"], 5),
                "p_holm_family": round(ph, 5),
                "q_bh_family": round(qb, 5),
            })
            all_tests.append((lbl, float(st["wilcoxon_p"])))

    # Monolithic global Holm across all 33 primary tests
    g_p = [p for _, p in all_tests]
    g_holm = holm_bonferroni(g_p)
    g_bh = bh_fdr(g_p)
    summary["multiplicity_holm"] = {
        "disjoint_families": holm_out,
        "global_all_tests": [{"test": lbl, "raw_p": round(p, 5), "p_holm_global": round(ph, 5), "q_bh_global": round(qb, 5)} for (lbl, p), ph, qb in zip(all_tests, g_holm, g_bh)],
    }

    # 6. Spend Confounding Check
    summary["spend_confounding"] = {
        "PB1_AggFSPM_vs_PD": spend_confounding_check(df1[df1["suite"] == "PB1_LODO"], "Agg-FS-PerModel", "PD-Base", "mean_quality", ["dataset", "ood_domain", "split_seed", "backbone", "budget_frac", "schedule", "seed"]),
        "PB2_AggFSPM_vs_PD": spend_confounding_check(df2, "Agg-FS-PerModel", "PD-Base", "post_quality", ["dataset", "regime", "split_seed", "seed"]),
        "PB2_EWMABA_vs_PD": spend_confounding_check(df2, "EWMA-BA-Explore", "PD-Base", "post_quality", ["dataset", "regime", "split_seed", "seed"]),
        "PB4_AggFSPM_vs_PD": spend_confounding_check(df4, "Agg-FS-PerModel", "PD-Base", "post_quality", ["suite", "dataset", "regime", "split_seed", "backbone", "budget_frac", "schedule", "seed"]),
        "PB4_AggFSPME_vs_PD": spend_confounding_check(df4, "Agg-FS-PM+Explore", "PD-Base", "post_quality", ["suite", "dataset", "regime", "split_seed", "backbone", "budget_frac", "schedule", "seed"]),
    }

    # 7. Matched-Spend Pareto (PB-5)
    pareto_out: Dict[str, Dict[str, float]] = {}
    for sc in df5["scenario"].unique():
        sub = df5[df5["scenario"] == sc].groupby(["method", "budget_frac"], as_index=False)[["mean_cost", "mean_quality"]].mean()
        ref_pd = sub[sub["method"] == "PD-Base"]
        ref_ew = sub[sub["method"] == "EWMA-PM"]
        pareto_out[sc] = {}
        for m in ("EWMA-PM", "BiCaR-Shared", "BiCaR-Hier-Clip", "Agg-Equal-Log", "Agg-FS-Global", "Agg-FS-PerModel", "EWMA-BA-Explore", "Agg-FS-PM+Explore", "TrueC-PD"):
            cm = sub[sub["method"] == m]
            if len(cm) > 1:
                pareto_out[sc][f"{m}_vs_PDBase_pp"] = round(matched_spend_pareto_delta(cm["mean_cost"].to_numpy(), cm["mean_quality"].to_numpy(), ref_pd["mean_cost"].to_numpy(), ref_pd["mean_quality"].to_numpy()) * 100.0, 4)
                pareto_out[sc][f"{m}_vs_EWMAPM_pp"] = round(matched_spend_pareto_delta(cm["mean_cost"].to_numpy(), cm["mean_quality"].to_numpy(), ref_ew["mean_cost"].to_numpy(), ref_ew["mean_quality"].to_numpy()) * 100.0, 4)
    summary["pb5_matched_spend_pareto"] = pareto_out

    # 8. Tail Quantiles
    tail_rows = []
    tail_meths = ("PD-Base", "EWMA-PM", "BiCaR-Shared", "BiCaR-Hier-Clip", "Agg-FS-PerModel", "EWMA-BA-Explore", "Agg-FS-PM+Explore", "TrueC-PD")
    tail_rows.extend(compute_tail_table(df1[df1["suite"] == "PB1_LODO"], "PB1_LODO", tail_meths))
    tail_rows.extend(compute_tail_table(df2, "PB2_Price_Combined", tail_meths))
    tail_rows.extend(compute_tail_table(ab3, "PB3_AutoBench501535", ("PD-Base", "EWMA-PM", "BiCaR-Hier-Clip", "Agg-FS-PerModel", "Agg-FS-PM+Explore", "TrueC-PD")))
    tail_rows.extend(compute_tail_table(ab3_g, "PB3_AutoBench_p99Guard", ("Agg-FS-PerModel", "Agg-FS-PM+Explore")))
    tail_rows.extend(compute_tail_table(df4, "PB4_FreshExternal", tail_meths))
    summary["budget_tails"] = tail_rows

    # 9. Section-21 Ablations (Fresh PB-4 & Non-Dev PB-1+PB-2)
    ab_pairs = [
        ("Agg-FS-PerModel", "EWMA-PM"),
        ("Agg-FS-PerModel", "BiCaR-Shared"),
        ("Agg-FS-PerModel", "BiCaR-Hier-Clip"),
        ("Agg-FS-PerModel", "Agg-FS-Global"),
        ("Agg-FS-PerModel", "Agg-Equal-Log"),
        ("EWMA-BA-Explore", "EWMA-PM"),
        ("Agg-FS-PM+Explore", "Agg-FS-PerModel"),
        ("EWMA-BA-Explore", "EWMA-Periodic40"),
    ]
    ablations: Dict[str, Dict[str, object]] = {"PB4_Fresh": {}, "PB2_PriceComb": {}, "PB1_Ridge_Mixed": {}}
    for ma, mb in ab_pairs:
        ablations["PB4_Fresh"][f"{ma} - {mb}"] = paired_cluster_summary(df4_all, "cell", mb, [ma], "post_quality").get(ma, {})
        ablations["PB2_PriceComb"][f"{ma} - {mb}"] = paired_cluster_summary(df2, "regime", mb, [ma], "post_quality").get(ma, {})
        ablations["PB1_Ridge_Mixed"][f"{ma} - {mb}"] = paired_cluster_summary(df1[(df1["suite"] == "PB1_LODO") & (df1["backbone"] == "ridge_dense") & (df1["schedule"] == "mixed_uniform")], "ood_domain", mb, [ma], "mean_quality").get(ma, {})
    summary["section21_ablations"] = ablations

    def _sanitize_json(obj):
        if isinstance(obj, dict):
            return {("|".join(map(str, k)) if isinstance(k, tuple) else str(k)): _sanitize_json(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [_sanitize_json(v) for v in obj]
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating, float)):
            return None if not np.isfinite(obj) else float(obj)
        return obj

    (RES_DIR / "path_b_summary.json").write_text(json.dumps(_sanitize_json(summary), indent=2), encoding="utf-8")

    # Generate 5 clean tables
    # Table 1: Master cross-suite summary
    t1_rows = []
    for m in ["PD-Base", "EWMA-PM", "BiCaR-Shared", "BiCaR-Hier-Clip", "EFRA-Shared", "Agg-Equal-Log", "Agg-FS-Global", "Agg-FS-PerModel", "EWMA-BA-Explore", "Agg-FS-PM+Explore", "TrueC-PD"]:
        q_pb1_r = df1[(df1["suite"] == "PB1_LODO") & (df1["backbone"] == "ridge_dense") & (df1["method"] == m)]["mean_quality"].mean()
        q_pb1_h = df1[(df1["suite"] == "PB1_LODO") & (df1["backbone"] == "hgb") & (df1["method"] == m)]["mean_quality"].mean()
        q_pb2 = df2[df2["method"] == m]["post_quality"].mean()
        q_pb4_r = df4[(df4["backbone"] == "ridge_dense") & (df4["method"] == m)]["post_quality"].mean()
        q_pb4_h = df4[(df4["backbone"] == "hgb") & (df4["method"] == m)]["post_quality"].mean()
        mae_pb4 = df4[(df4["backbone"] == "ridge_dense") & (df4["method"] == m)]["log_cost_mae_cal"].mean()
        t1_rows.append({"Method": m, "PB1 Ridge": round(q_pb1_r, 4), "PB1 HistGBR": round(q_pb1_h, 4), "PB2 Price/Comb": round(q_pb2, 4), "PB4 Fresh Ridge": round(q_pb4_r, 4), "PB4 Fresh HGB": round(q_pb4_h, 4), "PB4 LogMAE": round(mae_pb4, 4) if np.isfinite(mae_pb4) else "---"})
    save_md_tex_table(pd.DataFrame(t1_rows), "table_pb1_master_summary", "Master Cross-Suite Quality & Log-Cost MAE")

    # Table 2: Fresh External Breakdown (PB-4)
    t2_rows = []
    for (suite, bb, reg), g in df4.groupby(["suite", "backbone", "regime"]):
        piv = g.groupby("method")["post_quality"].mean()
        if "PD-Base" not in piv:
            continue
        t2_rows.append({
            "Suite": suite, "Backbone": bb, "Regime": reg,
            "PD-Base": round(piv["PD-Base"], 4),
            "EWMA dpp": round((piv.get("EWMA-PM", np.nan) - piv["PD-Base"]) * 100, 2),
            "Shared dpp": round((piv.get("BiCaR-Shared", np.nan) - piv["PD-Base"]) * 100, 2),
            "HierClip dpp": round((piv.get("BiCaR-Hier-Clip", np.nan) - piv["PD-Base"]) * 100, 2),
            "FS-Glob dpp": round((piv.get("Agg-FS-Global", np.nan) - piv["PD-Base"]) * 100, 2),
            "FS-PM dpp": round((piv.get("Agg-FS-PerModel", np.nan) - piv["PD-Base"]) * 100, 2),
            "EWMA+Exp dpp": round((piv.get("EWMA-BA-Explore", np.nan) - piv["PD-Base"]) * 100, 2),
            "FSPM+Exp dpp": round((piv.get("Agg-FS-PM+Explore", np.nan) - piv["PD-Base"]) * 100, 2),
            "TrueC dpp": round((piv.get("TrueC-PD", np.nan) - piv["PD-Base"]) * 100, 2),
        })
    save_md_tex_table(pd.DataFrame(t2_rows), "table_pb2_fresh_external", "Fresh Untouched External Benchmarks (PB-4 Deltas vs PD-Base in pp)")

    # Table 3: Price Cuts & Exploration Cost Accounting
    cut_all = pd.concat([
        df2[df2["regime_type"].isin(["Single_Cut", "Rare_Arm_Cut", "Multi_Revision", "Combined_Domain_Cut"])],
        df4[df4["regime"].astype(str).str.contains("Cut|Multi_Prov|MultiRev|rare", regex=True)],
    ], ignore_index=True)
    t3 = cut_all.groupby("method")[["post_quality", "budget_ratio", "cut_discovery_delay", "n_probes", "probe_cost_frac_B", "probe_q_loss_avg"]].mean().reset_index()
    t3["post_q_dpp"] = (t3["post_quality"] - t3.loc[t3["method"] == "PD-Base", "post_quality"].values[0]) * 100.0
    save_md_tex_table(t3.round(4), "table_pb3_price_cuts_exploration", "Price-Cut Discovery & Exploration Cost Accounting")

    # Table 4: Budget Tails & Matched-Spend Pareto
    save_md_tex_table(pd.DataFrame(tail_rows).round(4), "table_pb4_budget_tails", "Budget Overrun Tail Quantiles Across Suites")

    # Table 5: Latency & Memory
    t5_rows = [{"Method": m, "Step ms/q": lat["methods_ms_per_q_clean"][m], "E2E Ridge ms/q": lat["e2e_ridge_ms_per_q"][m], "E2E HGB ms/q": lat["e2e_hgb_ms_per_q"][m], "Peak State KB": lat["methods_peak_kb"][m]} for m in lat["methods_ms_per_q_clean"]]
    save_md_tex_table(pd.DataFrame(t5_rows), "table_pb5_latency_memory", "Single-Thread Apple M1 CPU Latency & Peak Memory")

    generate_figures(df1, df2, df4, df5, lat)
    print("[ANALYZE] Wrote path_b_summary.json, 5 tables, and 5 figures successfully!", flush=True)


if __name__ == "__main__":
    main()
