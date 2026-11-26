#!/usr/bin/env python3
"""Summarize Stage 1-3 controlled dev tournament results into JSON registry + Markdown report."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from omega_inf_v2.src.stats_v2 import budget_tail_summary, matched_spend_pareto_delta

RES_DIR = ROOT / "omega_inf_v2" / "results"
CFG_DIR = ROOT / "omega_inf_v2" / "config"
REP_DIR = ROOT / "omega_inf_v2" / "reports"
CFG_DIR.mkdir(parents=True, exist_ok=True)
REP_DIR.mkdir(parents=True, exist_ok=True)


def _df_to_md(df: pd.DataFrame, floatfmt: str = ".4f") -> str:
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, row in df.iterrows():
        vals = []
        for c in df.columns:
            v = row[c]
            if isinstance(v, (float, np.floating)):
                vals.append("---" if not np.isfinite(v) else format(float(v), floatfmt))
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def summarize_stage1(df1: pd.DataFrame) -> Dict[str, object]:
    lines: List[str] = ["## 1. Stage 1 — Alternative Offline Cost Predictors (`Q_hat` Fixed)\n"]
    history: List[Dict[str, object]] = []

    # Mean across datasets & calibrators vs Ridge-Dense
    base = df1[df1["cost_predictor"] == "Ridge-Dense"].set_index(
        ["dataset", "scenario", "q_backbone", "online_calibrator", "seed"]
    )["mean_quality"]
    df1 = df1.copy()
    df1["dq_vs_ridge_pp"] = (
        df1["mean_quality"]
        - df1.set_index(["dataset", "scenario", "q_backbone", "online_calibrator", "seed"]).index.map(base).to_numpy()
    ) * 100.0

    for ds_name, sub_ds in df1.groupby("dataset", sort=False):
        agg = (
            sub_ds.groupby("cost_predictor", sort=False)
            .agg(
                dq_pd_pp=("dq_vs_ridge_pp", lambda s: float(s[sub_ds.loc[s.index, "online_calibrator"] == "PD-Base"].mean())),
                dq_ewma_pp=("dq_vs_ridge_pp", lambda s: float(s[sub_ds.loc[s.index, "online_calibrator"] == "EWMA-PM"].mean())),
                dq_bicar_pp=("dq_vs_ridge_pp", lambda s: float(s[sub_ds.loc[s.index, "online_calibrator"] == "BiCaR-Shared"].mean())),
                log_mae=("log_mae_exante", "mean"),
                usd_mae=("dollar_mae_exante", "mean"),
                top1_sq=("top1_sq_usd_share", "mean"),
                max_br=("budget_ratio", "max"),
                fit_s=("fit_sec", "mean"),
                pred_ms=("pred_ms_per_q", "mean"),
            )
            .reset_index()
        )
        lines.append(f"### Dataset: `{ds_name}`\n")
        lines.append(_df_to_md(agg, ".4f") + "\n")

    overall = (
        df1.groupby("cost_predictor", sort=False)
        .agg(
            n_runs=("mean_quality", "count"),
            dq_all_pp=("dq_vs_ridge_pp", "mean"),
            dq_pd_pp=("dq_vs_ridge_pp", lambda s: float(s[df1.loc[s.index, "online_calibrator"] == "PD-Base"].mean())),
            log_mae_exante=("log_mae_exante", "mean"),
            usd_mae_exante=("dollar_mae_exante", "mean"),
            max_br=("budget_ratio", "max"),
            fit_sec=("fit_sec", "mean"),
            pred_ms_per_q=("pred_ms_per_q", "mean"),
        )
        .reset_index()
    )
    lines.append("### Stage 1 Overall Mean Delta vs. `Ridge-Dense` (pp)\n")
    lines.append(_df_to_md(overall, ".4f") + "\n")

    for _, r in overall.iterrows():
        sub_m = df1[df1["cost_predictor"] == r["cost_predictor"]]
        wins_vs_ridge = int((sub_m["dq_vs_ridge_pp"] > 1e-9).sum())
        history.append({
            "stage": "Stage1_OfflineCostPredictor",
            "candidate": str(r["cost_predictor"]),
            "n_runs": int(r["n_runs"]),
            "wins_vs_ridge_dense": wins_vs_ridge,
            "losses_vs_ridge_dense": int(r["n_runs"] - wins_vs_ridge),
            "mean_dq_vs_ridge_pp": float(r["dq_all_pp"]),
            "pd_base_dq_vs_ridge_pp": float(r["dq_pd_pp"]),
            "log_mae_exante": float(r["log_mae_exante"]),
            "max_br": float(r["max_br"]),
            "fit_sec": float(r["fit_sec"]),
            "pred_ms_per_q": float(r["pred_ms_per_q"]),
        })
    return {"markdown": "\n".join(lines), "history": history, "overall_df": overall}


def summarize_stage2(df2: pd.DataFrame) -> Dict[str, object]:
    lines: List[str] = ["## 2. Stage 2 — Online Calibrators (`ridge_dense` & `hgb` Backbones)\n"]
    history: List[Dict[str, object]] = []

    idx_cols = ["family", "scenario", "backbone", "seed"]
    pd_ref = df2[df2["method"] == "PD-Base"].set_index(idx_cols)["post_quality"]
    ew_ref = df2[df2["method"] == "EWMA-PM"].set_index(idx_cols)["post_quality"]
    bc_ref = df2[df2["method"] == "BiCaR-Shared"].set_index(idx_cols)["post_quality"]

    df2 = df2.copy()
    m_idx = df2.set_index(idx_cols).index
    df2["dq_pd_pp"] = (df2["post_quality"] - m_idx.map(pd_ref).to_numpy()) * 100.0
    df2["dq_ewma_pp"] = (df2["post_quality"] - m_idx.map(ew_ref).to_numpy()) * 100.0
    df2["dq_bicar_pp"] = (df2["post_quality"] - m_idx.map(bc_ref).to_numpy()) * 100.0

    for bb in ("ridge_dense", "hgb"):
        sub_bb = df2[df2["backbone"] == bb]
        piv = sub_bb.pivot_table(index="method", columns="family", values="dq_pd_pp", aggfunc="mean")
        extra = (
            sub_bb.groupby("method")
            .agg(
                mean_dq_pd=("dq_pd_pp", "mean"),
                mean_dq_ewma=("dq_ewma_pp", "mean"),
                mean_dq_bicar=("dq_bicar_pp", "mean"),
                rec_steps=("recovery_or_delay_steps", "mean"),
                log_mae=("log_cost_mae_cal", "mean"),
                max_br=("budget_ratio", "max"),
                ms_q=("step_ms_per_q", "mean"),
            )
        )
        tbl = piv.join(extra).reset_index()
        lines.append(f"### Backbone: `{bb}` (Post-Quality Delta vs. `PD-Base` in pp)\n")
        lines.append(_df_to_md(tbl, ".3f") + "\n")

    overall2 = (
        df2.groupby("method", sort=False)
        .agg(
            n_runs=("post_quality", "count"),
            dq_pd_pp=("dq_pd_pp", "mean"),
            dq_ewma_pp=("dq_ewma_pp", "mean"),
            dq_bicar_pp=("dq_bicar_pp", "mean"),
            rec_steps=("recovery_or_delay_steps", "mean"),
            log_mae=("log_cost_mae_cal", "mean"),
            max_br=("budget_ratio", "max"),
            ms_q=("step_ms_per_q", "mean"),
            peak_kb=("peak_kb", "mean"),
        )
        .reset_index()
    )
    lines.append("### Stage 2 Combined Summary Across All Families & Backbones\n")
    lines.append(_df_to_md(overall2, ".3f") + "\n")

    for _, r in overall2.iterrows():
        sub_m = df2[df2["method"] == r["method"]]
        w_ew = int((sub_m["dq_ewma_pp"] > 1e-9).sum())
        w_bc = int((sub_m["dq_bicar_pp"] > 1e-9).sum())
        history.append({
            "stage": "Stage2_OnlineCalibrator",
            "candidate": str(r["method"]),
            "n_runs": int(r["n_runs"]),
            "wins_vs_ewma_pm": w_ew,
            "wins_vs_bicar_shared": w_bc,
            "dq_vs_pd_pp": float(r["dq_pd_pp"]),
            "dq_vs_ewma_pp": float(r["dq_ewma_pp"]),
            "dq_vs_bicar_pp": float(r["dq_bicar_pp"]),
            "recovery_or_delay_steps": float(r["rec_steps"]) if np.isfinite(r["rec_steps"]) else None,
            "log_cost_mae_cal": float(r["log_mae"]) if np.isfinite(r["log_mae"]) else None,
            "max_br": float(r["max_br"]),
            "step_ms_per_q": float(r["ms_q"]) if np.isfinite(r["ms_q"]) else None,
            "peak_kb": float(r["peak_kb"]) if np.isfinite(r["peak_kb"]) else None,
        })
    return {"markdown": "\n".join(lines), "history": history}


def summarize_stage3(df3: pd.DataFrame) -> Dict[str, object]:
    lines: List[str] = []
    history: List[Dict[str, object]] = []

    # 3A: Token-Tariff
    df3a = df3[df3["track"] == "Track3A_TokenTariff"].copy()
    if len(df3a) > 0:
        idx3a = ["scenario", "seed"]
        rio_ref = df3a[df3a["method"] == "Receipt-IO"].set_index(idx3a)["post_quality"]
        ew_ref = df3a[df3a["method"] == "EWMA-PM"].set_index(idx3a)["post_quality"]
        df3a["dq_rio_pp"] = (df3a["post_quality"] - df3a.set_index(idx3a).index.map(rio_ref).to_numpy()) * 100.0
        df3a["dq_ew_pp"] = (df3a["post_quality"] - df3a.set_index(idx3a).index.map(ew_ref).to_numpy()) * 100.0

        piv3a = df3a.pivot_table(index="method", columns="scenario", values="post_quality", aggfunc="mean")
        agg3a = df3a.groupby("method").agg(
            mean_post_q=("post_quality", "mean"),
            dq_vs_rio_pp=("dq_rio_pp", "mean"),
            dq_vs_ewma_pp=("dq_ew_pp", "mean"),
            log_mae=("log_cost_mae_cal", "mean"),
            rec_steps=("recovery_or_delay_steps", "mean"),
            max_br=("budget_ratio", "max"),
        )
        lines.append("## 3. Stage 3A — Factorized Token-Tariff Calibration (Mod D)\n")
        lines.append(_df_to_md(agg3a.join(piv3a).reset_index(), ".4f") + "\n")

        for mname, r in agg3a.iterrows():
            sub_m = df3a[df3a["method"] == mname]
            w_rio = int((sub_m["dq_rio_pp"] > 1e-9).sum())
            history.append({
                "stage": "Stage3A_TokenTariff",
                "candidate": str(mname),
                "n_runs": int(len(sub_m)),
                "wins_vs_receipt_io": w_rio,
                "mean_post_q": float(r["mean_post_q"]),
                "dq_vs_receipt_io_pp": float(r["dq_vs_rio_pp"]),
                "dq_vs_ewma_pm_pp": float(r["dq_vs_ewma_pp"]),
                "log_mae_cal": float(r["log_mae"]),
                "rec_steps": float(r["rec_steps"]) if np.isfinite(r["rec_steps"]) else None,
                "max_br": float(r["max_br"]),
            })

    # 3B: Risk Guards
    df3b = df3[df3["track"] == "Track3B_RiskGuard"].copy()
    if len(df3b) > 0:
        lines.append("## 4. Stage 3B — Uncertainty-Aware Budget & Tail Guards (Mod E)\n")
        for ds_n, sub_ds in df3b.groupby("dataset", sort=False):
            recs = []
            for (bb, mname), g in sub_ds.groupby(["backbone", "method"], sort=False):
                ts = budget_tail_summary(g["budget_ratio"].to_numpy())
                pareto_pp = np.nan
                if ds_n == "AutoBench_Dev25":
                    ref_name = "BiCaR-Shared+NoGuard" if "BiCaR" in mname else "EWMA-PM+NoGuard"
                    ref_g = sub_ds[(sub_ds["backbone"] == bb) & (sub_ds["method"] == ref_name)]
                    if len(ref_g) > 0 and mname != ref_name:
                        c_curve = g.groupby("budget_frac")[["budget_ratio", "mean_quality"]].mean()
                        r_curve = ref_g.groupby("budget_frac")[["budget_ratio", "mean_quality"]].mean()
                        d_p = matched_spend_pareto_delta(
                            c_curve["budget_ratio"].to_numpy(),
                            c_curve["mean_quality"].to_numpy(),
                            r_curve["budget_ratio"].to_numpy(),
                            r_curve["mean_quality"].to_numpy(),
                        )
                        pareto_pp = d_p * 100.0 if np.isfinite(d_p) else np.nan
                recs.append({
                    "backbone": bb,
                    "method": mname,
                    "n": ts["n"],
                    "mean_q": float(g["mean_quality"].mean()),
                    "pareto_dq_pp": pareto_pp,
                    "mean_br": ts["mean_br"],
                    "p95_br": ts["p95_br"],
                    "p99_br": ts["p99_br"],
                    "max_br": ts["max_br"],
                    "pct_gt_105": ts["pct_gt_105"],
                    "pct_gt_110": ts["pct_gt_110"],
                    "fb_rate": float(g["hard_cap_fallback_rate"].mean()),
                })
                if ds_n == "AutoBench_Dev25":
                    history.append({
                        "stage": "Stage3B_RiskGuard_AutoBenchDev25",
                        "candidate": f"{bb}|{mname}",
                        "n_runs": ts["n"],
                        "mean_quality": float(g["mean_quality"].mean()),
                        "pareto_dq_vs_unguarded_pp": float(pareto_pp) if np.isfinite(pareto_pp) else None,
                        **ts,
                        "forced_fb_rate": float(g["hard_cap_fallback_rate"].mean()),
                    })
            lines.append(f"### Dataset: `{ds_n}`\n")
            lines.append(_df_to_md(pd.DataFrame(recs), ".4f") + "\n")

    tight_path = RES_DIR / "dev_stage3b_tight_tails.csv"
    if tight_path.exists():
        df3t = pd.read_csv(tight_path)
        t_recs = []
        for (bb, mname), g in df3t.groupby(["backbone", "method"], sort=False):
            ts = budget_tail_summary(g["budget_ratio"].to_numpy())
            ref_n = "BiCaR-Shared+NoGuard" if "BiCaR" in mname else "EWMA-PM+NoGuard"
            ref_g = df3t[(df3t["backbone"] == bb) & (df3t["method"] == ref_n)]
            pareto_pp = np.nan
            if len(ref_g) > 0 and mname != ref_n:
                c_c = g.groupby("budget_frac")[["budget_ratio", "mean_quality"]].mean()
                r_c = ref_g.groupby("budget_frac")[["budget_ratio", "mean_quality"]].mean()
                d_p = matched_spend_pareto_delta(
                    c_c["budget_ratio"].to_numpy(), c_c["mean_quality"].to_numpy(),
                    r_c["budget_ratio"].to_numpy(), r_c["mean_quality"].to_numpy(),
                )
                pareto_pp = d_p * 100.0 if np.isfinite(d_p) else np.nan
            t_recs.append({
                "backbone": bb, "method": mname, "n": ts["n"],
                "mean_q": float(g["mean_quality"].mean()), "pareto_dq_pp": pareto_pp,
                "mean_br": ts["mean_br"], "p95_br": ts["p95_br"], "p99_br": ts["p99_br"],
                "max_br": ts["max_br"], "pct_gt_105": ts["pct_gt_105"], "pct_gt_110": ts["pct_gt_110"],
                "fb_rate": float(g["hard_cap_fallback_rate"].mean()),
            })
        lines.append("### Dataset: `AutoBench_Dev25` Tight Binding Budgets (`bf in {0.03, 0.06, 0.10}`)\n")
        lines.append(_df_to_md(pd.DataFrame(t_recs), ".4f") + "\n")

    return {"markdown": "\n".join(lines), "history": history}


def main() -> None:
    df1 = pd.read_csv(RES_DIR / "dev_stage1_offline_predictors.csv")
    df2 = pd.read_csv(RES_DIR / "dev_stage2_online_calibrators.csv")
    df3 = pd.read_csv(RES_DIR / "dev_stage3_token_and_risk.csv")

    s1 = summarize_stage1(df1)
    s2 = summarize_stage2(df2)
    s3 = summarize_stage3(df3)

    all_history = s1["history"] + s2["history"] + s3["history"]
    manifest = {
        "quarantine": "Dev split 101 of SPROUT/RouterBench + 50/25/25 AutoBench Dev25 ONLY",
        "total_candidate_entries": len(all_history),
        "stage1_rows": int(len(df1)),
        "stage2_rows": int(len(df2)),
        "stage3_rows": int(len(df3)),
        "candidates": all_history,
    }
    (CFG_DIR / "candidate_search_history.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    md = "\n".join([
        "# Controlled Dev Tournament Summary (Stage 1–3) — Project Omega Absolute $\\infty$\n",
        "**Quarantine Notice:** Conducted strictly on `split_seed=101` (`SPROUT-o3mini`, `RouterBench-0shot`) and `AutoBench-2026-10` deterministic `50%` train / `25%` dev fold (`seed=101`). Zero exposure to `{202, 303}`, `FusionBench`, `LLMRouter-QA`, `AutoBench` final `25%`, or `omega_inf_v2/data/`.\n",
        f"- **Total runs logged:** Stage 1 = `{len(df1)}` | Stage 2 = `{len(df2)}` | Stage 3 = `{len(df3)}` (Total = `{len(df1) + len(df2) + len(df3)}`)\n",
        "---\n",
        s1["markdown"],
        "---\n",
        s2["markdown"],
        "---\n",
        s3["markdown"],
    ])
    (REP_DIR / "dev_tournament_summary.md").write_text(md, encoding="utf-8")
    print(f"[SUMMARY] Wrote candidate_search_history.json ({len(all_history)} entries) and dev_tournament_summary.md", flush=True)


if __name__ == "__main__":
    main()
