#!/usr/bin/env python3
"""Generate clean summary figures (<= 140 dpi) directly from realized omega_inf_v4 CSVs.

Figures emitted under `omega_inf_v4/results/figures/`:
  1. fig_v4_1_factorial_controller_vs_cal.png  (3x3 Controller x Calibration + Horizon sweep)
  2. fig_v4_2_quality_tournament_and_cal.png    (ID vs Zero-Shot LODO predictors + Platt/Isotonic calibration)
  3. fig_v4_3_probe_economics_and_sampling.png  (Diagnostic probe gains, sampling cold-death, & net amortized T)
  4. fig_v4_4_causal_bottleneck_decomp.png      (6-factor ID/A1 vs LODO causal hierarchy incl. [ORACLE] tags)
  5. fig_v4_5_trainp99_heavy_tails.png          (Heavy-tail max_br & >1.05x rates across tight-budget suites)
"""
from __future__ import annotations

import os
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import sys
from pathlib import Path
from typing import Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from omega_inf_v2.src.stats_v2 import matched_spend_pareto_delta

RES_DIR = ROOT / "omega_inf_v4" / "results"
FIG_DIR = RES_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
DPI = 135


def _curve_pareto_deltas(
    df: pd.DataFrame,
    curve_cols: Sequence[str],
    ref_method: str,
    method_col: str = "method",
    q_col: str = "mean_quality",
) -> pd.DataFrame:
    rows = []
    for keys, grp in df.groupby(list(curve_cols), sort=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        ref = grp[grp[method_col] == ref_method]
        if len(ref) < 2:
            continue
        sr = ref["mean_cost"].to_numpy(dtype=np.float64)
        qr = ref[q_col].to_numpy(dtype=np.float64)
        for m, mg in grp.groupby(method_col, sort=False):
            if len(mg) < 2:
                continue
            sc = mg["mean_cost"].to_numpy(dtype=np.float64)
            qc = mg[q_col].to_numpy(dtype=np.float64)
            dp = matched_spend_pareto_delta(sc, qc, sr, qr)
            rows.append(
                {
                    **dict(zip(curve_cols, keys)),
                    method_col: m,
                    "pareto_dq_pp": float(dp * 100.0) if np.isfinite(dp) else float("nan"),
                }
            )
    return pd.DataFrame(rows)


def build_fig1_factorial_and_horizon() -> Path:
    df = pd.read_csv(RES_DIR / "factorial_2x3_eval.csv")
    df_nt = df[df["is_tight"] == 0].copy()
    curve_cols = ["suite", "dataset", "regime", "ood_domain", "split_seed", "T", "backbone"]
    c_df = _curve_pareto_deltas(df_nt, curve_cols, ref_method="PD-Base|pd_base")

    ctrls = ["pd_base", "pd_damped", "horizon_sqrt"]
    cals = ["PD-Base", "EWMA-PM", "BiCaR-Shared"]
    mat = np.zeros((len(ctrls), len(cals)), dtype=np.float64)
    for i, ct in enumerate(ctrls):
        for j, ca in enumerate(cals):
            m = f"{ca}|{ct}"
            mat[i, j] = float(c_df[c_df["method"] == m]["pareto_dq_pp"].mean())

    # Horizon breakdown on EV_Horizon
    df_h = df_nt[df_nt["suite"] == "EV_Horizon"].copy()
    ch_df = _curve_pareto_deltas(df_h, curve_cols, ref_method="EWMA-PM|pd_base")
    horizons = sorted(df_h["T"].unique().tolist())
    h_methods = [
        ("EWMA-PM|pd_damped", "pd_damped (0.005)"),
        ("EWMA-PM|pd_fixed_tuned", "pd_fixed (0.002)"),
        ("EWMA-PM|horizon_sqrt", "horizon_sqrt (c=0.08)"),
        ("EWMA-PM|anytime_decay", "anytime (0.12, t0=50)"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.1))
    im = axes[0].imshow(mat, cmap="YlGnBu", aspect="auto")
    axes[0].set_xticks(range(len(cals)))
    axes[0].set_xticklabels(cals)
    axes[0].set_yticks(range(len(ctrls)))
    axes[0].set_yticklabels(["pd_base\n(0.02)", "pd_damped\n(0.005)", "horizon_sqrt\n(0.08/sqrt(T))"])
    for i in range(len(ctrls)):
        for j in range(len(cals)):
            txt_col = "white" if mat[i, j] > 0.45 else "black"
            axes[0].text(j, i, f"{mat[i, j]:+.3f} pp", ha="center", va="center", color=txt_col, fontweight="bold")
    axes[0].set_title("(a) 3x3 Factorial Pareto Δ vs PD-Base|pd_base (n=150)")
    fig.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04)

    x = np.arange(len(horizons))
    w = 0.19
    for idx, (m_key, m_lbl) in enumerate(h_methods):
        vals = [float(ch_df[(ch_df["method"] == m_key) & (ch_df["T"] == t_val)]["pareto_dq_pp"].mean()) for t_val in horizons]
        axes[1].bar(x + (idx - 1.5) * w, vals, width=w, label=m_lbl)
    axes[1].axhline(0.0, color="black", lw=0.8)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([f"T={t}" for t in horizons])
    axes[1].set_ylabel("Pareto Δ vs EWMA-PM|pd_base (pp)")
    axes[1].set_title("(b) Horizon Sensitivity on Sealed EV_Horizon")
    axes[1].legend(fontsize=7.5, loc="upper left")

    fig.tight_layout()
    out = FIG_DIR / "fig_v4_1_factorial_controller_vs_cal.png"
    fig.savefig(out, dpi=DPI)
    plt.close(fig)
    return out


def build_fig2_quality_tournament() -> Path:
    df = pd.read_csv(RES_DIR / "quality_tournament_eval.csv")
    df_none = df[(df["calibrator"] == "none") & (df["predictor"] != "[ORACLE: TrueQ_Outcome]")].copy()

    curve_cols = ["suite", "dataset", "fold", "regime", "is_ood", "ood_domain", "split_seed"]
    curves = df_none.groupby(curve_cols + ["predictor"], as_index=False)["pareto_dq_pp_vs_ridge"].mean()
    piv = curves.groupby(["predictor", "is_ood"], as_index=False)["pareto_dq_pp_vs_ridge"].mean()
    order = (
        piv[piv["is_ood"] == 1]
        .sort_values("pareto_dq_pp_vs_ridge", ascending=True)["predictor"]
        .tolist()
    )

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    y = np.arange(len(order))
    h = 0.36
    id_vals = [float(piv[(piv["predictor"] == p) & (piv["is_ood"] == 0)]["pareto_dq_pp_vs_ridge"].iloc[0]) for p in order]
    ood_vals = [float(piv[(piv["predictor"] == p) & (piv["is_ood"] == 1)]["pareto_dq_pp_vs_ridge"].iloc[0]) for p in order]
    axes[0].barh(y - h / 2, id_vals, height=h, label="In-Distribution (6 curves)", color="#4c72b0")
    axes[0].barh(y + h / 2, ood_vals, height=h, label="Zero-Shot LODO (14-15 overlapping)", color="#dd8452")
    axes[0].axvline(0.0, color="black", lw=0.8)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(order, fontsize=8)
    axes[0].set_xlabel("Matched-Spend Pareto Δ vs Ridge-Dense (pp)")
    axes[0].set_title("(a) Train-Only Quality Predictors (ID vs Zero-Shot LODO)")
    axes[0].legend(fontsize=7.5, loc="upper left")

    # Right panel: Calibration impact (none, intercept, platt, isotonic) on 5 core predictors
    core_preds = ["Ridge-Dense", "HistGBR-Reg", "ExtraTreesRegressor", "Pairwise-BTL-Logit", "ExtraTreesClassifier"]
    df_cal = df[df["predictor"].isin(core_preds)].copy()
    cal_order = ["none", "intercept", "platt", "isotonic"]
    cal_curves = df_cal.groupby(curve_cols + ["predictor", "calibrator"], as_index=False)[
        ["pareto_dq_pp_vs_ridge", "ece", "pair_inv_rate"]
    ].mean()
    none_ref = cal_curves[cal_curves["calibrator"] == "none"].set_index(curve_cols + ["predictor"])["pareto_dq_pp_vs_ridge"]
    cal_curves["delta_vs_uncal_pp"] = cal_curves.set_index(curve_cols + ["predictor"])["pareto_dq_pp_vs_ridge"].sub(none_ref).to_numpy()

    id_ece = [float(cal_curves[(cal_curves["calibrator"] == c) & (cal_curves["is_ood"] == 0)]["ece"].mean()) for c in cal_order]
    id_dp = [float(cal_curves[(cal_curves["calibrator"] == c) & (cal_curves["is_ood"] == 0)]["delta_vs_uncal_pp"].mean()) for c in cal_order]
    ood_dp = [float(cal_curves[(cal_curves["calibrator"] == c) & (cal_curves["is_ood"] == 1)]["delta_vs_uncal_pp"].mean()) for c in cal_order]

    xc = np.arange(len(cal_order))
    axes[1].bar(xc - 0.18, id_dp, width=0.35, label="ID Pareto Δ vs Uncalibrated (pp)", color="#4c72b0")
    axes[1].bar(xc + 0.18, ood_dp, width=0.35, label="LODO Pareto Δ vs Uncalibrated (pp)", color="#c44e52")
    axes[1].axhline(0.0, color="black", lw=0.8)
    axes[1].set_xticks(xc)
    axes[1].set_xticklabels([f"{c}\n(ID ECE={e:.3f})" for c, e in zip(cal_order, id_ece)], fontsize=8)
    axes[1].set_ylabel("Pareto Δ vs Uncalibrated (pp)")
    axes[1].set_title("(b) id_val Calibration: Lower ECE, Worse Routing Pareto")
    axes[1].legend(fontsize=7.5, loc="lower left")

    fig.tight_layout()
    out = FIG_DIR / "fig_v4_2_quality_tournament_and_cal.png"
    fig.savefig(out, dpi=DPI)
    plt.close(fig)
    return out


def build_fig3_probe_adaptation() -> Path:
    df = pd.read_csv(RES_DIR / "probe_adaptation_eval.csv")
    df_main = df[(df["row_type"] == "main") & (df["n_prompts"] > 0)].copy()
    ns = sorted(df_main["n_prompts"].unique().tolist())

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.0))
    for method, lbl, col in [
        ("Shrunk", "Shrunk-Residual (k*=5.0)", "#4c72b0"),
        ("Unshrunk", "Unshrunk-Residual (k=0)", "#55a868"),
        ("Direct", "Direct-Probe-Mean", "#dd8452"),
    ]:
        sub = df_main[df_main["method"] == method]
        cl = sub.groupby(["dataset", "ood_domain", "backbone", "n_prompts"], as_index=False)["pareto_diag_pp"].mean()
        vals = [float(cl[cl["n_prompts"] == n]["pareto_diag_pp"].mean()) for n in ns]
        axes[0].plot(ns, vals, marker="o", lw=1.8, label=lbl, color=col)
    axes[0].axhline(0.0, color="black", lw=0.8)
    axes[0].set_xlabel("Labelled Probe Prompts n (x M models)")
    axes[0].set_ylabel("Diagnostic Pareto Δ vs No-Adapt (pp)")
    axes[0].set_title("(a) Few-Shot Probe Diagnostic Gain (Excl. Probe Cost)")
    axes[0].legend(fontsize=7.8)

    # Right panel: Net amortized Pareto (pp) over horizon T by c_ann
    df_econ = df[(df["row_type"] == "econ") & (df["method"] == "Shrunk") & (df["n_prompts"] == 20)].copy()
    Ts = sorted(df_econ["T"].unique().tolist())
    xT = np.arange(len(Ts))
    for c_ann, lbl, col in [
        (0.00, "c_ann = $0.00 (Inf only)", "#4c72b0"),
        (0.01, "c_ann = $0.01 / label", "#dd8452"),
        (0.10, "c_ann = $0.10 / label", "#c44e52"),
    ]:
        sub = df_econ[np.isclose(df_econ["c_ann"], c_ann)]
        vals = []
        for t_val in Ts:
            s_t = sub[sub["T"] == t_val]["usd_saved_per_1k_net_hull"].dropna()
            vals.append(float(s_t.mean()) if len(s_t) > 0 else float("nan"))
        axes[1].plot(xT, vals, marker="s", lw=1.8, label=lbl, color=col)
    axes[1].axhline(0.0, color="black", lw=0.8, ls="--")
    axes[1].set_xticks(xT)
    axes[1].set_xticklabels([f"T={int(t)}" for t in Ts])
    axes[1].set_ylabel("Net Amortized $/1k Saved (Overlapping Folds)")
    axes[1].set_title("(b) Net Probe Economics Amortized Over T (n=20)")
    axes[1].legend(fontsize=7.5)

    fig.tight_layout()
    out = FIG_DIR / "fig_v4_3_probe_economics_and_sampling.png"
    fig.savefig(out, dpi=DPI)
    plt.close(fig)
    return out


def build_fig4_causal_bottleneck() -> Path:
    df = pd.read_csv(RES_DIR / "causal_bottleneck_v4.csv")
    curve_cols = ["dataset", "fold", "regime", "T", "backbone"]
    c_df = _curve_pareto_deltas(df, curve_cols, ref_method="OldPredC_OldQ_OldCtrl")
    lodo_map = df[curve_cols + ["is_lodo"]].drop_duplicates()
    c_df = c_df.merge(lodo_map, on=curve_cols, how="left")

    ordered = [
        ("EWMA_OldQ_OldCtrl", "EWMA | OldCtrl (0.02)"),
        ("EWMA_OldQ_DampedCtrl", "EWMA | Damped (0.005)"),
        ("EWMA_OldQ_HorizonCtrl", "EWMA | Horizon (c=0.08)"),
        ("EWMA_OldQ_Fixed002Ctrl", "EWMA | Fixed (0.002)"),
        ("EWMA_BestTrainQ_TunedCtrl", "EWMA | BestTrainQ (ET)"),
        ("EWMA_Probe20_OldQ_TunedCtrl", "EWMA | Probe20 (diag)"),
        ("TrueC_BestTrainQ_TunedCtrl", "[ORACLE: TrueC] + ET"),
        ("EWMA_EQProxy_TunedCtrl", "[ORACLE: EQ_Proxy]"),
        ("OfflineLP_TrueCQ", "[ORACLE: OfflineLP TrueCQ]"),
    ]
    id_v = [float(c_df[(c_df["method"] == m) & (c_df["is_lodo"] == 0)]["pareto_dq_pp"].mean()) for m, _ in ordered]
    ood_v = [float(c_df[(c_df["method"] == m) & (c_df["is_lodo"] == 1)]["pareto_dq_pp"].mean()) for m, _ in ordered]
    labels = [lbl for _, lbl in ordered]

    fig, ax = plt.subplots(figsize=(10.5, 4.3))
    y = np.arange(len(ordered))
    h = 0.36
    ax.barh(y - h / 2, id_v, height=h, label="ID & A1 Tariffs (36 curves)", color="#4c72b0")
    ax.barh(y + h / 2, ood_v, height=h, label="Zero-Shot LODO (56 curves)", color="#55a868")
    ax.axvline(0.0, color="black", lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.2)
    ax.set_xlabel("Matched-Spend Pareto Δ vs OldPredC + OldQ + OldCtrl (pp)")
    ax.set_title("6-Factor Causal Bottleneck Decomposition (Deployable vs FewShot vs [ORACLE])")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    out = FIG_DIR / "fig_v4_4_causal_bottleneck_decomp.png"
    fig.savefig(out, dpi=DPI)
    plt.close(fig)
    return out


def build_fig5_heavy_tails() -> Path:
    df = pd.read_csv(RES_DIR / "factorial_2x3_eval.csv")
    df_t = df[df["is_tight"] == 1].copy()
    suites = ["EV_Tight_AutoBench_Sealed25", "EV_Tight_AutoBench_NonDev35", "EV_Tight_Frontier", "EV_Tight_R2Bench"]
    suites = [s for s in suites if s in df_t["suite"].unique()]
    methods = [
        "EWMA-PM|pd_base+TrainP99",
        "EWMA-PM|pd_damped+TrainP99",
        "EWMA-PM|horizon_sqrt+TrainP99",
        "EWMA-PM|pd_fixed_tuned+TrainP99",
        "SignRun-EWMA|horizon_sqrt+TrainP99",
    ]
    methods = [m for m in methods if m in df_t["method"].unique()]

    piv = df_t.groupby(["suite", "method"], as_index=False)["max_br"].max().pivot(index="suite", columns="method", values="max_br")
    piv = piv.reindex(suites)[methods]

    fig, ax = plt.subplots(figsize=(10.0, 4.0))
    piv.plot(kind="bar", ax=ax, width=0.78)
    ax.axhline(1.05, color="red", ls="--", lw=1.0, label="1.05x threshold")
    ax.set_ylabel("Worst-Case Budget Ratio (max B/b)")
    ax.set_title("Tight-Budget Heavy-Tail Max Overrun Under TrainP99 (Prop. 5)")
    ax.tick_params(axis="x", rotation=12)
    ax.legend(fontsize=7.2, ncol=2)
    fig.tight_layout()
    out = FIG_DIR / "fig_v4_5_trainp99_heavy_tails.png"
    fig.savefig(out, dpi=DPI)
    plt.close(fig)
    return out


def main() -> None:
    plt.rcParams.update({"font.size": 8.5, "axes.grid": True, "grid.alpha": 0.25})
    outs = [
        build_fig1_factorial_and_horizon(),
        build_fig2_quality_tournament(),
        build_fig3_probe_adaptation(),
        build_fig4_causal_bottleneck(),
        build_fig5_heavy_tails(),
    ]
    for p in outs:
        print(f"[FIG SAVED] {p.relative_to(ROOT)} ({p.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
