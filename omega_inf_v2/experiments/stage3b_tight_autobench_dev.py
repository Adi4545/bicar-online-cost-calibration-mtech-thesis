#!/usr/bin/env python3
"""Stage 3B Tight-Budget Check on AutoBench_Dev25 (bf in {0.03, 0.06, 0.10}).

Strictly uses deterministic 50% train / 25% dev fold (seed=101) of AutoBench-2026-10.
"""
from __future__ import annotations

import os
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.loaders import load_autobench_contextual
from src.features.featurizer import PromptFeaturizer
from src.models.predictors import ExAnteRoutingPredictors
from src.routing.policies import StreamBatch, build_stream, calibrate_static_lambda

from omega_inf_v2.src.calibrators_alt import build_calibrator
from omega_inf_v2.src.predictors_alt import AlternativeCostPredictor
from omega_inf_v2.src.risk_control import ACIQuantileGuard, IdentityRiskGuard, StaticMultRiskGuard, compute_train_p99_guard
from omega_inf_v2.src.router_v2 import run_omega_v2_policy
from omega_inf_v2.src.stats_v2 import budget_tail_summary, matched_spend_pareto_delta

OUT_DIR = ROOT / "omega_inf_v2" / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    t0 = time.perf_counter()
    ds_ab = load_autobench_contextual()
    rng = np.random.default_rng(101)
    perm = rng.permutation(ds_ab.n_samples)
    n_tr = int(round(0.50 * ds_ab.n_samples))
    n_dv = int(round(0.25 * ds_ab.n_samples))
    ab_tr_all = perm[:n_tr]
    ab_tr = ab_tr_all[: int(round(0.8 * len(ab_tr_all)))]
    ab_va = ab_tr_all[int(round(0.8 * len(ab_tr_all))) :]
    ab_dev = perm[n_tr : n_tr + n_dv]

    feat_ab = PromptFeaturizer(max_features=5000, svd_dim=32, ctx_svd_dim=8, random_state=101)
    f_tr = feat_ab.fit_transform_all(ds_ab.prompts[ab_tr])
    f_va = feat_ab.transform_all(ds_ab.prompts[ab_va])
    f_dv = feat_ab.transform_all(ds_ab.prompts[ab_dev])
    pc_a, pq_a = ds_ab.C[ab_tr].mean(axis=0), ds_ab.Q[ab_tr].mean(axis=0)
    c0_a, s0_a = int(np.argmin(pc_a)), int(np.argmax(pq_a))
    M_ab = ds_ab.n_models

    rows: List[Dict[str, object]] = []
    for bb in ("ridge_dense", "hgb"):
        pred = ExAnteRoutingPredictors(backbone=bb, alpha_q=10.0, alpha_c=10.0, n_ensemble=1, random_state=101).fit(
            f_tr, ds_ab.Q[ab_tr], ds_ab.C[ab_tr]
        )
        Qh_va, Ch_va, Ch_tr = pred.predict_quality(f_va), pred.predict_cost(f_va), pred.predict_cost(f_tr)
        Qh_dv, Ch_dv = pred.predict_quality(f_dv), pred.predict_cost(f_dv)
        p99_glob = compute_train_p99_guard(ds_ab.C[ab_tr], Ch_tr, per_model=False)
        p99_pm = compute_train_p99_guard(ds_ab.C[ab_tr], Ch_tr, per_model=True)
        Ch_u05_va, Ch_u05_dv = pred.predict_cost(f_va, ucb_kappa=0.5), pred.predict_cost(f_dv, ucb_kappa=0.5)
        Ch_u10_va, Ch_u10_dv = pred.predict_cost(f_va, ucb_kappa=1.0), pred.predict_cost(f_dv, ucb_kappa=1.0)

        qhgb80_va, qhgb80_dv = Ch_va, Ch_dv
        if bb == "hgb":
            q80_mod = AlternativeCostPredictor("HistGBR-LogQ80", seed=101).fit(f_tr, ds_ab.C[ab_tr])
            qhgb80_va, qhgb80_dv = q80_mod.predict_cost(f_va), q80_mod.predict_cost(f_dv)

        for bf in (0.03, 0.06, 0.10):
            b_a = float(pc_a[c0_a] + bf * (pc_a[s0_a] - pc_a[c0_a]))
            lam0 = calibrate_static_lambda(Qh_va, Ch_va, ds_ab.C[ab_va], b_a, c0_a)
            lam0_u05 = calibrate_static_lambda(Qh_va, Ch_u05_va, ds_ab.C[ab_va], b_a, c0_a)
            lam0_u10 = calibrate_static_lambda(Qh_va, Ch_u10_va, ds_ab.C[ab_va], b_a, c0_a)
            lam0_q80 = calibrate_static_lambda(Qh_va, qhgb80_va, ds_ab.C[ab_va], b_a, c0_a)

            for target_m in ("Deepseek-v4-flash-0731", "Gpt-5.6-luna"):
                m_idx = ds_ab.model_names.index(target_m)
                for seed in range(5):
                    z_a = np.zeros(len(ab_dev))
                    st0 = build_stream(
                        ds_ab.Q[ab_dev], ds_ab.C[ab_dev], Qh_dv, Ch_dv, z_a, np.zeros_like(Qh_dv),
                        ds_ab.Q[ab_dev], ds_ab.C[ab_dev], Qh_dv, Ch_dv, z_a, np.zeros_like(Qh_dv),
                        T=400, pi_ood=0.0, schedule="id_only", seed=seed + 600,
                    )
                    C_cf = st0.C_true.copy()
                    C_cf[133:, m_idx] *= 5.0
                    st_cf = StreamBatch(
                        st0.indices, np.arange(400) >= 133, st0.Q_true, C_cf,
                        st0.Q_hat, st0.C_hat, st0.z_ood, st0.ens_std, "ab_5x_tight", 0.67, st0.seed,
                    )
                    X_a = f_dv["bicar_ctx"][st0.indices]
                    configs = [
                        ("EWMA-PM+NoGuard", "EWMA-PM", lambda: IdentityRiskGuard(M_ab), st_cf, lam0),
                        ("EWMA-PM+TrainP99", "EWMA-PM", lambda: StaticMultRiskGuard(M_ab, p99_glob), st_cf, lam0),
                        ("EWMA-PM+TrainP99-PM", "EWMA-PM", lambda: StaticMultRiskGuard(M_ab, p99_pm), st_cf, lam0),
                        ("EWMA-PM+ACI-Q85", "EWMA-PM", lambda: ACIQuantileGuard(M_ab, tau=0.85, eta_q=0.08), st_cf, lam0),
                        ("EWMA-PM+ACI-Q90", "EWMA-PM", lambda: ACIQuantileGuard(M_ab, tau=0.90, eta_q=0.08), st_cf, lam0),
                        ("EWMA-PM+ACI-Q95", "EWMA-PM", lambda: ACIQuantileGuard(M_ab, tau=0.95, eta_q=0.08), st_cf, lam0),
                        ("BiCaR-Shared+NoGuard", "BiCaR-Shared", lambda: IdentityRiskGuard(M_ab), st_cf, lam0),
                        ("BiCaR-Shared+ACI-Q90", "BiCaR-Shared", lambda: ACIQuantileGuard(M_ab, tau=0.90, eta_q=0.08), st_cf, lam0),
                        ("Static-UCB-K05+EWMA", "EWMA-PM", lambda: IdentityRiskGuard(M_ab), StreamBatch(st0.indices, st_cf.is_ood, st_cf.Q_true, C_cf, st_cf.Q_hat, Ch_u05_dv[st0.indices], st0.z_ood, st0.ens_std, "u05", 0.67, seed), lam0_u05),
                        ("Static-UCB-K10+EWMA", "EWMA-PM", lambda: IdentityRiskGuard(M_ab), StreamBatch(st0.indices, st_cf.is_ood, st_cf.Q_true, C_cf, st_cf.Q_hat, Ch_u10_dv[st0.indices], st0.z_ood, st0.ens_std, "u10", 0.67, seed), lam0_u10),
                    ]
                    if bb == "hgb":
                        configs.append((
                            "HistGBR-Q80+EWMA", "EWMA-PM", lambda: IdentityRiskGuard(M_ab),
                            StreamBatch(st0.indices, st_cf.is_ood, st_cf.Q_true, C_cf, st_cf.Q_hat, qhgb80_dv[st0.indices], st0.z_ood, st0.ens_std, "q80", 0.67, seed), lam0_q80,
                        ))
                    for label, cal_n, g_fn, st_u, l0 in configs:
                        res = run_omega_v2_policy(
                            st_u, X_a, b_a, c0_a, pc_a, l0,
                            calibrator=build_calibrator(cal_n, M_ab, p_dim=X_a.shape[1] + 1),
                            risk_guard=g_fn(), eta=0.02,
                        )
                        rows.append({
                            "backbone": bb,
                            "budget_frac": bf,
                            "target_b": b_a,
                            "target_m": target_m,
                            "method": label,
                            "seed": seed,
                            "mean_quality": float(res["mean_quality"]),
                            "post_quality": float(np.asarray(res["q_real"])[133:].mean()),
                            "budget_ratio": float(res["budget_ratio"]),
                            "hard_cap_fallback_rate": float(res["hard_cap_fallback_rate"]),
                        })

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "dev_stage3b_tight_tails.csv", index=False)
    print(f"[STAGE 3B TIGHT] Saved {len(df)} rows in {time.perf_counter() - t0:.1f}s")

    summary = []
    for (bb, m), g in df.groupby(["backbone", "method"], sort=False):
        ts = budget_tail_summary(g["budget_ratio"].to_numpy())
        ref_n = "BiCaR-Shared+NoGuard" if "BiCaR" in m else "EWMA-PM+NoGuard"
        ref_g = df[(df["backbone"] == bb) & (df["method"] == ref_n)]
        pareto_pp = np.nan
        if len(ref_g) > 0 and m != ref_n:
            c_c = g.groupby("budget_frac")[["budget_ratio", "mean_quality"]].mean()
            r_c = ref_g.groupby("budget_frac")[["budget_ratio", "mean_quality"]].mean()
            d_p = matched_spend_pareto_delta(
                c_c["budget_ratio"].to_numpy(), c_c["mean_quality"].to_numpy(),
                r_c["budget_ratio"].to_numpy(), r_c["mean_quality"].to_numpy(),
            )
            pareto_pp = d_p * 100.0 if np.isfinite(d_p) else np.nan
        summary.append({
            "bb": bb,
            "method": m,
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
    print(pd.DataFrame(summary).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
