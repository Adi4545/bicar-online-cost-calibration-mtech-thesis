#!/usr/bin/env python3
"""Confirmatory Ablation, Robustness, Failure-Boundary (H5) & Computational Efficiency Suite for BiCaR.

Executes frozen Protocol Suite 5 + 10-domain heterogeneity diagnostic + Apple M1 CPU efficiency benchmark:
  - Suite A: Architectural ablations (none, shared, per_model, hier, unbounded_rls) + honest negative
             baselines (OSPR flat-prior OOD quality shrinkage, Upper-Convex-Hull portfolio pruning).
  - Suite B: Sensitivity & robustness sweeps:
             (B1) pi_ood in [0.0, 0.20, 0.40, 0.60]
             (B2) eta bang-bang Jensen oscillation curve [0.005, 0.02, 0.08, 0.25] (Theorem 2b)
             (B3) BiCaR regularization & forgetting grid (reg_sh, reg_m, gamma_m)
             (B4) Ex-ante predictor backbones (ridge_dense, hgb, mlp)
             (B5) SPROUT portfolio with vs without openai-o3-mini (14 vs 13 models)
  - Suite C: Full 10-domain cost-shift heterogeneity & failure-boundary diagnostic (H5).
  - Suite D: Per-query latency (ms), throughput (q/s), and peak RSS memory (MB) on local CPU.
"""
from __future__ import annotations

import json
import resource
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.loaders import RoutingDataset, load_routerbench, load_sprout_o3mini, make_lodo_splits
from src.features.featurizer import PromptFeaturizer
from src.models.ood import CosineKNNOOD
from src.models.predictors import ExAnteRoutingPredictors
from src.routing.bicar import run_bicar_policy
from src.routing.policies import StreamBatch, build_stream, calibrate_static_lambda, run_online_policy


def upper_convex_hull_models(costs: np.ndarray, quals: np.ndarray) -> List[int]:
    """Compute global Upper-Convex-Hull (Pareto + convex frontier) model indices from training means."""
    order = np.argsort(costs)
    pts = [(float(costs[i]), float(quals[i]), int(i)) for i in order]
    # Monotone non-decreasing quality envelope first
    pareto = []
    best_q = -1.0
    for c, q, idx in pts:
        if q > best_q + 1e-12:
            pareto.append((c, q, idx))
            best_q = q
    hull: List[Tuple[float, float, int]] = []
    for p in pareto:
        while len(hull) >= 2:
            x1, y1, _ = hull[-2]
            x2, y2, _ = hull[-1]
            x3, y3, _ = p
            # Cross product >= 0 means middle point is below/on chord -> remove
            if (x2 - x1) * (y3 - y1) - (y2 - y1) * (x3 - x1) >= 0:
                hull.pop()
            else:
                break
        hull.append(p)
    return [idx for _, _, idx in hull]


def prepare_lodo_fold(
    ds: RoutingDataset,
    ood_domain: str,
    backbone: str = "ridge_dense",
    split_seed: int = 101,
    compute_ood: bool = False,
) -> Dict[str, object]:
    """Strictly leakage-free LODO fold preparation matching frozen experimental_protocol.json."""
    splits = make_lodo_splits(ds, ood_domain=ood_domain, seed=split_seed, train_frac=0.60, val_frac=0.20)
    tr, va, te_id, te_oo = splits["id_train"], splits["id_val"], splits["id_test"], splits["ood_test"]

    feat = PromptFeaturizer(max_features=10000, svd_dim=48, ctx_svd_dim=8, ngram_range=(1, 2), random_state=split_seed)
    f_tr = feat.fit_transform_all(ds.prompts[tr])
    f_va = feat.transform_all(ds.prompts[va])
    f_id = feat.transform_all(ds.prompts[te_id])
    f_oo = feat.transform_all(ds.prompts[te_oo])

    pred = ExAnteRoutingPredictors(backbone=backbone, alpha_q=10.0, alpha_c=10.0, n_ensemble=3, random_state=split_seed)
    pred.fit(f_tr, ds.Q[tr], ds.C[tr])

    qh_va, ch_va = pred.predict_quality(f_va), pred.predict_cost(f_va)
    qh_id, ch_id = pred.predict_quality(f_id), pred.predict_cost(f_id)
    qh_oo, ch_oo = pred.predict_quality(f_oo), pred.predict_cost(f_oo)

    if compute_ood:
        ood_det = CosineKNNOOD(k=15).fit(f_tr, f_va)
        z_id = ood_det.excess_above_q90_z(f_id)
        z_oo = ood_det.excess_above_q90_z(f_oo)
    else:
        z_id = np.zeros(len(te_id), dtype=np.float64)
        z_oo = np.zeros(len(te_oo), dtype=np.float64)

    prior_q = ds.Q[tr].mean(axis=0)
    prior_c = ds.C[tr].mean(axis=0)
    c0 = int(np.argmin(prior_c))
    s0 = int(np.argmax(prior_q))
    return {
        "dataset": ds.name,
        "ood_domain": ood_domain,
        "backbone": backbone,
        "model_names": list(ds.model_names),
        "c0": c0,
        "s0": s0,
        "prior_q": prior_q,
        "prior_c": prior_c,
        "Q_va": ds.Q[va],
        "C_va": ds.C[va],
        "Qh_va": qh_va,
        "Ch_va": ch_va,
        "Q_id": ds.Q[te_id],
        "C_id": ds.C[te_id],
        "Qh_id": qh_id,
        "Ch_id": ch_id,
        "Xctx_id": f_id["bicar_ctx"],
        "z_id": z_id,
        "Q_oo": ds.Q[te_oo],
        "C_oo": ds.C[te_oo],
        "Qh_oo": qh_oo,
        "Ch_oo": ch_oo,
        "Xctx_oo": f_oo["bicar_ctx"],
        "z_oo": z_oo,
    }


def make_stream_with_ctx(
    fold: Dict[str, object],
    T: int = 1500,
    pi_ood: float = 0.40,
    schedule: str = "mixed_uniform",
    seed: int = 0,
) -> Tuple[StreamBatch, np.ndarray]:
    st = build_stream(
        fold["Q_id"], fold["C_id"], fold["Qh_id"], fold["Ch_id"],
        fold["z_id"], np.zeros_like(fold["Q_id"]),
        fold["Q_oo"], fold["C_oo"], fold["Qh_oo"], fold["Ch_oo"],
        fold["z_oo"], np.zeros_like(fold["Q_oo"]),
        T=T, pi_ood=pi_ood, schedule=schedule, seed=seed,
    )
    X_ctx = np.empty((T, fold["Xctx_id"].shape[1]), dtype=np.float64)
    ip = np.where(~st.is_ood)[0]
    op = np.where(st.is_ood)[0]
    X_ctx[ip] = fold["Xctx_id"][st.indices[ip]]
    if len(op) > 0:
        X_ctx[op] = fold["Xctx_oo"][st.indices[op]]
    return st, X_ctx


def target_budget_from_frac(fold: Dict[str, object], b_frac: float) -> float:
    pc = fold["prior_c"]
    return float(pc[fold["c0"]] + b_frac * (pc[fold["s0"]] - pc[fold["c0"]]))


def main() -> None:
    t_start = time.perf_counter()
    print("=== BiCaR Ablations, Robustness, H5 Failure-Boundary & Efficiency Suite ===")

    sp = load_sprout_o3mini()
    rb0 = load_routerbench("0shot")
    print(f"Loaded SPROUT ({sp.n_samples} rows, {sp.n_models} models) and RouterBench-0shot ({rb0.n_samples} rows, {rb0.n_models} models)")

    sp_domains = ["RAGBench", "MMLU-Pro", "GPQA", "MuSR", "MATH"]
    rb_domains = ["MBPP", "Chinese-Eval", "GSM8K", "Enterprise-NLP", "MMLU"]

    # Cache all 10 LODO folds (with CosineKNNOOD enabled on key ablation domains)
    ablation_doms = {"MBPP", "Chinese-Eval", "RAGBench", "MMLU-Pro", "GPQA"}
    folds: Dict[Tuple[str, str], Dict[str, object]] = {}
    for ds, doms in [(rb0, rb_domains), (sp, sp_domains)]:
        for dom in doms:
            t0 = time.perf_counter()
            folds[(ds.name, dom)] = prepare_lodo_fold(
                ds, dom, backbone="ridge_dense", split_seed=101, compute_ood=(dom in ablation_doms)
            )
            print(f"  Prepared {ds.name}:{dom:14s} in {time.perf_counter() - t0:.1f}s")

    out: Dict[str, object] = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S+05:30"),
        "evidence_status": "OBSERVED",
    }

    # =========================================================================
    # SUITE A: Architectural Ablations & Honest Negative Baselines (OSPR, Hull)
    # =========================================================================
    print("\n--- Suite A: Architectural Ablations & Honest Negative Findings ---")
    suite_a = {}
    a_targets = [
        ("RouterBench-0shot", "MBPP"),
        ("RouterBench-0shot", "Chinese-Eval"),
        ("SPROUT-o3mini", "RAGBench"),
        ("SPROUT-o3mini", "MMLU-Pro"),
        ("SPROUT-o3mini", "GPQA"),
    ]
    for ds_name, dom in a_targets:
        fold = folds[(ds_name, dom)]
        b = target_budget_from_frac(fold, 0.20)
        lam0 = calibrate_static_lambda(fold["Qh_va"], fold["Ch_va"], fold["C_va"], b, fold["c0"])
        hull_idx = upper_convex_hull_models(fold["prior_c"], fold["prior_q"])
        # Calibrate static lambda on hull-pruned subset too
        c0_hull = int(np.argmin(fold["prior_c"][hull_idx]))
        s0_hull = int(np.argmax(fold["prior_q"][hull_idx]))
        lam0_hull = calibrate_static_lambda(
            fold["Qh_va"][:, hull_idx], fold["Ch_va"][:, hull_idx], fold["C_va"][:, hull_idx], b, c0_hull
        )

        rec: Dict[str, List[Dict[str, float]]] = {
            k: [] for k in ["PD-Base", "BiCaR-Shared", "BiCaR-PerModel", "BiCaR-Hier", "BiCaR-UnboundedRLS", "OSPR-PriorShrink", "Hull-Pruned-PD", "TrueC-PD"]
        }
        for seed in range(10):
            st, X_ctx = make_stream_with_ctx(fold, T=1500, pi_ood=0.40, schedule="mixed_uniform", seed=seed)
            for name, mode in [
                ("PD-Base", "none"),
                ("BiCaR-Shared", "shared"),
                ("BiCaR-PerModel", "per_model"),
                ("BiCaR-Hier", "hier"),
                ("BiCaR-UnboundedRLS", "unbounded_rls"),
            ]:
                r = run_bicar_policy(st, X_ctx, b, fold["c0"], fold["prior_c"], lam0, pacer="pd_base", eta=0.02, mode=mode)
                rec[name].append({
                    "q": r["mean_quality"], "id_q": r["id_quality"], "oo_q": r["ood_quality"],
                    "br": r["budget_ratio"], "log_mae_cal": r["log_cost_mae_cal_post_warmup"],
                    "log_mae_raw": r["log_cost_mae_raw_post_warmup"], "max_w_norm": r["max_w_sh_norm"],
                })
            r_ospr = run_online_policy(
                st, b, fold["c0"], fold["s0"], fold["prior_q"], fold["prior_c"], lam0,
                policy_type="pd_base", eta=0.02, shrink_mode="smooth_dist", tau=1.5, shrink_target="prior_mean",
            )
            rec["OSPR-PriorShrink"].append({"q": r_ospr["mean_quality"], "id_q": r_ospr["id_quality"], "oo_q": r_ospr["ood_quality"], "br": r_ospr["budget_ratio"]})

            # Hull-pruned portfolio baseline (global Upper Convex Hull of ID_train)
            st_hull = StreamBatch(
                st.indices, st.is_ood,
                st.Q_true[:, hull_idx], st.C_true[:, hull_idx],
                st.Q_hat[:, hull_idx], st.C_hat[:, hull_idx],
                st.z_ood, st.ens_std[:, hull_idx], st.schedule, st.pi_ood, st.seed,
            )
            r_hull = run_online_policy(
                st_hull, b, c0_hull, s0_hull, fold["prior_q"][hull_idx], fold["prior_c"][hull_idx], lam0_hull,
                policy_type="pd_base", eta=0.02,
            )
            rec["Hull-Pruned-PD"].append({"q": r_hull["mean_quality"], "id_q": r_hull["id_quality"], "oo_q": r_hull["ood_quality"], "br": r_hull["budget_ratio"]})

            r_tc = run_online_policy(
                st, b, fold["c0"], fold["s0"], fold["prior_q"], fold["prior_c"], lam0,
                policy_type="pd_base", eta=0.02, use_realized_cost_leakage=True,
            )
            rec["TrueC-PD"].append({"q": r_tc["mean_quality"], "id_q": r_tc["id_quality"], "oo_q": r_tc["ood_quality"], "br": r_tc["budget_ratio"]})

        summary_dom = {"hull_n_models": len(hull_idx), "full_n_models": len(fold["model_names"]), "methods": {}}
        for mname, rows in rec.items():
            summary_dom["methods"][mname] = {
                k: float(np.mean([r[k] for r in rows])) for k in rows[0].keys()
            }
            summary_dom["methods"][mname]["q_std"] = float(np.std([r["q"] for r in rows], ddof=1))
        suite_a[f"{ds_name}:{dom}"] = summary_dom
        pm = summary_dom["methods"]
        print(
            f"  {dom:12s} | PD={pm['PD-Base']['q']:.4f} Sh={pm['BiCaR-Shared']['q']:.4f} "
            f"PM={pm['BiCaR-PerModel']['q']:.4f} Hier={pm['BiCaR-Hier']['q']:.4f} "
            f"UnbRLS={pm['BiCaR-UnboundedRLS']['q']:.4f}(||w||={pm['BiCaR-UnboundedRLS']['max_w_norm']:.1f}) "
            f"OSPR={pm['OSPR-PriorShrink']['q']:.4f} Hull({len(hull_idx)})={pm['Hull-Pruned-PD']['q']:.4f} TrueC={pm['TrueC-PD']['q']:.4f}"
        )

    # Also add Suite A ablation on 5x single-model API price shock (SPROUT gpt-4o-mini)
    fold_ps = folds[("SPROUT-o3mini", "RAGBench")]
    m_target = fold_ps["model_names"].index("openai-gpt-4o-mini")
    b_ps = target_budget_from_frac(fold_ps, 0.15)
    lam0_ps = calibrate_static_lambda(fold_ps["Qh_va"], fold_ps["Ch_va"], fold_ps["C_va"], b_ps, fold_ps["c0"])
    rec_ps: Dict[str, List[Dict[str, float]]] = {k: [] for k in ["PD-Base", "BiCaR-Shared", "BiCaR-PerModel", "BiCaR-Hier", "BiCaR-UnboundedRLS", "TrueC-PD"]}
    for seed in range(10):
        st, X_ctx = make_stream_with_ctx(fold_ps, T=1500, pi_ood=0.0, schedule="id_only", seed=seed + 500)
        C_shk = st.C_true.copy()
        C_shk[500:, m_target] *= 5.0
        is_shk = np.zeros(1500, dtype=bool); is_shk[500:] = True
        st_ps = StreamBatch(st.indices, is_shk, st.Q_true, C_shk, st.Q_hat, st.C_hat, st.z_ood, st.ens_std, "price_shock_5x", 0.667, seed + 500)
        for name, mode in [("PD-Base", "none"), ("BiCaR-Shared", "shared"), ("BiCaR-PerModel", "per_model"), ("BiCaR-Hier", "hier"), ("BiCaR-UnboundedRLS", "unbounded_rls")]:
            r = run_bicar_policy(st_ps, X_ctx, b_ps, fold_ps["c0"], fold_ps["prior_c"], lam0_ps, pacer="pd_base", eta=0.02, mode=mode)
            rec_ps[name].append({"q": r["mean_quality"], "post_q": r["ood_quality"], "br": r["budget_ratio"], "max_w_norm": r["max_w_sh_norm"]})
        r_tc = run_online_policy(st_ps, b_ps, fold_ps["c0"], fold_ps["s0"], fold_ps["prior_q"], fold_ps["prior_c"], lam0_ps, policy_type="pd_base", eta=0.02, use_realized_cost_leakage=True)
        rec_ps["TrueC-PD"].append({"q": r_tc["mean_quality"], "post_q": r_tc["ood_quality"], "br": r_tc["budget_ratio"]})
    suite_a["SPROUT-PriceShock-5x-gpt4omini"] = {
        "methods": {m: {k: float(np.mean([r[k] for r in rows])) for k in rows[0].keys()} for m, rows in rec_ps.items()}
    }
    pm = suite_a["SPROUT-PriceShock-5x-gpt4omini"]["methods"]
    print(
        f"  5x-PriceShock| PD={pm['PD-Base']['q']:.4f}(post:{pm['PD-Base']['post_q']:.4f}) "
        f"Sh={pm['BiCaR-Shared']['q']:.4f} PM={pm['BiCaR-PerModel']['q']:.4f} "
        f"Hier={pm['BiCaR-Hier']['q']:.4f}(post:{pm['BiCaR-Hier']['post_q']:.4f}) "
        f"UnbRLS={pm['BiCaR-UnboundedRLS']['q']:.4f} TrueC={pm['TrueC-PD']['q']:.4f}"
    )
    out["suite_a_ablations"] = suite_a

    # =========================================================================
    # SUITE B1: pi_ood Sensitivity Sweep
    # =========================================================================
    print("\n--- Suite B1: pi_ood Sweep ---")
    suite_b1 = {}
    for ds_name, dom in [("RouterBench-0shot", "MBPP"), ("SPROUT-o3mini", "RAGBench")]:
        fold = folds[(ds_name, dom)]
        b = target_budget_from_frac(fold, 0.20)
        lam0 = calibrate_static_lambda(fold["Qh_va"], fold["Ch_va"], fold["C_va"], b, fold["c0"])
        res_pi = {}
        for pi in [0.0, 0.20, 0.40, 0.60]:
            sched = "id_only" if pi == 0.0 else "mixed_uniform"
            q_st, q_pd, q_bc, q_tc, fb_st = [], [], [], [], []
            for seed in range(10):
                st, X_ctx = make_stream_with_ctx(fold, T=1500, pi_ood=pi, schedule=sched, seed=seed)
                r_st = run_online_policy(st, b, fold["c0"], fold["s0"], fold["prior_q"], fold["prior_c"], lam0, policy_type="static")
                r_pd = run_bicar_policy(st, X_ctx, b, fold["c0"], fold["prior_c"], lam0, pacer="pd_base", eta=0.02, mode="none")
                r_bc = run_bicar_policy(st, X_ctx, b, fold["c0"], fold["prior_c"], lam0, pacer="pd_base", eta=0.02, mode="hier")
                r_tc = run_online_policy(st, b, fold["c0"], fold["s0"], fold["prior_q"], fold["prior_c"], lam0, policy_type="pd_base", eta=0.02, use_realized_cost_leakage=True)
                q_st.append(r_st["mean_quality"]); fb_st.append(r_st["hard_cap_fallback_rate"])
                q_pd.append(r_pd["mean_quality"]); q_bc.append(r_bc["mean_quality"]); q_tc.append(r_tc["mean_quality"])
            res_pi[str(pi)] = {
                "Static": float(np.mean(q_st)), "Static_fb": float(np.mean(fb_st)),
                "PD-Base": float(np.mean(q_pd)), "BiCaR-Hier": float(np.mean(q_bc)),
                "TrueC-PD": float(np.mean(q_tc)), "delta_bicar_vs_pd": float(np.mean(q_bc) - np.mean(q_pd)),
            }
            print(f"  {dom:10s} pi={pi:.2f} | Static={res_pi[str(pi)]['Static']:.4f} PD={res_pi[str(pi)]['PD-Base']:.4f} BiCaR={res_pi[str(pi)]['BiCaR-Hier']:.4f} (d={res_pi[str(pi)]['delta_bicar_vs_pd']:+.4f})")
        suite_b1[f"{ds_name}:{dom}"] = res_pi
    out["suite_b1_pi_ood_sweep"] = suite_b1

    # =========================================================================
    # SUITE B2: Theorem 2b Heavy-Tailed Dual Step-Size (eta) Bang-Bang Curve
    # =========================================================================
    print("\n--- Suite B2: Theorem 2b Heavy-Tailed eta Bang-Bang Sweep ---")
    suite_b2 = {}
    for ds_name, dom in [("SPROUT-o3mini", "RAGBench"), ("SPROUT-o3mini", "MMLU-Pro"), ("RouterBench-0shot", "MBPP")]:
        fold = folds[(ds_name, dom)]
        b = target_budget_from_frac(fold, 0.20)
        lam0 = calibrate_static_lambda(fold["Qh_va"], fold["Ch_va"], fold["C_va"], b, fold["c0"])
        res_eta = {}
        for eta in [0.005, 0.02, 0.08, 0.25]:
            q_pd, q_bc, lam_std_pd, br_pd = [], [], [], []
            for seed in range(10):
                st, X_ctx = make_stream_with_ctx(fold, T=1500, pi_ood=0.40, schedule="mixed_uniform", seed=seed)
                r_pd = run_bicar_policy(st, X_ctx, b, fold["c0"], fold["prior_c"], lam0, pacer="pd_base", eta=eta, mode="none")
                r_bc = run_bicar_policy(st, X_ctx, b, fold["c0"], fold["prior_c"], lam0, pacer="pd_base", eta=eta, mode="hier")
                q_pd.append(r_pd["mean_quality"]); q_bc.append(r_bc["mean_quality"])
                lam_std_pd.append(float(np.std(r_pd["lam_trace"]))); br_pd.append(r_pd["budget_ratio"])
            res_eta[str(eta)] = {
                "PD-Base": float(np.mean(q_pd)), "BiCaR-Hier": float(np.mean(q_bc)),
                "delta": float(np.mean(q_bc) - np.mean(q_pd)),
                "PD_lambda_std": float(np.mean(lam_std_pd)), "PD_budget_ratio": float(np.mean(br_pd)),
            }
            print(f"  {dom:10s} eta={eta:.3f} | PD={res_eta[str(eta)]['PD-Base']:.4f} (lam_sd={res_eta[str(eta)]['PD_lambda_std']:.1f}) BiCaR={res_eta[str(eta)]['BiCaR-Hier']:.4f}")
        suite_b2[f"{ds_name}:{dom}"] = res_eta
    out["suite_b2_eta_bangbang"] = suite_b2

    # =========================================================================
    # SUITE B3: BiCaR Hyperparameter Stability Grid (reg_sh, reg_m, gamma_m)
    # =========================================================================
    print("\n--- Suite B3: BiCaR Hyperparameter Stability Grid ---")
    suite_b3 = {}
    for ds_name, dom in [("RouterBench-0shot", "MBPP"), ("SPROUT-o3mini", "RAGBench")]:
        fold = folds[(ds_name, dom)]
        b = target_budget_from_frac(fold, 0.20)
        lam0 = calibrate_static_lambda(fold["Qh_va"], fold["Ch_va"], fold["C_va"], b, fold["c0"])
        grid_res = []
        pd_ref = float(np.mean([
            run_bicar_policy(*make_stream_with_ctx(fold, T=1500, pi_ood=0.40, schedule="mixed_uniform", seed=s), b, fold["c0"], fold["prior_c"], lam0, mode="none")["mean_quality"]
            for s in range(5)
        ]))
        for reg_sh in [10.0, 30.0, 60.0]:
            for reg_m in [5.0, 15.0, 30.0]:
                for gamma_m in [0.97, 0.985, 0.995]:
                    qs = []
                    for s in range(5):
                        st, X_ctx = make_stream_with_ctx(fold, T=1500, pi_ood=0.40, schedule="mixed_uniform", seed=s)
                        r = run_bicar_policy(st, X_ctx, b, fold["c0"], fold["prior_c"], lam0, mode="hier", reg_sh=reg_sh, reg_m=reg_m, gamma_m=gamma_m)
                        qs.append(r["mean_quality"])
                    grid_res.append({
                        "reg_sh": reg_sh, "reg_m": reg_m, "gamma_m": gamma_m,
                        "mean_quality": float(np.mean(qs)), "delta_vs_pd": float(np.mean(qs) - pd_ref),
                    })
        deltas = [g["delta_vs_pd"] for g in grid_res]
        suite_b3[f"{ds_name}:{dom}"] = {
            "pd_ref": pd_ref,
            "min_delta": float(min(deltas)), "median_delta": float(np.median(deltas)), "max_delta": float(max(deltas)),
            "frac_positive": float(np.mean([d > 0 for d in deltas])),
            "grid": grid_res,
        }
        print(f"  {dom:10s} | 27-point grid delta vs PD: min={min(deltas):+.4f}, med={np.median(deltas):+.4f}, max={max(deltas):+.4f} ({np.mean([d>0 for d in deltas])*100:.0f}% positive)")
    out["suite_b3_hyperparam_grid"] = suite_b3

    # =========================================================================
    # SUITE B4: Predictor Backbone Robustness (ridge_dense, hgb, mlp)
    # =========================================================================
    print("\n--- Suite B4: Predictor Backbone Robustness (Ridge, HistGBR, MLP) ---")
    suite_b4 = {}
    for ds, dom in [(rb0, "MBPP"), (sp, "RAGBench")]:
        res_bb = {}
        for bb in ["ridge_dense", "hgb", "mlp"]:
            t0 = time.perf_counter()
            fold_bb = folds[(ds.name, dom)] if bb == "ridge_dense" else prepare_lodo_fold(ds, dom, backbone=bb, split_seed=101)
            b = target_budget_from_frac(fold_bb, 0.20)
            lam0 = calibrate_static_lambda(fold_bb["Qh_va"], fold_bb["Ch_va"], fold_bb["C_va"], b, fold_bb["c0"])
            q_pd, q_bc, q_tc, mae_r, mae_c = [], [], [], [], []
            for seed in range(10):
                st, X_ctx = make_stream_with_ctx(fold_bb, T=1500, pi_ood=0.40, schedule="mixed_uniform", seed=seed)
                r_pd = run_bicar_policy(st, X_ctx, b, fold_bb["c0"], fold_bb["prior_c"], lam0, mode="none")
                r_bc = run_bicar_policy(st, X_ctx, b, fold_bb["c0"], fold_bb["prior_c"], lam0, mode="hier")
                r_tc = run_online_policy(st, b, fold_bb["c0"], fold_bb["s0"], fold_bb["prior_q"], fold_bb["prior_c"], lam0, policy_type="pd_base", eta=0.02, use_realized_cost_leakage=True)
                q_pd.append(r_pd["mean_quality"]); q_bc.append(r_bc["mean_quality"]); q_tc.append(r_tc["mean_quality"])
                mae_r.append(r_bc["log_cost_mae_raw_post_warmup"]); mae_c.append(r_bc["log_cost_mae_cal_post_warmup"])
            res_bb[bb] = {
                "PD-Base": float(np.mean(q_pd)), "BiCaR-Hier": float(np.mean(q_bc)), "TrueC-PD": float(np.mean(q_tc)),
                "delta": float(np.mean(q_bc) - np.mean(q_pd)),
                "log_mae_raw": float(np.mean(mae_r)), "log_mae_cal": float(np.mean(mae_c)),
                "fit_sec": float(time.perf_counter() - t0),
            }
            print(f"  {dom:10s} {bb:11s} | PD={res_bb[bb]['PD-Base']:.4f} BiCaR={res_bb[bb]['BiCaR-Hier']:.4f} (d={res_bb[bb]['delta']:+.4f}) MAE:{res_bb[bb]['log_mae_raw']:.2f}->{res_bb[bb]['log_mae_cal']:.2f} ({res_bb[bb]['fit_sec']:.1f}s)")
        suite_b4[f"{ds.name}:{dom}"] = res_bb
    out["suite_b4_backbones"] = suite_b4

    # =========================================================================
    # SUITE B5: Portfolio Ablation (SPROUT With vs Without openai-o3-mini)
    # =========================================================================
    print("\n--- Suite B5: SPROUT Portfolio Ablation (With vs Without openai-o3-mini) ---")
    sp_no_o3 = load_sprout_o3mini(exclude_models=["openai-o3-mini"])
    suite_b5 = {}
    for dom in ["RAGBench", "MMLU-Pro", "GPQA"]:
        f_with = folds[("SPROUT-o3mini", dom)]
        f_without = prepare_lodo_fold(sp_no_o3, dom, backbone="ridge_dense", split_seed=101)
        res_port = {}
        for label, fld in [("with_o3mini_14m", f_with), ("without_o3mini_13m", f_without)]:
            b = target_budget_from_frac(fld, 0.20)
            lam0 = calibrate_static_lambda(fld["Qh_va"], fld["Ch_va"], fld["C_va"], b, fld["c0"])
            q_pd, q_bc, q_tc = [], [], []
            for seed in range(10):
                st, X_ctx = make_stream_with_ctx(fld, T=1500, pi_ood=0.40, schedule="mixed_uniform", seed=seed)
                q_pd.append(run_bicar_policy(st, X_ctx, b, fld["c0"], fld["prior_c"], lam0, mode="none")["mean_quality"])
                q_bc.append(run_bicar_policy(st, X_ctx, b, fld["c0"], fld["prior_c"], lam0, mode="hier")["mean_quality"])
                q_tc.append(run_online_policy(st, b, fld["c0"], fld["s0"], fld["prior_q"], fld["prior_c"], lam0, policy_type="pd_base", eta=0.02, use_realized_cost_leakage=True)["mean_quality"])
            res_port[label] = {
                "PD-Base": float(np.mean(q_pd)), "BiCaR-Hier": float(np.mean(q_bc)), "TrueC-PD": float(np.mean(q_tc)),
                "delta": float(np.mean(q_bc) - np.mean(q_pd)),
            }
        suite_b5[dom] = res_port
        print(
            f"  {dom:10s} | 14m(o3): d={res_port['with_o3mini_14m']['delta']:+.4f} "
            f"| 13m(no-o3): d={res_port['without_o3mini_13m']['delta']:+.4f}"
        )
    out["suite_b5_o3mini_ablation"] = suite_b5

    # =========================================================================
    # SUITE C: Full 10-Domain Heterogeneity & H5 Failure-Boundary Diagnostic
    # =========================================================================
    print("\n--- Suite C: 10-Domain Cost-Shift Heterogeneity & H5 Boundary Diagnostic ---")
    suite_c = []
    for ds_name, doms in [("RouterBench-0shot", rb_domains), ("SPROUT-o3mini", sp_domains)]:
        for dom in doms:
            fold = folds[(ds_name, dom)]
            # Realized-to-predicted cost multiplier per model on OOD_test vs ID_test
            rho_oo_med = np.median(fold["C_oo"] / np.maximum(fold["Ch_oo"], 1e-8), axis=0)
            rho_id_med = np.median(fold["C_id"] / np.maximum(fold["Ch_id"], 1e-8), axis=0)
            log_rho_oo = np.log(np.maximum(fold["C_oo"], 1e-8) / np.maximum(fold["Ch_oo"], 1e-8))
            b = target_budget_from_frac(fold, 0.20)
            lam0 = calibrate_static_lambda(fold["Qh_va"], fold["Ch_va"], fold["C_va"], b, fold["c0"])
            q_pd, q_bc, q_tc, id_pd, id_bc, mae_r, mae_c = [], [], [], [], [], [], []
            for seed in range(10):
                st, X_ctx = make_stream_with_ctx(fold, T=1500, pi_ood=0.40, schedule="mixed_uniform", seed=seed)
                rp = run_bicar_policy(st, X_ctx, b, fold["c0"], fold["prior_c"], lam0, mode="none")
                rb = run_bicar_policy(st, X_ctx, b, fold["c0"], fold["prior_c"], lam0, mode="hier")
                rt = run_online_policy(st, b, fold["c0"], fold["s0"], fold["prior_q"], fold["prior_c"], lam0, policy_type="pd_base", eta=0.02, use_realized_cost_leakage=True)
                q_pd.append(rp["mean_quality"]); q_bc.append(rb["mean_quality"]); q_tc.append(rt["mean_quality"])
                id_pd.append(rp["id_quality"]); id_bc.append(rb["id_quality"])
                mae_r.append(rb["log_cost_mae_raw_post_warmup"]); mae_c.append(rb["log_cost_mae_cal_post_warmup"])
            mr, mc = float(np.mean(mae_r)), float(np.mean(mae_c))
            entry = {
                "dataset": ds_name,
                "domain": dom,
                "n_ood_test": int(len(fold["Q_oo"])),
                "rho_ood_min": float(rho_oo_med.min()),
                "rho_ood_median": float(np.median(rho_oo_med)),
                "rho_ood_max": float(rho_oo_med.max()),
                "inter_model_rho_ratio": float(rho_oo_med.max() / max(rho_oo_med.min(), 1e-6)),
                "ood_log_rho_abs_mean": float(np.mean(np.abs(log_rho_oo))),
                "ood_log_rho_within_model_std": float(np.mean(np.std(log_rho_oo, axis=0))),
                "id_rho_median": float(np.median(rho_id_med)),
                "log_mae_raw": mr,
                "log_mae_cal": mc,
                "log_mae_reduction_abs": mr - mc,
                "log_mae_reduction_pct": float((mr - mc) / max(mr, 1e-9) * 100.0),
                "pd_quality": float(np.mean(q_pd)),
                "bicar_quality": float(np.mean(q_bc)),
                "truec_quality": float(np.mean(q_tc)),
                "delta_q": float(np.mean(q_bc) - np.mean(q_pd)),
                "delta_id_q": float(np.mean(id_bc) - np.mean(id_pd)),
                "gap_to_truec": float(np.mean(q_tc) - np.mean(q_pd)),
            }
            suite_c.append(entry)
            print(
                f"  {ds_name[:6]}:{dom:14s} | rho=[{entry['rho_ood_min']:.2f}x..{entry['rho_ood_max']:.2f}x] "
                f"MAE:{mr:.2f}->{mc:.2f} (-{entry['log_mae_reduction_pct']:4.1f}%) | dQ={entry['delta_q']:+.4f} dID={entry['delta_id_q']:+.4f} TrueCGap={entry['gap_to_truec']:+.4f}"
            )

    mae_reds = np.array([e["log_mae_reduction_abs"] for e in suite_c])
    dqs = np.array([e["delta_q"] for e in suite_c])
    r_pearson, p_pearson = stats.pearsonr(mae_reds, dqs)
    r_spearman, p_spearman = stats.spearmanr(mae_reds, dqs)
    print(f"  Mechanism Check across 10 domains: corr(logC_MAE_red, delta_Q): Pearson r={r_pearson:.3f} (p={p_pearson:.4f}), Spearman rho={r_spearman:.3f} (p={p_spearman:.4f})")
    out["suite_c_domain_diagnostics"] = {
        "domains": suite_c,
        "corr_mae_red_vs_delta_q": {
            "pearson_r": float(r_pearson), "pearson_p": float(p_pearson),
            "spearman_rho": float(r_spearman), "spearman_p": float(p_spearman),
        },
    }

    # =========================================================================
    # SUITE D: Computational Efficiency Benchmark (Apple M1 CPU)
    # =========================================================================
    print("\n--- Suite D: Computational Efficiency Benchmark ---")
    fold_eff = folds[("SPROUT-o3mini", "RAGBench")]
    b_eff = target_budget_from_frac(fold_eff, 0.20)
    lam0_eff = calibrate_static_lambda(fold_eff["Qh_va"], fold_eff["Ch_va"], fold_eff["C_va"], b_eff, fold_eff["c0"])
    st_eff, X_eff = make_stream_with_ctx(fold_eff, T=1500, pi_ood=0.40, schedule="mixed_uniform", seed=0)

    eff_rows = {}
    for label, fn in [
        ("Static", lambda: run_online_policy(st_eff, b_eff, fold_eff["c0"], fold_eff["s0"], fold_eff["prior_q"], fold_eff["prior_c"], lam0_eff, policy_type="static")),
        ("PD-Base", lambda: run_bicar_policy(st_eff, X_eff, b_eff, fold_eff["c0"], fold_eff["prior_c"], lam0_eff, pacer="pd_base", mode="none")),
        ("EMA-Pacer", lambda: run_bicar_policy(st_eff, X_eff, b_eff, fold_eff["c0"], fold_eff["prior_c"], lam0_eff, pacer="ema", eta=0.05, mode="none")),
        ("Pathwise-Pacer", lambda: run_bicar_policy(st_eff, X_eff, b_eff, fold_eff["c0"], fold_eff["prior_c"], lam0_eff, pacer="pathwise", mode="none")),
        ("BiCaR-Shared", lambda: run_bicar_policy(st_eff, X_eff, b_eff, fold_eff["c0"], fold_eff["prior_c"], lam0_eff, pacer="pd_base", mode="shared")),
        ("BiCaR-PerModel", lambda: run_bicar_policy(st_eff, X_eff, b_eff, fold_eff["c0"], fold_eff["prior_c"], lam0_eff, pacer="pd_base", mode="per_model")),
        ("BiCaR-Hier (PD)", lambda: run_bicar_policy(st_eff, X_eff, b_eff, fold_eff["c0"], fold_eff["prior_c"], lam0_eff, pacer="pd_base", mode="hier")),
        ("BiCaR-Hier (EMA)", lambda: run_bicar_policy(st_eff, X_eff, b_eff, fold_eff["c0"], fold_eff["prior_c"], lam0_eff, pacer="ema", eta=0.05, mode="hier")),
    ]:
        # Warmup 1 run then time 10 runs of T=1500
        fn()
        times = []
        for _ in range(10):
            t0 = time.perf_counter()
            fn()
            times.append(time.perf_counter() - t0)
        mean_sec = float(np.mean(times))
        ms_per_q = (mean_sec / 1500.0) * 1000.0
        eff_rows[label] = {
            "stream_T": 1500,
            "n_reps": 10,
            "mean_stream_sec": mean_sec,
            "ms_per_query": ms_per_q,
            "queries_per_sec": float(1500.0 / mean_sec),
        }
        print(f"  {label:18s} | {ms_per_q:.4f} ms/query ({1500.0/mean_sec:,.0f} q/s)")

    peak_rss_mb = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0))
    eff_out = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S+05:30"),
        "hardware": "Apple M1 (8-core CPU, 8 GB RAM, macOS)",
        "n_models_benchmarked": 14,
        "bicar_ctx_dim": int(X_eff.shape[1]),
        "peak_rss_mb": peak_rss_mb,
        "methods": eff_rows,
    }

    out_dir = ROOT / "results" / "metrics"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "ablations_robustness.json").write_text(json.dumps(out, indent=2))
    (out_dir / "efficiency_benchmark.json").write_text(json.dumps(eff_out, indent=2))
    print(f"\nSaved ablations_robustness.json & efficiency_benchmark.json. Peak RSS={peak_rss_mb:.1f} MB. Elapsed={time.perf_counter()-t_start:.1f}s")


if __name__ == "__main__":
    main()
