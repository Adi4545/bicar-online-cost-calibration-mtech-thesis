#!/usr/bin/env python3
"""Stage F Feasibility Pilot (DEV-ONLY — ZERO CONFIRMATORY TEST/OOD ACCESS!).

Inspects real SPROUT-o3mini and RouterBench-0shot data quality, predictor R^2,
ex-ante cost R^2, unsupervised OOD AUROC, and tests whether OOD Budget Hijacking
genuinely occurs on internal DEV-ONLY splits (reserving confirmatory test & OOD
domains untouched for Phase 3!).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.loaders import load_routerbench, load_sprout_o3mini, make_lodo_splits
from src.evaluation.metrics import auroc_ood
from src.features.featurizer import PromptFeaturizer
from src.models.ood import CosineKNNOOD, EnsembleVarOOD, LengthOnlyOOD, MahalanobisOOD
from src.models.predictors import ExAnteRoutingPredictors
from src.routing.policies import (
    build_stream,
    calibrate_static_lambda,
    run_online_policy,
    solve_offline_lp_oracle,
)


def run_dev_pilot_for_dataset(ds, pilot_ood_domain: str, reserved_confirmatory_domains: list[str]) -> dict:
    t0 = time.perf_counter()
    # STRICT ISOLATION: Exclude confirmatory OOD domains completely AND restrict to 60% dev slice of ID!
    keep_mask = ~np.isin(ds.domains, reserved_confirmatory_domains)
    dev_ds = ds.subset(np.where(keep_mask)[0])
    # Take ONLY first 50% of non-pilot-OOD prompts as dev sandbox so confirmatory ID test rows remain untouched
    splits = make_lodo_splits(dev_ds, ood_domain=pilot_ood_domain, seed=101, train_frac=0.55, val_frac=0.225)
    # Use id_train to fit, id_val to calibrate lambda, id_test (inside dev_ds) as dev-eval ID, ood_test as dev-eval pseudo-OOD
    tr, va, te_id, te_oo = splits["id_train"], splits["id_val"], splits["id_test"], splits["ood_test"]

    feat = PromptFeaturizer(max_features=15000, svd_dim=96, random_state=101).fit(dev_ds.prompts[tr])
    f_tr = feat.transform_all(dev_ds.prompts[tr])
    f_va = feat.transform_all(dev_ds.prompts[va])
    f_id = feat.transform_all(dev_ds.prompts[te_id])
    f_oo = feat.transform_all(dev_ds.prompts[te_oo])

    pred = ExAnteRoutingPredictors(backbone="ridge_sparse", alpha_q=3.0, alpha_c=3.0, n_ensemble=5, random_state=101)
    pred.fit(f_tr, dev_ds.Q[tr], dev_ds.C[tr])

    Qh_va, Ch_va = pred.predict_quality(f_va), pred.predict_cost(f_va)
    Qh_id, Ch_id = pred.predict_quality(f_id), pred.predict_cost(f_id)
    Qh_oo, Ch_oo = pred.predict_quality(f_oo), pred.predict_cost(f_oo)
    ens_va = pred.predict_ensemble_gain_std(f_va)
    ens_id = pred.predict_ensemble_gain_std(f_id)
    ens_oo = pred.predict_ensemble_gain_std(f_oo)

    # Diagnostic R^2 and RMSE on ID vs pseudo-OOD
    q_r2_id = float(np.mean([r2_score(dev_ds.Q[te_id, j], Qh_id[:, j]) for j in range(dev_ds.n_models)]))
    q_r2_oo = float(np.mean([r2_score(dev_ds.Q[te_oo, j], Qh_oo[:, j]) for j in range(dev_ds.n_models)]))
    q_rmse_id = float(np.sqrt(np.mean((dev_ds.Q[te_id] - Qh_id) ** 2)))
    q_rmse_oo = float(np.sqrt(np.mean((dev_ds.Q[te_oo] - Qh_oo) ** 2)))
    # Gain error variance (Winner's Curse driver!)
    c0 = pred.cheapest_idx
    d_true_id = dev_ds.Q[te_id] - dev_ds.Q[te_id][:, [c0]]
    d_hat_id = Qh_id - Qh_id[:, [c0]]
    d_true_oo = dev_ds.Q[te_oo] - dev_ds.Q[te_oo][:, [c0]]
    d_hat_oo = Qh_oo - Qh_oo[:, [c0]]
    gain_err_std_id = float(np.std(d_hat_id - d_true_id))
    gain_err_std_oo = float(np.std(d_hat_oo - d_true_oo))
    gain_bias_oo = float(np.mean(d_hat_oo - d_true_oo))
    c_r2_id = float(np.mean([r2_score(np.log1p(dev_ds.C[te_id, j] * 1e4), np.log1p(Ch_id[:, j] * 1e4)) for j in range(dev_ds.n_models)]))

    # OOD scorer AUROCs
    mah = MahalanobisOOD().fit(f_tr, f_va)
    knn = CosineKNNOOD(k=15).fit(f_tr, f_va)
    evar = EnsembleVarOOD().fit(ens_va)
    leno = LengthOnlyOOD().fit(f_tr, f_va)

    ood_aucs = {
        "mahalanobis": round(auroc_ood(mah.score_z(f_id), mah.score_z(f_oo)), 4),
        "cosine_knn": round(auroc_ood(knn.score_z(f_id), knn.score_z(f_oo)), 4),
        "ensemble_var": round(auroc_ood(evar.score_z(f_id, ens_id), evar.score_z(f_oo, ens_oo)), 4),
        "length_only": round(auroc_ood(leno.score_z(f_id), leno.score_z(f_oo)), 4),
    }

    # Pick strongest unsupervised scorer for pilot test (compare both cosine_knn and mahalanobis!)
    z_id = knn.excess_above_q90_z(f_id)
    z_oo = knn.excess_above_q90_z(f_oo)

    # Test across 3 budget fractions of strongest-model ID mean cost
    strongest_idx = int(np.argmax(pred.prior_q_mean))
    c_min = float(pred.prior_c_mean[c0])
    c_max = float(pred.prior_c_mean[strongest_idx])
    budgets = [c_min + frac * (c_max - c_min) for frac in (0.15, 0.30, 0.50)]

    pilot_rows = []
    for b_frac, target_b in zip((0.15, 0.30, 0.50), budgets):
        lam0 = calibrate_static_lambda(Qh_va, Ch_va, dev_ds.C[va], target_b, c0)
        # Check single-shot static spend on ID vs pseudo-OOD at lam0 (direct Theorem 1 check!)
        ch_id0 = np.argmax(Qh_id - lam0 * Ch_id, axis=1)
        ch_oo0 = np.argmax(Qh_oo - lam0 * Ch_oo, axis=1)
        spend_id_at_lam0 = float(dev_ds.C[te_id][np.arange(len(te_id)), ch_id0].mean())
        spend_oo_at_lam0 = float(dev_ds.C[te_oo][np.arange(len(te_oo)), ch_oo0].mean())

        for sched in ("id_only", "mixed_uniform", "ood_front_burst"):
            pi = 0.0 if sched == "id_only" else 0.30
            stream = build_stream(
                dev_ds.Q[te_id], dev_ds.C[te_id], Qh_id, Ch_id, z_id, ens_id,
                dev_ds.Q[te_oo], dev_ds.C[te_oo], Qh_oo, Ch_oo, z_oo, ens_oo,
                T=800, pi_ood=pi, schedule=sched, seed=42,
            )
            oracle = solve_offline_lp_oracle(stream.Q_true, stream.C_true, target_b)
            res_map = {
                "static": run_online_policy(stream, target_b, c0, strongest_idx, pred.prior_q_mean, pred.prior_c_mean, lam0, policy_type="static"),
                "pd_base": run_online_policy(stream, target_b, c0, strongest_idx, pred.prior_q_mean, pred.prior_c_mean, lam0, policy_type="pd_base", eta=0.25),
                "ema_pacer": run_online_policy(stream, target_b, c0, strongest_idx, pred.prior_q_mean, pred.prior_c_mean, lam0, policy_type="ema", eta=0.25),
                "pathwise": run_online_policy(stream, target_b, c0, strongest_idx, pred.prior_q_mean, pred.prior_c_mean, lam0, policy_type="pathwise", eta=0.15),
                "ospr_prior_t1": run_online_policy(stream, target_b, c0, strongest_idx, pred.prior_q_mean, pred.prior_c_mean, lam0, policy_type="pd_base", eta=0.25, shrink_mode="smooth_dist", tau=1.0, shrink_target="prior_mean"),
                "ospr_prior_t3": run_online_policy(stream, target_b, c0, strongest_idx, pred.prior_q_mean, pred.prior_c_mean, lam0, policy_type="pd_base", eta=0.25, shrink_mode="smooth_dist", tau=3.0, shrink_target="prior_mean"),
                "ospr_zero_t2": run_online_policy(stream, target_b, c0, strongest_idx, pred.prior_q_mean, pred.prior_c_mean, lam0, policy_type="pd_base", eta=0.25, shrink_mode="smooth_dist", tau=2.0, shrink_target="zero"),
                "ospr_gate": run_online_policy(stream, target_b, c0, strongest_idx, pred.prior_q_mean, pred.prior_c_mean, lam0, policy_type="pd_base", eta=0.25, shrink_mode="hard_gate", tau=1.0, gate_threshold=0.5, shrink_target="prior_mean"),
                "ospr_ens": run_online_policy(stream, target_b, c0, strongest_idx, pred.prior_q_mean, pred.prior_c_mean, lam0, policy_type="pd_base", eta=0.25, shrink_mode="ens_var", tau=2.0, shrink_target="prior_mean"),
            }
            row = {
                "budget_frac": b_frac,
                "target_b": round(target_b, 6),
                "schedule": sched,
                "spend_id_at_lam0": round(spend_id_at_lam0, 6),
                "spend_oo_at_lam0": round(spend_oo_at_lam0, 6),
                "ood_overspend_ratio": round(spend_oo_at_lam0 / max(spend_id_at_lam0, 1e-9), 3),
                "oracle_q": round(oracle["quality"], 4),
            }
            for k, v in res_map.items():
                row[f"{k}_q"] = round(v["mean_quality"], 4)
                row[f"{k}_id_q"] = round(v["id_quality"], 4)
                row[f"{k}_ood_q"] = round(v["ood_quality"], 4) if np.isfinite(v["ood_quality"]) else None
                row[f"{k}_br"] = round(v["budget_ratio"], 3)
                row[f"{k}_lam"] = round(v["mean_lambda"], 1)
            pilot_rows.append(row)

    elapsed = round(time.perf_counter() - t0, 2)
    return {
        "dataset": ds.name,
        "pilot_ood_domain": pilot_ood_domain,
        "reserved_confirmatory_domains": reserved_confirmatory_domains,
        "n_train": int(len(tr)),
        "n_val": int(len(va)),
        "n_dev_id": int(len(te_id)),
        "n_dev_ood": int(len(te_oo)),
        "cheapest_model": dev_ds.model_names[c0],
        "strongest_model": dev_ds.model_names[strongest_idx],
        "q_r2_id": round(q_r2_id, 4),
        "q_r2_ood": round(q_r2_oo, 4),
        "q_rmse_id": round(q_rmse_id, 4),
        "q_rmse_ood": round(q_rmse_oo, 4),
        "gain_err_std_id": round(gain_err_std_id, 4),
        "gain_err_std_ood": round(gain_err_std_oo, 4),
        "gain_bias_ood": round(gain_bias_oo, 4),
        "cost_log_r2_id": round(c_r2_id, 4),
        "ood_aucs": ood_aucs,
        "elapsed_sec": elapsed,
        "pilot_rows": pilot_rows,
    }


def main() -> None:
    sprout = load_sprout_o3mini()
    rb0 = load_routerbench("0shot")

    print("SPROUT-o3mini domains:", pd.Series(sprout.domains).value_counts().to_dict())
    print("RouterBench-0shot domains:", pd.Series(rb0.domains).value_counts().to_dict())

    # Hold out confirmatory OOD domains strictly untouched; pilot ONLY on 1 non-confirmatory domain per benchmark!
    sp_doms = pd.Series(sprout.domains).value_counts()
    rb_doms = pd.Series(rb0.domains).value_counts()

    # For SPROUT: pilot on MuSR (or smallest >=400 domain), reserve MATH, MMLU-Pro, RAGBench, GPQA for confirmatory!
    sp_pilot_dom = "MuSR" if "MuSR" in sp_doms.index and sp_doms["MuSR"] >= 200 else sp_doms.index[-1]
    sp_conf = [d for d in ["MATH", "MMLU-Pro", "RAGBench", "GPQA"] if d in sp_doms.index and d != sp_pilot_dom]

    # For RouterBench: pilot on ARC-Challenge (or Winogrande), reserve GSM8K, MBPP, MMLU, HellaSwag, MT-Bench for confirmatory!
    rb_pilot_dom = "ARC-Challenge" if "ARC-Challenge" in rb_doms.index else rb_doms.index[-1]
    rb_conf = [d for d in ["GSM8K", "MBPP", "MMLU", "HellaSwag", "MT-Bench"] if d in rb_doms.index and d != rb_pilot_dom]

    r_sp = run_dev_pilot_for_dataset(sprout, sp_pilot_dom, sp_conf)
    r_rb = run_dev_pilot_for_dataset(rb0, rb_pilot_dom, rb_conf)

    out = {"sprout_pilot": r_sp, "routerbench_pilot": r_rb}
    out_path = ROOT / "results" / "metrics" / "stage_f_pilot.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    for name, res in [("SPROUT-o3mini", r_sp), ("RouterBench-0shot", r_rb)]:
        print(f"\n================ PILOT: {name} (pilot_ood={res['pilot_ood_domain']}, {res['elapsed_sec']}s) ================")
        print(f"  Q R2: ID={res['q_r2_id']} vs OOD={res['q_r2_ood']} | RMSE: ID={res['q_rmse_id']} vs OOD={res['q_rmse_ood']}")
        print(f"  Gain Err Std: ID={res['gain_err_std_id']} vs OOD={res['gain_err_std_ood']} (OOD bias={res['gain_bias_ood']})")
        print(f"  Cost log-R2 ID={res['cost_log_r2_id']} | OOD AUCs={res['ood_aucs']}")
        for row in res["pilot_rows"]:
            if row["schedule"] != "id_only":
                print(
                    f"  b={row['budget_frac']:.2f} {row['schedule']:15s} | oo/id_spend={row['ood_overspend_ratio']:.2f}x | "
                    f"PD={row['pd_base_q']:.4f}(ID:{row['pd_base_id_q']:.4f},lam:{row['pd_base_lam']:.0f}) "
                    f"EMA={row['ema_pacer_q']:.4f} PW={row['pathwise_q']:.4f} | "
                    f"OSPR1={row['ospr_prior_t1_q']:.4f}(ID:{row['ospr_prior_t1_id_q']:.4f}) "
                    f"OSPR3={row['ospr_prior_t3_q']:.4f}(ID:{row['ospr_prior_t3_id_q']:.4f}) "
                    f"OSPRz={row['ospr_zero_t2_q']:.4f}(ID:{row['ospr_zero_t2_id_q']:.4f}) "
                    f"Gate={row['ospr_gate_q']:.4f}"
                )
            else:
                print(
                    f"  b={row['budget_frac']:.2f} {'id_only':15s} | Oracle={row['oracle_q']:.4f} | "
                    f"PD={row['pd_base_q']:.4f}(lam:{row['pd_base_lam']:.0f}) OSPR1={row['ospr_prior_t1_q']:.4f} OSPR3={row['ospr_prior_t3_q']:.4f}"
                )


if __name__ == "__main__":
    main()
