#!/usr/bin/env python3
"""Stage 1 Controlled Dev Screening: Alternative Offline Cost Predictors (Q_hat held fixed).

STRICT QUARANTINE:
  - SPROUT-o3mini & RouterBench-0shot: split_seed=101 ONLY.
  - AutoBench-2026-10: deterministic 50% train / 25% dev / 25% sealed split (seed=101);
    evaluates ONLY on the dev fold! Never accesses {202, 303}, FusionBench, LLMRouter-QA,
    or newly sealed datasets in omega_inf_v2/data/.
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

from src.data.loaders import load_autobench_contextual, load_routerbench, load_sprout_with_tokens, make_lodo_splits
from src.features.featurizer import PromptFeaturizer
from src.routing.policies import StreamBatch, build_stream, calibrate_static_lambda

from omega_inf_v2.src.calibrators_alt import build_calibrator
from omega_inf_v2.src.predictors_alt import (
    AlternativeCostPredictor,
    FactorizedTokenCostPredictor,
    fit_fixed_quality_backbone,
    predict_fixed_quality,
)
from omega_inf_v2.src.router_v2 import run_omega_v2_policy

OUT_DIR = ROOT / "omega_inf_v2" / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def evaluate_cost_predictor_on_scenario(
    method_name: str,
    pred_ms_per_q: float,
    fit_sec: float,
    Q_hat_va: np.ndarray,
    C_hat_va: np.ndarray,
    C_va: np.ndarray,
    prior_c: np.ndarray,
    c0: int,
    s0: int,
    stream_specs: List[Dict[str, object]],
    X_ctx_dict: Dict[str, np.ndarray],
) -> List[Dict[str, object]]:
    b = float(prior_c[c0] + 0.20 * (prior_c[s0] - prior_c[c0]))
    lam0 = calibrate_static_lambda(Q_hat_va, C_hat_va, C_va, b, c0)
    rows: List[Dict[str, object]] = []
    for sp in stream_specs:
        st: StreamBatch = sp["stream"]
        X_ctx = X_ctx_dict[sp["key"]]
        # Compute ex-ante prediction accuracy on this stream
        err_log = np.abs(np.log(np.maximum(st.C_true, 1e-8) / np.maximum(st.C_hat, 1e-8)))
        err_usd = np.abs(st.C_true - st.C_hat)
        sq_usd = (st.C_true - st.C_hat) ** 2
        flat_sq = np.sort(sq_usd.ravel())
        k1 = max(1, int(0.01 * len(flat_sq)))
        top1_share = float(flat_sq[-k1:].sum() / max(flat_sq.sum(), 1e-18))

        for cal_name in ("PD-Base", "EWMA-PM", "BiCaR-Shared"):
            res = run_omega_v2_policy(
                st,
                X_ctx,
                target_b=b,
                cheapest_idx=c0,
                prior_c_mean=prior_c,
                lambda_init=lam0,
                calibrator=build_calibrator(cal_name, st.Q_true.shape[1], p_dim=X_ctx.shape[1] + 1),
            )
            rows.append({
                "dataset": sp["dataset"],
                "scenario": sp["scenario"],
                "q_backbone": sp["q_backbone"],
                "cost_predictor": method_name,
                "online_calibrator": cal_name,
                "seed": sp["seed"],
                "mean_quality": float(res["mean_quality"]),
                "budget_ratio": float(res["budget_ratio"]),
                "log_mae_exante": float(err_log.mean()),
                "dollar_mae_exante": float(err_usd.mean()),
                "top1_sq_usd_share": top1_share,
                "log_mae_cal": float(res["log_cost_mae_cal"]),
                "dollar_mae_cal": float(res["dollar_mae_cal"]),
                "fit_sec": float(fit_sec),
                "pred_ms_per_q": float(pred_ms_per_q),
            })
    return rows


def run_benchmark_block(
    ds_name: str,
    prompts_tr: np.ndarray,
    prompts_va: np.ndarray,
    prompts_id_te: np.ndarray,
    prompts_ood_te: np.ndarray,
    Q_tr: np.ndarray, C_tr: np.ndarray,
    Q_va: np.ndarray, C_va: np.ndarray,
    Q_id: np.ndarray, C_id: np.ndarray,
    Q_ood: np.ndarray, C_ood: np.ndarray,
    predictors_list: List[str],
    q_backbones: Tuple[str, ...] = ("ridge_dense",),
    in_tok_tr: np.ndarray | None = None,
    out_tok_tr: np.ndarray | None = None,
    p_in_0: np.ndarray | None = None,
    p_out_0: np.ndarray | None = None,
    T_stream: int = 1000,
    n_seeds: int = 3,
    is_autobench: bool = False,
    shock_arm: int = 1,
) -> List[Dict[str, object]]:
    pf = PromptFeaturizer(
        max_features=5000 if is_autobench else 10000,
        svd_dim=32 if is_autobench else 48,
        ctx_svd_dim=8,
        random_state=101,
    )
    f_tr = pf.fit_transform_all(prompts_tr)
    f_va = pf.transform_all(prompts_va)
    f_id = pf.transform_all(prompts_id_te)
    f_ood = pf.transform_all(prompts_ood_te) if len(prompts_ood_te) > 0 else f_id

    prior_c = C_tr.mean(axis=0)
    prior_q = Q_tr.mean(axis=0)
    c0, s0 = int(np.argmin(prior_c)), int(np.argmax(prior_q))

    rows: List[Dict[str, object]] = []
    for q_bb in q_backbones:
        q_mod = fit_fixed_quality_backbone(f_tr, Q_tr, backbone=q_bb, alpha_q=10.0 if is_autobench else 3.0, seed=101)
        Qh_va = predict_fixed_quality(q_mod, f_va, backbone=q_bb)
        Qh_id = predict_fixed_quality(q_mod, f_id, backbone=q_bb)
        Qh_ood = predict_fixed_quality(q_mod, f_ood, backbone=q_bb) if len(prompts_ood_te) > 0 else Qh_id

        z_id = np.zeros(len(Q_id))
        z_ood = np.zeros(len(Q_ood))
        e_id = np.zeros_like(Q_id)
        e_ood = np.zeros_like(Q_ood)

        def build_all_preds(Ch_va, Ch_id, Ch_ood):
            specs = []
            x_dict = {}
            for seed in range(n_seeds):
                if is_autobench:
                    st0 = build_stream(Q_id, C_id, Qh_id, Ch_id, z_id, e_id, Q_id, C_id, Qh_id, Ch_id, z_id, e_id, T=T_stream, pi_ood=0.0, schedule="id_only", seed=seed + 101)
                    specs.append({"key": f"ab_id_{seed}", "dataset": ds_name, "scenario": "Dev_Stationary", "q_backbone": q_bb, "seed": seed, "stream": st0})
                    x_dict[f"ab_id_{seed}"] = f_id["bicar_ctx"][st0.indices]
                else:
                    st_lodo = build_stream(Q_id, C_id, Qh_id, Ch_id, z_id, e_id, Q_ood, C_ood, Qh_ood, Ch_ood, z_ood, e_ood, T=T_stream, pi_ood=0.40, schedule="mixed_uniform", seed=seed + 101)
                    id_m = ~st_lodo.is_ood
                    ood_m = st_lodo.is_ood
                    X_lodo = np.empty((T_stream, f_id["bicar_ctx"].shape[1]), dtype=np.float64)
                    X_lodo[id_m] = f_id["bicar_ctx"][st_lodo.indices[id_m]]
                    X_lodo[ood_m] = f_ood["bicar_ctx"][st_lodo.indices[ood_m]]
                    specs.append({"key": f"lodo_{seed}", "dataset": ds_name, "scenario": "LODO_Mixed", "q_backbone": q_bb, "seed": seed, "stream": st_lodo})
                    x_dict[f"lodo_{seed}"] = X_lodo

                    st_id = build_stream(Q_id, C_id, Qh_id, Ch_id, z_id, e_id, Q_id, C_id, Qh_id, Ch_id, z_id, e_id, T=T_stream, pi_ood=0.0, schedule="id_only", seed=seed + 201)
                    specs.append({"key": f"id_{seed}", "dataset": ds_name, "scenario": "Stationary_ID", "q_backbone": q_bb, "seed": seed, "stream": st_id})
                    x_dict[f"id_{seed}"] = f_id["bicar_ctx"][st_id.indices]

                    C_hk = st_id.C_true.copy()
                    C_hk[T_stream // 3 :, shock_arm] *= 5.0
                    st_hk = StreamBatch(st_id.indices, np.arange(T_stream) >= T_stream // 3, st_id.Q_true, C_hk, st_id.Q_hat, st_id.C_hat, st_id.z_ood, st_id.ens_std, "hike5x", 0.67, st_id.seed)
                    specs.append({"key": f"hk_{seed}", "dataset": ds_name, "scenario": "Price_Hike_5x", "q_backbone": q_bb, "seed": seed, "stream": st_hk})
                    x_dict[f"hk_{seed}"] = f_id["bicar_ctx"][st_id.indices]
            return specs, x_dict

        for pred_name in predictors_list:
            if pred_name.startswith("Factorized-Token"):
                if in_tok_tr is None:
                    continue
                bb_t = "ridge" if pred_name.endswith("Ridge") else "hgb"
                mod = FactorizedTokenCostPredictor(out_backbone=bb_t, seed=101).fit(f_tr, in_tok_tr, out_tok_tr, p_in_0, p_out_0)
                t_p = time.perf_counter()
                _, _, Ch_id = mod.predict_tokens_and_cost(f_id)
                pred_ms = (time.perf_counter() - t_p) * 1000.0 / max(len(Q_id), 1)
                _, _, Ch_va = mod.predict_tokens_and_cost(f_va)
                _, _, Ch_ood = mod.predict_tokens_and_cost(f_ood)
                fit_sec = mod.fit_seconds
            else:
                mod = AlternativeCostPredictor(pred_name, seed=101).fit(f_tr, C_tr)
                t_p = time.perf_counter()
                Ch_id = mod.predict_cost(f_id)
                pred_ms = (time.perf_counter() - t_p) * 1000.0 / max(len(Q_id), 1)
                Ch_va = mod.predict_cost(f_va)
                Ch_ood = mod.predict_cost(f_ood)
                fit_sec = mod.fit_seconds

            specs, x_dict = build_all_preds(Ch_va, Ch_id, Ch_ood)
            rows.extend(evaluate_cost_predictor_on_scenario(
                pred_name, pred_ms, fit_sec, Qh_va, Ch_va, C_va, prior_c, c0, s0, specs, x_dict
            ))
            print(f"  [Stage1] {ds_name} | q={q_bb} | cost={pred_name} done (fit={fit_sec:.2f}s, pred={pred_ms:.3f}ms/q)", flush=True)
    return rows


def main() -> None:
    t0 = time.perf_counter()
    print("=== STAGE 1 DEV SCREENING: Alternative Offline Cost Predictors ===", flush=True)
    all_predictors = list(AlternativeCostPredictor.SUPPORTED) + ["Factorized-Token-Ridge", "Factorized-Token-HGB"]
    all_rows: List[Dict[str, object]] = []

    # 1. SPROUT dev split 101 (RAGBench OOD)
    ds_sp, sp_in, sp_out, sp_pin, sp_pout = load_sprout_with_tokens()
    sp_splits = make_lodo_splits(ds_sp, "RAGBench", seed=101)
    tr, va, te, ood = sp_splits["id_train"], sp_splits["id_val"], sp_splits["id_test"], sp_splits["ood_test"]
    m_4omini = ds_sp.model_names.index("openai-gpt-4o-mini")
    all_rows.extend(run_benchmark_block(
        "SPROUT:RAGBench",
        ds_sp.prompts[tr], ds_sp.prompts[va], ds_sp.prompts[te], ds_sp.prompts[ood],
        ds_sp.Q[tr], ds_sp.C[tr], ds_sp.Q[va], ds_sp.C[va], ds_sp.Q[te], ds_sp.C[te], ds_sp.Q[ood], ds_sp.C[ood],
        all_predictors, q_backbones=("ridge_dense",), in_tok_tr=sp_in[tr], out_tok_tr=sp_out[tr], p_in_0=sp_pin, p_out_0=sp_pout,
        shock_arm=m_4omini,
    ))

    # 2. RouterBench-0shot dev split 101 (MBPP OOD)
    ds_rb = load_routerbench(variant="0shot")
    rb_splits = make_lodo_splits(ds_rb, "MBPP", seed=101)
    tr_r, va_r, te_r, ood_r = rb_splits["id_train"], rb_splits["id_val"], rb_splits["id_test"], rb_splits["ood_test"]
    m_yi = ds_rb.model_names.index("zero-one-ai/Yi-34B-Chat")
    rb_preds = [p for p in all_predictors if not p.startswith("Factorized-Token")]
    all_rows.extend(run_benchmark_block(
        "RouterBench:MBPP",
        ds_rb.prompts[tr_r], ds_rb.prompts[va_r], ds_rb.prompts[te_r], ds_rb.prompts[ood_r],
        ds_rb.Q[tr_r], ds_rb.C[tr_r], ds_rb.Q[va_r], ds_rb.C[va_r], ds_rb.Q[te_r], ds_rb.C[te_r], ds_rb.Q[ood_r], ds_rb.C[ood_r],
        rb_preds, q_backbones=("ridge_dense",), shock_arm=m_yi,
    ))

    # 3. AutoBench-2026-10 deterministic 50% train / 25% dev / 25% sealed split (inspect ONLY train & dev!)
    ds_ab = load_autobench_contextual()
    rng = np.random.default_rng(101)
    perm = rng.permutation(ds_ab.n_samples)
    n_tr = int(round(0.50 * ds_ab.n_samples))
    n_dv = int(round(0.25 * ds_ab.n_samples))
    ab_tr_all = perm[:n_tr]
    ab_tr = ab_tr_all[: int(round(0.8 * len(ab_tr_all)))]
    ab_va = ab_tr_all[int(round(0.8 * len(ab_tr_all))) :]
    ab_dev = perm[n_tr : n_tr + n_dv]
    # Note: perm[n_tr + n_dv:] is strictly sealed for Phase 2!
    ab_preds = [p for p in all_predictors if not p.endswith("Sparse") and not p.startswith("Factorized-Token")]
    all_rows.extend(run_benchmark_block(
        "AutoBench-Dev25",
        ds_ab.prompts[ab_tr], ds_ab.prompts[ab_va], ds_ab.prompts[ab_dev], np.array([], dtype=object),
        ds_ab.Q[ab_tr], ds_ab.C[ab_tr], ds_ab.Q[ab_va], ds_ab.C[ab_va], ds_ab.Q[ab_dev], ds_ab.C[ab_dev],
        np.empty((0, ds_ab.n_models)), np.empty((0, ds_ab.n_models)),
        ab_preds, q_backbones=("ridge_dense",), T_stream=400, n_seeds=3, is_autobench=True,
    ))

    df = pd.DataFrame(all_rows)
    df.to_csv(OUT_DIR / "dev_stage1_offline_predictors.csv", index=False)
    print(f"[STAGE 1] Saved {len(df)} rows in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
