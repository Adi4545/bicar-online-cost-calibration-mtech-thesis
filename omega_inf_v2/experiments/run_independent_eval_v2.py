#!/usr/bin/env python3
"""Independent & Sealed Prospective Evaluation (EV-1 .. EV-5) for Project Omega Absolute ∞.

Strictly enforces:
  - Pre-eval SHA-256 lock verification (`frozen_protocol_lock_v2.json`).
  - Zero split_seed=101 exposure for retrospective tuning suites (`{202, 303}` only in EV-1/EV-2,
    except AutoBench Sealed25 which strictly isolates the held-out final 25% fold of seed=101).
  - Strictly train-only OLS tariff inference (`infer_tariffs_train_only`) on sealed Frontier
    and WinoGrande benchmarks.
"""
from __future__ import annotations

import os
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import hashlib
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rescue.run_rescue_experiments import build_id_stream_for_bb, build_lodo_stream_for_bb, prepare_fold_multi_backbone
from src.data.loaders import (
    load_autobench_contextual,
    load_fusionbench,
    load_routerbench,
    load_sprout_with_tokens,
    make_lodo_splits,
)
from src.features.featurizer import PromptFeaturizer
from src.models.predictors import ExAnteRoutingPredictors
from src.routing.baselines import run_calibration_baseline
from src.routing.policies import StreamBatch, build_stream, calibrate_static_lambda, run_online_policy

from path_b.src.fresh_loaders import load_fusionbench_partial_test, load_llmrouter_qa
from path_b.src.router import run_path_b_policy
from path_b.src.stats import price_cut_discovery_delay, shock_recovery_steps

from omega_inf_v2.src.calibrators_alt import build_calibrator
from omega_inf_v2.src.fresh_loaders_v2 import (
    infer_tariffs_train_only,
    load_fusionbench_think_test,
    load_llmrouterbench_frontier,
    load_llmrouterbench_winogrande,
)
from omega_inf_v2.src.predictors_alt import (
    AlternativeCostPredictor,
    FactorizedTokenCostPredictor,
    fit_fixed_quality_backbone,
    predict_fixed_quality,
)
from omega_inf_v2.src.risk_control import (
    ACIQuantileGuard,
    IdentityRiskGuard,
    StaticMultRiskGuard,
    compute_train_p99_guard,
)
from omega_inf_v2.src.router_v2 import benchmark_step_latency_and_memory, run_omega_v2_policy
from omega_inf_v2.src.token_calibrator import FactorizedTokenTariffCalibrator

OUT_DIR = ROOT / "omega_inf_v2" / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)
LOCK_PATH = ROOT / "omega_inf_v2" / "config" / "frozen_protocol_lock_v2.json"


def verify_lock() -> None:
    lock = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    for rel, expected_sha in lock["sha256"].items():
        actual = hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()
        if actual != expected_sha:
            raise RuntimeError(f"SHA-256 lock mismatch for {rel}: expected {expected_sha}, got {actual}")
    print(f"[LOCK VERIFIED] {len(lock['sha256'])}/13 files match pre-evaluation SHA-256 lock.", flush=True)


def _split_60_20_20(ds, seed: int) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    perm = rng.permutation(ds.n_samples)
    n1 = int(round(0.60 * ds.n_samples))
    n2 = int(round(0.20 * ds.n_samples))
    return {"id_train": perm[:n1], "id_val": perm[n1 : n1 + n2], "id_test": perm[n1 + n2 :]}


def _prepare_fold_with_factorized(
    ds,
    in_tok: np.ndarray,
    out_tok: np.ndarray,
    p_in_known: Optional[np.ndarray],
    p_out_known: Optional[np.ndarray],
    ood_domain: Optional[str],
    sp_seed: int,
    backbones: Tuple[str, ...] = ("ridge_dense", "hgb"),
    max_features: int = 8000,
    svd_dim: int = 40,
) -> Dict[str, object]:
    if ood_domain is not None:
        sp = make_lodo_splits(ds, ood_domain, seed=sp_seed)
        tr, va, te, ood = sp["id_train"], sp["id_val"], sp["id_test"], sp["ood_test"]
    else:
        sp = _split_60_20_20(ds, sp_seed)
        tr, va, te = sp["id_train"], sp["id_val"], sp["id_test"]
        ood = np.array([], dtype=np.int64)

    pf = PromptFeaturizer(max_features=max_features, svd_dim=svd_dim, ctx_svd_dim=8, random_state=sp_seed)
    f_tr = pf.fit_transform_all(ds.prompts[tr])
    f_va = pf.transform_all(ds.prompts[va])
    f_te = pf.transform_all(ds.prompts[te])
    f_ood = pf.transform_all(ds.prompts[ood]) if len(ood) > 0 else f_te

    prior_c = ds.C[tr].mean(axis=0)
    prior_q = ds.Q[tr].mean(axis=0)
    c0, s0 = int(np.argmin(prior_c)), int(np.argmax(prior_q))

    if p_in_known is None or p_out_known is None:
        p_in_0, p_out_0 = infer_tariffs_train_only(in_tok[tr], out_tok[tr], ds.C[tr])
        # Compute strictly observational R^2 sanity check on train and test bills
        pred_c_tr = (in_tok[tr] * p_in_0[None, :] + out_tok[tr] * p_out_0[None, :]) / 1e6
        pred_c_te = (in_tok[te] * p_in_0[None, :] + out_tok[te] * p_out_0[None, :]) / 1e6
        r2_tr = 1.0 - float(np.sum((ds.C[tr] - pred_c_tr) ** 2) / max(np.sum((ds.C[tr] - ds.C[tr].mean(0)) ** 2), 1e-18))
        r2_te = 1.0 - float(np.sum((ds.C[te] - pred_c_te) ** 2) / max(np.sum((ds.C[te] - ds.C[te].mean(0)) ** 2), 1e-18))
    else:
        p_in_0, p_out_0 = np.asarray(p_in_known, dtype=np.float64), np.asarray(p_out_known, dtype=np.float64)
        r2_tr, r2_te = 1.0, 1.0

    ft_mod = FactorizedTokenCostPredictor(out_backbone="ridge", seed=sp_seed).fit(
        f_tr, in_tok[tr], out_tok[tr], p_in_0, p_out_0
    )
    in_h_va, out_h_va, Ch_ft_va = ft_mod.predict_tokens_and_cost(f_va)
    in_h_te, out_h_te, Ch_ft_te = ft_mod.predict_tokens_and_cost(f_te)
    in_h_ood, out_h_ood, Ch_ft_ood = ft_mod.predict_tokens_and_cost(f_ood)

    preds_by_bb = {}
    for bb in backbones:
        alpha = 10.0 if ds.n_samples < 1000 else 3.0
        pr = ExAnteRoutingPredictors(backbone=bb, alpha_q=alpha, alpha_c=alpha, n_ensemble=1, random_state=sp_seed).fit(
            f_tr, ds.Q[tr], ds.C[tr]
        )
        Ch_tr = pr.predict_cost(f_tr)
        p99_g = compute_train_p99_guard(ds.C[tr], Ch_tr, per_model=False)
        preds_by_bb[bb] = {
            "Qh_va": pr.predict_quality(f_va),
            "Ch_va": pr.predict_cost(f_va),
            "Qh_id": pr.predict_quality(f_te),
            "Ch_id": pr.predict_cost(f_te),
            "Qh_ood": pr.predict_quality(f_ood),
            "Ch_ood": pr.predict_cost(f_ood),
            "p99_guard": p99_g,
        }

    return {
        "tr": tr, "va": va, "te": te, "ood": ood,
        "C_tr": ds.C[tr], "Q_tr": ds.Q[tr], "C_va": ds.C[va],
        "Q_id": ds.Q[te], "C_id": ds.C[te],
        "Q_ood": ds.Q[ood] if len(ood) > 0 else ds.Q[te],
        "C_ood": ds.C[ood] if len(ood) > 0 else ds.C[te],
        "in_id": in_tok[te], "out_id": out_tok[te],
        "in_ood": in_tok[ood] if len(ood) > 0 else in_tok[te],
        "out_ood": out_tok[ood] if len(ood) > 0 else out_tok[te],
        "X_id": f_te["bicar_ctx"], "X_ood": f_ood["bicar_ctx"],
        "in_h_va": in_h_va, "out_h_va": out_h_va, "Ch_ft_va": Ch_ft_va,
        "in_h_id": in_h_te, "out_h_id": out_h_te, "Ch_ft_id": Ch_ft_te,
        "in_h_ood": in_h_ood, "out_h_ood": out_h_ood, "Ch_ft_ood": Ch_ft_ood,
        "p_in_0": p_in_0, "p_out_0": p_out_0, "r2_tr": r2_tr, "r2_te": r2_te,
        "prior_c": prior_c, "prior_q": prior_q, "c0": c0, "s0": s0,
        "preds_by_bb": preds_by_bb,
    }


def _eval_unified_methods(
    st_dir: StreamBatch,
    X_ctx: np.ndarray,
    b: float,
    fold: Dict[str, object],
    lam0_dir: float,
    meta: Dict[str, object],
    methods: Sequence[str],
    st_ft: Optional[StreamBatch] = None,
    lam0_ft: Optional[float] = None,
    in_true: Optional[np.ndarray] = None,
    out_true: Optional[np.ndarray] = None,
    in_hat: Optional[np.ndarray] = None,
    out_hat: Optional[np.ndarray] = None,
    p_in_known: Optional[np.ndarray] = None,
    p_out_known: Optional[np.ndarray] = None,
    p99_guard: float = 1.0,
    pre_post_split: Optional[int] = None,
    cut_arm: Optional[int] = None,
    cut_t: Optional[int] = None,
    hike_arm: Optional[int] = None,
    hike_t: Optional[int] = None,
) -> List[Dict[str, object]]:
    T, M = st_dir.Q_true.shape
    p_dim = X_ctx.shape[1] + 1
    c0, s0, pc, pq = int(fold["c0"]), int(fold["s0"]), fold["prior_c"], fold["prior_q"]
    p_in_0, p_out_0 = fold.get("p_in_0"), fold.get("p_out_0")

    rows: List[Dict[str, object]] = []
    for mname in methods:
        if mname == "TrueC-PD":
            res = run_online_policy(st_dir, b, c0, s0, pq, pc, lam0_dir, policy_type="pd_base", eta=0.02, use_realized_cost_leakage=True)
            log_mae, usd_mae = 0.0, 0.0
        elif mname == "BiCaR-Hier-Clip":
            res = run_calibration_baseline(st_dir, b, c0, pc, lam0_dir, mode="bicar_hier_clipped", X_ctx=X_ctx, pacer="pd_base", eta=0.02)
            log_mae, usd_mae = float(res.get("log_cost_mae_cal", np.nan)), np.nan
        elif mname == "Agg-Equal-Log":
            res = run_path_b_policy(st_dir, X_ctx, b, c0, pc, lam0_dir, expert_names=("ewma_pm", "bicar_shared"), agg_rule="static_equal", agg_combine="log_space", agg_scope="global", eta=0.02)
            log_mae = float(res.get("log_cost_mae_cal_post_warmup", np.nan))
            usd_mae = float(res.get("dollar_mae_cal_post_warmup", np.nan))
        elif mname == "Agg-FS-PerModel":
            res = run_path_b_policy(st_dir, X_ctx, b, c0, pc, lam0_dir, expert_names=("ewma_pm", "bicar_shared"), agg_rule="fixed_share", alpha_share=0.02, eta_w=2.0, agg_combine="log_space", agg_scope="per_model", eta=0.02)
            log_mae = float(res.get("log_cost_mae_cal_post_warmup", np.nan))
            usd_mae = float(res.get("dollar_mae_cal_post_warmup", np.nan))
        elif mname == "Factorized-Offline+PD":
            assert st_ft is not None and lam0_ft is not None
            res = run_omega_v2_policy(st_ft, X_ctx, b, c0, pc, lam0_ft, calibrator=build_calibrator("PD-Base", M, p_dim), eta=0.02)
            log_mae, usd_mae = float(res["log_cost_mae_cal"]), float(res["dollar_mae_cal"])
        elif mname in (
            "Receipt-Scalar", "Receipt-IO", "FTTC-Receipt-PM", "FTTC-Receipt-Shared", "FTTC-KnownTariff+OutTok",
            "FTTC-Receipt-PM+NoGuard", "FTTC-Receipt-PM+TrainP99", "FTTC-Receipt-PM+ACI-Q90",
        ):
            assert st_ft is not None and lam0_ft is not None and p_in_0 is not None and p_out_0 is not None
            assert in_true is not None and out_true is not None and in_hat is not None and out_hat is not None
            if mname == "Receipt-Scalar":
                tmode, sh = "receipt_scalar", False
            elif mname == "Receipt-IO":
                tmode, sh = "receipt_io", False
            elif mname.startswith("FTTC-Receipt-PM"):
                tmode, sh = "fttc_receipt", False
            elif mname == "FTTC-Receipt-Shared":
                tmode, sh = "fttc_receipt", True
            else:
                tmode, sh = "fttc_known_tariff", False
            tc = FactorizedTokenTariffCalibrator(M, p_in_0, p_out_0, mode=tmode, p_dim=p_dim, shared_out_ctx=sh)
            if mname.endswith("+ACI-Q90"):
                rg = ACIQuantileGuard(M, tau=0.90, eta_q=0.08)
            elif mname.endswith("+TrainP99"):
                rg = StaticMultRiskGuard(M, p99_guard)
            else:
                rg = IdentityRiskGuard(M)
            res = run_omega_v2_policy(
                st_ft, X_ctx, b, c0, pc, lam0_ft,
                token_calibrator=tc, risk_guard=rg,
                in_tok_true=in_true, out_tok_true=out_true, in_tok_hat=in_hat, out_tok_hat=out_hat,
                p_in_known=p_in_known if tmode == "fttc_known_tariff" else None,
                p_out_known=p_out_known if tmode == "fttc_known_tariff" else None,
                eta=0.02,
            )
            log_mae, usd_mae = float(res["log_cost_mae_cal"]), float(res["dollar_mae_cal"])
        elif "+ACI-Q90" in mname or "+TrainP99" in mname or "+NoGuard" in mname:
            base_cal, guard_tag = mname.split("+", 1)
            if guard_tag == "NoGuard":
                rg = IdentityRiskGuard(M)
            elif guard_tag == "TrainP99":
                rg = StaticMultRiskGuard(M, p99_guard)
            elif guard_tag == "ACI-Q90":
                rg = ACIQuantileGuard(M, tau=0.90, eta_q=0.08)
            else:
                raise ValueError(mname)
            res = run_omega_v2_policy(st_dir, X_ctx, b, c0, pc, lam0_dir, calibrator=build_calibrator(base_cal, M, p_dim), risk_guard=rg, eta=0.02)
            log_mae, usd_mae = float(res["log_cost_mae_cal"]), float(res["dollar_mae_cal"])
        else:
            res = run_omega_v2_policy(st_dir, X_ctx, b, c0, pc, lam0_dir, calibrator=build_calibrator(mname, M, p_dim), eta=0.02)
            log_mae, usd_mae = float(res["log_cost_mae_cal"]), float(res["dollar_mae_cal"])

        qr = np.asarray(res.get("q_real", res.get("q_realized")), dtype=np.float64)
        chosen = np.asarray(res["chosen"], dtype=np.int64)
        post_q = float(qr[pre_post_split:].mean()) if pre_post_split is not None else float(res["mean_quality"])
        rec_steps = np.nan
        if hike_arm is not None and hike_t is not None:
            rec_steps = float(shock_recovery_steps(chosen, hike_arm, hike_t))
        elif cut_arm is not None and cut_t is not None:
            rec_steps = float(price_cut_discovery_delay(chosen, cut_arm, cut_t))

        row = dict(meta)
        row.update({
            "method": mname,
            "mean_quality": float(res["mean_quality"]),
            "post_quality": post_q,
            "mean_cost": float(res["mean_cost"]),
            "budget_ratio": float(res["budget_ratio"]),
            "log_cost_mae_cal": log_mae,
            "dollar_mae_cal": usd_mae,
            "recovery_or_delay_steps": rec_steps,
            "hard_cap_fallback_rate": float(res.get("hard_cap_fallback_rate", 0.0)),
        })
        rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# Suite EV-1 (Non-Dev {202, 303}: EV1A Offline Predictors + EV1B Tier 1)
# ---------------------------------------------------------------------------

def _ev1a_worker(task: Tuple[str, str, int]) -> List[Dict[str, object]]:
    ds_key, dom, sp_seed = task
    if ds_key == "SPROUT":
        ds, sp_in, sp_out, sp_pin, sp_pout = load_sprout_with_tokens()
        predictors = ["Ridge-Dense", "Spline-Ridge", "GammaGLM-Dense", "HistGBR-LogSq", "HistGBR-Gamma", "Factorized-Token-Ridge"]
        h_arm = ds.model_names.index("openai-gpt-4o-mini")
    else:
        ds = load_routerbench(variant="0shot")
        sp_in = sp_out = sp_pin = sp_pout = None
        predictors = ["Ridge-Dense", "Spline-Ridge", "GammaGLM-Dense", "HistGBR-LogSq", "HistGBR-Gamma"]
        h_arm = ds.model_names.index("zero-one-ai/Yi-34B-Chat")

    sp = make_lodo_splits(ds, dom, seed=sp_seed)
    tr, va, te, ood = sp["id_train"], sp["id_val"], sp["id_test"], sp["ood_test"]
    pf = PromptFeaturizer(max_features=10000, svd_dim=48, ctx_svd_dim=8, random_state=sp_seed)
    f_tr, f_va, f_te, f_ood = pf.fit_transform_all(ds.prompts[tr]), pf.transform_all(ds.prompts[va]), pf.transform_all(ds.prompts[te]), pf.transform_all(ds.prompts[ood])

    prior_c, prior_q = ds.C[tr].mean(0), ds.Q[tr].mean(0)
    c0, s0 = int(np.argmin(prior_c)), int(np.argmax(prior_q))
    b = float(prior_c[c0] + 0.20 * (prior_c[s0] - prior_c[c0]))

    q_mod = fit_fixed_quality_backbone(f_tr, ds.Q[tr], backbone="ridge_dense", alpha_q=3.0, seed=sp_seed)
    Qh_va, Qh_te, Qh_ood = predict_fixed_quality(q_mod, f_va), predict_fixed_quality(q_mod, f_te), predict_fixed_quality(q_mod, f_ood)
    z_te, z_ood = np.zeros(len(te)), np.zeros(len(ood))
    e_te, e_ood = np.zeros_like(Qh_te), np.zeros_like(Qh_ood)
    T = 1000
    rows: List[Dict[str, object]] = []

    for pred_name in predictors:
        if pred_name == "Factorized-Token-Ridge":
            mod = FactorizedTokenCostPredictor(out_backbone="ridge", seed=sp_seed).fit(f_tr, sp_in[tr], sp_out[tr], sp_pin, sp_pout)
            _, _, Ch_va = mod.predict_tokens_and_cost(f_va)
            _, _, Ch_te = mod.predict_tokens_and_cost(f_te)
            _, _, Ch_ood = mod.predict_tokens_and_cost(f_ood)
        else:
            mod = AlternativeCostPredictor(pred_name, seed=sp_seed).fit(f_tr, ds.C[tr])
            Ch_va, Ch_te, Ch_ood = mod.predict_cost(f_va), mod.predict_cost(f_te), mod.predict_cost(f_ood)
        lam0 = calibrate_static_lambda(Qh_va, Ch_va, ds.C[va], b, c0)

        for seed in range(2):
            st_lodo = build_stream(ds.Q[te], ds.C[te], Qh_te, Ch_te, z_te, e_te, ds.Q[ood], ds.C[ood], Qh_ood, Ch_ood, z_ood, e_ood, T=T, pi_ood=0.40, schedule="mixed_uniform", seed=seed + sp_seed)
            X_l = np.empty((T, f_te["bicar_ctx"].shape[1]), dtype=np.float64)
            id_m = ~st_lodo.is_ood
            X_l[id_m] = f_te["bicar_ctx"][st_lodo.indices[id_m]]
            X_l[~id_m] = f_ood["bicar_ctx"][st_lodo.indices[~id_m]]

            st_id = build_stream(ds.Q[te], ds.C[te], Qh_te, Ch_te, z_te, e_te, ds.Q[te], ds.C[te], Qh_te, Ch_te, z_te, e_te, T=T, pi_ood=0.0, schedule="id_only", seed=seed + 100 + sp_seed)
            C_hk = st_id.C_true.copy()
            C_hk[T // 3 :, h_arm] *= 5.0
            st_hk = StreamBatch(st_id.indices, np.arange(T) >= T // 3, st_id.Q_true, C_hk, st_id.Q_hat, st_id.C_hat, st_id.z_ood, st_id.ens_std, "hike5x", 0.67, seed)
            X_hk = f_te["bicar_ctx"][st_id.indices]

            for sc_n, st_u, X_u in [("LODO_Mixed", st_lodo, X_l), ("Price_Hike_5x", st_hk, X_hk)]:
                log_ex = float(np.abs(np.log(np.maximum(st_u.C_true, 1e-8) / np.maximum(st_u.C_hat, 1e-8))).mean())
                for cal_n in ("PD-Base", "EWMA-PM", "BiCaR-Shared"):
                    res = run_omega_v2_policy(st_u, X_u, b, c0, prior_c, lam0, calibrator=build_calibrator(cal_n, ds.n_models, p_dim=19), eta=0.02)
                    rows.append({
                        "sub_suite": "EV1A_OfflinePredictors",
                        "dataset": f"{ds_key}:{dom}",
                        "scenario": sc_n,
                        "split_seed": sp_seed,
                        "seed": seed,
                        "cost_predictor": pred_name,
                        "online_calibrator": cal_n,
                        "method": pred_name,
                        "mean_quality": float(res["mean_quality"]),
                        "post_quality": float(res["mean_quality"]),
                        "budget_ratio": float(res["budget_ratio"]),
                        "log_mae_exante": log_ex,
                        "log_cost_mae_cal": float(res["log_cost_mae_cal"]),
                    })
    return rows


def _ev1b_lodo_worker(task: Tuple[str, str, int]) -> List[Dict[str, object]]:
    ds_key, dom, sp_seed = task
    ds = load_sprout_with_tokens()[0] if ds_key == "SPROUT" else load_routerbench(variant="0shot")
    fold = prepare_fold_multi_backbone(ds, dom, sp_seed, backbones=("ridge_dense", "hgb"))
    pc, c0, s0 = fold["prior_c"], fold["c0"], fold["s0"]
    b = float(pc[c0] + 0.20 * (pc[s0] - pc[c0]))
    methods = ("PD-Base", "EWMA-PM", "BiCaR-Shared", "BiCaR-Hier-Clip", "Agg-Equal-Log", "Agg-FS-PerModel", "Adaptive-EWMA-PM", "SignRun-EWMA", "TrueC-PD")
    rows: List[Dict[str, object]] = []
    T = 1000
    for bb in ("ridge_dense", "hgb"):
        pr = fold["preds_by_bb"][bb]
        lam0 = calibrate_static_lambda(pr["Qh_va"], pr["Ch_va"], fold["C_va"], b, c0)
        for seed in range(2):
            st, X_c = build_lodo_stream_for_bb(fold, bb, T=T, pi_ood=0.40, schedule="mixed_uniform", seed=seed + 10 * sp_seed)
            meta = {"sub_suite": "EV1B_Tier1_Calibrators", "regime": f"LODO:{ds_key}:{dom}", "scenario": f"LODO_{ds_key}_{dom}", "split_seed": sp_seed, "backbone": bb, "seed": seed}
            rows.extend(_eval_unified_methods(st, X_c, b, fold, lam0, meta, methods))
            if dom in ("RAGBench", "MBPP"):
                st_id, X_id = build_id_stream_for_bb(fold, bb, T=T, seed=seed + 100 + sp_seed)
                meta_id = {"sub_suite": "EV1B_Tier1_Calibrators", "regime": f"ID:{ds_key}", "scenario": f"PureID_{ds_key}", "split_seed": sp_seed, "backbone": bb, "seed": seed}
                rows.extend(_eval_unified_methods(st_id, X_id, b, fold, lam0, meta_id, methods))
            if ds_key == "RouterBench" and dom == "MBPP":
                m_yi = ds.model_names.index("zero-one-ai/Yi-34B-Chat")
                C_c = st.C_true.copy()
                C_c[T // 3 :, m_yi] *= 5.0
                st_comb = StreamBatch(st.indices, np.arange(T) >= T // 3, st.Q_true, C_c, st.Q_hat, st.C_hat, st.z_ood, st.ens_std, "comb", 0.40, seed)
                meta_c = {"sub_suite": "EV1B_Tier1_Calibrators", "regime": "Combined:RB_MBPP+5x", "scenario": "RB_MBPP_mixed+5x_Yi34B", "split_seed": sp_seed, "backbone": bb, "seed": seed}
                rows.extend(_eval_unified_methods(st_comb, X_c, b, fold, lam0, meta_c, methods, pre_post_split=T // 3, hike_arm=m_yi, hike_t=T // 3))
    return rows


def run_ev1() -> pd.DataFrame:
    print("\n=== SUITE EV-1: Non-Dev {202, 303} Offline Predictors & Tier 1 Calibrators ===", flush=True)
    t0 = time.perf_counter()
    tasks_1a = [(d_k, dom, sp) for d_k, dom in (("SPROUT", "RAGBench"), ("SPROUT", "MMLU-Pro"), ("RouterBench", "MBPP"), ("RouterBench", "Chinese-Eval")) for sp in (202, 303)]
    tasks_1b = [(d_k, dom, sp) for d_k, dom in (("SPROUT", "RAGBench"), ("SPROUT", "MMLU-Pro"), ("RouterBench", "MBPP"), ("RouterBench", "Chinese-Eval")) for sp in (202, 303)]
    rows: List[Dict[str, object]] = []
    with ProcessPoolExecutor(max_workers=3) as ex:
        for r in ex.map(_ev1a_worker, tasks_1a):
            rows.extend(r)
        for r in ex.map(_ev1b_lodo_worker, tasks_1b):
            rows.extend(r)
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "ev1_nondev_offline_and_tier1.csv", index=False)
    print(f"[EV-1] Saved {len(df)} rows in {time.perf_counter() - t0:.1f}s", flush=True)
    return df


# ---------------------------------------------------------------------------
# Suite EV-2 (Non-Dev Token-Tariff & Tier Comparison)
# ---------------------------------------------------------------------------

EV2_METHODS = (
    "PD-Base", "EWMA-PM", "BiCaR-Shared", "Agg-FS-PerModel", "Adaptive-EWMA-PM", "SignRun-EWMA",
    "Factorized-Offline+PD", "Receipt-Scalar", "Receipt-IO", "FTTC-Receipt-PM", "FTTC-Receipt-Shared",
    "FTTC-KnownTariff+OutTok", "TrueC-PD",
)


def _run_token_tariff_suite_on_fold(
    sub_suite: str,
    ds,
    in_tok: np.ndarray,
    out_tok: np.ndarray,
    p_in_known: Optional[np.ndarray],
    p_out_known: Optional[np.ndarray],
    ood_dom: Optional[str],
    sp_seed: int,
    scenarios: List[Tuple[str, bool, str, Optional[int], Optional[int], Optional[int]]],
    methods: Sequence[str],
    T: int = 1000,
    bfs: Sequence[float] = (0.20,),
    n_seeds: int = 3,
    backbones: Tuple[str, ...] = ("ridge_dense", "hgb"),
) -> Tuple[List[Dict[str, object]], Dict[str, float]]:
    fold = _prepare_fold_with_factorized(ds, in_tok, out_tok, p_in_known, p_out_known, ood_dom, sp_seed, backbones=backbones)
    pc, c0, s0 = fold["prior_c"], fold["c0"], fold["s0"]
    p_in_0, p_out_0 = fold["p_in_0"], fold["p_out_0"]
    t_shock = T // 3
    rows: List[Dict[str, object]] = []

    for bb in backbones:
        pr = fold["preds_by_bb"][bb]
        for bf in bfs:
            b = float(pc[c0] + bf * (pc[s0] - pc[c0]))
            lam0_dir = calibrate_static_lambda(pr["Qh_va"], pr["Ch_va"], fold["C_va"], b, c0)
            lam0_ft = calibrate_static_lambda(pr["Qh_va"], fold["Ch_ft_va"], fold["C_va"], b, c0)

            for sname, is_lodo, skind, a1, a2, a3 in scenarios:
                for seed in range(n_seeds):
                    pi_o = 0.40 if is_lodo else 0.0
                    sched = "mixed_uniform" if is_lodo else "id_only"
                    z_id, z_oo = np.zeros(len(fold["te"])), np.zeros(len(fold["Q_ood"]))
                    e_id, e_oo = np.zeros_like(pr["Qh_id"]), np.zeros_like(pr["Qh_ood"])
                    st_dir = build_stream(
                        fold["Q_id"], fold["C_id"], pr["Qh_id"], pr["Ch_id"], z_id, e_id,
                        fold["Q_ood"], fold["C_ood"], pr["Qh_ood"], pr["Ch_ood"], z_oo, e_oo,
                        T=T, pi_ood=pi_o, schedule=sched, seed=seed + 10 * sp_seed,
                    )
                    idx, ood_m = st_dir.indices, st_dir.is_ood
                    id_m = ~ood_m
                    in_t = np.empty((T, ds.n_models), dtype=np.float64)
                    out_t = np.empty((T, ds.n_models), dtype=np.float64)
                    in_h = np.empty((T, ds.n_models), dtype=np.float64)
                    out_h = np.empty((T, ds.n_models), dtype=np.float64)
                    Ch_ft = np.empty((T, ds.n_models), dtype=np.float64)
                    X_ctx = np.empty((T, fold["X_id"].shape[1]), dtype=np.float64)

                    in_t[id_m], in_t[ood_m] = fold["in_id"][idx[id_m]], fold["in_ood"][idx[ood_m]]
                    out_t[id_m], out_t[ood_m] = fold["out_id"][idx[id_m]], fold["out_ood"][idx[ood_m]]
                    in_h[id_m], in_h[ood_m] = fold["in_h_id"][idx[id_m]], fold["in_h_ood"][idx[ood_m]]
                    out_h[id_m], out_h[ood_m] = fold["out_h_id"][idx[id_m]], fold["out_h_ood"][idx[ood_m]]
                    Ch_ft[id_m], Ch_ft[ood_m] = fold["Ch_ft_id"][idx[id_m]], fold["Ch_ft_ood"][idx[ood_m]]
                    X_ctx[id_m], X_ctx[ood_m] = fold["X_id"][idx[id_m]], fold["X_ood"][idx[ood_m]]

                    p_in_tr = np.tile(p_in_0, (T, 1))
                    p_out_tr = np.tile(p_out_0, (T, 1))
                    h_arm = c_arm = None
                    if skind == "sym5":
                        p_in_tr[t_shock:, a1] *= 5.0
                        p_out_tr[t_shock:, a1] *= 5.0
                        h_arm = a1
                    elif skind == "asym_out5":
                        p_out_tr[t_shock:, a1] *= 5.0
                        h_arm = a1
                    elif skind == "asym_in5":
                        p_in_tr[t_shock:, a1] *= 5.0
                        h_arm = a1
                    elif skind == "cut03":
                        p_in_tr[t_shock:, a1] *= 0.25
                        p_out_tr[t_shock:, a1] *= 0.25
                        c_arm = a1
                    elif skind == "multi":
                        p_out_tr[t_shock:, a1] *= 3.0
                        p_out_tr[t_shock:, a2] *= 2.0
                        p_in_tr[t_shock:, a3] *= 0.35
                        p_out_tr[t_shock:, a3] *= 0.35
                        h_arm, c_arm = a1, a3

                    # Preserve genuine base costs if no shock, else apply token-tariff perturbation
                    if skind == "none":
                        C_cf = st_dir.C_true
                    else:
                        C_cf = (in_t * p_in_tr + out_t * p_out_tr) / 1_000_000.0
                        # Scale relative to exact baseline ratio so any non-additive small base offset stays exact
                        base_lin = np.maximum((in_t * p_in_0[None, :] + out_t * p_out_0[None, :]) / 1e6, 1e-12)
                        C_cf = np.maximum(st_dir.C_true * (C_cf / base_lin), 1e-9)

                    is_post = ood_m if skind == "none" else (np.arange(T) >= t_shock)
                    st_d_cf = StreamBatch(idx, is_post, st_dir.Q_true, C_cf, st_dir.Q_hat, st_dir.C_hat, st_dir.z_ood, st_dir.ens_std, sname, pi_o, seed)
                    st_f_cf = StreamBatch(idx, is_post, st_dir.Q_true, C_cf, st_dir.Q_hat, Ch_ft, st_dir.z_ood, st_dir.ens_std, sname, pi_o, seed)

                    meta = {
                        "sub_suite": sub_suite,
                        "dataset": ds.name,
                        "regime": sname,
                        "scenario": f"{sub_suite}:{sname}|bf={bf:.2f}",
                        "split_seed": sp_seed,
                        "backbone": bb,
                        "budget_frac": bf,
                        "seed": seed,
                    }
                    rows.extend(_eval_unified_methods(
                        st_d_cf, X_ctx, b, fold, lam0_dir, meta, methods,
                        st_ft=st_f_cf, lam0_ft=lam0_ft,
                        in_true=in_t, out_true=out_t, in_hat=in_h, out_hat=out_h,
                        p_in_known=p_in_tr, p_out_known=p_out_tr,
                        p99_guard=float(pr["p99_guard"]),
                        pre_post_split=(None if skind == "none" else t_shock),
                        cut_arm=c_arm, cut_t=(None if c_arm is None else t_shock),
                        hike_arm=h_arm, hike_t=(None if h_arm is None else t_shock),
                    ))
    return rows, {"r2_tr": fold["r2_tr"], "r2_te": fold["r2_te"]}


def _pick_arms(ds, tr_idx: np.ndarray) -> Tuple[int, int, int]:
    """Select active cheap/mid, secondary, and frontier/expensive arm indices from id_train ONLY."""
    order_c = np.argsort(ds.C[tr_idx].mean(0))
    M = ds.n_models
    mid1 = int(order_c[max(1, M // 3)])
    mid2 = int(order_c[min(M - 2, max(2, M // 2))])
    if mid2 == mid1:
        mid2 = int(order_c[min(M - 1, mid1 + 1)])
    exp_a = int(order_c[-1])
    if exp_a in (mid1, mid2):
        exp_a = int(order_c[max(0, M - 2)])
    return mid1, mid2, exp_a


def _ev2_worker(task: Tuple[str, int]) -> List[Dict[str, object]]:
    kind, sp_seed = task
    if kind == "SPROUT":
        ds, in_t, out_t, p_in, p_out = load_sprout_with_tokens()
        m_4om = ds.model_names.index("openai-gpt-4o-mini")
        m_o3 = ds.model_names.index("openai-o3-mini")
        m_4o = ds.model_names.index("openai-gpt-4o")
        m_cl = ds.model_names.index("aws-claude-3-5-sonnet-v1")
        scens = [
            ("SP_Stationary_ID", False, "none", None, None, None),
            ("SP_LODO_RAGBench", True, "none", None, None, None),
            ("SP_5x_gpt4omini", False, "sym5", m_4om, None, None),
            ("SP_asym_out5x_o3mini", False, "asym_out5", m_o3, None, None),
            ("SP_asym_in5x_4o", False, "asym_in5", m_4o, None, None),
            ("SP_cut025_gpt4o", False, "cut03", m_4o, None, None),
            ("SP_multi_rev", False, "multi", m_4om, m_o3, m_cl),
            ("SP_Comb_LODO+5x", True, "sym5", m_4om, None, None),
            ("SP_Comb_LODO+asym", True, "asym_out5", m_o3, None, None),
        ]
        r, _ = _run_token_tariff_suite_on_fold("EV2A_SPROUT_NonDev", ds, in_t, out_t, p_in, p_out, "RAGBench", sp_seed, scens, EV2_METHODS, n_seeds=3)
        return r
    elif kind == "QA":
        ds, in_t, out_t, p_in, p_out = load_llmrouter_qa("qa", return_tokens=True)
        rows = []
        for dom in ("popqa", "nq", "hotpotqa"):
            sp_d = make_lodo_splits(ds, dom, seed=sp_seed)
            a1, a2, a3 = _pick_arms(ds, sp_d["id_train"])
            scens = [("QA_LODO", True, "none", None, None, None)]
            if dom == "popqa":
                scens.extend([
                    ("QA_5x_top", False, "sym5", a1, None, None),
                    ("QA_asym_out5x", False, "asym_out5", a1, None, None),
                    ("QA_cut025_exp", False, "cut03", a3, None, None),
                    ("QA_multi_rev", False, "multi", a1, a2, a3),
                    ("QA_Comb_LODO+asym", True, "asym_out5", a1, None, None),
                ])
            r, _ = _run_token_tariff_suite_on_fold("EV2B_LLMRouterQA_NonDev", ds, in_t, out_t, p_in, p_out, dom, sp_seed, scens, EV2_METHODS, n_seeds=3)
            rows.extend(r)
        return rows
    else:  # MultiHop
        ds, in_t, out_t, p_in, p_out = load_llmrouter_qa("multihop", return_tokens=True)
        sp_d = make_lodo_splits(ds, "musique", seed=sp_seed)
        a1, _, _ = _pick_arms(ds, sp_d["id_train"])
        scens = [
            ("MultiHop_LODO", True, "none", None, None, None),
            ("MultiHop_Comb_LODO+asym", True, "asym_out5", a1, None, None),
        ]
        r, _ = _run_token_tariff_suite_on_fold("EV2B_LLMRouterQA_NonDev", ds, in_t, out_t, p_in, p_out, "musique", sp_seed, scens, EV2_METHODS, n_seeds=3)
        return r


def run_ev2() -> pd.DataFrame:
    print("\n=== SUITE EV-2: Non-Dev Token-Tariff & PartialTest Evaluation ===", flush=True)
    t0 = time.perf_counter()
    tasks = [(k, sp) for k in ("SPROUT", "QA", "MultiHop") for sp in (202, 303)]
    rows: List[Dict[str, object]] = []
    with ProcessPoolExecutor(max_workers=3) as ex:
        for r in ex.map(_ev2_worker, tasks):
            rows.extend(r)

    # EV2C: Untouched FusionBench PartialTest (trained strictly on FusionBench-Train, 0 overlap)
    ds_tr, in_tr, out_tr, pin_tr, pout_tr = load_fusionbench(return_tokens=True)
    ds_pt, in_pt, out_pt, _, _ = load_fusionbench_partial_test(return_tokens=True)
    rng = np.random.default_rng(202)
    perm = rng.permutation(ds_tr.n_samples)
    n_t = int(round(0.85 * ds_tr.n_samples))
    tr_idx, va_idx = perm[:n_t], perm[n_t:]
    pf = PromptFeaturizer(max_features=8000, svd_dim=40, ctx_svd_dim=8, random_state=202)
    f_tr, f_va, f_pt = pf.fit_transform_all(ds_tr.prompts[tr_idx]), pf.transform_all(ds_tr.prompts[va_idx]), pf.transform_all(ds_pt.prompts)
    pc, pq = ds_tr.C[tr_idx].mean(0), ds_tr.Q[tr_idx].mean(0)
    c0, s0 = int(np.argmin(pc)), int(np.argmax(pq))
    a1, a2, a3 = _pick_arms(ds_tr, tr_idx)
    ft_mod = FactorizedTokenCostPredictor(out_backbone="ridge", seed=202).fit(f_tr, in_tr[tr_idx], out_tr[tr_idx], pin_tr, pout_tr)
    _, _, Ch_ft_va = ft_mod.predict_tokens_and_cost(f_va)
    in_h_pt, out_h_pt, Ch_ft_pt = ft_mod.predict_tokens_and_cost(f_pt)
    fold_pt = {"prior_c": pc, "prior_q": pq, "c0": c0, "s0": s0, "p_in_0": pin_tr, "p_out_0": pout_tr}
    b = float(pc[c0] + 0.20 * (pc[s0] - pc[c0]))
    T = 1000
    t_shock = T // 3
    scens_pt = [
        ("FB_Partial_Natural", "none", None, None, None),
        ("FB_Partial_5x_top", "sym5", a1, None, None),
        ("FB_Partial_asym_out5x", "asym_out5", a1, None, None),
        ("FB_Partial_cut025", "cut03", a3, None, None),
        ("FB_Partial_multi_rev", "multi", a1, a2, a3),
    ]
    for bb in ("ridge_dense", "hgb"):
        pr = ExAnteRoutingPredictors(backbone=bb, alpha_q=3.0, alpha_c=3.0, n_ensemble=1, random_state=202).fit(f_tr, ds_tr.Q[tr_idx], ds_tr.C[tr_idx])
        Qh_va, Ch_va = pr.predict_quality(f_va), pr.predict_cost(f_va)
        Qh_pt, Ch_pt = pr.predict_quality(f_pt), pr.predict_cost(f_pt)
        lam0_dir = calibrate_static_lambda(Qh_va, Ch_va, ds_tr.C[va_idx], b, c0)
        lam0_ft = calibrate_static_lambda(Qh_va, Ch_ft_va, ds_tr.C[va_idx], b, c0)
        z_pt, e_pt = np.zeros(ds_pt.n_samples), np.zeros_like(Qh_pt)
        for seed in range(3):
            st0 = build_stream(ds_pt.Q, ds_pt.C, Qh_pt, Ch_pt, z_pt, e_pt, ds_pt.Q, ds_pt.C, Qh_pt, Ch_pt, z_pt, e_pt, T=T, pi_ood=0.0, schedule="id_only", seed=seed + 500)
            idx = st0.indices
            in_t, out_t = in_pt[idx], out_pt[idx]
            in_h, out_h, Ch_f = in_h_pt[idx], out_h_pt[idx], Ch_ft_pt[idx]
            X_c = f_pt["bicar_ctx"][idx]
            for sname, skind, p1, p2, p3 in scens_pt:
                p_in_t, p_out_t = np.tile(pin_tr, (T, 1)), np.tile(pout_tr, (T, 1))
                h_a = c_a = None
                if skind == "sym5":
                    p_in_t[t_shock:, p1] *= 5.0; p_out_t[t_shock:, p1] *= 5.0; h_a = p1
                elif skind == "asym_out5":
                    p_out_t[t_shock:, p1] *= 5.0; h_a = p1
                elif skind == "cut03":
                    p_in_t[t_shock:, p1] *= 0.25; p_out_t[t_shock:, p1] *= 0.25; c_a = p1
                elif skind == "multi":
                    p_out_t[t_shock:, p1] *= 3.0; p_out_t[t_shock:, p2] *= 2.0
                    p_in_t[t_shock:, p3] *= 0.35; p_out_t[t_shock:, p3] *= 0.35; h_a, c_a = p1, p3
                C_cf = st0.C_true if skind == "none" else (in_t * p_in_t + out_t * p_out_t) / 1e6
                st_d = StreamBatch(idx, np.arange(T) >= t_shock, st0.Q_true, C_cf, st0.Q_hat, st0.C_hat, z_pt[:T] if False else np.zeros(T), np.zeros((T, ds_pt.n_models)), sname, 0.0, seed)
                st_f = StreamBatch(idx, np.arange(T) >= t_shock, st0.Q_true, C_cf, st0.Q_hat, Ch_f, np.zeros(T), np.zeros((T, ds_pt.n_models)), sname, 0.0, seed)
                meta = {"sub_suite": "EV2C_FusionBench_PartialTest", "dataset": "FusionBench-PartialTest", "regime": sname, "scenario": f"EV2C:{sname}", "split_seed": 202, "backbone": bb, "budget_frac": 0.20, "seed": seed}
                rows.extend(_eval_unified_methods(
                    st_d, X_c, b, fold_pt, lam0_dir, meta, EV2_METHODS, st_ft=st_f, lam0_ft=lam0_ft,
                    in_true=in_t, out_true=out_t, in_hat=in_h, out_hat=out_h, p_in_known=p_in_t, p_out_known=p_out_t,
                    pre_post_split=(None if skind == "none" else t_shock),
                    cut_arm=c_a, cut_t=(None if c_a is None else t_shock), hike_arm=h_a, hike_t=(None if h_a is None else t_shock),
                ))

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "ev2_nondev_token_tariff.csv", index=False)
    print(f"[EV-2] Saved {len(df)} rows in {time.perf_counter() - t0:.1f}s", flush=True)
    return df


# ---------------------------------------------------------------------------
# Suite EV-3 (PROSPECTIVE BLIND SEALED BENCHMARKS)
# ---------------------------------------------------------------------------

EV3_METHODS = EV2_METHODS + ("EWMA-PM+ACI-Q90", "EWMA-PM+TrainP99", "FTTC-Receipt-PM+ACI-Q90")


def _ev3a_frontier_lodo_worker(dom: str) -> Tuple[List[Dict[str, object]], Dict[str, object]]:
    ds, in_t, out_t, _, _ = load_llmrouterbench_frontier(return_tokens=True)
    scens = [("Frontier_LODO", True, "none", None, None, None)]
    r, r2_info = _run_token_tariff_suite_on_fold("EV3A_Frontier_LODO", ds, in_t, out_t, None, None, dom, 202, scens, EV3_METHODS, T=1000, bfs=(0.20,), n_seeds=3)
    return r, {"domain": dom, **r2_info}


def _ev3a_frontier_price_worker(task: Tuple[str, int]) -> Tuple[List[Dict[str, object]], Dict[str, object]]:
    dom, sp_seed = task
    ds, in_t, out_t, _, _ = load_llmrouterbench_frontier(return_tokens=True)
    sp = make_lodo_splits(ds, dom, seed=sp_seed)
    a1, a2, a3 = _pick_arms(ds, sp["id_train"])
    if dom == "hle":
        scens = [
            ("Frontier_ID", False, "none", None, None, None),
            ("Frontier_5x_top", False, "sym5", a1, None, None),
            ("Frontier_asym_out5x", False, "asym_out5", a1, None, None),
            ("Frontier_asym_in5x", False, "asym_in5", a2, None, None),
            ("Frontier_cut025_exp", False, "cut03", a3, None, None),
            ("Frontier_multi_rev", False, "multi", a1, a2, a3),
            ("Frontier_Comb_LODO+asym", True, "asym_out5", a1, None, None),
        ]
        bfs = (0.15, 0.30)
    else:  # arc-agi combined
        scens = [("Frontier_Comb_LODO+5x", True, "sym5", a1, None, None)]
        bfs = (0.20,)
    r, r2_info = _run_token_tariff_suite_on_fold("EV3A_Frontier_Price", ds, in_t, out_t, None, None, dom, sp_seed, scens, EV3_METHODS, T=1000, bfs=bfs, n_seeds=3)
    return r, {"domain": dom, "split_seed": sp_seed, **r2_info}


def _ev3b_winogrande_worker(sp_seed: int) -> Tuple[List[Dict[str, object]], Dict[str, object]]:
    ds, in_t, out_t, _, _ = load_llmrouterbench_winogrande(return_tokens=True)
    sp = _split_60_20_20(ds, sp_seed)
    a1, a2, a3 = _pick_arms(ds, sp["id_train"])
    scens = [
        ("WG_Stationary", False, "none", None, None, None),
        ("WG_5x_top", False, "sym5", a1, None, None),
        ("WG_asym_out5x", False, "asym_out5", a1, None, None),
        ("WG_cut025_exp", False, "cut03", a3, None, None),
        ("WG_multi_rev", False, "multi", a1, a2, a3),
    ]
    r, r2_info = _run_token_tariff_suite_on_fold("EV3B_WinoGrande", ds, in_t, out_t, None, None, None, sp_seed, scens, EV3_METHODS, T=800, bfs=(0.20,), n_seeds=3)
    return r, {"split_seed": sp_seed, **r2_info}


def run_ev3() -> Tuple[pd.DataFrame, Dict[str, object]]:
    print("\n=== SUITE EV-3: Prospective Blind Sealed Benchmarks ===", flush=True)
    t0 = time.perf_counter()
    rows: List[Dict[str, object]] = []
    tariff_r2_audit: List[Dict[str, object]] = []

    with ProcessPoolExecutor(max_workers=3) as ex:
        for r, r2i in ex.map(_ev3a_frontier_lodo_worker, ("mmlupro", "simpleqa", "hle", "arc-agi", "aime")):
            rows.extend(r); tariff_r2_audit.append({"suite": "EV3A_LODO", **r2i})
        for r, r2i in ex.map(_ev3a_frontier_price_worker, [("hle", 202), ("hle", 303), ("arc-agi", 202), ("arc-agi", 303)]):
            rows.extend(r); tariff_r2_audit.append({"suite": "EV3A_Price", **r2i})
        for r, r2i in ex.map(_ev3b_winogrande_worker, (202, 303)):
            rows.extend(r); tariff_r2_audit.append({"suite": "EV3B_WG", **r2i})

    # Print train-only OLS tariff R^2 sanity check immediately!
    print(f"  [Tariff OLS R^2 Sanity Check] {tariff_r2_audit}", flush=True)

    # EV3C: FusionBench *_think Test (126 x 20, zero-shot from FusionBench-Train)
    ds_tr, in_tr, out_tr, pin_tr, pout_tr = load_fusionbench(return_tokens=True)
    ds_th, in_th, out_th, _, _ = load_fusionbench_think_test(return_tokens=True)
    stripped = [m[:-6] if m.endswith("_think") else m for m in ds_th.model_names]
    assert stripped == ds_tr.model_names, "Model alignment mismatch between FusionBench-Train and *_think"

    rng = np.random.default_rng(202)
    perm = rng.permutation(ds_tr.n_samples)
    n_t = int(round(0.85 * ds_tr.n_samples))
    tr_idx, va_idx = perm[:n_t], perm[n_t:]
    pf = PromptFeaturizer(max_features=8000, svd_dim=40, ctx_svd_dim=8, random_state=202)
    f_tr, f_va, f_th = pf.fit_transform_all(ds_tr.prompts[tr_idx]), pf.transform_all(ds_tr.prompts[va_idx]), pf.transform_all(ds_th.prompts)
    pc, pq = ds_tr.C[tr_idx].mean(0), ds_tr.Q[tr_idx].mean(0)
    c0, s0 = int(np.argmin(pc)), int(np.argmax(pq))
    a1, a2, a3 = _pick_arms(ds_tr, tr_idx)
    ft_mod = FactorizedTokenCostPredictor(out_backbone="ridge", seed=202).fit(f_tr, in_tr[tr_idx], out_tr[tr_idx], pin_tr, pout_tr)
    _, _, Ch_ft_va = ft_mod.predict_tokens_and_cost(f_va)
    in_h_th, out_h_th, Ch_ft_th = ft_mod.predict_tokens_and_cost(f_th)
    fold_th = {"prior_c": pc, "prior_q": pq, "c0": c0, "s0": s0, "p_in_0": pin_tr, "p_out_0": pout_tr}

    T = 600
    t_shock = T // 3
    scens_th = [
        ("FB_Think_NaturalShift", "none", None, None, None),
        ("FB_Think_5x_top", "sym5", a1, None, None),
        ("FB_Think_asym_out5x", "asym_out5", a1, None, None),
        ("FB_Think_multi_rev", "multi", a1, a2, a3),
    ]
    for bb in ("ridge_dense", "hgb"):
        pr = ExAnteRoutingPredictors(backbone=bb, alpha_q=3.0, alpha_c=3.0, n_ensemble=1, random_state=202).fit(f_tr, ds_tr.Q[tr_idx], ds_tr.C[tr_idx])
        Qh_va, Ch_va, Ch_tr = pr.predict_quality(f_va), pr.predict_cost(f_va), pr.predict_cost(f_tr)
        Qh_th, Ch_th = pr.predict_quality(f_th), pr.predict_cost(f_th)
        p99_g = compute_train_p99_guard(ds_tr.C[tr_idx], Ch_tr, per_model=False)
        for bf in (0.15, 0.30):
            b = float(pc[c0] + bf * (pc[s0] - pc[c0]))
            lam0_dir = calibrate_static_lambda(Qh_va, Ch_va, ds_tr.C[va_idx], b, c0)
            lam0_ft = calibrate_static_lambda(Qh_va, Ch_ft_va, ds_tr.C[va_idx], b, c0)
            z_th, e_th = np.zeros(ds_th.n_samples), np.zeros_like(Qh_th)
            for seed in range(3):
                st0 = build_stream(ds_th.Q, ds_th.C, Qh_th, Ch_th, z_th, e_th, ds_th.Q, ds_th.C, Qh_th, Ch_th, z_th, e_th, T=T, pi_ood=0.0, schedule="id_only", seed=seed + 700)
                idx = st0.indices
                in_t2, out_t2 = in_th[idx], out_th[idx]
                in_h2, out_h2, Ch_f2 = in_h_th[idx], out_h_th[idx], Ch_ft_th[idx]
                X_c = f_th["bicar_ctx"][idx]
                for sname, skind, p1, p2, p3 in scens_th:
                    p_in_t, p_out_t = np.tile(pin_tr, (T, 1)), np.tile(pout_tr, (T, 1))
                    h_a = c_a = None
                    if skind == "sym5":
                        p_in_t[t_shock:, p1] *= 5.0; p_out_t[t_shock:, p1] *= 5.0; h_a = p1
                    elif skind == "asym_out5":
                        p_out_t[t_shock:, p1] *= 5.0; h_a = p1
                    elif skind == "multi":
                        p_out_t[t_shock:, p1] *= 3.0; p_out_t[t_shock:, p2] *= 2.0
                        p_in_t[t_shock:, p3] *= 0.35; p_out_t[t_shock:, p3] *= 0.35; h_a, c_a = p1, p3
                    C_cf = st0.C_true if skind == "none" else (in_t2 * p_in_t + out_t2 * p_out_t) / 1e6
                    st_d = StreamBatch(idx, np.arange(T) >= t_shock, st0.Q_true, C_cf, st0.Q_hat, st0.C_hat, np.zeros(T), np.zeros((T, ds_th.n_models)), sname, 0.0, seed)
                    st_f = StreamBatch(idx, np.arange(T) >= t_shock, st0.Q_true, C_cf, st0.Q_hat, Ch_f2, np.zeros(T), np.zeros((T, ds_th.n_models)), sname, 0.0, seed)
                    meta = {"sub_suite": "EV3C_FusionBench_ThinkTest", "dataset": "FusionBench-ThinkTest", "regime": sname, "scenario": f"EV3C:{sname}|bf={bf:.2f}", "split_seed": 202, "backbone": bb, "budget_frac": bf, "seed": seed}
                    rows.extend(_eval_unified_methods(
                        st_d, X_c, b, fold_th, lam0_dir, meta, EV3_METHODS, st_ft=st_f, lam0_ft=lam0_ft,
                        in_true=in_t2, out_true=out_t2, in_hat=in_h2, out_hat=out_h2, p_in_known=p_in_t, p_out_known=p_out_t,
                        p99_guard=p99_g, pre_post_split=(None if skind == "none" else t_shock),
                        cut_arm=c_a, cut_t=(None if c_a is None else t_shock), hike_arm=h_a, hike_t=(None if h_a is None else t_shock),
                    ))

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "ev3_sealed_prospective.csv", index=False)
    print(f"[EV-3] Saved {len(df)} rows in {time.perf_counter() - t0:.1f}s", flush=True)
    return df, {"tariff_r2_audit": tariff_r2_audit}


# ---------------------------------------------------------------------------
# Suite EV-4 (SEALED HEAVY-TAIL BUDGET-RISK STRESS)
# ---------------------------------------------------------------------------

def run_ev4() -> pd.DataFrame:
    print("\n=== SUITE EV-4: Sealed Heavy-Tail Budget-Risk Stress (AutoBench Sealed25 + Frontier) ===", flush=True)
    t0 = time.perf_counter()
    rows: List[Dict[str, object]] = []

    # EV4A: AutoBench Sealed25 (seed=101 final 25% fold ONLY!) + non-dev 50/15/35 splits {202, 303}
    ds_ab = load_autobench_contextual()
    ab_methods = ("EWMA-PM+NoGuard", "EWMA-PM+TrainP99", "EWMA-PM+TrainP99-PM", "EWMA-PM+ACI-Q90", "BiCaR-Shared+NoGuard", "BiCaR-Shared+ACI-Q90", "Adaptive-EWMA-PM+ACI-Q90", "TrueC-PD")
    for sp_seed, mode_label in ((101, "Sealed25"), (202, "NonDev35"), (303, "NonDev35")):
        rng = np.random.default_rng(sp_seed)
        perm = rng.permutation(ds_ab.n_samples)
        n_tr = int(round(0.50 * ds_ab.n_samples))
        if sp_seed == 101:
            n_dv = int(round(0.25 * ds_ab.n_samples))
            tr_all = perm[:n_tr]
            tr = tr_all[: int(round(0.8 * len(tr_all)))]
            va = tr_all[int(round(0.8 * len(tr_all))) :]
            te = perm[n_tr + n_dv :]  # Strictly untouched final 25% fold!
        else:
            n_va = int(round(0.15 * ds_ab.n_samples))
            tr, va, te = perm[:n_tr], perm[n_tr : n_tr + n_va], perm[n_tr + n_va :]

        feat = PromptFeaturizer(max_features=5000, svd_dim=32, ctx_svd_dim=8, random_state=sp_seed)
        f_tr, f_va, f_te = feat.fit_transform_all(ds_ab.prompts[tr]), feat.transform_all(ds_ab.prompts[va]), feat.transform_all(ds_ab.prompts[te])
        pc, pq = ds_ab.C[tr].mean(0), ds_ab.Q[tr].mean(0)
        c0, s0 = int(np.argmin(pc)), int(np.argmax(pq))
        fold_stub = {"prior_c": pc, "prior_q": pq, "c0": c0, "s0": s0}

        for bb in ("ridge_dense", "hgb"):
            pred = ExAnteRoutingPredictors(backbone=bb, alpha_q=10.0, alpha_c=10.0, n_ensemble=1, random_state=sp_seed).fit(f_tr, ds_ab.Q[tr], ds_ab.C[tr])
            Qh_va, Ch_va, Ch_tr = pred.predict_quality(f_va), pred.predict_cost(f_va), pred.predict_cost(f_tr)
            Qh_te, Ch_te = pred.predict_quality(f_te), pred.predict_cost(f_te)
            p99_glob = compute_train_p99_guard(ds_ab.C[tr], Ch_tr, per_model=False)
            p99_pm = compute_train_p99_guard(ds_ab.C[tr], Ch_tr, per_model=True)

            for bf in (0.06, 0.15, 0.30):
                b = float(pc[c0] + bf * (pc[s0] - pc[c0]))
                lam0 = calibrate_static_lambda(Qh_va, Ch_va, ds_ab.C[va], b, c0)
                for target_m in ("Deepseek-v4-flash-0731", "Gpt-5.6-luna"):
                    m_idx = ds_ab.model_names.index(target_m)
                    for seed in range(5):
                        z = np.zeros(len(te))
                        st0 = build_stream(ds_ab.Q[te], ds_ab.C[te], Qh_te, Ch_te, z, np.zeros_like(Qh_te), ds_ab.Q[te], ds_ab.C[te], Qh_te, Ch_te, z, np.zeros_like(Qh_te), T=400, pi_ood=0.0, schedule="id_only", seed=seed + 10 * sp_seed)
                        C_cf = st0.C_true.copy(); C_cf[133:, m_idx] *= 5.0
                        st_cf = StreamBatch(st0.indices, np.arange(400) >= 133, st0.Q_true, C_cf, st0.Q_hat, st0.C_hat, z[:400] if False else np.zeros(400), np.zeros((400, ds_ab.n_models)), f"ab_{mode_label}", 0.67, seed)
                        X_a = f_te["bicar_ctx"][st0.indices]
                        for mn in ab_methods:
                            if mn == "EWMA-PM+TrainP99-PM":
                                rg = StaticMultRiskGuard(ds_ab.n_models, p99_pm)
                                res = run_omega_v2_policy(st_cf, X_a, b, c0, pc, lam0, calibrator=build_calibrator("EWMA-PM", ds_ab.n_models, p_dim=19), risk_guard=rg, eta=0.02)
                                rows.append({
                                    "sub_suite": f"EV4A_AutoBench_{mode_label}", "dataset": "AutoBench-2026-10", "regime": f"5x_{target_m}",
                                    "scenario": f"AB_{mode_label}_5x_{target_m}", "split_seed": sp_seed, "backbone": bb, "budget_frac": bf,
                                    "seed": seed, "method": mn, "mean_quality": float(res["mean_quality"]), "post_quality": float(np.asarray(res["q_real"])[133:].mean()),
                                    "mean_cost": float(res["mean_cost"]), "budget_ratio": float(res["budget_ratio"]), "log_cost_mae_cal": float(res["log_cost_mae_cal"]),
                                    "dollar_mae_cal": float(res["dollar_mae_cal"]), "recovery_or_delay_steps": np.nan, "hard_cap_fallback_rate": float(res["hard_cap_fallback_rate"]),
                                })
                            else:
                                meta = {"sub_suite": f"EV4A_AutoBench_{mode_label}", "dataset": "AutoBench-2026-10", "regime": f"5x_{target_m}", "scenario": f"AB_{mode_label}_5x_{target_m}", "split_seed": sp_seed, "backbone": bb, "budget_frac": bf, "seed": seed}
                                rows.extend(_eval_unified_methods(st_cf, X_a, b, fold_stub, lam0, meta, (mn,), p99_guard=float(p99_glob), pre_post_split=133))

    # EV4B: Frontier Heavy-Tail Binding Budgets
    ds_fr, fr_in, fr_out, _, _ = load_llmrouterbench_frontier(return_tokens=True)
    fr_methods = ("EWMA-PM+NoGuard", "EWMA-PM+TrainP99", "EWMA-PM+ACI-Q90", "FTTC-Receipt-PM+NoGuard", "FTTC-Receipt-PM+TrainP99", "FTTC-Receipt-PM+ACI-Q90", "TrueC-PD")
    for sp_seed in (202, 303):
        sp = make_lodo_splits(ds_fr, "hle", seed=sp_seed)
        a1, _, _ = _pick_arms(ds_fr, sp["id_train"])
        scens = [("Frontier_Natural_Tight", False, "none", None, None, None), ("Frontier_5x_Tight", False, "sym5", a1, None, None)]
        r, _ = _run_token_tariff_suite_on_fold("EV4B_Frontier_HeavyTails", ds_fr, fr_in, fr_out, None, None, "hle", sp_seed, scens, fr_methods, T=800, bfs=(0.05, 0.10, 0.15), n_seeds=5)
        rows.extend(r)

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "ev4_sealed_heavy_tails.csv", index=False)
    print(f"[EV-4] Saved {len(df)} rows in {time.perf_counter() - t0:.1f}s", flush=True)
    return df


# ---------------------------------------------------------------------------
# Suite EV-5 (7-Budget Pareto + Clean Single-Thread CPU Timing & Memory)
# ---------------------------------------------------------------------------

def run_ev5() -> Tuple[pd.DataFrame, Dict[str, object]]:
    print("\n=== SUITE EV-5: 7-Budget Matched-Spend Pareto & Clean Two-Pass CPU Latency ===", flush=True)
    t0 = time.perf_counter()
    bfs = (0.05, 0.10, 0.15, 0.20, 0.30, 0.45, 0.60)
    pareto_methods = ("PD-Base", "EWMA-PM", "BiCaR-Shared", "BiCaR-Hier-Clip", "Agg-FS-PerModel", "Adaptive-EWMA-PM", "SignRun-EWMA", "Receipt-IO", "FTTC-Receipt-PM", "FTTC-Receipt-Shared", "EWMA-PM+ACI-Q90", "TrueC-PD")
    rows: List[Dict[str, object]] = []

    # 1. SPROUT 202 Combined LODO + asym_o3
    ds_sp, sp_in, sp_out, sp_pin, sp_pout = load_sprout_with_tokens()
    m_o3 = ds_sp.model_names.index("openai-o3-mini")
    r_sp, _ = _run_token_tariff_suite_on_fold("EV5_Pareto", ds_sp, sp_in, sp_out, sp_pin, sp_pout, "RAGBench", 202, [("SPROUT_202_Combined_LODO+asym", True, "asym_out5", m_o3, None, None)], pareto_methods, T=1000, bfs=bfs, n_seeds=3)
    rows.extend(r_sp)

    # 2. Sealed Frontier Combined HLE+asym & HLE_LODO
    ds_fr, fr_in, fr_out, _, _ = load_llmrouterbench_frontier(return_tokens=True)
    sp_fr = make_lodo_splits(ds_fr, "hle", seed=202)
    a1_fr, _, _ = _pick_arms(ds_fr, sp_fr["id_train"])
    r_fr, _ = _run_token_tariff_suite_on_fold("EV5_Pareto", ds_fr, fr_in, fr_out, None, None, "hle", 202, [("Frontier_202_Combined_HLE+asym", True, "asym_out5", a1_fr, None, None), ("Frontier_202_HLE_LODO", True, "none", None, None, None)], pareto_methods, T=1000, bfs=bfs, n_seeds=3)
    rows.extend(r_fr)

    # 3. RouterBench 202 MBPP Mixed (Tier-1 methods)
    ds_rb = load_routerbench(variant="0shot")
    rb_methods = ("PD-Base", "EWMA-PM", "BiCaR-Shared", "BiCaR-Hier-Clip", "Agg-FS-PerModel", "Adaptive-EWMA-PM", "SignRun-EWMA", "EWMA-PM+ACI-Q90", "TrueC-PD")
    fold_rb = prepare_fold_multi_backbone(ds_rb, "MBPP", 202, backbones=("ridge_dense", "hgb"))
    pc_r, c0_r, s0_r = fold_rb["prior_c"], fold_rb["c0"], fold_rb["s0"]
    for bb in ("ridge_dense", "hgb"):
        pr_r = fold_rb["preds_by_bb"][bb]
        for bf in bfs:
            b_r = float(pc_r[c0_r] + bf * (pc_r[s0_r] - pc_r[c0_r]))
            lam0_r = calibrate_static_lambda(pr_r["Qh_va"], pr_r["Ch_va"], fold_rb["C_va"], b_r, c0_r)
            p99_r = compute_train_p99_guard(fold_rb["C_va"], pr_r["Ch_va"], per_model=False)
            for seed in range(3):
                st_r, X_r = build_lodo_stream_for_bb(fold_rb, bb, T=1000, pi_ood=0.40, schedule="mixed_uniform", seed=seed + 2020)
                meta_r = {"sub_suite": "EV5_Pareto", "dataset": "RouterBench-0shot", "regime": "RB_202_MBPP_mixed", "scenario": f"EV5:RB_MBPP|bf={bf:.2f}", "split_seed": 202, "backbone": bb, "budget_frac": bf, "seed": seed}
                rows.extend(_eval_unified_methods(st_r, X_r, b_r, fold_rb, lam0_r, meta_r, rb_methods, p99_guard=p99_r))

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "ev5_pareto_matched_spend.csv", index=False)

    # Clean two-pass single-thread CPU latency & peak memory profiling
    sp_l = make_lodo_splits(ds_sp, "RAGBench", seed=202)
    tr, te = sp_l["id_train"][:3000], sp_l["id_test"][:1000]
    pf_lat = PromptFeaturizer(max_features=8000, svd_dim=40, ctx_svd_dim=8, random_state=202)
    f_tr = pf_lat.fit_transform_all(ds_sp.prompts[tr])
    t_f0 = time.perf_counter()
    f_te = pf_lat.transform_all(ds_sp.prompts[te])
    featurizer_ms = (time.perf_counter() - t_f0) * 1000.0 / len(te)

    offline_prof = {"featurizer_ms_per_q": float(featurizer_ms)}
    for p_name in ("Ridge-Dense", "Spline-Ridge", "GammaGLM-Dense", "HistGBR-LogSq", "HistGBR-Gamma"):
        mod = AlternativeCostPredictor(p_name, seed=202).fit(f_tr, ds_sp.C[tr])
        t_p0 = time.perf_counter()
        _ = mod.predict_cost(f_te)
        offline_prof[p_name] = {"fit_sec_3k": float(mod.fit_seconds), "pred_ms_per_q": float((time.perf_counter() - t_p0) * 1000.0 / len(te))}
    ft_m = FactorizedTokenCostPredictor(out_backbone="ridge", seed=202).fit(f_tr, sp_in[tr], sp_out[tr], sp_pin, sp_pout)
    t_fp0 = time.perf_counter()
    in_h_l, out_h_l, Ch_ft_l = ft_m.predict_tokens_and_cost(f_te)
    offline_prof["Factorized-Token-Ridge"] = {"fit_sec_3k": float(ft_m.fit_seconds), "pred_ms_per_q": float((time.perf_counter() - t_fp0) * 1000.0 / len(te))}

    q_mod = fit_fixed_quality_backbone(f_tr, ds_sp.Q[tr], backbone="ridge_dense", seed=202)
    Qh_l = predict_fixed_quality(q_mod, f_te)
    Ch_l = AlternativeCostPredictor("Ridge-Dense", seed=202).fit(f_tr, ds_sp.C[tr]).predict_cost(f_te)
    pc_l = ds_sp.C[tr].mean(0)
    c0_l, s0_l = int(np.argmin(pc_l)), int(np.argmax(ds_sp.Q[tr].mean(0)))
    b_l = float(pc_l[c0_l] + 0.20 * (pc_l[s0_l] - pc_l[c0_l]))
    st_lat_d = StreamBatch(np.arange(1000), np.zeros(1000, dtype=bool), ds_sp.Q[te], ds_sp.C[te], Qh_l, Ch_l, np.zeros(1000), np.zeros_like(Qh_l), "lat", 0.0, 202)
    st_lat_f = StreamBatch(np.arange(1000), np.zeros(1000, dtype=bool), ds_sp.Q[te], ds_sp.C[te], Qh_l, Ch_ft_l, np.zeros(1000), np.zeros_like(Qh_l), "lat", 0.0, 202)
    X_lat = f_te["bicar_ctx"]
    in_t_l, out_t_l = sp_in[te], sp_out[te]
    M_l, p_l = ds_sp.n_models, 19

    step_prof = {}
    for m_n in ("PD-Base", "EWMA-PM", "BiCaR-Shared", "BiCaR-Hier-Clip", "Agg-Equal-Log", "Agg-FS-PerModel", "Adaptive-EWMA-PM", "SignRun-EWMA", "Receipt-IO", "FTTC-Receipt-PM", "FTTC-Receipt-Shared", "FTTC-Receipt-PM+ACI-Q90"):
        if m_n == "BiCaR-Hier-Clip":
            fn = lambda: run_calibration_baseline(st_lat_d, b_l, c0_l, pc_l, 50.0, mode="bicar_hier_clipped", X_ctx=X_lat, pacer="pd_base", eta=0.02)
        elif m_n == "Agg-Equal-Log":
            fn = lambda: run_path_b_policy(st_lat_d, X_lat, b_l, c0_l, pc_l, 50.0, expert_names=("ewma_pm", "bicar_shared"), agg_rule="static_equal", agg_combine="log_space", agg_scope="global", eta=0.02)
        elif m_n == "Agg-FS-PerModel":
            fn = lambda: run_path_b_policy(st_lat_d, X_lat, b_l, c0_l, pc_l, 50.0, expert_names=("ewma_pm", "bicar_shared"), agg_rule="fixed_share", alpha_share=0.02, eta_w=2.0, agg_combine="log_space", agg_scope="per_model", eta=0.02)
        elif m_n in ("Receipt-IO", "FTTC-Receipt-PM", "FTTC-Receipt-Shared", "FTTC-Receipt-PM+ACI-Q90"):
            tmode = "receipt_io" if m_n == "Receipt-IO" else "fttc_receipt"
            sh = m_n == "FTTC-Receipt-Shared"
            use_aci = m_n.endswith("ACI-Q90")
            fn = lambda tm=tmode, s=sh, ua=use_aci: run_omega_v2_policy(
                st_lat_f, X_lat, b_l, c0_l, pc_l, 50.0,
                token_calibrator=FactorizedTokenTariffCalibrator(M_l, sp_pin, sp_pout, mode=tm, p_dim=p_l, shared_out_ctx=s),
                risk_guard=(ACIQuantileGuard(M_l, tau=0.90, eta_q=0.08) if ua else IdentityRiskGuard(M_l)),
                in_tok_true=in_t_l, out_tok_true=out_t_l, in_tok_hat=in_h_l, out_tok_hat=out_h_l, eta=0.02,
            )
        else:
            fn = lambda cn=m_n: run_omega_v2_policy(st_lat_d, X_lat, b_l, c0_l, pc_l, 50.0, calibrator=build_calibrator(cn, M_l, p_dim=p_l), eta=0.02)
        step_prof[m_n] = benchmark_step_latency_and_memory(fn, n_steps=1000, n_repeats=5)

    lat_summary = {"offline": offline_prof, "online_step": step_prof}
    (OUT_DIR / "ev5_latency_memory_clean.json").write_text(json.dumps(lat_summary, indent=2), encoding="utf-8")
    print(f"[EV-5] Saved {len(df)} Pareto rows & clean latency in {time.perf_counter() - t0:.1f}s", flush=True)
    return df, lat_summary


def main() -> None:
    t0 = time.perf_counter()
    verify_lock()
    if not (OUT_DIR / "ev1_nondev_offline_and_tier1.csv").exists():
        run_ev1()
    else:
        print("[EV-1] Resuming: reusing existing ev1_nondev_offline_and_tier1.csv", flush=True)
    if not (OUT_DIR / "ev2_nondev_token_tariff.csv").exists():
        run_ev2()
    else:
        print("[EV-2] Resuming: reusing existing ev2_nondev_token_tariff.csv", flush=True)
    if not (OUT_DIR / "ev3_sealed_prospective.csv").exists():
        _, ev3_meta = run_ev3()
    else:
        print("[EV-3] Resuming: reusing existing ev3_sealed_prospective.csv", flush=True)
        ev3_meta = {}
    if not (OUT_DIR / "ev4_sealed_heavy_tails.csv").exists():
        run_ev4()
    else:
        print("[EV-4] Resuming: reusing existing ev4_sealed_heavy_tails.csv", flush=True)
    _, ev5_lat = run_ev5()
    (OUT_DIR / "ev_metadata.json").write_text(json.dumps({"ev3": ev3_meta, "ev5_latency": ev5_lat}, indent=2), encoding="utf-8")
    print(f"\n=== ALL SUITES EV-1..EV-5 COMPLETE in {time.perf_counter() - t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
