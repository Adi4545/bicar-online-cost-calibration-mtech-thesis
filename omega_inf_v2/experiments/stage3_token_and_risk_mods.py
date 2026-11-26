#!/usr/bin/env python3
"""Stage 3 Controlled Dev Screening: Mod D (Token-Tariff) & Mod E (Uncertainty/Tail Guard).

STRICT QUARANTINE:
  - Uses ONLY split_seed=101 of SPROUT-o3mini and RouterBench-0shot, plus deterministic
    50% train / 25% dev fold of AutoBench-2026-10 (never touches final 25% fold).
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

from rescue.run_rescue_experiments import build_id_stream_for_bb, build_lodo_stream_for_bb, prepare_fold_multi_backbone
from src.data.loaders import load_autobench_contextual, load_routerbench, load_sprout_with_tokens, make_lodo_splits
from src.features.featurizer import PromptFeaturizer
from src.models.predictors import ExAnteRoutingPredictors
from src.routing.policies import StreamBatch, build_stream, calibrate_static_lambda, run_online_policy

from path_b.src.stats import price_cut_discovery_delay, shock_recovery_steps

from omega_inf_v2.src.calibrators_alt import build_calibrator
from omega_inf_v2.src.predictors_alt import AlternativeCostPredictor, FactorizedTokenCostPredictor, fit_fixed_quality_backbone, predict_fixed_quality
from omega_inf_v2.src.risk_control import ACIQuantileGuard, IdentityRiskGuard, StaticMultRiskGuard, compute_train_p99_guard
from omega_inf_v2.src.router_v2 import run_omega_v2_policy
from omega_inf_v2.src.token_calibrator import FactorizedTokenTariffCalibrator

OUT_DIR = ROOT / "omega_inf_v2" / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def run_track_3a_token_tariff() -> pd.DataFrame:
    print("  [Track 3A] Factorized Token-Tariff Calibration (SPROUT split 101)...", flush=True)
    ds_sp, sp_in, sp_out, sp_pin, sp_pout = load_sprout_with_tokens()
    sp = make_lodo_splits(ds_sp, "RAGBench", seed=101)
    tr, va, te, ood = sp["id_train"], sp["id_val"], sp["id_test"], sp["ood_test"]

    pf = PromptFeaturizer(max_features=10000, svd_dim=48, ctx_svd_dim=8, random_state=101)
    f_tr = pf.fit_transform_all(ds_sp.prompts[tr])
    f_va = pf.transform_all(ds_sp.prompts[va])
    f_te = pf.transform_all(ds_sp.prompts[te])
    f_ood = pf.transform_all(ds_sp.prompts[ood])

    prior_c = ds_sp.C[tr].mean(axis=0)
    prior_q = ds_sp.Q[tr].mean(axis=0)
    c0, s0 = int(np.argmin(prior_c)), int(np.argmax(prior_q))
    b = float(prior_c[c0] + 0.20 * (prior_c[s0] - prior_c[c0]))

    q_mod = fit_fixed_quality_backbone(f_tr, ds_sp.Q[tr], backbone="ridge_dense", alpha_q=3.0, seed=101)
    Qh_va, Qh_te, Qh_ood = predict_fixed_quality(q_mod, f_va), predict_fixed_quality(q_mod, f_te), predict_fixed_quality(q_mod, f_ood)

    dir_c_mod = AlternativeCostPredictor("Ridge-Dense", seed=101).fit(f_tr, ds_sp.C[tr])
    Ch_va, Ch_te, Ch_ood = dir_c_mod.predict_cost(f_va), dir_c_mod.predict_cost(f_te), dir_c_mod.predict_cost(f_ood)

    ft_mod = FactorizedTokenCostPredictor(out_backbone="ridge", seed=101).fit(f_tr, sp_in[tr], sp_out[tr], sp_pin, sp_pout)
    in_h_va, out_h_va, Ch_ft_va = ft_mod.predict_tokens_and_cost(f_va)
    in_h_te, out_h_te, Ch_ft_te = ft_mod.predict_tokens_and_cost(f_te)
    in_h_ood, out_h_ood, Ch_ft_ood = ft_mod.predict_tokens_and_cost(f_ood)

    lam0_dir = calibrate_static_lambda(Qh_va, Ch_va, ds_sp.C[va], b, c0)
    lam0_ft = calibrate_static_lambda(Qh_va, Ch_ft_va, ds_sp.C[va], b, c0)

    M = ds_sp.n_models
    T = 1000
    t_shock = T // 3
    m_4omini = ds_sp.model_names.index("openai-gpt-4o-mini")
    m_o3 = ds_sp.model_names.index("openai-o3-mini")
    m_4o = ds_sp.model_names.index("openai-gpt-4o")
    m_claude = ds_sp.model_names.index("aws-claude-3-5-sonnet-v1")

    scenarios = [
        ("SP_Stationary_ID", False, None, None, None),
        ("SP_RAGBench_LODO", True, None, None, None),
        ("SP_5x_gpt4omini", False, "sym5_4omini", m_4omini, None),
        ("SP_asym_out5x_o3mini", False, "asym_out5_o3", m_o3, None),
        ("SP_asym_in5x_4o", False, "asym_in5_4o", m_4o, None),
        ("SP_cut03_gpt4o", False, "cut03_4o", None, m_4o),
        ("SP_multi_prov_rev", False, "multi_rev", m_4omini, m_claude),
        ("SP_Combined_LODO+5x_4omini", True, "sym5_4omini", m_4omini, None),
        ("SP_Combined_LODO+asym_o3", True, "asym_out5_o3", m_o3, None),
    ]

    z_te, z_ood = np.zeros(len(te)), np.zeros(len(ood))
    e_te, e_ood = np.zeros_like(Qh_te), np.zeros_like(Qh_ood)
    rows: List[Dict[str, object]] = []

    for sname, is_lodo, shock_kind, h_arm, c_arm in scenarios:
        for seed in range(4):
            pi_ood = 0.40 if is_lodo else 0.0
            sched = "mixed_uniform" if is_lodo else "id_only"
            st_dir = build_stream(
                ds_sp.Q[te], ds_sp.C[te], Qh_te, Ch_te, z_te, e_te,
                ds_sp.Q[ood], ds_sp.C[ood], Qh_ood, Ch_ood, z_ood, e_ood,
                T=T, pi_ood=pi_ood, schedule=sched, seed=seed + 50,
            )
            idx = st_dir.indices
            ood_m = st_dir.is_ood
            id_m = ~ood_m
            in_true = np.empty((T, M), dtype=np.float64)
            out_true = np.empty((T, M), dtype=np.float64)
            in_hat = np.empty((T, M), dtype=np.float64)
            out_hat = np.empty((T, M), dtype=np.float64)
            C_hat_ft = np.empty((T, M), dtype=np.float64)
            X_ctx = np.empty((T, f_te["bicar_ctx"].shape[1]), dtype=np.float64)

            in_true[id_m], in_true[ood_m] = sp_in[te][idx[id_m]], sp_in[ood][idx[ood_m]]
            out_true[id_m], out_true[ood_m] = sp_out[te][idx[id_m]], sp_out[ood][idx[ood_m]]
            in_hat[id_m], in_hat[ood_m] = in_h_te[idx[id_m]], in_h_ood[idx[ood_m]]
            out_hat[id_m], out_hat[ood_m] = out_h_te[idx[id_m]], out_h_ood[idx[ood_m]]
            C_hat_ft[id_m], C_hat_ft[ood_m] = Ch_ft_te[idx[id_m]], Ch_ft_ood[idx[ood_m]]
            X_ctx[id_m], X_ctx[ood_m] = f_te["bicar_ctx"][idx[id_m]], f_ood["bicar_ctx"][idx[ood_m]]

            p_in_tr = np.tile(sp_pin, (T, 1))
            p_out_tr = np.tile(sp_pout, (T, 1))
            if shock_kind == "sym5_4omini":
                p_in_tr[t_shock:, m_4omini] *= 5.0
                p_out_tr[t_shock:, m_4omini] *= 5.0
            elif shock_kind == "asym_out5_o3":
                p_out_tr[t_shock:, m_o3] *= 5.0
            elif shock_kind == "asym_in5_4o":
                p_in_tr[t_shock:, m_4o] *= 5.0
            elif shock_kind == "cut03_4o":
                p_in_tr[t_shock:, m_4o] *= 0.30
                p_out_tr[t_shock:, m_4o] *= 0.30
            elif shock_kind == "multi_rev":
                p_out_tr[t_shock:, m_4omini] *= 3.0
                p_out_tr[t_shock:, m_o3] *= 2.0
                p_in_tr[t_shock:, m_claude] *= 0.40
                p_out_tr[t_shock:, m_claude] *= 0.40

            C_cf = (in_true * p_in_tr + out_true * p_out_tr) / 1_000_000.0
            is_post = ood_m if (is_lodo and shock_kind is None) else (np.arange(T) >= t_shock)
            st_cf_dir = StreamBatch(idx, is_post, st_dir.Q_true, C_cf, st_dir.Q_hat, st_dir.C_hat, st_dir.z_ood, st_dir.ens_std, sname, pi_ood, seed)
            st_cf_ft = StreamBatch(idx, is_post, st_dir.Q_true, C_cf, st_dir.Q_hat, C_hat_ft, st_dir.z_ood, st_dir.ens_std, sname, pi_ood, seed)

            methods = [
                ("PD-Base", "cal", "PD-Base", st_cf_dir, lam0_dir),
                ("EWMA-PM", "cal", "EWMA-PM", st_cf_dir, lam0_dir),
                ("BiCaR-Shared", "cal", "BiCaR-Shared", st_cf_dir, lam0_dir),
                ("Factorized-Offline+PD", "cal", "PD-Base", st_cf_ft, lam0_ft),
                ("Receipt-Scalar", "tok", ("receipt_scalar", False, "none"), st_cf_ft, lam0_ft),
                ("Receipt-IO", "tok", ("receipt_io", False, "none"), st_cf_ft, lam0_ft),
                ("FTTC-Receipt-PM", "tok", ("fttc_receipt", False, "none"), st_cf_ft, lam0_ft),
                ("FTTC-Receipt-CUSUM", "tok", ("fttc_receipt", False, "cusum"), st_cf_ft, lam0_ft),
                ("FTTC-Receipt-SignRun", "tok", ("fttc_receipt", False, "signrun"), st_cf_ft, lam0_ft),
                ("FTTC-Receipt-Shared", "tok", ("fttc_receipt", True, "none"), st_cf_ft, lam0_ft),
                ("FTTC-KnownTariff+OutTok", "tok", ("fttc_known_tariff", False, "none"), st_cf_ft, lam0_ft),
                ("TrueC-PD", "truec", None, st_cf_dir, lam0_dir),
            ]
            split_t = t_shock if shock_kind is not None else 0
            for mname, kind, cfg, st_use, l0 in methods:
                if kind == "truec":
                    res = run_online_policy(st_use, b, c0, s0, prior_q, prior_c, l0, policy_type="pd_base", eta=0.02, use_realized_cost_leakage=True)
                    log_mae = 0.0
                    usd_mae = 0.0
                elif kind == "cal":
                    res = run_omega_v2_policy(st_use, X_ctx, b, c0, prior_c, l0, calibrator=build_calibrator(cfg, M, p_dim=19), eta=0.02)
                    log_mae = float(res["log_cost_mae_cal"])
                    usd_mae = float(res["dollar_mae_cal"])
                else:
                    tmode, sh_ctx, r_mode = cfg
                    tc = FactorizedTokenTariffCalibrator(M, sp_pin, sp_pout, mode=tmode, p_dim=19, shared_out_ctx=sh_ctx, out_reset_mode=r_mode)
                    res = run_omega_v2_policy(
                        st_use, X_ctx, b, c0, prior_c, l0,
                        token_calibrator=tc,
                        in_tok_true=in_true, out_tok_true=out_true, in_tok_hat=in_hat, out_tok_hat=out_hat,
                        p_in_known=p_in_tr if tmode == "fttc_known_tariff" else None,
                        p_out_known=p_out_tr if tmode == "fttc_known_tariff" else None,
                        eta=0.02,
                    )
                    log_mae = float(res["log_cost_mae_cal"])
                    usd_mae = float(res["dollar_mae_cal"])

                qr = np.asarray(res.get("q_real", res.get("q_realized")), dtype=np.float64)
                chosen = np.asarray(res["chosen"], dtype=np.int64)
                post_q = float(qr[split_t:].mean())
                rec = np.nan
                if h_arm is not None:
                    rec = float(shock_recovery_steps(chosen, h_arm, t_shock))
                elif c_arm is not None:
                    rec = float(price_cut_discovery_delay(chosen, c_arm, t_shock))
                rows.append({
                    "track": "Track3A_TokenTariff",
                    "dataset": "SPROUT:RAGBench_101",
                    "scenario": sname,
                    "backbone": "ridge_dense",
                    "budget_frac": 0.20,
                    "method": mname,
                    "seed": seed,
                    "mean_quality": float(res["mean_quality"]),
                    "post_quality": post_q,
                    "budget_ratio": float(res["budget_ratio"]),
                    "log_cost_mae_cal": log_mae,
                    "dollar_mae_cal": usd_mae,
                    "recovery_or_delay_steps": rec,
                    "hard_cap_fallback_rate": float(res.get("hard_cap_fallback_rate", 0.0)),
                })
    return pd.DataFrame(rows)


def run_track_3b_risk_guards() -> pd.DataFrame:
    print("  [Track 3B] Uncertainty-Aware Budget & Tail Guards (AutoBench Dev25 + SPROUT/RB 101)...", flush=True)
    rows: List[Dict[str, object]] = []

    # 1. AutoBench deterministic 50/25/25 (ONLY train + dev25!)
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

    for bb in ("ridge_dense", "hgb"):
        pred = ExAnteRoutingPredictors(backbone=bb, alpha_q=10.0, alpha_c=10.0, n_ensemble=1, random_state=101).fit(f_tr, ds_ab.Q[ab_tr], ds_ab.C[ab_tr])
        Qh_va, Ch_va, Ch_tr = pred.predict_quality(f_va), pred.predict_cost(f_va), pred.predict_cost(f_tr)
        Qh_dv, Ch_dv = pred.predict_quality(f_dv), pred.predict_cost(f_dv)
        p99_g = compute_train_p99_guard(ds_ab.C[ab_tr], Ch_tr, per_model=False)
        Ch_ucb05_va, Ch_ucb05_dv = pred.predict_cost(f_va, ucb_kappa=0.5), pred.predict_cost(f_dv, ucb_kappa=0.5)
        Ch_ucb10_va, Ch_ucb10_dv = pred.predict_cost(f_va, ucb_kappa=1.0), pred.predict_cost(f_dv, ucb_kappa=1.0)

        qhgb80_va, qhgb80_dv = Ch_va, Ch_dv
        if bb == "hgb":
            q80_mod = AlternativeCostPredictor("HistGBR-LogQ80", seed=101).fit(f_tr, ds_ab.C[ab_tr])
            qhgb80_va, qhgb80_dv = q80_mod.predict_cost(f_va), q80_mod.predict_cost(f_dv)

        for bf in (0.15, 0.25, 0.40):
            b_a = float(pc_a[c0_a] + bf * (pc_a[s0_a] - pc_a[c0_a]))
            lam0 = calibrate_static_lambda(Qh_va, Ch_va, ds_ab.C[ab_va], b_a, c0_a)
            lam0_u05 = calibrate_static_lambda(Qh_va, Ch_ucb05_va, ds_ab.C[ab_va], b_a, c0_a)
            lam0_u10 = calibrate_static_lambda(Qh_va, Ch_ucb10_va, ds_ab.C[ab_va], b_a, c0_a)
            lam0_q80 = calibrate_static_lambda(Qh_va, qhgb80_va, ds_ab.C[ab_va], b_a, c0_a)

            for target_m in ("Deepseek-v4-flash-0731", "Gpt-5.6-luna"):
                m_idx = ds_ab.model_names.index(target_m)
                for seed in range(5):
                    z_a = np.zeros(len(ab_dev))
                    st0 = build_stream(ds_ab.Q[ab_dev], ds_ab.C[ab_dev], Qh_dv, Ch_dv, z_a, np.zeros_like(Qh_dv), ds_ab.Q[ab_dev], ds_ab.C[ab_dev], Qh_dv, Ch_dv, z_a, np.zeros_like(Qh_dv), T=400, pi_ood=0.0, schedule="id_only", seed=seed + 600)
                    C_cf = st0.C_true.copy()
                    C_cf[133:, m_idx] *= 5.0
                    st_cf = StreamBatch(st0.indices, np.arange(400) >= 133, st0.Q_true, C_cf, st0.Q_hat, st0.C_hat, st0.z_ood, st0.ens_std, "ab_5x", 0.67, st0.seed)
                    X_a = f_dv["bicar_ctx"][st0.indices]

                    configs = [
                        ("EWMA-PM+NoGuard", "EWMA-PM", lambda: IdentityRiskGuard(M_ab), st_cf, lam0),
                        ("EWMA-PM+TrainP99", "EWMA-PM", lambda: StaticMultRiskGuard(M_ab, p99_g), st_cf, lam0),
                        ("EWMA-PM+ACI-Q85", "EWMA-PM", lambda: ACIQuantileGuard(M_ab, tau=0.85, eta_q=0.08), st_cf, lam0),
                        ("EWMA-PM+ACI-Q90", "EWMA-PM", lambda: ACIQuantileGuard(M_ab, tau=0.90, eta_q=0.08), st_cf, lam0),
                        ("EWMA-PM+ACI-Q95", "EWMA-PM", lambda: ACIQuantileGuard(M_ab, tau=0.95, eta_q=0.08), st_cf, lam0),
                        ("BiCaR-Shared+NoGuard", "BiCaR-Shared", lambda: IdentityRiskGuard(M_ab), st_cf, lam0),
                        ("BiCaR-Shared+ACI-Q90", "BiCaR-Shared", lambda: ACIQuantileGuard(M_ab, tau=0.90, eta_q=0.08), st_cf, lam0),
                        ("PD-Base+ACI-Q90", "PD-Base", lambda: ACIQuantileGuard(M_ab, tau=0.90, eta_q=0.08), st_cf, lam0),
                        ("Static-UCB-K05+EWMA", "EWMA-PM", lambda: IdentityRiskGuard(M_ab), StreamBatch(st0.indices, st_cf.is_ood, st_cf.Q_true, C_cf, st_cf.Q_hat, Ch_ucb05_dv[st0.indices], st0.z_ood, st0.ens_std, "u05", 0.67, seed), lam0_u05),
                        ("Static-UCB-K10+EWMA", "EWMA-PM", lambda: IdentityRiskGuard(M_ab), StreamBatch(st0.indices, st_cf.is_ood, st_cf.Q_true, C_cf, st_cf.Q_hat, Ch_ucb10_dv[st0.indices], st0.z_ood, st0.ens_std, "u10", 0.67, seed), lam0_u10),
                    ]
                    if bb == "hgb":
                        configs.append(("HistGBR-Q80+EWMA", "EWMA-PM", lambda: IdentityRiskGuard(M_ab), StreamBatch(st0.indices, st_cf.is_ood, st_cf.Q_true, C_cf, st_cf.Q_hat, qhgb80_dv[st0.indices], st0.z_ood, st0.ens_std, "q80", 0.67, seed), lam0_q80))

                    for label, cal_n, g_fn, st_u, l0 in configs:
                        res = run_omega_v2_policy(st_u, X_a, b_a, c0_a, pc_a, l0, calibrator=build_calibrator(cal_n, M_ab, p_dim=X_a.shape[1] + 1), risk_guard=g_fn(), eta=0.02)
                        rows.append({
                            "track": "Track3B_RiskGuard",
                            "dataset": "AutoBench_Dev25",
                            "scenario": f"5x_{target_m}",
                            "backbone": bb,
                            "budget_frac": bf,
                            "method": label,
                            "seed": seed,
                            "mean_quality": float(res["mean_quality"]),
                            "post_quality": float(np.asarray(res["q_real"])[133:].mean()),
                            "budget_ratio": float(res["budget_ratio"]),
                            "log_cost_mae_cal": float(res["log_cost_mae_cal"]),
                            "dollar_mae_cal": float(res["dollar_mae_cal"]),
                            "recovery_or_delay_steps": np.nan,
                            "hard_cap_fallback_rate": float(res["hard_cap_fallback_rate"]),
                        })

    # 2. Light-tail safety tax check on SPROUT 5x hike & RB:MBPP mixed (split 101)
    ds_sp, sp_in, sp_out, sp_pin, sp_pout = load_sprout_with_tokens()
    sp_fold = prepare_fold_multi_backbone(ds_sp, "RAGBench", 101, backbones=("ridge_dense",), in_tok=sp_in, out_tok=sp_out)
    pc_s, c0_s, s0_s = sp_fold["prior_c"], sp_fold["c0"], sp_fold["s0"]
    pr_s = sp_fold["preds_by_bb"]["ridge_dense"]
    b_s = float(pc_s[c0_s] + 0.20 * (pc_s[s0_s] - pc_s[c0_s]))
    lam0_s = calibrate_static_lambda(pr_s["Qh_va"], pr_s["Ch_va"], sp_fold["C_va"], b_s, c0_s)
    m_4omini = ds_sp.model_names.index("openai-gpt-4o-mini")
    p99_sp = compute_train_p99_guard(sp_fold["C_va"], pr_s["Ch_va"], per_model=False)

    ds_rb = load_routerbench(variant="0shot")
    rb_fold = prepare_fold_multi_backbone(ds_rb, "MBPP", 101, backbones=("ridge_dense",))
    pc_r, c0_r, s0_r = rb_fold["prior_c"], rb_fold["c0"], rb_fold["s0"]
    pr_r = rb_fold["preds_by_bb"]["ridge_dense"]
    b_r = float(pc_r[c0_r] + 0.20 * (pc_r[s0_r] - pc_r[c0_r]))
    lam0_r = calibrate_static_lambda(pr_r["Qh_va"], pr_r["Ch_va"], rb_fold["C_va"], b_r, c0_r)
    p99_rb = compute_train_p99_guard(rb_fold["C_va"], pr_r["Ch_va"], per_model=False)

    for seed in range(5):
        st_b, X_s = build_id_stream_for_bb(sp_fold, "ridge_dense", T=1000, seed=seed + 700)
        C_s = st_b.C_true.copy()
        C_s[333:, m_4omini] *= 5.0
        st_sp5 = StreamBatch(st_b.indices, np.arange(1000) >= 333, st_b.Q_true, C_s, st_b.Q_hat, st_b.C_hat, st_b.z_ood, st_b.ens_std, "sp5x", 0.67, seed)
        M_sp = ds_sp.n_models
        for label, g_fn in [
            ("EWMA-PM+NoGuard", lambda: IdentityRiskGuard(M_sp)),
            ("EWMA-PM+TrainP99", lambda: StaticMultRiskGuard(M_sp, p99_sp)),
            ("EWMA-PM+ACI-Q90", lambda: ACIQuantileGuard(M_sp, tau=0.90, eta_q=0.08)),
            ("EWMA-PM+ACI-Q95", lambda: ACIQuantileGuard(M_sp, tau=0.95, eta_q=0.08)),
        ]:
            res = run_omega_v2_policy(st_sp5, X_s, b_s, c0_s, pc_s, lam0_s, calibrator=build_calibrator("EWMA-PM", M_sp, p_dim=19), risk_guard=g_fn(), eta=0.02)
            rows.append({
                "track": "Track3B_RiskGuard", "dataset": "SPROUT_101", "scenario": "SP_5x_gpt4omini", "backbone": "ridge_dense", "budget_frac": 0.20,
                "method": label, "seed": seed, "mean_quality": float(res["mean_quality"]), "post_quality": float(np.asarray(res["q_real"])[333:].mean()),
                "budget_ratio": float(res["budget_ratio"]), "log_cost_mae_cal": float(res["log_cost_mae_cal"]), "dollar_mae_cal": float(res["dollar_mae_cal"]),
                "recovery_or_delay_steps": np.nan, "hard_cap_fallback_rate": float(res["hard_cap_fallback_rate"]),
            })

        st_rb, X_r = build_lodo_stream_for_bb(rb_fold, "ridge_dense", T=1000, pi_ood=0.40, schedule="mixed_uniform", seed=seed + 700)
        M_rb = ds_rb.n_models
        for label, cal_n, g_fn in [
            ("BiCaR-Shared+NoGuard", "BiCaR-Shared", lambda: IdentityRiskGuard(M_rb)),
            ("BiCaR-Shared+TrainP99", "BiCaR-Shared", lambda: StaticMultRiskGuard(M_rb, p99_rb)),
            ("BiCaR-Shared+ACI-Q90", "BiCaR-Shared", lambda: ACIQuantileGuard(M_rb, tau=0.90, eta_q=0.08)),
            ("BiCaR-Shared+ACI-Q95", "BiCaR-Shared", lambda: ACIQuantileGuard(M_rb, tau=0.95, eta_q=0.08)),
        ]:
            res = run_omega_v2_policy(st_rb, X_r, b_r, c0_r, pc_r, lam0_r, calibrator=build_calibrator(cal_n, M_rb, p_dim=19), risk_guard=g_fn(), eta=0.02)
            rows.append({
                "track": "Track3B_RiskGuard", "dataset": "RouterBench_101", "scenario": "RB_MBPP_mixed", "backbone": "ridge_dense", "budget_frac": 0.20,
                "method": label, "seed": seed, "mean_quality": float(res["mean_quality"]), "post_quality": float(res["mean_quality"]),
                "budget_ratio": float(res["budget_ratio"]), "log_cost_mae_cal": float(res["log_cost_mae_cal"]), "dollar_mae_cal": float(res["dollar_mae_cal"]),
                "recovery_or_delay_steps": np.nan, "hard_cap_fallback_rate": float(res["hard_cap_fallback_rate"]),
            })

    return pd.DataFrame(rows)


def main() -> None:
    t0 = time.perf_counter()
    print("=== STAGE 3 DEV SCREENING: Token-Tariff & Risk-Guard Modifications ===", flush=True)
    df3a = run_track_3a_token_tariff()
    df3b = run_track_3b_risk_guards()
    df = pd.concat([df3a, df3b], ignore_index=True)
    df.to_csv(OUT_DIR / "dev_stage3_token_and_risk.csv", index=False)
    print(f"[STAGE 3] Saved {len(df)} rows (3A={len(df3a)}, 3B={len(df3b)}) in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
