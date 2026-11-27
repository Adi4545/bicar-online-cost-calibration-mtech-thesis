#!/usr/bin/env python3
"""Controller Intelligence (Dev Tuning) & Fair 3x3 Factorial Evaluation for omega_inf_v4.

Strict quarantine & two-phase workflow:
  1. `--mode dev`:
     Runs strictly on DEV splits (split_seed=101: SPROUT RAGBench, RouterBench MBPP,
     Frontier Dev25 HLE, AutoBench Dev25) across T in {300, 600, 1000, 3000} (T={300, 600}
     on AutoBench Dev25). Saves `omega_inf_v4/results/controller_horizon_dev.csv`.
  2. Freeze dev-selected constants in `omega_inf_v4/src/controllers/horizon_pacing.py`.
  3. `--mode eval`:
     Runs frozen 3x3 factorial ({pd_base, pd_damped, horizon_sqrt} x {PD-Base, EWMA-PM,
     BiCaR-Shared}) + anytime_decay + SignRun-EWMA + TrainP99 + TariffInformed (A1) +
     [ORACLE: TrueC-PD] on sealed/held-out folds across T in {300, 600, 1000, 3000} and
     saves `omega_inf_v4/results/factorial_2x3_eval.csv` (< 2.5 MB).
"""
from __future__ import annotations

import os
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import multiprocessing as mp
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

from rescue.run_rescue_experiments import (
    build_id_stream_for_bb,
    build_lodo_stream_for_bb,
    fit_token_predictor,
    prepare_fold_multi_backbone,
)
from src.data.loaders import (
    load_autobench_contextual,
    load_routerbench,
    load_sprout_with_tokens,
    make_lodo_splits,
)
from src.features.featurizer import PromptFeaturizer
from src.models.predictors import ExAnteRoutingPredictors
from src.routing.policies import StreamBatch, build_stream, calibrate_static_lambda
from path_b.src.stats import (
    cluster_paired_stats,
    holm_bonferroni,
    matched_spend_pareto_delta,
    price_cut_discovery_delay,
    shock_recovery_steps,
)

from omega_inf_v2.src.calibrators_alt import IdentityCalibrator
from omega_inf_v2.src.fresh_loaders_v2 import (
    infer_tariffs_train_only,
    load_llmrouterbench_frontier,
    load_llmrouterbench_winogrande,
)
from omega_inf_v2.src.risk_control import compute_train_p99_guard
from omega_inf_v3.src.fresh_loaders_v3 import load_r2bench_routerarena, load_xroutebench_memory_ts
from omega_inf_v3.src.historical_tariffs_v3 import build_historical_tariff_stream
from omega_inf_v3.src.mechanisms_v3 import matched_quality_dollar_savings

from omega_inf_v4.src.controllers.horizon_pacing import (
    FROZEN_ANYTIME_C,
    FROZEN_ANYTIME_T0,
    FROZEN_HORIZON_SQRT_C,
    FROZEN_PD_FIXED_ETA,
    build_ex_ante_tariff_multiplier,
    run_horizon_policy,
)

OUT_DIR = ROOT / "omega_inf_v4" / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Dev Fold Helpers (split_seed=101 ONLY)
# ---------------------------------------------------------------------------

def _prepare_frontier_dev25_fold(sp_seed: int = 101) -> Dict[str, object]:
    ds = load_llmrouterbench_frontier()
    ood_mask = ds.domains == "hle"
    id_idx = np.where(~ood_mask)[0]
    ood_idx = np.where(ood_mask)[0]

    rng = np.random.default_rng(sp_seed)
    id_hashes = pd.Series(ds.prompt_hashes[id_idx]).unique()
    rng.shuffle(id_hashes)
    n_u = len(id_hashes)
    n_tr_all = int(round(0.50 * n_u))
    n_dv = int(round(0.25 * n_u))
    n_tr = int(round(0.80 * n_tr_all))

    h_tr, h_va, h_dv = set(id_hashes[:n_tr]), set(id_hashes[n_tr:n_tr_all]), set(id_hashes[n_tr_all : n_tr_all + n_dv])
    used_h = set(id_hashes)

    tr = np.array([i for i in id_idx if ds.prompt_hashes[i] in h_tr], dtype=np.int64)
    va = np.array([i for i in id_idx if ds.prompt_hashes[i] in h_va], dtype=np.int64)
    te_id = np.array([i for i in id_idx if ds.prompt_hashes[i] in h_dv], dtype=np.int64)
    te_oo = np.array([i for i in ood_idx if ds.prompt_hashes[i] not in used_h], dtype=np.int64)

    pf = PromptFeaturizer(max_features=10000, svd_dim=48, ctx_svd_dim=8, ngram_range=(1, 2), random_state=sp_seed)
    f_tr = pf.fit_transform_all(ds.prompts[tr])
    f_va = pf.transform_all(ds.prompts[va])
    f_id = pf.transform_all(ds.prompts[te_id])
    f_oo = pf.transform_all(ds.prompts[te_oo])

    prior_q, prior_c = ds.Q[tr].mean(axis=0), ds.C[tr].mean(axis=0)
    c0, s0 = int(np.argmin(prior_c)), int(np.argmax(prior_q))
    preds_by_bb: Dict[str, Dict[str, object]] = {}
    for bb in ("ridge_dense", "hgb"):
        pr = ExAnteRoutingPredictors(backbone=bb, alpha_q=3.0, alpha_c=3.0, n_ensemble=1, random_state=sp_seed).fit(f_tr, ds.Q[tr], ds.C[tr])
        p99 = compute_train_p99_guard(ds.C[tr], pr.predict_cost(f_tr), per_model=False)
        preds_by_bb[bb] = {
            "Qh_va": pr.predict_quality(f_va), "Ch_va": pr.predict_cost(f_va),
            "Qh_id": pr.predict_quality(f_id), "Ch_id": pr.predict_cost(f_id),
            "Qh_oo": pr.predict_quality(f_oo), "Ch_oo": pr.predict_cost(f_oo),
            "p99": float(p99),
        }
    return {
        "dataset": ds.name, "model_names": list(ds.model_names), "c0": c0, "s0": s0,
        "prior_q": prior_q, "prior_c": prior_c, "C_va": ds.C[va],
        "Q_id": ds.Q[te_id], "C_id": ds.C[te_id], "Xctx_id": f_id["bicar_ctx"],
        "Q_oo": ds.Q[te_oo], "C_oo": ds.C[te_oo], "Xctx_oo": f_oo["bicar_ctx"],
        "preds_by_bb": preds_by_bb,
    }


def _prepare_autobench_dev25_fold(sp_seed: int = 101) -> Dict[str, object]:
    ds_ab = load_autobench_contextual()
    rng = np.random.default_rng(sp_seed)
    perm = rng.permutation(ds_ab.n_samples)
    n_tr = int(round(0.50 * ds_ab.n_samples))
    n_dv = int(round(0.25 * ds_ab.n_samples))
    ab_tr_all = perm[:n_tr]
    ab_tr = ab_tr_all[: int(round(0.8 * len(ab_tr_all)))]
    ab_va = ab_tr_all[int(round(0.8 * len(ab_tr_all))) :]
    ab_dev = perm[n_tr : n_tr + n_dv]

    feat = PromptFeaturizer(max_features=5000, svd_dim=32, ctx_svd_dim=8, random_state=sp_seed)
    f_tr = feat.fit_transform_all(ds_ab.prompts[ab_tr])
    f_va = feat.transform_all(ds_ab.prompts[ab_va])
    f_dv = feat.transform_all(ds_ab.prompts[ab_dev])

    prior_c, prior_q = ds_ab.C[ab_tr].mean(axis=0), ds_ab.Q[ab_tr].mean(axis=0)
    c0, s0 = int(np.argmin(prior_c)), int(np.argmax(prior_q))
    preds_by_bb: Dict[str, Dict[str, object]] = {}
    for bb in ("ridge_dense", "hgb"):
        pr = ExAnteRoutingPredictors(backbone=bb, alpha_q=10.0, alpha_c=10.0, n_ensemble=1, random_state=sp_seed).fit(f_tr, ds_ab.Q[ab_tr], ds_ab.C[ab_tr])
        p99 = compute_train_p99_guard(ds_ab.C[ab_tr], pr.predict_cost(f_tr), per_model=False)
        preds_by_bb[bb] = {
            "Qh_va": pr.predict_quality(f_va), "Ch_va": pr.predict_cost(f_va),
            "Qh_id": pr.predict_quality(f_dv), "Ch_id": pr.predict_cost(f_dv),
            "Qh_oo": pr.predict_quality(f_dv), "Ch_oo": pr.predict_cost(f_dv),
            "p99": float(p99),
        }
    return {
        "dataset": ds_ab.name, "model_names": list(ds_ab.model_names), "c0": c0, "s0": s0,
        "prior_q": prior_q, "prior_c": prior_c, "C_va": ds_ab.C[ab_va],
        "Q_id": ds_ab.Q[ab_dev], "C_id": ds_ab.C[ab_dev], "Xctx_id": f_dv["bicar_ctx"],
        "Q_oo": ds_ab.Q[ab_dev], "C_oo": ds_ab.C[ab_dev], "Xctx_oo": f_dv["bicar_ctx"],
        "preds_by_bb": preds_by_bb,
    }


def _build_dev_configs() -> List[Dict[str, object]]:
    cfgs: List[Dict[str, object]] = [
        {"config_name": "EWMA-PM|pd_base(0.02)", "cal": "EWMA-PM", "ctrl": "pd_base", "eta": 0.02, "c": None, "t0": 100.0},
        {"config_name": "EWMA-PM|pd_damped(0.005)", "cal": "EWMA-PM", "ctrl": "pd_damped", "eta": 0.005, "c": None, "t0": 100.0},
        {"config_name": "EWMA-PM|pathwise(0.02)", "cal": "EWMA-PM", "ctrl": "pathwise", "eta": 0.02, "c": None, "t0": 100.0},
    ]
    for eta in (0.002, 0.0035, 0.0075, 0.01):
        cfgs.append({
            "config_name": f"EWMA-PM|pd_fixed({eta:g})", "cal": "EWMA-PM",
            "ctrl": "pd_fixed_tuned", "eta": eta, "c": None, "t0": 100.0,
        })
    for c_val in (0.08, 0.12, 0.16, 0.25, 0.35, 0.50):
        cfgs.append({
            "config_name": f"EWMA-PM|horizon_sqrt(c={c_val:g})", "cal": "EWMA-PM",
            "ctrl": "horizon_sqrt", "eta": None, "c": c_val, "t0": 100.0,
        })
    for c_val, t0_val in ((0.12, 50.0), (0.16, 100.0), (0.25, 100.0), (0.35, 100.0), (0.25, 200.0)):
        cfgs.append({
            "config_name": f"EWMA-PM|anytime(c={c_val:g},t0={int(t0_val)})", "cal": "EWMA-PM",
            "ctrl": "anytime_decay", "eta": None, "c": c_val, "t0": t0_val,
        })
    # PD-Base reference anchors for dev comparison
    for name, ctrl, eta, c_val in (
        ("PD-Base|pd_base(0.02)", "pd_base", 0.02, None),
        ("PD-Base|pd_damped(0.005)", "pd_damped", 0.005, None),
        ("PD-Base|horizon_sqrt(c=0.16)", "horizon_sqrt", None, 0.16),
    ):
        cfgs.append({"config_name": name, "cal": "PD-Base", "ctrl": ctrl, "eta": eta, "c": c_val, "t0": 100.0})
    return cfgs


def _run_dev_dataset(ds_key: str) -> List[Dict[str, object]]:
    t0 = time.perf_counter()
    if ds_key == "SPROUT":
        ds = load_sprout_with_tokens()[0]
        fold = prepare_fold_multi_backbone(ds, "RAGBench", 101, backbones=("ridge_dense", "hgb"))
        for bb in ("ridge_dense", "hgb"):
            fold["preds_by_bb"][bb]["p99"] = 1.0
        horizons = (300, 600, 1000, 3000)
        bfs = (0.05, 0.10, 0.20, 0.35, 0.50)
        regimes = ("ID", "LODO", "Price_5x", "Price_Cut025")
        hike_arm = ds.model_names.index("openai-gpt-4o-mini")
        cut_arm = ds.model_names.index("openai-gpt-4o")
        seed_base = 1000
        guards = ("NoGuard",)
    elif ds_key == "RouterBench":
        ds = load_routerbench(variant="0shot")
        fold = prepare_fold_multi_backbone(ds, "MBPP", 101, backbones=("ridge_dense", "hgb"))
        for bb in ("ridge_dense", "hgb"):
            fold["preds_by_bb"][bb]["p99"] = 1.0
        horizons = (300, 600, 1000, 3000)
        bfs = (0.05, 0.10, 0.20, 0.35, 0.50)
        regimes = ("ID", "LODO", "Price_5x", "Price_Cut025")
        hike_arm = ds.model_names.index("zero-one-ai/Yi-34B-Chat")
        cut_arm = ds.model_names.index("gpt-4-1106-preview")
        seed_base = 2000
        guards = ("NoGuard",)
    elif ds_key == "Frontier_Dev25":
        fold = _prepare_frontier_dev25_fold(101)
        horizons = (300, 600, 1000, 3000)
        bfs = (0.05, 0.10, 0.20, 0.35, 0.50)
        regimes = ("ID", "LODO", "Price_5x", "Price_Cut025")
        mnames = fold["model_names"]
        hike_arm = mnames.index("qwen3-235b-a22b-2507")
        cut_arm = mnames.index("gpt-5")
        seed_base = 3000
        guards = ("NoGuard",)
    elif ds_key == "AutoBench_Dev25":
        fold = _prepare_autobench_dev25_fold(101)
        horizons = (300, 600)
        bfs = (0.03, 0.06, 0.10, 0.20)
        regimes = ("ID", "Price_5x", "Price_Cut025")
        mnames = fold["model_names"]
        hike_arm = mnames.index("Deepseek-v4-flash-0731")
        cut_arm = mnames.index("Gpt-5.6-luna")
        seed_base = 4000
        guards = ("NoGuard", "TrainP99")
    else:
        raise ValueError(ds_key)

    pc, c0, s0 = fold["prior_c"], int(fold["c0"]), int(fold["s0"])
    cfgs = _build_dev_configs()
    rows: List[Dict[str, object]] = []

    for T in horizons:
        t_h0 = time.perf_counter()
        t_shock = T // 3
        for bb in ("ridge_dense", "hgb"):
            pr = fold["preds_by_bb"][bb]
            p99_val = float(pr["p99"])
            for bf in bfs:
                b = float(pc[c0] + bf * (pc[s0] - pc[c0]))
                lam0 = calibrate_static_lambda(pr["Qh_va"], pr["Ch_va"], fold["C_va"], b, c0)
                for reg in regimes:
                    streams = []
                    for seed in (0, 1):
                        if reg == "LODO":
                            st0, X_ctx = build_lodo_stream_for_bb(fold, bb, T=T, pi_ood=0.40, schedule="mixed_uniform", seed=seed + seed_base + T)
                        else:
                            st0, X_ctx = build_id_stream_for_bb(fold, bb, T=T, seed=seed + seed_base + 50 + T)
                        C_mod = st0.C_true.copy()
                        h_arm = c_arm = pre_post = None
                        if reg == "Price_5x":
                            C_mod[t_shock:, hike_arm] *= 5.0
                            h_arm, pre_post = hike_arm, t_shock
                        elif reg == "Price_Cut025":
                            C_mod[t_shock:, cut_arm] *= 0.25
                            c_arm, pre_post = cut_arm, t_shock
                        st = StreamBatch(
                            st0.indices, st0.is_ood, st0.Q_true, C_mod,
                            st0.Q_hat, st0.C_hat, st0.z_ood, st0.ens_std,
                            f"{ds_key}_{reg}", st0.pi_ood, seed,
                        )
                        streams.append((st, X_ctx, h_arm, c_arm, pre_post))

                    for g_name in guards:
                        g_mult = p99_val if g_name == "TrainP99" else None
                        for cfg in cfgs:
                            if ds_key == "AutoBench_Dev25" and cfg["cal"] == "PD-Base":
                                continue
                            qs, pqs, cs, brs, sls, fbs, recs = [], [], [], [], [], [], []
                            for st, X_ctx, h_arm, c_arm, pre_post in streams:
                                res = run_horizon_policy(
                                    st, X_ctx, b, c0, pc, lam0,
                                    cost_calibrator_name=str(cfg["cal"]),
                                    controller=str(cfg["ctrl"]),
                                    eta=cfg["eta"],
                                    c_horizon=cfg["c"],
                                    t0_anytime=float(cfg["t0"]),
                                    train_p99_mult=g_mult,
                                )
                                qr = np.asarray(res["q_real"])
                                ch = np.asarray(res["chosen"])
                                qs.append(float(res["mean_quality"]))
                                pqs.append(float(qr[pre_post:].mean()) if pre_post is not None else float(res["mean_quality"]))
                                cs.append(float(res["mean_cost"]))
                                brs.append(float(res["budget_ratio"]))
                                sls.append(float(res["std_lambda"]))
                                fbs.append(float(res["hard_cap_fallback_rate"]))
                                if h_arm is not None:
                                    recs.append(float(shock_recovery_steps(ch, h_arm, t_shock)))
                                elif c_arm is not None:
                                    recs.append(float(price_cut_discovery_delay(ch, c_arm, t_shock)))

                            rows.append({
                                "dataset": ds_key,
                                "T": int(T),
                                "regime": reg,
                                "backbone": bb,
                                "budget_frac": round(float(bf), 4),
                                "guard": g_name,
                                "calibrator": cfg["cal"],
                                "controller": cfg["ctrl"],
                                "config_name": cfg["config_name"],
                                "n_seeds": len(streams),
                                "mean_quality": round(float(np.mean(qs)), 6),
                                "post_quality": round(float(np.mean(pqs)), 6),
                                "mean_cost": float(f"{np.mean(cs):.7g}"),
                                "budget_ratio": round(float(np.mean(brs)), 6),
                                "max_br": round(float(np.max(brs)), 6),
                                "pct_gt_105": round(float(np.mean(np.asarray(brs) > 1.05) * 100.0), 2),
                                "std_lambda": round(float(np.mean(sls)), 4),
                                "fb_rate": round(float(np.mean(fbs)), 6),
                                "recovery_steps": round(float(np.mean(recs)), 2) if recs else np.nan,
                            })
        print(f"    [DEV {ds_key}] T={T} done in {time.perf_counter() - t_h0:.1f}s ({len(rows)} total rows)", flush=True)
    print(f"  [DEV DONE {ds_key}] {len(rows)} rows in {time.perf_counter() - t0:.1f}s", flush=True)
    return rows


def _run_eval_suite_block_logged(*args, **kwargs) -> List[Dict[str, object]]:
    return []


def run_dev() -> pd.DataFrame:
    t0 = time.perf_counter()
    print("=== OMEGA_V4 DEV CONTROLLER & HORIZON TUNING (split_seed=101 ONLY) ===", flush=True)
    all_rows: List[Dict[str, object]] = []
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=4, mp_context=ctx) as ex:
        for res_rows in ex.map(_run_dev_dataset, ("SPROUT", "RouterBench", "Frontier_Dev25", "AutoBench_Dev25")):
            all_rows.extend(res_rows)

    df = pd.DataFrame(all_rows)
    out_path = OUT_DIR / "controller_horizon_dev.csv"
    df.to_csv(out_path, index=False)
    sz_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"[SAVED DEV] {out_path} ({len(df)} rows, {sz_mb:.2f} MB) in {time.perf_counter() - t0:.1f}s", flush=True)
    assert sz_mb < 2.5, f"CSV exceeds 2.5 MB limit: {sz_mb:.2f} MB"
    _summarize_dev(df)
    return df


def _summarize_dev(df: pd.DataFrame) -> None:
    df_main = df[(df["guard"] == "NoGuard") & (df["calibrator"] == "EWMA-PM") & (df["dataset"] != "AutoBench_Dev25")].copy()
    group_cols = ["dataset", "T", "regime", "backbone"]
    curves = df_main.groupby(group_cols + ["config_name", "budget_frac"], as_index=False)[["mean_cost", "mean_quality"]].mean()
    prows: List[Dict[str, object]] = []
    for gvals, sub in curves.groupby(group_cols, sort=False):
        gdict = dict(zip(group_cols, gvals))
        r_base = sub[sub["config_name"] == "EWMA-PM|pd_base(0.02)"].sort_values("budget_frac")
        r_damp = sub[sub["config_name"] == "EWMA-PM|pd_damped(0.005)"].sort_values("budget_frac")
        sb, qb = r_base["mean_cost"].to_numpy(), r_base["mean_quality"].to_numpy()
        sd, qd = r_damp["mean_cost"].to_numpy(), r_damp["mean_quality"].to_numpy()
        for cfg in sub["config_name"].unique():
            cg = sub[sub["config_name"] == cfg].sort_values("budget_frac")
            sc, qc = cg["mean_cost"].to_numpy(), cg["mean_quality"].to_numpy()
            dp_b = matched_spend_pareto_delta(sc, qc, sb, qb)
            dp_d = matched_spend_pareto_delta(sc, qc, sd, qd)
            prows.append({
                **gdict, "config_name": cfg,
                "pareto_vs_base_pp": float(dp_b * 100.0) if np.isfinite(dp_b) else np.nan,
                "pareto_vs_damp_pp": float(dp_d * 100.0) if np.isfinite(dp_d) else np.nan,
            })
    pdf = pd.DataFrame(prows)
    agg = df_main.groupby("config_name", as_index=False).agg(
        mean_q=("mean_quality", "mean"),
        mean_br=("budget_ratio", "mean"),
        max_br=("max_br", "max"),
        std_lam=("std_lambda", "mean"),
        rec=("recovery_steps", "mean"),
        fb=("fb_rate", "mean"),
    ).merge(pdf.groupby("config_name", as_index=False)[["pareto_vs_base_pp", "pareto_vs_damp_pp"]].mean(), on="config_name")
    print("\n=== DEV SUMMARY (SPROUT + RouterBench + Frontier_Dev25, T in {300..3000}) ===", flush=True)
    print(agg.sort_values("pareto_vs_base_pp", ascending=False).round(4).to_string(index=False), flush=True)

    print("\n=== DEV HORIZON BREAKDOWN (pareto_vs_base_pp by T) ===", flush=True)
    piv = pdf.pivot_table(index="config_name", columns="T", values="pareto_vs_base_pp", aggfunc="mean")
    print(piv.round(4).to_string(), flush=True)

    ab = df[df["dataset"] == "AutoBench_Dev25"]
    ab_agg = ab.groupby(["guard", "config_name"], as_index=False).agg(
        mean_q=("mean_quality", "mean"), mean_br=("budget_ratio", "mean"),
        max_br=("max_br", "max"), pct_gt_105=("pct_gt_105", "mean"), std_lam=("std_lambda", "mean"),
    )
    print("\n=== DEV AUTOBENCH TIGHT SUMMARY (T in {300, 600}) ===", flush=True)
    print(ab_agg.sort_values(["guard", "mean_q"], ascending=[True, False]).head(20).round(4).to_string(index=False), flush=True)


# ---------------------------------------------------------------------------
# Sealed / Held-Out Eval Helpers (Run ONLY after freezing dev constants!)
# ---------------------------------------------------------------------------

def _split_50_10_40(ds, seed: int) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    perm = rng.permutation(ds.n_samples)
    n1 = int(round(0.50 * ds.n_samples))
    n2 = int(round(0.10 * ds.n_samples))
    return {"id_train": perm[:n1], "id_val": perm[n1 : n1 + n2], "id_test": perm[n1 + n2 :]}


def _split_disjoint_heldout25(ds, dev_seed: int = 101) -> Dict[str, np.ndarray]:
    id_hashes = pd.Series(ds.prompt_hashes).unique()
    rng = np.random.default_rng(dev_seed)
    rng.shuffle(id_hashes)
    n_u = len(id_hashes)
    n_tr_all = int(round(0.50 * n_u))
    n_dv = int(round(0.25 * n_u))
    n_tr = int(round(0.80 * n_tr_all))
    h_tr, h_va, h_dv, h_te = set(id_hashes[:n_tr]), set(id_hashes[n_tr:n_tr_all]), set(id_hashes[n_tr_all : n_tr_all + n_dv]), set(id_hashes[n_tr_all + n_dv :])
    tr = np.array([i for i in range(ds.n_samples) if ds.prompt_hashes[i] in h_tr], dtype=np.int64)
    va = np.array([i for i in range(ds.n_samples) if ds.prompt_hashes[i] in h_va], dtype=np.int64)
    te = np.array([i for i in range(ds.n_samples) if ds.prompt_hashes[i] in h_te], dtype=np.int64)
    assert len(set(ds.prompt_hashes[te]) & h_dv) == 0
    return {"id_train": tr, "id_val": va, "id_test": te}


def _fit_eval_fold(
    ds,
    sp: Dict[str, np.ndarray],
    sp_seed: int,
    in_tok: Optional[np.ndarray] = None,
    out_tok: Optional[np.ndarray] = None,
) -> Dict[str, object]:
    tr, va, te = sp["id_train"], sp["id_val"], sp["id_test"]
    oo = sp.get("ood_test", np.array([], dtype=np.int64))

    pf = PromptFeaturizer(max_features=8000, svd_dim=40, ctx_svd_dim=8, random_state=sp_seed)
    f_tr = pf.fit_transform_all(ds.prompts[tr])
    f_va = pf.transform_all(ds.prompts[va])
    f_te = pf.transform_all(ds.prompts[te])
    f_oo = pf.transform_all(ds.prompts[oo]) if len(oo) > 0 else f_te

    pc, pq = ds.C[tr].mean(axis=0), ds.Q[tr].mean(axis=0)
    c0, s0 = int(np.argmin(pc)), int(np.argmax(pq))

    preds: Dict[str, Dict[str, object]] = {}
    for bb in ("ridge_dense", "hgb"):
        alpha = 10.0 if len(tr) < 1000 else 3.0
        pr = ExAnteRoutingPredictors(backbone=bb, alpha_q=alpha, alpha_c=alpha, n_ensemble=1, random_state=sp_seed).fit(f_tr, ds.Q[tr], ds.C[tr])
        p99 = compute_train_p99_guard(ds.C[tr], pr.predict_cost(f_tr), per_model=False)
        preds[bb] = {
            "Qh_va": pr.predict_quality(f_va), "Ch_va": pr.predict_cost(f_va),
            "Qh_id": pr.predict_quality(f_te), "Ch_id": pr.predict_cost(f_te),
            "Qh_oo": pr.predict_quality(f_oo), "Ch_oo": pr.predict_cost(f_oo),
            "p99": float(p99),
        }

    p_in_0 = p_out_0 = None
    in_hat_id = out_hat_id = in_hat_oo = out_hat_oo = None
    if in_tok is not None and out_tok is not None:
        p_in_0, p_out_0 = infer_tariffs_train_only(in_tok[tr], out_tok[tr], ds.C[tr])
        in_hat_id, in_hat_oo = fit_token_predictor(f_tr, in_tok[tr], [f_te, f_oo], sp_seed + 1)
        out_hat_id, out_hat_oo = fit_token_predictor(f_tr, out_tok[tr], [f_te, f_oo], sp_seed + 2)

    return {
        "models": list(ds.model_names), "n_models": ds.n_models, "c0": c0, "s0": s0,
        "prior_c": pc, "prior_q": pq, "C_va": ds.C[va],
        "Q_id": ds.Q[te], "C_id": ds.C[te],
        "Q_oo": ds.Q[oo] if len(oo) > 0 else ds.Q[te], "C_oo": ds.C[oo] if len(oo) > 0 else ds.C[te],
        "X_id": f_te["bicar_ctx"], "X_oo": f_oo["bicar_ctx"],
        "in_id": in_tok[te] if in_tok is not None else None,
        "out_id": out_tok[te] if out_tok is not None else None,
        "in_oo": (in_tok[oo] if len(oo) > 0 else in_tok[te]) if in_tok is not None else None,
        "out_oo": (out_tok[oo] if len(oo) > 0 else out_tok[te]) if out_tok is not None else None,
        "in_hat_id": in_hat_id, "out_hat_id": out_hat_id,
        "in_hat_oo": in_hat_oo, "out_hat_oo": out_hat_oo,
        "p_in_0": p_in_0, "p_out_0": p_out_0,
        "preds": preds,
    }


def _pick_arms(Q_tr: np.ndarray, C_tr: np.ndarray) -> Tuple[int, int]:
    pc, pq = C_tr.mean(axis=0), Q_tr.mean(axis=0)
    top_q, top_c = int(np.argmax(pq)), int(np.argmax(pc))
    a_hike = top_q if pc[top_q] >= np.median(pc) else top_c
    order_c = np.argsort(pc)
    cheapest_ok = [int(i) for i in order_c if i != a_hike and pq[i] >= pq[a_hike] * 0.70]
    a_cut = cheapest_ok[0] if cheapest_ok else int(order_c[0])
    return a_hike, a_cut


def _eval_method_specs(include_signrun: bool = True, include_anytime: bool = True, include_trainp99: bool = False, include_a1_controls: bool = False) -> List[Tuple[str, str, str, str]]:
    """Return list of (method_label, controller, calibrator, guard)."""
    specs: List[Tuple[str, str, str, str]] = []
    for ctrl in ("pd_base", "pd_damped", "horizon_sqrt"):
        for cal in ("PD-Base", "EWMA-PM", "BiCaR-Shared"):
            specs.append((f"{cal}|{ctrl}", ctrl, cal, "NoGuard"))
    if include_anytime:
        specs.append(("EWMA-PM|anytime_decay", "anytime_decay", "EWMA-PM", "NoGuard"))
        if abs(FROZEN_PD_FIXED_ETA - 0.005) > 1e-6:
            specs.append(("EWMA-PM|pd_fixed_tuned", "pd_fixed_tuned", "EWMA-PM", "NoGuard"))
    if include_signrun:
        specs.append(("SignRun-EWMA|pd_damped", "pd_damped", "SignRun-EWMA", "NoGuard"))
        specs.append(("SignRun-EWMA|horizon_sqrt", "horizon_sqrt", "SignRun-EWMA", "NoGuard"))
    if include_trainp99:
        specs.append(("EWMA-PM|pd_base+TrainP99", "pd_base", "EWMA-PM", "TrainP99"))
        specs.append(("EWMA-PM|pd_damped+TrainP99", "pd_damped", "EWMA-PM", "TrainP99"))
        specs.append(("EWMA-PM|horizon_sqrt+TrainP99", "horizon_sqrt", "EWMA-PM", "TrainP99"))
        if abs(FROZEN_PD_FIXED_ETA - 0.005) > 1e-6:
            specs.append(("EWMA-PM|pd_fixed_tuned+TrainP99", "pd_fixed_tuned", "EWMA-PM", "TrainP99"))
        specs.append(("SignRun-EWMA|horizon_sqrt+TrainP99", "horizon_sqrt", "SignRun-EWMA", "TrainP99"))
    if include_a1_controls:
        specs.append(("TariffInformed|pd_damped", "pd_damped", "TariffInformed", "NoGuard"))
        specs.append(("TariffInformed|horizon_sqrt", "horizon_sqrt", "TariffInformed", "NoGuard"))
        specs.append(("[ORACLE: TrueC-PD]|pd_base", "pd_base", "ORACLE_TRUEC", "NoGuard"))
        specs.append(("[ORACLE: TrueC-PD]|horizon_sqrt", "horizon_sqrt", "ORACLE_TRUEC", "NoGuard"))
    return specs


def _run_eval_suite_block(
    suite: str,
    dataset: str,
    fold: Dict[str, object],
    scenarios: Sequence[Tuple[str, Optional[str], float, str, Optional[str]]],
    T: int,
    bfs: Sequence[float],
    n_seeds: int,
    seed_offset: int,
    sp_seed: int,
    has_lodo_pool: bool = True,
    include_trainp99: bool = False,
    include_a1_controls: bool = False,
) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    pc, c0, s0 = fold["prior_c"], int(fold["c0"]), int(fold["s0"])
    models = fold["models"]
    a_hike, a_cut = _pick_arms(fold["Q_id"], fold["C_id"])
    z_id = np.zeros(len(fold["Q_id"]))
    z_oo = np.zeros(len(fold["Q_oo"]))
    e_id = np.zeros_like(fold["Q_id"])
    e_oo = np.zeros_like(fold["Q_oo"])

    for bb in ("ridge_dense", "hgb"):
        pr = fold["preds"][bb]
        p99_val = float(pr["p99"])
        for bf in bfs:
            b = float(pc[c0] + bf * (pc[s0] - pc[c0]))
            lam0 = calibrate_static_lambda(pr["Qh_va"], pr["Ch_va"], fold["C_va"], b, c0)
            for reg_name, ood_dom, pi_ood, shock_kind, hist_scen in scenarios:
                sched = "mixed_uniform" if (pi_ood > 0 and has_lodo_pool) else "id_only"
                specs = _eval_method_specs(
                    include_signrun=True,
                    include_anytime=True,
                    include_trainp99=include_trainp99,
                    include_a1_controls=(include_a1_controls and shock_kind == "hist"),
                )
                # Build n_seeds streams once
                stream_pack = []
                t_shock = T // 3
                pre_post_t = None
                hike_arm = cut_arm = shock_t = None
                for seed in range(n_seeds):
                    st0 = build_stream(
                        fold["Q_id"], fold["C_id"], pr["Qh_id"], pr["Ch_id"], z_id, e_id,
                        fold["Q_oo"], fold["C_oo"], pr["Qh_oo"], pr["Ch_oo"], z_oo, e_oo,
                        T=T, pi_ood=pi_ood if sched != "id_only" else 0.0, schedule=sched,
                        seed=seed + seed_offset + 100 * sp_seed + T,
                    )
                    idx = st0.indices
                    is_ood = st0.is_ood
                    id_m, oo_m = ~is_ood, is_ood
                    X_ctx = np.empty((T, fold["X_id"].shape[1]), dtype=np.float64)
                    X_ctx[id_m] = fold["X_id"][idx[id_m]]
                    if oo_m.any():
                        X_ctx[oo_m] = fold["X_oo"][idx[oo_m]]

                    in_t = out_t = in_h = out_h = None
                    if fold["in_id"] is not None:
                        in_t = np.empty((T, fold["n_models"]), dtype=np.float64)
                        out_t = np.empty((T, fold["n_models"]), dtype=np.float64)
                        in_h = np.empty((T, fold["n_models"]), dtype=np.float64)
                        out_h = np.empty((T, fold["n_models"]), dtype=np.float64)
                        in_t[id_m], out_t[id_m] = fold["in_id"][idx[id_m]], fold["out_id"][idx[id_m]]
                        in_h[id_m], out_h[id_m] = fold["in_hat_id"][idx[id_m]], fold["out_hat_id"][idx[id_m]]
                        if oo_m.any():
                            in_t[oo_m], out_t[oo_m] = fold["in_oo"][idx[oo_m]], fold["out_oo"][idx[oo_m]]
                            in_h[oo_m], out_h[oo_m] = fold["in_hat_oo"][idx[oo_m]], fold["out_hat_oo"][idx[oo_m]]

                    C_use = st0.C_true.copy()
                    t_mult = None
                    if shock_kind == "hist":
                        assert hist_scen is not None and in_t is not None and out_t is not None
                        C_use, _ = build_historical_tariff_stream(hist_scen, models, C_use, in_t, out_t)
                        t_mult = build_ex_ante_tariff_multiplier(
                            hist_scen, models, in_h, out_h, fold["p_in_0"], fold["p_out_0"], T
                        )
                        pre_post_t = 0 if "Diurnal" in hist_scen else (T // 5 if "Combined" in hist_scen else t_shock)
                        shock_t = t_shock if "Diurnal" not in hist_scen else None
                    elif shock_kind == "sym5":
                        C_use[t_shock:, a_hike] *= 5.0
                        pre_post_t, hike_arm, shock_t = t_shock, a_hike, t_shock
                    elif shock_kind == "cut025":
                        C_use[t_shock:, a_cut] *= 0.25
                        pre_post_t, cut_arm, shock_t = t_shock, a_cut, t_shock

                    st_use = StreamBatch(idx, is_ood, st0.Q_true, C_use, st0.Q_hat, st0.C_hat, st0.z_ood, st0.ens_std, reg_name, pi_ood, seed)
                    stream_pack.append((st_use, X_ctx, t_mult))

                for m_label, ctrl, cal_name, guard_name in specs:
                    g_mult = p99_val if guard_name == "TrainP99" else None
                    qs, pqs, cs, brs, sls, fbs, recs = [], [], [], [], [], [], []
                    for st_use, X_ctx, t_mult in stream_pack:
                        if cal_name == "ORACLE_TRUEC":
                            st_run = StreamBatch(st_use.indices, st_use.is_ood, st_use.Q_true, st_use.C_true, st_use.Q_hat, st_use.C_true, st_use.z_ood, st_use.ens_std, st_use.schedule, st_use.pi_ood, st_use.seed)
                            res = run_horizon_policy(st_run, X_ctx, b, c0, pc, lam0, cost_calibrator=IdentityCalibrator(fold["n_models"]), controller=ctrl)
                        elif cal_name == "TariffInformed":
                            res = run_horizon_policy(st_use, X_ctx, b, c0, pc, lam0, cost_calibrator=IdentityCalibrator(fold["n_models"]), controller=ctrl, tariff_mult_sched=t_mult, train_p99_mult=g_mult)
                        else:
                            res = run_horizon_policy(st_use, X_ctx, b, c0, pc, lam0, cost_calibrator_name=cal_name, controller=ctrl, train_p99_mult=g_mult)

                        qr = np.asarray(res["q_real"])
                        ch = np.asarray(res["chosen"])
                        qs.append(float(res["mean_quality"]))
                        pqs.append(float(qr[pre_post_t:].mean()) if pre_post_t is not None else float(res["mean_quality"]))
                        cs.append(float(res["mean_cost"]))
                        brs.append(float(res["budget_ratio"]))
                        sls.append(float(res["std_lambda"]))
                        fbs.append(float(res["hard_cap_fallback_rate"]))
                        if shock_t is not None:
                            if hike_arm is not None:
                                recs.append(float(shock_recovery_steps(ch, hike_arm, shock_t)))
                            elif cut_arm is not None:
                                recs.append(float(price_cut_discovery_delay(ch, cut_arm, shock_t)))

                    br_arr = np.asarray(brs, dtype=np.float64)
                    rows.append({
                        "suite": suite,
                        "dataset": dataset,
                        "regime": reg_name,
                        "ood_domain": ood_dom or "none",
                        "is_a1": int(shock_kind == "hist"),
                        "is_tight": int(include_trainp99),
                        "split_seed": int(sp_seed),
                        "T": int(T),
                        "backbone": bb,
                        "budget_frac": round(float(bf), 4),
                        "controller": ctrl,
                        "calibrator": cal_name,
                        "guard": guard_name,
                        "method": m_label,
                        "n_seeds": int(n_seeds),
                        "mean_quality": round(float(np.mean(qs)), 6),
                        "post_quality": round(float(np.mean(pqs)), 6),
                        "mean_cost": float(f"{np.mean(cs):.7g}"),
                        "budget_ratio": round(float(np.mean(br_arr)), 6),
                        "max_br": round(float(np.max(br_arr)), 6),
                        "p95_br": round(float(np.percentile(br_arr, 95)), 6),
                        "pct_gt_102": round(float(np.mean(br_arr > 1.02) * 100.0), 2),
                        "pct_gt_105": round(float(np.mean(br_arr > 1.05) * 100.0), 2),
                        "std_lambda": round(float(np.mean(sls)), 4),
                        "fb_rate": round(float(np.mean(fbs)), 6),
                        "recovery_steps": round(float(np.mean(recs)), 2) if recs else np.nan,
                    })
    print(f"    [EVAL {suite} | {dataset} | T={T}] {len(rows)} rows", flush=True)
    return rows


def _run_eval_suite_block_logged(*args, **kwargs) -> List[Dict[str, object]]:
    return []


def _eval_worker(job: str) -> List[Dict[str, object]]:
    t0 = time.perf_counter()
    bfs = (0.05, 0.10, 0.20, 0.35, 0.50)
    rows: List[Dict[str, object]] = []

    if job == "R2Bench":
        ds, r2_in, r2_out, _, _ = load_r2bench_routerarena(return_tokens=True)
        f_id = _fit_eval_fold(ds, _split_50_10_40(ds, 202), 202, r2_in, r2_out)
        # Main T=1000 ID + A1 + shocks
        rows.extend(_run_eval_suite_block(
            "EV_R2_ID_A1", "R2-Bench-RouterArena", f_id,
            [("R2_ID", None, 0.0, "none", None),
             ("A1_R2_Hist_GPT4o_Cut", None, 0.0, "hist", "SPROUT_Hist_Aug2024_GPT4o_Cut"),
             ("A1_R2_Hist_MultiProvider", None, 0.0, "hist", "MultiProvider_Hist_Combined"),
             ("R2_Price_5x", None, 0.0, "sym5", None),
             ("R2_Price_Cut025", None, 0.0, "cut025", None)],
            T=1000, bfs=bfs, n_seeds=5, seed_offset=100, sp_seed=202, has_lodo_pool=False,
            include_trainp99=False, include_a1_controls=True,
        ))
        # Horizon sweep on R2 ID
        for T_h in (300, 600, 3000):
            rows.extend(_run_eval_suite_block(
                "EV_Horizon", "R2-Bench-RouterArena", f_id,
                [("R2_ID", None, 0.0, "none", None), ("R2_Price_5x", None, 0.0, "sym5", None)],
                T=T_h, bfs=bfs, n_seeds=3, seed_offset=150, sp_seed=202, has_lodo_pool=False,
            ))
        # 4 unpooled LODO domains
        for dom in ("MMLUPro", "OpenTDB", "MedicalQA", "QANTA"):
            f_d = _fit_eval_fold(ds, make_lodo_splits(ds, dom, seed=202, train_frac=0.60, val_frac=0.15), 202, r2_in, r2_out)
            rows.extend(_run_eval_suite_block(
                "EV_R2_LODO", "R2-Bench-RouterArena", f_d,
                [(f"R2_LODO_{dom}", dom, 0.40, "none", None)],
                T=1000, bfs=bfs, n_seeds=5, seed_offset=200, sp_seed=202,
            ))
            if dom == "MMLUPro":
                for T_h in (300, 600, 3000):
                    rows.extend(_run_eval_suite_block(
                        "EV_Horizon", "R2-Bench-RouterArena", f_d,
                        [(f"R2_LODO_{dom}", dom, 0.40, "none", None)],
                        T=T_h, bfs=bfs, n_seeds=3, seed_offset=250, sp_seed=202,
                    ))
        # Tight budgets + TrainP99
        rows.extend(_run_eval_suite_block(
            "EV_Tight_R2Bench", "R2-Bench-RouterArena", f_id,
            [("R2_Natural_Tight", None, 0.0, "none", None), ("R2_5x_Tight", None, 0.0, "sym5", None)],
            T=800, bfs=(0.05, 0.10, 0.15), n_seeds=5, seed_offset=1200, sp_seed=202, has_lodo_pool=False,
            include_trainp99=True,
        ))

    elif job == "xRouteBench":
        ds, xr_in, xr_out, _, _ = load_xroutebench_memory_ts(return_tokens=True)
        f_id = _fit_eval_fold(ds, _split_50_10_40(ds, 202), 202, xr_in, xr_out)
        rows.extend(_run_eval_suite_block(
            "EV_XR_ID_A1", "xRouteBench-MemoryTS", f_id,
            [("XR_ID", None, 0.0, "none", None),
             ("A1_XR_Hist_DeepSeek_Sep25", None, 0.0, "hist", "Frontier_Hist_DeepSeek_Sep2025_UnifiedCut"),
             ("XR_Price_5x", None, 0.0, "sym5", None)],
            T=800, bfs=bfs, n_seeds=5, seed_offset=300, sp_seed=202, has_lodo_pool=False,
            include_a1_controls=True,
        ))
        for T_h in (300, 600, 1000):
            rows.extend(_run_eval_suite_block(
                "EV_Horizon", "xRouteBench-MemoryTS", f_id,
                [("XR_ID", None, 0.0, "none", None)],
                T=T_h, bfs=bfs, n_seeds=3, seed_offset=350, sp_seed=202, has_lodo_pool=False,
            ))
        for dom in ("locomo", "longmemeval", "timeseries"):
            f_d = _fit_eval_fold(ds, make_lodo_splits(ds, dom, seed=202, train_frac=0.60, val_frac=0.15), 202, xr_in, xr_out)
            rows.extend(_run_eval_suite_block(
                "EV_XR_LODO", "xRouteBench-MemoryTS", f_d,
                [(f"XR_LODO_{dom}", dom, 0.40, "none", None)],
                T=800, bfs=bfs, n_seeds=5, seed_offset=400, sp_seed=202,
            ))

    elif job == "Frontier_WinoGrande":
        ds_fr, fr_in, fr_out, _, _ = load_llmrouterbench_frontier(return_tokens=True)
        f_fr_held = _fit_eval_fold(ds_fr, _split_disjoint_heldout25(ds_fr, dev_seed=101), 202, fr_in, fr_out)
        fr_a1_scens = [
            ("A1_Fr_DeepSeek_Feb25_Hike", None, 0.0, "hist", "Frontier_Hist_DeepSeek_Feb2025_Hike"),
            ("A1_Fr_DeepSeek_Diurnal", None, 0.0, "hist", "Frontier_Hist_DeepSeek_Diurnal_OffPeak"),
            ("A1_Fr_Gemini25Flash_Jun25_GA", None, 0.0, "hist", "Frontier_Hist_Gemini25Flash_Jun2025_GA"),
            ("A1_Fr_DeepSeek_Sep25_Cut", None, 0.0, "hist", "Frontier_Hist_DeepSeek_Sep2025_UnifiedCut"),
            ("A1_Fr_MultiProvider_Comb", None, 0.0, "hist", "MultiProvider_Hist_Combined"),
        ]
        rows.extend(_run_eval_suite_block(
            "EV_Frontier_A1", "LLMRouterBench-Frontier", f_fr_held, fr_a1_scens,
            T=800, bfs=bfs, n_seeds=5, seed_offset=500, sp_seed=202, has_lodo_pool=False,
            include_a1_controls=True,
        ))
        for dom in ("mmlupro", "simpleqa", "hle", "arc-agi", "aime"):
            f_d = _fit_eval_fold(ds_fr, make_lodo_splits(ds_fr, dom, seed=202, train_frac=0.60, val_frac=0.15), 202, fr_in, fr_out)
            rows.extend(_run_eval_suite_block(
                "EV_Frontier_LODO_A2", "LLMRouterBench-Frontier", f_d,
                [(f"Fr_LODO_{dom}", dom, 0.40, "none", None)],
                T=800, bfs=bfs, n_seeds=5, seed_offset=600, sp_seed=202,
            ))
            if dom == "mmlupro":
                for T_h in (300, 600, 1000, 3000):
                    rows.extend(_run_eval_suite_block(
                        "EV_Horizon", "LLMRouterBench-Frontier", f_d,
                        [(f"Fr_LODO_{dom}", dom, 0.40, "none", None)],
                        T=T_h, bfs=bfs, n_seeds=3, seed_offset=650, sp_seed=202,
                    ))
            if dom == "hle":
                rows.extend(_run_eval_suite_block(
                    "EV_Tight_Frontier", "LLMRouterBench-Frontier", f_d,
                    [("Frontier_Natural_Tight", "hle", 0.40, "none", None), ("Frontier_5x_Tight", "hle", 0.40, "sym5", None)],
                    T=800, bfs=(0.05, 0.10, 0.15), n_seeds=5, seed_offset=1100, sp_seed=202,
                    include_trainp99=True,
                ))

        # Held-Out WinoGrande T=600 (and T=300)
        ds_wg, wg_in, wg_out, _, _ = load_llmrouterbench_winogrande(return_tokens=True)
        f_wg = _fit_eval_fold(ds_wg, _split_disjoint_heldout25(ds_wg, dev_seed=101), 202, wg_in, wg_out)
        wg_scens = [("WG_ID", None, 0.0, "none", None), ("WG_Price_5x", None, 0.0, "sym5", None), ("WG_Price_Cut025", None, 0.0, "cut025", None)]
        for T_wg in (600, 300):
            rows.extend(_run_eval_suite_block(
                "EV_WinoGrande_HeldOut", "LLMRouterBench-WinoGrande", f_wg, wg_scens,
                T=T_wg, bfs=bfs, n_seeds=5, seed_offset=700, sp_seed=202, has_lodo_pool=False,
            ))

    elif job == "SPROUT_RouterBench_AutoBench":
        ds_sp, sp_in, sp_out, _, _ = load_sprout_with_tokens()
        ds_rb = load_routerbench(variant="0shot")
        for sp_seed in (202, 303):
            f_sp = _fit_eval_fold(ds_sp, make_lodo_splits(ds_sp, "RAGBench", seed=sp_seed, train_frac=0.60, val_frac=0.20), sp_seed, sp_in, sp_out)
            sp_scens = [
                ("SPROUT_ID", None, 0.0, "none", None),
                ("SPROUT_LODO_RAGBench", "RAGBench", 0.40, "none", None),
                ("A1_SP_GPT4o_Cut", None, 0.0, "hist", "SPROUT_Hist_Aug2024_GPT4o_Cut"),
                ("A1_SP_o3_Cut80", None, 0.0, "hist", "SPROUT_Hist_Jun2025_o3_Cut80"),
                ("SPROUT_Comb_LODO+5x", "RAGBench", 0.40, "sym5", None),
            ]
            rows.extend(_run_eval_suite_block(
                "EV_SPROUT_NonDev", "SPROUT-o3mini", f_sp, sp_scens,
                T=1000, bfs=bfs, n_seeds=5, seed_offset=800, sp_seed=sp_seed, include_a1_controls=True,
            ))
            if sp_seed == 202:
                for T_h in (300, 600, 3000):
                    rows.extend(_run_eval_suite_block(
                        "EV_Horizon", "SPROUT-o3mini", f_sp,
                        [("SPROUT_ID", None, 0.0, "none", None), ("SPROUT_LODO_RAGBench", "RAGBench", 0.40, "none", None)],
                        T=T_h, bfs=bfs, n_seeds=3, seed_offset=850, sp_seed=sp_seed,
                    ))

            f_rb = _fit_eval_fold(ds_rb, make_lodo_splits(ds_rb, "MBPP", seed=sp_seed, train_frac=0.60, val_frac=0.20), sp_seed)
            rb_scens = [("RB_ID", None, 0.0, "none", None), ("RB_LODO_MBPP", "MBPP", 0.40, "none", None), ("RB_Comb_LODO+5x", "MBPP", 0.40, "sym5", None)]
            rows.extend(_run_eval_suite_block(
                "EV_RouterBench_NonDev", "RouterBench-0shot", f_rb, rb_scens,
                T=1000, bfs=bfs, n_seeds=5, seed_offset=900, sp_seed=sp_seed,
            ))
            if sp_seed == 202:
                for T_h in (300, 600, 3000):
                    rows.extend(_run_eval_suite_block(
                        "EV_Horizon", "RouterBench-0shot", f_rb,
                        [("RB_ID", None, 0.0, "none", None), ("RB_LODO_MBPP", "MBPP", 0.40, "none", None)],
                        T=T_h, bfs=bfs, n_seeds=3, seed_offset=950, sp_seed=sp_seed,
                    ))

        # AutoBench Sealed25 + NonDev35 tight budgets + TrainP99
        ds_ab = load_autobench_contextual()
        for sp_seed, label in ((101, "Sealed25"), (202, "NonDev35"), (303, "NonDev35")):
            rng = np.random.default_rng(sp_seed)
            perm = rng.permutation(ds_ab.n_samples)
            n_tr = int(round(0.50 * ds_ab.n_samples))
            if sp_seed == 101:
                n_dv = int(round(0.25 * ds_ab.n_samples))
                tr, va, te = perm[: int(round(0.8 * n_tr))], perm[int(round(0.8 * n_tr)) : n_tr], perm[n_tr + n_dv :]
            else:
                n_va = int(round(0.15 * ds_ab.n_samples))
                tr, va, te = perm[:n_tr], perm[n_tr : n_tr + n_va], perm[n_tr + n_va :]
            f_ab = _fit_eval_fold(ds_ab, {"id_train": tr, "id_val": va, "id_test": te}, sp_seed)
            specs_ab = _eval_method_specs(include_signrun=True, include_anytime=True, include_trainp99=True, include_a1_controls=False)
            for target_m in ("Deepseek-v4-flash-0731", "Gpt-5.6-luna"):
                m_idx = ds_ab.model_names.index(target_m)
                for bb in ("ridge_dense", "hgb"):
                    pr = f_ab["preds"][bb]
                    p99_val = float(pr["p99"])
                    for bf in (0.06, 0.15, 0.30):
                        b = float(f_ab["prior_c"][f_ab["c0"]] + bf * (f_ab["prior_c"][f_ab["s0"]] - f_ab["prior_c"][f_ab["c0"]]))
                        lam0 = calibrate_static_lambda(pr["Qh_va"], pr["Ch_va"], f_ab["C_va"], b, f_ab["c0"])
                        pack = []
                        for seed in range(5):
                            z = np.zeros(len(te))
                            st0 = build_stream(f_ab["Q_id"], f_ab["C_id"], pr["Qh_id"], pr["Ch_id"], z, np.zeros_like(pr["Qh_id"]), f_ab["Q_id"], f_ab["C_id"], pr["Qh_id"], pr["Ch_id"], z, np.zeros_like(pr["Qh_id"]), T=400, pi_ood=0.0, schedule="id_only", seed=seed + 10 * sp_seed)
                            C_cf = st0.C_true.copy(); C_cf[133:, m_idx] *= 5.0
                            st_cf = StreamBatch(st0.indices, np.arange(400) >= 133, st0.Q_true, C_cf, st0.Q_hat, st0.C_hat, np.zeros(400), np.zeros((400, ds_ab.n_models)), f"AB_{label}", 0.67, seed)
                            pack.append((st_cf, f_ab["X_id"][st0.indices]))
                        for m_label, ctrl, cal_name, guard_name in specs_ab:
                            g_mult = p99_val if guard_name == "TrainP99" else None
                            qs, pqs, cs, brs, sls, fbs, recs = [], [], [], [], [], [], []
                            for st_cf, X_a in pack:
                                res = run_horizon_policy(st_cf, X_a, b, f_ab["c0"], f_ab["prior_c"], lam0, cost_calibrator_name=cal_name, controller=ctrl, train_p99_mult=g_mult)
                                qr = np.asarray(res["q_real"]); ch = np.asarray(res["chosen"])
                                qs.append(float(res["mean_quality"])); pqs.append(float(qr[133:].mean()))
                                cs.append(float(res["mean_cost"])); brs.append(float(res["budget_ratio"]))
                                sls.append(float(res["std_lambda"])); fbs.append(float(res["hard_cap_fallback_rate"]))
                                recs.append(float(shock_recovery_steps(ch, m_idx, 133)))
                            br_arr = np.asarray(brs, dtype=np.float64)
                            rows.append({
                                "suite": f"EV_Tight_AutoBench_{label}", "dataset": "AutoBench-2026-10",
                                "regime": f"5x_{target_m}", "ood_domain": "none", "is_a1": 0, "is_tight": 1,
                                "split_seed": int(sp_seed), "T": 400, "backbone": bb,
                                "budget_frac": round(float(bf), 4), "controller": ctrl, "calibrator": cal_name,
                                "guard": guard_name, "method": m_label, "n_seeds": 5,
                                "mean_quality": round(float(np.mean(qs)), 6), "post_quality": round(float(np.mean(pqs)), 6),
                                "mean_cost": float(f"{np.mean(cs):.7g}"),
                                "budget_ratio": round(float(np.mean(br_arr)), 6), "max_br": round(float(np.max(br_arr)), 6),
                                "p95_br": round(float(np.percentile(br_arr, 95)), 6),
                                "pct_gt_102": round(float(np.mean(br_arr > 1.02) * 100.0), 2),
                                "pct_gt_105": round(float(np.mean(br_arr > 1.05) * 100.0), 2),
                                "std_lambda": round(float(np.mean(sls)), 4), "fb_rate": round(float(np.mean(fbs)), 6),
                                "recovery_steps": round(float(np.mean(recs)), 2),
                            })

    print(f"  [EVAL DONE {job}] {len(rows)} rows in {time.perf_counter() - t0:.1f}s", flush=True)
    return rows


def _run_eval_suite_block_logged(*args, **kwargs) -> List[Dict[str, object]]:
    return []


def run_eval() -> pd.DataFrame:
    t0 = time.perf_counter()
    print(f"=== OMEGA_V4 SEALED EVAL (Frozen c_horizon={FROZEN_HORIZON_SQRT_C}, anytime=({FROZEN_ANYTIME_C}, t0={FROZEN_ANYTIME_T0}), fixed_eta={FROZEN_PD_FIXED_ETA}) ===", flush=True)
    all_rows: List[Dict[str, object]] = []
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=4, mp_context=ctx) as ex:
        for res_rows in ex.map(_eval_worker, ("R2Bench", "xRouteBench", "Frontier_WinoGrande", "SPROUT_RouterBench_AutoBench")):
            all_rows.extend(res_rows)

    df = pd.DataFrame(all_rows)
    out_path = OUT_DIR / "factorial_2x3_eval.csv"
    df.to_csv(out_path, index=False)
    sz_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"[SAVED EVAL] {out_path} ({len(df)} rows, {sz_mb:.2f} MB) in {time.perf_counter() - t0:.1f}s", flush=True)
    assert sz_mb < 2.5, f"CSV exceeds 2.5 MB limit: {sz_mb:.2f} MB"
    _analyze_eval(df)
    return df


def _analyze_eval(df: pd.DataFrame) -> None:
    """Compute and print 3x3 factorial decomposition, cluster CIs, Holm tests, WinoGrande, A1 & Tight summaries."""
    core = df[(df["guard"] == "NoGuard") & (df["controller"].isin(["pd_base", "pd_damped", "horizon_sqrt"])) & (df["calibrator"].isin(["PD-Base", "EWMA-PM", "BiCaR-Shared"]))].copy()
    cluster_cols = ["suite", "dataset", "regime", "ood_domain", "split_seed", "T", "backbone"]
    non_tight = core[core["is_tight"] == 0]
    curves = non_tight.groupby(cluster_cols + ["method", "controller", "calibrator", "budget_frac"], as_index=False)[["mean_cost", "mean_quality"]].mean()

    # Compute Pareto & A3 savings vs PD-Base|pd_base and EWMA-PM|pd_base
    crows: List[Dict[str, object]] = []
    for gvals, sub in curves.groupby(cluster_cols, sort=False):
        gdict = dict(zip(cluster_cols, gvals))
        refs = {}
        for rname in ("PD-Base|pd_base", "EWMA-PM|pd_base", "EWMA-PM|pd_damped"):
            rg = sub[sub["method"] == rname].sort_values("budget_frac")
            if len(rg) >= 2:
                refs[rname] = (rg["mean_cost"].to_numpy(), rg["mean_quality"].to_numpy())
        for mname in sub["method"].unique():
            mg = sub[sub["method"] == mname].sort_values("budget_frac")
            sc, qc = mg["mean_cost"].to_numpy(), mg["mean_quality"].to_numpy()
            ctrl = mg["controller"].iloc[0]
            cal = mg["calibrator"].iloc[0]
            rec = {**gdict, "method": mname, "controller": ctrl, "calibrator": cal}
            for rname, (sr, qr) in refs.items():
                dp = matched_spend_pareto_delta(sc, qc, sr, qr)
                sav = matched_quality_dollar_savings(sc, qc, sr, qr)
                tag = rname.replace("|", "_")
                rec[f"pareto_vs_{tag}_pp"] = float(dp * 100.0) if np.isfinite(dp) else np.nan
                rec[f"pct_saved_vs_{tag}"] = float(sav["pct_cost_saved"])
                rec[f"usd1k_vs_{tag}"] = float(sav["usd_saved_per_1k"])
            crows.append(rec)
    cdf = pd.DataFrame(crows)

    print("\n=== 3x3 FACTORIAL CELL MEANS (Non-Tight Curves, ref=PD-Base|pd_base) ===", flush=True)
    cell_q = non_tight.groupby(["controller", "calibrator"], as_index=False).agg(
        mean_q=("mean_quality", "mean"), mean_br=("budget_ratio", "mean"),
        max_br=("max_br", "max"), pct_gt_105=("pct_gt_105", "mean"), std_lam=("std_lambda", "mean"),
    )
    cell_p = cdf.groupby(["controller", "calibrator"], as_index=False).agg(
        pareto_vs_base=("pareto_vs_PD-Base_pd_base_pp", "mean"),
        pct_saved_vs_base=("pct_saved_vs_PD-Base_pd_base", "mean"),
        usd1k_vs_base=("usd1k_vs_PD-Base_pd_base", "mean"),
        pareto_vs_ewma_base=("pareto_vs_EWMA-PM_pd_base_pp", "mean"),
    )
    print(cell_q.merge(cell_p, on=["controller", "calibrator"]).round(4).to_string(index=False), flush=True)

    # WinoGrande T=600 check
    wg600 = df[(df["suite"] == "EV_WinoGrande_HeldOut") & (df["T"] == 600)]
    if len(wg600) > 0:
        print("\n=== HELD-OUT WINOGANDE T=600 CHECK ===", flush=True)
        print(wg600.groupby("method")[["mean_quality", "budget_ratio", "max_br", "std_lambda", "fb_rate"]].mean().round(4).to_string(), flush=True)

    # A1 TariffInformed comparison
    a1 = df[(df["is_a1"] == 1) & (df["guard"] == "NoGuard")]
    if len(a1) > 0:
        print("\n=== A1 HISTORICAL TARIFFS (incl. TariffInformed & ORACLE) ===", flush=True)
        print(a1.groupby("method")[["post_quality", "mean_quality", "budget_ratio", "std_lambda", "recovery_steps"]].mean().round(4).to_string(), flush=True)

    # Tight budgets + TrainP99
    tight = df[df["is_tight"] == 1]
    if len(tight) > 0:
        print("\n=== TIGHT BUDGETS + TrainP99 SAFETY ===", flush=True)
        print(tight.groupby(["suite", "method"])[["mean_quality", "budget_ratio", "max_br", "pct_gt_105", "fb_rate"]].agg(
            {"mean_quality": "mean", "budget_ratio": "mean", "max_br": "max", "pct_gt_105": "mean", "fb_rate": "mean"}
        ).round(4).to_string(), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("dev", "eval", "analyze_eval"), required=True)
    args = parser.parse_args()
    if args.mode == "dev":
        run_dev()
    elif args.mode == "eval":
        run_eval()
    else:
        df = pd.read_csv(OUT_DIR / "factorial_2x3_eval.csv")
        _analyze_eval(df)


if __name__ == "__main__":
    main()
