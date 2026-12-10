"""Shared harness for the first-principles experiments (2026-12-09).

Re-uses the exact thesis pipeline (experiments/scripts/run_main_experiments.py):
LODO split (60/20/20, split_seed=101), PromptFeaturizer, Ridge predictors, build_stream,
calibrate_static_lambda for lambda_0, run_bicar_policy / run_calibration_baseline / run_online_policy.
Folds are cached (pickle) keyed by featurizer/predictor parameters so sweeps reuse them.
"""
from __future__ import annotations

import hashlib
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
for p in (REPO, REPO / "experiments" / "scripts"):
    sys.path.insert(0, str(p))
FP = REPO / "first_principles_2026-12-09"
CACHE = FP / "cache"
RES = FP / "results"
FIG = FP / "figures"
for d in (CACHE, RES, FIG):
    d.mkdir(parents=True, exist_ok=True)

from src.data.loaders import load_routerbench, load_sprout_o3mini, make_lodo_splits  # noqa: E402
from src.features.featurizer import PromptFeaturizer  # noqa: E402
from src.models.predictors import ExAnteRoutingPredictors  # noqa: E402
from src.routing.policies import build_stream, calibrate_static_lambda, run_online_policy  # noqa: E402
from src.routing.bicar import run_bicar_policy  # noqa: E402
from src.routing.baselines import run_calibration_baseline  # noqa: E402

_DS = {}


def dataset(name: str):
    if name not in _DS:
        _DS[name] = load_sprout_o3mini() if name == "SPROUT-o3mini" else load_routerbench("0shot")
    return _DS[name]


# Reduced but representative LODO grid: 2 domains per benchmark, incl. the two extreme
# cost-shift domains (MBPP: rho~6x on RouterBench; RAGBench on SPROUT) plus one mild domain each.
DEFAULT_FOLDS = [("SPROUT-o3mini", "RAGBench"), ("SPROUT-o3mini", "MATH"),
                 ("RouterBench-0shot", "MBPP"), ("RouterBench-0shot", "GSM8K")]


def get_fold(ds_name, dom, max_features=10000, svd_dim=48, ctx_svd_dim=8, ngram=(1, 2),
             backbone="ridge_dense", alpha=10.0, split_seed=101):
    key = f"{ds_name}|{dom}|{max_features}|{svd_dim}|{ctx_svd_dim}|{ngram}|{backbone}|{alpha}|{split_seed}"
    h = hashlib.md5(key.encode()).hexdigest()[:12]
    f = CACHE / f"fold_{h}.pkl"
    if f.exists():
        return pickle.loads(f.read_bytes())
    ds = dataset(ds_name)
    sp = make_lodo_splits(ds, ood_domain=dom, seed=split_seed, train_frac=0.60, val_frac=0.20)
    tr, va, te_id, te_oo = sp["id_train"], sp["id_val"], sp["id_test"], sp["ood_test"]
    feat = PromptFeaturizer(max_features=max_features, svd_dim=svd_dim, ctx_svd_dim=ctx_svd_dim,
                            ngram_range=tuple(ngram), random_state=split_seed)
    f_tr = feat.fit_transform_all(ds.prompts[tr]); f_va = feat.transform_all(ds.prompts[va])
    f_id = feat.transform_all(ds.prompts[te_id]); f_oo = feat.transform_all(ds.prompts[te_oo])
    pred = ExAnteRoutingPredictors(backbone=backbone, alpha_q=alpha, alpha_c=alpha, n_ensemble=2, random_state=split_seed)
    pred.fit(f_tr, ds.Q[tr], ds.C[tr])
    prior_q, prior_c = ds.Q[tr].mean(axis=0), ds.C[tr].mean(axis=0)
    fold = {
        "key": key, "dataset": ds_name, "ood_domain": dom, "model_names": list(ds.model_names),
        "c0": int(np.argmin(prior_c)), "s0": int(np.argmax(prior_q)), "prior_q": prior_q, "prior_c": prior_c,
        "C_va": ds.C[va], "Q_va": ds.Q[va], "Qh_va": pred.predict_quality(f_va), "Ch_va": pred.predict_cost(f_va),
        "Q_id": ds.Q[te_id], "C_id": ds.C[te_id], "Qh_id": pred.predict_quality(f_id), "Ch_id": pred.predict_cost(f_id),
        "Xctx_id": f_id["bicar_ctx"], "Q_oo": ds.Q[te_oo], "C_oo": ds.C[te_oo], "Qh_oo": pred.predict_quality(f_oo),
        "Ch_oo": pred.predict_cost(f_oo), "Xctx_oo": f_oo["bicar_ctx"],
        "Ch_tr": pred.predict_cost(f_tr), "C_tr": ds.C[tr],
    }
    f.write_bytes(pickle.dumps(fold))
    return fold


def make_stream(fold, T=1500, pi_ood=0.40, schedule="mixed_uniform", seed=0):
    z_id = np.zeros(len(fold["Q_id"])); z_oo = np.zeros(len(fold["Q_oo"]))
    st = build_stream(fold["Q_id"], fold["C_id"], fold["Qh_id"], fold["Ch_id"], z_id, np.zeros_like(fold["Q_id"]),
                      fold["Q_oo"], fold["C_oo"], fold["Qh_oo"], fold["Ch_oo"], z_oo, np.zeros_like(fold["Q_oo"]),
                      T=T, pi_ood=pi_ood, schedule=schedule, seed=seed)
    X = np.empty((T, fold["Xctx_id"].shape[1]))
    ip, op = np.where(~st.is_ood)[0], np.where(st.is_ood)[0]
    X[ip] = fold["Xctx_id"][st.indices[ip]]
    if len(op):
        X[op] = fold["Xctx_oo"][st.indices[op]]
    return st, X


def budget(fold, bf):
    pc, c0, s0 = fold["prior_c"], fold["c0"], fold["s0"]
    return float(pc[c0] + bf * (pc[s0] - pc[c0]))


def lam0(fold, b):
    return calibrate_static_lambda(fold["Qh_va"], fold["Ch_va"], fold["C_va"], b, fold["c0"])


def run_method(method, st, X, fold, b, l0, **kw):
    """method in: PD, EWMA-PM, Shared, PerModel, Hier, HierClip, TrueC, Static, UnbRLS"""
    c0, s0, pc, pq = fold["c0"], fold["s0"], fold["prior_c"], fold["prior_q"]
    eta = kw.pop("eta", 0.02)
    if method == "PD":
        return run_bicar_policy(st, X, b, c0, pc, l0, pacer=kw.pop("pacer", "pd_base"), eta=eta, mode="none", **kw)
    if method in ("Shared", "PerModel", "Hier", "UnbRLS"):
        mode = {"Shared": "shared", "PerModel": "per_model", "Hier": "hier", "UnbRLS": "unbounded_rls"}[method]
        return run_bicar_policy(st, X, b, c0, pc, l0, pacer=kw.pop("pacer", "pd_base"), eta=eta, mode=mode, **kw)
    if method == "EWMA-PM":
        return run_calibration_baseline(st, b, c0, pc, l0, mode="ewma_pm", pacer=kw.pop("pacer", "pd_base"), eta=eta, **kw)
    if method == "RunAvg":
        return run_calibration_baseline(st, b, c0, pc, l0, mode="running_avg_pm", pacer="pd_base", eta=eta, **kw)
    if method == "HierClip":
        return run_calibration_baseline(st, b, c0, pc, l0, mode="bicar_hier_clipped", X_ctx=X, pacer="pd_base", eta=eta, **kw)
    if method == "TrueC":
        return run_online_policy(st, b, c0, s0, pq, pc, l0, policy_type="pd_base", eta=eta, use_realized_cost_leakage=True, **kw)
    if method == "Static":
        return run_online_policy(st, b, c0, s0, pq, pc, l0, policy_type="static", eta=eta, **kw)
    raise ValueError(method)


def summarize(r):
    lt = np.asarray(r.get("lam_trace", [np.nan]))
    return {"quality": float(r["mean_quality"]), "br": float(r["budget_ratio"]),
            "fb": float(r.get("hard_cap_fallback_rate", np.nan)),
            "mae_raw": float(r.get("log_cost_mae_raw_post_warmup", np.nan)),
            "mae_cal": float(r.get("log_cost_mae_cal_post_warmup", np.nan)),
            "lam_std_rel": float(np.std(lt) / max(np.mean(lt), 1e-12)) if lt.size > 1 else np.nan,
            "wnorm": float(r.get("max_w_sh_norm", np.nan))}


class Timer:
    def __init__(self, name):
        self.name = name
    def __enter__(self):
        self.t0 = time.perf_counter(); return self
    def __exit__(self, *a):
        self.dt = time.perf_counter() - self.t0
        with open(FP / "logs" / "runtimes.tsv", "a") as fh:
            fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}\t{self.name}\t{self.dt:.1f}\t{sys.executable}\n")


ALL_FOLDS = [("SPROUT-o3mini", d) for d in ["RAGBench", "MMLU-Pro", "GPQA", "MuSR", "MATH"]] + \
            [("RouterBench-0shot", d) for d in ["MBPP", "Chinese-Eval", "GSM8K", "Enterprise-NLP", "MMLU"]]
SCHEDS = ["mixed_uniform", "ood_front_burst", "ood_mid_burst"]


def stream_grid(folds=None, bfs=(0.10, 0.20, 0.35), scheds=SCHEDS, seeds=(0, 1, 2), T=1500, pi_ood=0.40, fold_kw=None):
    """Yield (meta, fold, st, X, b, lam0) over the reduced main grid."""
    for ds, dom in (folds or ALL_FOLDS):
        fold = get_fold(ds, dom, **(fold_kw or {}))
        for bf in bfs:
            b = budget(fold, bf)
            l0 = lam0(fold, b)
            for sc in scheds:
                for sd in seeds:
                    st, X = make_stream(fold, T=T, pi_ood=pi_ood, schedule=sc, seed=sd)
                    yield {"dataset": ds, "domain": dom, "bf": bf, "schedule": sc, "seed": sd}, fold, st, X, b, l0
