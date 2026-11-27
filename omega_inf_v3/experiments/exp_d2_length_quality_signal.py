#!/usr/bin/env python3
"""D2 Length-Quality & Temporal Signal Diagnostic Suite (Sections 8 & 9).

STRICT ISOLATION & DEV-ONLY QUARANTINE:
  - Uses ONLY dev splits (`SPROUT` split 101, `FusionBench` split 101,
    `AutoBench Dev25` split 101, `Frontier` dev 25% split 101,
    `WinoGrande` dev 25% split 101).
  - Never inspects or evaluates on held-out test partitions.
  - Fits PromptFeaturizer, hat_log_out(x, m), and Q_hat(x, m) strictly on train rows.

Outputs:
  - omega_inf_v3/results/d2_length_quality_controls.csv
  - omega_inf_v3/results/d2_temporal_signal.csv
"""
from __future__ import annotations

import os
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.loaders import (
    RoutingDataset,
    load_autobench_contextual,
    load_fusionbench,
    load_sprout_with_tokens,
    make_lodo_splits,
)
from src.features.featurizer import PromptFeaturizer
from src.routing.bicar import extract_fast_prompt_meta
from src.routing.policies import StreamBatch, build_stream, calibrate_static_lambda, run_online_policy
from omega_inf_v2.src.fresh_loaders_v2 import (
    infer_tariffs_train_only,
    load_llmrouterbench_frontier,
    load_llmrouterbench_winogrande,
)
from omega_inf_v2.src.predictors_alt import FactorizedTokenCostPredictor

OUT_DIR = ROOT / "omega_inf_v3" / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CAPS = (1024, 2048, 4096, 8192, 16384, 32768, 65536)


# ---------------------------------------------------------------------------
# Data Loading & Strict Split-101 Dev Preparation
# ---------------------------------------------------------------------------

def _split_50_25_25(n_samples: int, seed: int = 101) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic 50% train / 25% dev / 25% sealed test split."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_samples)
    n_tr = int(round(0.50 * n_samples))
    n_dv = int(round(0.25 * n_samples))
    return perm[:n_tr], perm[n_tr : n_tr + n_dv], perm[n_tr + n_dv :]


def load_autobench_with_tokens() -> Tuple[RoutingDataset, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load AutoBench-2026-10 with aligned input, output, and reasoning token matrices."""
    ds = load_autobench_contextual()
    mdf = pd.read_parquet(ROOT / "data" / "raw" / "autobench_2026_matrix.parquet")
    mdf = mdf[mdf["model"].isin(ds.model_names)].copy()
    for col in ("input_tokens", "output_tokens", "reasoning_tokens"):
        mdf[col] = pd.to_numeric(mdf[col], errors="coerce")
    mdf["prompt_id_str"] = mdf["prompt_id"].astype(str)

    in_piv = mdf.pivot(index="prompt_id_str", columns="model", values="input_tokens").loc[ds.sample_ids, ds.model_names]
    out_piv = mdf.pivot(index="prompt_id_str", columns="model", values="output_tokens").loc[ds.sample_ids, ds.model_names]
    reas_piv = mdf.pivot(index="prompt_id_str", columns="model", values="reasoning_tokens").loc[ds.sample_ids, ds.model_names]

    in_tok = np.maximum(in_piv.to_numpy(dtype=np.float64), 0.0)
    out_tok = np.maximum(out_piv.to_numpy(dtype=np.float64), 0.0)
    reas_tok = np.maximum(reas_piv.to_numpy(dtype=np.float64), 0.0)
    vis_tok = np.maximum(out_tok - reas_tok, 0.0)
    return ds, in_tok, out_tok, reas_tok, vis_tok


def detect_cap_truncation(in_tok: np.ndarray, out_tok: np.ndarray, tol: float = 8.0) -> np.ndarray:
    """Detect suspected max_tokens or context-window cap hits in (N, M) token matrices.

    Flags a cell if:
      - out_tok is within +/- tol of {1024, 2048, 4096, 8192, 16384, 32768, 65536}, OR
      - (in_tok + out_tok) is within +/- tol of {8192, 16384, 32768, 65536}.
    """
    tot_tok = in_tok + out_tok
    capped = np.zeros_like(out_tok, dtype=bool)
    for c in CAPS:
        capped |= (np.abs(out_tok - c) <= tol)
        if c >= 8192:
            capped |= (np.abs(tot_tok - c) <= tol)
    return capped


def fit_train_only_predictors(
    prompts_tr: np.ndarray,
    Q_tr: np.ndarray,
    out_tok_tr: np.ndarray,
    prompts_dev: np.ndarray,
    seed: int = 101,
    small_data: bool = False,
) -> Dict[str, object]:
    """Fit PromptFeaturizer, hat_log_out (Ridge), and Q_hat (Ridge & HistGBR) strictly on train."""
    alpha = 10.0 if small_data else 3.0
    pf = PromptFeaturizer(
        max_features=5000 if small_data else 10000,
        svd_dim=32 if small_data else 48,
        ctx_svd_dim=8,
        random_state=seed,
    )
    f_tr = pf.fit_transform_all(prompts_tr)
    f_dv = pf.transform_all(prompts_dev)
    X_tr = f_tr["dense"]
    X_dv = f_dv["dense"]

    y_log_out_tr = np.log1p(np.maximum(out_tok_tr, 0.0))
    out_mod = Ridge(alpha=alpha, random_state=seed)
    out_mod.fit(X_tr, y_log_out_tr)
    hat_log_out_tr = np.clip(out_mod.predict(X_tr), 0.0, 12.0)
    hat_log_out_dv = np.clip(out_mod.predict(X_dv), 0.0, 12.0)

    q_ridge = Ridge(alpha=alpha, random_state=seed + 1)
    q_ridge.fit(X_tr, Q_tr)
    qhat_ridge_dv = np.clip(q_ridge.predict(X_dv), 0.0, 1.0)

    M = Q_tr.shape[1]
    hgb_mods = []
    qhat_hgb_dv = np.empty((len(prompts_dev), M), dtype=np.float64)
    for j in range(M):
        h = HistGradientBoostingRegressor(
            max_iter=80,
            max_depth=5,
            learning_rate=0.08,
            l2_regularization=1.0,
            random_state=seed + 100 + j,
        )
        h.fit(X_tr, Q_tr[:, j])
        hgb_mods.append(h)
        qhat_hgb_dv[:, j] = np.clip(h.predict(X_dv), 0.0, 1.0)

    return {
        "pf": pf,
        "f_tr": f_tr,
        "f_dv": f_dv,
        "out_mod": out_mod,
        "hat_log_out_tr": hat_log_out_tr,
        "hat_log_out_dv": hat_log_out_dv,
        "q_ridge": q_ridge,
        "qhat_ridge_dv": qhat_ridge_dv,
        "q_hgb": hgb_mods,
        "qhat_hgb_dv": qhat_hgb_dv,
    }


def prepare_all_dev_datasets() -> Dict[str, Dict[str, object]]:
    """Load all 5 datasets and extract strictly split-101 train/dev partitions."""
    bundles: Dict[str, Dict[str, object]] = {}

    # 1. SPROUT split 101 (LODO RAGBench: id_train, id_val, id_test, ood_test)
    ds_sp, sp_in, sp_out, sp_pin, sp_pout = load_sprout_with_tokens()
    sp_sp = make_lodo_splits(ds_sp, "RAGBench", seed=101)
    sp_tr = sp_sp["id_train"]
    sp_va = sp_sp["id_val"]
    sp_id_dev = sp_sp["id_test"]
    sp_ood_dev = sp_sp["ood_test"]
    sp_dev = np.concatenate([sp_id_dev, sp_ood_dev])
    sp_pred = fit_train_only_predictors(
        ds_sp.prompts[sp_tr], ds_sp.Q[sp_tr], sp_out[sp_tr], ds_sp.prompts[sp_dev], seed=101, small_data=False
    )
    bundles["SPROUT"] = {
        "ds": ds_sp, "in_tok": sp_in, "out_tok": sp_out, "p_in": sp_pin, "p_out": sp_pout,
        "tr_idx": sp_tr, "va_idx": sp_va, "dev_idx": sp_dev,
        "id_dev_rel": np.arange(len(sp_id_dev)),
        "ood_dev_rel": np.arange(len(sp_id_dev), len(sp_dev)),
        "pred": sp_pred,
    }

    # 2. FusionBench split 101 (50/25/25)
    ds_fb, fb_in, fb_out, fb_pin, fb_pout = load_fusionbench(return_tokens=True)
    fb_tr_all, fb_dev, _ = _split_50_25_25(ds_fb.n_samples, seed=101)
    n_fb_tr = int(round(0.80 * len(fb_tr_all)))
    fb_tr, fb_va = fb_tr_all[:n_fb_tr], fb_tr_all[n_fb_tr:]
    fb_pred = fit_train_only_predictors(
        ds_fb.prompts[fb_tr_all], ds_fb.Q[fb_tr_all], fb_out[fb_tr_all], ds_fb.prompts[fb_dev], seed=101, small_data=False
    )
    bundles["FusionBench"] = {
        "ds": ds_fb, "in_tok": fb_in, "out_tok": fb_out, "p_in": fb_pin, "p_out": fb_pout,
        "tr_idx": fb_tr_all, "tr_sub": fb_tr, "va_sub": fb_va, "dev_idx": fb_dev,
        "pred": fb_pred,
    }

    # 3. AutoBench Dev25 (50/25/25, seed=101)
    ds_ab, ab_in, ab_out, ab_reas, ab_vis = load_autobench_with_tokens()
    ab_tr_all, ab_dev, _ = _split_50_25_25(ds_ab.n_samples, seed=101)
    n_ab_tr = int(round(0.80 * len(ab_tr_all)))
    ab_tr, ab_va = ab_tr_all[:n_ab_tr], ab_tr_all[n_ab_tr:]
    ab_pred = fit_train_only_predictors(
        ds_ab.prompts[ab_tr_all], ds_ab.Q[ab_tr_all], ab_out[ab_tr_all], ds_ab.prompts[ab_dev], seed=101, small_data=True
    )
    # Also fit train-only hat_log_reas and hat_log_vis on AutoBench
    X_ab_tr = ab_pred["f_tr"]["dense"]
    X_ab_dv = ab_pred["f_dv"]["dense"]
    reas_mod = Ridge(alpha=10.0, random_state=102).fit(X_ab_tr, np.log1p(ab_reas[ab_tr_all]))
    vis_mod = Ridge(alpha=10.0, random_state=103).fit(X_ab_tr, np.log1p(ab_vis[ab_tr_all]))
    ab_pred["hat_log_reas_dv"] = np.clip(reas_mod.predict(X_ab_dv), 0.0, 12.0)
    ab_pred["hat_log_vis_dv"] = np.clip(vis_mod.predict(X_ab_dv), 0.0, 12.0)
    bundles["AutoBench"] = {
        "ds": ds_ab, "in_tok": ab_in, "out_tok": ab_out, "reas_tok": ab_reas, "vis_tok": ab_vis,
        "p_in": None, "p_out": None,
        "tr_idx": ab_tr_all, "tr_sub": ab_tr, "va_sub": ab_va, "dev_idx": ab_dev,
        "pred": ab_pred,
    }

    # 4. Frontier dev 25% split 101 (50/25/25)
    ds_fr, fr_in, fr_out, _, _ = load_llmrouterbench_frontier(return_tokens=True)
    fr_tr_all, fr_dev, _ = _split_50_25_25(ds_fr.n_samples, seed=101)
    n_fr_tr = int(round(0.80 * len(fr_tr_all)))
    fr_tr, fr_va = fr_tr_all[:n_fr_tr], fr_tr_all[n_fr_tr:]
    fr_pin, fr_pout = infer_tariffs_train_only(fr_in[fr_tr_all], fr_out[fr_tr_all], ds_fr.C[fr_tr_all])
    fr_pred = fit_train_only_predictors(
        ds_fr.prompts[fr_tr_all], ds_fr.Q[fr_tr_all], fr_out[fr_tr_all], ds_fr.prompts[fr_dev], seed=101, small_data=False
    )
    bundles["Frontier"] = {
        "ds": ds_fr, "in_tok": fr_in, "out_tok": fr_out, "p_in": fr_pin, "p_out": fr_pout,
        "tr_idx": fr_tr_all, "tr_sub": fr_tr, "va_sub": fr_va, "dev_idx": fr_dev,
        "pred": fr_pred,
    }

    # 5. WinoGrande dev 25% split 101 (50/25/25)
    ds_wg, wg_in, wg_out, _, _ = load_llmrouterbench_winogrande(return_tokens=True)
    wg_tr_all, wg_dev, _ = _split_50_25_25(ds_wg.n_samples, seed=101)
    n_wg_tr = int(round(0.80 * len(wg_tr_all)))
    wg_tr, wg_va = wg_tr_all[:n_wg_tr], wg_tr_all[n_wg_tr:]
    wg_pin, wg_pout = infer_tariffs_train_only(wg_in[wg_tr_all], wg_out[wg_tr_all], ds_wg.C[wg_tr_all])
    wg_pred = fit_train_only_predictors(
        ds_wg.prompts[wg_tr_all], ds_wg.Q[wg_tr_all], wg_out[wg_tr_all], ds_wg.prompts[wg_dev], seed=101, small_data=True
    )
    bundles["WinoGrande"] = {
        "ds": ds_wg, "in_tok": wg_in, "out_tok": wg_out, "p_in": wg_pin, "p_out": wg_pout,
        "tr_idx": wg_tr_all, "tr_sub": wg_tr, "va_sub": wg_va, "dev_idx": wg_dev,
        "pred": wg_pred,
    }

    return bundles


# ---------------------------------------------------------------------------
# Part A: Econometric Partial Correlation, Cluster-Robust SEs, and AUC
# ---------------------------------------------------------------------------

def _safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 5 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return np.nan
    r, _ = stats.spearmanr(x, y)
    return float(r)


def _safe_auc(y_bin: np.ndarray, score: np.ndarray) -> float:
    if len(y_bin) < 10:
        return np.nan
    pos = int(y_bin.sum())
    if pos == 0 or pos == len(y_bin):
        return np.nan
    return float(roc_auc_score(y_bin, score))


def _fwl_cluster_regression(
    y: np.ndarray,
    x: np.ndarray,
    Z: Optional[np.ndarray],
    cluster_prompt: np.ndarray,
    cluster_domain: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Frisch-Waugh-Lovell partial correlation & slope with Liang-Zeger cluster-robust SEs."""
    n = len(y)
    if n < 15:
        return {
            "partial_r": np.nan, "partial_p": np.nan, "beta_std": np.nan, "beta_raw": np.nan,
            "se_cluster_prompt": np.nan, "se_std_cluster_prompt": np.nan,
            "t_cluster_prompt": np.nan, "se_cluster_domain": np.nan,
            "x_perp": np.zeros(n),
        }

    if Z is None or Z.shape[1] == 0:
        Z_full = np.ones((n, 1), dtype=np.float64)
    else:
        Z_full = np.column_stack([np.ones(n, dtype=np.float64), Z])

    # Tiny ridge stabilization only for rank-deficient dummy combinations
    k = Z_full.shape[1]
    ZtZ = Z_full.T @ Z_full + 1e-9 * np.eye(k)
    beta_yZ = np.linalg.solve(ZtZ, Z_full.T @ y)
    beta_xZ = np.linalg.solve(ZtZ, Z_full.T @ x)
    y_perp = y - Z_full @ beta_yZ
    x_perp = x - Z_full @ beta_xZ

    denom_x = float(np.dot(x_perp, x_perp))
    denom_y = float(np.dot(y_perp, y_perp))
    if denom_x < 1e-12 or denom_y < 1e-12:
        return {
            "partial_r": np.nan, "partial_p": np.nan, "beta_std": np.nan, "beta_raw": np.nan,
            "se_cluster_prompt": np.nan, "se_std_cluster_prompt": np.nan,
            "t_cluster_prompt": np.nan, "se_cluster_domain": np.nan,
            "x_perp": x_perp,
        }

    xy = float(np.dot(x_perp, y_perp))
    beta_raw = xy / denom_x
    partial_r = xy / np.sqrt(denom_x * denom_y)
    sd_x = float(np.std(x))
    sd_y = float(np.std(y))
    scale_std = (sd_x / sd_y) if sd_y > 1e-12 else 0.0
    beta_std = beta_raw * scale_std

    resid = y_perp - beta_raw * x_perp
    score_vec = x_perp * resid

    def _cluster_se(clusters: np.ndarray) -> Tuple[float, int]:
        _, inv = np.unique(clusters, return_inverse=True)
        G = int(inv.max() + 1)
        if G < 2:
            return np.nan, G
        cluster_sums = np.bincount(inv, weights=score_vec, minlength=G)
        meat = float(np.sum(cluster_sums ** 2))
        dof_adj = (G / max(G - 1, 1)) * ((n - 1) / max(n - k - 1, 1))
        var_b = dof_adj * meat / (denom_x ** 2)
        return float(np.sqrt(max(var_b, 1e-18))), G

    _, G_check = np.unique(cluster_prompt, return_inverse=True)
    n_prompt_clusters = int(G_check.max() + 1)
    if (n - k - 1) < 10 or n_prompt_clusters < 6 or (denom_x / max(float(np.var(x)) * n, 1e-12)) < 1e-4:
        return {
            "partial_r": np.nan, "partial_p": np.nan, "beta_std": np.nan, "beta_raw": np.nan,
            "se_cluster_prompt": np.nan, "se_std_cluster_prompt": np.nan,
            "t_cluster_prompt": np.nan, "se_cluster_domain": np.nan,
            "x_perp": x_perp,
        }

    se_prompt, G_p = _cluster_se(cluster_prompt)
    t_prompt = beta_raw / se_prompt if (np.isfinite(se_prompt) and se_prompt > 0) else np.nan
    p_prompt = float(2.0 * stats.t.sf(abs(t_prompt), df=max(G_p - 1, 1))) if np.isfinite(t_prompt) else np.nan
    se_domain, _ = _cluster_se(cluster_domain) if cluster_domain is not None else (np.nan, 0)

    return {
        "partial_r": float(partial_r),
        "partial_p": p_prompt,
        "beta_std": float(beta_std),
        "beta_raw": float(beta_raw),
        "se_cluster_prompt": float(se_prompt),
        "se_std_cluster_prompt": float(se_prompt * scale_std) if np.isfinite(se_prompt) else np.nan,
        "t_cluster_prompt": float(t_prompt),
        "se_cluster_domain": float(se_domain),
        "x_perp": x_perp,
    }


def _one_hot(labels: np.ndarray, drop_first: bool = True) -> np.ndarray:
    uniq, inv = np.unique(labels, return_inverse=True)
    if len(uniq) <= 1:
        return np.empty((len(labels), 0), dtype=np.float64)
    mat = np.eye(len(uniq), dtype=np.float64)[inv]
    return mat[:, 1:] if drop_first else mat


def _build_panel(
    ds_name: str,
    b: Dict[str, object],
    q_backbone: str = "Ridge",
    custom_out_tok: Optional[np.ndarray] = None,
    custom_hat_log_out: Optional[np.ndarray] = None,
) -> pd.DataFrame:
    ds: RoutingDataset = b["ds"]
    dev_idx: np.ndarray = b["dev_idx"]
    pred: Dict[str, object] = b["pred"]

    Q_dev = ds.Q[dev_idx]
    in_dev = b["in_tok"][dev_idx]
    out_dev = custom_out_tok[dev_idx] if custom_out_tok is not None else b["out_tok"][dev_idx]
    hat_log_out_dev = custom_hat_log_out if custom_hat_log_out is not None else pred["hat_log_out_dv"]
    Q_hat_dev = pred["qhat_ridge_dv"] if q_backbone == "Ridge" else pred["qhat_hgb_dv"]

    N_dev, M = Q_dev.shape
    log_out = np.log1p(np.maximum(out_dev, 0.0))
    len_resid = log_out - hat_log_out_dev
    qual_resid = Q_dev - Q_hat_dev
    is_capped = detect_cap_truncation(in_dev, b["out_tok"][dev_idx], tol=8.0)

    # Leave-one-model-out peer prompt difficulty controls
    sum_q = Q_dev.sum(axis=1, keepdims=True)
    sum_lr = len_resid.sum(axis=1, keepdims=True)
    peer_q = (sum_q - Q_dev) / max(M - 1, 1)
    peer_len_resid = (sum_lr - len_resid) / max(M - 1, 1)

    surf_raw = pred["f_dv"]["surface_raw"]  # (N_dev, 10)
    domains_dev = ds.domains[dev_idx]
    prompt_ids_dev = np.arange(N_dev)

    # Flatten (N_dev, M) -> (N_dev * M,)
    p_idx = np.repeat(prompt_ids_dev, M)
    m_idx = np.tile(np.arange(M), N_dev)
    dom_col = np.repeat(domains_dev, M)
    mod_col = np.array([ds.model_names[j] for j in m_idx], dtype=object)

    data = {
        "prompt_local_id": p_idx,
        "model_idx": m_idx,
        "model": mod_col,
        "domain": dom_col,
        "y_true": Q_dev.ravel(),
        "q_hat": Q_hat_dev.ravel(),
        "qual_resid": qual_resid.ravel(),
        "out_tok": out_dev.ravel(),
        "in_tok": in_dev.ravel(),
        "log_out": log_out.ravel(),
        "log_in": np.log1p(np.maximum(in_dev.ravel(), 0.0)),
        "hat_log_out": hat_log_out_dev.ravel(),
        "len_resid": len_resid.ravel(),
        "is_capped": is_capped.ravel(),
        "peer_q": peer_q.ravel(),
        "peer_len_resid": peer_len_resid.ravel(),
    }
    for c_i in range(10):
        data[f"meta_{c_i}"] = np.repeat(surf_raw[:, c_i], M)
    return pd.DataFrame(data)


def _eval_specs_on_df(
    df: pd.DataFrame,
    dataset_name: str,
    subset_name: str,
    record_type: str,
    q_backbone: str,
    specs_to_run: Sequence[str] = (
        "Spec0_Raw",
        "Spec1_FE",
        "Spec2_PromptControls",
        "Spec3_Uncapped",
        "Spec4_PeerDifficulty",
        "Spec5_ShuffledControl",
    ),
    seed: int = 101,
) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    meta_cols = [f"meta_{c}" for c in range(10)]
    is_ab = (dataset_name == "AutoBench")

    def _err_slice(sub_df: pd.DataFrame, score_vec: np.ndarray) -> Tuple[float, int, int]:
        mask = sub_df["q_hat"].to_numpy() >= 0.5
        if mask.sum() < 15:
            return np.nan, 0, int(mask.sum())
        if is_ab:
            y_bin = (sub_df["qual_resid"].to_numpy()[mask] < -0.10).astype(int)
        else:
            y_bin = (sub_df["y_true"].to_numpy()[mask] == 0.0).astype(int)
        return _safe_auc(y_bin, score_vec[mask]), int(y_bin.sum()), int(mask.sum())

    # Mean within-(domain, model) Spearman for Spec 0
    dm_spears = []
    for (_, _), grp in df.groupby(["domain", "model"]):
        r = _safe_spearman(grp["out_tok"].to_numpy(), grp["y_true"].to_numpy())
        if np.isfinite(r):
            dm_spears.append(r)
    raw_sp_mean = float(np.mean(dm_spears)) if dm_spears else np.nan

    for sp_name in specs_to_run:
        if sp_name in ("Spec3_Uncapped", "Spec4_PeerDifficulty", "Spec5_ShuffledControl"):
            sub = df[~df["is_capped"]].reset_index(drop=True)
            n_excl = int(df["is_capped"].sum())
        else:
            sub = df
            n_excl = 0

        if len(sub) < 25:
            continue
        if record_type == "domain_heterogeneity" and sp_name != "Spec0_Raw" and sub["prompt_local_id"].nunique() < 20:
            continue

        fe_m = _one_hot(sub["model"].to_numpy(), drop_first=True)
        fe_d = _one_hot(sub["domain"].to_numpy(), drop_first=True)
        fe_md = np.hstack([fe_m, fe_d])

        if sp_name == "Spec0_Raw":
            # Demean within (model, domain) pairs
            md_keys = sub["model"].astype(str) + "||" + sub["domain"].astype(str)
            Z = _one_hot(md_keys.to_numpy(), drop_first=True)
            y = sub["y_true"].to_numpy()
            x = sub["log_out"].to_numpy()
        elif sp_name == "Spec1_FE":
            Z = fe_md
            y = sub["qual_resid"].to_numpy()
            x = sub["len_resid"].to_numpy()
        elif sp_name == "Spec2_PromptControls":
            Z = np.hstack([fe_md, sub[["q_hat", "hat_log_out", "log_in"] + meta_cols].to_numpy(dtype=np.float64)])
            y = sub["qual_resid"].to_numpy()
            x = sub["len_resid"].to_numpy()
        elif sp_name == "Spec3_Uncapped":
            Z = np.hstack([fe_md, sub[["q_hat", "hat_log_out", "log_in"] + meta_cols].to_numpy(dtype=np.float64)])
            y = sub["qual_resid"].to_numpy()
            x = sub["len_resid"].to_numpy()
        elif sp_name == "Spec4_PeerDifficulty":
            Z = np.hstack([
                fe_md,
                sub[["q_hat", "hat_log_out", "log_in"] + meta_cols + ["peer_q", "peer_len_resid"]].to_numpy(dtype=np.float64),
            ])
            y = sub["qual_resid"].to_numpy()
            x = sub["len_resid"].to_numpy()
        elif sp_name == "Spec5_ShuffledControl":
            Z = np.hstack([
                fe_md,
                sub[["q_hat", "hat_log_out", "log_in"] + meta_cols + ["peer_q", "peer_len_resid"]].to_numpy(dtype=np.float64),
            ])
            y = sub["qual_resid"].to_numpy()
            x = sub["len_resid"].to_numpy().copy()
            rng = np.random.default_rng(seed)
            for _, idx_grp in sub.groupby(["model", "domain"]).groups.items():
                arr = np.array(list(idx_grp), dtype=np.int64)
                x[arr] = rng.permutation(x[arr])
        else:
            raise ValueError(sp_name)

        res = _fwl_cluster_regression(
            y=y,
            x=x,
            Z=Z,
            cluster_prompt=sub["prompt_local_id"].to_numpy(),
            cluster_domain=sub["domain"].to_numpy() if sub["domain"].nunique() >= 2 else None,
        )
        auc_raw, n_pos, n_tot = _err_slice(sub, x)
        auc_perp, _, _ = _err_slice(sub, res["x_perp"])
        rows.append({
            "record_type": record_type,
            "dataset": dataset_name,
            "subset": subset_name,
            "q_backbone": q_backbone,
            "spec": sp_name,
            "n_obs": int(len(sub)),
            "n_clusters": int(sub["prompt_local_id"].nunique()),
            "n_capped_excluded": n_excl,
            "cap_rate": float(df["is_capped"].mean()),
            "raw_spearman": raw_sp_mean if sp_name == "Spec0_Raw" else np.nan,
            "partial_r": res["partial_r"],
            "partial_p": res["partial_p"],
            "beta_std": res["beta_std"],
            "beta_raw": res["beta_raw"],
            "se_cluster_prompt": res["se_cluster_prompt"],
            "se_std_cluster_prompt": res["se_std_cluster_prompt"],
            "t_cluster_prompt": res["t_cluster_prompt"],
            "se_cluster_domain": res["se_cluster_domain"],
            "auc_err_len_resid": auc_raw,
            "auc_err_x_perp": auc_perp,
            "n_err_pos": n_pos,
            "n_err_tot": n_tot,
        })
    return rows


def run_part_a(bundles: Dict[str, Dict[str, object]]) -> pd.DataFrame:
    print("\n=== PART A: Controlled Contemporaneous Length-Quality Analysis ===", flush=True)
    rows: List[Dict[str, object]] = []

    for ds_name, b in bundles.items():
        ds: RoutingDataset = b["ds"]
        dev_idx: np.ndarray = b["dev_idx"]
        in_dev = b["in_tok"][dev_idx]
        out_dev = b["out_tok"][dev_idx]
        Q_dev = ds.Q[dev_idx]
        dom_dev = ds.domains[dev_idx]
        capped_dev = detect_cap_truncation(in_dev, out_dev, tol=8.0)

        # 1. Per-(dataset, model) raw Spearman WITH vs WITHOUT capped rows + cap diagnosis
        for j, m_name in enumerate(ds.model_names):
            o_m = out_dev[:, j]
            q_m = Q_dev[:, j]
            cap_m = capped_dev[:, j]
            # Within-domain Spearman average across domains where model varies
            sp_all_list, sp_uncap_list = [], []
            for dom in np.unique(dom_dev):
                dm = (dom_dev == dom)
                r1 = _safe_spearman(o_m[dm], q_m[dm])
                if np.isfinite(r1):
                    sp_all_list.append(r1)
                dm_uc = dm & (~cap_m)
                r2 = _safe_spearman(o_m[dm_uc], q_m[dm_uc])
                if np.isfinite(r2):
                    sp_uncap_list.append(r2)
            rows.append({
                "record_type": "model_raw_vs_uncapped",
                "dataset": ds_name,
                "subset": m_name,
                "q_backbone": "Raw",
                "spec": "Spec0_WithCaps_vs_Uncapped",
                "n_obs": int(len(o_m)),
                "n_clusters": int(len(o_m)),
                "n_capped_excluded": int(cap_m.sum()),
                "cap_rate": float(cap_m.mean()),
                "raw_spearman": float(np.mean(sp_all_list)) if sp_all_list else np.nan,
                "partial_r": float(np.mean(sp_uncap_list)) if sp_uncap_list else np.nan,  # uncapped Spearman
                "partial_p": np.nan,
                "beta_std": float(np.percentile(o_m, 99)),  # store p99 out_tok
                "beta_raw": float(np.max(o_m)),             # store max out_tok
                "se_cluster_prompt": float(np.max(in_dev[:, j] + o_m)),  # store max total_tok
                "se_std_cluster_prompt": _safe_spearman(o_m, q_m),       # pooled Spearman
                "t_cluster_prompt": _safe_spearman(o_m[~cap_m], q_m[~cap_m]),
                "se_cluster_domain": np.nan,
                "auc_err_len_resid": np.nan,
                "auc_err_x_perp": np.nan,
                "n_err_pos": 0,
                "n_err_tot": 0,
            })

        # 2. Progressive 6-spec tests for both Ridge and HistGBR Q_hat
        for q_bb in ("Ridge", "HistGBR"):
            panel = _build_panel(ds_name, b, q_backbone=q_bb)
            rows.extend(_eval_specs_on_df(panel, ds_name, "all_models", "dataset_spec", q_bb))

            # 3. Domain heterogeneity (Ridge Q_hat to keep CSV focused & clear; all domains!)
            if q_bb == "Ridge":
                for dom in sorted(np.unique(dom_dev)):
                    sub_dom = panel[panel["domain"] == dom].reset_index(drop=True)
                    rows.extend(_eval_specs_on_df(
                        sub_dom,
                        ds_name,
                        str(dom),
                        "domain_heterogeneity",
                        q_bb,
                        specs_to_run=("Spec0_Raw", "Spec3_Uncapped", "Spec4_PeerDifficulty"),
                    ))

        # 4. AutoBench reasoning_tokens vs visible_tokens separation
        if ds_name == "AutoBench":
            for tok_kind, tok_arr, hat_arr in [
                ("output_tokens", b["out_tok"], b["pred"]["hat_log_out_dv"]),
                ("reasoning_tokens", b["reas_tok"], b["pred"]["hat_log_reas_dv"]),
                ("visible_tokens", b["vis_tok"], b["pred"]["hat_log_vis_dv"]),
            ]:
                p_tok = _build_panel(ds_name, b, q_backbone="Ridge", custom_out_tok=tok_arr, custom_hat_log_out=hat_arr)
                rows.extend(_eval_specs_on_df(
                    p_tok, ds_name, tok_kind, "autobench_token_split", "Ridge",
                    specs_to_run=("Spec1_FE", "Spec2_PromptControls", "Spec3_Uncapped", "Spec4_PeerDifficulty"),
                ))

        print(f"  [Part A] {ds_name} complete (N_dev={len(dev_idx)}, M={ds.n_models}, cap_rate={capped_dev.mean():.3f})", flush=True)

    df_a = pd.DataFrame(rows)
    df_a.to_csv(OUT_DIR / "d2_length_quality_controls.csv", index=False)
    print(f"[PART A] Saved {len(df_a)} rows to d2_length_quality_controls.csv", flush=True)
    return df_a


# ---------------------------------------------------------------------------
# Part B: Mandatory Temporal Signal Validation
# ---------------------------------------------------------------------------

def _acf_lag(x: np.ndarray, lag: int) -> float:
    if len(x) <= lag + 5:
        return np.nan
    a = x[:-lag]
    b = x[lag:]
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def _prosp_stats(pred: np.ndarray, qual_resid: np.ndarray, y_true: np.ndarray, q_hat: np.ndarray, is_ab: bool) -> Dict[str, float]:
    if len(pred) < 20 or np.std(pred) < 1e-12 or np.std(qual_resid) < 1e-12:
        return {"r": np.nan, "p": np.nan, "auc_err": np.nan, "n_eval": len(pred)}
    r, p = stats.pearsonr(pred, qual_resid)
    mask = q_hat >= 0.5
    if mask.sum() >= 15:
        y_bin = ((qual_resid[mask] < -0.10) if is_ab else (y_true[mask] == 0.0)).astype(int)
        auc_err = _safe_auc(y_bin, pred[mask])
    else:
        auc_err = np.nan
    return {"r": float(r), "p": float(p), "auc_err": auc_err, "n_eval": int(len(pred))}


def _simulate_ewma_on_sequence(
    len_resid_seq: np.ndarray,
    qual_resid_seq: np.ndarray,
    y_true_seq: np.ndarray,
    q_hat_seq: np.ndarray,
    alpha: float,
    is_ab: bool,
    warmup: int = 5,
) -> Dict[str, float]:
    T = len(len_resid_seq)
    pred_ewma = np.zeros(T, dtype=np.float64)
    state = 0.0
    for t in range(T):
        pred_ewma[t] = state
        state = (1.0 - alpha) * state + alpha * float(len_resid_seq[t])
    if T <= warmup + 10:
        return {"r": np.nan, "p": np.nan, "auc_err": np.nan, "pred_trace": pred_ewma}
    st = _prosp_stats(pred_ewma[warmup:], qual_resid_seq[warmup:], y_true_seq[warmup:], q_hat_seq[warmup:], is_ab)
    st["pred_trace"] = pred_ewma
    return st


def _run_pd_base_with_length_monitor(
    stream: StreamBatch,
    len_resid_mat: np.ndarray,
    prior_q: np.ndarray,
    prior_c: np.ndarray,
    cheapest_idx: int,
    strongest_idx: int,
    target_b: float,
    lambda_init: float,
    alphas: Tuple[float, ...] = (0.05, 0.10, 0.20),
    is_ab: bool = False,
) -> Dict[float, Dict[str, object]]:
    """Run standard PD-Base online routing and record causal ex-ante EWMA(len_resid_{<t}(m_t))."""
    res_pd = run_online_policy(
        stream,
        target_b=target_b,
        cheapest_idx=cheapest_idx,
        strongest_idx=strongest_idx,
        prior_q_mean=prior_q,
        prior_c_mean=prior_c,
        lambda_init=lambda_init,
        policy_type="pd_base",
        eta=0.02,
    )
    chosen = np.asarray(res_pd["chosen"], dtype=np.int64)
    T, M = stream.Q_true.shape
    qual_obs = np.array([stream.Q_true[t, chosen[t]] - stream.Q_hat[t, chosen[t]] for t in range(T)], dtype=np.float64)
    len_obs = np.array([len_resid_mat[t, chosen[t]] for t in range(T)], dtype=np.float64)
    y_obs = np.array([stream.Q_true[t, chosen[t]] for t in range(T)], dtype=np.float64)
    qh_obs = np.array([stream.Q_hat[t, chosen[t]] for t in range(T)], dtype=np.float64)

    out: Dict[float, Dict[str, object]] = {}
    for alpha in alphas:
        ewma_m = np.zeros(M, dtype=np.float64)
        obs_cnt = np.zeros(M, dtype=np.int64)
        pred_ewma = np.zeros(T, dtype=np.float64)
        valid_mask = np.zeros(T, dtype=bool)
        for t in range(T):
            m = int(chosen[t])
            pred_ewma[t] = ewma_m[m]
            valid_mask[t] = (obs_cnt[m] >= 3)
            ewma_m[m] = (1.0 - alpha) * ewma_m[m] + alpha * float(len_obs[t])
            obs_cnt[m] += 1
        st = _prosp_stats(pred_ewma[valid_mask], qual_obs[valid_mask], y_obs[valid_mask], qh_obs[valid_mask], is_ab)
        out[alpha] = {
            **st,
            "pred_trace": pred_ewma,
            "valid_mask": valid_mask,
            "chosen": chosen,
            "qual_obs": qual_obs,
            "len_obs": len_obs,
        }
    return out


def _calibrate_pd_params(b: Dict[str, object]) -> Tuple[np.ndarray, np.ndarray, float, float, int, int]:
    """Calibrate PD-Base target budget & lambda_init strictly on train/val (never dev)."""
    ds: RoutingDataset = b["ds"]
    if "va_idx" in b:
        tr, va = b["tr_idx"], b["va_idx"]
    else:
        tr, va = b["tr_sub"], b["va_sub"]
    pf = b["pred"]["pf"]
    f_tr = pf.transform_all(ds.prompts[tr])
    f_va = pf.transform_all(ds.prompts[va])
    alpha = 10.0 if ds.n_samples < 1000 else 3.0
    q_mod = Ridge(alpha=alpha, random_state=101).fit(f_tr["dense"], ds.Q[tr])
    c_mod = Ridge(alpha=alpha, random_state=101).fit(f_tr["dense"], np.log(np.maximum(ds.C[tr], 1e-7)))
    Qh_va = np.clip(q_mod.predict(f_va["dense"]), 0.0, 1.0)
    Ch_va = np.maximum(np.exp(np.clip(c_mod.predict(f_va["dense"]), -18.0, 2.0)), 1e-8)

    prior_c = ds.C[tr].mean(axis=0)
    prior_q = ds.Q[tr].mean(axis=0)
    c0, s0 = int(np.argmin(prior_c)), int(np.argmax(prior_q))
    target_b = float(prior_c[c0] + 0.20 * (prior_c[s0] - prior_c[c0]))
    lam0 = calibrate_static_lambda(Qh_va, Ch_va, ds.C[va], target_b, c0)
    return prior_q, prior_c, target_b, lam0, c0, s0


def run_part_b(bundles: Dict[str, Dict[str, object]]) -> pd.DataFrame:
    print("\n=== PART B: Temporal Signal Validation (Stationary, Burst/LODO, C1 Substitutions) ===", flush=True)
    rows: List[Dict[str, object]] = []
    alphas = (0.05, 0.10, 0.20)

    # ------------------------------------------------------------------
    # B1: Stationary i.i.d. dev streams (unselected & PD-Base bandit)
    # ------------------------------------------------------------------
    for ds_name, b in bundles.items():
        ds: RoutingDataset = b["ds"]
        is_ab = (ds_name == "AutoBench")
        dev_idx = b["dev_idx"]
        # For SPROUT stationary i.i.d., use id_test only (excluding OOD RAGBench)
        if ds_name == "SPROUT":
            rel = b["id_dev_rel"]
            eval_idx = dev_idx[rel]
            Q_hat_dv = b["pred"]["qhat_ridge_dv"][rel]
            hat_log_dv = b["pred"]["hat_log_out_dv"][rel]
            f_dv_dense = b["pred"]["f_dv"]["dense"][rel]
        else:
            eval_idx = dev_idx
            Q_hat_dv = b["pred"]["qhat_ridge_dv"]
            hat_log_dv = b["pred"]["hat_log_out_dv"]
            f_dv_dense = b["pred"]["f_dv"]["dense"]

        Q_dv = ds.Q[eval_idx]
        C_dv = ds.C[eval_idx]
        out_dv = b["out_tok"][eval_idx]
        len_resid_dv = np.log1p(np.maximum(out_dv, 0.0)) - hat_log_dv
        qual_resid_dv = Q_dv - Q_hat_dv

        # Also fit C_hat on train for PD-Base simulation
        tr_for_c = b["tr_idx"]
        f_tr_dense = b["pred"]["pf"].transform_all(ds.prompts[tr_for_c])["dense"]
        c_mod = Ridge(alpha=10.0 if is_ab else 3.0, random_state=101).fit(
            f_tr_dense, np.log(np.maximum(ds.C[tr_for_c], 1e-7))
        )
        C_hat_dv = np.maximum(np.exp(np.clip(c_mod.predict(f_dv_dense), -18.0, 2.0)), 1e-8)
        prior_q, prior_c, target_b, lam0, c0, s0 = _calibrate_pd_params(b)

        N_ev, M = Q_dv.shape
        T_bandit = 400 if is_ab else 1000
        z0 = np.zeros(N_ev)
        e0 = np.zeros_like(Q_dv)

        for seed in (0, 1, 2):
            rng = np.random.default_rng(1000 + seed)
            perm = rng.permutation(N_ev)  # pure i.i.d. without replacement for unselected ACF & EWMA
            T_u = min(1000, N_ev)
            u_idx = perm[:T_u]
            lr_u = len_resid_dv[u_idx]
            qr_u = qual_resid_dv[u_idx]
            yt_u = Q_dv[u_idx]
            qh_u = Q_hat_dv[u_idx]

            # Shuffled control (identical sequence re-permuted)
            shuf_perm = rng.permutation(T_u)

            acf1_l = float(np.nanmean([_acf_lag(lr_u[:, j], 1) for j in range(M)]))
            acf5_l = float(np.nanmean([_acf_lag(lr_u[:, j], 5) for j in range(M)]))
            acf10_l = float(np.nanmean([_acf_lag(lr_u[:, j], 10) for j in range(M)]))
            acf1_q = float(np.nanmean([_acf_lag(qr_u[:, j], 1) for j in range(M)]))
            acf5_q = float(np.nanmean([_acf_lag(qr_u[:, j], 5) for j in range(M)]))
            acf10_q = float(np.nanmean([_acf_lag(qr_u[:, j], 10) for j in range(M)]))

            for alpha in alphas:
                rs, ps, aucs, sh_rs, sh_aucs = [], [], [], [], []
                for j in range(M):
                    st_m = _simulate_ewma_on_sequence(lr_u[:, j], qr_u[:, j], yt_u[:, j], qh_u[:, j], alpha, is_ab)
                    st_sh = _simulate_ewma_on_sequence(
                        lr_u[shuf_perm, j], qr_u[shuf_perm, j], yt_u[shuf_perm, j], qh_u[shuf_perm, j], alpha, is_ab
                    )
                    if np.isfinite(st_m["r"]): rs.append(st_m["r"])
                    if np.isfinite(st_m["p"]): ps.append(st_m["p"])
                    if np.isfinite(st_m["auc_err"]): aucs.append(st_m["auc_err"])
                    if np.isfinite(st_sh["r"]): sh_rs.append(st_sh["r"])
                    if np.isfinite(st_sh["auc_err"]): sh_aucs.append(st_sh["auc_err"])

                rows.append({
                    "part": "B1_stationary_iid",
                    "dataset": ds_name,
                    "scenario": "Stationary_IID",
                    "stream_mode": "unselected_per_model",
                    "model_or_pair": f"mean_over_{M}_models",
                    "behavior_type": "stationary",
                    "alpha": alpha,
                    "seed": seed,
                    "T": T_u,
                    "lag1_acf_len": acf1_l,
                    "lag5_acf_len": acf5_l,
                    "lag10_acf_len": acf10_l,
                    "lag1_acf_qual": acf1_q,
                    "lag5_acf_qual": acf5_q,
                    "lag10_acf_qual": acf10_q,
                    "prosp_r": float(np.mean(rs)) if rs else np.nan,
                    "prosp_p": float(np.median(ps)) if ps else np.nan,
                    "prosp_auc_err": float(np.mean(aucs)) if aucs else np.nan,
                    "shuf_prosp_r": float(np.mean(sh_rs)) if sh_rs else np.nan,
                    "shuf_prosp_auc_err": float(np.mean(sh_aucs)) if sh_aucs else np.nan,
                    "auc_regime_or_swap": np.nan,
                    "shuf_auc_regime": np.nan,
                    "onset_or_detect_lag": np.nan,
                    "recovery_lag": np.nan,
                    "false_pos_rate": np.nan,
                    "delta_qual": np.nan,
                    "delta_len": np.nan,
                    "notes": "Mean across models on without-replacement dev stream",
                })

            # Bandit-selected stream under PD-Base
            st_b = build_stream(Q_dv, C_dv, Q_hat_dv, C_hat_dv, z0, e0, Q_dv, C_dv, Q_hat_dv, C_hat_dv, z0, e0,
                                T=T_bandit, pi_ood=0.0, schedule="id_only", seed=seed + 101)
            lr_st = len_resid_dv[st_b.indices]
            res_pd = _run_pd_base_with_length_monitor(
                st_b, lr_st, prior_q, prior_c, c0, s0, target_b, lam0, alphas=alphas, is_ab=is_ab
            )

            # Time-shuffled bandit observation stream
            shuf_b = rng.permutation(T_bandit)
            for alpha in alphas:
                d_a = res_pd[alpha]
                q_obs = d_a["qual_obs"]
                l_obs = d_a["len_obs"]
                # Lag ACFs on observed chosen stream
                l1_l, l5_l, l10_l = _acf_lag(l_obs, 1), _acf_lag(l_obs, 5), _acf_lag(l_obs, 10)
                l1_q, l5_q, l10_q = _acf_lag(q_obs, 1), _acf_lag(q_obs, 5), _acf_lag(q_obs, 10)

                # Shuffled control re-running per-model EWMA on shuffled stream
                ch_sh = d_a["chosen"][shuf_b]
                l_sh = l_obs[shuf_b]
                q_sh = q_obs[shuf_b]
                y_sh = np.array([st_b.Q_true[t, d_a["chosen"][t]] for t in range(T_bandit)])[shuf_b]
                qh_sh = np.array([st_b.Q_hat[t, d_a["chosen"][t]] for t in range(T_bandit)])[shuf_b]
                ewm_s = np.zeros(M); cnt_s = np.zeros(M, dtype=int); pr_s = np.zeros(T_bandit); vm_s = np.zeros(T_bandit, dtype=bool)
                for t in range(T_bandit):
                    m = int(ch_sh[t])
                    pr_s[t] = ewm_s[m]; vm_s[t] = cnt_s[m] >= 3
                    ewm_s[m] = (1.0 - alpha) * ewm_s[m] + alpha * l_sh[t]; cnt_s[m] += 1
                st_sh_b = _prosp_stats(pr_s[vm_s], q_sh[vm_s], y_sh[vm_s], qh_sh[vm_s], is_ab)

                rows.append({
                    "part": "B1_stationary_iid",
                    "dataset": ds_name,
                    "scenario": "Stationary_IID",
                    "stream_mode": "bandit_pd_base",
                    "model_or_pair": "PD-Base_selected",
                    "behavior_type": "stationary",
                    "alpha": alpha,
                    "seed": seed,
                    "T": T_bandit,
                    "lag1_acf_len": l1_l,
                    "lag5_acf_len": l5_l,
                    "lag10_acf_len": l10_l,
                    "lag1_acf_qual": l1_q,
                    "lag5_acf_qual": l5_q,
                    "lag10_acf_qual": l10_q,
                    "prosp_r": d_a["r"],
                    "prosp_p": d_a["p"],
                    "prosp_auc_err": d_a["auc_err"],
                    "shuf_prosp_r": st_sh_b["r"],
                    "shuf_prosp_auc_err": st_sh_b["auc_err"],
                    "auc_regime_or_swap": np.nan,
                    "shuf_auc_regime": np.nan,
                    "onset_or_detect_lag": np.nan,
                    "recovery_lag": np.nan,
                    "false_pos_rate": np.nan,
                    "delta_qual": np.nan,
                    "delta_len": np.nan,
                    "notes": f"PD-Base n_eval={d_a['n_eval']}",
                })
        print(f"  [B1] Stationary i.i.d. {ds_name} done", flush=True)

    # ------------------------------------------------------------------
    # B2: Non-stationary / domain-burst / LODO streams
    # ------------------------------------------------------------------
    burst_specs: List[Dict[str, object]] = []

    # 1-2: SPROUT LODO (ID -> RAGBench OOD)
    b_sp = bundles["SPROUT"]
    ds_sp = b_sp["ds"]
    id_rel = b_sp["id_dev_rel"]
    ood_rel = b_sp["ood_dev_rel"]
    tr_sp = b_sp["tr_idx"]
    f_tr_sp = b_sp["pred"]["pf"].transform_all(ds_sp.prompts[tr_sp])["dense"]
    c_mod_sp = Ridge(alpha=3.0, random_state=101).fit(f_tr_sp, np.log(np.maximum(ds_sp.C[tr_sp], 1e-7)))
    C_hat_sp_dv = np.maximum(np.exp(np.clip(c_mod_sp.predict(b_sp["pred"]["f_dv"]["dense"]), -18.0, 2.0)), 1e-8)
    lr_sp_dv = np.log1p(np.maximum(b_sp["out_tok"][b_sp["dev_idx"]], 0.0)) - b_sp["pred"]["hat_log_out_dv"]
    pq_sp, pc_sp, tb_sp, l0_sp, c0_sp, s0_sp = _calibrate_pd_params(b_sp)
    for sched in ("ood_mid_burst", "alternating_bursts"):
        burst_specs.append({
            "dataset": "SPROUT", "scenario": f"LODO_RAGBench_{sched}", "sched": sched, "pi_ood": 0.30,
            "Q_id": ds_sp.Q[b_sp["dev_idx"][id_rel]], "C_id": ds_sp.C[b_sp["dev_idx"][id_rel]],
            "Qh_id": b_sp["pred"]["qhat_ridge_dv"][id_rel], "Ch_id": C_hat_sp_dv[id_rel], "lr_id": lr_sp_dv[id_rel],
            "Q_ood": ds_sp.Q[b_sp["dev_idx"][ood_rel]], "C_ood": ds_sp.C[b_sp["dev_idx"][ood_rel]],
            "Qh_ood": b_sp["pred"]["qhat_ridge_dv"][ood_rel], "Ch_ood": C_hat_sp_dv[ood_rel], "lr_ood": lr_sp_dv[ood_rel],
            "prior_q": pq_sp, "prior_c": pc_sp, "target_b": tb_sp, "lam0": l0_sp, "c0": c0_sp, "s0": s0_sp, "models": ds_sp.model_names,
        })

    # 3-4: SPROUT domain burst (OpenHermes -> MATH / GPQA)
    dom_sp_dv = ds_sp.domains[b_sp["dev_idx"]]
    oh_m = (dom_sp_dv == "OpenHermes")
    for hard_dom in ("MATH", "GPQA"):
        hd_m = (dom_sp_dv == hard_dom)
        burst_specs.append({
            "dataset": "SPROUT", "scenario": f"DomainBurst_OpenHermes_to_{hard_dom}_mid", "sched": "ood_mid_burst", "pi_ood": 0.30,
            "Q_id": ds_sp.Q[b_sp["dev_idx"][oh_m]], "C_id": ds_sp.C[b_sp["dev_idx"][oh_m]],
            "Qh_id": b_sp["pred"]["qhat_ridge_dv"][oh_m], "Ch_id": C_hat_sp_dv[oh_m], "lr_id": lr_sp_dv[oh_m],
            "Q_ood": ds_sp.Q[b_sp["dev_idx"][hd_m]], "C_ood": ds_sp.C[b_sp["dev_idx"][hd_m]],
            "Qh_ood": b_sp["pred"]["qhat_ridge_dv"][hd_m], "Ch_ood": C_hat_sp_dv[hd_m], "lr_ood": lr_sp_dv[hd_m],
            "prior_q": pq_sp, "prior_c": pc_sp, "target_b": tb_sp, "lam0": l0_sp, "c0": c0_sp, "s0": s0_sp, "models": ds_sp.model_names,
        })

    # 5-7: Frontier domain bursts (SimpleQA -> HLE mid & alt, plus TRUE LODO excluding HLE)
    b_fr = bundles["Frontier"]
    ds_fr = b_fr["ds"]
    tr_fr = b_fr["tr_idx"]
    f_tr_fr = b_fr["pred"]["pf"].transform_all(ds_fr.prompts[tr_fr])["dense"]
    c_mod_fr = Ridge(alpha=3.0, random_state=101).fit(f_tr_fr, np.log(np.maximum(ds_fr.C[tr_fr], 1e-7)))
    C_hat_fr_dv = np.maximum(np.exp(np.clip(c_mod_fr.predict(b_fr["pred"]["f_dv"]["dense"]), -18.0, 2.0)), 1e-8)
    lr_fr_dv = np.log1p(np.maximum(b_fr["out_tok"][b_fr["dev_idx"]], 0.0)) - b_fr["pred"]["hat_log_out_dv"]
    pq_fr, pc_fr, tb_fr, l0_fr, c0_fr, s0_fr = _calibrate_pd_params(b_fr)
    dom_fr_dv = ds_fr.domains[b_fr["dev_idx"]]
    sqa_m = (dom_fr_dv == "simpleqa")
    hle_m = (dom_fr_dv == "hle")
    for sched in ("ood_mid_burst", "alternating_bursts"):
        burst_specs.append({
            "dataset": "Frontier", "scenario": f"DomainBurst_SimpleQA_to_HLE_{sched}", "sched": sched, "pi_ood": 0.30,
            "Q_id": ds_fr.Q[b_fr["dev_idx"][sqa_m]], "C_id": ds_fr.C[b_fr["dev_idx"][sqa_m]],
            "Qh_id": b_fr["pred"]["qhat_ridge_dv"][sqa_m], "Ch_id": C_hat_fr_dv[sqa_m], "lr_id": lr_fr_dv[sqa_m],
            "Q_ood": ds_fr.Q[b_fr["dev_idx"][hle_m]], "C_ood": ds_fr.C[b_fr["dev_idx"][hle_m]],
            "Qh_ood": b_fr["pred"]["qhat_ridge_dv"][hle_m], "Ch_ood": C_hat_fr_dv[hle_m], "lr_ood": lr_fr_dv[hle_m],
            "prior_q": pq_fr, "prior_c": pc_fr, "target_b": tb_fr, "lam0": l0_fr, "c0": c0_fr, "s0": s0_fr, "models": ds_fr.model_names,
        })

    # True LODO on Frontier: fit predictors on train excluding 'hle', burst MMLU-Pro -> HLE on dev
    tr_fr_nohle = tr_fr[ds_fr.domains[tr_fr] != "hle"]
    pr_nohle = fit_train_only_predictors(
        ds_fr.prompts[tr_fr_nohle], ds_fr.Q[tr_fr_nohle], b_fr["out_tok"][tr_fr_nohle], ds_fr.prompts[b_fr["dev_idx"]], seed=101
    )
    c_mod_nohle = Ridge(alpha=3.0, random_state=101).fit(
        pr_nohle["f_tr"]["dense"], np.log(np.maximum(ds_fr.C[tr_fr_nohle], 1e-7))
    )
    Ch_nohle_dv = np.maximum(np.exp(np.clip(c_mod_nohle.predict(pr_nohle["f_dv"]["dense"]), -18.0, 2.0)), 1e-8)
    lr_nohle_dv = np.log1p(np.maximum(b_fr["out_tok"][b_fr["dev_idx"]], 0.0)) - pr_nohle["hat_log_out_dv"]
    mmp_m = (dom_fr_dv == "mmlupro")
    burst_specs.append({
        "dataset": "Frontier", "scenario": "LODO_NoHLE_MMLUPro_to_HLE_mid", "sched": "ood_mid_burst", "pi_ood": 0.30,
        "Q_id": ds_fr.Q[b_fr["dev_idx"][mmp_m]], "C_id": ds_fr.C[b_fr["dev_idx"][mmp_m]],
        "Qh_id": pr_nohle["qhat_ridge_dv"][mmp_m], "Ch_id": Ch_nohle_dv[mmp_m], "lr_id": lr_nohle_dv[mmp_m],
        "Q_ood": ds_fr.Q[b_fr["dev_idx"][hle_m]], "C_ood": ds_fr.C[b_fr["dev_idx"][hle_m]],
        "Qh_ood": pr_nohle["qhat_ridge_dv"][hle_m], "Ch_ood": Ch_nohle_dv[hle_m], "lr_ood": lr_nohle_dv[hle_m],
        "prior_q": pq_fr, "prior_c": pc_fr, "target_b": tb_fr, "lam0": l0_fr, "c0": c0_fr, "s0": s0_fr, "models": ds_fr.model_names,
    })

    # 8: FusionBench domain burst (trivia_qa -> gpqa)
    b_fb = bundles["FusionBench"]
    ds_fb = b_fb["ds"]
    tr_fb = b_fb["tr_idx"]
    f_tr_fb = b_fb["pred"]["pf"].transform_all(ds_fb.prompts[tr_fb])["dense"]
    c_mod_fb = Ridge(alpha=3.0, random_state=101).fit(f_tr_fb, np.log(np.maximum(ds_fb.C[tr_fb], 1e-7)))
    C_hat_fb_dv = np.maximum(np.exp(np.clip(c_mod_fb.predict(b_fb["pred"]["f_dv"]["dense"]), -18.0, 2.0)), 1e-8)
    lr_fb_dv = np.log1p(np.maximum(b_fb["out_tok"][b_fb["dev_idx"]], 0.0)) - b_fb["pred"]["hat_log_out_dv"]
    pq_fb, pc_fb, tb_fb, l0_fb, c0_fb, s0_fb = _calibrate_pd_params(b_fb)
    dom_fb_dv = ds_fb.domains[b_fb["dev_idx"]]
    triv_m = (dom_fb_dv == "trivia_qa")
    gpqa_m = (dom_fb_dv == "gpqa")
    burst_specs.append({
        "dataset": "FusionBench", "scenario": "DomainBurst_TriviaQA_to_GPQA_mid", "sched": "ood_mid_burst", "pi_ood": 0.30,
        "Q_id": ds_fb.Q[b_fb["dev_idx"][triv_m]], "C_id": ds_fb.C[b_fb["dev_idx"][triv_m]],
        "Qh_id": b_fb["pred"]["qhat_ridge_dv"][triv_m], "Ch_id": C_hat_fb_dv[triv_m], "lr_id": lr_fb_dv[triv_m],
        "Q_ood": ds_fb.Q[b_fb["dev_idx"][gpqa_m]], "C_ood": ds_fb.C[b_fb["dev_idx"][gpqa_m]],
        "Qh_ood": b_fb["pred"]["qhat_ridge_dv"][gpqa_m], "Ch_ood": C_hat_fb_dv[gpqa_m], "lr_ood": lr_fb_dv[gpqa_m],
        "prior_q": pq_fb, "prior_c": pc_fb, "target_b": tb_fb, "lam0": l0_fb, "c0": c0_fb, "s0": s0_fb, "models": ds_fb.model_names,
    })

    T_burst = 1000
    for sp in burst_specs:
        M = sp["Q_id"].shape[1]
        z_id = np.zeros(len(sp["Q_id"])); e_id = np.zeros_like(sp["Q_id"])
        z_oo = np.zeros(len(sp["Q_ood"])); e_oo = np.zeros_like(sp["Q_ood"])
        for seed in (0, 1, 2):
            st = build_stream(
                sp["Q_id"], sp["C_id"], sp["Qh_id"], sp["Ch_id"], z_id, e_id,
                sp["Q_ood"], sp["C_ood"], sp["Qh_ood"], sp["Ch_ood"], z_oo, e_oo,
                T=T_burst, pi_ood=sp["pi_ood"], schedule=sp["sched"], seed=seed + 200,
            )
            lr_st = np.empty((T_burst, M), dtype=np.float64)
            lr_st[~st.is_ood] = sp["lr_id"][st.indices[~st.is_ood]]
            lr_st[st.is_ood] = sp["lr_ood"][st.indices[st.is_ood]]
            qr_st = st.Q_true - st.Q_hat

            rng = np.random.default_rng(2000 + seed)
            sh_perm = rng.permutation(T_burst)

            # Burst boundary indices for ood_mid_burst
            ood_pos = np.where(st.is_ood)[0]
            b_start, b_end = int(ood_pos[0]), int(ood_pos[-1] + 1)

            for alpha in alphas:
                rs, ps, auc_errs, auc_regs, sh_rs, sh_regs, onsets, recovs = [], [], [], [], [], [], [], []
                for j in range(M):
                    st_m = _simulate_ewma_on_sequence(lr_st[:, j], qr_st[:, j], st.Q_true[:, j], st.Q_hat[:, j], alpha, False)
                    st_sh = _simulate_ewma_on_sequence(
                        lr_st[sh_perm, j], qr_st[sh_perm, j], st.Q_true[sh_perm, j], st.Q_hat[sh_perm, j], alpha, False
                    )
                    tr_ew = st_m["pred_trace"]
                    tr_sh = st_sh["pred_trace"]
                    if np.isfinite(st_m["r"]): rs.append(st_m["r"])
                    if np.isfinite(st_m["p"]): ps.append(st_m["p"])
                    if np.isfinite(st_m["auc_err"]): auc_errs.append(st_m["auc_err"])
                    if np.isfinite(st_sh["r"]): sh_rs.append(st_sh["r"])

                    # Detect burst regime using directional deviation from pre-burst baseline
                    dir_sign = 1.0 if (sp["lr_ood"][:, j].mean() >= sp["lr_id"][:, j].mean()) else -1.0
                    auc_reg = _safe_auc(st.is_ood[10:].astype(int), dir_sign * tr_ew[10:])
                    auc_reg_sh = _safe_auc(st.is_ood[sh_perm][10:].astype(int), dir_sign * tr_sh[10:])
                    if np.isfinite(auc_reg): auc_regs.append(auc_reg)
                    if np.isfinite(auc_reg_sh): sh_regs.append(auc_reg_sh)

                    if sp["sched"] == "ood_mid_burst" and b_start >= 100:
                        pre = dir_sign * tr_ew[50:b_start]
                        mu_pre, sd_pre = float(np.mean(pre)), max(float(np.std(pre)), 1e-4)
                        thr_on = mu_pre + 1.5 * sd_pre
                        thr_off = mu_pre + 1.0 * sd_pre
                        hit_on = np.where((dir_sign * tr_ew[b_start:b_end]) >= thr_on)[0]
                        if len(hit_on) > 0:
                            onsets.append(float(hit_on[0]))
                        hit_off = np.where((dir_sign * tr_ew[b_end:]) <= thr_off)[0]
                        if len(hit_off) > 0:
                            recovs.append(float(hit_off[0]))

                rows.append({
                    "part": "B2_nonstationary_burst",
                    "dataset": sp["dataset"],
                    "scenario": sp["scenario"],
                    "stream_mode": "unselected_per_model",
                    "model_or_pair": f"mean_over_{M}_models",
                    "behavior_type": sp["sched"],
                    "alpha": alpha,
                    "seed": seed,
                    "T": T_burst,
                    "lag1_acf_len": float(np.nanmean([_acf_lag(lr_st[:, j], 1) for j in range(M)])),
                    "lag5_acf_len": float(np.nanmean([_acf_lag(lr_st[:, j], 5) for j in range(M)])),
                    "lag10_acf_len": float(np.nanmean([_acf_lag(lr_st[:, j], 10) for j in range(M)])),
                    "lag1_acf_qual": float(np.nanmean([_acf_lag(qr_st[:, j], 1) for j in range(M)])),
                    "lag5_acf_qual": np.nan,
                    "lag10_acf_qual": np.nan,
                    "prosp_r": float(np.mean(rs)) if rs else np.nan,
                    "prosp_p": float(np.median(ps)) if ps else np.nan,
                    "prosp_auc_err": float(np.mean(aucs)) if aucs else np.nan,
                    "shuf_prosp_r": float(np.mean(sh_rs)) if sh_rs else np.nan,
                    "shuf_prosp_auc_err": np.nan,
                    "auc_regime_or_swap": float(np.mean(auc_regs)) if auc_regs else np.nan,
                    "shuf_auc_regime": float(np.mean(sh_regs)) if sh_regs else np.nan,
                    "onset_or_detect_lag": float(np.mean(onsets)) if onsets else np.nan,
                    "recovery_lag": float(np.mean(recovs)) if recovs else np.nan,
                    "false_pos_rate": np.nan,
                    "delta_qual": float(qr_st[st.is_ood].mean() - qr_st[~st.is_ood].mean()),
                    "delta_len": float(lr_st[st.is_ood].mean() - lr_st[~st.is_ood].mean()),
                    "notes": f"n_onset={len(onsets)}/{M}, n_recov={len(recovs)}/{M}",
                })

            # Also test bandit_pd_base on the burst stream
            res_pd = _run_pd_base_with_length_monitor(
                st, lr_st, sp["prior_q"], sp["prior_c"], sp["c0"], sp["s0"], sp["target_b"], sp["lam0"], alphas=alphas, is_ab=False
            )
            for alpha in alphas:
                d_a = res_pd[alpha]
                vm = d_a["valid_mask"]
                pr_tr = d_a["pred_trace"]
                dir_sign_b = 1.0 if (lr_st[st.is_ood].mean() >= lr_st[~st.is_ood].mean()) else -1.0
                auc_reg_b = _safe_auc(st.is_ood[vm].astype(int), dir_sign_b * pr_tr[vm])
                rows.append({
                    "part": "B2_nonstationary_burst",
                    "dataset": sp["dataset"],
                    "scenario": sp["scenario"],
                    "stream_mode": "bandit_pd_base",
                    "model_or_pair": "PD-Base_selected",
                    "behavior_type": sp["sched"],
                    "alpha": alpha,
                    "seed": seed,
                    "T": T_burst,
                    "lag1_acf_len": _acf_lag(d_a["len_obs"], 1),
                    "lag5_acf_len": _acf_lag(d_a["len_obs"], 5),
                    "lag10_acf_len": _acf_lag(d_a["len_obs"], 10),
                    "lag1_acf_qual": _acf_lag(d_a["qual_obs"], 1),
                    "lag5_acf_qual": np.nan,
                    "lag10_acf_qual": np.nan,
                    "prosp_r": d_a["r"],
                    "prosp_p": d_a["p"],
                    "prosp_auc_err": d_a["auc_err"],
                    "shuf_prosp_r": np.nan,
                    "shuf_prosp_auc_err": np.nan,
                    "auc_regime_or_swap": auc_reg_b,
                    "shuf_auc_regime": np.nan,
                    "onset_or_detect_lag": np.nan,
                    "recovery_lag": np.nan,
                    "false_pos_rate": np.nan,
                    "delta_qual": float(d_a["qual_obs"][st.is_ood].mean() - d_a["qual_obs"][~st.is_ood].mean()),
                    "delta_len": float(d_a["len_obs"][st.is_ood].mean() - d_a["len_obs"][~st.is_ood].mean()),
                    "notes": f"PD-Base n_eval={d_a['n_eval']}",
                })
        print(f"  [B2] {sp['dataset']} | {sp['scenario']} done", flush=True)

    # ------------------------------------------------------------------
    # B3: Controlled Silent Substitution Transitions (C1 preview on dev)
    # ------------------------------------------------------------------
    c1_transitions = [
        # (dataset, old_model, new_model, label, expected_type, trap_note)
        ("SPROUT", "wxai-llama-3-1-70b-instruct", "wxai-llama-3-3-70b-instruct",
         "Llama-3.1-70B->Llama-3.3-70B", "qual=_len=", "Benign silent version refresh (minor length drop)"),
        ("Frontier", "deepseek-v3-0324", "deepseek-r1-0528",
         "DeepSeek-V3->DeepSeek-R1", "qual+_len+", "FALSE-POSITIVE TRAP: reasoning upgrade (qual up, len up)"),
        ("SPROUT", "openai-gpt-4o", "aws-titan-text-premier-v1",
         "GPT-4o->Titan-Premier", "qual-_len-", "Terse degradation (qual down, len down)"),
        ("WinoGrande", "Qwen3-8B", "DeepSeek-R1-Distill-Qwen-7B",
         "Qwen3-8B->DeepSeek-R1-Distill-7B", "qual-_len+", "Overthinking degradation (qual down, len up)"),
        ("WinoGrande", "gemma-2-9b-it", "DeepSeek-R1-Distill-Qwen-7B",
         "Gemma2-9B->DeepSeek-R1-Distill-7B", "qual-_len+", "Strong verbose degradation (qual down, len strongly up)"),
        ("SPROUT", "openai-gpt-4o-mini", "wxai-llama-3-2-1b-instruct",
         "GPT-4o-mini->Llama-3.2-1B", "qual-_len=", "FALSE-NEGATIVE TRAP: catastrophic qual drop at near-equal len"),
        ("FusionBench", "palmyra-creative-122b", "llama-3.1-8b-instruct",
         "Palmyra-122B->Llama-3.1-8B", "qual-_len=", "FALSE-NEGATIVE TRAP: qual drop at equal length"),
        ("FusionBench", "llama-3.1-nemotron-51b-instruct", "llama-3.3-nemotron-super-49b-v1",
         "Nemotron-51B->Nemotron-49B-Super", "qual=_len+", "FALSE-POSITIVE TRAP: verbosity bloat at equal quality"),
        ("Frontier", "kimi-k2-0905", "glm-4.6",
         "Kimi-K2->GLM-4.6", "qual=_len+", "FALSE-POSITIVE TRAP: verbosity increase at equal quality"),
        ("Frontier", "intern-s1", "gpt-5",
         "Intern-S1->GPT-5", "qual+_len-", "Concise quality upgrade (qual up, len down)"),
        ("WinoGrande", "DeepSeek-R1-Distill-Qwen-7B", "gemma-2-9b-it",
         "DeepSeek-R1-Distill-7B->Gemma2-9B", "qual+_len-", "Concise quality upgrade (qual up, len strongly down)"),
        ("FusionBench", "qwen2-7b-instruct", "qwen2.5-7b-instruct",
         "Qwen2-7B->Qwen2.5-7B", "qual=_len-", "Concise neutral refresh (qual equal, len down)"),
        ("Frontier", "deepseek-v3-0324", "qwen3-235b-a22b-2507",
         "DeepSeek-V3->Qwen3-235B", "qual+_len=", "Quality upgrade at near-equal length"),
        ("FusionBench", "granite-34b-code-instruct", "llama-3.1-70b-instruct",
         "Granite-34B->Llama-3.1-70B", "qual+_len=", "Large quality upgrade at near-equal length"),
    ]

    T_c1 = 1000
    t_swap = 400
    for ds_name, m_old_name, m_new_name, lbl, exp_type, trap_note in c1_transitions:
        b = bundles[ds_name]
        ds: RoutingDataset = b["ds"]
        m_old = ds.model_names.index(m_old_name)
        m_new = ds.model_names.index(m_new_name)

        if ds_name == "SPROUT":
            rel = b["id_dev_rel"]
            eval_idx = b["dev_idx"][rel]
            Q_hat_dv = b["pred"]["qhat_ridge_dv"][rel]
            hat_log_dv = b["pred"]["hat_log_out_dv"][rel]
            f_dv_dense = b["pred"]["f_dv"]["dense"][rel]
        else:
            eval_idx = b["dev_idx"]
            Q_hat_dv = b["pred"]["qhat_ridge_dv"]
            hat_log_dv = b["pred"]["hat_log_out_dv"]
            f_dv_dense = b["pred"]["f_dv"]["dense"]

        Q_dv = ds.Q[eval_idx]
        C_dv = ds.C[eval_idx]
        out_dv = b["out_tok"][eval_idx]
        tr_c = b["tr_idx"]
        c_mod = Ridge(alpha=3.0, random_state=101).fit(
            b["pred"]["pf"].transform_all(ds.prompts[tr_c])["dense"], np.log(np.maximum(ds.C[tr_c], 1e-7))
        )
        C_hat_dv = np.maximum(np.exp(np.clip(c_mod.predict(f_dv_dense), -18.0, 2.0)), 1e-8)
        prior_q, prior_c, target_b, lam0, c0, s0 = _calibrate_pd_params(b)

        for seed in (0, 1, 2):
            rng = np.random.default_rng(3000 + seed)
            draw = rng.choice(len(eval_idx), size=T_c1, replace=True)
            is_post = np.arange(T_c1) >= t_swap

            # Silent swap on dedicated arm m_old -> m_new (router thinks arm is m_old)
            y_obs = np.where(is_post, Q_dv[draw, m_new], Q_dv[draw, m_old])
            out_obs = np.where(is_post, out_dv[draw, m_new], out_dv[draw, m_old])
            qh_obs = Q_hat_dv[draw, m_old]
            hlo_obs = hat_log_dv[draw, m_old]

            lr_obs = np.log1p(np.maximum(out_obs, 0.0)) - hlo_obs
            qr_obs = y_obs - qh_obs
            dq = float(qr_obs[is_post].mean() - qr_obs[~is_post].mean())
            dl = float(lr_obs[is_post].mean() - lr_obs[~is_post].mean())

            sh_perm = rng.permutation(T_c1)
            for alpha in alphas:
                st_d = _simulate_ewma_on_sequence(lr_obs, qr_obs, y_obs, qh_obs, alpha, False, warmup=20)
                st_sh = _simulate_ewma_on_sequence(
                    lr_obs[sh_perm], qr_obs[sh_perm], y_obs[sh_perm], qh_obs[sh_perm], alpha, False, warmup=20
                )
                tr_ew = st_d["pred_trace"]
                pre_tr = tr_ew[50:t_swap]
                mu_pre, sd_pre = float(np.mean(pre_tr)), max(float(np.std(pre_tr)), 1e-4)
                dev_score = np.abs(tr_ew - mu_pre)
                auc_abs = _safe_auc(is_post[50:].astype(int), dev_score[50:])
                sign_d = 1.0 if dl >= 0 else -1.0
                auc_signed = _safe_auc(is_post[50:].astype(int), sign_d * tr_ew[50:])
                auc_sh = _safe_auc(is_post[sh_perm][50:].astype(int), np.abs(st_sh["pred_trace"][50:] - mu_pre))

                thr = mu_pre * 0.0 + 2.0 * sd_pre  # deviation from mu_pre > 2 * sd_pre
                fp_rate = float((dev_score[50:t_swap] > thr).mean())
                hits = np.where(dev_score[t_swap:] > thr)[0]
                det_delay = float(hits[0]) if len(hits) > 0 else np.nan

                rows.append({
                    "part": "B3_silent_substitution_c1",
                    "dataset": ds_name,
                    "scenario": lbl,
                    "stream_mode": "dedicated_arm",
                    "model_or_pair": f"{m_old_name}->{m_new_name}",
                    "behavior_type": exp_type,
                    "alpha": alpha,
                    "seed": seed,
                    "T": T_c1,
                    "lag1_acf_len": _acf_lag(lr_obs, 1),
                    "lag5_acf_len": _acf_lag(lr_obs, 5),
                    "lag10_acf_len": _acf_lag(lr_obs, 10),
                    "lag1_acf_qual": _acf_lag(qr_obs, 1),
                    "lag5_acf_qual": np.nan,
                    "lag10_acf_qual": np.nan,
                    "prosp_r": st_d["r"],
                    "prosp_p": st_d["p"],
                    "prosp_auc_err": st_d["auc_err"],
                    "shuf_prosp_r": st_sh["r"],
                    "shuf_prosp_auc_err": st_sh["auc_err"],
                    "auc_regime_or_swap": auc_abs,
                    "shuf_auc_regime": auc_sh,
                    "onset_or_detect_lag": det_delay,
                    "recovery_lag": auc_signed,  # store signed swap-detection AUC here for B3
                    "false_pos_rate": fp_rate,
                    "delta_qual": dq,
                    "delta_len": dl,
                    "notes": trap_note,
                })

            # Also simulate realistic bandit_pd_base where m_old is silently replaced by m_new at t_swap
            Q_c1 = Q_dv[draw].copy()
            C_c1 = C_dv[draw].copy()
            out_c1 = out_dv[draw].copy()
            Q_c1[t_swap:, m_old] = Q_c1[t_swap:, m_new]
            C_c1[t_swap:, m_old] = C_c1[t_swap:, m_new]
            out_c1[t_swap:, m_old] = out_c1[t_swap:, m_new]
            lr_c1 = np.log1p(np.maximum(out_c1, 0.0)) - hat_log_dv[draw]
            st_c1 = StreamBatch(
                draw, is_post, Q_c1, C_c1, Q_hat_dv[draw], C_hat_dv[draw],
                np.zeros(T_c1), np.zeros_like(Q_c1), lbl, 0.60, seed,
            )
            res_pd_c1 = _run_pd_base_with_length_monitor(
                st_c1, lr_c1, prior_q, prior_c, c0, s0, target_b, lam0, alphas=(0.10,), is_ab=False
            )
            d10 = res_pd_c1[0.10]
            ch_arm = d10["chosen"] == m_old
            n_pre_arm = int((ch_arm & (~is_post)).sum())
            n_post_arm = int((ch_arm & is_post).sum())
            if n_pre_arm >= 10 and n_post_arm >= 10:
                pr_arm = d10["pred_trace"][ch_arm]
                post_arm = is_post[ch_arm]
                mu_pa = float(np.mean(pr_arm[~post_arm]))
                auc_bandit_swap = _safe_auc(post_arm.astype(int), np.abs(pr_arm - mu_pa))
            else:
                auc_bandit_swap = np.nan
            rows.append({
                "part": "B3_silent_substitution_c1",
                "dataset": ds_name,
                "scenario": lbl,
                "stream_mode": "bandit_pd_base",
                "model_or_pair": f"{m_old_name}->{m_new_name}",
                "behavior_type": exp_type,
                "alpha": 0.10,
                "seed": seed,
                "T": T_c1,
                "lag1_acf_len": np.nan, "lag5_acf_len": np.nan, "lag10_acf_len": np.nan,
                "lag1_acf_qual": np.nan, "lag5_acf_qual": np.nan, "lag10_acf_qual": np.nan,
                "prosp_r": d10["r"],
                "prosp_p": d10["p"],
                "prosp_auc_err": d10["auc_err"],
                "shuf_prosp_r": np.nan,
                "shuf_prosp_auc_err": np.nan,
                "auc_regime_or_swap": auc_bandit_swap,
                "shuf_auc_regime": np.nan,
                "onset_or_detect_lag": np.nan,
                "recovery_lag": np.nan,
                "false_pos_rate": np.nan,
                "delta_qual": dq,
                "delta_len": dl,
                "notes": f"n_pre_arm={n_pre_arm}, n_post_arm={n_post_arm} | {trap_note}",
            })
        print(f"  [B3] {ds_name} | {lbl} ({exp_type}) done", flush=True)

    df_b = pd.DataFrame(rows)
    df_b.to_csv(OUT_DIR / "d2_temporal_signal.csv", index=False)
    print(f"[PART B] Saved {len(df_b)} rows to d2_temporal_signal.csv", flush=True)
    return df_b


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--parts", default="ab", choices=("a", "b", "ab"))
    args = parser.parse_args()

    t0 = time.perf_counter()
    print("=== OMEGA_INF_V3: D2 Length-Quality & Temporal Signal Validation ===", flush=True)
    bundles = prepare_all_dev_datasets()
    n_a = n_b = 0
    if "a" in args.parts:
        df_a = run_part_a(bundles)
        n_a = len(df_a)
    if "b" in args.parts:
        df_b = run_part_b(bundles)
        n_b = len(df_b)
    print(f"\n[DONE] Completed Part A ({n_a} rows) & Part B ({n_b} rows) in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
