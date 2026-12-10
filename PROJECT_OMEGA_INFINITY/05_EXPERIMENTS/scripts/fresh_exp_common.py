#!/usr/bin/env python3
"""
Shared Strict-Firewall Utilities for Fresh Confirmatory Experiments (`X4`, `X5`, `E08`, `E09`, `X3`).
Zero online Q_true leakage; strictly causal train-only features/predictors/shocks;
reuses `02_SCIENTIFIC_REPAIRS/src/*` and `BiCaRSharedCalibrator`.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler

import os
# Repo-relative root (was a hard-coded macOS path); override with BICAR_ROOT.
ROOT = Path(os.environ.get("BICAR_ROOT", str(Path(__file__).resolve().parents[3])))
REPAIR_SRC = ROOT / "PROJECT_OMEGA_INFINITY" / "02_SCIENTIFIC_REPAIRS" / "src"
for p in (str(ROOT), str(REPAIR_SRC)):
    if p not in sys.path:
        sys.path.insert(0, p)

from lp_oracle_repaired import solve_fractional_lp_exact  # noqa: E402
from router_repaired import PerModelEWMA, _pick_on_state, run_repaired_router  # noqa: E402
from static_lambda_repaired import calibrate_static_lambda_safe  # noqa: E402
from stats_repaired import cluster_and_family_inference, common_interval_multi_contrast  # noqa: E402
from tariff_repaired import compute_public_tariff_informed_cost  # noqa: E402
from omega_inf_v2.src.calibrators_alt import BiCaRSharedCalibrator  # noqa: E402


FAMILIES = {
    "xRouteBench-Generic": {
        "path": ROOT / "PROJECT_OMEGA_INFINITY" / "05_EXPERIMENTS" / "data" / "xroutebench_generic_fresh.parquet",
        "lodo_domains": ["openbook_qa", "mmlu", "gsm8k", "squad", "hellaswag", "boolq"],
    },
    "LLMRouterBench-Untouched20": {
        "path": ROOT / "PROJECT_OMEGA_INFINITY" / "05_EXPERIMENTS" / "data" / "llmrouterbench_untouched20_fresh.parquet",
        "lodo_domains": ["meld", "korbench", "bbh", "medqa", "kandk", "emorynlp"],
    },
}


def load_fresh_family(name: str) -> Dict[str, object]:
    cfg = FAMILIES[name]
    df = pd.read_parquet(cfg["path"])
    models = sorted([c.replace("score__", "") for c in df.columns if c.startswith("score__")])
    Q = df[[f"score__{m}" for m in models]].to_numpy(dtype=np.float64)
    C = df[[f"cost__{m}" for m in models]].to_numpy(dtype=np.float64)
    in_tok = df[[f"in_tok__{m}" for m in models]].to_numpy(dtype=np.float64)
    out_tok = df[[f"out_tok__{m}" for m in models]].to_numpy(dtype=np.float64)
    p_in = np.array([float(df[f"p_in__{m}"].iloc[0]) for m in models], dtype=np.float64) if f"p_in__{models[0]}" in df.columns else None
    p_out = np.array([float(df[f"p_out__{m}"].iloc[0]) for m in models], dtype=np.float64) if f"p_out__{models[0]}" in df.columns else None
    assert np.all(np.isfinite(Q)) and np.all(np.isfinite(C)) and np.all(C > 0.0)
    return {
        "name": name,
        "df": df,
        "prompts": np.asarray(df["prompt"].tolist(), dtype=object),
        "domains": np.asarray(df["domain"].tolist(), dtype=object),
        "models": models,
        "Q": Q,
        "C": C,
        "in_tok": in_tok,
        "out_tok": out_tok,
        "p_in": p_in,
        "p_out": p_out,
        "lodo_domains": list(cfg["lodo_domains"]),
    }


def _lexical_features(prompts: np.ndarray) -> np.ndarray:
    rows = []
    for p in prompts:
        s = str(p or "")
        n_ch = max(len(s), 1)
        words_list = re.findall(r"[A-Za-z0-9_]+", s)
        n_w = len(words_list)
        digits = sum(c.isdigit() for c in s)
        upper = sum(c.isupper() for c in s)
        qmarks = s.count("?")
        code_sym = sum(s.count(ch) for ch in ("{", "}", "def ", "return", "```", "=="))
        math_sym = sum(s.count(ch) for ch in ("+", "=", "\\frac", "$", "^"))
        lines = s.count("\n") + 1
        rows.append([
            np.log1p(n_ch),
            np.log1p(n_w),
            np.log1p(lines),
            digits / n_ch,
            upper / n_ch,
            qmarks / max(n_w, 1),
            np.log1p(code_sym),
            np.log1p(math_sym),
        ])
    return np.asarray(rows, dtype=np.float64)


def build_causal_features(prompts_tr: np.ndarray, prompts_other: List[np.ndarray]) -> Tuple[np.ndarray, List[np.ndarray]]:
    """Fit TF-IDF + SVD + StandardScaler strictly on prompts_tr; transform prompts_other."""
    lex_tr = _lexical_features(prompts_tr)
    vec = TfidfVectorizer(max_features=800, ngram_range=(1, 2), sublinear_tf=True, min_df=2)
    tf_tr = vec.fit_transform([str(x) for x in prompts_tr])
    n_comp = min(16, max(2, tf_tr.shape[1] - 1), max(2, tf_tr.shape[0] - 1))
    svd = TruncatedSVD(n_components=n_comp, random_state=42)
    sv_tr = svd.fit_transform(tf_tr)
    raw_tr = np.hstack([lex_tr, sv_tr])
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(raw_tr)

    outs = []
    for arr in prompts_other:
        lex_o = _lexical_features(arr)
        sv_o = svd.transform(vec.transform([str(x) for x in arr]))
        outs.append(scaler.transform(np.hstack([lex_o, sv_o])))
    return X_tr, outs


def fit_predictors_train_only(
    X_tr: np.ndarray,
    X_evals: List[np.ndarray],
    Q_tr: np.ndarray,
    C_tr: np.ndarray,
    out_tok_tr: np.ndarray,
    in_tok_tr: np.ndarray,
    dom_tr: np.ndarray,
    dom_evals: List[np.ndarray],
    seed: int,
    p_in_known: Optional[np.ndarray] = None,
    p_out_known: Optional[np.ndarray] = None,
) -> Dict[str, object]:
    """Fit all Q predictors, base C_hat predictor, out_tok_hat, and implied tariffs strictly on id_train."""
    N_tr, M = Q_tr.shape
    g_mean = np.mean(Q_tr, axis=0)
    dom_map: Dict[str, np.ndarray] = {}
    for d in np.unique(dom_tr):
        mask = dom_tr == d
        if np.sum(mask) >= 5:
            dom_map[str(d)] = np.mean(Q_tr[mask], axis=0)

    knn = KNeighborsRegressor(n_neighbors=min(15, max(2, N_tr // 5)), weights="distance")
    knn.fit(X_tr, Q_tr)
    ridge_q = Ridge(alpha=50.0)
    ridge_q.fit(X_tr, Q_tr)
    et_q = ExtraTreesRegressor(n_estimators=60, min_samples_leaf=10, n_jobs=1, random_state=seed)
    et_q.fit(X_tr, Q_tr)
    hgbr_models = []
    for m in range(M):
        hb = HistGradientBoostingRegressor(max_iter=50, max_depth=4, min_samples_leaf=20, random_state=seed + m)
        hb.fit(X_tr, Q_tr[:, m])
        hgbr_models.append(hb)

    # Cost predictor in log space strictly on train
    ridge_logc = Ridge(alpha=50.0)
    ridge_logc.fit(X_tr, np.log(np.maximum(C_tr, 1e-12)))

    # Output token predictor on train for Tier-2 TariffInformed
    ridge_logout = Ridge(alpha=50.0)
    ridge_logout.fit(X_tr, np.log1p(np.maximum(out_tok_tr, 0.0)))

    # Estimate (p_in, p_out) strictly from id_train if not supplied in metadata
    if p_in_known is not None and p_out_known is not None:
        pin_est = np.asarray(p_in_known, dtype=np.float64)
        pout_est = np.asarray(p_out_known, dtype=np.float64)
    else:
        pin_est = np.zeros(M, dtype=np.float64)
        pout_est = np.zeros(M, dtype=np.float64)
        for m in range(M):
            A = np.column_stack([in_tok_tr[:, m], out_tok_tr[:, m]])
            w, *_ = np.linalg.lstsq(A, C_tr[:, m], rcond=None)
            w = np.maximum(w, 0.0)
            pin_est[m] = w[0] * 1e6
            pout_est[m] = w[1] * 1e6

    preds_per_split = []
    for Xe, de in zip(X_evals, dom_evals):
        n = len(Xe)
        q_gm = np.tile(g_mean, (n, 1))
        q_dm = np.vstack([dom_map.get(str(d), g_mean) for d in de])
        q_knn = np.clip(knn.predict(Xe), 0.0, 1.0)
        q_ridge = np.clip(ridge_q.predict(Xe), 0.0, 1.0)
        q_et = np.clip(et_q.predict(Xe), 0.0, 1.0)
        q_hgbr = np.clip(np.column_stack([hb.predict(Xe) for hb in hgbr_models]), 0.0, 1.0)
        c_hat = np.maximum(np.exp(ridge_logc.predict(Xe)), 1e-9)
        out_hat = np.maximum(np.expm1(ridge_logout.predict(Xe)), 0.0)
        preds_per_split.append({
            "Q": {
                "GlobalMean": q_gm,
                "DomainMean": q_dm,
                "kNN": q_knn,
                "Ridge": q_ridge,
                "HistGBR": q_hgbr,
                "ExtraTrees": q_et,
            },
            "C_hat": c_hat,
            "out_tok_hat": out_hat,
        })

    return {
        "splits": preds_per_split,
        "p_in_per_1m": pin_est,
        "p_out_per_1m": pout_est,
    }


def select_train_only_shock(
    Q_tr: np.ndarray,
    C_tr: np.ndarray,
    up_k: int = 2,
    up_mult: float = 4.0,
    down_k: int = 2,
    down_mult: float = 0.25,
) -> np.ndarray:
    """Fix F-P0-03: select shock arms strictly from id_train statistics."""
    M = Q_tr.shape[1]
    q_m = np.mean(Q_tr, axis=0)
    c_m = np.mean(C_tr, axis=0)
    eff = q_m / np.maximum(c_m, 1e-12)
    # Up-shock top-efficiency arms (often chosen by router); down-shock top-cost remaining arms
    up_idx = np.argsort(-eff)[:up_k].tolist()
    rem = [i for i in np.argsort(-c_m).tolist() if i not in up_idx]
    down_idx = rem[:down_k]
    mult = np.ones(M, dtype=np.float64)
    for i in up_idx:
        mult[i] = float(up_mult)
    for i in down_idx:
        mult[i] = float(down_mult)
    return mult


def run_policy_unified(
    q_hat: np.ndarray,
    c_hat: np.ndarray,
    c_true: np.ndarray,
    q_true: np.ndarray,
    target_avg_budget: float,
    eta: float,
    calibrator_mode: str,
    X_features: Optional[np.ndarray] = None,
    gamma_pm: float = 0.95,
    reg_pm: float = 2.0,
    use_reserve_guard: bool = True,
    guard_mult: Optional[np.ndarray] = None,
) -> Dict[str, object]:
    """
    Execute either `router_repaired.run_repaired_router` (`identity`, `ewma_pm`) OR
    an exact trajectory-matched `BiCaR-Shared` loop using the IDENTICAL `_pick_on_state`,
    dual pacer, reserve guard, and frozen-state 3-way switch logger, plus pre-decision margins
    and on-policy vs all-arms LogMAE (`Diag 3`).
    """
    Q_h = np.asarray(q_hat, dtype=np.float64)
    C_h = np.asarray(c_hat, dtype=np.float64)
    C_t = np.asarray(c_true, dtype=np.float64)
    Q_t = np.asarray(q_true, dtype=np.float64)
    T, M = Q_h.shape
    b = float(target_avg_budget)
    total_budget = b * T
    lam_max = 100.0 / max(b, 1e-6)
    g_mult = np.ones(M, dtype=np.float64) if guard_mult is None else np.asarray(guard_mult, dtype=np.float64)

    if calibrator_mode in {"identity", "ewma_pm"}:
        res = run_repaired_router(
            Q_h, C_h, C_t, Q_t, b, eta=eta,
            calibrator_mode=calibrator_mode, gamma_pm=gamma_pm, reg_pm=reg_pm,
            use_reserve_guard=use_reserve_guard, guard_mult=g_mult, track_action_switches=True,
        )
        return res

    # BiCaR-Shared (or future causal calibrator) on the exact same loop
    if calibrator_mode != "bicar_shared":
        raise ValueError(f"Unknown mode {calibrator_mode}")
    assert X_features is not None and X_features.shape[0] == T
    p_dim = X_features.shape[1] + 1
    bicar = BiCaRSharedCalibrator(M, p_dim=p_dim, gamma_sh=0.992, reg_sh=30.0, resolve_every=5, clip_corr_lo=-3.0, clip_corr_hi=3.0)

    lam = 0.0
    spent = 0.0
    running_cheapest_c = float(np.min(C_h[0]))
    seen_min_realized = running_cheapest_c
    fallback_count = 0
    total_sw = score_sw = elig_sw = fb_sw = 0
    raw_margins_sw, raw_margins_nosw = [], []
    all_log_errs, pd_log_errs = [], []
    q_real = np.zeros(T, dtype=np.float64)
    c_real = np.zeros(T, dtype=np.float64)
    lam_hist = np.zeros(T, dtype=np.float64)

    for t in range(T):
        lam_hist[t] = lam
        psi = np.empty(p_dim, dtype=np.float64)
        psi[0] = 1.0
        psi[1:] = X_features[t]
        factors = np.exp(bicar.predict_log_corr(psi))
        c_eff = C_h[t] * factors
        c_guard_cal = c_eff * g_mult
        c_guard_raw = C_h[t] * g_mult
        all_log_errs.append(float(np.mean(np.abs(np.log(np.maximum(C_t[t], 1e-12) / np.maximum(c_eff, 1e-12))))))

        rem = total_budget - spent
        reserve_unit = max(0.0, min(running_cheapest_c, seen_min_realized))
        aff_t = (rem - max(T - 1 - t, 0) * reserve_unit) if use_reserve_guard else np.inf

        arm, elig_cal, fb_cal = _pick_on_state(Q_h[t], c_eff, c_guard_cal, lam, aff_t)
        arm_raw, elig_raw, fb_raw = _pick_on_state(Q_h[t], C_h[t], c_guard_raw, lam, aff_t)

        # Raw score margin between arm_raw and best challenger (for E06 margin diagnostic)
        scores_raw = Q_h[t] - lam * C_h[t]
        s_sorted = np.sort(scores_raw[elig_raw]) if np.any(elig_raw) else np.sort(scores_raw)
        margin_raw = float(s_sorted[-1] - s_sorted[-2]) if len(s_sorted) >= 2 else float("inf")

        if arm != arm_raw:
            total_sw += 1
            raw_margins_sw.append(margin_raw)
            if fb_cal or fb_raw:
                fb_sw += 1
            elif (not elig_raw[arm]) or (not elig_cal[arm_raw]):
                elig_sw += 1
            else:
                score_sw += 1
        else:
            raw_margins_nosw.append(margin_raw)

        if fb_cal:
            fallback_count += 1
        c_t = float(C_t[t, arm])
        q_t = float(Q_t[t, arm])
        q_real[t] = q_t
        c_real[t] = c_t
        spent += c_t
        pd_log_errs.append(float(abs(np.log(max(c_t, 1e-12) / max(c_eff[arm], 1e-12)))))

        seen_min_realized = min(seen_min_realized, c_t)
        running_cheapest_c = min(running_cheapest_c, float(np.min(c_eff)))
        lam = float(np.clip(lam + (eta / (max(b, 1e-6) ** 2)) * (c_t - b), 0.0, lam_max))
        y_r = float(np.clip(np.log(max(c_t, 1e-12) / max(C_h[t, arm], 1e-12)), -3.0, 3.0))
        bicar.update(arm, psi, y_r, t)

    mc = float(np.mean(c_real))
    br = mc / b
    return {
        "mean_quality": float(np.mean(q_real)),
        "mean_cost": mc,
        "budget_ratio": br,
        "overrun_gt_100": int(br > 1.0 + 1e-9),
        "overrun_gt_105": int(br > 1.05),
        "underutil_lt_90": int(br < 0.90),
        "budget_feasible": bool(float(np.sum(np.min(C_t, axis=1))) <= total_budget + 1e-12),
        "fallback_rate": fallback_count / T,
        "std_lambda": float(np.std(lam_hist)),
        "total_switch_rate": total_sw / T,
        "score_switch_rate": score_sw / T,
        "elig_switch_rate": elig_sw / T,
        "fb_switch_rate": fb_sw / T,
        "all_arms_log_mae": float(np.mean(all_log_errs)),
        "pd_arms_log_mae": float(np.mean(pd_log_errs)),
        "median_raw_margin_sw": float(np.median(raw_margins_sw)) if raw_margins_sw else float("nan"),
        "median_raw_margin_nosw": float(np.median(raw_margins_nosw)) if raw_margins_nosw else float("nan"),
    }


def eval_ewma_with_diagnostics(
    q_hat: np.ndarray,
    c_hat: np.ndarray,
    c_true: np.ndarray,
    q_true: np.ndarray,
    target_avg_budget: float,
    eta: float,
    calibrator_mode: str = "ewma_pm",
    gamma_pm: float = 0.95,
    reg_pm: float = 2.0,
    use_reserve_guard: bool = True,
    guard_mult: Optional[np.ndarray] = None,
) -> Dict[str, object]:
    """
    Runs repaired router AND records E06/Diag3 telemetry (`all_arms_log_mae`, `pd_arms_log_mae`,
    polytope direct/dual switch counts, pre-decision crossing indicator, fixed-lambda replay delta).
    Asserts exact equality against `run_repaired_router` on mean_quality and mean_cost!
    """
    Q_h = np.asarray(q_hat, dtype=np.float64)
    C_h = np.asarray(c_hat, dtype=np.float64)
    C_t = np.asarray(c_true, dtype=np.float64)
    Q_t = np.asarray(q_true, dtype=np.float64)
    T, M = Q_h.shape
    b = float(target_avg_budget)
    total_budget = b * T
    lam_max = 100.0 / max(b, 1e-6)
    g_mult = np.ones(M, dtype=np.float64) if guard_mult is None else np.asarray(guard_mult, dtype=np.float64)

    cal = PerModelEWMA(M, gamma=gamma_pm, reg=reg_pm) if calibrator_mode == "ewma_pm" else None
    lam = 0.0
    spent = 0.0
    running_cheapest_c = float(np.min(C_h[0]))
    seen_min_realized = running_cheapest_c
    fallback_count = 0
    total_sw = score_sw = elig_sw = fb_sw = 0
    all_log_errs, pd_log_errs = [], []
    raw_margins_sw, raw_margins_nosw = [], []
    q_real = np.zeros(T, dtype=np.float64)
    c_real = np.zeros(T, dtype=np.float64)

    for t in range(T):
        c_eff = cal.predict(C_h[t]) if cal is not None else C_h[t]
        c_guard_cal = c_eff * g_mult
        c_guard_raw = C_h[t] * g_mult
        all_log_errs.append(float(np.mean(np.abs(np.log(np.maximum(C_t[t], 1e-12) / np.maximum(c_eff, 1e-12))))))

        rem = total_budget - spent
        reserve_unit = max(0.0, min(running_cheapest_c, seen_min_realized))
        aff_t = (rem - max(T - 1 - t, 0) * reserve_unit) if use_reserve_guard else np.inf

        arm, elig_cal, fb_cal = _pick_on_state(Q_h[t], c_eff, c_guard_cal, lam, aff_t)
        arm_raw, elig_raw, fb_raw = _pick_on_state(Q_h[t], C_h[t], c_guard_raw, lam, aff_t)

        scores_raw = Q_h[t] - lam * C_h[t]
        s_sorted = np.sort(scores_raw[elig_raw]) if np.any(elig_raw) else np.sort(scores_raw)
        margin_raw = float(s_sorted[-1] - s_sorted[-2]) if len(s_sorted) >= 2 else float("inf")

        if arm != arm_raw:
            total_sw += 1
            raw_margins_sw.append(margin_raw)
            if fb_cal or fb_raw:
                fb_sw += 1
            elif (not elig_raw[arm]) or (not elig_cal[arm_raw]):
                elig_sw += 1
            else:
                score_sw += 1
        else:
            raw_margins_nosw.append(margin_raw)

        if fb_cal:
            fallback_count += 1
        c_t = float(C_t[t, arm])
        q_real[t] = float(Q_t[t, arm])
        c_real[t] = c_t
        spent += c_t
        pd_log_errs.append(float(abs(np.log(max(c_t, 1e-12) / max(c_eff[arm], 1e-12)))))

        seen_min_realized = min(seen_min_realized, c_t)
        running_cheapest_c = min(running_cheapest_c, float(np.min(c_eff)))
        lam = float(np.clip(lam + (eta / (max(b, 1e-6) ** 2)) * (c_t - b), 0.0, lam_max))
        if cal is not None:
            cal.update(arm, float(C_h[t, arm]), c_t)

    # Cross-check against run_repaired_router for exact parity
    ref = run_repaired_router(
        Q_h, C_h, C_t, Q_t, b, eta=eta, calibrator_mode=calibrator_mode,
        gamma_pm=gamma_pm, reg_pm=reg_pm, use_reserve_guard=use_reserve_guard,
        guard_mult=g_mult, track_action_switches=True,
    )
    assert abs(ref["mean_quality"] - float(np.mean(q_real))) <= 1e-12
    assert abs(ref["mean_cost"] - float(np.mean(c_real))) <= 1e-15

    return {
        **ref,
        "all_arms_log_mae": float(np.mean(all_log_errs)),
        "pd_arms_log_mae": float(np.mean(pd_log_errs)),
        "median_raw_margin_sw": float(np.median(raw_margins_sw)) if raw_margins_sw else float("nan"),
        "median_raw_margin_nosw": float(np.median(raw_margins_nosw)) if raw_margins_nosw else float("nan"),
    }


def eval_random_2model_mix(
    Q_tr: np.ndarray,
    C_tr: np.ndarray,
    C_t: np.ndarray,
    Q_t: np.ndarray,
    target_avg_budget: float,
    rng: np.random.Generator,
) -> Dict[str, object]:
    """Cost-matched random 2-model routing baseline (Routers Misguided arXiv:2610.02762)."""
    c_m = np.mean(C_tr, axis=0)
    q_m = np.mean(Q_tr, axis=0)
    # Pick cheapest and highest-quality on id_train
    lo_arm = int(np.argmin(c_m))
    hi_arm = int(np.argmax(q_m))
    T = len(Q_t)
    c_lo, c_hi = float(c_m[lo_arm]), float(c_m[hi_arm])
    if c_hi <= c_lo + 1e-12:
        p_hi = 0.5
    else:
        p_hi = float(np.clip((target_avg_budget - c_lo) / (c_hi - c_lo), 0.0, 1.0))
    u = rng.random(T)
    arms = np.where(u < p_hi, hi_arm, lo_arm)
    idx = np.arange(T)
    return {
        "mean_quality": float(np.mean(Q_t[idx, arms])),
        "mean_cost": float(np.mean(C_t[idx, arms])),
        "budget_ratio": float(np.mean(C_t[idx, arms]) / target_avg_budget),
        "overrun_gt_105": int(np.mean(C_t[idx, arms]) / target_avg_budget > 1.05),
        "fallback_rate": 0.0,
    }
