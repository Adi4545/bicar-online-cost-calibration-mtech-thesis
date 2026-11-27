"""Clustered statistical inference, multiplicity control, Pareto, and shock/cut latency helpers."""
from __future__ import annotations

import itertools
import math
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon


def exact_perm_p(diffs: np.ndarray, seed: int = 42) -> float:
    n = len(diffs)
    if n == 0:
        return 1.0
    obs = abs(float(np.mean(diffs)))
    if n <= 16:
        signs = np.array(list(itertools.product([-1.0, 1.0], repeat=n)), dtype=np.float64)
        means = np.abs((signs * diffs[None, :]).mean(axis=1))
        return float(np.mean(means >= obs - 1e-15))
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(20000, n))
    means = np.abs((signs * diffs[None, :]).mean(axis=1))
    return float((1 + np.sum(means >= obs - 1e-15)) / 20001.0)


def exact_sign_p(diffs: np.ndarray) -> float:
    nz = diffs[np.abs(diffs) > 1e-12]
    n = len(nz)
    if n == 0:
        return 1.0
    k = int(np.sum(nz > 0))
    k_lo = min(k, n - k)
    p = sum(math.comb(n, i) for i in range(0, k_lo + 1)) * (0.5 ** n) * 2.0
    return float(min(1.0, p))


def cluster_paired_stats(
    vals_a: np.ndarray,
    vals_b: np.ndarray,
    n_boot: int = 10000,
    seed: int = 42,
    lower_is_better: bool = False,
) -> Dict[str, object]:
    diffs = np.asarray(vals_a, dtype=np.float64) - np.asarray(vals_b, dtype=np.float64)
    diffs = diffs[np.isfinite(diffs)]
    n = len(diffs)
    if n == 0:
        return {"n": 0}
    wins = int(np.sum(diffs < -1e-12)) if lower_is_better else int(np.sum(diffs > 1e-12))
    nz = diffs[np.abs(diffs) > 1e-12]
    if len(nz) == 0:
        w_p = 1.0
    else:
        method = "exact" if len(nz) <= 25 else "approx"
        w_p = float(wilcoxon(nz, zero_method="wilcox", alternative="two-sided", method=method).pvalue)
    s_p = exact_sign_p(diffs)
    p_p = exact_perm_p(diffs, seed=seed)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diffs[idx].mean(axis=1)
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])
    return {
        "n": int(n),
        "p_min_exact": float(2.0 ** (1 - n)) if n >= 1 else 1.0,
        "mean_a": float(np.mean(vals_a)),
        "mean_b": float(np.mean(vals_b)),
        "mean_diff": float(np.mean(diffs)),
        "median_diff": float(np.median(diffs)),
        "ci_lo": float(ci_lo),
        "ci_hi": float(ci_hi),
        "wins": f"{wins}/{n}",
        "win_count": int(wins),
        "wilcoxon_p": w_p,
        "sign_p": s_p,
        "perm_p": p_p,
    }


def holm_bonferroni(pvals: Sequence[float]) -> List[float]:
    m = len(pvals)
    if m == 0:
        return []
    order = np.argsort(pvals)
    adj = [0.0] * m
    prev = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * float(pvals[idx]))
        prev = max(prev, val)
        adj[idx] = float(prev)
    return adj


def bh_fdr(pvals: Sequence[float]) -> List[float]:
    m = len(pvals)
    if m == 0:
        return []
    order = np.argsort(pvals)[::-1]
    adj = [0.0] * m
    prev = 1.0
    for rev_i, idx in enumerate(order):
        rank = m - rev_i
        val = min(1.0, float(pvals[idx]) * m / rank)
        prev = min(prev, val)
        adj[idx] = float(prev)
    return adj


def spend_confounding_check(df: pd.DataFrame, method_a: str, method_b: str, metric: str = "mean_quality", keys: Sequence[str] = ()) -> Dict[str, float]:
    sub = df[df["method"].isin([method_a, method_b])].copy()
    if not keys:
        keys = [c for c in df.columns if c not in ("method", metric, "budget_ratio", "mean_cost", "id_quality", "ood_quality", "pre_quality", "post_quality", "log_cost_mae_raw", "log_cost_mae_cal", "dollar_mae_cal", "dollar_rmse_cal", "n_probes", "probe_cost_usd", "probe_cost_frac_B", "probe_q_loss_avg", "hard_cap_fallback_rate")]
    pa = sub[sub["method"] == method_a].set_index(list(keys))
    pb = sub[sub["method"] == method_b].set_index(list(keys))
    common = pa.index.intersection(pb.index)
    if len(common) < 3:
        return {"n": int(len(common)), "spearman_rho": float("nan"), "spearman_p": float("nan")}
    dq = (pa.loc[common, metric] - pb.loc[common, metric]).to_numpy(dtype=np.float64)
    dbr = (pa.loc[common, "budget_ratio"] - pb.loc[common, "budget_ratio"]).to_numpy(dtype=np.float64)
    rho, pval = spearmanr(dq, dbr)
    return {
        "n": int(len(common)),
        "mean_dq": float(np.mean(dq)),
        "mean_dbr": float(np.mean(dbr)),
        "spearman_rho": float(rho) if np.isfinite(rho) else 0.0,
        "spearman_p": float(pval) if np.isfinite(pval) else 1.0,
    }


def matched_spend_pareto_delta(
    spend_cand: np.ndarray,
    q_cand: np.ndarray,
    spend_ref: np.ndarray,
    q_ref: np.ndarray,
    n_grid: int = 50,
) -> float:
    """Integrate interpolated quality difference over overlapping realized-spend range."""
    oc = np.argsort(spend_cand)
    oref = np.argsort(spend_ref)
    sc, qc = spend_cand[oc], q_cand[oc]
    sr, qr = spend_ref[oref], q_ref[oref]
    lo = max(float(sc[0]), float(sr[0]))
    hi = min(float(sc[-1]), float(sr[-1]))
    if hi <= lo + 1e-12:
        return float("nan")
    grid = np.linspace(lo, hi, n_grid)
    ic = np.interp(grid, sc, qc)
    ir = np.interp(grid, sr, qr)
    return float(np.mean(ic - ir))


def price_cut_discovery_delay(chosen: np.ndarray, target_arm: int, t_cut: int) -> int:
    """Number of steps after t_cut until target_arm is first selected (T - t_cut if never)."""
    post = np.where(chosen[t_cut:] == target_arm)[0]
    if len(post) == 0:
        return int(len(chosen) - t_cut)
    return int(post[0])


def shock_recovery_steps(chosen: np.ndarray, target_arm: int, t_shock: int, window: int = 30, target_rate: float = 0.05) -> int:
    """First step offset after t_shock where rolling selection share of hiked arm drops <= target_rate."""
    post = (chosen[t_shock:] == target_arm).astype(np.float64)
    if len(post) < window:
        return int(len(post))
    csum = np.cumsum(np.insert(post, 0, 0.0))
    roll = (csum[window:] - csum[:-window]) / window
    hits = np.where(roll <= target_rate)[0]
    if len(hits) == 0:
        return int(len(post))
    return int(hits[0])
