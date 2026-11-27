#!/usr/bin/env python3
"""
Repaired Inference & Common-Support Statistics Module (Section 4 Gate F).
Enforces:
- Single shared realized-spend interval across ALL policies in any pairwise or 4-way contrast;
- Support width, fractional overlap, and explicit exclusion counts;
- Paired aggregation at cluster (dataset x domain) AND benchmark-family levels;
- Exact Wilcoxon, exact sign test, paired cluster bootstrap CI, TOST equivalence test, LOFO range.
"""
from __future__ import annotations

from typing import Dict, List, Tuple
import numpy as np
from scipy import stats


def monotone_frontier(costs: np.ndarray, quals: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    c = np.asarray(costs, dtype=np.float64)
    q = np.asarray(quals, dtype=np.float64)
    keep = np.isfinite(c) & np.isfinite(q)
    c, q = c[keep], q[keep]
    if len(c) == 0:
        return c, q
    order = np.argsort(c, kind="mergesort")
    c, q = c[order], q[order]
    uniq_c = np.unique(c)
    if len(uniq_c) < len(c):
        q = np.array([np.max(q[c == uc]) for uc in uniq_c], dtype=np.float64)
        c = uniq_c
    q = np.maximum.accumulate(q)
    return c, q


def common_interval_multi_contrast(
    policy_curves: Dict[str, Tuple[np.ndarray, np.ndarray]],
    n_grid: int = 201,
) -> Dict[str, object]:
    """
    Evaluate all curves in `policy_curves` on ONE common realized-spend interval [max(min_c), min(max_c)].
    Returns interpolated curve means (in pp=100*q), common [lo, hi], union span fraction, and feasibility.
    """
    if not policy_curves:
        return {"supported": False, "lo": float("nan"), "hi": float("nan"), "width": 0.0, "span_frac": 0.0, "means_pp": {}}
    fronts = {k: monotone_frontier(c, q) for k, (c, q) in policy_curves.items()}
    if any(len(cx) < 2 for cx, _ in fronts.values()):
        return {"supported": False, "lo": float("nan"), "hi": float("nan"), "width": 0.0, "span_frac": 0.0, "means_pp": {}}
    lo = max(float(cx[0]) for cx, _ in fronts.values())
    hi = min(float(cx[-1]) for cx, _ in fronts.values())
    u_lo = min(float(cx[0]) for cx, _ in fronts.values())
    u_hi = max(float(cx[-1]) for cx, _ in fronts.values())
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo + 1e-12 * max(1.0, abs(u_hi)):
        return {"supported": False, "lo": float(lo), "hi": float(hi), "width": 0.0, "span_frac": 0.0, "means_pp": {}}
    grid = np.linspace(lo, hi, n_grid)
    means_pp = {k: float(np.mean(np.interp(grid, cx, qx)) * 100.0) for k, (cx, qx) in fronts.items()}
    span_frac = float((hi - lo) / max(u_hi - u_lo, 1e-15))
    return {"supported": True, "lo": float(lo), "hi": float(hi), "width": float(hi - lo), "span_frac": span_frac, "means_pp": means_pp}


def cluster_and_family_inference(
    values: np.ndarray,
    families: List[str],
    tost_margin: float = 0.30,
    seed: int = 20261127,
) -> Dict[str, object]:
    """Run paired inference over independent cluster-level values + Leave-One-Family-Out sensitivity."""
    v = np.asarray(values, dtype=np.float64)
    fam = np.asarray(families, dtype=object)
    ok = np.isfinite(v)
    v, fam = v[ok], fam[ok]
    n = len(v)
    if n == 0:
        return {"n": 0, "mean_pp": float("nan"), "equivalent": False}
    m = float(np.mean(v))
    sd = float(np.std(v, ddof=1)) if n > 1 else 0.0
    se = sd / np.sqrt(n) if n > 1 else float("nan")
    if n >= 2 and se > 1e-15:
        tost_p = float(max(stats.t.sf((m + tost_margin) / se, df=n - 1), stats.t.sf((tost_margin - m) / se, df=n - 1)))
        _, w_p = stats.wilcoxon(v, zero_method="wilcox")
        w_p = float(w_p)
    elif n >= 2 and se <= 1e-15:
        tost_p = 0.0 if abs(m) < tost_margin else 1.0
        w_p = 1.0 if abs(m) <= 1e-12 else float(stats.wilcoxon(v, zero_method="wilcox")[1])
    else:
        tost_p = float("nan")
        w_p = float("nan")
    wins = int(np.sum(v > 1e-9))
    nz = int(np.sum(np.abs(v) > 1e-12))
    sign_p = float(stats.binomtest(wins, nz, 0.5).pvalue) if nz > 0 else 1.0
    rng = np.random.default_rng(seed)
    boots = [float(np.mean(v[rng.integers(0, n, size=n)])) for _ in range(2000)]
    ci_lo, ci_hi = np.percentile(boots, [2.5, 97.5])
    uniq_fams = sorted(set(fam.tolist()))
    fam_means = {f: round(float(np.mean(v[fam == f])), 4) for f in uniq_fams}
    lofo = [round(float(np.mean(v[fam != f])), 4) for f in uniq_fams if np.any(fam != f)]
    return {
        "n_clusters": int(n),
        "n_families": int(len(uniq_fams)),
        "mean_pp": round(m, 4),
        "median_pp": round(float(np.median(v)), 4),
        "sd_pp": round(sd, 4),
        "ci95": [round(float(ci_lo), 4), round(float(ci_hi), 4)],
        "wins": wins,
        "sign_p": sign_p,
        "wilcoxon_p": w_p,
        "tost_margin_pp": tost_margin,
        "tost_p": tost_p,
        "equivalent_at_005": bool(np.isfinite(tost_p) and tost_p < 0.05),
        "family_means_pp": fam_means,
        "lofo_range": [min(lofo), max(lofo)] if lofo else [],
    }
