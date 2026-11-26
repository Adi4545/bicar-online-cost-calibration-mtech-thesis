"""Statistical inference, paired hypothesis tests, bootstrap CIs, and effect sizes."""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
from scipy import stats


def paired_bootstrap_ci(
    x: np.ndarray,
    y: np.ndarray,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Return (mean_diff, ci_low, ci_high) for paired difference d = x - y."""
    d = np.asarray(x, dtype=np.float64) - np.asarray(y, dtype=np.float64)
    d = d[np.isfinite(d)]
    if len(d) == 0:
        return float("nan"), float("nan"), float("nan")
    mean_d = float(np.mean(d))
    if len(d) == 1:
        return mean_d, mean_d, mean_d
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    boots = d[idx].mean(axis=1)
    lo = float(np.quantile(boots, alpha / 2.0))
    hi = float(np.quantile(boots, 1.0 - alpha / 2.0))
    return mean_d, lo, hi


def paired_wilcoxon_test(x: np.ndarray, y: np.ndarray, alternative: str = "two-sided") -> Dict[str, float]:
    """Paired Wilcoxon signed-rank test + rank-biserial correlation + Cohen's d_z."""
    d = np.asarray(x, dtype=np.float64) - np.asarray(y, dtype=np.float64)
    d = d[np.isfinite(d)]
    n = len(d)
    if n < 2:
        return {
            "n": n,
            "mean_diff": float(np.mean(d)) if n == 1 else float("nan"),
            "median_diff": float(np.median(d)) if n == 1 else float("nan"),
            "p_value": 1.0,
            "cohens_dz": 0.0,
            "rank_biserial": 0.0,
            "win_rate": float(np.mean(d > 0)) if n > 0 else float("nan"),
        }
    nz = d[np.abs(d) > 1e-12]
    if len(nz) == 0:
        p_val = 1.0
        rb = 0.0
    else:
        res = stats.wilcoxon(nz, alternative=alternative, zero_method="wilcox")
        p_val = float(res.pvalue)
        # Signed-rank biserial correlation in [-1, 1]
        ranks = stats.rankdata(np.abs(nz))
        w_plus = float(ranks[nz > 0].sum())
        w_minus = float(ranks[nz < 0].sum())
        rb = (w_plus - w_minus) / max(w_plus + w_minus, 1e-12)

    sd = float(np.std(d, ddof=1))
    dz = float(np.mean(d) / sd) if sd > 1e-12 else 0.0
    mean_d, ci_lo, ci_hi = paired_bootstrap_ci(x, y)
    return {
        "n": int(n),
        "mean_diff": mean_d,
        "median_diff": float(np.median(d)),
        "ci95_low": ci_lo,
        "ci95_high": ci_hi,
        "p_value": p_val,
        "cohens_dz": dz,
        "rank_biserial": float(rb),
        "win_rate": float(np.mean(d > 1e-12)),
        "loss_rate": float(np.mean(d < -1e-12)),
        "tie_rate": float(np.mean(np.abs(d) <= 1e-12)),
    }


def holm_bonferroni(p_values: List[float]) -> List[float]:
    """Holm-Bonferroni step-down adjusted p-values preserving original order."""
    m = len(p_values)
    if m == 0:
        return []
    order = np.argsort(p_values)
    adj = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, float(p_values[idx]) * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return [float(x) for x in adj]


def auroc_ood(scores_id: np.ndarray, scores_ood: np.ndarray) -> float:
    """Fast exact Mann-Whitney U AUROC for separating ID (0) vs OOD (1)."""
    s_id = np.asarray(scores_id, dtype=np.float64)
    s_oo = np.asarray(scores_ood, dtype=np.float64)
    if len(s_id) == 0 or len(s_oo) == 0:
        return float("nan")
    u_stat, _ = stats.mannwhitneyu(s_oo, s_id, alternative="greater")
    return float(u_stat / (len(s_id) * len(s_oo)))
