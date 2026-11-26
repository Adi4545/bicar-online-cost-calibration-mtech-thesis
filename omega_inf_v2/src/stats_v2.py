"""Statistical inference, multiplicity control, Pareto, and shock/tail risk helpers."""
from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np
import pandas as pd

from path_b.src.stats import (
    bh_fdr,
    cluster_paired_stats,
    exact_perm_p,
    exact_sign_p,
    holm_bonferroni,
    matched_spend_pareto_delta,
    price_cut_discovery_delay,
    shock_recovery_steps,
    spend_confounding_check,
)


def budget_tail_summary(budget_ratios: np.ndarray) -> Dict[str, float]:
    """Summarize budget distribution and upper-tail overrun rates."""
    arr = np.asarray(budget_ratios, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return {
            "n": 0,
            "mean_br": float("nan"),
            "p95_br": float("nan"),
            "p99_br": float("nan"),
            "max_br": float("nan"),
            "pct_gt_102": float("nan"),
            "pct_gt_105": float("nan"),
            "pct_gt_110": float("nan"),
        }
    return {
        "n": int(len(arr)),
        "mean_br": float(np.mean(arr)),
        "p95_br": float(np.percentile(arr, 95)),
        "p99_br": float(np.percentile(arr, 99)),
        "max_br": float(np.max(arr)),
        "pct_gt_102": float(np.mean(arr > 1.02) * 100.0),
        "pct_gt_105": float(np.mean(arr > 1.05) * 100.0),
        "pct_gt_110": float(np.mean(arr > 1.10) * 100.0),
    }


__all__ = [
    "bh_fdr",
    "budget_tail_summary",
    "cluster_paired_stats",
    "exact_perm_p",
    "exact_sign_p",
    "holm_bonferroni",
    "matched_spend_pareto_delta",
    "price_cut_discovery_delay",
    "shock_recovery_steps",
    "spend_confounding_check",
]
