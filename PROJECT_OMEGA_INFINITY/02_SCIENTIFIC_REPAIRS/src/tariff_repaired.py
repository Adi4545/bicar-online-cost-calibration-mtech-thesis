#!/usr/bin/env python3
"""
Repaired Information-Class Separation for Cost Prediction & Tariff Counterfactuals (Section 4 Gate G).
Strictly separates:
1. `blind_receipt`: predicted baseline cost (Ridge/mean) + optional EWMA receipt updates only.
2. `public_tariff_informed`: known published schedule (p_in_t, p_out_t) * ex-ante token estimates
   (exact prompt tokens + train-only expected output tokens). Labelled explicitly as counterfactual.
3. `[ORACLE: TrueC]`: hindsight realized cost C_true (diagnostic only; NEVER deployable).
"""
from __future__ import annotations

import numpy as np


def compute_public_tariff_informed_cost(
    exact_prompt_tokens: np.ndarray,
    expected_out_tokens_train: np.ndarray,
    public_p_in_per_1m: np.ndarray,
    public_p_out_per_1m: np.ndarray,
    eps: float = 1e-8,
) -> np.ndarray:
    """
    Ex-ante tariff-informed dollar prediction strictly from published per-token schedule,
    exact input prompt length, and source-trained output-length predictions.
    """
    pin_t = np.asarray(exact_prompt_tokens, dtype=np.float64)
    pout_hat = np.asarray(expected_out_tokens_train, dtype=np.float64)
    r_in = np.asarray(public_p_in_per_1m, dtype=np.float64) / 1e6
    r_out = np.asarray(public_p_out_per_1m, dtype=np.float64) / 1e6
    if not (np.all(np.isfinite(pin_t)) and np.all(np.isfinite(pout_hat)) and np.all(np.isfinite(r_in)) and np.all(np.isfinite(r_out))):
        raise ValueError("Non-finite inputs to public_tariff_informed_cost.")
    if np.any(pin_t < 0.0) or np.any(pout_hat < 0.0) or np.any(r_in < 0.0) or np.any(r_out < 0.0):
        raise ValueError("Negative tokens or tariff rates are invalid.")
    cost_hat = pin_t * r_in + pout_hat * r_out
    return np.maximum(cost_hat, eps)
