"""Online label-free expert aggregation mechanisms over independent billing experts.

Supports:
  - `static_equal`: uniform 1/K weights (simplest fixed mixture).
  - `hedge`: standard exponential weights (Freund & Schapire, 1997).
  - `fixed_share`: nonstationary tracking via weight sharing alpha (Herbster & Warmuth, 1998).
  - `discounted_hedge`: exponentially discounted cumulative losses.
  - `floor_hedge`: Hedge with explicit lower probability floor w_min.

Supports both `log_space` (geometric mean of calibrated costs) and `arith_space`
(arithmetic mean of calibrated costs), and both `global` (K,) and `per_model` (M, K) weights.
All computations use log-sum-exp stabilization where needed and strictly pre-selection losses.
"""
from __future__ import annotations

import numpy as np


def _normalize_weights(w: np.ndarray) -> np.ndarray:
    s = float(np.sum(w))
    if not np.isfinite(s) or s <= 0.0:
        return np.full_like(w, 1.0 / len(w))
    return w / s


class ExpertAggregator:
    """Adaptive online mixture over K independent billing experts."""

    def __init__(
        self,
        n_experts: int,
        n_models: int,
        rule: str = "fixed_share",
        combine: str = "log_space",
        scope: str = "global",
        eta_w: float = 2.0,
        alpha_share: float = 0.02,
        gamma_w: float = 0.97,
        w_floor: float = 0.02,
        clip_corr_lo: float = -2.2,
        clip_corr_hi: float = 2.5,
        clip_loss: float = 3.0,
    ) -> None:
        assert rule in ("static_equal", "hedge", "fixed_share", "discounted_hedge", "floor_hedge")
        assert combine in ("log_space", "arith_space")
        assert scope in ("global", "per_model")
        self.K = int(n_experts)
        self.M = int(n_models)
        self.rule = rule
        self.combine = combine
        self.scope = scope
        self.eta_w = float(eta_w)
        self.alpha_share = float(alpha_share)
        self.gamma_w = float(gamma_w)
        self.w_floor = float(w_floor)
        self.clip_corr_lo = float(clip_corr_lo)
        self.clip_corr_hi = float(clip_corr_hi)
        self.clip_loss = float(clip_loss)

        if scope == "global":
            self.weights = np.full(self.K, 1.0 / self.K, dtype=np.float64)
            self.cum_losses = np.zeros(self.K, dtype=np.float64)
        else:
            self.weights = np.full((self.M, self.K), 1.0 / self.K, dtype=np.float64)
            self.cum_losses = np.zeros((self.M, self.K), dtype=np.float64)

    def get_global_weights(self) -> np.ndarray:
        if self.scope == "global":
            return self.weights.copy()
        return self.weights.mean(axis=0).copy()

    def combine_predictions(
        self,
        c_hat_row: np.ndarray,
        expert_deltas: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Combine K expert log-corrections (K, M) with base cost c_hat_row (M,).

        Returns (c_eff (M,), expert_c_preds (K, M)) computed strictly BEFORE selection.
        """
        clipped_deltas = np.clip(expert_deltas, self.clip_corr_lo, self.clip_corr_hi)
        expert_c_preds = c_hat_row[None, :] * np.exp(clipped_deltas)  # (K, M)

        if self.combine == "log_space":
            if self.scope == "global":
                agg_delta = self.weights @ clipped_deltas  # (M,)
            else:
                agg_delta = np.sum(self.weights * clipped_deltas.T, axis=1)  # (M,)
            agg_delta = np.clip(agg_delta, self.clip_corr_lo, self.clip_corr_hi)
            c_eff = c_hat_row * np.exp(agg_delta)
        else:
            if self.scope == "global":
                c_eff = self.weights @ expert_c_preds
            else:
                c_eff = np.sum(self.weights * expert_c_preds.T, axis=1)
            c_eff = np.maximum(c_eff, 1e-8)

        return c_eff, expert_c_preds

    def _update_vector(self, w_vec: np.ndarray, cum_l: np.ndarray, losses: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.rule == "static_equal":
            return w_vec, cum_l

        if self.rule == "discounted_hedge":
            new_cum = self.gamma_w * cum_l + losses
            scaled = -self.eta_w * (new_cum - np.min(new_cum))
            w_new = _normalize_weights(np.exp(np.clip(scaled, -50.0, 0.0)))
            return w_new, new_cum

        # Multiplicative exponential update stabilized by min-loss shift
        shifted = losses - np.min(losses)
        w_tilde = w_vec * np.exp(np.clip(-self.eta_w * shifted, -50.0, 0.0))
        w_tilde = _normalize_weights(w_tilde)

        if self.rule == "hedge":
            return w_tilde, cum_l + losses
        elif self.rule == "fixed_share":
            a = self.alpha_share
            w_new = (1.0 - a) * w_tilde + (a / self.K)
            return _normalize_weights(w_new), cum_l + losses
        elif self.rule == "floor_hedge":
            f = min(self.w_floor, 0.5 / self.K)
            w_new = np.maximum(w_tilde, f)
            return _normalize_weights(w_new), cum_l + losses
        raise ValueError(f"Unknown rule: {self.rule}")

    def update(self, m_t: int, c_t: float, expert_c_preds: np.ndarray) -> np.ndarray:
        """Update mixture weights using ONLY pre-selection predictions for the chosen arm m_t."""
        preds_m = np.maximum(expert_c_preds[:, m_t], 1e-8)
        c_safe = max(float(c_t), 1e-8)
        losses = np.minimum(np.abs(np.log(c_safe / preds_m)), self.clip_loss)

        if self.scope == "global":
            self.weights, self.cum_losses = self._update_vector(self.weights, self.cum_losses, losses)
        else:
            self.weights[m_t], self.cum_losses[m_t] = self._update_vector(
                self.weights[m_t], self.cum_losses[m_t], losses
            )
        return losses
