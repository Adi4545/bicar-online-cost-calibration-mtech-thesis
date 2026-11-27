"""Consolidated causal online multi-LLM router for omega_inf_v4.

Integrates the finalized v4 modules:
  - Prompt / StreamBatch interface (0%-label receipt-only online loop)
  - Strictly train-only Q/C predictor wrapper (supporting Ridge + TournamentQualityPredictor)
    with explicit index-disjointness firewall
  - Online receipt-only cost calibration (PD-Base/None, EWMA-PM, SignRun-EWMA, BiCaR-Shared)
  - Horizon-aware & damped primal-dual budget controllers via `horizon_pacing.py`
      (pd_base=0.02, pd_damped=0.005, pd_fixed_tuned=0.002,
       horizon_sqrt c=0.08, anytime_decay c=0.12/t0=50, pathwise=0.02, mirror_exp=0.05)
  - TrainP99 heavy-tail reserve guard
  - Strictly disjoint few-shot labelled domain probe adapter (n/(n+k), frozen k*=5.0,
    unclipped routing scores clip_01=False, full inference + annotation USD accounting)
  - Matched-spend Pareto & matched-quality dollar savings metrics
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
from sklearn.linear_model import Ridge

from omega_inf_v2.src.calibrators_alt import BaseOnlineCalibrator, build_calibrator
from omega_inf_v2.src.risk_control import (
    BaseRiskGuard,
    IdentityRiskGuard,
    StaticMultRiskGuard,
    compute_train_p99_guard,
)
from omega_inf_v2.src.stats_v2 import matched_spend_pareto_delta
from omega_inf_v3.src.mechanisms_v3 import (
    compute_train_p99_per_model_guard,
    matched_quality_dollar_savings,
)
from omega_inf_v4.src.adaptation.probe_adapter import FewShotProbeAdapter
from omega_inf_v4.src.controllers.horizon_pacing import (
    ETA_PD_BASE,
    ETA_PD_DAMPED,
    FROZEN_ANYTIME_C,
    FROZEN_ANYTIME_T0,
    FROZEN_HORIZON_SQRT_C,
    FROZEN_PD_FIXED_ETA,
    compute_controller_step_size,
    step_horizon_dual,
)
from omega_inf_v4.src.predictors.quality_tournament import (
    QualityCalibrator,
    TournamentQualityPredictor,
)


SUPPORTED_CONTROLLERS = (
    "pd_base",
    "pd_damped",
    "pd_fixed_tuned",
    "horizon_sqrt",
    "anytime_decay",
    "pathwise",
    "mirror_exp",
)

SUPPORTED_COST_CALIBRATORS = (
    "None",
    "PD-Base",
    "EWMA-PM",
    "SignRun-EWMA",
    "BiCaR-Shared",
)


@dataclass
class PromptStream:
    """Minimal prompt-stream container compatible with src.routing.policies.StreamBatch."""

    Q_hat: np.ndarray
    C_hat: np.ndarray
    Q_true: np.ndarray
    C_true: np.ndarray
    is_ood: Optional[np.ndarray] = None
    indices: Optional[np.ndarray] = None


def assert_disjoint_indices(
    train_or_probe_idx: Optional[Sequence[int]],
    eval_idx: Optional[Sequence[int]],
    label: str = "probe vs eval",
) -> None:
    """Enforce strict zero-overlap firewall between adaptation/train and evaluation indices."""
    if train_or_probe_idx is None or eval_idx is None:
        return
    a = set(np.asarray(train_or_probe_idx, dtype=np.int64).tolist())
    b = set(np.asarray(eval_idx, dtype=np.int64).tolist())
    overlap = a.intersection(b)
    if overlap:
        raise ValueError(
            f"Firewall violation ({label}): {len(overlap)} overlapping indices detected "
            f"(e.g., {sorted(overlap)[:5]})."
        )


@dataclass
class TrainOnlyQCPredictor:
    """Train-only Q and log-C predictor with strict target/eval index firewall."""

    q_method: str = "Ridge-Dense"
    q_calibrator_mode: str = "none"
    alpha_q: float = 3.0
    alpha_c: float = 3.0
    eps_cost: float = 1e-7
    seed: int = 101
    q_model: Optional[object] = None
    q_cal: Optional[QualityCalibrator] = None
    c_model: Optional[Ridge] = None
    prior_c_mean: Optional[np.ndarray] = None
    cheapest_idx: int = 0
    _train_idx_set: Optional[set] = None
    _uses_tournament: bool = False

    def fit(
        self,
        X_train: np.ndarray | Dict[str, np.ndarray],
        Q_train: np.ndarray,
        C_train: np.ndarray,
        train_indices: Optional[Sequence[int]] = None,
        forbidden_indices: Optional[Sequence[int]] = None,
        feats_val: Optional[Dict[str, np.ndarray]] = None,
        Q_val: Optional[np.ndarray] = None,
        val_indices: Optional[Sequence[int]] = None,
    ) -> "TrainOnlyQCPredictor":
        assert_disjoint_indices(train_indices, forbidden_indices, label="train vs eval/target")
        assert_disjoint_indices(val_indices, forbidden_indices, label="val vs eval/target")
        Q_tr = np.asarray(Q_train, dtype=np.float64)
        C_tr = np.asarray(C_train, dtype=np.float64)
        if isinstance(X_train, dict):
            self._uses_tournament = True
            X_tr_dense = np.asarray(X_train["dense"], dtype=np.float64)
            t_q = TournamentQualityPredictor(self.q_method, seed=self.seed).fit(X_train, Q_tr)
            self.q_model = t_q
            if self.q_calibrator_mode != "none" and feats_val is not None and Q_val is not None:
                qh_val = t_q.predict_quality(feats_val)
                self.q_cal = QualityCalibrator(self.q_calibrator_mode).fit(qh_val, Q_val)
            else:
                self.q_cal = None
        else:
            self._uses_tournament = False
            X_tr_dense = np.asarray(X_train, dtype=np.float64)
            self.q_model = Ridge(alpha=self.alpha_q, random_state=42).fit(X_tr_dense, Q_tr)
            self.q_cal = None

        log_c = np.log(np.maximum(C_tr, 0.0) + self.eps_cost)
        self.c_model = Ridge(alpha=self.alpha_c, random_state=42).fit(X_tr_dense, log_c)
        self.prior_c_mean = C_tr.mean(axis=0).copy()
        self.cheapest_idx = int(np.argmin(self.prior_c_mean))
        idx_all = []
        if train_indices is not None:
            idx_all.extend(np.asarray(train_indices, dtype=np.int64).tolist())
        if val_indices is not None:
            idx_all.extend(np.asarray(val_indices, dtype=np.int64).tolist())
        self._train_idx_set = set(idx_all) if idx_all else None
        return self

    def predict(
        self,
        X_eval: np.ndarray | Dict[str, np.ndarray],
        eval_indices: Optional[Sequence[int]] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        if self.q_model is None or self.c_model is None:
            raise RuntimeError("TrainOnlyQCPredictor must be fitted before predict().")
        if self._train_idx_set is not None and eval_indices is not None:
            assert_disjoint_indices(
                list(self._train_idx_set), eval_indices, label="fitted train/val vs predict eval"
            )
        if self._uses_tournament:
            if not isinstance(X_eval, dict):
                raise ValueError("Expected feature dict when fitted on feature dict.")
            q_hat = self.q_model.predict_quality(X_eval)
            if self.q_cal is not None:
                q_hat = self.q_cal.transform(q_hat)
            X_ev_dense = np.asarray(X_eval["dense"], dtype=np.float64)
        else:
            X_ev_dense = np.asarray(X_eval, dtype=np.float64)
            q_hat = np.clip(np.asarray(self.q_model.predict(X_ev_dense), dtype=np.float64), 0.0, 1.0)
        log_c_hat = np.asarray(self.c_model.predict(X_ev_dense), dtype=np.float64)
        c_hat = np.maximum(np.exp(np.clip(log_c_hat, -20.0, 10.0)) - self.eps_cost, 1e-8)
        return q_hat, c_hat


@dataclass
class ShrunkProbeAdapter:
    """Few-shot labelled domain probe adapter with n/(n+k) shrinkage (frozen dev k*=5.0).

    Strictly requires probe prompt indices to be disjoint from evaluation stream indices,
    supports unclipped routing scores (clip_01=False) and Direct-Probe-Mean baseline,
    and tracks full realized inference + annotation USD costs.
    """

    k: float = 5.0
    method: str = "shrunk_residual"
    clip_01: bool = False
    clip_delta: float = 1.0
    delta_q: Optional[np.ndarray] = None
    probe_mean: Optional[np.ndarray] = None
    n_probe: int = 0
    probe_inference_cost_usd: float = 0.0
    probe_annotation_cost_usd: float = 0.0
    probe_indices: Optional[np.ndarray] = None

    @property
    def total_probe_cost_usd(self) -> float:
        return float(self.probe_inference_cost_usd + self.probe_annotation_cost_usd)

    def fit(
        self,
        Q_probe_true: np.ndarray,
        Q_probe_hat: np.ndarray,
        C_probe_true: np.ndarray,
        probe_indices: Optional[Sequence[int]] = None,
        eval_indices: Optional[Sequence[int]] = None,
        c_ann_per_label: float = 0.0,
        obs_mask: Optional[np.ndarray] = None,
    ) -> "ShrunkProbeAdapter":
        assert_disjoint_indices(probe_indices, eval_indices, label="probe vs eval")
        Qp_t = np.asarray(Q_probe_true, dtype=np.float64)
        Qp_h = np.asarray(Q_probe_hat, dtype=np.float64)
        Cp_t = np.asarray(C_probe_true, dtype=np.float64)
        if Qp_t.shape != Qp_h.shape or Qp_t.shape != Cp_t.shape:
            raise ValueError("Probe Q_true, Q_hat, and C_true shapes must match.")
        n, M = Qp_t.shape
        self.n_probe = int(n)
        self.probe_indices = (
            np.asarray(probe_indices, dtype=np.int64).copy() if probe_indices is not None else None
        )
        core = FewShotProbeAdapter(method=self.method, shrinkage_k=self.k).fit(
            Q_hat_probe=Qp_h, y_probe=Qp_t, obs_mask=obs_mask, C_true_probe=Cp_t
        )
        self.delta_q = np.clip(core.delta_eff, -self.clip_delta, self.clip_delta)
        self.probe_mean = core.probe_mean.copy()
        self.probe_inference_cost_usd = float(core.probe_inf_cost_usd)
        self.probe_annotation_cost_usd = float(core.n_model_evals * max(float(c_ann_per_label), 0.0))
        return self

    def transform_quality(
        self,
        Q_hat: np.ndarray,
        eval_indices: Optional[Sequence[int]] = None,
    ) -> np.ndarray:
        if self.delta_q is None or self.probe_mean is None:
            raise RuntimeError("ShrunkProbeAdapter must be fitted before transform_quality().")
        if self.probe_indices is not None and eval_indices is not None:
            assert_disjoint_indices(self.probe_indices, eval_indices, label="probe vs eval")
        Qh = np.asarray(Q_hat, dtype=np.float64)
        if self.method == "no_adapt" or self.n_probe == 0:
            out = Qh.copy()
        elif self.method == "direct_probe_mean":
            out = Qh.copy()
            obs = np.isfinite(self.probe_mean)
            out[:, obs] = self.probe_mean[None, obs]
        else:
            out = Qh + self.delta_q[None, :]
        return np.clip(out, 0.0, 1.0) if self.clip_01 else out

    def predict_delta_q(self, eval_indices: Optional[Sequence[int]] = None) -> np.ndarray:
        if self.delta_q is None:
            raise RuntimeError("ShrunkProbeAdapter must be fitted before predict_delta_q().")
        if self.probe_indices is not None and eval_indices is not None:
            assert_disjoint_indices(self.probe_indices, eval_indices, label="probe vs eval")
        return self.delta_q.copy()


def resolve_controller_eta(
    controller: str,
    t: int,
    T: int,
    eta: Optional[float] = None,
    c_horizon: Optional[float] = None,
    t0: float = FROZEN_ANYTIME_T0,
) -> float:
    """Compute step size eta_t using frozen horizon_pacing.py constants."""
    if controller not in SUPPORTED_CONTROLLERS:
        raise ValueError(f"Unsupported controller: {controller!r}")
    if controller == "mirror_exp":
        return float(0.05 if eta is None else eta)
    return compute_controller_step_size(
        controller=controller, t=t, T=T, eta=eta, c=c_horizon, t0=t0
    )


def step_controller_v4(
    controller: str,
    lam: float,
    c_t: float,
    target_b: float,
    scale_b: float,
    eta_t: float,
    lam_max: float,
    lam_floor: float,
    rem_budget_after: float = 0.0,
    rem_steps_after: int = 1,
) -> float:
    """Execute one causal dual-multiplier update after observing c_t."""
    if controller == "mirror_exp":
        diff_norm = (float(c_t) - float(target_b)) / max(float(scale_b), 1e-12)
        base_lam = max(float(lam), float(lam_floor))
        mult = float(np.exp(float(eta_t) * float(np.clip(diff_norm, -5.0, 5.0))))
        return float(np.clip(base_lam * mult, float(lam_floor), float(lam_max)))
    if controller == "pathwise":
        b_rem_next = max(float(rem_budget_after) / max(int(rem_steps_after), 1), 1e-8)
        diff_norm = (float(c_t) - b_rem_next) / max(float(scale_b), 1e-12)
        step = (float(eta_t) / max(float(scale_b), 1e-12)) * diff_norm
        return float(np.clip(float(lam) + step, 0.0, float(lam_max)))
    diff_norm = (float(c_t) - float(target_b)) / max(float(scale_b), 1e-12)
    step = (float(eta_t) / max(float(scale_b), 1e-12)) * diff_norm
    return float(np.clip(float(lam) + step, 0.0, float(lam_max)))


def _canonical_calibrator_name(name: str) -> str:
    key = name.strip()
    if key == "None":
        return "PD-Base"
    return key


def run_consolidated_router(
    stream: object,
    X_ctx: np.ndarray,
    target_b: float,
    cheapest_idx: int,
    prior_c_mean: np.ndarray | float,
    lambda_init: float,
    cost_calibrator: Optional[BaseOnlineCalibrator] = None,
    cost_calibrator_name: str = "EWMA-PM",
    controller: str = "horizon_sqrt",
    eta: Optional[float] = None,
    c_horizon: Optional[float] = None,
    t0: float = FROZEN_ANYTIME_T0,
    lam_floor: Optional[float] = None,
    risk_guard: Optional[BaseRiskGuard] = None,
    guard_mult: Optional[np.ndarray | float] = None,
    probe_adapter: Optional[ShrunkProbeAdapter] = None,
    probe_delta_q: Optional[np.ndarray] = None,
    enforce_reserve_guard: bool = True,
    clip_y: float = 3.0,
) -> Dict[str, object]:
    """Run one causal online routing episode with strict zero online-label firewall."""
    Q_hat_arr = np.asarray(stream.Q_hat, dtype=np.float64)
    C_hat_arr = np.asarray(stream.C_hat, dtype=np.float64)
    Q_true_arr = np.asarray(stream.Q_true, dtype=np.float64)
    C_true_arr = np.asarray(stream.C_true, dtype=np.float64)
    T, M = Q_hat_arr.shape

    is_ood = getattr(stream, "is_ood", None)
    is_ood_arr = np.zeros(T, dtype=bool) if is_ood is None else np.asarray(is_ood, dtype=bool)
    eval_indices = getattr(stream, "indices", None)

    X_arr = np.asarray(X_ctx, dtype=np.float64)
    if X_arr.shape[0] != T:
        raise ValueError(f"X_ctx length {X_arr.shape[0]} != stream length {T}.")
    p_dim = X_arr.shape[1] + 1
    Psi = np.empty((T, p_dim), dtype=np.float64)
    Psi[:, 0] = 1.0
    Psi[:, 1:] = X_arr

    cal_name = _canonical_calibrator_name(cost_calibrator_name)
    cal = (
        cost_calibrator
        if cost_calibrator is not None
        else build_calibrator(cal_name, n_models=M, p_dim=p_dim)
    )

    if risk_guard is not None:
        guard = risk_guard
    elif guard_mult is not None:
        guard = StaticMultRiskGuard(n_models=M, mult=guard_mult)
    else:
        guard = IdentityRiskGuard(n_models=M)

    if probe_adapter is not None:
        Q_eff_all = probe_adapter.transform_quality(Q_hat_arr, eval_indices=eval_indices)
        probe_cost_usd = probe_adapter.total_probe_cost_usd
    elif probe_delta_q is not None:
        Q_eff_all = Q_hat_arr + np.asarray(probe_delta_q, dtype=np.float64)[None, :]
        probe_cost_usd = 0.0
    else:
        Q_eff_all = Q_hat_arr
        probe_cost_usd = 0.0

    total_budget = float(target_b * T)
    if np.ndim(prior_c_mean) > 0:
        c_fallback = float(np.asarray(prior_c_mean, dtype=np.float64)[cheapest_idx])
    else:
        c_fallback = (
            float(prior_c_mean)
            if float(prior_c_mean) > 0.0
            else float(np.mean(C_hat_arr[:, cheapest_idx]))
        )

    scale_b = max(float(target_b), 1e-6)
    lam_max = 100.0 / scale_b
    lam_fl = float(lam_floor) if lam_floor is not None else (1e-4 / scale_b)
    if controller not in SUPPORTED_CONTROLLERS:
        raise ValueError(f"Unsupported controller: {controller!r}")
    if controller == "mirror_exp":
        lam = float(np.clip(max(float(lambda_init), lam_fl), lam_fl, lam_max))
    else:
        lam = float(np.clip(float(lambda_init), 0.0, lam_max))

    cum_cost = 0.0
    chosen = np.empty(T, dtype=np.int64)
    q_real = np.empty(T, dtype=np.float64)
    c_real = np.empty(T, dtype=np.float64)
    lam_trace = np.empty(T, dtype=np.float64)
    forced_fb = np.zeros(T, dtype=bool)
    log_err_raw = np.empty(T, dtype=np.float64)
    log_err_cal = np.empty(T, dtype=np.float64)
    guard_vec = guard.get_guard_mult()

    for t in range(T):
        lam_trace[t] = lam
        rem_steps = T - t
        rem_budget = total_budget - cum_cost
        psi = Psi[t]

        delta_pred = cal.predict_log_corr(psi)
        c_eff = C_hat_arr[t] * np.exp(delta_pred)
        q_eff = Q_eff_all[t]

        if enforce_reserve_guard and rem_budget <= (rem_steps - 1) * c_fallback + 0.5 * c_fallback:
            m_t = int(cheapest_idx)
            forced_fb[t] = True
            c_eff_chosen = float(c_eff[m_t])
            mu_norm = 1.0
        else:
            if controller == "pathwise":
                b_rem = max(rem_budget / max(rem_steps, 1), 1e-8)
                lam_eff = float(np.clip(lam * ((float(target_b) / b_rem) ** 1.5), 0.0, lam_max))
            else:
                lam_eff = lam
            scores = q_eff - lam_eff * c_eff
            if enforce_reserve_guard:
                max_aff = max(rem_budget - (rem_steps - 1) * c_fallback, c_fallback)
                aff_mask = (c_eff * guard_vec) <= max_aff * 1.15
                if aff_mask.any():
                    scores_masked = np.where(aff_mask, scores, -1e18)
                    valid_scores = scores[aff_mask]
                else:
                    scores_masked = scores
                    valid_scores = scores
            else:
                scores_masked = scores
                valid_scores = scores

            m_t = int(np.argmax(scores_masked))
            c_eff_chosen = float(c_eff[m_t])
            if len(valid_scores) >= 2:
                s_sorted = np.sort(valid_scores)
                mu_norm = float(s_sorted[-1] - s_sorted[-2]) / max(
                    abs(float(Q_hat_arr[t, m_t])), 1e-3
                )
            else:
                mu_norm = 0.0

        # Realized post-selection observations (selected arm m_t ONLY; Q_true NEVER enters updates)
        c_t = float(C_true_arr[t, m_t])
        q_t = float(Q_true_arr[t, m_t])
        chosen[t] = m_t
        c_real[t] = c_t
        q_real[t] = q_t
        cum_cost += c_t

        c_hat_m = float(C_hat_arr[t, m_t])
        y_raw = float(np.log(max(c_t, 1e-8) / max(c_hat_m, 1e-8)))
        y_r = float(np.clip(y_raw, -clip_y, clip_y))
        log_err_raw[t] = abs(y_raw)
        log_err_cal[t] = abs(float(np.log(max(c_t, 1e-8) / max(c_eff_chosen, 1e-8))))

        cal.update(m_t=m_t, psi=psi, y_r=y_r, t=t, mu_norm=mu_norm)
        guard.update(m_t=m_t, c_t=c_t, c_eff_chosen=c_eff_chosen)
        guard_vec = guard.get_guard_mult()

        if controller == "mirror_exp":
            eta_t = resolve_controller_eta(
                controller=controller, t=t, T=T, eta=eta, c_horizon=c_horizon, t0=t0
            )
            lam = step_controller_v4(
                controller=controller,
                lam=lam,
                c_t=c_t,
                target_b=target_b,
                scale_b=scale_b,
                eta_t=eta_t,
                lam_max=lam_max,
                lam_floor=lam_fl,
            )
        else:
            lam, _ = step_horizon_dual(
                controller=controller,
                lam=lam,
                c_t=c_t,
                target_b=target_b,
                scale_b=scale_b,
                lam_max=lam_max,
                t=t,
                T=T,
                cum_cost=cum_cost,
                total_budget=total_budget,
                eta=eta,
                c=c_horizon,
                t0=t0,
            )

    id_mask = ~is_ood_arr
    ood_mask = is_ood_arr
    mean_c = float(c_real.mean())
    net_mean_c = mean_c + float(probe_cost_usd) / max(T, 1)
    return {
        "mean_quality": float(q_real.mean()),
        "id_quality": float(q_real[id_mask].mean()) if id_mask.any() else float("nan"),
        "ood_quality": float(q_real[ood_mask].mean()) if ood_mask.any() else float("nan"),
        "mean_cost": mean_c,
        "net_mean_cost": net_mean_c,
        "probe_cost_usd": float(probe_cost_usd),
        "target_b": float(target_b),
        "budget_ratio": float(mean_c / max(target_b, 1e-12)),
        "net_budget_ratio": float(net_mean_c / max(target_b, 1e-12)),
        "log_cost_mae_raw": float(log_err_raw.mean()),
        "log_cost_mae_cal": float(log_err_cal.mean()),
        "hard_cap_fallback_rate": float(forced_fb.mean()),
        "std_lambda": float(np.std(lam_trace)),
        "mean_lambda": float(lam_trace.mean()),
        "final_lambda": float(lam_trace[-1]),
        "chosen": chosen,
        "c_real": c_real,
        "q_real": q_real,
        "lam_trace": lam_trace,
    }


__all__ = [
    "ETA_PD_BASE",
    "ETA_PD_DAMPED",
    "FROZEN_ANYTIME_C",
    "FROZEN_ANYTIME_T0",
    "FROZEN_HORIZON_SQRT_C",
    "FROZEN_PD_FIXED_ETA",
    "PromptStream",
    "SUPPORTED_CONTROLLERS",
    "SUPPORTED_COST_CALIBRATORS",
    "ShrunkProbeAdapter",
    "TrainOnlyQCPredictor",
    "assert_disjoint_indices",
    "compute_train_p99_guard",
    "compute_train_p99_per_model_guard",
    "matched_quality_dollar_savings",
    "matched_spend_pareto_delta",
    "resolve_controller_eta",
    "run_consolidated_router",
    "step_controller_v4",
]
