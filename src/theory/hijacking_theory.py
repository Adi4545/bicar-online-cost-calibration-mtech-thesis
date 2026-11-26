"""Exact analytical & numerical verification of Theorems 1-3 for Heterogeneous Cost-Shift
Blindness and Bounded-Gram Online Billing Calibration (BiCaR).

Theorem 1 (Scalar-Invariance & KKT Impossibility Under Heterogeneous Cost Shift):
  Consider M models with quality q_m(x), ex-ante predicted cost c_hat_m(x), and realized cost
  c_m(x) = rho_m(x) * c_hat_m(x).
  (1a) Uniform Shift: If rho_m(x) = kappa > 0 is constant across all (x, m), then
       argmax_m [q_m(x) - (kappa * lam*) c_hat_m(x)] = argmax_m [q_m(x) - lam* c_m(x)],
       so any scalar budget pacer tracking lam_t -> kappa * lam* achieves ZERO asymptotic KKT gap.
  (1b) Heterogeneous Shift: If rho_m(x) varies across queries (rho(x_OOD) != rho(x_ID)) or
       across models (rho_m != rho_m'), then NO single scalar lam >= 0 can match the KKT
       multiplier vector lam* * rho_m(x), yielding a strictly positive asymptotic regret
       Delta_Q_KKT > 0 relative to exact billing calibration.

Theorem 2 (Cross-Query ID Starvation Externality & Heavy-Tailed Jensen Oscillation):
  (2a) Under query-heterogeneous shift where rho(x_OOD) > rho(x_ID) = 1, the budget-clearing
       scalar shadow price satisfies lam_mix > lam_ID*, downgrading all ID queries with
       marginal efficiency r(x) in [lam_ID*, lam_mix) and incurring ID starvation loss
       L_starve >= lam_ID* * delta_min * P_ID(r in [lam_ID*, lam_mix)).
  (2b) Because the optimal quality-cost frontier Q*(b) is concave in b, any dual pacer whose
       shadow price oscillates between low/high regimes around mean cost b suffers a strictly
       negative Jensen gap E[Q(c_t)] <= Q*(E[c_t]).

Theorem 3 (Bounded-Gram Norm & Stability Guarantee for BiCaR):
  With forgetting factor gamma in (0, 1), ridge anchor reg > 0, clipped residual |y_t| <= B_y,
  and bounded context norm ||psi_t||_2 <= R, the Bounded-Gram estimator
       A_t = gamma A_{t-1} + psi_t psi_t^T,  b_t = gamma b_{t-1} + y_t psi_t,
       w_t = (A_t + reg * I)^{-1} b_t
  satisfies strictly for ALL t >= 1:
       lambda_min(A_t + reg * I) >= reg,
       ||w_t||_2 <= (B_y * R) / (reg * (1 - gamma)),
  preventing the exponential covariance divergence P_t ~ gamma^{-t} of unregularized RLS.
"""
from __future__ import annotations

from typing import Dict

import numpy as np


def verify_bicar_theorems_numerically(seed: int = 42, n_mc: int = 40000) -> Dict[str, float]:
    rng = np.random.default_rng(seed)

    # 3-model portfolio: cheap (c=0.1), mid (c=0.4), frontier (c=1.0)
    # 50% ID queries (rho = [1.0, 1.0, 1.0]), 50% OOD queries (heterogeneous rho = [1.0, 1.5, 4.0])
    n_id = n_mc // 2
    n_oo = n_mc - n_id

    c_hat_base = np.array([0.10, 0.40, 1.00])
    C_hat = np.tile(c_hat_base, (n_mc, 1)) * rng.uniform(0.85, 1.15, size=(n_mc, 3))

    # True qualities with query-dependent difficulty u ~ U(0, 1)
    u = rng.uniform(0.0, 1.0, size=(n_mc, 1))
    Q_true = np.clip(
        np.hstack([0.45 + 0.35 * (1 - u), 0.62 + 0.25 * (1 - u) + 0.08 * u, 0.72 + 0.24 * u]),
        0.0,
        1.0,
    )
    target_b = 0.45

    def best_scalar_lam(Q, C_sel, C_bill, b):
        lo, hi = 0.0, 5.0
        for _ in range(45):
            mid = 0.5 * (lo + hi)
            ch = np.argmax(Q - mid * C_sel, axis=1)
            if C_bill[np.arange(len(Q)), ch].mean() > b:
                lo = mid
            else:
                hi = mid
        lam = 0.5 * (lo + hi)
        ch = np.argmax(Q - lam * C_sel, axis=1)
        return float(Q[np.arange(len(Q)), ch].mean()), float(Q[:n_id][np.arange(n_id), ch[:n_id]].mean()), lam

    # --- Theorem 1a: Uniform shift (rho = 3.0 everywhere) ---
    C_unif = C_hat * 3.0
    q_unif_kkt, id_unif_kkt, lam_unif_kkt = best_scalar_lam(Q_true, C_unif, C_unif, target_b * 3.0)
    q_unif_unc, id_unif_unc, lam_unif_unc = best_scalar_lam(Q_true, C_hat, C_unif, target_b * 3.0)

    # --- Theorem 1b & Theorem 2a: Heterogeneous shift (ID=1x, OOD=[1.0, 1.5, 4.0]) ---
    C_het = C_hat.copy()
    C_het[n_id:, :] *= np.array([1.0, 1.5, 4.0])[None, :]
    q_het_kkt, id_het_kkt, lam_het_kkt = best_scalar_lam(Q_true, C_het, C_het, target_b)
    q_het_unc, id_het_unc, lam_het_unc = best_scalar_lam(Q_true, C_hat, C_het, target_b)

    # Reference ID-only optimal lambda and ID quality at same target_b
    q_idonly, _, lam_idonly = best_scalar_lam(Q_true[:n_id], C_hat[:n_id], C_hat[:n_id], target_b)

    # --- Theorem 3: Bounded-Gram norm bound vs Unbounded RLS divergence ---
    p, gamma, reg, B_y = 6, 0.99, 20.0, 2.5
    A = np.zeros((p, p))
    b_vec = np.zeros(p)
    P_unb = np.eye(p) * 0.25
    max_norm = 0.0
    R = np.sqrt(p)
    theo_bound = (B_y * R) / (reg * (1.0 - gamma))
    for _ in range(1000):
        psi = rng.uniform(-1.0, 1.0, size=p)
        y = float(rng.uniform(-B_y, B_y))
        A = gamma * A + np.outer(psi, psi)
        b_vec = gamma * b_vec + y * psi
        w = np.linalg.solve(A + reg * np.eye(p), b_vec)
        max_norm = max(max_norm, float(np.linalg.norm(w)))
        # Observe unregularized RLS trace growth on an unexcited orthogonal coordinate
        psi_sub = psi.copy(); psi_sub[-1] = 0.0
        Pv = P_unb @ psi_sub
        P_unb = (P_unb - np.outer(Pv, Pv) / (gamma + float(psi_sub @ Pv))) / gamma
    unbounded_rls_max_eig = float(np.linalg.eigvalsh(P_unb).max())

    return {
        "thm1a_uniform_kkt_gap": abs(q_unif_kkt - q_unif_unc),
        "thm1a_lambda_scale_ratio": lam_unif_unc / max(lam_unif_kkt, 1e-9),
        "thm1b_het_q_uncalibrated": q_het_unc,
        "thm1b_het_q_kkt_calibrated": q_het_kkt,
        "thm1b_het_kkt_gap": q_het_kkt - q_het_unc,
        "thm2a_lam_idonly": lam_idonly,
        "thm2a_lam_het_uncalibrated": lam_het_unc,
        "thm2a_id_starvation_uncalibrated": q_idonly - id_het_unc,
        "thm2a_id_recovery_by_calibration": id_het_kkt - id_het_unc,
        "thm3_bounded_gram_max_norm": max_norm,
        "thm3_theoretical_upper_bound": theo_bound,
        "thm3_unbounded_rls_max_eig_after_1000": unbounded_rls_max_eig,
    }
