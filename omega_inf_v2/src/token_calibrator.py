"""Mod D: Factorized Token-Tariff Calibrator (FTTC) & fair receipt/known-tariff baselines.

Separates API observability into explicit, non-overlapping tiers:
  - `receipt_scalar`: tracks single multiplier r_m on c_t / (in_tok*p_in0 + out_tok*p_out0).
  - `receipt_io`: tracks per-model (p_in_hat, p_out_hat) against static ex-ante tok_hat.
  - `fttc_receipt`: Mod D — decouples per-model (p_in_hat, p_out_hat) tariff tracking
    from per-model (or shared contextual) output-token length adaptation log(out_tok / out_hat).
  - `fttc_known_tariff`: Ex-ante announced tariff control (disclosed tariff parity) +
    online output-token length adaptation.
"""
from __future__ import annotations

from typing import Optional

import numpy as np


class FactorizedTokenTariffCalibrator:
    """Factorized Token-Tariff online calibrator operating strictly on chosen-arm receipts."""

    def __init__(
        self,
        n_models: int,
        p_in_0: np.ndarray,
        p_out_0: np.ndarray,
        mode: str = "fttc_receipt",
        p_dim: int = 19,
        gamma_io: float = 0.70,
        gamma_tok: float = 0.92,
        reg_tok: float = 2.0,
        gamma_sh_tok: float = 0.992,
        reg_sh_tok: float = 30.0,
        shared_out_ctx: bool = False,
        out_reset_mode: str = "none",  # 'none' | 'cusum' | 'signrun'
        clip_out_corr: float = 2.0,
    ) -> None:
        assert mode in ("receipt_scalar", "receipt_io", "fttc_receipt", "fttc_known_tariff")
        assert out_reset_mode in ("none", "cusum", "signrun")
        self.n_models = int(n_models)
        self.p_in_0 = np.asarray(p_in_0, dtype=np.float64).copy()
        self.p_out_0 = np.asarray(p_out_0, dtype=np.float64).copy()
        self.mode = mode
        self.gamma_io = float(gamma_io)
        self.gamma_tok = float(gamma_tok)
        self.reg_tok = float(reg_tok)
        self.gamma_sh_tok = float(gamma_sh_tok)
        self.reg_sh_tok = float(reg_sh_tok)
        self.shared_out_ctx = bool(shared_out_ctx)
        self.out_reset_mode = out_reset_mode
        self.clip_out_corr = float(clip_out_corr)

        # Scalar receipt multiplier state
        self.r_mult = np.ones(self.n_models, dtype=np.float64)
        self.r_w_sum = np.zeros(self.n_models, dtype=np.float64)

        # 2x2 IO tariff state (centered at prior p_0)
        self.p_in_hat = self.p_in_0.copy()
        self.p_out_hat = self.p_out_0.copy()
        self.A_io = np.zeros((self.n_models, 2, 2), dtype=np.float64)
        self.b_io = np.zeros((self.n_models, 2), dtype=np.float64)
        self.reg_io = 1e-4

        # Output-token length state (per-model and optional shared contextual)
        self.cnt_out = np.zeros(self.n_models, dtype=np.float64)
        self.sum_out = np.zeros(self.n_models, dtype=np.float64)
        self.theta_out = np.zeros(self.n_models, dtype=np.float64)
        self.gp = np.zeros(self.n_models, dtype=np.float64)
        self.gm = np.zeros(self.n_models, dtype=np.float64)
        self.run_sign = np.zeros(self.n_models, dtype=np.int64)
        self.run_cnt = np.zeros(self.n_models, dtype=np.int64)

        self.p_dim = int(p_dim)
        self.A_sh = np.zeros((self.p_dim, self.p_dim), dtype=np.float64)
        self.b_sh = np.zeros(self.p_dim, dtype=np.float64)
        self.w_sh = np.zeros(self.p_dim, dtype=np.float64)
        self.I_sh = np.eye(self.p_dim, dtype=np.float64) * self.reg_sh_tok

    def predict_cost_row(
        self,
        c_hat_row: np.ndarray,
        in_tok_hat_row: np.ndarray,
        out_tok_hat_row: np.ndarray,
        psi: np.ndarray,
        p_in_known_row: Optional[np.ndarray] = None,
        p_out_known_row: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Predict ex-ante effective costs across all M candidate arms at step t."""
        if self.mode == "receipt_scalar":
            return np.maximum(c_hat_row * self.r_mult, 1e-8)

        in_h = np.maximum(in_tok_hat_row, 1.0)
        out_h = np.maximum(out_tok_hat_row, 1.0)
        base_bill = np.maximum((in_h * self.p_in_0 + out_h * self.p_out_0) / 1_000_000.0, 1e-9)

        if self.mode == "receipt_io":
            new_bill = np.maximum((in_h * self.p_in_hat + out_h * self.p_out_hat) / 1_000_000.0, 1e-9)
            return np.maximum(c_hat_row * (new_bill / base_bill), 1e-8)

        if self.mode == "fttc_known_tariff":
            assert p_in_known_row is not None and p_out_known_row is not None
            p_in_use = p_in_known_row
            p_out_use = p_out_known_row
        else:
            p_in_use = self.p_in_hat
            p_out_use = self.p_out_hat

        out_corr = float(psi @ self.w_sh) if self.shared_out_ctx else self.theta_out
        out_mult = np.exp(np.clip(out_corr, -self.clip_out_corr, self.clip_out_corr))
        out_eff = out_h * out_mult
        new_bill = np.maximum((in_h * p_in_use + out_eff * p_out_use) / 1_000_000.0, 1e-9)
        return np.maximum(new_bill, 1e-8)

    def update(
        self,
        t: int,
        m_t: int,
        c_t: float,
        in_tok_t: float,
        out_tok_t: float,
        in_tok_hat_m: float,
        out_tok_hat_m: float,
        psi: np.ndarray,
    ) -> None:
        """Update tariff and/or output-token calibrators from chosen-arm receipt only."""
        in_r = max(float(in_tok_t), 0.0)
        out_r = max(float(out_tok_t), 0.0)

        if self.mode == "receipt_scalar":
            base_m = max((in_r * self.p_in_0[m_t] + out_r * self.p_out_0[m_t]) / 1_000_000.0, 1e-9)
            obs_mult = float(np.clip(c_t / base_m, 0.05, 20.0))
            self.r_w_sum[m_t] = self.gamma_io * self.r_w_sum[m_t] + 1.0
            a_r = 1.0 / self.r_w_sum[m_t]
            self.r_mult[m_t] = (1.0 - a_r) * self.r_mult[m_t] + a_r * obs_mult
            return None

        if self.mode in ("receipt_io", "fttc_receipt"):
            x_tok = np.array([in_r / 1_000.0, out_r / 1_000.0], dtype=np.float64)
            y_tok = float(c_t) * 1_000.0
            self.A_io[m_t] = self.gamma_io * self.A_io[m_t] + np.outer(x_tok, x_tok)
            self.b_io[m_t] = self.gamma_io * self.b_io[m_t] + y_tok * x_tok
            p0 = np.array([self.p_in_0[m_t], self.p_out_0[m_t]], dtype=np.float64)
            reg_mat = np.diag([
                self.reg_io / max(p0[0] ** 2, 1e-6),
                self.reg_io / max(p0[1] ** 2, 1e-6),
            ])
            rhs = self.b_io[m_t] - self.A_io[m_t] @ p0
            delta_p = np.linalg.solve(self.A_io[m_t] + reg_mat, rhs)
            p_upd = np.clip(p0 + delta_p, p0 * 0.05, p0 * 20.0)
            self.p_in_hat[m_t] = float(p_upd[0])
            self.p_out_hat[m_t] = float(p_upd[1])

        if self.mode in ("fttc_receipt", "fttc_known_tariff"):
            y_out = float(np.clip(np.log(max(out_r, 1.0) / max(float(out_tok_hat_m), 1.0)), -3.0, 3.0))
            if self.shared_out_ctx:
                self.A_sh *= self.gamma_sh_tok
                self.A_sh += np.outer(psi, psi)
                self.b_sh *= self.gamma_sh_tok
                self.b_sh += y_out * psi
                if (t + 1) % 5 == 0 or t < 20:
                    self.w_sh = np.linalg.solve(self.A_sh + self.I_sh, self.b_sh)
            else:
                e = y_out - float(self.theta_out[m_t])
                if self.out_reset_mode == "cusum":
                    self.gp[m_t] = max(0.0, self.gp[m_t] + e - 0.25)
                    self.gm[m_t] = max(0.0, self.gm[m_t] - e - 0.25)
                    if self.gp[m_t] > 1.5 or self.gm[m_t] > 1.5:
                        self.cnt_out[m_t] *= 0.10
                        self.sum_out[m_t] *= 0.10
                        self.gp[m_t] = 0.0
                        self.gm[m_t] = 0.0
                elif self.out_reset_mode == "signrun":
                    if abs(e) <= 0.25:
                        self.run_cnt[m_t] = 0
                    else:
                        sgn = 1 if e > 0.0 else -1
                        if sgn == self.run_sign[m_t]:
                            self.run_cnt[m_t] += 1
                        else:
                            self.run_sign[m_t] = sgn
                            self.run_cnt[m_t] = 1
                        if self.run_cnt[m_t] >= 4:
                            self.cnt_out[m_t] *= 0.25
                            self.sum_out[m_t] *= 0.25
                            self.run_cnt[m_t] = 0
                self.cnt_out[m_t] = self.gamma_tok * self.cnt_out[m_t] + 1.0
                self.sum_out[m_t] = self.gamma_tok * self.sum_out[m_t] + y_out
                self.theta_out[m_t] = self.sum_out[m_t] / (self.cnt_out[m_t] + self.reg_tok)
