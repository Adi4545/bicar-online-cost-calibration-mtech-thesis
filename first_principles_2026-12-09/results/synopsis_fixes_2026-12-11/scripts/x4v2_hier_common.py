"""BiCaR-Hier for the X4v2 protocol. Hier = X4v2 BiCaR-Shared block (gamma_sh=0.992, reg_sh=30, resolve 5,
clip_corr +-3, y clip +-3: unchanged) + repo per-model block (gamma_m=0.985, reg_m=15, psi_m=[1, X[:,3]] i.e. pm_cols=(3,)),
update order as src/routing/bicar.py mode='hier'. The run loop is fresh_exp_common.run_policy_unified's source with ONLY
the calibrator constructor generalised (Shared path is byte-identical; verified against committed X4v2 rows)."""
import inspect, sys
from pathlib import Path
import numpy as np
SCR = Path(__file__).resolve().parents[4] / "PROJECT_OMEGA_INFINITY" / "05_EXPERIMENTS" / "scripts"
sys.path.insert(0, str(SCR))
import fresh_exp_common as F
from omega_inf_v2.src.calibrators_alt import BaseOnlineCalibrator

class BiCaRHierCalibrator(BaseOnlineCalibrator):
    def __init__(self, n_models, p_dim, gamma_sh=0.992, reg_sh=30.0, resolve_every=5, gamma_m=0.985, reg_m=15.0, pm_col=3, **kw):
        super().__init__(n_models, **kw)
        self.p, self.g, self.r, self.re, self.gm, self.rm, self.col = p_dim, gamma_sh, reg_sh, resolve_every, gamma_m, reg_m, pm_col + 1
        self.A = np.zeros((p_dim, p_dim)); self.b = np.zeros(p_dim); self.w = np.zeros(p_dim); self.I = np.eye(p_dim) * reg_sh
        self.Am = np.zeros((n_models, 2, 2)); self.bm = np.zeros((n_models, 2)); self.wm = np.zeros((n_models, 2)); self.Im = np.eye(2) * reg_m
    def _pm(self, psi): return np.array([1.0, psi[self.col] if self.col < len(psi) else 0.0])
    def predict_log_corr(self, psi):
        return np.clip(float(psi @ self.w) + self.wm @ self._pm(psi), self.clip_corr_lo, self.clip_corr_hi)
    def update(self, m_t, psi, y_r, t, mu_norm=0.0):
        pm = self._pm(psi)
        tgt = float(y_r) - float(self.wm[m_t] @ pm)
        self.A *= self.g; self.A += np.outer(psi, psi); self.b *= self.g; self.b += tgt * psi
        if (t + 1) % self.re == 0 or t < 20:
            self.w = np.linalg.solve(self.A + self.I, self.b)
        rem = float(y_r) - float(psi @ self.w)
        self.Am[m_t] *= self.gm; self.bm[m_t] *= self.gm
        self.Am[m_t] += np.outer(pm, pm); self.bm[m_t] += rem * pm
        self.wm[m_t] = np.linalg.solve(self.Am[m_t] + self.Im, self.bm[m_t])

src = inspect.getsource(F.run_policy_unified)
A1 = 'if calibrator_mode != "bicar_shared":'; B1 = 'if calibrator_mode not in ("bicar_shared", "bicar_hier"):'
A2 = 'bicar = BiCaRSharedCalibrator(M,'; B2 = 'bicar = (BiCaRSharedCalibrator if calibrator_mode == "bicar_shared" else BiCaRHierCalibrator)(M,'
assert src.count(A1) == 1 and src.count(A2) == 1
src = src.replace(A1, B1).replace(A2, B2).replace("def run_policy_unified(", "def run_policy_unified_ext(")
ns = dict(F.__dict__); ns["BiCaRHierCalibrator"] = BiCaRHierCalibrator
exec(compile(src, "run_policy_unified_ext", "exec"), ns)
run_policy_unified_ext = ns["run_policy_unified_ext"]
