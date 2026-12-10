"""Parametrised copy of src/routing/bicar.py::run_bicar_policy for sensitivity sweeps.

The source of src/routing/bicar.py is read at import time and ONLY the hard-coded literals
below are replaced by module-level knobs (defaults = the frozen literals), so with default
knobs the function is the repository function line-for-line (verified by selftest()).
  0.25 / 0.40  -> P0_SH / P0_M   (unbounded-RLS ablation initial covariance)   bicar.py:122-123
  100.0/scale_b-> LAM_NUM/scale_b (lambda upper bound)                          bicar.py:126
  0.5*c_fallback -> RESERVE*c_fallback (hard-cap reserve trigger)               bicar.py:168
  **1.5        -> **PW_EXP (pathwise pressure exponent)                         bicar.py:183
  *1.15        -> *AFF (affordability-mask slack)                               bicar.py:190
  t < 20       -> t < WARM (always-resolve warm-up)                             bicar.py:231
"""
from __future__ import annotations
import types
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[2]
SRC = (REPO / "src" / "routing" / "bicar.py").read_text()
REPL = [
    ("np.eye(p, dtype=np.float64) * 0.25", "np.eye(p, dtype=np.float64) * P0_SH"),
    ("np.eye(pm, dtype=np.float64) * 0.40", "np.eye(pm, dtype=np.float64) * P0_M"),
    ("lam_max = 100.0 / scale_b", "lam_max = LAM_NUM / scale_b"),
    ("+ 0.5 * c_fallback", "+ RESERVE * c_fallback"),
    ("((target_b / b_rem) ** 1.5)", "((target_b / b_rem) ** PW_EXP)"),
    ("c_eff <= max_aff * 1.15", "c_eff <= max_aff * AFF"),
    ("or t < 20:", "or t < WARM:"),
]
DEFAULTS = dict(P0_SH=0.25, P0_M=0.40, LAM_NUM=100.0, RESERVE=0.5, PW_EXP=1.5, AFF=1.15, WARM=20)
src = SRC
for a, b in REPL:
    assert src.count(a) == 1, a
    src = src.replace(a, b)
mod = types.ModuleType("fp_bicar_param")
mod.__dict__.update(DEFAULTS)
mod.__dict__["__name__"] = "fp_bicar_param"
import sys as _s
_s.modules["fp_bicar_param"] = mod
exec(compile(src, "fp_bicar_param", "exec"), mod.__dict__)


def run(*args, knobs=None, **kw):
    mod.__dict__.update(DEFAULTS)
    if knobs:
        for k, v in knobs.items():
            assert k in DEFAULTS, k
            mod.__dict__[k] = v
    try:
        return mod.run_bicar_policy(*args, **kw)
    finally:
        mod.__dict__.update(DEFAULTS)


def selftest(st, X, b, c0, pc, l0):
    from src.routing.bicar import run_bicar_policy
    for mode in ("none", "hier", "unbounded_rls"):
        for pacer in ("pd_base", "pathwise"):
            r1 = run_bicar_policy(st, X, b, c0, pc, l0, pacer=pacer, mode=mode)
            r2 = run(st, X, b, c0, pc, l0, pacer=pacer, mode=mode)
            assert np.array_equal(r1["chosen"], r2["chosen"]) and r1["mean_quality"] == r2["mean_quality"], (mode, pacer)
    return True
