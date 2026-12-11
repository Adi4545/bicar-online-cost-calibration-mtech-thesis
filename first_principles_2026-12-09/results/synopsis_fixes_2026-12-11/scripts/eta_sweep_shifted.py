"""eta sweep under the tariff-shift regime. Usage: eta_sweep_shifted.py FOLD_INDEX.
Identical to exp_A_sweeps.py 'eta' sweep (stream_grid: 10 LODO folds x bf{.10,.20,.35} x 3 schedules x seeds{0,1,2},
T=1500, pi_OOD=0.40; Hier and PD-Base via fp_bicar at the same eta, same eta grid) except C_true is multiplied from t=0 by
fresh_exp_common.select_train_only_shock (4x on 2 most cost-efficient arms, 0.25x on 2 priciest remaining arms; train-only
statistics) - the same tariff regime as emb_check.py. Also runs EWMA-PM and BiCaR-Shared at each eta, and the
stationary regime for the same rows (to check bit-equality with the committed stationary sweep_eta.csv)."""
import sys, copy
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
import numpy as np, pandas as pd
from fp_common import *
import fp_bicar
sys.path.insert(0, str(REPO / "PROJECT_OMEGA_INFINITY/05_EXPERIMENTS/scripts"))
from fresh_exp_common import select_train_only_shock
OUT = Path(__file__).resolve().parents[1] / "eta_shifted"; OUT.mkdir(exist_ok=True)
ETAS = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.08, 0.15, 0.25, 0.5]
i = int(sys.argv[1]); rows = []
for meta, f, st0, X, b, l0 in stream_grid(folds=[ALL_FOLDS[i]]):
    mult = select_train_only_shock(f["prior_q"][None], f["prior_c"][None])
    for reg in ("stationary", "tariff_shift"):
        st = st0
        if reg == "tariff_shift":
            st = copy.copy(st0); st.C_true = st0.C_true * mult[None, :]
        for v in ETAS:
            res = {"Hier": fp_bicar.run(st, X, b, f["c0"], f["prior_c"], l0, pacer="pd_base", eta=v, mode="hier"),
                   "PD": fp_bicar.run(st, X, b, f["c0"], f["prior_c"], l0, pacer="pd_base", eta=v, mode="none"),
                   "Shared": fp_bicar.run(st, X, b, f["c0"], f["prior_c"], l0, pacer="pd_base", eta=v, mode="shared"),
                   "EWMA-PM": run_calibration_baseline(st, b, f["c0"], f["prior_c"], l0, mode="ewma_pm", eta=v)}
            for m, r in res.items():
                rows.append(dict(meta, regime=reg, eta=v, method=m, b=b, quality=float(r["mean_quality"]), br=float(r["budget_ratio"]),
                                 fb=float(r.get("hard_cap_fallback_rate", np.nan))))
pd.DataFrame(rows).to_csv(OUT / f"eta_{i}.csv", index=False); print("done", i)
