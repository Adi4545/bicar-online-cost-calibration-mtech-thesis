"""Part C.4b on REAL folds: (i) empirical coverage of validation-quantile cost multipliers on ID/OOD
test bills (quantile guard / ex-ante cap), (ii) ex-ante cap quantile-level sweep, (iii) pacer loop
gain G = eta*|d(c/b)/du| at the static operating point (u = lambda*b) and predicted lambda noise,
(iv) Jensen factor E[exp(d)]/exp(E d) of the log residual, (v) shock-ratio dispersion per domain."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import numpy as np, pandas as pd
from fp_common import *
from src.routing.ex_ante_cap import upper_bound_multipliers, run_ex_ante_cap_router

OUT = RES / "real_checks"; OUT.mkdir(exist_ok=True)
cov, cap, gain, jen = [], [], [], []
with Timer("real_checks") as tm:
    for ds, dom in ALL_FOLDS:
        f = get_fold(ds, dom)
        rv = f["C_va"] / np.maximum(f["Ch_va"], 1e-12)
        rid = f["C_id"] / np.maximum(f["Ch_id"], 1e-12)
        roo = f["C_oo"] / np.maximum(f["Ch_oo"], 1e-12)
        for qlev in (0.5, 0.75, 0.9, 0.95, 0.99, 1.0):
            u = upper_bound_multipliers(f["C_va"], f["Ch_va"], qlev)
            cov.append(dict(dataset=ds, domain=dom, quantile=qlev, median_u=float(np.median(u)),
                            cov_id=float(np.mean(rid <= u[None, :])), cov_ood=float(np.mean(roo <= u[None, :]))))
        # log-residual moments (Jensen)
        for split, r in (("val", rv), ("ood", roo)):
            d = np.log(np.maximum(r, 1e-12))
            mu, sd = d.mean(axis=0), d.std(axis=0)
            jen.append(dict(dataset=ds, domain=dom, split=split, median_mean_log=float(np.median(mu)), median_sd_log=float(np.median(sd)),
                            median_jensen_factor=float(np.median(np.exp(d).mean(axis=0) / np.exp(mu))),
                            lognormal_pred=float(np.median(np.exp(sd ** 2 / 2))),
                            median_rho=float(np.median(np.median(r, axis=0))), rho_spread_across_models=float(np.max(np.median(r, axis=0)) / max(np.min(np.median(r, axis=0)), 1e-12))))
        # pacer loop gain on validation
        for bf in (0.10, 0.20, 0.35):
            b = budget(f, bf); l0 = lam0(f, b)
            def cb(lam):
                m = np.argmax(f["Qh_va"] - lam * f["Ch_va"], axis=1)
                cc = f["C_va"][np.arange(len(m)), m]
                return cc.mean() / b, (cc / b).var()
            u0 = l0 * b
            h = 0.05 * u0 if u0 > 0 else 1e-3
            c_plus, _ = cb((u0 + h) / b); c_minus, _ = cb(max(u0 - h, 0) / b)
            slope = abs(c_plus - c_minus) / (2 * h)
            _, var_rel = cb(l0)
            for eta in (0.005, 0.02, 0.08, 0.25):
                G = eta * slope
                # AR(1) linearisation: du_{t+1} = (1-G) du_t + eta*xi_t, Var(xi)=var_rel -> Var(u)=eta^2 var/(1-(1-G)^2)
                var_u = eta ** 2 * var_rel / max(1 - (1 - G) ** 2, 1e-12)
                gain.append(dict(dataset=ds, domain=dom, bf=bf, eta=eta, u_star=u0, slope=slope, G=G, var_rel_cost=var_rel,
                                 pred_lam_sd_rel=float(np.sqrt(var_u) / max(u0, 1e-12)), settle_steps=float(1 / max(G, 1e-12))))
        # ex-ante cap quantile sweep on the reduced stream grid
        for bf in (0.10, 0.20):
            b = budget(f, bf)
            for sc in ("mixed_uniform", "ood_mid_burst"):
                for sd in (0, 1, 2):
                    st, X = make_stream(f, schedule=sc, seed=sd)
                    for qlev in (0.5, 0.75, 0.9, 0.95, 0.99, 1.0):
                        u = upper_bound_multipliers(f["C_va"], f["Ch_va"], qlev)
                        for calm in ("identity", "ewma_pm"):
                            r = run_ex_ante_cap_router(st.Q_hat, st.C_hat, st.C_true, st.Q_true, b, 0.02, u, calibrator_mode=calm)
                            cap.append(dict(dataset=ds, domain=dom, bf=bf, schedule=sc, seed=sd, quantile=qlev, calibrator=calm, **r))
for name, rows in (("coverage", cov), ("ex_ante_cap_sweep", cap), ("pacer_gain", gain), ("jensen", jen)):
    pd.DataFrame(rows).to_csv(OUT / f"{name}.csv", index=False)
print("done", tm.dt)
