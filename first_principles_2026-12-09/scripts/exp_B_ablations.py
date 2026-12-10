"""Part C.2: component ablations compared at MATCHED SPEND.
Grid: 10 LODO domains x bf{.05,.10,.15,.20,.275,.35,.50} x 3 schedules x seeds{0,1,2}.
For every (domain, schedule, seed) cell each method traces a quality-vs-realised-spend curve over
the 7 budgets; curves are compared on the common realised-spend interval (stats_repaired)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "PROJECT_OMEGA_INFINITY" / "02_SCIENTIFIC_REPAIRS" / "src"))
import numpy as np, pandas as pd
from fp_common import *
import fp_bicar
from lp_oracle_repaired import solve_fractional_lp_exact

BFS = (0.05, 0.10, 0.15, 0.20, 0.275, 0.35, 0.50)


def H(st, X, f, b, l0, **kw):
    knobs = kw.pop("knobs", None)
    return fp_bicar.run(st, X, b, f["c0"], f["prior_c"], l0, knobs=knobs, **kw)


def CB(st, X, f, b, l0, **kw):
    return run_calibration_baseline(st, b, f["c0"], f["prior_c"], l0, **kw)


METHODS = {
    "PD-Base": lambda st, X, f, b, l0: H(st, X, f, b, l0, mode="none"),
    "Static-lambda0": lambda st, X, f, b, l0: H(st, X, f, b, l0, mode="none", eta=0.0),
    "RunAvg-PM": lambda st, X, f, b, l0: CB(st, X, f, b, l0, mode="running_avg_pm"),
    "EWMA-PM": lambda st, X, f, b, l0: CB(st, X, f, b, l0, mode="ewma_pm"),
    "BiCaR-Shared": lambda st, X, f, b, l0: H(st, X, f, b, l0, mode="shared"),
    "BiCaR-PerModel": lambda st, X, f, b, l0: H(st, X, f, b, l0, mode="per_model"),
    "BiCaR-Hier": lambda st, X, f, b, l0: H(st, X, f, b, l0, mode="hier"),
    "BiCaR-Hier-InterceptOnly": lambda st, X, f, b, l0: H(st, X, f, b, l0, mode="hier", pm_cols=()),
    "BiCaR-Hier-Clip": lambda st, X, f, b, l0: CB(st, X, f, b, l0, mode="bicar_hier_clipped", X_ctx=X),
    "Unbounded-RLS": lambda st, X, f, b, l0: H(st, X, f, b, l0, mode="unbounded_rls"),
    "BiCaR-Hier-NoCap": lambda st, X, f, b, l0: H(st, X, f, b, l0, mode="hier", enforce_hard_cap=False),
    "PD-Base-NoCap": lambda st, X, f, b, l0: H(st, X, f, b, l0, mode="none", enforce_hard_cap=False),
    "EMA-pacer": lambda st, X, f, b, l0: H(st, X, f, b, l0, mode="none", pacer="ema", eta=0.05),
    "BiCaR-Hier+EMA": lambda st, X, f, b, l0: H(st, X, f, b, l0, mode="hier", pacer="ema", eta=0.05),
    "Pathwise": lambda st, X, f, b, l0: H(st, X, f, b, l0, mode="none", pacer="pathwise"),
    "BiCaR-Hier+Pathwise": lambda st, X, f, b, l0: H(st, X, f, b, l0, mode="hier", pacer="pathwise"),
    "TrueC-PD (leaky oracle)": lambda st, X, f, b, l0: run_method("TrueC", st, X, f, b, l0),
}

if __name__ == "__main__":
    out = RES / "ablations_streams.csv"
    rows = []
    with Timer("ablations_matched_spend") as tm:
        for meta, f, st, X, b, l0 in stream_grid(bfs=BFS):
            for name, fn in METHODS.items():
                r = fn(st, X, f, b, l0)
                rows.append(dict(meta, method=name, quality=r["mean_quality"], mean_cost=r["mean_cost"], br=r["budget_ratio"],
                                 id_q=r.get("id_quality", np.nan), ood_q=r.get("ood_quality", np.nan),
                                 fb=r.get("hard_cap_fallback_rate", np.nan), mae_cal=r.get("log_cost_mae_cal_post_warmup", np.nan),
                                 mae_raw=r.get("log_cost_mae_raw_post_warmup", np.nan), target_b=b))
            lp = solve_fractional_lp_exact(st.Q_true, st.C_true, b)
            rows.append(dict(meta, method="LP-oracle (clairvoyant)", quality=lp["mean_quality"], mean_cost=lp["mean_cost"],
                             br=lp["budget_ratio"], target_b=b))
    pd.DataFrame(rows).to_csv(out, index=False)
    print("done", tm.dt)
