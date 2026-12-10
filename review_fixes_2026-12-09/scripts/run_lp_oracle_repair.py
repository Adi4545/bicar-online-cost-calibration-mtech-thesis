#!/usr/bin/env python3
"""Review fix #6 (2026-12-09): recompute the Table 5.1 Offline-LP-Oracle rows.

The legacy oracle (`src/routing/policies.solve_offline_lp_oracle`) returns the 1-D dual value as
"quality" and simply *asserts* `cost = target_b` (so Table 5.1 shows B/b = 1.000 by construction);
it never constructs or checks a primal allocation.  This script rebuilds exactly the same 900 main
LODO streams (SPROUT-o3mini + RouterBench-0shot, 5 domains x 3 budgets x 3 schedules x 10 seeds,
T=1500, pi_ood=0.40, split_seed=101) and for each stream records:

* legacy dual value + its asserted budget ratio;
* the deterministic primal implied by the legacy lambda* (argmax_m Q - lambda* C) and its *measured*
  budget ratio;
* the repaired exact two-stage HiGHS LP (`02_SCIENTIFIC_REPAIRS/src/lp_oracle_repaired.py`) with
  explicit feasibility, measured mean cost and budget ratio;
* PD-Base and TrueC-PD on the same stream (for headroom numbers).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "experiments" / "scripts"))
sys.path.insert(0, str(REPO / "PROJECT_OMEGA_INFINITY" / "02_SCIENTIFIC_REPAIRS" / "src"))
import os
OUT = Path(os.environ.get("LP_OUT_DIR", str(REPO / "review_fixes_2026-12-09" / "results" / "lp_oracle")))
OUT.mkdir(parents=True, exist_ok=True)

from lp_oracle_repaired import solve_fractional_lp_exact  # noqa: E402
from run_main_experiments import make_stream_with_ctx, prepare_lodo_fold  # noqa: E402
from src.data.loaders import load_routerbench, load_sprout_o3mini  # noqa: E402
from src.routing.bicar import run_bicar_policy  # noqa: E402
from src.routing.policies import calibrate_static_lambda, run_online_policy, solve_offline_lp_oracle  # noqa: E402


def main() -> None:
    t0 = time.perf_counter()
    rows = []
    suites = [(load_sprout_o3mini(), ["RAGBench", "MMLU-Pro", "GPQA", "MuSR", "MATH"]),
              (load_routerbench("0shot"), ["MBPP", "Chinese-Eval", "GSM8K", "Enterprise-NLP", "MMLU"])]
    for ds, doms in suites:
        for dom in doms:
            fold = prepare_lodo_fold(ds, dom, split_seed=101)
            pc, c0, s0 = fold["prior_c"], fold["c0"], fold["s0"]
            for bf in [0.10, 0.20, 0.35]:
                b = float(pc[c0] + bf * (pc[s0] - pc[c0]))
                lam0 = calibrate_static_lambda(fold["Qh_va"], fold["Ch_va"], fold["C_va"], b, c0)
                for sched in ["mixed_uniform", "ood_front_burst", "ood_mid_burst"]:
                    for seed in range(10):
                        st, X_ctx = make_stream_with_ctx(fold, T=1500, pi_ood=0.40, schedule=sched, seed=seed)
                        Q, C = st.Q_true, st.C_true
                        legacy = solve_offline_lp_oracle(Q, C, b)
                        lam = legacy["lambda_star"]
                        if np.isinf(lam):
                            arms = np.argmin(C, axis=1)
                        else:
                            arms = np.argmax(Q - lam * C, axis=1)
                        idx = np.arange(len(Q))
                        exact = solve_fractional_lp_exact(Q, C, b)
                        r_pd = run_bicar_policy(st, X_ctx, b, c0, pc, lam0, pacer="pd_base", eta=0.02, mode="none")
                        r_tc = run_online_policy(st, b, c0, s0, fold["prior_q"], pc, lam0, policy_type="pd_base", eta=0.02, use_realized_cost_leakage=True)
                        rows.append({
                            "dataset": ds.name, "ood_domain": dom, "budget_frac": bf, "schedule": sched, "seed": seed,
                            "target_b": b,
                            "legacy_quality": legacy["quality"], "legacy_asserted_br": legacy["cost"] / b,
                            "legacy_lambda": lam,
                            "legacy_primal_quality": float(Q[idx, arms].mean()),
                            "legacy_primal_br": float(C[idx, arms].mean() / b),
                            "exact_feasible": bool(exact["feasible"]), "exact_status": exact["status"],
                            "exact_quality": exact["mean_quality"], "exact_br": exact["budget_ratio"],
                            "pd_quality": r_pd["mean_quality"], "pd_br": r_pd["budget_ratio"],
                            "truec_quality": r_tc["mean_quality"], "truec_br": r_tc["budget_ratio"],
                        })
            print(f"[{ds.name}] {dom} done {time.perf_counter() - t0:.0f}s", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "lp_oracle_main_lodo.csv", index=False)
    summ = {"elapsed_s": round(time.perf_counter() - t0, 1), "n_streams": int(len(df))}
    for name, g in df.groupby("dataset"):
        f = g[g.exact_feasible]
        summ[name] = {
            "n_streams": int(len(g)),
            "exact_feasible": int(g.exact_feasible.sum()), "exact_infeasible": int((~g.exact_feasible).sum()),
            "legacy_mean_quality": round(float(g.legacy_quality.mean()), 4),
            "legacy_mean_asserted_br": round(float(g.legacy_asserted_br.mean()), 4),
            "legacy_primal_mean_br": round(float(g.legacy_primal_br.mean()), 4),
            "legacy_primal_max_br": round(float(g.legacy_primal_br.max()), 4),
            "legacy_primal_n_br_gt_1.00005": int((g.legacy_primal_br > 1.00005).sum()),
            "legacy_primal_n_br_gt_1.05": int((g.legacy_primal_br > 1.05).sum()),
            "exact_mean_quality_feasible": round(float(f.exact_quality.mean()), 4),
            "exact_mean_br_feasible": round(float(f.exact_br.mean()), 4),
            "exact_max_br_feasible": round(float(f.exact_br.max()), 6),
            "max_abs_legacy_minus_exact_quality": round(float((f.legacy_quality - f.exact_quality).abs().max()), 6),
            "pd_mean_quality": round(float(g.pd_quality.mean()), 4),
            "truec_mean_quality": round(float(g.truec_quality.mean()), 4),
            "headroom_exactLP_minus_PD_pp": round(float((f.exact_quality - f.pd_quality).mean() * 100), 2),
            "headroom_TrueC_minus_PD_pp": round(float((g.truec_quality - g.pd_quality).mean() * 100), 3),
        }
    (OUT / "lp_oracle_summary.json").write_text(json.dumps(summ, indent=2), encoding="utf-8")
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
