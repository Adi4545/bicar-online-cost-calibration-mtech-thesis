#!/usr/bin/env python3
"""Review fix #5 (2026-12-09): hindsight-admission diagnostic vs deployable ex-ante cap.

Re-runs X5v2 Part B on the same two benchmark families, 15 LODO targets and 3 seeds with the
same split / feature / predictor / eta-tuning code as `run_x5_v2_clean.py`, and adds:

* `bf_label = 0.275_legacy`: the budget the committed X5v2 code actually used for its nominal
  "0.30" (mean of the 0.20 and 0.35 grid budgets) -> reproduces the committed hard-stop CSV;
* exact `bf = 0.15` and `bf = 0.30` (direct linear grid; fixes the 0.30->0.275 discrepancy);
* deployable ex-ante caps (`src/routing/ex_ante_cap.py`) with validation-split upper-bound
  factors at the 95th / 99th percentile and the maximum of realised/predicted cost ratios,
  each with identity and receipt-only EWMA calibration.

Writes CSV + JSON summary to $BICAR_OUT_DIR (default review_fixes_2026-12-09/results/x5_exante).
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUT = Path(os.environ.get("BICAR_OUT_DIR", str(REPO / "review_fixes_2026-12-09" / "results" / "x5_exante")))
OUT.mkdir(parents=True, exist_ok=True)
os.environ["BICAR_OUT_DIR"] = str(OUT)  # keeps the imported legacy module from touching committed results
sys.path.insert(0, str(REPO / "PROJECT_OMEGA_INFINITY" / "05_EXPERIMENTS" / "scripts"))
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.model_selection import StratifiedShuffleSplit  # noqa: E402

from fresh_exp_common import (FAMILIES, build_causal_features, compute_public_tariff_informed_cost,  # noqa: E402
                              fit_predictors_train_only, load_fresh_family)
from run_x4_v2_clean import ALL_DOMAINS, ex_ante_target_budget_grid, tune_eta_pair_on_val  # noqa: E402
from run_x5_v2_clean import BFS, SEEDS, T_LODO, run_hard_stop_router  # noqa: E402
from src.routing.ex_ante_cap import run_ex_ante_cap_router, upper_bound_multipliers  # noqa: E402

QUANTILES = {"q95": 0.95, "q99": 0.99, "max": 1.0}


def main() -> None:
    t0 = time.perf_counter()
    rows = []
    for fam_idx, fam_name in enumerate(FAMILIES.keys()):
        data = load_fresh_family(fam_name)
        prompts, domains, Q_all, C_all = data["prompts"], data["domains"], data["Q"], data["C"]
        in_all, out_all = data["in_tok"], data["out_tok"]
        M = len(data["models"])
        for seed in SEEDS:
            for dom_idx, ood_dom in enumerate(ALL_DOMAINS[fam_name]):
                ood_idx = np.where(domains == ood_dom)[0]
                src_idx = np.where(domains != ood_dom)[0]
                sss = StratifiedShuffleSplit(n_splits=1, test_size=0.25, random_state=seed + dom_idx)
                tr_r, val_r = next(sss.split(np.zeros(len(src_idx)), domains[src_idx]))
                l_tr, l_val = src_idx[tr_r], src_idx[val_r]
                rng_lv = np.random.default_rng(seed * 2000 + dom_idx * 19 + 1)
                rng_lt = np.random.default_rng(seed * 2000 + dom_idx * 19 + 2)
                lv_sub = l_val[rng_lv.permutation(len(l_val))[: min(400, len(l_val))]]
                lt_sub = ood_idx[rng_lt.permutation(len(ood_idx))[:T_LODO]]
                X_ltr, [X_lv, X_lt] = build_causal_features(prompts[l_tr], [prompts[lv_sub], prompts[lt_sub]])
                fit_l = fit_predictors_train_only(
                    X_ltr, [X_lv, X_lt], Q_all[l_tr], C_all[l_tr], out_all[l_tr], in_all[l_tr], domains[l_tr],
                    [domains[lv_sub], domains[lt_sub]], seed=seed + dom_idx,
                    p_in_known=data["p_in"], p_out_known=data["p_out"])
                pv_l, pt_l = fit_l["splits"]
                b_map_val = ex_ante_target_budget_grid(pv_l["C_hat"], BFS)
                b_map_nom = ex_ante_target_budget_grid(pt_l["C_hat"], BFS)
                b_exact = ex_ante_target_budget_grid(pt_l["C_hat"], [0.15, 0.30])
                b_legacy_030 = (b_map_nom[0.20] + b_map_nom[0.35]) / 2.0
                b_0275 = ex_ante_target_budget_grid(pt_l["C_hat"], [0.275])[0.275]
                assert abs(b_legacy_030 - b_0275) <= 1e-12 * max(1.0, abs(b_0275)), "legacy 0.30 is not 0.275"
                budgets = {"0.15": b_exact[0.15], "0.30": b_exact[0.30], "0.275_legacy": b_legacy_030}

                qv = pv_l["Q"]["ExtraTrees"]
                eta_none = tune_eta_pair_on_val(qv, pv_l["C_hat"], C_all[lv_sub], Q_all[lv_sub], X_lv, b_map_val, "identity")
                eta_ewma = tune_eta_pair_on_val(qv, pv_l["C_hat"], C_all[lv_sub], Q_all[lv_sub], X_lv, b_map_val, "ewma_pm")
                c_hat_tr_m = np.tile(np.mean(C_all[l_tr], axis=0), (len(l_tr), 1))
                p99_mult = np.percentile(C_all[l_tr] / np.maximum(c_hat_tr_m, 1e-12), 99.0, axis=0)
                ub = {k: upper_bound_multipliers(C_all[lv_sub], pv_l["C_hat"], q) for k, q in QUANTILES.items()}

                eff_tr = np.mean(Q_all[l_tr], axis=0) / np.maximum(np.mean(C_all[l_tr], axis=0), 1e-12)
                hike_m = np.ones(M)
                hike_m[int(np.argmax(eff_tr))] = 5.0
                c_tar_base = compute_public_tariff_informed_cost(in_all[lt_sub], pt_l["out_tok_hat"], fit_l["p_in_per_1m"][None, :], fit_l["p_out_per_1m"][None, :])
                c_tar_hike = compute_public_tariff_informed_cost(in_all[lt_sub], pt_l["out_tok_hat"], fit_l["p_in_per_1m"][None, :] * hike_m[None, :], fit_l["p_out_per_1m"][None, :] * hike_m[None, :])
                qh, qt = pt_l["Q"]["ExtraTrees"], Q_all[lt_sub]
                base = {"family": fam_name, "cluster_id": f"{fam_name}|{ood_dom}", "domain": ood_dom, "seed": seed}
                for reg, c_true_hs, c_tar_hs in [("LODO_Stationary", C_all[lt_sub], c_tar_base),
                                                 ("ActiveHike5x", C_all[lt_sub] * hike_m[None, :], c_tar_hike)]:
                    for bl, b_t in budgets.items():
                        # legacy hindsight-admission diagnostic (exact committed function)
                        for pol, ch, cm, gm, e in [("Hindsight_None", pt_l["C_hat"], "identity", None, eta_none),
                                                   ("Hindsight_EWMA", pt_l["C_hat"], "ewma_pm", None, eta_ewma),
                                                   ("Hindsight_TrainP99Guard_EWMA", pt_l["C_hat"], "ewma_pm", p99_mult, eta_ewma),
                                                   ("Hindsight_TariffInformed", c_tar_hs, "identity", None, eta_none),
                                                   ("Hindsight_TrueC_ORACLE", c_true_hs, "identity", None, eta_none)]:
                            r = run_hard_stop_router(qh, ch, c_true_hs, qt, b_t, eta=e, calibrator_mode=cm, guard_mult=gm)
                            rows.append({**base, "regime": reg, "bf": bl, "policy": pol, "kind": "hindsight_diagnostic",
                                         "quality": r["hard_stop_quality"], "completion_rate": r["completion_rate"],
                                         "abstain_rate": float("nan"), "budget_ratio": r["budget_ratio"],
                                         "overrun": int(r["budget_ratio"] > 1.0 + 1e-12), "bound_violation_rate": float("nan")})
                        # deployable ex-ante caps
                        for qn, um in ub.items():
                            for cmode, e, tag in [("identity", eta_none, "None"), ("ewma_pm", eta_ewma, "EWMA")]:
                                r = run_ex_ante_cap_router(qh, pt_l["C_hat"], c_true_hs, qt, b_t, eta=e, ub_mult=um, calibrator_mode=cmode)
                                rows.append({**base, "regime": reg, "bf": bl, "policy": f"ExAnteCap_{qn}_{tag}", "kind": "ex_ante_deployable", **{k: r[k] for k in ("quality", "completion_rate", "abstain_rate", "budget_ratio", "overrun", "bound_violation_rate")}})
        print(f"[{fam_name}] done at {time.perf_counter() - t0:.0f}s", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "x5_hardstop_vs_exante.csv", index=False)
    summ = {}
    for (reg, bl, pol), g in df.groupby(["regime", "bf", "policy"]):
        summ.setdefault(reg, {}).setdefault(bl, {})[pol] = {
            "n_traces": int(len(g)),
            "mean_quality_pp": round(float(g["quality"].mean() * 100), 3),
            "mean_completion_pct": round(float(g["completion_rate"].mean() * 100), 2),
            "mean_abstain_pct": None if g["abstain_rate"].isna().all() else round(float(g["abstain_rate"].mean() * 100), 2),
            "overrun_trace_pct": round(float(g["overrun"].mean() * 100), 2),
            "mean_budget_ratio": round(float(g["budget_ratio"].mean()), 4),
            "max_budget_ratio": round(float(g["budget_ratio"].max()), 4),
            "mean_bound_violation_pct": None if g["bound_violation_rate"].isna().all() else round(float(g["bound_violation_rate"].mean() * 100), 3),
        }
    out = {"elapsed_s": round(time.perf_counter() - t0, 1), "n_rows": int(len(df)), "summary": summ}
    (OUT / "x5_hardstop_vs_exante_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=1)[:3000])


if __name__ == "__main__":
    main()
