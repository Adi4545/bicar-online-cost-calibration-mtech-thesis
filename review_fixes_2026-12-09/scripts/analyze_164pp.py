#!/usr/bin/env python3
"""Review fix #1 (2026-12-09): where does the "+1.64 pp" BiCaR-Shared-over-EWMA-PM gap come from?

(a) Suite 5 (Pareto) CSV: per scenario, mean over the 7 budgets x 5 seeds of
    BiCaR-Shared - EWMA-PM (and BiCaR-Hier-Clip - EWMA-PM, each vs PD-Base).  The "+1.64 pp" is the
    RB_MBPP_mixed row: ONE held-out domain (MBPP), ONE split seed (101), Ridge backbone.
(b) Suite 1 (multi-split LODO) CSV: the same contrast per held-out domain (mean over 3 split seeds x
    3 stream seeds x budgets x schedules), with pooled mean, median, wins and exact Wilcoxon p
    across domains (domain = cluster), per dataset x backbone.
Usage: analyze_164pp.py S5_CSV S1_CSV OUT_JSON
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy import stats


def s5(path):
    d = pd.read_csv(path)
    g = d.groupby(["scenario", "method"]).mean_quality.mean().unstack() * 100
    out = {}
    for sc in g.index:
        out[sc] = {"Shared_minus_EWMA_pp": round(float(g.loc[sc, "BiCaR-Shared"] - g.loc[sc, "EWMA-PM"]), 3),
                   "HierClip_minus_EWMA_pp": round(float(g.loc[sc, "BiCaR-Hier-Clip"] - g.loc[sc, "EWMA-PM"]), 3),
                   "Shared_minus_PD_pp": round(float(g.loc[sc, "BiCaR-Shared"] - g.loc[sc, "PD-Base"]), 3),
                   "EWMA_minus_PD_pp": round(float(g.loc[sc, "EWMA-PM"] - g.loc[sc, "PD-Base"]), 3)}
    v = np.array([o["Shared_minus_EWMA_pp"] for o in out.values()])
    return {"per_scenario": out, "mean_over_4_scenarios_pp": round(float(v.mean()), 3), "median_over_4_scenarios_pp": round(float(np.median(v)), 3)}


def s1(path):
    d = pd.read_csv(path)
    res = {}
    for (ds, bb), g in d.groupby(["dataset", "backbone"]):
        piv = g.groupby(["ood_domain", "method"]).mean_quality.mean().unstack() * 100
        diff = (piv["BiCaR-Shared"] - piv["EWMA-PM"]).sort_values(ascending=False)
        v = diff.to_numpy()
        w = stats.wilcoxon(v).pvalue if len(v) >= 2 and np.any(v != 0) else float("nan")
        res[f"{ds}|{bb}"] = {"per_domain_Shared_minus_EWMA_pp": {k: round(float(x), 3) for k, x in diff.items()},
                             "n_domains": int(len(v)), "mean_pp": round(float(v.mean()), 3), "median_pp": round(float(np.median(v)), 3),
                             "wins": int((v > 0).sum()), "wilcoxon_p": round(float(w), 4),
                             "mean_without_MBPP_pp": round(float(diff.drop("MBPP", errors="ignore").mean()), 3)}
    allv = []
    for k, r in res.items():
        allv += list(r["per_domain_Shared_minus_EWMA_pp"].values())
    allv = np.array(allv)
    res["pooled_all_dataset_backbone_domain_cells"] = {"n": int(len(allv)), "mean_pp": round(float(allv.mean()), 3), "median_pp": round(float(np.median(allv)), 3), "wins": int((allv > 0).sum())}
    return res


if __name__ == "__main__":
    out = {"suite5": s5(sys.argv[1]), "suite1": s1(sys.argv[2])}
    json.dump(out, open(sys.argv[3], "w"), indent=2)
    print(json.dumps(out, indent=1))
