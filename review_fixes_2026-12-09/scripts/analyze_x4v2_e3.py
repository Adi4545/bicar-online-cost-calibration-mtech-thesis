#!/usr/bin/env python3
"""Review fixes #2/#3 (2026-12-09): cluster-level E3 (EWMA-PM vs None) re-analysis of X4v2 curves.

Uses the repository's own matched-spend estimator (`common_interval_multi_contrast`) and
cluster-level inference (`cluster_and_family_inference`: one value per held-out domain = mean over
supported seeds; t-based TOST, Wilcoxon, sign test, 2000-draw bootstrap, leave-one-family-out),
exactly as `run_x4_v2_clean.py` does, and adds:
  * TOST at +-0.20, +-0.25 and +-0.30 pp;
  * the same contrast with `kandk` excluded;
  * leave-one-domain-out sensitivity (mean after dropping each domain);
  * per-family means / medians.
Usage: analyze_x4v2_e3.py CURVES_CSV OUT_JSON
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "PROJECT_OMEGA_INFINITY" / "02_SCIENTIFIC_REPAIRS" / "src"))
from stats_repaired import cluster_and_family_inference, common_interval_multi_contrast  # noqa: E402

TREAT, CTRL = "ExtraTrees|ValTuned|EWMA-PM", "ExtraTrees|ValTuned|None"


def cluster_values(sdf: pd.DataFrame, treat: str = TREAT, ctrl: str = CTRL):
    by_c, n_cells = {}, 0
    for (cid, sd), g in sdf.groupby(["cluster_id", "seed"]):
        g1, g0 = g[g["policy"] == treat], g[g["policy"] == ctrl]
        if len(g1) < 2 or len(g0) < 2:
            continue
        ci = common_interval_multi_contrast({"1": (g1["mean_cost"].to_numpy(float), g1["mean_quality"].to_numpy(float)),
                                             "0": (g0["mean_cost"].to_numpy(float), g0["mean_quality"].to_numpy(float))})
        if ci["supported"]:
            n_cells += 1
            by_c.setdefault(cid, []).append((ci["means_pp"]["1"] - ci["means_pp"]["0"], g["family"].iloc[0]))
    vals = {c: float(np.mean([x[0] for x in v])) for c, v in by_c.items()}
    fams = {c: v[0][1] for c, v in by_c.items()}
    return vals, fams, n_cells


def infer(vals: dict, fams: dict) -> dict:
    keys = sorted(vals)
    v = np.array([vals[k] for k in keys])
    f = [fams[k] for k in keys]
    out = cluster_and_family_inference(v, f, tost_margin=0.25, seed=20261127)
    out["tost_p_020"] = cluster_and_family_inference(v, f, tost_margin=0.20, seed=20261127)["tost_p"]
    out["tost_p_030"] = cluster_and_family_inference(v, f, tost_margin=0.30, seed=20261127)["tost_p"]
    out["equivalent_at_030"] = bool(out["tost_p_030"] < 0.05)
    out["family_medians_pp"] = {fam: round(float(np.median([vals[k] for k in keys if fams[k] == fam])), 4) for fam in sorted(set(f))}
    out["family_n"] = {fam: int(sum(1 for k in keys if fams[k] == fam)) for fam in sorted(set(f))}
    return out


def main(curves: str, out_json: str) -> None:
    cdf = pd.read_csv(curves)
    res = {"input": curves, "contrast": f"{TREAT} minus {CTRL} (pp, matched realised spend)", "regimes": {}}
    for reg in ["ID_Stationary", "LODO_Stationary", "ID_TariffShift", "LODO_TariffShift"]:
        sdf = cdf[cdf["regime"] == reg]
        vals, fams, n_cells = cluster_values(sdf)
        r = {"supported_cells": n_cells, "all": infer(vals, fams),
             "per_domain_pp": {k: round(v, 4) for k, v in sorted(vals.items(), key=lambda kv: -kv[1])}}
        no_k = {k: v for k, v in vals.items() if not k.endswith("|kandk")}
        if len(no_k) < len(vals):
            r["excluding_kandk"] = infer(no_k, {k: fams[k] for k in no_k})
        lodo = {}
        for k in sorted(vals):
            rest = [vals[j] for j in vals if j != k]
            lodo[k.split("|")[1]] = round(float(np.mean(rest)), 4)
        r["leave_one_domain_out_mean_pp"] = lodo
        r["leave_one_domain_out_range_pp"] = [min(lodo.values()), max(lodo.values())]
        r["most_influential_domain"] = min(lodo, key=lambda d: lodo[d]) if r["all"]["mean_pp"] > 0 else max(lodo, key=lambda d: lodo[d])
        res["regimes"][reg] = r
    Path(out_json).write_text(json.dumps(res, indent=2), encoding="utf-8")
    for reg, r in res["regimes"].items():
        a = r["all"]
        line = (f"{reg:17s} n={a['n_clusters']:2d} mean={a['mean_pp']:+.4f} median={a['median_pp']:+.4f} wins={a['wins']} "
                f"ci95={a['ci95']} tost25={a['tost_p']:.4f} tost30={a['tost_p_030']:.4f} fam={a['family_means_pp']}")
        if "excluding_kandk" in r:
            e = r["excluding_kandk"]
            line += f" | no-kandk n={e['n_clusters']} mean={e['mean_pp']:+.4f} median={e['median_pp']:+.4f} wins={e['wins']} fam={e['family_means_pp']}"
        print(line)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
