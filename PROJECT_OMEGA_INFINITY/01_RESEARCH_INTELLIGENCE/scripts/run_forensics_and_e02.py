#!/usr/bin/env python3
"""
Deterministic Phase 0 Forensics & E02/X2 Historical Statistical Reconstruction
Read-only over preserved datasets & archived CSVs; outputs exclusively to PROJECT_OMEGA_INFINITY/01_RESEARCH_INTELLIGENCE/.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path("/Users/adityasharma/Downloads/my mtech thesis/omega_absolute")
OUT_DIR = ROOT / "PROJECT_OMEGA_INFINITY" / "01_RESEARCH_INTELLIGENCE"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def canon_stem(text: object, n: int = 120) -> str:
    s = re.sub(r"\s+", " ", str(text or "").strip().lower())
    return s[:n]


def exact_hash(text: object) -> str:
    return hashlib.sha256(str(text or "").strip().encode("utf-8", errors="ignore")).hexdigest()[:16]


def pareto_frontier(costs: np.ndarray, quals: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    order = np.argsort(costs, kind="mergesort")
    c = np.asarray(costs[order], dtype=np.float64)
    q = np.asarray(quals[order], dtype=np.float64)
    keep = np.isfinite(c) & np.isfinite(q)
    c, q = c[keep], q[keep]
    if len(c) == 0:
        return c, q
    # Collapse duplicate costs keeping highest quality
    uniq_c, idx = np.unique(c, return_index=True)
    if len(uniq_c) < len(c):
        best_q = np.array([np.max(q[c == uc]) for uc in uniq_c], dtype=np.float64)
        c, q = uniq_c, best_q
    q = np.maximum.accumulate(q)
    return c, q


def matched_spend_delta_common(
    costs_a: np.ndarray, quals_a: np.ndarray, costs_b: np.ndarray, quals_b: np.ndarray
) -> Tuple[float, float, float]:
    """Compare policy B minus policy A on strictly common realized spend [max(min_c), min(max_c)]."""
    ca, qa = pareto_frontier(costs_a, quals_a)
    cb, qb = pareto_frontier(costs_b, quals_b)
    if len(ca) < 2 or len(cb) < 2:
        return float("nan"), 0.0, 0.0
    lo = max(float(ca[0]), float(cb[0]))
    hi = min(float(ca[-1]), float(cb[-1]))
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo * (1.0 + 1e-12):
        return float("nan"), 0.0, 0.0
    grid = np.linspace(lo, hi, 201)
    dq = np.interp(grid, cb, qb) - np.interp(grid, ca, qa)
    span_frac = (hi - lo) / max(max(float(ca[-1]), float(cb[-1])) - min(float(ca[0]), float(cb[0])), 1e-15)
    return float(np.mean(dq) * 100.0), float(hi - lo), float(span_frac)


def matched_spend_4way_interaction(
    c_q0_c0: np.ndarray, q_q0_c0: np.ndarray,
    c_q0_c1: np.ndarray, q_q0_c1: np.ndarray,
    c_q1_c0: np.ndarray, q_q1_c0: np.ndarray,
    c_q1_c1: np.ndarray, q_q1_c1: np.ndarray,
) -> Tuple[float, float]:
    """4-policy common-spend interval interaction: (Q1_C1 - Q1_C0) - (Q0_C1 - Q0_C0) in pp."""
    curves = [pareto_frontier(c, q) for c, q in [(c_q0_c0, q_q0_c0), (c_q0_c1, q_q0_c1), (c_q1_c0, q_q1_c0), (c_q1_c1, q_q1_c1)]]
    if any(len(cx) < 2 for cx, _ in curves):
        return float("nan"), 0.0
    lo = max(float(cx[0]) for cx, _ in curves)
    hi = min(float(cx[-1]) for cx, _ in curves)
    if hi <= lo * (1.0 + 1e-12):
        return float("nan"), 0.0
    grid = np.linspace(lo, hi, 201)
    y00, y01, y10, y11 = [np.interp(grid, cx, qx) for cx, qx in curves]
    inter = ((y11 - y10) - (y01 - y00)) * 100.0
    return float(np.mean(inter)), float(hi - lo)


def tost_paired(vals: np.ndarray, bound: float = 0.30) -> Dict[str, float]:
    v = np.asarray(vals, dtype=np.float64)
    v = v[np.isfinite(v)]
    n = len(v)
    if n < 3:
        return {"n": int(n), "mean": float("nan"), "sd": float("nan"), "tost_p": float("nan")}
    m = float(np.mean(v))
    sd = float(np.std(v, ddof=1))
    se = sd / np.sqrt(n)
    if se <= 1e-15:
        return {"n": n, "mean": m, "sd": sd, "tost_p": 0.0 if abs(m) < bound else 1.0}
    t_lo = (m - (-bound)) / se
    t_hi = (bound - m) / se
    p_lo = float(stats.t.sf(t_lo, df=n - 1))
    p_hi = float(stats.t.sf(t_hi, df=n - 1))
    p_two = float(stats.t.sf(abs(m) / se, df=n - 1) * 2.0)
    try:
        _, w_p = stats.wilcoxon(v, zero_method="wilcox")
    except Exception:
        w_p = float("nan")
    rng = np.random.default_rng(20261127)
    boots = [float(np.mean(v[rng.integers(0, n, size=n)])) for _ in range(2000)]
    ci_lo, ci_hi = np.percentile(boots, [2.5, 97.5])
    return {
        "n": int(n),
        "mean_pp": round(m, 4),
        "median_pp": round(float(np.median(v)), 4),
        "sd_pp": round(sd, 4),
        "ci95_lo": round(float(ci_lo), 4),
        "ci95_hi": round(float(ci_hi), 4),
        "wins": int(np.sum(v > 1e-9)),
        "wilcoxon_p": float(w_p),
        "ttest_p": p_two,
        "tost_bound_pp": bound,
        "tost_p": float(max(p_lo, p_hi)),
        "equivalent_at_005": bool(max(p_lo, p_hi) < 0.05),
    }


def compute_parquet_overlap_matrix() -> Dict[str, object]:
    files = [
        ("sprout_o3mini", "data/raw/sprout_o3mini_compact.parquet"),
        ("rb_0shot", "data/raw/routerbench_0shot_compact.parquet"),
        ("rb_5shot", "data/raw/routerbench_5shot_compact.parquet"),
        ("fb_compact", "data/raw/fusionbench_compact.parquet"),
        ("fb_partial", "path_b/data/fusionbench_partial_test_compact.parquet"),
        ("fb_think", "omega_inf_v2/data/fusionbench_think_test_compact.parquet"),
        ("llm_qa", "path_b/data/llmrouter_qa_compact.parquet"),
        ("llm_multihop", "path_b/data/llmrouter_qa_multihop_compact.parquet"),
        ("frontier", "omega_inf_v2/data/llmrouterbench_frontier_compact.parquet"),
        ("winogrande", "omega_inf_v2/data/llmrouterbench_winogrande_compact.parquet"),
        ("r2bench", "omega_inf_v3/data/r2bench_routerarena_compact.parquet"),
        ("xroutebench", "omega_inf_v3/data/xroutebench_memory_ts_compact.parquet"),
        ("autobench_q", "data/raw/autobench_2026_questions.csv"),
    ]
    hashes: Dict[str, set] = {}
    stems: Dict[str, set] = {}
    summary = []
    for name, rel in files:
        p = ROOT / rel
        if rel.endswith(".csv"):
            df = pd.read_csv(p)
            col = "prompt" if "prompt" in df.columns else ("question" if "question" in df.columns else df.columns[1])
        else:
            df = pd.read_parquet(p)
            col = "prompt" if "prompt" in df.columns else ("question" if "question" in df.columns else None)
        vals = df[col].dropna().astype(str).tolist() if col else []
        hs = [exact_hash(v) for v in vals]
        ss = [canon_stem(v, 120) for v in vals]
        hashes[name] = set(hs)
        stems[name] = set(ss)
        summary.append({
            "name": name,
            "path": rel,
            "rows": int(len(df)),
            "unique_hashes": int(len(hashes[name])),
            "dup_hashes_in_file": int(len(vals) - len(hashes[name])),
            "unique_stems120": int(len(stems[name])),
        })
    pairs = []
    names = [x["name"] for x in summary]
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            oh = len(hashes[a] & hashes[b])
            os_ = len(stems[a] & stems[b])
            if oh > 0 or os_ > 0:
                pairs.append({"a": a, "b": b, "exact_hash_overlap": oh, "stem120_overlap": os_})
    return {"files": summary, "nonzero_overlaps": pairs}


def run_e02_and_x2() -> Dict[str, object]:
    out: Dict[str, object] = {}

    # 1. Factorial E02/X2 (factorial_2x3_eval.csv)
    fac = pd.read_csv(ROOT / "omega_inf_v4/results/factorial_2x3_eval.csv")
    # Inspect suites & clusters
    non_tight = fac[fac["is_tight"] == 0].copy()
    non_tight["domain"] = non_tight["ood_domain"].fillna("ID").astype(str)
    non_tight["cluster"] = non_tight["dataset"].astype(str) + "|" + non_tight["domain"].astype(str)
    curve_cols = ["suite", "dataset", "domain", "cluster", "regime", "backbone", "T", "split_seed"]
    # Build per-curve frontiers for each (calibrator, controller)
    pairs_to_test = [
        ("EWMA_vs_None|horizon_sqrt", ("PD-Base", "horizon_sqrt"), ("EWMA-PM", "horizon_sqrt")),
        ("EWMA_vs_None|pd_damped", ("PD-Base", "pd_damped"), ("EWMA-PM", "pd_damped")),
        ("EWMA_vs_None|pd_base", ("PD-Base", "pd_base"), ("EWMA-PM", "pd_base")),
        ("BiCaR_vs_None|horizon_sqrt", ("PD-Base", "horizon_sqrt"), ("BiCaR-Shared", "horizon_sqrt")),
        ("BiCaR_vs_None|pd_damped", ("PD-Base", "pd_damped"), ("BiCaR-Shared", "pd_damped")),
        ("BiCaR_vs_EWMA|horizon_sqrt", ("EWMA-PM", "horizon_sqrt"), ("BiCaR-Shared", "horizon_sqrt")),
        ("horizon_sqrt_vs_pd_base|EWMA-PM", ("EWMA-PM", "pd_base"), ("EWMA-PM", "horizon_sqrt")),
        ("pd_damped_vs_pd_base|EWMA-PM", ("EWMA-PM", "pd_base"), ("EWMA-PM", "pd_damped")),
        ("horizon_sqrt_vs_pd_fixed_tuned|EWMA-PM", ("EWMA-PM", "pd_fixed_tuned"), ("EWMA-PM", "horizon_sqrt")),
    ]
    curve_records = []
    for key_vals, grp in non_tight.groupby(curve_cols, sort=False):
        meta = dict(zip(curve_cols, key_vals))
        by_pol = {}
        for (cal, ctrl), sub in grp.groupby(["calibrator", "controller"]):
            by_pol[(cal, ctrl)] = (sub["mean_cost"].to_numpy(float), sub["mean_quality"].to_numpy(float))
        for cname, p_a, p_b in pairs_to_test:
            if p_a in by_pol and p_b in by_pol:
                dq, span, span_frac = matched_spend_delta_common(by_pol[p_a][0], by_pol[p_a][1], by_pol[p_b][0], by_pol[p_b][1])
                curve_records.append({**meta, "contrast": cname, "dq_pp": dq, "span": span, "span_frac": span_frac})
    cdf = pd.DataFrame(curve_records)

    fac_stats = {}
    for cname, g in cdf.groupby("contrast"):
        cl = g.groupby("cluster")["dq_pp"].mean().dropna()
        fam = g.groupby("dataset")["dq_pp"].mean().dropna()
        t_cl = tost_paired(cl.to_numpy(), bound=0.30)
        # Leave-one-family-out range on cluster mean
        lofo = [round(float(g[g["dataset"] != ds].groupby("cluster")["dq_pp"].mean().mean()), 4) for ds in g["dataset"].unique()]
        fac_stats[cname] = {
            "n_curves_total": int(len(g)),
            "n_curves_finite": int(g["dq_pp"].notna().sum()),
            "curve_mean_pp": round(float(g["dq_pp"].mean()), 4),
            "cluster_stats": t_cl,
            "family_means_pp": {k: round(float(v), 4) for k, v in fam.items()},
            "lofo_cluster_mean_range": [min(lofo), max(lofo)] if lofo else [],
        }
    out["factorial_e02_x2"] = fac_stats

    # 2. Causal bottleneck (causal_bottleneck_v4.csv)
    cau = pd.read_csv(ROOT / "omega_inf_v4/results/causal_bottleneck_v4.csv")
    cau["domain"] = cau["fold"].astype(str)
    cau["cluster"] = cau["dataset"].astype(str) + "|" + cau["domain"].astype(str)
    cau_cols = ["dataset", "domain", "cluster", "regime", "is_lodo", "has_shock", "T", "backbone"]
    cau_pairs = [
        ("BestTrainQ_vs_OldQ|EWMA+horizon_sqrt", "EWMA_OldQ_HorizonCtrl", "EWMA_BestTrainQ_TunedCtrl"),
        ("EWMA_vs_OldPredC|OldQ+HorizonCtrl", "OldPredC_OldQ_HorizonCtrl", "EWMA_OldQ_HorizonCtrl"),
        ("EWMA_vs_OldPredC|BestTrainQ+TunedCtrl", "OldPredC_BestTrainQ_TunedCtrl", "EWMA_BestTrainQ_TunedCtrl"),
        ("EWMA_vs_OldPredC|OldQ+DampedCtrl", "OldPredC_OldQ_DampedCtrl", "EWMA_OldQ_DampedCtrl"),
        ("HorizonCtrl_vs_OldCtrl|EWMA+OldQ", "EWMA_OldQ_OldCtrl", "EWMA_OldQ_HorizonCtrl"),
        ("DampedCtrl_vs_OldCtrl|EWMA+OldQ", "EWMA_OldQ_OldCtrl", "EWMA_OldQ_DampedCtrl"),
        ("Fixed002_vs_OldCtrl|EWMA+OldQ", "EWMA_OldQ_OldCtrl", "EWMA_OldQ_Fixed002Ctrl"),
        ("TrueC_vs_OldC|BestTrainQ+TunedCtrl", "EWMA_BestTrainQ_TunedCtrl", "TrueC_BestTrainQ_TunedCtrl"),
        ("TrueC_vs_OldC|OldQ+HorizonCtrl", "EWMA_OldQ_HorizonCtrl", "TrueC_OldQ_TunedCtrl"),
    ]
    cau_recs = []
    inter_recs = []
    for kv, grp in cau.groupby(cau_cols, sort=False):
        meta = dict(zip(cau_cols, kv))
        by_m = {m: (sub["mean_cost"].to_numpy(float), sub["mean_quality"].to_numpy(float)) for m, sub in grp.groupby("method")}
        for cname, ma, mb in cau_pairs:
            if ma in by_m and mb in by_m:
                dq, span, span_frac = matched_spend_delta_common(by_m[ma][0], by_m[ma][1], by_m[mb][0], by_m[mb][1])
                cau_recs.append({**meta, "contrast": cname, "dq_pp": dq, "span_frac": span_frac})
        # 4-way common-spend interaction (Quality x EWMA under HorizonCtrl/TunedCtrl)
        req4 = ["OldPredC_OldQ_HorizonCtrl", "EWMA_OldQ_HorizonCtrl", "OldPredC_BestTrainQ_TunedCtrl", "EWMA_BestTrainQ_TunedCtrl"]
        if all(r in by_m for r in req4):
            dq4, w4 = matched_spend_4way_interaction(*by_m[req4[0]], *by_m[req4[1]], *by_m[req4[2]], *by_m[req4[3]])
            inter_recs.append({**meta, "inter_4way_pp": dq4, "width": w4})

    cau_df = pd.DataFrame(cau_recs)
    idf = pd.DataFrame(inter_recs)
    cau_summary = {}
    for cname, g in cau_df.groupby("contrast"):
        cl = g.groupby("cluster")["dq_pp"].mean().dropna()
        fam = g.groupby("dataset")["dq_pp"].mean().dropna()
        cau_summary[cname] = {
            "n_curves_total": int(len(g)),
            "n_curves_unscored": int(g["dq_pp"].isna().sum()),
            "curve_mean_pp": round(float(g["dq_pp"].mean()), 4),
            "cluster_stats": tost_paired(cl.to_numpy(), bound=0.30),
            "family_means_pp": {k: round(float(v), 4) for k, v in fam.items()},
        }
    inter_summary = {
        "all": tost_paired(idf["inter_4way_pp"].dropna().to_numpy(), bound=0.30),
        "all_curve_wins": int((idf["inter_4way_pp"] > 1e-9).sum()),
        "all_n_finite": int(idf["inter_4way_pp"].notna().sum()),
        "all_by_family": {k: round(float(v), 4) for k, v in idf.groupby("dataset")["inter_4way_pp"].mean().items()},
        "lodo_5x_only": tost_paired(idf[(idf["is_lodo"] == 1) & (idf["has_shock"] == 1)]["inter_4way_pp"].dropna().to_numpy(), bound=0.30),
        "lodo_5x_wins": int((idf[(idf["is_lodo"] == 1) & (idf["has_shock"] == 1)]["inter_4way_pp"] > 1e-9).sum()),
    }
    out["causal_e02_x2"] = cau_summary
    out["causal_4way_interaction"] = inter_summary

    # 3. Quality tournament vs Domain-Mean / Global-Mean / Ridge + Frontier ARC-AGI + PairInv correlations
    qt = pd.read_csv(ROOT / "omega_inf_v4/results/quality_tournament_eval.csv")
    qt_none = qt[qt["calibrator"] == "none"].copy()
    qt["domain"] = qt["ood_domain"].fillna("ID").astype(str)
    qt_none["domain"] = qt_none["ood_domain"].fillna("ID").astype(str)
    qt_none["cluster"] = qt_none["dataset"].astype(str) + "|" + qt_none["domain"].astype(str)
    q_cols = ["dataset", "domain", "cluster", "regime", "is_ood"]
    q_recs = []
    for kv, grp in qt_none.groupby(q_cols, sort=False):
        meta = dict(zip(q_cols, kv))
        by_p = {p: (sub["mean_cost"].to_numpy(float), sub["mean_quality"].to_numpy(float)) for p, sub in grp.groupby("predictor")}
        for base in ["Ridge-Dense", "Domain-Mean", "Global-Mean"]:
            if base in by_p and "ExtraTreesRegressor" in by_p:
                dq, span, _ = matched_spend_delta_common(by_p[base][0], by_p[base][1], by_p["ExtraTreesRegressor"][0], by_p["ExtraTreesRegressor"][1])
                q_recs.append({**meta, "base": base, "dq_et_vs_base_pp": dq})
        if "Ridge-Dense" in by_p and "Global-Mean" in by_p:
            dq_g, _, _ = matched_spend_delta_common(by_p["Ridge-Dense"][0], by_p["Ridge-Dense"][1], by_p["Global-Mean"][0], by_p["Global-Mean"][1])
            q_recs.append({**meta, "base": "GlobalMean_vs_Ridge", "dq_et_vs_base_pp": dq_g})
    qdf = pd.DataFrame(q_recs)
    qt_summary = {}
    for base, g in qdf.groupby("base"):
        top2 = g.sort_values("dq_et_vs_base_pp", ascending=False).head(2)[["dataset", "domain", "dq_et_vs_base_pp"]].to_dict("records")
        qt_summary[base] = {
            "n_total": int(len(g)),
            "n_finite": int(g["dq_et_vs_base_pp"].notna().sum()),
            "mean_pp": round(float(g["dq_et_vs_base_pp"].mean()), 4),
            "wins": int((g["dq_et_vs_base_pp"] > 1e-9).sum()),
            "top2": top2,
            "mean_excl_top2_pp": round(float(g.sort_values("dq_et_vs_base_pp", ascending=False).iloc[2:]["dq_et_vs_base_pp"].mean()), 4),
        }
    # Pair inversion correlations on bf=0.20 slice of uncalibrated predictors
    s20 = qt_none[np.isclose(qt_none["budget_frac"], 0.20)].dropna(subset=["pair_inv_rate", "pareto_dq_pp_vs_ridge"])
    r_pool = float(stats.pearsonr(s20["pair_inv_rate"], s20["pareto_dq_pp_vs_ridge"])[0])
    dm_x = s20["pair_inv_rate"] - s20.groupby(["dataset", "domain", "regime"])["pair_inv_rate"].transform("mean")
    dm_y = s20["pareto_dq_pp_vs_ridge"] - s20.groupby(["dataset", "domain", "regime"])["pareto_dq_pp_vs_ridge"].transform("mean")
    r_dm = float(stats.pearsonr(dm_x, dm_y)[0])
    # Calibration deltas vs none on matched predictor+curve
    cal_deltas = {}
    cal_recs = []
    for kv, grp in qt.groupby(["dataset", "domain", "regime", "predictor"], sort=False):
        by_c = {c: (sub["mean_cost"].to_numpy(float), sub["mean_quality"].to_numpy(float)) for c, sub in grp.groupby("calibrator")}
        if "none" in by_c:
            for c, (cc, qc) in by_c.items():
                if c != "none":
                    dq_c, _, _ = matched_spend_delta_common(by_c["none"][0], by_c["none"][1], cc, qc)
                    cal_recs.append({"calibrator": c, "dq_pp": dq_c})
    cal_df = pd.DataFrame(cal_recs)
    cal_deltas = {c: round(float(g["dq_pp"].dropna().mean()), 4) for c, g in cal_df.groupby("calibrator")} if len(cal_df) else {}
    out["quality_tournament_e02"] = {
        "comparisons": qt_summary,
        "pair_inv_corr_uncal_pooled": round(r_pool, 4),
        "pair_inv_corr_uncal_demeaned": round(r_dm, 4),
        "cal_delta_vs_none": cal_deltas,
    }
    return out


def main() -> None:
    overlap = compute_parquet_overlap_matrix()
    e02_x2 = run_e02_and_x2()
    payload = {"overlap_matrix": overlap, "e02_x2": e02_x2}
    with open(OUT_DIR / "forensics_e02_x2_summary.json", "w") as f:
        json.dump(payload, f, indent=2)
    print("WROTE:", OUT_DIR / "forensics_e02_x2_summary.json")
    print("=== NONZERO PARQUET OVERLAPS ===")
    for p in overlap["nonzero_overlaps"]:
        print(" ", p)
    print("=== FACTORIAL E02/X2 CLUSTERS ===")
    for k, v in e02_x2["factorial_e02_x2"].items():
        cs = v["cluster_stats"]
        print(f"  {k}: curve={v['curve_mean_pp']} cl_n={cs['n']} cl_mean={cs['mean_pp']} CI=[{cs['ci95_lo']},{cs['ci95_hi']}] wins={cs['wins']} w_p={cs['wilcoxon_p']:.4g} tost_p={cs['tost_p']:.4g} fam={v['family_means_pp']}")
    print("=== CAUSAL 4-WAY INTERACTION ===")
    print(" ", e02_x2["causal_4way_interaction"])
    print("=== QUALITY TOURNAMENT E02 ===")
    print(" ", json.dumps(e02_x2["quality_tournament_e02"], indent=2))


if __name__ == "__main__":
    main()
