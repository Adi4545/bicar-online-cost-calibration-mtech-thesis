# ===== ADD-ON CELL: seed confidence intervals + matched-spend comparison =====
# Paste at the END of the notebook, after the routing cell has finished.
# Pure pandas / numpy / scipy. No LLM calls, no training. Safe to re-run.
import os, glob, math, warnings
import numpy as np
import pandas as pd
from scipy import stats
warnings.filterwarnings("ignore")
pd.set_option("display.width", 250, "display.max_columns", 30, "display.max_rows", 400, "display.float_format", lambda v: f"{v:,.3f}")

def _addon_run():
    # ---------- 1. find the raw per-run routing records ----------
    ALIASES = {
        "scenario": ["scenario"],
        "policy":   ["policy"],
        "seed":     ["seed"],
        "bf":       ["bf", "budget_fraction", "budget_frac", "bfrac"],
        "quality":  ["mean_quality_pp", "quality_pp", "mean_quality", "quality"],
        "ratio":    ["budget_ratio", "spend_ratio"],
        "overrun":  ["overrun_gt_105", "overrun", "overrun_rate"],
        "cost":     ["mean_cost", "spend", "realised_spend", "realized_spend"],
        "dataset":  ["dataset", "domain"],
    }
    def _map_cols(df):
        m = {}
        for k, names in ALIASES.items():
            for n in names:
                if n in df.columns:
                    m[k] = n; break
        return m
    def _usable(df):                      # needs at least these to be a routing table
        m = _map_cols(df)
        return all(k in m for k in ("scenario", "policy", "quality", "ratio", "overrun"))

    _src, _raw = None, None
    _g = globals()
    if isinstance(_g.get("r_df"), pd.DataFrame) and _usable(_g["r_df"]):
        _raw, _src = _g["r_df"].copy(), "in-memory DataFrame r_df (Omega 8.5 routing records)"
    if _raw is None:                      # scan every DataFrame in the notebook; prefer the one with the most rows
        _cands = [(k, v) for k, v in list(_g.items()) if isinstance(v, pd.DataFrame) and not k.startswith("_") and _usable(v)]
        if _cands:
            _k, _v = max(_cands, key=lambda kv: (("seed" in _map_cols(kv[1])) + ("bf" in _map_cols(kv[1])), len(kv[1])))
            _raw, _src = _v.copy(), f"in-memory DataFrame '{_k}' (found by scanning globals)"
    if _raw is None:                      # look for a results CSV on disk
        _dirs = []
        if "RESULTS_DIR" in _g: _dirs.append(str(_g["RESULTS_DIR"]))
        _dirs += ["omega_model_search/results", "/content/omega_model_search/results", "/content", "."]
        _files = []
        for _d in _dirs:
            _files += glob.glob(os.path.join(_d, "*curves*.csv")) + glob.glob(os.path.join(_d, "**", "*curves*.csv"), recursive=True)
        for _f in sorted(set(_files), key=os.path.getmtime, reverse=True):
            try:
                _t = pd.read_csv(_f)
            except Exception:
                continue
            if _usable(_t):
                _raw, _src = _t, f"CSV file {_f}"; break

    print("=" * 90)
    if _raw is None:
        print("NO per-run routing records found (no DataFrame/CSV with scenario, policy, budget_ratio, overrun columns).")
        print("Nothing was fabricated. Run the routing cell first (the one that builds route_rows / r_df).")
        return
    M = _map_cols(_raw)
    print("Using:", _src); print("Rows:", len(_raw), "| column mapping:", M)
    if "seed" not in M or "bf" not in M:
        print("\nONLY AGGREGATED numbers exist in this table (no per-seed and/or per-budget-fraction rows).")
        print("I can NOT compute seed CIs or matched-spend from that without making numbers up.")
        print("FIX: in the routing cell, keep one row per (scenario, dataset, seed, budget fraction, policy) with columns")
        print("     seed, bf, mean_quality_pp, mean_cost, budget_ratio, overrun_gt_105, and save it, e.g. r_df.to_csv('curves.csv').")
        print("     Do NOT take the mean over seeds / budgets before saving. Then re-run this cell.")
        return

    df = pd.DataFrame({
        "scenario": _raw[M["scenario"]].astype(str), "policy": _raw[M["policy"]].astype(str),
        "seed": _raw[M["seed"]], "bf": pd.to_numeric(_raw[M["bf"]], errors="coerce"),
        "quality": pd.to_numeric(_raw[M["quality"]], errors="coerce"),
        "ratio": pd.to_numeric(_raw[M["ratio"]], errors="coerce"),
        "overrun": pd.to_numeric(_raw[M["overrun"]], errors="coerce"),
        "dataset": _raw[M["dataset"]].astype(str) if "dataset" in M else "all",
    })
    if "cost" in M:
        df["spend"] = pd.to_numeric(_raw[M["cost"]], errors="coerce"); _spend_name = f"realised spend = column '{M['cost']}'"
    else:
        df["spend"] = df["ratio"] * df["bf"]; _spend_name = "realised spend proxy = budget_ratio x budget_fraction (no cost column)"
    print("Matched-spend x-axis:", _spend_name)
    df = df.dropna(subset=["quality", "ratio", "overrun", "bf", "spend"]).reset_index(drop=True)

    # replicate unit for the CI: seed (after averaging datasets), except leave-one-domain-out where each domain is one replicate
    df["rep"] = df["seed"].astype(str)
    _lodo = df["scenario"].str.contains("LODO", case=False)
    df.loc[_lodo, "rep"] = df.loc[_lodo, "dataset"]
    df["base"] = df["policy"].str.split("|").str[0]
    df["calib"] = df["policy"].apply(lambda s: s.split("|", 1)[1] if "|" in s else "(none)")

    OUT = str(_g["RESULTS_DIR"]) if "RESULTS_DIR" in _g else "omega_model_search/results"
    os.makedirs(OUT, exist_ok=True)

    def ci95(x):
        x = np.asarray(x, float); x = x[np.isfinite(x)]; n = len(x)
        if n == 0: return (np.nan, np.nan, np.nan, np.nan, 0)
        mu = x.mean()
        if n < 2: return (mu, np.nan, np.nan, np.nan, n)
        sd = x.std(ddof=1); h = stats.t.ppf(0.975, n - 1) * sd / math.sqrt(n)
        return (mu, sd, mu - h, mu + h, n)

    # ---------- 2. seed confidence intervals ----------
    # one number per replicate = mean over datasets and budget fractions (same averaging as the printed table)
    per_rep = df.groupby(["scenario", "policy", "rep"], as_index=False).agg(quality=("quality", "mean"), ratio=("ratio", "mean"), overrun=("overrun", "mean"))
    rows = []
    for (sc, pol), g in per_rep.groupby(["scenario", "policy"]):
        r = {"scenario": sc, "policy": pol}
        for col in ("quality", "ratio", "overrun"):
            mu, sd, lo, hi, n = ci95(g[col]); r.update({f"{col}_mean": mu, f"{col}_std": sd, f"{col}_ci_lo": lo, f"{col}_ci_hi": hi})
        r["n_reps"] = len(g); rows.append(r)
    ci_df = pd.DataFrame(rows).sort_values(["scenario", "policy"]).reset_index(drop=True)
    ci_df.to_csv(os.path.join(OUT, "addon_seed_ci.csv"), index=False)
    print("\n" + "=" * 90)
    print("A) MEAN +/- STD AND 95% CI (t-interval) ACROSS REPLICATES   [replicate = seed; for LODO = held-out domain]")
    print("   quality in points (pp); budget_ratio = spend / budget (1.0 = on budget); overrun = share of runs with spend > 1.05 x budget")
    print("   NOTE: with only 3 seeds the t-interval is wide (t = 4.30). That is honest, not a bug.")
    _keep = ci_df["policy"].str.contains(r"\|(?:None|EWMA-PM|ADP-HT|TrueC_ORACLE|DO-VSRC)$", regex=True)
    _show = ci_df[_keep] if _keep.any() else ci_df
    _bases = [b for b in ("BGE+ET", "TFIDF+ET", "ValStacked", "ResPrior-MLP") if _show["policy"].str.startswith(b + "|").any()][:2]
    if _bases: _show = _show[_show["policy"].str.split("|").str[0].isin(_bases)]
    for sc, g in _show.groupby("scenario"):
        print(f"\n--- {sc} ---")
        t = pd.DataFrame({"policy": g["policy"], "n": g["n_reps"],
            "quality": g.apply(lambda r: f"{r.quality_mean:.2f} +/-{r.quality_std:.2f}  [{r.quality_ci_lo:.2f},{r.quality_ci_hi:.2f}]", axis=1),
            "budget_ratio": g.apply(lambda r: f"{r.ratio_mean:.3f} +/-{r.ratio_std:.3f}  [{r.ratio_ci_lo:.3f},{r.ratio_ci_hi:.3f}]", axis=1),
            "overrun": g.apply(lambda r: f"{r.overrun_mean:.3f} +/-{r.overrun_std:.3f}  [{r.overrun_ci_lo:.3f},{r.overrun_ci_hi:.3f}]", axis=1)})
        print(t.to_string(index=False))
    print(f"\n(printed the main policies; full table for ALL policies saved to {OUT}/addon_seed_ci.csv)")

    # ---------- 3. matched-spend comparison ----------
    MIN_OVERLAP = 0.10                    # need >=10% shared spend range, else the pair is skipped
    REF_CANDIDATES = ["BGE+ET|None", "TFIDF+ET|None"]
    def curve(g):                         # quality vs realised spend, sorted by spend, duplicate spends averaged
        c = g.groupby("spend", as_index=False)["quality"].mean().sort_values("spend")
        return c["spend"].to_numpy(float), c["quality"].to_numpy(float)
    def matched_dq(ga, gb, n_grid=50):    # mean quality gap (A - B) over the spend range both curves cover
        xa, ya = curve(ga); xb, yb = curve(gb)
        if len(xa) < 2 or len(xb) < 2: return np.nan, np.nan
        lo, hi = max(xa.min(), xb.min()), min(xa.max(), xb.max())
        full = max(xa.max(), xb.max()) - min(xa.min(), xb.min())
        if not (hi > lo) or full <= 0: return np.nan, 0.0
        grid = np.linspace(lo, hi, n_grid)
        return float(np.mean(np.interp(grid, xa, ya) - np.interp(grid, xb, yb))), float((hi - lo) / full)

    pairs = []                            # (scenario, calibrated policy, baseline policy)
    for sc, gs in df.groupby("scenario"):
        pols = set(gs["policy"])
        ref = next((r for r in REF_CANDIDATES if r in pols), None)
        for p in sorted(pols):
            if p.endswith("|None") or p == ref: continue
            base = p.split("|")[0] if "|" in p else None
            same = f"{base}|None" if base else None
            b = same if same in pols else ref
            if b is not None: pairs.append((sc, p, b))

    rep_rows = []
    for sc, p, b in pairs:
        gs = df[df["scenario"] == sc]
        # level 1: one (dataset, seed) curve pair; level 2: average to replicate
        tmp = []
        for (ds, seed), g in gs.groupby(["dataset", "seed"]):
            ga, gb = g[g["policy"] == p], g[g["policy"] == b]
            if ga.empty or gb.empty: continue
            dq, ov = matched_dq(ga, gb)
            if not (ov >= MIN_OVERLAP): dq = np.nan      # curves share (almost) no spend range -> not comparable, do not guess
            # same-budget-fraction gap, for contrast
            m = ga.merge(gb, on="bf", suffixes=("_a", "_b"))
            tmp.append({"rep": ga["rep"].iloc[0], "dq_matched": dq, "overlap": ov,
                        "dq_samebudget": (m["quality_a"] - m["quality_b"]).mean() if len(m) else np.nan,
                        "d_ratio": (m["ratio_a"] - m["ratio_b"]).mean() if len(m) else np.nan,
                        "d_overrun": (m["overrun_a"] - m["overrun_b"]).mean() if len(m) else np.nan})
        if not tmp: continue
        t = pd.DataFrame(tmp).groupby("rep", as_index=False).mean(numeric_only=True)
        t["scenario"], t["policy"], t["baseline"] = sc, p, b
        rep_rows.append(t)

    if not rep_rows:
        print("\nNo calibrated-vs-None pairs found, so no matched-spend table. Policy names seen:", sorted(df["policy"].unique()))
    else:
        rep_df = pd.concat(rep_rows, ignore_index=True)
        rep_df.to_csv(os.path.join(OUT, "addon_matched_spend_by_rep.csv"), index=False)
        out = []
        for (sc, p, b), g in rep_df.groupby(["scenario", "policy", "baseline"]):
            mu, sd, lo, hi, n = ci95(g["dq_matched"].dropna())
            out.append({"scenario": sc, "policy": p, "vs_baseline": b, "n_reps": n,
                        "dq_matched_pp": mu, "ci_lo": lo, "ci_hi": hi,
                        "reps_better": int((g["dq_matched"] > 0).sum()),
                        "spend_overlap": g["overlap"].mean(),
                        "dq_same_budget_pp": g["dq_samebudget"].mean(), "d_budget_ratio": g["d_ratio"].mean(), "d_overrun": g["d_overrun"].mean()})
        ms = pd.DataFrame(out).sort_values(["scenario", "policy"]).reset_index(drop=True)
        ms["verdict_matched_spend"] = np.where(ms["n_reps"] < 2, "not comparable (no shared spend range / <2 reps)", np.where(ms["ci_lo"] > 0, "better (CI>0)", np.where(ms["ci_hi"] < 0, "worse (CI<0)", "no clear difference")))
        ms.to_csv(os.path.join(OUT, "addon_matched_spend.csv"), index=False)
        print("\n" + "=" * 90)
        print("B) MATCHED-SPEND COMPARISON:  quality(policy) - quality(baseline) at EQUAL realised spend")
        print("   Method: for each (dataset, seed) the quality-vs-spend curve of each policy is built from its budget fractions,")
        print("   both curves are interpolated (np.interp) on 50 spend points inside the spend range they share, and the gap is averaged.")
        print("   Positive = the calibrated policy has higher quality for the same money. CI = 95% t-interval over replicates.")
        print("   dq_same_budget_pp = naive gap at the same budget fraction (this mixes in 'None overspends'); d_budget_ratio / d_overrun likewise.")
        print("   spend_overlap = share of the spend range the two curves share (low = comparison rests on little data).")
        _main = ms["policy"].str.contains(r"\|(?:EWMA-PM|ADP-HT|TrueC_ORACLE|DO-VSRC)$", regex=True)
        _ms_show = ms[_main] if _main.any() else ms
        _ms_show = _ms_show[_ms_show["policy"].str.split("|").str[0] == _ms_show["vs_baseline"].str.split("|").str[0]] if (_ms_show["policy"].str.split("|").str[0] == _ms_show["vs_baseline"].str.split("|").str[0]).any() else _ms_show
        cols = ["policy", "vs_baseline", "n_reps", "dq_matched_pp", "ci_lo", "ci_hi", "reps_better", "spend_overlap", "dq_same_budget_pp", "d_budget_ratio", "d_overrun", "verdict_matched_spend"]
        for sc, g in _ms_show.groupby("scenario"):
            print(f"\n--- {sc} ---"); print(g[cols].to_string(index=False))
        print(f"\n(printed calibrator-vs-same-model-None rows; ALL pairs saved to {OUT}/addon_matched_spend.csv, per-replicate gaps to addon_matched_spend_by_rep.csv)")
        _nc = int((ms["n_reps"] < 2).sum())
        if _nc:
            print(f"\nNOTE: {_nc} of {len(ms)} pairs are 'not comparable'. That happens when a policy spends the SAME amount at every budget fraction")
            print("(its curve is a single point, so there is nothing to interpolate) or when the two curves share no spend range. Nothing was guessed for them.")
        print("\nHOW TO READ: if dq_same_budget_pp is large but dq_matched_pp is ~0 with a CI that includes 0, the calibration gain was")
        print("'None spends more / overruns' rather than 'better quality per dollar' -> that is the matched-spend caveat for the thesis.")
        print("CAVEAT: each curve has only a few budget fractions (linear interpolation between them), and DARS datasets/seeds are not fully independent.")
    print("\nSaved files:", sorted(glob.glob(os.path.join(OUT, "addon_*.csv"))))

_addon_run()
