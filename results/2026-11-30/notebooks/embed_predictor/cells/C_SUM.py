# Cell SUM: summary + pre-registered BGE/E5 verdicts. Seed = unit of replication. Holm on the two primaries.
from scipy import stats as _st
df = pd.read_csv(CURVES)
df = df[df["seed"].isin(TRAIN_SEEDS)]
n_seeds = int(df["seed"].nunique())
print(f"rows={len(df)} seeds={sorted(int(s) for s in df['seed'].unique())} domains={df['dataset'].nunique()} "
      f"scenarios={sorted(df['scenario'].unique())} predictors={sorted(df['predictor'].unique())}")

def tci(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if len(x) < 2:
        return (float(np.mean(x)) if len(x) else float("nan"), float("nan"), float("nan"), float("nan"))
    m, sd = float(np.mean(x)), float(np.std(x, ddof=1))
    h = float(_st.t.ppf(0.975, len(x) - 1) * sd / np.sqrt(len(x)))
    return (m, m - h, m + h, sd)

def p_two_sided(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if len(x) < 2:
        return float("nan")
    sd = float(np.std(x, ddof=1))
    if sd == 0:
        m = float(np.mean(x))
        if m == 0:
            return 1.0
        return 0.0
    t = float(np.mean(x)) / (sd / np.sqrt(len(x)))
    return float(2.0 * (1.0 - _st.t.cdf(abs(t), len(x) - 1)))

def fmt(m, lo, hi, d=2):
    if not (math.isfinite(lo) and math.isfinite(hi)):
        return f"{m:+.{d}f} (single seed; no t-interval)"
    return f"{m:+.{d}f} [{lo:+.{d}f}, {hi:+.{d}f}]"

def msdq(gA, gB):
    A = gA.sort_values("bf"); B = gB.sort_values("bf")
    return common_interval_dq(A["mean_cost"], A["mean_quality_pp"] / 100, B["mean_cost"], B["mean_quality_pp"] / 100)

def declare_secondary(m, lo, hi, sd):
    """MiniLM interval rule, used only for secondary contrasts."""
    if n_seeds < 2 or not (math.isfinite(lo) and math.isfinite(hi) and math.isfinite(sd)):
        return "NOT A RESULT: fewer than 2 seeds, no t-interval."
    if lo > 0 and abs(m) > sd:
        return "GAIN: matched-spend quality CI excludes 0 and |mean| exceeds the seed spread."
    if hi < 0 and abs(m) > sd:
        return "WORSE: matched-spend quality CI is below 0 and |mean| exceeds the seed spread; keep the reference."
    return "NO DETECTABLE GAIN: keep the reference, report the interval."

def declare_primary(m, lo, hi, sd, p_holm):
    if n_seeds < 2 or not (math.isfinite(lo) and math.isfinite(hi) and math.isfinite(sd)):
        return "NOT A RESULT: fewer than 2 seeds, no t-interval."
    raw = bool(math.isfinite(lo) and lo > 0)
    holm_ok = bool(math.isfinite(p_holm) and p_holm < 0.05 and m > 0)
    if holm_ok and raw:
        return "PASS: CI lower bound > 0 and Holm-adjusted two-sided p < 0.05."
    if raw and not holm_ok:
        return "RAW CI PASS, HOLM FAIL: CI lower bound > 0 but the Holm-adjusted p is not < 0.05; do not promote."
    if hi < 0 and abs(m) > sd:
        return "WORSE: matched-spend quality CI is below 0; keep ET100_ref."
    return "NO DETECTABLE GAIN: keep ET100_ref, report the interval."

CHALLENGERS = list(CHALLENGER_PREDS)
REFERENCES = list(REF_PREDS)
POLS = list(POLICIES_FOR)
PRIMARY_PAIRS = [("BGE+TF+ET100", "ET100_ref", "None@tuned"),
                 ("E5+TF+ET100",  "ET100_ref", "None@tuned")]

# verify prereg hash is unchanged
_pr = RESULTS_DIR / "preregistration.json"
_sha_now = hashlib.sha256(_pr.read_bytes()).hexdigest()
_sha_file = (RESULTS_DIR / "preregistration.sha256").read_text().strip()
assert _sha_now == _sha_file == PREREG_SHA, (_sha_now, _sha_file, PREREG_SHA)

out_txt, summary = [], {
    "mode": MODE, "train_seeds": list(TRAIN_SEEDS), "eta_fast": ETA_FAST,
    "preregistration_sha256": PREREG_SHA,
    "split_seed_rule": "707 + zlib.crc32(domain) % 1000",
    "verdict_rule": PROTOCOL["pass_rule"],
    "primary": PRIMARY_PAIRS,
}

spend_rows = []
per_seed = df.groupby(["predictor", "policy", "seed"], as_index=False).agg(
    overrun=("overrun_gt_105", "mean"), mean_ratio=("budget_ratio", "mean"),
    worst=("budget_ratio", "max"), q=("mean_quality_pp", "mean"))
for pred in list(REFERENCES) + list(CHALLENGERS):
    for pol in POLS:
        g = per_seed[(per_seed.predictor == pred) & (per_seed.policy == pol)]
        ov, mr = tci(g.overrun * 100), tci(g.mean_ratio)
        allr = df[(df.predictor == pred) & (df.policy == pol)]
        spend_rows.append({
            "predictor": pred, "policy": pol, "n_seeds": len(g),
            "overrun_pct": ov[0], "overrun_t_lo": ov[1], "overrun_t_hi": ov[2],
            "mean_ratio": mr[0], "mean_ratio_t_lo": mr[1], "mean_ratio_t_hi": mr[2],
            "worst_ratio": float(allr["budget_ratio"].max()) if len(allr) else float("nan"),
            "nominal_q_pp": float(g.q.mean()) if len(g) else float("nan"),
        })
spend_tab = pd.DataFrame(spend_rows)

con_rows, con_seed_rows = [], []
seed_dq_by_key = {}
for ch in CHALLENGERS:
    for ref in REFERENCES:
        for pol in POLS:
            seed_dq, seed_ov, seed_wr = [], [], []
            for seed, gs in df[df.policy == pol].groupby("seed"):
                vals = []
                for _, gd in gs.groupby(["scenario", "dataset"]):
                    v = msdq(gd[gd.predictor == ch], gd[gd.predictor == ref])
                    if v is not None and math.isfinite(v):
                        vals.append(v)
                if vals:
                    seed_dq.append(float(np.mean(vals)))
                a, b = gs[gs.predictor == ch], gs[gs.predictor == ref]
                seed_ov.append(100 * (a.overrun_gt_105.mean() - b.overrun_gt_105.mean()))
                seed_wr.append(float(a.budget_ratio.max() - b.budget_ratio.max()))
                con_seed_rows.append({"challenger": ch, "reference": ref, "policy": pol, "seed": int(seed),
                                      "dq_pp": float(np.mean(vals)) if vals else float("nan"),
                                      "overrun_diff_pp": seed_ov[-1], "worst_ratio_diff": seed_wr[-1]})
            seed_dq_by_key[(ch, ref, pol)] = seed_dq
            m, lo, hi, sd = tci(seed_dq)
            ov = tci(seed_ov)
            rec = {
                "challenger": ch, "reference": ref, "policy": pol, "n_seeds": len(seed_dq),
                "dq_pp": m, "dq_t_lo": lo, "dq_t_hi": hi, "seed_spread_sd": sd,
                "p_two_sided": p_two_sided(seed_dq),
                "abs_mean_gt_seed_spread": bool(math.isfinite(m) and math.isfinite(sd) and abs(m) > sd),
                "ci_excludes_0": bool(math.isfinite(lo) and math.isfinite(hi) and (lo > 0 or hi < 0)),
                "ci_lo_gt_0": bool(math.isfinite(lo) and lo > 0),
                "overrun_diff_pp": ov[0], "overrun_diff_t_lo": ov[1], "overrun_diff_t_hi": ov[2],
            }
            con_rows.append(rec)

# Holm on the two primary contrasts only
prim_idx = []
for i, rec in enumerate(con_rows):
    key = (rec["challenger"], rec["reference"], rec["policy"])
    if key in {(a, b, c) for a, b, c in PRIMARY_PAIRS}:
        prim_idx.append(i)
assert len(prim_idx) == 2, prim_idx
_praw = [con_rows[i]["p_two_sided"] for i in prim_idx]
if all(math.isfinite(p) for p in _praw):
    _padj = list(holm_adjust(_praw))
else:
    _padj = [float("nan")] * len(prim_idx)
for i, p_h in zip(prim_idx, _padj):
    con_rows[i]["p_holm"] = float(p_h)
    rec = con_rows[i]
    con_rows[i]["verdict"] = declare_primary(rec["dq_pp"], rec["dq_t_lo"], rec["dq_t_hi"], rec["seed_spread_sd"], p_h)
    con_rows[i]["is_primary"] = True
for i, rec in enumerate(con_rows):
    if i in prim_idx:
        continue
    rec["p_holm"] = float("nan")
    rec["is_primary"] = False
    rec["verdict"] = declare_secondary(rec["dq_pp"], rec["dq_t_lo"], rec["dq_t_hi"], rec["seed_spread_sd"])

con_tab = pd.DataFrame(con_rows)
prim_tab = con_tab[con_tab.is_primary].copy()

out_txt += ["=" * 100,
            f"BGE / E5 PREDICTOR CHALLENGER (LODO, {n_seeds} seeds, MODE={MODE})",
            "PREREG sha256: " + PREREG_SHA,
            "PASS RULE (pre-registered): primary = BGE+TF+ET100 and E5+TF+ET100, each minus ET100_ref, at None@tuned.",
            "  Seed-level 95% t-interval (same as MiniLM). Raw pass if CI lower bound > 0.",
            "  Holm-Bonferroni on the two two-sided p-values, alpha=0.05.",
            "  PASS only if mean > 0 AND Holm-adjusted p < 0.05. QUICK is not a result.",
            ""]
for _, prim in prim_tab.iterrows():
    out_txt += [f"PRIMARY  {prim.challenger} - {prim.reference}  at {prim.policy}: {prim.verdict}",
                f"  matched-spend dq = {fmt(prim.dq_pp, prim.dq_t_lo, prim.dq_t_hi)} pp; seed spread s = "
                f"{prim.seed_spread_sd if math.isfinite(prim.seed_spread_sd) else float('nan'):.3f}; "
                f"CI lo>0: {prim.ci_lo_gt_0}; two-sided p = {prim.p_two_sided:.4g}; Holm p = {prim.p_holm:.4g}",
                f"  overrun-rate diff (pp) = {fmt(prim.overrun_diff_pp, prim.overrun_diff_t_lo, prim.overrun_diff_t_hi, 1)}"]
out_txt += ["", "Spend / overrun by predictor x policy (pooled over the four scenarios; seed-level means):",
            spend_tab.round(3).to_string(index=False),
            "", "All contrasts (primary first, then secondary; secondary uses the MiniLM interval rule, no Holm):",
            con_tab.round(3).to_string(index=False)]

scen_rows = []
for ch, ref, pol in PRIMARY_PAIRS:
    sub = df[df.policy == pol]
    for sc, gsc in sub.groupby("scenario"):
        vals_per_seed = []
        for seed, gs in gsc.groupby("seed"):
            vals = [msdq(gd[gd.predictor == ch], gd[gd.predictor == ref]) for _, gd in gs.groupby("dataset")]
            vals = [v for v in vals if v is not None and math.isfinite(v)]
            if vals:
                vals_per_seed.append(float(np.mean(vals)))
        m, lo, hi, sd = tci(vals_per_seed)
        scen_rows.append({"challenger": ch, "scenario": sc, "dq_pp": m, "dq_t_lo": lo, "dq_t_hi": hi,
                          "seed_spread_sd": sd, "verdict": declare_secondary(m, lo, hi, sd)})
scen_tab = pd.DataFrame(scen_rows)
out_txt += ["", "Primary contrasts by scenario (descriptive; MiniLM interval wording, not Holm-corrected):",
            scen_tab.round(3).to_string(index=False)]

summary["primary_verdicts"] = prim_tab.to_dict(orient="records")
summary["contrasts"] = con_tab.to_dict(orient="records")
summary["spend"] = spend_tab.to_dict(orient="records")
summary["primary_by_scenario"] = scen_tab.to_dict(orient="records")
if FOLDDIAG.exists():
    fd = pd.read_csv(FOLDDIAG)
    for col in ("BGE_cost_val_r2", "E5_cost_val_r2"):
        if col in fd.columns:
            summary[col + "_mean"] = float(fd[col].mean())
            out_txt += [f"{col} (diagnostic, not used for routing): "
                        f"mean {fd[col].mean():+.3f}  min {fd[col].min():+.3f}  max {fd[col].max():+.3f}"]
    if "et100_ref_matches_raw_TFIDF_ET" in fd.columns:
        out_txt += [f"ET100_ref == raw TFIDF+ET in every fold: {bool(fd['et100_ref_matches_raw_TFIDF_ET'].all())}"]

if QUICK or n_seeds < 2:
    out_txt = ["NOT A RESULT: MODE=QUICK or fewer than 2 seeds. Do not quote these numbers as a finding.", ""] + out_txt

txt = "\n".join(out_txt)
(RESULTS_DIR / "bpr_embed_summary.txt").write_text(txt)
(RESULTS_DIR / "bpr_embed_summary.json").write_text(_json.dumps(summary, indent=2, default=float))
print(txt)

# zip for upload
import zipfile
zip_name = f"embed_predictor_results_{MODE}.zip"
zpath = Path.cwd() / zip_name
with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for f in ("preregistration.json", "preregistration.sha256",
              "bpr_embed_curves.csv", "bpr_embed_summary.txt", "bpr_embed_summary.json",
              "bpr_embed_fold_diag.csv", "bpr_embed_replay_shift_stats.csv"):
        p = RESULTS_DIR / f
        if p.exists():
            zf.write(p, arcname=f)
print("wrote zip:", zpath)

if "google.colab" in sys.modules:
    from google.colab import files
    files.download(str(zpath))
    for f in ("preregistration.json", "bpr_embed_curves.csv", "bpr_embed_summary.txt", "bpr_embed_fold_diag.csv"):
        p = RESULTS_DIR / f
        if p.exists():
            files.download(str(p))
else:
    print("Files are in", RESULTS_DIR.resolve())
print("Upload", zpath.name, "or at least preregistration.json, bpr_embed_curves.csv, bpr_embed_fold_diag.csv, and bpr_embed_summary.txt.")
