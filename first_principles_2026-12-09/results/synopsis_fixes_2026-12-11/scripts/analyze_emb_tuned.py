"""Analysis for emb_ridge_tuned routing. Fold = cluster (10). Raw = mean over bf x seed of quality.
Matched-spend = gamma-audit recipe (exp_gamma_audit_analyze.curve_delta): per (fold, seed, regime) interpolate the 3-budget
quality-vs-realised-spend curves on their common spend interval (50 points), average, then mean over seeds.
CI = 5000 bootstrap resamples over folds (rng seed 0), as emb_analyze.py."""
import glob, numpy as np, pandas as pd
from pathlib import Path
O = Path(__file__).resolve().parents[1] / "emb_ridge_tuned"
R = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(O / "route_*.csv")))]); R.to_csv(O / "routing_runs_all.csv", index=False)
rng = np.random.default_rng(0)
ci = lambda x: np.percentile([rng.choice(x, len(x)).mean() for _ in range(5000)], [2.5, 97.5])
def cd(a, b):
    a = a.sort_values("spend"); b = b.sort_values("spend")
    lo, hi = max(a.spend.min(), b.spend.min()), min(a.spend.max(), b.spend.max())
    if hi <= lo: return np.nan
    x = np.linspace(lo, hi, 50); return float(np.mean(np.interp(x, a.spend, a.quality) - np.interp(x, b.spend, b.quality)))
K = ["dataset", "domain"]
raw = R.groupby(["variant", "regime", "method"] + K).agg(quality=("quality", "mean"), br=("br", "mean")).reset_index()
tab = raw.groupby(["regime", "variant", "method"])[["quality", "br"]].mean().reset_index(); tab["quality_pct"] = tab.quality * 100
tab.to_csv(O / "routing_table.csv", index=False)
rows = []
def contrast(reg, label, va, ma, vb, mb):
    g = raw[raw.regime == reg].set_index(K)
    d = ((g[(g.variant == va) & (g.method == ma)].quality - g[(g.variant == vb) & (g.method == mb)].quality) * 100).values
    ms = []
    for (dom), gg in R[R.regime == reg].groupby("domain"):
        ms.append(np.nanmean([cd(gg[(gg.variant == va) & (gg.method == ma) & (gg.seed == s)], gg[(gg.variant == vb) & (gg.method == mb) & (gg.seed == s)]) for s in (0, 1, 2)]) * 100)
    ms = np.array(ms); lo, hi = ci(d); mlo, mhi = ci(ms[~np.isnan(ms)])
    rows.append(dict(regime=reg, comparison=label, raw_mean_pp=d.mean(), raw_ci_lo=lo, raw_ci_hi=hi, raw_folds_pos=int((d > 0).sum()),
                     matched_mean_pp=np.nanmean(ms), matched_ci_lo=mlo, matched_ci_hi=mhi, matched_folds_pos=int((ms > 0).sum()), n_folds=len(d)))
for reg in ("stationary", "tariff_shift"):
    for m in ("PD", "EWMA-PM", "Shared", "Hier"):
        contrast(reg, f"[{m}] emb_ridge_tuned - emb_ridge(a=10)", "emb_ridge_tuned", m, "emb_ridge", m)
        contrast(reg, f"[{m}] emb_ridge_tuned - tfidf_ridge", "emb_ridge_tuned", m, "tfidf_ridge", m)
    for v in ("tfidf_ridge", "emb_ridge", "emb_ridge_tuned"):
        for a, b in (("EWMA-PM", "PD"), ("Shared", "PD"), ("Hier", "PD"), ("Hier", "EWMA-PM"), ("Hier", "Shared")):
            contrast(reg, f"[{v}] {a} - {b}", v, a, v, b)
D = pd.DataFrame(rows); D.to_csv(O / "routing_deltas.csv", index=False)
al = R.groupby("domain")[["alpha_oldgrid"]].first().join(R[R.variant == "emb_ridge_tuned"].groupby("domain").alpha.first())
al.to_csv(O / "chosen_alphas.csv")
# parity check vs committed emb_check rows (different env: committed = py3.13/sklearn1.9.1)
C = pd.read_csv(Path(__file__).resolve().parents[2] / "embeddings_check/routing_runs.csv")
C = C[C.variant.isin(["tfidf_ridge", "emb_ridge"]) & C.method.isin(["PD", "EWMA-PM", "Hier"])]
M = R.merge(C, on=["variant", "dataset", "domain", "regime", "bf", "seed", "method"], suffixes=("", "_c"))
par = dict(n=len(M), max_abs_quality_diff=float((M.quality - M.quality_c).abs().max()), n_identical=int(((M.quality - M.quality_c).abs() < 1e-12).sum()))
pd.set_option("display.width", 250, "display.float_format", lambda x: f"{x:.3f}")
print(al.to_string()); print(tab.pivot_table(index=["regime", "variant"], columns="method", values="quality_pct").to_string())
print(tab.pivot_table(index=["regime", "variant"], columns="method", values="br").to_string()); print(D.to_string(index=False)); print("parity_vs_committed", par)
open(O / "parity_vs_committed.txt", "w").write(str(par) + "\n")
