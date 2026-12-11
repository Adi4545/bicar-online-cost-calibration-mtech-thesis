"""Cross-check: BiCaR-Hier vs EWMA-PM (and both vs PD) for the 5 synopsis predictors on the COMMITTED predictor-benchmark
rows (embeddings_check/routing_runs.csv, Python 3.13 env). Raw = fold mean over bf x seed; matched-spend = gamma-audit
curve recipe on realised spend = br x b (b from fp_common.budget, identical priors), per (fold, seed), mean over seeds."""
import numpy as np, pandas as pd
from pathlib import Path
H = Path(__file__).resolve().parents[1]
C = pd.read_csv(H.parent / "embeddings_check/routing_runs.csv")
B = pd.read_csv(H / "emb_ridge_tuned/routing_runs_all.csv")[["domain", "bf", "b"]].drop_duplicates()
C = C.merge(B, on=["domain", "bf"]); C["spend"] = C.br * C.b
def cd(a, b):
    a = a.sort_values("spend"); b = b.sort_values("spend")
    lo, hi = max(a.spend.min(), b.spend.min()), min(a.spend.max(), b.spend.max())
    if hi <= lo: return np.nan
    x = np.linspace(lo, hi, 50); return float(np.mean(np.interp(x, a.spend, a.quality) - np.interp(x, b.spend, b.quality)))
rows = []
for reg in ("stationary", "tariff_shift"):
    for v in ("tfidf_ridge", "tfidf_hgb", "tfidf_mlp", "emb_ridge", "emb_mlp"):
        for a, b in (("Hier", "EWMA-PM"), ("Hier", "PD"), ("EWMA-PM", "PD")):
            g = C[(C.regime == reg) & (C.variant == v)]
            raw = (g[g.method == a].groupby("domain").quality.mean() - g[g.method == b].groupby("domain").quality.mean()) * 100
            ms = pd.Series({d: np.nanmean([cd(gg[(gg.method == a) & (gg.seed == s)], gg[(gg.method == b) & (gg.seed == s)]) for s in (0, 1, 2)]) * 100 for d, gg in g.groupby("domain")})
            rows.append(dict(regime=reg, predictor=v, contrast=f"{a} - {b}", raw_mean_pp=raw.mean(), raw_folds_pos=int((raw > 0).sum()), matched_mean_pp=ms.mean(), matched_folds_pos=int((ms > 0).sum())))
T = pd.DataFrame(rows); T.to_csv(H / "crosscheck_hier_vs_ewma_5pred.csv", index=False)
print(T.round(3).to_string(index=False))
