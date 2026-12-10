import sys, glob
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
import numpy as np, pandas as pd
from pathlib import Path
OUT = Path(__file__).resolve().parents[1] / "results" / "embeddings_check"
P = pd.concat([pd.read_csv(f) for f in sorted([f for f in sorted(OUT.glob("pred_*.csv")) + sorted(OUT.glob("mlppred_*.csv"))])]); R = pd.concat([pd.read_csv(f) for f in sorted([f for f in sorted(OUT.glob("route_*.csv")) + sorted(OUT.glob("mlproute_*.csv"))])])
P.to_csv(OUT / "predictor_metrics_by_fold.csv", index=False); R.to_csv(OUT / "routing_runs.csv", index=False)
rng = np.random.default_rng(0)
def ci(x, B=5000):
    x = np.asarray(x); m = [rng.choice(x, len(x)).mean() for _ in range(B)]; return np.percentile(m, [2.5, 97.5])
order = ["tfidf_ridge", "tfidf_hgb", "emb_ridge", "emb_surf_ridge", "emb_tfidf_ridge", "tfidf_mlp", "emb_mlp", "tfidf_ridge_tuned", "emb_ridge_tuned"]
cols = ["q_mae", "q_rmse", "q_r2", "q_r2_within", "q_corr_within", "top1_hit", "q_selected", "regret", "lc_mae", "lc_rmse", "lc_bias", "lc_r2", "cheapest_hit"]
T = P.groupby(["regime", "variant"])[cols].mean().reset_index()
T["variant"] = pd.Categorical(T.variant, order); T = T.sort_values(["regime", "variant"]); T.to_csv(OUT / "predictor_table.csv", index=False)
# pairwise fold-level deltas vs tfidf_ridge
rows = []
for reg in ("ID", "OOD"):
    base = P[(P.regime == reg) & (P.variant == "tfidf_ridge")].set_index(["dataset", "domain"])
    for v in order[1:]:
        o = P[(P.regime == reg) & (P.variant == v)].set_index(["dataset", "domain"])
        for c in ("q_mae", "q_r2_within", "top1_hit", "regret", "lc_mae", "lc_rmse"):
            d = (o[c] - base[c]).values; lo, hi = ci(d)
            good = (d < 0) if c in ("q_mae", "regret", "lc_mae", "lc_rmse") else (d > 0)
            rows.append(dict(regime=reg, variant=v, metric=c, mean_delta_vs_tfidf_ridge=d.mean(), ci_lo=lo, ci_hi=hi, folds_better=int(good.sum()), n_folds=len(d)))
pd.DataFrame(rows).to_csv(OUT / "predictor_deltas_vs_tfidf_ridge.csv", index=False)
# routing: fold-level means then deltas
G = R.groupby(["variant", "dataset", "domain", "regime", "method"]).agg(quality=("quality", "mean"), br=("br", "mean"), fb=("fb", "mean")).reset_index()
G.to_csv(OUT / "routing_fold_means.csv", index=False)
S = G.groupby(["regime", "variant", "method"])[["quality", "br", "fb"]].mean().reset_index()
S.to_csv(OUT / "routing_table.csv", index=False)
rows = []
key = ["dataset", "domain"]
for reg in ("stationary", "tariff_shift"):
    g = G[G.regime == reg]
    pv = lambda v, m: g[(g.variant == v) & (g.method == m)].set_index(key).quality
    def add(label, a, b):
        d = (a - b).values * 100; lo, hi = ci(d)
        rows.append(dict(regime=reg, comparison=label, mean_delta_pp=d.mean(), ci_lo=lo, ci_hi=hi, folds_pos=int((d > 0).sum()), n_folds=len(d)))
    for m in ("PD", "EWMA-PM", "Hier"):   # predictor effect at fixed calibrator
        for v in order[1:7]:
            add(f"[{m}] {v} - tfidf_ridge", pv(v, m), pv("tfidf_ridge", m))
    for v in order[:7]:                    # calibration effect at fixed predictor
        add(f"[{v}] EWMA-PM - PD", pv(v, "EWMA-PM"), pv(v, "PD"))
        add(f"[{v}] Hier - PD", pv(v, "Hier"), pv(v, "PD"))
        add(f"[{v}] Hier - EWMA-PM", pv(v, "Hier"), pv(v, "EWMA-PM"))
D = pd.DataFrame(rows); D.to_csv(OUT / "routing_deltas.csv", index=False)
pd.set_option("display.width", 250, "display.max_columns", 30, "display.float_format", lambda x: f"{x:.4f}")
print(T.to_string(index=False)); print(S.pivot_table(index=["regime", "variant"], columns="method", values=["quality", "br"]).to_string()); print(D.to_string(index=False))
# spend-adjusted predictor effect (cell = fold x bf x seed x regime x method)
R["cell"]=R.domain+R.bf.astype(str)+R.seed.astype(str)+R.regime+R.method
out=[]
for reg in ("stationary","tariff_shift"):
    d=R[R.regime==reg].copy()
    y=d.quality-d.groupby("cell").quality.transform("mean"); br=d.br-d.groupby("cell").br.transform("mean")
    V=pd.get_dummies(d.variant).drop(columns="tfidf_ridge").astype(float); V=V-V.groupby(d.cell).transform("mean")
    b=np.linalg.lstsq(np.column_stack([br,V.values]),y.values,rcond=None)[0]
    for c,v in zip(V.columns,b[1:]): out.append(dict(regime=reg,variant=c,spend_adjusted_delta_pp_vs_tfidf_ridge=100*v,slope_dQ_dbr=b[0]))
SA=pd.DataFrame(out); SA.to_csv(OUT/"spend_adjusted_vs_tfidf_ridge.csv",index=False); print(SA.round(3).to_string(index=False))
