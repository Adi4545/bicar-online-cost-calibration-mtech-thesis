"""emb_ridge_tuned routing (fix for fixed alpha=10 MiniLM Ridge). Usage: emb_ridge_tuned_routing.py FOLD_INDEX.
Reuses emb_check.py exactly (build / std / make_fold / tuned_alpha criterion / streams T=1500 mixed_uniform,
bf {.10,.20,.35}, seeds {0,1,2}, tariff = select_train_only_shock from t=0). Alpha chosen ONLY on the fold's id_val split
from GRID (criterion = emb_check.tuned_alpha: normalised val MSE(Q) + normalised val MSE(log C)).
Variants re-run in the same (pinned) env: tfidf_ridge (alpha 10), emb_ridge (alpha 10), emb_ridge_tuned.
Methods: PD, EWMA-PM, Shared, Hier. Cached MiniLM embeddings only (no re-embedding)."""
import sys, copy
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
import numpy as np, pandas as pd
import emb_check as E
from fp_common import ALL_FOLDS, budget, lam0, make_stream, run_method, summarize
OUT = Path(__file__).resolve().parents[1] / "emb_ridge_tuned"; OUT.mkdir(exist_ok=True)
GRID = (0.1, 0.3, 1, 3, 10, 30, 100, 300, 1000, 3000, 10000, 30000)
i = int(sys.argv[1]); ds_name, dom = ALL_FOLDS[i]
ds, idx, F, Em, S, D = E.build(ds_name, dom)
Xe = dict(zip(idx, E.std(Em["tr"], Em["va"], Em["id"], Em["oo"])))
a = E.tuned_alpha(ds, idx, Xe, grid=GRID)
a_old = E.tuned_alpha(ds, idx, Xe)  # original emb_check grid (1,10,100,1000,3000)
folds = {"tfidf_ridge": E.make_fold(ds, ds_name, dom, idx, F, D), "emb_ridge": E.make_fold(ds, ds_name, dom, idx, F, Xe),
         "emb_ridge_tuned": E.make_fold(ds, ds_name, dom, idx, F, Xe, alpha=a)}
from fresh_exp_common import select_train_only_shock
rows = []
for v, f in folds.items():
    mult = select_train_only_shock(f["prior_q"][None], f["prior_c"][None])
    for bf in (0.10, 0.20, 0.35):
        b = budget(f, bf); l0 = lam0(f, b)
        for sd in (0, 1, 2):
            st0, X = make_stream(f, T=1500, schedule="mixed_uniform", seed=sd)
            for reg in ("stationary", "tariff_shift"):
                st = st0
                if reg == "tariff_shift":
                    st = copy.copy(st0); st.C_true = st0.C_true * mult[None, :]
                for m in ("PD", "EWMA-PM", "Shared", "Hier"):
                    r = summarize(run_method(m, st, X, f, b, l0))
                    rows.append(dict(variant=v, alpha=(a if v == "emb_ridge_tuned" else 10.0), alpha_oldgrid=a_old, dataset=ds_name, domain=dom,
                                     regime=reg, bf=bf, b=b, seed=sd, method=m, spend=r["br"] * b, **r))
pd.DataFrame(rows).to_csv(OUT / f"route_{i}_{dom}.csv", index=False); print("done", dom, a, a_old)
