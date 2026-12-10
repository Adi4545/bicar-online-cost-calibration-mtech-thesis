"""Adds DL variants tfidf_mlp and emb_mlp (repo MLPRegressor: (128,64), alpha 1e-2, max_iter 40, early stopping)
to the existing embedding check. Only these two are fitted; existing ridge/hgb/embedding CSVs are reused unchanged."""
import sys, os
os.environ.setdefault("OMP_NUM_THREADS", "2")
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from emb_check import *
if __name__ == "__main__":
    i = int(sys.argv[1]); ds_name, dom = ALL_FOLDS[i]
    with Timer(f"emb_mlp_{dom}"):
        ds, idx, F, E, S, D = build(ds_name, dom)
        Em = dict(zip(idx, std(E["tr"], E["va"], E["id"], E["oo"])))
        folds = {"tfidf_mlp": make_fold(ds, ds_name, dom, idx, F, D, backbone="mlp"),
                 "emb_mlp": make_fold(ds, ds_name, dom, idx, F, Em, backbone="mlp")}
        pd.DataFrame([r for v, f in folds.items() for r in pred_metrics(f, v)]).to_csv(OUT / f"mlppred_{i}_{dom}.csv", index=False)
        pd.DataFrame([r for v, f in folds.items() for r in route_rows(f, v)]).to_csv(OUT / f"mlproute_{i}_{dom}.csv", index=False)
    print("done", dom)
