"""Embedding-vs-TF-IDF predictor head-to-head on the exact repo LODO folds (split_seed=101, 60/20/20).
Usage: emb_check.py FOLD_INDEX   (0..9, index into fp_common.ALL_FOLDS) -> results/embeddings_check/fold_*.csv
Variants (all use the SAME ExAnteRoutingPredictors incl. Duan smearing, ridge alpha=10 unless noted; BiCaR context
features = repo bicar_ctx for every variant, so only the predictor changes):
  tfidf_ridge, tfidf_hgb, emb_ridge, emb_surf_ridge (surface10+emb), emb_tfidf_ridge (surface10+SVD48+emb),
  tfidf_ridge_tuned / emb_ridge_tuned (alpha picked on val from a grid; predictor metrics only)."""
import sys, os
os.environ.setdefault("OMP_NUM_THREADS", "2")
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
import numpy as np, pandas as pd, hashlib, pickle
from sklearn.preprocessing import StandardScaler
from fp_common import *
from src.features.featurizer import extract_surface_features
sys.path.insert(0, str(REPO / "PROJECT_OMEGA_INFINITY/05_EXPERIMENTS/scripts"))
OUT = RES / "embeddings_check"; OUT.mkdir(exist_ok=True, parents=True)
EPS = 1e-8

_E = {}
def emb_lookup():
    if not _E:
        for sh in range(4):
            X = np.load(CACHE / f"emb_minilm_{sh}.npy"); H = (CACHE / f"emb_minilm_{sh}.txt").read_text().split("\n")
            for h, x in zip(H, X): _E[h] = x
    return _E
def emb_of(prompts):
    L = emb_lookup(); return np.stack([L[hashlib.md5(str(p).encode()).hexdigest()] for p in prompts]).astype(np.float64)

def std(Xtr, *others):
    sc = StandardScaler().fit(Xtr)
    f = lambda X: np.clip(sc.transform(X), -5, 5)
    return (f(Xtr),) + tuple(f(X) for X in others)

def build(ds_name, dom, split_seed=101):
    ds = dataset(ds_name)
    sp = make_lodo_splits(ds, ood_domain=dom, seed=split_seed, train_frac=0.60, val_frac=0.20)
    idx = dict(tr=sp["id_train"], va=sp["id_val"], id=sp["id_test"], oo=sp["ood_test"])
    feat = PromptFeaturizer(max_features=10000, svd_dim=48, ctx_svd_dim=8, ngram_range=(1, 2), random_state=split_seed)
    F = {"tr": feat.fit_transform_all(ds.prompts[idx["tr"]])}
    for k in ("va", "id", "oo"): F[k] = feat.transform_all(ds.prompts[idx[k]])
    E = {k: emb_of(ds.prompts[idx[k]]) for k in idx}
    S = {k: F[k]["surface_raw"] for k in idx}
    D = {k: F[k]["dense"] for k in idx}
    return ds, idx, F, E, S, D

def make_fold(ds, ds_name, dom, idx, F, X, backbone="ridge_dense", alpha=10.0, split_seed=101):
    """X: dict split->dense matrix. Mirrors fp_common.get_fold but with arbitrary dense features."""
    ft = {k: {"dense": X[k]} for k in idx}
    pred = ExAnteRoutingPredictors(backbone=backbone, alpha_q=alpha, alpha_c=alpha, n_ensemble=2, random_state=split_seed)
    tr = idx["tr"]; pred.fit(ft["tr"], ds.Q[tr], ds.C[tr])
    pq, pc = ds.Q[tr].mean(0), ds.C[tr].mean(0)
    g = lambda k: (ds.Q[idx[k]], ds.C[idx[k]], pred.predict_quality(ft[k]), pred.predict_cost(ft[k]))
    Qv, Cv, Qhv, Chv = g("va"); Qi, Ci, Qhi, Chi = g("id"); Qo, Co, Qho, Cho = g("oo")
    return {"dataset": ds_name, "ood_domain": dom, "model_names": list(ds.model_names), "c0": int(np.argmin(pc)), "s0": int(np.argmax(pq)),
            "prior_q": pq, "prior_c": pc, "C_va": Cv, "Q_va": Qv, "Qh_va": Qhv, "Ch_va": Chv,
            "Q_id": Qi, "C_id": Ci, "Qh_id": Qhi, "Ch_id": Chi, "Xctx_id": F["id"]["bicar_ctx"],
            "Q_oo": Qo, "C_oo": Co, "Qh_oo": Qho, "Ch_oo": Cho, "Xctx_oo": F["oo"]["bicar_ctx"]}

def tuned_alpha(ds, idx, X, grid=(1, 10, 100, 1000, 3000)):
    best = None
    for a in grid:
        p = ExAnteRoutingPredictors(backbone="ridge_dense", alpha_q=a, alpha_c=a, n_ensemble=1, random_state=101)
        p.fit({"dense": X["tr"]}, ds.Q[idx["tr"]], ds.C[idx["tr"]])
        v = {"dense": X["va"]}
        s = np.mean((p.predict_quality(v) - ds.Q[idx["va"]]) ** 2) / np.var(ds.Q[idx["va"]]) + \
            np.mean((np.log(p.predict_cost(v) + EPS) - np.log(ds.C[idx["va"]] + EPS)) ** 2) / np.var(np.log(ds.C[idx["va"]] + EPS))
        if best is None or s < best[0]: best = (s, a)
    return best[1]

def pred_metrics(fold, variant):
    rows = []
    for reg, sfx in (("ID", "id"), ("OOD", "oo")):
        Q, C, Qh, Ch = fold[f"Q_{sfx}"], fold[f"C_{sfx}"], fold[f"Qh_{sfx}"], fold[f"Ch_{sfx}"]
        e = Qh - Q; lc = np.log(Ch + EPS) - np.log(C + EPS)
        r2 = 1 - (e ** 2).sum() / ((Q - Q.mean()) ** 2).sum()
        Qc, Qhc = Q - Q.mean(1, keepdims=True), Qh - Qh.mean(1, keepdims=True)  # within-query (arm-ranking) part
        r2w = 1 - ((Qhc - Qc) ** 2).sum() / max((Qc ** 2).sum(), 1e-12)
        corr_w = np.corrcoef(Qhc.ravel(), Qc.ravel())[0, 1]
        arm = Qh.argmax(1); r = np.arange(len(Q))
        top1 = float(np.mean(Q[r, arm] >= Q.max(1) - 1e-9)); qsel = float(Q[r, arm].mean()); qbest = float(Q.max(1).mean())
        ac = Ch.argmin(1) ; cheap_hit = float(np.mean(C[r, ac] <= C.min(1) * (1 + 1e-9)))
        lcc = np.log(C + EPS); lcm = lc - lc.mean(0)
        rows.append(dict(variant=variant, dataset=fold["dataset"], domain=fold["ood_domain"], regime=reg, n=len(Q),
                         q_mae=np.abs(e).mean(), q_rmse=np.sqrt((e ** 2).mean()), q_r2=r2, q_r2_within=r2w, q_corr_within=corr_w,
                         top1_hit=top1, q_selected=qsel, q_oracle=qbest, regret=qbest - qsel,
                         lc_mae=np.abs(lc).mean(), lc_rmse=np.sqrt((lc ** 2).mean()), lc_bias=lc.mean(),
                         lc_r2=1 - ((np.log(Ch + EPS) - lcc) ** 2).sum() / ((lcc - lcc.mean()) ** 2).sum(), cheapest_hit=cheap_hit))
    return rows

def route_rows(fold, variant, T=1500, bfs=(0.10, 0.20, 0.35), seeds=(0, 1, 2)):
    from fresh_exp_common import select_train_only_shock
    mult = select_train_only_shock(fold["prior_q"][None], fold["prior_c"][None])
    rows = []
    for bf in bfs:
        b = budget(fold, bf); l0 = lam0(fold, b)
        for sd in seeds:
            st0, X = make_stream(fold, T=T, schedule="mixed_uniform", seed=sd)
            for reg in ("stationary", "tariff_shift"):
                st = st0
                if reg == "tariff_shift":
                    import copy; st = copy.copy(st0); st.C_true = st0.C_true * mult[None, :]
                for m in ("PD", "EWMA-PM", "Hier"):
                    r = summarize(run_method(m, st, X, fold, b, l0))
                    rows.append(dict(variant=variant, dataset=fold["dataset"], domain=fold["ood_domain"], regime=reg, bf=bf, seed=sd, method=m, **r))
    return rows

if __name__ == "__main__":
    i = int(sys.argv[1]); ds_name, dom = ALL_FOLDS[i]
    with Timer(f"emb_check_{dom}"):
        ds, idx, F, E, S, D = build(ds_name, dom)
        Xv = {}
        Xv["tfidf_ridge"] = D
        Xv["emb_ridge"] = dict(zip(idx, std(E["tr"], E["va"], E["id"], E["oo"])))
        Xv["emb_surf_ridge"] = dict(zip(idx, std(*[np.hstack([S[k], E[k]]) for k in ("tr", "va", "id", "oo")])))
        Xv["emb_tfidf_ridge"] = dict(zip(idx, std(*[np.hstack([D[k], E[k]]) for k in ("tr", "va", "id", "oo")])))
        folds = {v: make_fold(ds, ds_name, dom, idx, F, Xv[v]) for v in Xv}
        folds["tfidf_hgb"] = make_fold(ds, ds_name, dom, idx, F, D, backbone="hgb")
        pm = [r for v, f in folds.items() for r in pred_metrics(f, v)]
        for v in ("tfidf_ridge", "emb_ridge"):
            a = tuned_alpha(ds, idx, Xv[v]); f = make_fold(ds, ds_name, dom, idx, F, Xv[v], alpha=a)
            pm += [dict(r, alpha=a) for r in pred_metrics(f, v + "_tuned")]
        pd.DataFrame(pm).to_csv(OUT / f"pred_{i}_{dom}.csv", index=False)
        rr = [r for v, f in folds.items() for r in route_rows(f, v)]
        pd.DataFrame(rr).to_csv(OUT / f"route_{i}_{dom}.csv", index=False)
    print("done", dom)
