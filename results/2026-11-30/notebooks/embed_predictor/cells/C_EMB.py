# Cell EMB: bge-small-en-v1.5 and e5-small-v2 (query: prefix) encode + ET100 heads. Self-tests first.
import math, zlib, hashlib, json as _json
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

ET100_CFG = dict(n_estimators=100, min_samples_leaf=8)   # identical to the FINAL TFIDF+ET / ET100_ref head
RIDGE_ALPHAS = np.logspace(-2, 4, 21)
EMB_BATCH_GPU, EMB_BATCH_CPU = 128, 64
# Frozen encoder specs. E5 must be prefixed; BGE is encoded on the raw prompt (same as Cell 2's BGE-Small).
CHALLENGER_SPECS = (
    ("BGE", "BAAI/bge-small-en-v1.5", None),
    ("E5",  "intfloat/e5-small-v2",   "query: "),
)
PRIMARY_HEADS = ("BGE+TF+ET100", "E5+TF+ET100")
SECONDARY_HEADS = ("BGE+ET100", "E5+ET100")
ALL_CHALLENGER_HEADS = PRIMARY_HEADS + SECONDARY_HEADS

def apply_prefix(prompts, prefix):
    """E5 requires 'query: ' in front of each prompt. BGE uses the raw prompt (prefix is None)."""
    if prefix is None:
        return [str(p) for p in prompts]
    return [f"{prefix}{p}" for p in prompts]

def encode_frozen(prompts, tag, model_id, prefix) -> np.ndarray:
    """Batch-encode prompts with a frozen sentence transformer. GPU fp16 if available, else CPU. Cached by id+prefix+tag+n."""
    import pickle
    _cd = Path.cwd() / "omega_model_search" / "emb_cache"
    _cd.mkdir(parents=True, exist_ok=True)
    _pref = "nopfx" if prefix is None else re.sub(r"[^A-Za-z0-9]+", "_", prefix).strip("_")
    _cp = _cd / (re.sub(r"[^A-Za-z0-9]+", "_", f"{model_id}_{_pref}_{tag}_{len(prompts)}") + ".pkl")
    if _cp.exists():
        arr = pickle.load(open(_cp, "rb"))
        if isinstance(arr, np.ndarray) and arr.shape[0] == len(prompts) and arr.ndim == 2:
            print(f"Loaded cached {model_id} ({_pref}) for {tag}: {arr.shape}")
            return arr.astype(np.float32, copy=False)
        print("embedding cache shape mismatch, re-encoding:", getattr(arr, "shape", type(arr)))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    bs = EMB_BATCH_GPU if device == "cuda" else EMB_BATCH_CPU
    texts = apply_prefix(prompts, prefix)
    t0 = time.perf_counter()
    enc = SentenceTransformer(model_id, device=device,
                              model_kwargs={"torch_dtype": torch.float16} if device == "cuda" else None)
    emb = np.asarray(enc.encode(texts, batch_size=bs, normalize_embeddings=True, show_progress_bar=True), dtype=np.float32)
    emb = normalize(emb).astype(np.float32)
    del enc
    if device == "cuda":
        torch.cuda.empty_cache()
    pickle.dump(emb, open(_cp, "wb"))
    print(f"Encoded {model_id} ({_pref}) for {tag} ({len(prompts)} prompts, dim={emb.shape[1]}, device={device}, batch={bs}) in {time.perf_counter() - t0:.1f}s")
    return emb

def _clip01(x):
    return np.clip(np.asarray(x, dtype=np.float64), 0.0, 1.0)

def fit_et100_head(X_tr, y_tr, X_va, X_ev, seed):
    """Train-only scaler + ExtraTrees-100 (same hyperparameters as ET100_ref). Used for embedding and concat heads."""
    sc = StandardScaler().fit(X_tr)
    mdl = ExtraTreesRegressor(n_jobs=-1, random_state=seed, **ET100_CFG).fit(sc.transform(X_tr), y_tr)
    return _clip01(mdl.predict(sc.transform(X_va))), _clip01(mdl.predict(sc.transform(X_ev)))

def fit_challenger_heads(embs, tf_tr, tf_va, tf_ev, q_tr, tr, va, ev, seed):
    """embs is a dict tag -> (n_prompts, dim) matrix aligned with xrb_df. Returns predictor-name -> (q_va, q_ev)."""
    cat = lambda a, b: np.hstack([a, b]).astype(np.float32)
    out = {}
    for tag, emb in embs.items():
        out[f"{tag}+ET100"] = fit_et100_head(emb[tr], q_tr, emb[va], emb[ev], seed)
        out[f"{tag}+TF+ET100"] = fit_et100_head(cat(emb[tr], tf_tr), q_tr, cat(emb[va], tf_va), cat(emb[ev], tf_ev), seed)
    return out

def fit_et100_ref(X_tr, q_tr, X_va, X_ev, seed):
    """Unweighted lexical ExtraTrees = FINAL TFIDF+ET / ET100_ref. No scaler: that is how TFIDF+ET is fit."""
    et = ExtraTreesRegressor(n_jobs=-1, random_state=seed, **ET100_CFG).fit(X_tr, q_tr)
    return _clip01(et.predict(X_va)), _clip01(et.predict(X_ev))

def emb_cost_val_r2(X_tr, X_va, c_tr, c_va) -> float:
    """Diagnostic only (not used for routing): RidgeCV on embeddings -> log cost, validation R^2."""
    lc_tr = np.log(np.maximum(c_tr, 1e-12)); lc_va = np.log(np.maximum(c_va, 1e-12))
    sc = StandardScaler().fit(X_tr)
    pred = RidgeCV(alphas=RIDGE_ALPHAS).fit(sc.transform(X_tr), lc_tr).predict(sc.transform(X_va))
    var = max(float(np.mean((lc_va - lc_va.mean(0)) ** 2)), 1e-12)
    return float(1.0 - float(np.mean((pred - lc_va) ** 2)) / var)

def holm_adjust(pvals):
    """Holm-Bonferroni adjusted p-values (step-down, truncated at 1)."""
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m, dtype=float)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj

# ---- self-tests (synthetic; no data, no GPU, no model download) ----
assert apply_prefix(["Hello"], "query: ") == ["query: Hello"]
assert apply_prefix(["Hello"], None) == ["Hello"]
_rng = np.random.default_rng(11)
_n, _d, _M = 400, 32, 4
_X = _rng.normal(size=(_n, _d)).astype(np.float32)
_Y = np.clip(0.4 + 0.2 * _X[:, :_M] + 0.05 * _rng.normal(size=(_n, _M)), 0, 1)
_tr, _va, _ev = np.arange(280), np.arange(280, 340), np.arange(340, 400)
_sc = StandardScaler().fit(_X[_tr])
_ztr = _sc.transform(_X[_tr])
assert abs(float(_ztr.mean())) < 1e-6
_Xshift = _X[_va] + 3.0
assert not np.allclose(_sc.transform(_Xshift).mean(0), 0.0, atol=0.2), "val must not be re-centred"
_tf = _rng.normal(size=(_n, 8)).astype(np.float32)
_heads = fit_challenger_heads({"BGE": _X, "E5": _X + 0.1}, _tf[_tr], _tf[_va], _tf[_ev], _Y[_tr], _tr, _va, _ev, seed=707)
assert set(_heads) == set(ALL_CHALLENGER_HEADS)
for _k, (_pv, _pe) in _heads.items():
    assert _pv.shape == (60, _M) and _pe.shape == (60, _M), (_k, _pv.shape, _pe.shape)
    assert float(_pv.min()) >= 0.0 and float(_pv.max()) <= 1.0 and float(_pe.min()) >= 0.0 and float(_pe.max()) <= 1.0
_ref = fit_et100_ref(_tf[_tr], _Y[_tr], _tf[_va], _tf[_ev], 707)
_raw = _clip01(ExtraTreesRegressor(n_jobs=-1, random_state=707, **ET100_CFG).fit(_tf[_tr], _Y[_tr]).predict(_tf[_ev]))
assert np.allclose(_ref[1], _raw, atol=1e-12)
_r2 = emb_cost_val_r2(_X[_tr], _X[_va], np.exp(_Y[_tr]) * 1e-4, np.exp(_Y[_va]) * 1e-4)
assert math.isfinite(_r2) and _r2 <= 1.0
_h = holm_adjust([0.01, 0.04])
assert _h[0] <= 0.02 + 1e-12 and _h[1] <= 0.04 + 1e-12
_h = holm_adjust([0.03, 0.04])
assert _h[0] >= 0.05 - 1e-12 and _h[1] >= 0.05 - 1e-12   # neither survives Holm at 0.05
_h = holm_adjust([0.01, 0.06])
assert _h[0] < 0.05 and _h[1] >= 0.05
print("EMB self-tests OK: query: prefix, train-only scaler, four heads in [0,1], ET100_ref == ExtraTreesRegressor(100, min_samples_leaf=8), cost R2 finite, Holm cases")

xrb_challenger_embs = {}
for _tag, _mid, _pfx in CHALLENGER_SPECS:
    xrb_challenger_embs[_tag] = encode_frozen(xrb_df["prompt"].tolist(), "xRouteBench-Generic", _mid, _pfx)
    assert len(xrb_challenger_embs[_tag]) == len(xrb_df), _tag
    print(f"{_tag} matrix:", xrb_challenger_embs[_tag].shape)
