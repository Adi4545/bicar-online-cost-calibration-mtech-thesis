"""CPU smoke test of embed_predictor.ipynb. Not a result: no GPU, stub / random embeddings.
Part A: nbformat + syntax of every cell; head self-tests; router; verdict + Holm rule on synthetic curves.
Part B (cached xRouteBench data): 1 seed x 2 smallest domains with random BGE/E5/MPNet embeddings, then a resume test.
Part C (optional): try a tiny real encode of bge-small and e5-small; skip if the model download fails.
"""
import ast, json, math, os, shutil, sys, tempfile, time, traceback
from pathlib import Path
from typing import Optional
import numpy as np, pandas as pd, nbformat

NB = "/workspace/bicar_final/embed_predictor/embed_predictor.ipynb"
nb = nbformat.read(NB, 4); nbformat.validate(nb)
code = [c for c in nb.cells if c.cell_type == "code"]
for c in nb.cells:
    if c.cell_type == "code":
        ast.parse("\n".join(l for l in c.source.splitlines() if not l.lstrip().startswith(("!", "%"))))
print(f"[A0] nbformat valid; all {len(code)} code cells parse")

cell = {c.source.splitlines()[0]: c.source for c in code}
def get(prefix):
    return next(v for k, v in cell.items() if k.startswith(prefix))

# ---------------- Part A: import-free / synthetic logic ----------------
setup = get("# Cell 1:")
tree = ast.parse("\n".join(l for l in setup.splitlines() if not l.lstrip().startswith(("!", "%"))))
keep = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ("run_minimal_router", "run_adpht_router", "common_interval_dq")]
ns = {"np": np, "math": math, "pd": pd, "json": json, "sys": sys, "time": time, "os": os, "Optional": Optional}
exec(compile(ast.Module(body=keep, type_ignores=[]), "setup", "exec"), ns)
exec(get("# Cell M1"), ns)

emb_src = get("# Cell EMB:")
cut = emb_src.rfind("xrb_challenger_embs = {}")
assert cut > 0
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import normalize
from pathlib import Path as _P
import re, hashlib
ns.update({"ExtraTreesRegressor": ExtraTreesRegressor, "RidgeCV": RidgeCV, "StandardScaler": StandardScaler,
           "normalize": normalize, "Path": _P, "re": re, "hashlib": hashlib, "_json": json})
exec(emb_src[:cut], ns)
assert "fit_challenger_heads" in ns and "fit_et100_ref" in ns and "holm_adjust" in ns
print("[A1] EMB cell self-tests ran (query prefix, train-only scaler, four heads, ET100_ref parity, cost R2, Holm)")

# Verdict rule unit tests (tci / declare_primary / declare_secondary / Holm)
from scipy import stats as _st
prelude = """
import math
from scipy import stats as _st
def tci(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if len(x) < 2:
        return (float(np.mean(x)) if len(x) else float("nan"), float("nan"), float("nan"),
                float("nan") if len(x) == 0 else 0.0)
    m, sd = float(np.mean(x)), float(np.std(x, ddof=1))
    h = float(_st.t.ppf(0.975, len(x) - 1) * sd / np.sqrt(len(x)))
    return (m, m - h, m + h, sd)
def p_two_sided(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if len(x) < 2:
        return float("nan")
    sd = float(np.std(x, ddof=1))
    if sd == 0:
        return 1.0 if float(np.mean(x)) == 0 else 0.0
    t = float(np.mean(x)) / (sd / np.sqrt(len(x)))
    return float(2.0 * (1.0 - _st.t.cdf(abs(t), len(x) - 1)))
n_seeds = 5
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
def declare_secondary(m, lo, hi, sd):
    if n_seeds < 2 or not (math.isfinite(lo) and math.isfinite(hi) and math.isfinite(sd)):
        return "NOT A RESULT: fewer than 2 seeds, no t-interval."
    if lo > 0 and abs(m) > sd:
        return "GAIN: matched-spend quality CI excludes 0 and |mean| exceeds the seed spread."
    if hi < 0 and abs(m) > sd:
        return "WORSE: matched-spend quality CI is below 0 and |mean| exceeds the seed spread; keep the reference."
    return "NO DETECTABLE GAIN: keep the reference, report the interval."
"""
loc = {"np": np, "math": math, "holm_adjust": ns["holm_adjust"]}
exec(prelude, loc)
m, lo, hi, sd = loc["tci"]([1.0, 1.1, 0.9, 1.05, 0.95])
p = loc["p_two_sided"]([1.0, 1.1, 0.9, 1.05, 0.95])
assert m > 0 and lo > 0 and p < 0.05
padj = loc["holm_adjust"]([p, 0.4])
assert loc["declare_primary"](m, lo, hi, sd, padj[0]).startswith("PASS")
m, lo, hi, sd = loc["tci"]([0.4, -0.3, 0.2, -0.1, 0.1])
assert lo < 0 < hi
assert loc["declare_primary"](m, lo, hi, sd, 0.6).startswith("NO DETECTABLE GAIN")
m, lo, hi, sd = loc["tci"]([-1.0, -1.1, -0.9, -1.05, -0.95])
assert hi < 0
assert loc["declare_primary"](m, lo, hi, sd, 1.0).startswith("WORSE")
# lo>0 but Holm fails
assert loc["declare_primary"](0.5, 0.05, 0.9, 0.2, 0.08).startswith("RAW CI PASS, HOLM FAIL")
# secondary |mean|>sd gate
assert loc["declare_secondary"](0.2, 0.05, 0.35, 0.25).startswith("NO DETECTABLE GAIN")
print("[A2] pre-registered verdict rule: PASS / WORSE / NO DETECTABLE GAIN / Holm gate behave as written")

rng = np.random.default_rng(1)
n, M = 120, 5
qh = rng.random((n, M)); qt = (rng.random((n, M)) < qh).astype(float)
ch = 10 ** rng.uniform(-5, -3, (n, M)); ct = ch * rng.lognormal(0, 0.4, (n, M))
b = float(np.mean(ch.min(1)) + 0.35 * (np.mean(ch.max(1)) - np.mean(ch.min(1))))
for lab, cal, eta in (("None@tuned","none",0.005),("None@0.08","none",0.08),("LogRatio@0.08","logratio",0.08)):
    r = ns["route_bpr"](qh, ch, ct, qt, b, eta, cal)
    assert set(r) >= {"mean_quality", "mean_cost", "budget_ratio", "overrun_gt_105"}
print("[A3] route_bpr accepts None@tuned / None@0.08 / LogRatio@0.08")

# ---------------- Part B: real xRouteBench rows, CPU stubs ----------------
SRC_DATA = Path("/workspace/omega/omega85_run/omega_model_search/data")
if not (SRC_DATA / "xrb_cands.parquet").exists():
    print("SKIP Part B: no cached xRouteBench data at", SRC_DATA)
    print("\nSMOKE OK (Part A only).")
    sys.exit(0)

work = Path(tempfile.mkdtemp(prefix="bpr_embed_smoke_")); (work / "omega_model_search").mkdir()
shutil.copytree(SRC_DATA, work / "omega_model_search" / "data")
os.chdir(work)
g = {"__name__": "__main__"}
exec(get("# Silence"), g)
os.environ["BICAR_EMBED_MODE"] = "QUICK"
exec(get("# Cell D:"), g)
assert g["QUICK"] is True and g["TRAIN_SEEDS"] == [707]
exec(get("# Cell 1:"), g)
exec(get("# Cell D2"), g)
enc = get("# Cell 2:")
etree = ast.parse(enc)
body, past_cost = [], False
for n in etree.body:
    if isinstance(n, ast.FunctionDef) and n.name == "fit_val_selected_cost":
        body.append(n); past_cost = True; continue
    if past_cost:
        continue
    if isinstance(n, (ast.FunctionDef, ast.Import, ast.ImportFrom, ast.Assign)):
        body.append(n)
exec(compile(ast.Module(body=body, type_ignores=[]), "enc", "exec"), g)
g["xrb_lex"] = g["extract_lexical"](g["xrb_df"]["prompt"].tolist())
rng0 = np.random.default_rng(0)
# stub MPNet (cost views) and the two challenger encoders; 32-d is enough for PCA/heads
g["xrb_embs"] = {"MPNet": rng0.normal(size=(len(g["xrb_df"]), 64)).astype(np.float32)}
exec(get("# Cell R:"), g)
exec(get("# Cell M1"), g)

emb_src = get("# Cell EMB:")
cut = emb_src.rfind("xrb_challenger_embs = {}")
exec(emb_src[:cut], g)
g["xrb_challenger_embs"] = {
    "BGE": rng0.normal(size=(len(g["xrb_df"]), 32)).astype(np.float32),
    "E5":  rng0.normal(size=(len(g["xrb_df"]), 32)).astype(np.float32),
}

exec(get("# Cell PR:"), g)
pr = g["RESULTS_DIR"] / "preregistration.json"
assert pr.exists() and (g["RESULTS_DIR"] / "preregistration.sha256").exists()
proto = json.loads(pr.read_text())
assert proto["mode"] == "QUICK" and proto["quick_is_not_a_result"] is True
assert proto["primary_contrasts"][0]["challenger"] == "BGE+TF+ET100"
assert proto["encoders"]["E5"]["prefix"] == "query: "
print("[B0] preregistration.json written before the run; sha256", g["PREREG_SHA"][:12], "...")

doms = sorted(pd.unique(g["xrb_df"]["domain"]))
g["SMOKE_DOMAINS"] = sorted(doms, key=lambda d: (g["xrb_df"]["domain"] == d).sum())[:2]
t0 = time.time(); exec(get("# Cell RUN:"), g); t_g2 = time.time() - t0
cur = pd.read_csv(g["CURVES"])
req = ["family", "scenario", "dataset", "seed", "bf", "policy", "eta", "predictor",
       "mean_quality_pp", "mean_cost", "budget_ratio", "overrun_gt_105", "budget", "split_seed", "n_eval"]
assert list(cur.columns) == req, list(cur.columns)
assert set(cur.family) == {"reference", "bge", "e5"}
assert set(cur.predictor) == {"ET100_ref", "BGE+ET100", "BGE+TF+ET100", "E5+ET100", "E5+TF+ET100"}
assert set(cur.policy) == {"None@tuned", "None@0.08", "LogRatio@0.08"}
assert set(cur.seed) == {707}
# 2 domains x 4 scen x 5 bf x 5 predictors x 3 policies = 600
assert len(cur) == 2 * 4 * 5 * 5 * 3, len(cur)
diag = pd.read_csv(g["FOLDDIAG"])
assert "BGE_cost_val_r2" in diag.columns and "E5_cost_val_r2" in diag.columns
assert diag["et100_ref_matches_raw_TFIDF_ET"].all()
print(f"[B1] RUN real-data: {cur.groupby(['seed','dataset']).ngroups} folds, {len(cur)} rows in {t_g2:.0f}s CPU; "
      f"ET100_ref == raw TFIDF+ET in every fold; BGE cost R2 mean {diag['BGE_cost_val_r2'].mean():+.2f}")
print(cur.groupby(["family", "predictor", "policy"]).size().unstack().to_string())

g["TRAIN_SEEDS"] = [707]
exec(get("# Cell SUM:"), g)
txt = (g["RESULTS_DIR"] / "bpr_embed_summary.txt").read_text()
assert "NOT A RESULT" in txt
assert (Path.cwd() / "embed_predictor_results_QUICK.zip").exists()
print("[B2] SUM ran (1 seed -> correctly refused to declare a gain); zip written")

# resume: tear last fold marker + append junk, rerun, file identical
full = pd.read_csv(g["CURVES"]); lines = g["DONE"].read_text().splitlines()
g["DONE"].write_text("\n".join(lines[:-1]) + "\n" + '[707, "tor')
with open(g["CURVES"], "a") as f:
    f.write(full.tail(20).to_csv(index=False, header=False) + "bge,XRB_LODO_Sta")
exec(get("# Cell RUN:"), g)
again = pd.read_csv(g["CURVES"])
key = ["family", "scenario", "dataset", "seed", "bf", "policy", "predictor"]
a = full.sort_values(key).reset_index(drop=True); b = again.sort_values(key).reset_index(drop=True)
assert g["FOLDS_RUN_THIS_SESSION"] == 1, g["FOLDS_RUN_THIS_SESSION"]
assert len(a) == len(b) and np.allclose(a.mean_quality_pp, b.mean_quality_pp) and np.allclose(a.mean_cost, b.mean_cost)
print(f"[B3] resume: torn marker + partial rows discarded, only the unfinished fold re-run, file identical ({len(b)} rows)")

# ---------------- Part C: optional tiny real encode ----------------
print("[C0] attempting a tiny real encode of bge-small and e5-small (8 prompts)...")
try:
    import torch
    from sentence_transformers import SentenceTransformer
    from sklearn.preprocessing import normalize as _norm
    texts = g["xrb_df"]["prompt"].astype(str).head(8).tolist()
    os.environ.setdefault("HF_HOME", "/workspace/omega/omega85_run/hf_cache")
    def _try(mid, prefix):
        t0 = time.time()
        enc = SentenceTransformer(mid, device="cpu")
        inp = [((prefix or "") + t) for t in texts]
        arr = np.asarray(enc.encode(inp, batch_size=8, normalize_embeddings=True, show_progress_bar=False), dtype=np.float32)
        arr = _norm(arr).astype(np.float32)
        assert arr.shape[0] == 8 and arr.ndim == 2 and arr.shape[1] >= 32
        del enc
        return arr.shape, time.time() - t0
    sh_b, dt_b = _try("BAAI/bge-small-en-v1.5", None)
    print(f"[C1] bge-small-en-v1.5 OK {sh_b} in {dt_b:.1f}s")
    sh_e, dt_e = _try("intfloat/e5-small-v2", "query: ")
    print(f"[C1] e5-small-v2 OK {sh_e} in {dt_e:.1f}s (query: prefix applied)")
except Exception as e:
    print("[C1] SKIP real model encode:", type(e).__name__ + ":", str(e).split("\n")[0][:240])
    traceback.print_exc()

print("\nSMOKE OK. Work dir:", work)
print("This smoke run is NOT A RESULT.")
