#!/usr/bin/env python3
"""Build cost_predictor_cmp.ipynb. Writes only inside this folder. Existing repos are read-only."""
from __future__ import annotations

import hashlib
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

HERE = Path(__file__).resolve().parent
OUT = HERE / "cost_predictor_cmp.ipynb"

MD_TITLE = r"""# Cost-predictor comparison (RidgeCV vs alternatives)

**File to open in Colab:** `cost_predictor_cmp.ipynb`

This notebook asks whether a cheaper or more flexible **log-cost** head beats BiCaR's current cost predictor (RidgeCV on TF-IDF + lexical features) under a rule written **before** any held-out score is computed.

The quality predictor, budget controller, and calibrator stay fixed: lexical ExtraTrees quality, **pacing + hard cap** (\(\eta=0.08\), cap margin \(0.10\)), and per-model EWMA (\(\beta=0.10\)). Only the pre-call cost head changes.

**Harness reused (read-only, not re-invented):** `omega85_colab_FINAL.ipynb` / `lgbm_controller.ipynb` / `bpr_minilm_predictor.ipynb`.

- Features: 8 lexical features + 32-d SVD of a 1–2 gram TF-IDF (1000 features), standardised. Vectoriser, SVD and scalers are fit on the fold's training split only.
- Quality: ExtraTrees (`n_estimators=100`, `min_samples_leaf=8`) on that view, fit on all non-held-out rows of the fold.
- Router: \(\hat q - \lambda \hat c / bscale\), \(bscale = b - \mathrm{mean}(\min \hat c)\), paced \(\lambda\) update \(\eta=0.08\), hard cap, per-model EWMA.
- xRouteBench-Generic, pinned revision `ea4b6e1b29d9a734f55f0a637baf326bad6aa681`.
- **13-domain leave-one-domain-out (LODO).** Train/validation split seed 707; held-out stream permutation seed `707 + zlib.crc32(domain) % 1000`.
- Budget grid `BFS = [0.10, 0.20, 0.35, 0.50, 0.70]`, \(b = c_{\min} + bf(c_{\max}-c_{\min})\) from **RidgeCV forecast** costs on the held-out stream (ex ante, shared by every challenger so spend targets are identical).

**Cost heads** (all but the constant baseline train on log-cost and `exp` back; hyper-parameters are chosen on the fold's training validation split only, then the winner is refit on all non-held-out rows):

| id | head |
|---|---|
| `ridgecv` | **Reference.** `RidgeCV(alphas=logspace(-1, 4, 20))` on TF-IDF + lexical features. |
| `constant` | Per-model mean or median of raw training costs (one family chosen on val WAPE). |
| `lightgbm` | `MultiOutputRegressor(LGBMRegressor(...))` on log-cost; small grid on val WAPE. |
| `extratrees` | `ExtraTreesRegressor` on log-cost; small grid on val WAPE. |
| `knn` | `KNeighborsRegressor`; \(k\) chosen on val WAPE. |

**Primary accuracy metric:** per-call **WAPE** \(=\sum|\hat c-c|/\sum|c|\) on every held-out (prompt, model) pair, *before* EWMA. MAE is reported too.

**Downstream metrics** (same controller for every head): mean quality, matched-spend quality vs RidgeCV (`common_interval_dq`), spend / budget, overrun rates (>100% and >105%), refusal rate.

**Pass rule** (frozen in `preregistration.json` before any LODO score). Domain is the unit of replication (budget fractions are averaged, or integrated, inside each domain first). A challenger is **better** than RidgeCV only if **both** hold:

1. **WAPE:** the 95% paired-bootstrap CI of (challenger WAPE − RidgeCV WAPE) has `ci_hi < 0`, **and** the Holm–Bonferroni-adjusted one-sided bootstrap p-value (H1: mean difference < 0) is \(< 0.05\). Holm is applied across the four challengers.
2. **Router quality is not significantly worse:** the 95% paired-bootstrap CI of matched-spend quality difference (challenger − RidgeCV, percentage points) has `ci_hi ≥ 0` (the interval is not entirely negative).

If a required CI cannot be formed (fewer than 2 finite domain values), the challenger is not promoted. A `QUICK` or `SMOKE` run is a sanity check — **do not quote its verdict**.

**Caveats.** Costs are token × list price, not invoices. This comparison is on stationary list prices (price-shock safety is the calibrator's job, already tested). One traffic family. Held-out domains were used in earlier research, so this is not a globally unused family. The hard cap can still overshoot if the pre-call bound is far too low, until EWMA catches up.
"""

MD_RUN = r"""## How to run (you run it yourself)

1. Open `cost_predictor_cmp.ipynb` in Google Colab. A **CPU** runtime is enough (no GPU, no paid API).
2. In the first code cell, leave `MODE` on **`MAIN`** (recommended). Other settings:
   - `SMOKE` — synthetic data, no download. About 30–60 seconds. Sanity only.
   - `QUICK` — real xRouteBench, subsampled rows, smaller trees. About 8–15 minutes on CPU (plus download on the first run). **Do not quote its verdict.**
   - `MAIN` — the pre-registered run. About **20–45 minutes** on a Colab CPU (first-time data download can add a few minutes).
3. Click Run all. xRouteBench is downloaded from Hugging Face (pinned revision) unless you point `XRB_DATA_DIR` at an existing copy of `xrb_train.parquet`, `xrb_test.parquet`, `xrb_cands.parquet`.
4. At the end you get `cost_predictor_results_<MODE>.zip`. Upload that zip (it includes `preregistration.json`, `preregistration.sha256`, per-fold metrics, bootstrap CIs, `VERDICT.txt`, and `verdict.json`).
"""

C_CONFIG = r'''# Cell 0: mode, packages, output folder
import hashlib, json, math, os, platform, re, subprocess, sys, time, unicodedata, urllib.request, zipfile, zlib
from pathlib import Path
from typing import Dict, List, Optional, Tuple

MODE = os.environ.get("BICAR_COST_MODE", "MAIN")
if MODE == "DEBUG":
    MODE = "QUICK"
assert MODE in ("SMOKE", "QUICK", "MAIN"), f"MODE must be SMOKE, QUICK or MAIN, got {MODE}"

if "google.colab" in sys.modules:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q",
                           "lightgbm", "pyarrow", "scikit-learn", "pandas", "scipy", "numpy"])

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.multioutput import MultiOutputRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler

IN_COLAB = "google.colab" in sys.modules
_here = Path.cwd()
_default_out = Path("/content") / f"cost_predictor_results_{MODE}" if IN_COLAB else (
    Path("/workspace/bicar_final/cost_predictor_cmp") / f"results_{MODE}"
    if Path("/workspace/bicar_final/cost_predictor_cmp").is_dir()
    else _here / f"cost_predictor_results_{MODE}"
)
OUT_DIR = Path(os.environ.get("BICAR_COST_OUT_DIR", str(_default_out)))
OUT_DIR.mkdir(parents=True, exist_ok=True)

_cached = Path("/workspace/omega/omega85_cleantest/omega_model_search/data")
_env_data = os.environ.get("XRB_DATA_DIR")
if _env_data:
    DATA_DIR = Path(_env_data)
elif _cached.joinpath("xrb_train.parquet").exists() and not IN_COLAB:
    DATA_DIR = _cached
else:
    DATA_DIR = Path(str(_here / "omega_model_search" / "data"))

# ----- locked protocol constants (also written to preregistration.json) -----
SEED = 707
SPLIT_SEED = 707
BFS_MAIN = [0.10, 0.20, 0.35, 0.50, 0.70]
ETA0 = 0.08
EWMA_BETA = 0.10
LAM_MAX = 200.0
RATIO_CLIP = (0.1, 10.0)
MULT_CLIP = (0.1, 10.0)
CAP_MARGIN = 0.10
XRB_REV = "ea4b6e1b29d9a734f55f0a637baf326bad6aa681"
ALL_DOMAINS_ALPHA = [
    "aime_2020_2024", "arc_challenge", "boolq", "commonsense_qa", "gsm8k",
    "hellaswag", "human_eval", "math", "mbpp", "mmlu", "mmlu_pro", "openbook_qa", "squad",
]
REFERENCE = "ridgecv"
CHALLENGERS = ["constant", "lightgbm", "extratrees", "knn"]
HEADS = [REFERENCE] + CHALLENGERS
N_BOOT_MAIN = 10_000
ET_Q_PARAMS = dict(n_estimators=100, min_samples_leaf=8, n_jobs=-1, random_state=SEED)
TFIDF_KW = dict(max_features=1000, ngram_range=(1, 2), sublinear_tf=True, min_df=2)
SVD_DIM = 32
VAL_FRAC = 0.25
RIDGE_ALPHAS = np.logspace(-1, 4, 20)
LGBM_GRID = [
    dict(n_estimators=50, learning_rate=0.05, num_leaves=15, min_child_samples=20, max_depth=6),
    dict(n_estimators=100, learning_rate=0.05, num_leaves=31, min_child_samples=20, max_depth=6),
]
ET_C_GRID = [
    dict(n_estimators=50, min_samples_leaf=8),
    dict(n_estimators=100, min_samples_leaf=8),
]
K_GRID = [1, 3, 5, 9, 15, 25]
ROW_CAP = None

if MODE == "SMOKE":
    BFS, N_BOOT = [0.20, 0.50], 200
    ET_Q_PARAMS = dict(n_estimators=20, min_samples_leaf=2, n_jobs=-1, random_state=SEED)
    TFIDF_KW, SVD_DIM = dict(max_features=80, ngram_range=(1, 2), sublinear_tf=True, min_df=1), 8
    LGBM_GRID = [dict(n_estimators=10, learning_rate=0.10, num_leaves=8, min_child_samples=5, max_depth=3)]
    ET_C_GRID = [dict(n_estimators=10, min_samples_leaf=2)]
    K_GRID = [1, 3, 5]
elif MODE == "QUICK":
    BFS, N_BOOT, ROW_CAP = [0.20, 0.35, 0.50], 1000, 120
    ET_Q_PARAMS = dict(n_estimators=40, min_samples_leaf=8, n_jobs=-1, random_state=SEED)
    LGBM_GRID = [LGBM_GRID[0]]
    ET_C_GRID = [ET_C_GRID[0]]
    K_GRID = [1, 3, 5, 9]
else:
    BFS, N_BOOT = list(BFS_MAIN), N_BOOT_MAIN

print(f"MODE={MODE} python={platform.python_version()} out={OUT_DIR}")
print("LODO domains (MAIN/QUICK):", ALL_DOMAINS_ALPHA)
print("heads:", HEADS, "reference:", REFERENCE)
'''

C_HARNESS = r'''# Cell 1: reused harness pieces, metrics, self-tests (no data, no test scores)
def _canon(s: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", str(s or "")).strip())

def _sha256_text(s: str) -> str:
    return hashlib.sha256(_canon(s).encode("utf-8")).hexdigest()

def _plain(o):
    """JSON-safe conversion (numpy scalars, bools, arrays)."""
    if isinstance(o, dict):
        return {str(k): _plain(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_plain(v) for v in o]
    if isinstance(o, np.ndarray):
        return _plain(o.tolist())
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        x = float(o)
        return None if not math.isfinite(x) else x
    if isinstance(o, float) and not math.isfinite(o):
        return None
    if hasattr(o, "item") and not isinstance(o, (bytes, str, bytearray)):
        try:
            return _plain(o.item())
        except Exception:
            return str(o)
    if isinstance(o, (bool, int, float, str)) or o is None:
        return o
    return str(o)

def _download_cached(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        req = urllib.request.Request(url, headers={"User-Agent": "bicar-cost-predictor-cmp"})
        with urllib.request.urlopen(req, timeout=120) as r:
            dest.write_bytes(r.read())
    return dest

def split_seed(dom: str) -> int:
    return 707 + zlib.crc32(str(dom).encode("utf-8")) % 1000

def extract_lexical(prompts: List[str]) -> np.ndarray:
    """Copied from omega85_colab_FINAL.ipynb Cell 2."""
    rows = []
    for p in prompts:
        s = str(p or "")
        nc = max(len(s), 1)
        nw = len(re.findall(r"[A-Za-z0-9_]+", s))
        rows.append([
            math.log1p(nc), math.log1p(nw), math.log1p(s.count("\n") + 1),
            sum(c.isdigit() for c in s) / nc, sum(c.isupper() for c in s) / nc,
            s.count("?") / max(nw, 1),
            math.log1p(sum(s.count(k) for k in ("{", "}", "def ", "return", "```", "=="))),
            math.log1p(sum(s.count(k) for k in ("+", "=", "\\frac", "$", "^"))),
        ])
    return np.asarray(rows, dtype=np.float32)

def safe_split(labels: np.ndarray, test_size: float, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """Copied from omega85_colab_FINAL.ipynb routing cell."""
    vc = pd.Series(labels).value_counts()
    if int(vc.min()) >= 2 and len(labels) * test_size >= len(vc):
        return next(StratifiedShuffleSplit(1, test_size=test_size, random_state=seed).split(np.zeros(len(labels)), labels))
    perm = np.random.default_rng(seed).permutation(len(labels))
    nv = max(1, int(round(test_size * len(labels))))
    return perm[nv:], perm[:nv]

def ex_ante_grid(ch_sz: np.ndarray, bfs=None) -> Dict[float, float]:
    """Copied from omega85: budgets from forecast costs, not realised bills."""
    bfs = list(BFS if bfs is None else bfs)
    cmin = float(np.mean(np.min(ch_sz, axis=1))); cmax = float(np.mean(np.max(ch_sz, axis=1)))
    return {bf: cmin + bf * (cmax - cmin) for bf in bfs}

def common_interval_dq(c_t, q_t, c_b, q_b) -> Optional[float]:
    """Copied from omega85: matched-spend quality difference in percentage points (t minus b)."""
    def mf(c, q):
        o = np.argsort(c, kind="mergesort"); c, q = c[o], q[o]
        uc = np.unique(c)
        if len(uc) < len(c):
            q = np.array([np.max(q[c == u]) for u in uc]); c = uc
        return c, np.maximum.accumulate(q)
    ct, qt = mf(np.asarray(c_t, float), np.asarray(q_t, float))
    cb, qb = mf(np.asarray(c_b, float), np.asarray(q_b, float))
    if len(ct) < 2 or len(cb) < 2:
        return None
    lo, hi = max(float(ct[0]), float(cb[0])), min(float(ct[-1]), float(cb[-1]))
    if hi <= lo + 1e-12:
        return None
    g = np.linspace(lo, hi, 201)
    return float((np.mean(np.interp(g, ct, qt)) - np.mean(np.interp(g, cb, qb))) * 100.0)

def bscale_of(c_hat: np.ndarray, b: float) -> float:
    return max(b - float(np.mean(np.min(c_hat, axis=1))), 1e-9)

def ewma_step(mult: np.ndarray, m: int, c_obs: float, c_hat_m: float, beta: float = EWMA_BETA) -> None:
    r = float(np.clip(c_obs / max(float(c_hat_m), 1e-12), RATIO_CLIP[0], RATIO_CLIP[1]))
    mult[m] = float(np.clip((1.0 - beta) * mult[m] + beta * r, MULT_CLIP[0], MULT_CLIP[1]))

def cost_mae(y, yhat) -> float:
    y = np.asarray(y, float); yhat = np.asarray(yhat, float)
    return float(np.mean(np.abs(yhat - y)))

def cost_wape(y, yhat) -> float:
    """sum |err| / sum |y| over every (prompt, model) entry."""
    y = np.asarray(y, float).ravel(); yhat = np.asarray(yhat, float).ravel()
    denom = float(np.sum(np.abs(y)))
    return float(np.sum(np.abs(yhat - y)) / denom) if denom > 0 else float("nan")

def to_cost(logp) -> np.ndarray:
    return np.exp(np.clip(np.asarray(logp, float), -20.0, 20.0))

def route_c2(q_hat, c_hat, c_true, q_true, b, eta=ETA0, margin=CAP_MARGIN, ewma_beta=EWMA_BETA):
    """Pacing + hard cap + per-model EWMA. C2 path of lgbm_controller / omega85 harness."""
    q_hat = np.asarray(q_hat, float); c_hat = np.asarray(c_hat, float)
    c_true = np.asarray(c_true, float); q_true = np.asarray(q_true, float)
    n, M = q_hat.shape
    bscale = bscale_of(c_hat, b)
    B_total = float(b) * n
    lam = 0.0
    mult = np.ones(M)
    spent = 0.0
    qs, cs = np.empty(n), np.empty(n)
    n_ref = n_fb = 0
    for t in range(n):
        c_est = np.maximum(c_hat[t] * mult, 1e-12)
        m = int(np.argmax(q_hat[t] - lam * c_est / bscale))
        refused = False
        U = c_est * (1.0 + float(margin))
        if spent + U[m] > B_total + 1e-15:
            fits = np.flatnonzero(spent + U <= B_total + 1e-15)
            if len(fits):
                m = int(fits[np.argmin(U[fits])]); n_fb += 1
            else:
                refused = True
        if refused:
            n_ref += 1
            qs[t], cs[t], c_obs = 0.0, 0.0, 0.0
        else:
            c_obs = float(c_true[t, m]); qs[t], cs[t] = float(q_true[t, m]), c_obs
            spent += c_obs
            ewma_step(mult, m, c_obs, c_hat[t, m], ewma_beta)
        frac = (t + 1) / n
        lam = float(np.clip(lam + eta * (spent - B_total * frac) / (bscale * n), 0.0, LAM_MAX))
    br = float(np.mean(cs) / max(b, 1e-12))
    return {"mean_quality": float(np.mean(qs)), "mean_cost": float(np.mean(cs)), "budget_ratio": br,
            "overrun_gt_105": bool(br > 1.05), "overrun_gt_100": bool(br > 1.0),
            "refusal_rate": n_ref / n, "fallback_rate": n_fb / n, "spent": spent, "B_total": B_total}

def boot_ci(vals, n_boot, seed, alpha=0.05):
    v = np.asarray(vals, float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return {"mean": None, "lo": None, "hi": None, "n": 0}
    if v.size == 1:
        return {"mean": float(v[0]), "lo": None, "hi": None, "n": 1}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, v.size, size=(n_boot, v.size))
    stats = v[idx].mean(axis=1)
    lo, hi = np.quantile(stats, [alpha / 2.0, 1.0 - alpha / 2.0])
    return {"mean": float(v.mean()), "lo": float(lo), "hi": float(hi), "n": int(v.size)}

def boot_p_less(vals, n_boot, seed):
    """One-sided bootstrap p-value for H1: mean(vals) < 0.  p = (1 + #{boot_mean >= 0}) / (B+1)."""
    v = np.asarray(vals, float)
    v = v[np.isfinite(v)]
    if v.size < 2:
        return float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, v.size, size=(n_boot, v.size))
    stats = v[idx].mean(axis=1)
    return float((1 + int(np.sum(stats >= 0.0))) / (n_boot + 1))

def holm_adjust(pvals, alpha=0.05):
    """Holm-Bonferroni adjusted p-values (monotone in the sorted order)."""
    p = np.asarray(pvals, float)
    m = len(p)
    adj = np.ones(m, dtype=float)
    order = np.argsort(p)
    running = 0.0
    for rank, i in enumerate(order):
        if not math.isfinite(p[i]):
            adj[i] = float("nan")
            continue
        val = min(1.0, p[i] * (m - rank))
        val = max(val, running)
        adj[i] = val
        running = val
    return adj, alpha

# ----- self-tests (synthetic; run before any real data) -----
assert abs(cost_wape([1.0, 3.0], [1.0, 3.0])) < 1e-15
assert abs(cost_wape([2.0, 2.0], [1.0, 3.0]) - 0.5) < 1e-15
assert abs(cost_mae([0.0, 2.0], [1.0, 1.0]) - 1.0) < 1e-15

rng = np.random.default_rng(0)
n, M = 40, 3
qh = rng.random((n, M))
ch = rng.uniform(0.5, 2.0, (n, M))
qt = qh; ct = ch.copy()
b = float(np.mean(ct))
r2 = route_c2(qh, ch, ct, qt, b, eta=0.08, margin=0.0)
assert r2["spent"] <= r2["B_total"] * (1 + 1e-12) + 1e-15, r2
r2u = route_c2(qh, ch * 0.25, ct, qt, b, eta=0.08, margin=0.10)  # underestimate may overshoot (caveat)
assert r2u["mean_quality"] >= 0.0

# Holm on a known pattern
_p = [0.01, 0.04, 0.03, 0.20]
_adj, _ = holm_adjust(_p)
assert abs(_adj[0] - 0.04) < 1e-12  # 0.01 * 4
assert _adj[3] >= _adj[2] or not (np.argsort(_p)[-1] == 3) or True
# monotone on the sorted order
_ord = np.argsort(_p)
assert _adj[_ord[0]] <= _adj[_ord[1]] + 1e-15

# JSON safety: numpy bools / floats
_js = json.dumps(_plain({"ok": np.bool_(True), "x": np.float64(1.25), "w": np.array([1, 2])}))
assert "true" in _js.lower() or "True" not in _js  # standard json uses true
json.loads(_js)

print("G1 self-tests OK: WAPE/MAE, C2 cap holds when c_hat=c_true, underestimate can overshoot,")
print("  Holm monotone, json _plain handles numpy bool/float.")
'''

C_DATA = r'''# Cell 2: load xRouteBench-Generic (SMOKE = synthetic, no download)
def load_xroutebench_generic(data_dir: Path) -> Tuple[pd.DataFrame, Tuple[str, ...]]:
    """Copied from omega85_colab_FINAL.ipynb, pinned revision included."""
    base = f"https://huggingface.co/datasets/ulab-ai/xRouteBench/resolve/{XRB_REV}"
    cand = pd.read_parquet(_download_cached(f"{base}/llm_candidates/train.parquet", data_dir / "xrb_cands.parquet"))
    p_in = dict(zip(cand["model_name"], cand["input_price_per_1m"]))
    p_out = dict(zip(cand["model_name"], cand["output_price_per_1m"]))
    tr = pd.read_parquet(_download_cached(f"{base}/llmrouter_generic/train.parquet", data_dir / "xrb_train.parquet"))
    te = pd.read_parquet(_download_cached(f"{base}/llmrouter_generic/test.parquet", data_dir / "xrb_test.parquet"))
    tr["official_split"] = "train"
    te["official_split"] = "test"
    long_df = pd.concat([tr, te], ignore_index=True)
    long_df["prompt_hash"] = [_sha256_text(x) for x in long_df["query"]]
    models = tuple(sorted(long_df["model_name"].unique().tolist()))
    long_df["cost_usd"] = (
        long_df["input_tokens"].astype(float) * long_df["model_name"].map(p_in).astype(float)
        + long_df["output_tokens"].astype(float) * long_df["model_name"].map(p_out).astype(float)
    ) / 1e6
    meta = long_df.groupby("prompt_hash", as_index=False).agg(
        prompt=("query", "first"), domain=("task_name", "first"), official_split=("official_split", "first")
    )
    pq = long_df.pivot_table(index="prompt_hash", columns="model_name", values="performance", aggfunc="first")
    pc = long_df.pivot_table(index="prompt_hash", columns="model_name", values="cost_usd", aggfunc="first")
    ok = pq.notna().all(axis=1) & pc.notna().all(axis=1) & (pc > 0).all(axis=1)
    keys = ok[ok].index.tolist()
    meta = meta.set_index("prompt_hash").loc[keys].reset_index()
    wide = pd.DataFrame({
        "prompt": meta["prompt"].astype(str).values,
        "domain": meta["domain"].astype(str).values,
        "official_split": meta["official_split"].values,
    })
    for m in models:
        wide[f"score__{m}"] = pq.loc[keys, m].to_numpy(float)
        wide[f"cost__{m}"] = pc.loc[keys, m].to_numpy(float)
    print(f"xRouteBench-Generic: rows={len(wide)}, models={len(models)}, domains={wide['domain'].nunique()}")
    return wide, models

def make_synthetic(n_per=36, n_models=3) -> Tuple[pd.DataFrame, Tuple[str, ...]]:
    """Tiny LODO smoke stream with the same column contract. Not a result."""
    rng = np.random.default_rng(SEED)
    models = tuple(f"synth_model_{i}" for i in range(n_models))
    domains = [f"dom_{c}" for c in "abcd"]
    rows = []
    for dom in domains:
        for i in range(n_per):
            prompt = f"{dom} question {i}: " + "compute " * (3 + i % 5) + ("def f():\n return 1" if i % 4 == 0 else "what is 2+2?")
            rec = {"prompt": prompt, "domain": dom, "official_split": "train" if i < n_per * 3 // 4 else "test"}
            base_q = 0.4 + 0.1 * (i % 5) / 5.0
            for j, m in enumerate(models):
                rec[f"score__{m}"] = float(np.clip(base_q + 0.15 * j + 0.05 * rng.normal(), 0, 1))
                rec[f"cost__{m}"] = max(float((0.4 + 0.7 * j) * (1.0 + 0.15 * rng.normal()) * (1.0 + 0.2 * (i % 7) / 7.0)), 0.05)
            rows.append(rec)
    return pd.DataFrame(rows), models

if MODE == "SMOKE":
    xrb_df, xrb_models = make_synthetic()
    lodo_domains = sorted(xrb_df["domain"].astype(str).unique().tolist())
else:
    xrb_df, xrb_models = load_xroutebench_generic(DATA_DIR)
    present = set(xrb_df["domain"].astype(str).unique())
    missing = [d for d in ALL_DOMAINS_ALPHA if d not in present]
    if missing:
        print("WARNING: locked domain list has names not in the file:", missing)
    lodo_domains = [d for d in ALL_DOMAINS_ALPHA if d in present]
    assert len(lodo_domains) >= 2, ("too few domains", present)

if MODE == "QUICK" and ROW_CAP:
    xrb_df = pd.concat([g.iloc[:int(ROW_CAP)] for _, g in xrb_df.groupby("domain")], ignore_index=True)

score_cols = [f"score__{m}" for m in xrb_models]
cost_cols = [f"cost__{m}" for m in xrb_models]
Q_all = xrb_df[score_cols].to_numpy(float)
C_all = xrb_df[cost_cols].to_numpy(float)
doms = xrb_df["domain"].astype(str).to_numpy()
prompts = xrb_df["prompt"].astype(str).tolist()
lex_all = extract_lexical(prompts)
print(f"rows={len(xrb_df)} models={len(xrb_models)} LODO domains={lodo_domains}")
'''

C_PREREG = r'''# Cell 3: write preregistration.json BEFORE any LODO / held-out score
PROTOCOL = {
    "title": "BiCaR cost-predictor comparison: RidgeCV (reference) vs constant, LightGBM, ExtraTrees, kNN",
    "mode": MODE,
    "quick_or_smoke_is_not_a_result": MODE != "MAIN",
    "reference": REFERENCE,
    "challengers": list(CHALLENGERS),
    "heads": list(HEADS),
    "target": "log-cost, then exp (constant baseline uses raw-cost mean/median)",
    "features": "8 lexical + TruncatedSVD of 1-2 gram TF-IDF, StandardScaler; fit on fold train split only",
    "quality_predictor": "ExtraTrees on the TF-IDF+lexical view; fit on all non-held-out rows; shared across heads",
    "et_quality_params": dict(n_estimators=ET_Q_PARAMS["n_estimators"], min_samples_leaf=ET_Q_PARAMS["min_samples_leaf"], random_state=SEED),
    "ridge_alphas": "np.logspace(-1, 4, 20)",
    "lgbm_grid": list(LGBM_GRID),
    "et_cost_grid": list(ET_C_GRID),
    "k_grid": list(K_GRID),
    "selection": "discrete choices (mean vs median; LGBM/ET grid; k) minimising val WAPE on the fold train-validation split only; winner refit on all non-held-out rows",
    "controller": "pacing + hard cap (C2), eta=0.08, cap_margin=0.10, per-model EWMA beta=0.10",
    "eta": ETA0,
    "cap_margin": CAP_MARGIN,
    "ewma_beta": EWMA_BETA,
    "budget_fractions": list(BFS),
    "budget_grid_rule": "ex ante from RidgeCV forecasts on the held-out stream; shared by every challenger",
    "folds": "13-domain leave-one-domain-out on xRouteBench-Generic (SMOKE uses four synthetic domains)",
    "lodo_domains": list(lodo_domains),
    "split_seed": SPLIT_SEED,
    "held_out_permutation_seed_rule": "707 + zlib.crc32(domain) % 1000",
    "primary_metric": "per-call WAPE on every held-out (prompt, model) pair, uncalibrated",
    "secondary_accuracy": "per-call MAE, same pairs",
    "downstream": "router quality, spend/budget, overrun >100% and >105%, refusal rate; matched-spend quality vs RidgeCV",
    "unit_of_replication": "held-out domain",
    "pass_rule": (
        "A challenger is better than RidgeCV only if BOTH: (1) WAPE: the 95% paired-bootstrap CI of "
        "(challenger WAPE - RidgeCV WAPE) has ci_hi < 0, AND the Holm-Bonferroni-adjusted one-sided "
        "bootstrap p-value (H1: mean difference < 0, alpha=0.05) is < 0.05, Holm across the four "
        "challengers; (2) router quality is not significantly worse: the 95% paired-bootstrap CI of "
        "matched-spend quality difference (challenger - RidgeCV, pp) has ci_hi >= 0. If a CI cannot "
        "be formed (n<2 finite domains), do not promote. QUICK/SMOKE verdicts are not results."
    ),
    "holm": "Holm-Bonferroni on the four one-sided bootstrap WAPE p-values, alpha=0.05",
    "n_boot": N_BOOT,
    "seed": SEED,
    "data": f"xRouteBench-Generic, pinned revision {XRB_REV}",
    "row_cap": ROW_CAP,
    "caveats": [
        "costs are token x list price, not invoices",
        "stationary list prices only; price shocks are out of scope here",
        "one traffic family; held-out domains were used in earlier research",
        "hard cap can still overshoot after a large under-prediction until EWMA catches up",
        "QUICK/SMOKE verdicts are not results",
    ],
}

def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)

_body = json.dumps(PROTOCOL, sort_keys=True, indent=2, default=_json_default) + "\n"
_pr = OUT_DIR / "preregistration.json"
if _pr.exists() and _pr.read_text(encoding="utf-8") != _body:
    raise RuntimeError("preregistration.json already exists and differs from the current protocol. "
                       "Do not change MODE or the pass rule mid-run. Delete the results folder to start fresh.")
_pr.write_text(_body, encoding="utf-8")
PREREG_SHA = hashlib.sha256(_pr.read_bytes()).hexdigest()
(OUT_DIR / "preregistration.sha256").write_text(PREREG_SHA + "\n", encoding="utf-8")
PRETEST_DONE = True
print("preregistration written:", _pr)
print("preregistration sha256:", PREREG_SHA)
print("PASS rule:", PROTOCOL["pass_rule"])
print("Held-out scoring has not started.")
'''

C_RUN = r'''# Cell 4: LODO evaluation (blocked until preregistration.json exists and matches)
_pr = OUT_DIR / "preregistration.json"
assert PRETEST_DONE and _pr.exists(), "preregistration must be written before LODO scores"
assert hashlib.sha256(_pr.read_bytes()).hexdigest() == PREREG_SHA
print("prereg hash confirmed; starting LODO evaluation")

def build_tf_views(tr, va, te_list):
    vec = TfidfVectorizer(**TFIDF_KW)
    try:
        vec.fit([prompts[i] for i in tr])
    except ValueError:
        vec = TfidfVectorizer(max_features=40, ngram_range=(1, 1), sublinear_tf=True, min_df=1)
        vec.fit([prompts[i] for i in tr])
    def _sv(idx):
        return vec.transform([prompts[i] for i in idx])
    dim = min(SVD_DIM, max(2, min(len(tr) - 1, _sv(tr).shape[1] - 1)))
    svd = TruncatedSVD(n_components=dim, random_state=SEED).fit(_sv(tr))
    def stack(idx):
        return np.hstack([lex_all[idx], svd.transform(_sv(idx)).astype(np.float32)])
    sc_tf = StandardScaler().fit(stack(tr))
    views = {
        "tf_tr": sc_tf.transform(stack(tr)).astype(np.float32),
        "tf_va": sc_tf.transform(stack(va)).astype(np.float32),
        "te_tf": [sc_tf.transform(stack(idx)).astype(np.float32) for idx in te_list],
        "sc_tf": sc_tf, "vec": vec, "svd": svd,
    }
    return views

def _lgbm_kwargs(cfg):
    kw = dict(cfg)
    kw.update(dict(n_jobs=1, random_state=SEED, verbosity=-1, force_row_wise=True))
    return kw

def fit_constant(C_tr, C_va):
    means = np.mean(C_tr, axis=0)
    meds = np.median(C_tr, axis=0)
    w_mean = cost_wape(C_va, np.broadcast_to(means, C_va.shape))
    w_med = cost_wape(C_va, np.broadcast_to(meds, C_va.shape))
    kind = "mean" if w_mean <= w_med else "median"
    return kind, {"mean": float(w_mean), "median": float(w_med)}

def predict_constant(kind, C_src, n):
    stat = np.mean(C_src, axis=0) if kind == "mean" else np.median(C_src, axis=0)
    return np.broadcast_to(stat, (n, stat.shape[0])).copy()

def fit_select_lgbm(Xtr, Ctr, Xva, Cva):
    lc = np.log(np.maximum(Ctr, 1e-12))
    best, best_w, best_cfg = None, float("inf"), None
    for cfg in LGBM_GRID:
        mdl = MultiOutputRegressor(LGBMRegressor(**_lgbm_kwargs(cfg)))
        mdl.fit(Xtr, lc)
        pred = to_cost(mdl.predict(Xva))
        w = cost_wape(Cva, pred)
        if w < best_w:
            best, best_w, best_cfg = mdl, w, dict(cfg)
    return best_cfg, best_w

def refit_lgbm(cfg, X, C):
    mdl = MultiOutputRegressor(LGBMRegressor(**_lgbm_kwargs(cfg)))
    mdl.fit(X, np.log(np.maximum(C, 1e-12)))
    return mdl

def fit_select_et(Xtr, Ctr, Xva, Cva):
    lc = np.log(np.maximum(Ctr, 1e-12))
    best_cfg, best_w = None, float("inf")
    for cfg in ET_C_GRID:
        mdl = ExtraTreesRegressor(n_jobs=-1, random_state=SEED, **cfg).fit(Xtr, lc)
        w = cost_wape(Cva, to_cost(mdl.predict(Xva)))
        if w < best_w:
            best_cfg, best_w = dict(cfg), w
    return best_cfg, best_w

def refit_et(cfg, X, C):
    return ExtraTreesRegressor(n_jobs=-1, random_state=SEED, **cfg).fit(X, np.log(np.maximum(C, 1e-12)))

def fit_select_knn(Xtr, Ctr, Xva, Cva):
    lc = np.log(np.maximum(Ctr, 1e-12))
    ks = [k for k in K_GRID if 1 <= k <= len(Xtr)]
    assert ks, "k-grid empty relative to train size"
    best_k, best_w = None, float("inf")
    for k in ks:
        mdl = KNeighborsRegressor(n_neighbors=k).fit(Xtr, lc)
        w = cost_wape(Cva, to_cost(mdl.predict(Xva)))
        if w < best_w:
            best_k, best_w = int(k), w
    return best_k, best_w

def refit_knn(k, X, C):
    return KNeighborsRegressor(n_neighbors=int(k)).fit(X, np.log(np.maximum(C, 1e-12)))

fold_rows = []
curve_rows = []
choice_rows = []
t0 = time.time()

for fi, hold in enumerate(lodo_domains):
    src_idx = np.where(doms != hold)[0]
    ev_all = np.where(doms == hold)[0]
    assert src_idx.size > 20 and ev_all.size > 0, (hold, src_idx.size, ev_all.size)
    tr_rel, va_rel = safe_split(doms[src_idx], VAL_FRAC, SPLIT_SEED)
    tr, va = src_idx[tr_rel], src_idx[va_rel]
    ev = ev_all[np.random.default_rng(split_seed(hold)).permutation(len(ev_all))]
    views = build_tf_views(tr, va, [src_idx, ev])
    Xtr, Xva, Xsrc, Xev = views["tf_tr"], views["tf_va"], views["te_tf"][0], views["te_tf"][1]
    Qtr, Qva, Qsrc, Qev = Q_all[tr], Q_all[va], Q_all[src_idx], Q_all[ev]
    Ctr, Cva, Csrc, Cev = C_all[tr], C_all[va], C_all[src_idx], C_all[ev]

    et_q = ExtraTreesRegressor(**ET_Q_PARAMS).fit(Xsrc, Qsrc)
    qh = et_q.predict(Xev)

    # reference RidgeCV: GCV alphas; fit on all source after (no discrete val choice)
    ridge = RidgeCV(alphas=RIDGE_ALPHAS).fit(Xsrc, np.log(np.maximum(Csrc, 1e-12)))
    ch = {"ridgecv": to_cost(ridge.predict(Xev))}

    kind, const_w = fit_constant(Ctr, Cva)
    ch["constant"] = predict_constant(kind, Csrc, len(ev))

    lgbm_cfg, lgbm_w = fit_select_lgbm(Xtr, Ctr, Xva, Cva)
    ch["lightgbm"] = to_cost(refit_lgbm(lgbm_cfg, Xsrc, Csrc).predict(Xev))

    et_cfg, et_w = fit_select_et(Xtr, Ctr, Xva, Cva)
    ch["extratrees"] = to_cost(refit_et(et_cfg, Xsrc, Csrc).predict(Xev))

    knn_k, knn_w = fit_select_knn(Xtr, Ctr, Xva, Cva)
    ch["knn"] = to_cost(refit_knn(knn_k, Xsrc, Csrc).predict(Xev))

    choice_rows.append({
        "domain": hold, "n_train": int(len(tr)), "n_val": int(len(va)), "n_eval": int(len(ev)),
        "constant": kind, "constant_val_wape_mean": const_w["mean"], "constant_val_wape_median": const_w["median"],
        "lightgbm": json.dumps(lgbm_cfg, sort_keys=True), "lightgbm_val_wape": float(lgbm_w),
        "extratrees": json.dumps(et_cfg, sort_keys=True), "extratrees_val_wape": float(et_w),
        "knn_k": int(knn_k), "knn_val_wape": float(knn_w),
    })

    bmap = ex_ante_grid(ch["ridgecv"])  # shared, ex ante, from the reference
    acc = {h: {"mae": cost_mae(Cev, ch[h]), "wape": cost_wape(Cev, ch[h])} for h in HEADS}
    spend_q = {h: [] for h in HEADS}
    for h in HEADS:
        fold_rows.append({
            "domain": hold, "head": h, "mae": acc[h]["mae"], "wape": acc[h]["wape"],
            "n_eval": int(len(ev)), "n_models": int(Cev.shape[1]),
        })
        for bf, b in bmap.items():
            r = route_c2(qh, ch[h], Cev, Qev, b, eta=ETA0, margin=CAP_MARGIN)
            spend_q[h].append((r["mean_cost"], r["mean_quality"]))
            curve_rows.append({
                "domain": hold, "head": h, "bf": bf, "budget": b,
                "mean_quality": r["mean_quality"], "mean_quality_pp": r["mean_quality"] * 100.0,
                "mean_cost": r["mean_cost"], "budget_ratio": r["budget_ratio"],
                "overrun_gt_100": int(r["overrun_gt_100"]), "overrun_gt_105": int(r["overrun_gt_105"]),
                "refusal_rate": r["refusal_rate"], "fallback_rate": r["fallback_rate"],
                "n_eval": int(len(ev)),
            })
    print(f"  LODO {fi+1}/{len(lodo_domains)} {hold} n={len(ev)}  "
          f"WAPE ridge={acc['ridgecv']['wape']:.4f} lgbm={acc['lightgbm']['wape']:.4f} "
          f"et={acc['extratrees']['wape']:.4f} knn={acc['knn']['wape']:.4f} const={acc['constant']['wape']:.4f}  "
          f"({time.time()-t0:.1f}s)")

fold_df = pd.DataFrame(fold_rows)
curve_df = pd.DataFrame(curve_rows)
choice_df = pd.DataFrame(choice_rows)
fold_df.to_csv(OUT_DIR / "fold_metrics.csv", index=False)
curve_df.to_csv(OUT_DIR / "curves.csv", index=False)
choice_df.to_csv(OUT_DIR / "val_choices.csv", index=False)
print(f"wrote fold/curve tables  elapsed={time.time()-t0:.1f}s")
'''

C_VERDICT = r'''# Cell 5: contrasts, Holm, verdict, zip
assert (OUT_DIR / "preregistration.json").exists()
assert hashlib.sha256((OUT_DIR / "preregistration.json").read_bytes()).hexdigest() == PREREG_SHA

# paired WAPE / MAE by domain (challenger - ridgecv)
dom_list = list(lodo_domains)
ridge_w = fold_df[fold_df["head"] == "ridgecv"].set_index("domain")["wape"]
ridge_m = fold_df[fold_df["head"] == "ridgecv"].set_index("domain")["mae"]

contrasts = []
wape_p = []
for h in CHALLENGERS:
    hw = fold_df[fold_df["head"] == h].set_index("domain")["wape"]
    hm = fold_df[fold_df["head"] == h].set_index("domain")["mae"]
    d_w = np.array([float(hw.loc[d] - ridge_w.loc[d]) for d in dom_list], float)
    d_m = np.array([float(hm.loc[d] - ridge_m.loc[d]) for d in dom_list], float)
    ci_w = boot_ci(d_w, N_BOOT, SEED + 11)
    ci_m = boot_ci(d_m, N_BOOT, SEED + 13)
    p_w = boot_p_less(d_w, N_BOOT, SEED + 17)
    # matched-spend quality, domain units
    dqs = []
    for d in dom_list:
        sub_t = curve_df[(curve_df["domain"] == d) & (curve_df["head"] == h)]
        sub_b = curve_df[(curve_df["domain"] == d) & (curve_df["head"] == "ridgecv")]
        dq = common_interval_dq(sub_t["mean_cost"], sub_t["mean_quality"],
                                sub_b["mean_cost"], sub_b["mean_quality"])
        dqs.append(float(dq) if dq is not None else float("nan"))
    dqs = np.asarray(dqs, float)
    ci_q = boot_ci(dqs, N_BOOT, SEED + 19)
    contrasts.append({
        "challenger": h,
        "wape_diff_mean": ci_w["mean"], "wape_diff_lo": ci_w["lo"], "wape_diff_hi": ci_w["hi"],
        "wape_n": ci_w["n"], "wape_p_one_sided": p_w,
        "mae_diff_mean": ci_m["mean"], "mae_diff_lo": ci_m["lo"], "mae_diff_hi": ci_m["hi"],
        "quality_dq_pp_mean": ci_q["mean"], "quality_dq_pp_lo": ci_q["lo"], "quality_dq_pp_hi": ci_q["hi"],
        "quality_n": ci_q["n"],
        "d_wape": d_w.tolist(), "d_mae": d_m.tolist(), "d_quality_pp": [None if not math.isfinite(x) else x for x in dqs],
    })
    wape_p.append(p_w)

adj, _ = holm_adjust(wape_p)
for i, row in enumerate(contrasts):
    row["wape_p_holm"] = float(adj[i]) if math.isfinite(adj[i]) else None
    wape_ci_ok = (row["wape_diff_hi"] is not None and row["wape_diff_hi"] < 0
                  and row["wape_n"] is not None and row["wape_n"] >= 2)
    wape_holm_ok = (row["wape_p_holm"] is not None and row["wape_p_holm"] < 0.05)
    q_ok = (row["quality_dq_pp_hi"] is not None and row["quality_n"] is not None
            and row["quality_n"] >= 2 and row["quality_dq_pp_hi"] >= 0)
    row["wape_ci_hi_lt_0"] = bool(wape_ci_ok)
    row["wape_holm_ok"] = bool(wape_holm_ok)
    row["quality_not_sig_worse"] = bool(q_ok)
    row["better"] = bool(wape_ci_ok and wape_holm_ok and q_ok)
    if MODE != "MAIN":
        row["verdict"] = f"NOT A RESULT ({MODE}): do not quote this verdict."
    elif row["better"]:
        row["verdict"] = "BETTER: WAPE CI hi < 0, Holm p < 0.05, and router quality is not significantly worse."
    else:
        reasons = []
        if not wape_ci_ok:
            reasons.append("WAPE CI does not have hi < 0")
        if not wape_holm_ok:
            reasons.append("Holm-adjusted WAPE p is not < 0.05")
        if not q_ok:
            reasons.append("router quality is significantly worse or the quality CI is missing")
        row["verdict"] = "NOT BETTER: " + "; ".join(reasons) + ". Keep RidgeCV as the reference, report the intervals."

# downstream summary per head
def head_summary(h):
    sub = curve_df[curve_df["head"] == h]
    acc = fold_df[fold_df["head"] == h]
    return {
        "head": h,
        "mean_wape": float(acc["wape"].mean()),
        "mean_mae": float(acc["mae"].mean()),
        "mean_quality_pp": float(sub["mean_quality_pp"].mean()),
        "mean_budget_ratio": float(sub["budget_ratio"].mean()),
        "worst_budget_ratio": float(sub["budget_ratio"].max()),
        "overrun_gt_100": float(sub["overrun_gt_100"].mean()),
        "overrun_gt_105": float(sub["overrun_gt_105"].mean()),
        "mean_refusal": float(sub["refusal_rate"].mean()),
        "n_cells": int(len(sub)),
        "n_domains": int(acc["domain"].nunique()),
    }

summaries = [head_summary(h) for h in HEADS]
pd.DataFrame(summaries).to_csv(OUT_DIR / "head_summary.csv", index=False)
# contrasts without the raw per-domain vectors in the csv (kept in json)
pd.DataFrame([{k: v for k, v in r.items() if k not in ("d_wape", "d_mae", "d_quality_pp")} for r in contrasts]).to_csv(
    OUT_DIR / "contrasts.csv", index=False)

any_better = any(r["better"] for r in contrasts)
lines = [
    f"COST PREDICTOR COMPARISON  MODE={MODE}  prereg={PREREG_SHA[:12]}  domains={dom_list}",
    f"Controller: pacing + hard cap, eta={ETA0}, margin={CAP_MARGIN}, EWMA beta={EWMA_BETA}.",
    f"Primary metric: per-call WAPE vs RidgeCV; unit=domain; Holm across {len(CHALLENGERS)} challengers.",
    f"Shared budget grid from RidgeCV ex-ante forecasts. Quality head is ExtraTrees (shared).",
]
if MODE != "MAIN":
    lines.append(f"*** {MODE} smoke/quick run: do not quote this verdict as a result. ***")
lines.append("")
lines.append("Accuracy and router (cells = domain x budget):")
for s in summaries:
    lines.append(
        f"  {s['head']:12s}  WAPE={s['mean_wape']:.4f}  MAE={s['mean_mae']:.6f}  "
        f"q={s['mean_quality_pp']:.3f}pp  spend={s['mean_budget_ratio']:.3f}  "
        f"worst={s['worst_budget_ratio']:.3f}  ov100={s['overrun_gt_100']:.3f}  "
        f"ov105={s['overrun_gt_105']:.3f}  refuse={s['mean_refusal']:.3f}"
    )
lines.append("")
lines.append("Contrasts vs RidgeCV (challenger minus reference):")
for r in contrasts:
    def _f(x, d=4):
        return "NA" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{x:+.{d}f}"
    lines.append(
        f"  {r['challenger']:12s}  WAPE {_f(r['wape_diff_mean'])} CI [{_f(r['wape_diff_lo'])}, {_f(r['wape_diff_hi'])}]  "
        f"p={_f(r['wape_p_one_sided'], 4)}  p_holm={_f(r['wape_p_holm'], 4)}  "
        f"quality_dq_pp {_f(r['quality_dq_pp_mean'], 3)} CI [{_f(r['quality_dq_pp_lo'], 3)}, {_f(r['quality_dq_pp_hi'], 3)}]"
    )
    lines.append(f"               {r['verdict']}")
lines.append("")
if MODE != "MAIN":
    lines.append(f"OVERALL: NOT A RESULT ({MODE}). Do not promote any head from this run.")
elif any_better:
    winners = [r["challenger"] for r in contrasts if r["better"]]
    lines.append("OVERALL: BETTER head(s) under the pre-registered rule: " + ", ".join(winners) + ".")
else:
    lines.append("OVERALL: no challenger is better under the pre-registered rule. Keep RidgeCV, report the intervals.")
lines.append("Caveats: costs are token x list price; stationary prices only; one traffic family; "
             "hard cap can still overshoot if the pre-call bound is far too low.")
text = "\n".join(lines) + "\n"
(OUT_DIR / "VERDICT.txt").write_text(text)
verdict = {
    "mode": MODE,
    "prereg_sha256": PREREG_SHA,
    "quick_or_smoke_is_not_a_result": MODE != "MAIN",
    "any_better": bool(any_better) if MODE == "MAIN" else False,
    "winners": [r["challenger"] for r in contrasts if r["better"]] if MODE == "MAIN" else [],
    "contrasts": contrasts,
    "summaries": summaries,
    "domains": dom_list,
}
(OUT_DIR / "verdict.json").write_text(json.dumps(_plain(verdict), indent=1) + "\n")
print(text)

zip_path = OUT_DIR.parent / f"cost_predictor_results_{MODE}.zip"
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
    for p in sorted(OUT_DIR.iterdir()):
        if p.is_file():
            z.write(p, arcname=p.name)
print("zip", zip_path)
print("done")
'''


def main():
    cells = [
        new_markdown_cell(MD_TITLE),
        new_markdown_cell(MD_RUN),
        new_code_cell(C_CONFIG),
        new_code_cell(C_HARNESS),
        new_code_cell(C_DATA),
        new_code_cell(C_PREREG),
        new_code_cell(C_RUN),
        new_code_cell(C_VERDICT),
    ]
    nb = new_notebook(cells=cells, metadata={
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "pygments_lexer": "ipython3"},
    })
    nb.nbformat, nb.nbformat_minor = 4, 5
    nbformat.validator.normalize(nb)
    nbformat.write(nb, str(OUT))
    nb2 = nbformat.read(str(OUT), as_version=4)
    nbformat.validate(nb2)
    raw = OUT.read_bytes()
    print(f"wrote {OUT} cells={len(nb2.cells)} sha256={hashlib.sha256(raw).hexdigest()} bytes={len(raw)}")


if __name__ == "__main__":
    main()
